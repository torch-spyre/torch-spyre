# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Op-specific work-division constraints, collected in one place.

work_division.py's core algorithm (span floors, priority-based
distribution, the matmul cost model) is generic over the iteration space. A
few ops/layouts additionally forbid splitting specific dims, or force a dim's
split to an exact value, for reasons the generic algorithm has no way to know
about — e.g. the backend cannot coordinate-mask a dim spread over cores, or a
QFP8WT tensor's second stick dimension must stay whole.
``collect_work_division_constraints`` calls each rule and merges the results,
so work_division.py's call sites only need one call instead of hand-invoking
every rule.

"""

import dataclasses
import functools
import math
import typing

import sympy
from sympy import Expr, Symbol, divisors

from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import (
    ComputedBuffer,
    InputBuffer,
    Pointwise,
    Reduction,
    StorageBox,
    TensorBox,
)
from torch._inductor.utils import sympy_index_symbol
from torch._inductor.virtualized import V
from torch_spyre._C import ElementArrangement

from .constants import (
    BATCH_MATMUL_OP,
    BATCH_MATMUL_FP8_OP,
    CONV2D_FWD_OP,
    DEPTHWISE_CONV2D_OP,
    INDEX_MASKING_OPS,
    POOL_OPS,
    STAGGERED_EAS,
    _MAX_K_PER_CORE,
    TOPK_MAX_K_PER_CORE,
    TOPK_OPS,
)
from .core_mapping import aligned_split_keeps_blocks, aligned_split_segment_count
from .errors import Unsupported
from .ir import FixedTiledLayout
from .loop_facts import enclosing_loops, is_looped
from .pass_utils import (
    AlignmentAccess,
    build_operation_alignment_inputs,
    concretize_expr,
    device_coordinates,
    indirect_forbidden_split_syms,
    indirect_index_entry_stick_sizes,
    is_restickify_coords,
    is_scan,
    op_read_writes,
    stick_dims,
    find_scan_var,
)
from .logging_utils import get_inductor_logger
from .propagate_hints import get_op_hints
from .views import align_tensors_pure
from .wsr.coarse_tile import _raw_to_squeezed_pos
from . import config

if typing.TYPE_CHECKING:
    # Deferred to avoid a circular import: work_division.py imports from this
    # module, so its types can only be used here as string annotations.
    from .work_division import OpIterationSpace, TensorDep

logger = get_inductor_logger("work_division_constraints")


# A source-compatible division can use fewer cores than the staged path.  The
# saved copy executes once per enclosing loop trip, so only steer work division
# toward its direct form once there are enough executions to amortize that
# tradeoff.  The two-trip boundary is deliberately conservative: naturally
# compatible direct reads remain eligible, while this rule intervenes only to
# change an otherwise-selected division.
_MIN_SOURCE_AWARE_DIRECT_READ_TRIPS = 3


@dataclasses.dataclass
class WorkDivConstraintContext:
    """Everything a constraint needs to decide which dims it restricts."""

    op: ComputedBuffer
    it_space: dict[Symbol, Expr]
    it_space_adjusted: dict[Symbol, Expr]
    output_td: "TensorDep"
    input_tds: "list[TensorDep]"
    stick_vars: dict[Symbol, int]
    reduction_vars: list[Symbol]
    committed_splits: dict[Symbol, int]

    @classmethod
    def from_op_iteration_space(
        cls,
        op: ComputedBuffer,
        oi_space: "OpIterationSpace",
        committed_splits: dict[Symbol, int],
    ) -> "WorkDivConstraintContext":
        """The context for ``op`` over ``oi_space``, whose extents (padded,
        or a tiled frame's) the constraints then judge."""
        return cls(
            op=op,
            it_space=oi_space.it_space,
            it_space_adjusted=oi_space.it_space_adjusted,
            output_td=oi_space.output_td,
            input_tds=oi_space.input_tds,
            stick_vars=oi_space.stick_vars,
            reduction_vars=oi_space.reduction_vars,
            committed_splits=committed_splits,
        )


@dataclasses.dataclass
class ConstraintResult:
    """A constraint's verdict on the iteration space in a WorkDivConstraintContext.

    ``blocked`` dims must remain unsplit (composes by union across
    constraints). ``allowed_splits`` maps each dim to its hard legal factors
    (composes by intersection).
    """

    blocked: set[Symbol] = dataclasses.field(default_factory=set)
    allowed_splits: dict[Symbol, frozenset[int]] = dataclasses.field(
        default_factory=dict
    )


def collect_work_division_constraints(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Run every constraint below against ``ctx`` and merge the results.

    Raises Unsupported if a blocked dimension or hard domain conflicts with a
    prior span-limit commitment, or intersections between domains are empty.
    """
    blocked: set[Symbol] = set()
    allowed_splits: dict[Symbol, frozenset[int]] = {}
    for constraint in (
        coordinate_mask_blocked_vars,
        conv_spatial_blocked_vars,
        padded_pool_spatial_blocked_vars,
        padded_conv_spatial_blocked_vars,
        reduction_window_blocked_vars,
        coarse_tile_local_dim_split_domains,
        direct_read_source_stick_split_domains,
        aligned_ownership_split_domains,
        restickify_padding_blocked_vars,
        qfp8wt_split_domains,
        qfp8wt_matmul_k_split_domains,
        topk_split_domains,
        scan_split_domains,
        keep_by_index_k_split_constraint,
        keep_by_index_pinned_search_space_vars,
        keep_by_index_search_adjacent_blocked_vars,
        indirect_access_split_domains,
        plain_reduction_k_split_domains,
        overlapping_window_split_domains,
        pitched_split_domains,
    ):
        result = constraint(ctx)

        forced = {s for s in result.blocked if ctx.committed_splits.get(s, 1) > 1}
        if forced:
            raise Unsupported(
                f"{ctx.op.get_name()}: blocked dim(s) "
                f"{sorted(str(s) for s in forced)} conflict with hardware "
                f"memory-span split(s) "
                f"{[(str(s), ctx.committed_splits[s]) for s in forced]} "
                f"({constraint.__name__})."
            )
        blocked |= result.blocked

        for sym, allowed in result.allowed_splits.items():
            allowed = frozenset(allowed)
            if not allowed:
                raise Unsupported(
                    f"{ctx.op.get_name()}: empty legal split domain for {sym} "
                    f"({constraint.__name__})."
                )
            if sym in allowed_splits:
                allowed &= allowed_splits[sym]
                if not allowed:
                    raise Unsupported(
                        f"{ctx.op.get_name()}: conflicting legal split domains "
                        f"for {sym} ({constraint.__name__})."
                    )
            committed_split = ctx.committed_splits.get(sym)
            if committed_split is not None and committed_split not in allowed:
                raise Unsupported(
                    f"{ctx.op.get_name()}: legal split domain for {sym} is "
                    f"{sorted(allowed)} ({constraint.__name__}), but hardware "
                    f"memory-span limit committed {committed_split}."
                )
            allowed_splits[sym] = allowed

    return ConstraintResult(blocked=blocked, allowed_splits=allowed_splits)


def _direct_read_source_dep(
    op: ComputedBuffer,
) -> tuple[MemoryDep, FixedTiledLayout] | None:
    """Recover a saved direct-read dependency without mutating the graph."""
    record = getattr(op, "_read_copy_elision_record", None)
    if record is None or not isinstance(op.data, Pointwise):
        return None

    try:
        direct_data = dataclasses.replace(op.data, inner_fn=record.direct_inner_fn)
        direct_op = ComputedBuffer(
            name=op.get_name(),
            layout=op.layout,
            data=direct_data,
            _split_size=op._split_size,
            _original_inner_fn=op._original_inner_fn,
            _original_ranges=op._original_ranges,
            _original_reduction_ranges=op._original_reduction_ranges,
        )
        source_deps = [
            dep
            for dep in op_read_writes(direct_op).reads
            if isinstance(dep, MemoryDep) and dep.name == record.source_name
        ]
        if len(source_deps) != 1:
            return None

        source = V.graph.get_buffer(record.source_name)
        if isinstance(source, TensorBox):
            source = source.data
        if isinstance(source, StorageBox):
            source = source.data
        if not isinstance(source, InputBuffer):
            return None
        layout = source.get_layout()
        if not isinstance(layout, FixedTiledLayout):
            return None
        return source_deps[0], layout
    except Exception:
        # This is an optional optimization constraint.  The final read-copy
        # elision proof remains authoritative when the saved direct form can no
        # longer be reconstructed after another IR rewrite.
        return None


def direct_read_source_stick_split_domains(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Keep a prospective direct HBM read on whole-stick core boundaries.

    Coarse tiling deliberately retains a staged copy through layout and work-
    division planning.  The staged layout can make an iteration dimension look
    freely splittable even when that same dimension is the physical stick of
    the original graph input.  Choosing such a split prevents the later,
    correctness-checked direct-read rewrite: a core cannot own four elements
    out of a 64-element stick.

    For the canonical ``(floor(v / eps), Mod(v, eps))`` representation, limit
    the saved direct-read candidate to factors that leave every core an
    integral number of complete sticks.  The post-allocation proof still checks
    full physical/logical ownership equivalence; this rule only keeps the work-
    division search from choosing a candidate that is known to be impossible.
    """
    try:
        loop_trips = 1
        for level in enclosing_loops(ctx.op):
            loop_trips *= concretize_expr(level.trip_count)
    except Exception:
        return ConstraintResult()
    if loop_trips < _MIN_SOURCE_AWARE_DIRECT_READ_TRIPS:
        return ConstraintResult()

    recovered = _direct_read_source_dep(ctx.op)
    if recovered is None:
        return ConstraintResult()
    source_dep, source_layout = recovered

    try:
        coordinates = device_coordinates(source_layout.device_layout, source_dep, None)
        eps = int(source_layout.device_layout.elems_per_stick())
    except Exception:
        return ConstraintResult()
    if not coordinates or eps <= 0:
        return ConstraintResult()

    # Only a single-dim stick has the canonical Mod(v, eps) coordinate; a multi-dim
    # stick (such as ``[.., 64, 2]``) splits across several coordinates and is left
    # to adjust_it_space_for_sticks, which keeps each stick variable whole.
    sticks = stick_dims(source_layout.device_layout)
    if len(sticks) != 1:
        return ConstraintResult()
    stick_coord = sympy.expand(coordinates[sticks[0]])
    allowed_splits: dict[Symbol, frozenset[int]] = {}
    for symbol, extent_expr in ctx.it_space.items():
        if sympy.simplify(stick_coord - sympy.Mod(symbol, eps)) != 0:
            continue
        try:
            extent = concretize_expr(extent_expr)
        except Exception:
            continue
        if extent < 1:
            continue
        allowed_splits[symbol] = frozenset(
            factor
            for factor in divisors(extent)
            if factor == 1 or (extent // factor) % eps == 0
        )

    return ConstraintResult(allowed_splits=allowed_splits)


def aligned_ownership_split_domains(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Keep every core's share of a dimension one contiguous block in codegen.

    Tensor alignment cuts a loop dimension at each boundary an operand's
    coordinates put on it, and codegen distributes the dimension's split over
    the resulting segments outermost first (``distribute_aligned_split``). A
    split that does not line up with those segments lands on an inner one and
    interleaves the owners, while the scratchpad planner still assumes
    contiguous blocks. ``x.repeat(3, 2)`` with ``x`` of shape (2, 64) reads
    ``x`` at ``Mod(d0, 2)`` over ``d0 < 6``; a 2-way split of ``d0`` gives
    core 0 output rows {0, 2, 4}, so an LX-resident consumer on the same
    division reads the wrong rows (1 and 4). Admit only the factors
    ``aligned_split_keeps_blocks`` accepts.

    A reduced dimension has a second limit. The backend splits at most one
    reduction dimension of a kernel across cores, and it counts the segments,
    which are the kernel's dimensions, not the loop they were cut from.
    ``x.reshape(-1).sum(0)`` with ``x`` of shape (2, 4) reduces over one loop
    ``d0 < 8`` that reads ``x`` at ``Mod(d0, 4)`` and ``d0 // 4``: an 8-way
    split divides both segments, and the backend rejects the kernel. For a
    reduced dimension admit only the factors that divide one segment.
    """
    tensor_deps = [*ctx.input_tds, ctx.output_td]
    accesses = [
        AlignmentAccess(td.layout.device_layout, td.dep.index) for td in tensor_deps
    ]
    try:
        alignment_inputs = build_operation_alignment_inputs(
            ctx.it_space,
            accesses,
            {symbol: (extent, 1) for symbol, extent in ctx.it_space.items()},
        )
        _, _, segments = align_tensors_pure(alignment_inputs)
    except Exception:
        # The alignment input is rebuilt ahead of codegen. Codegen reports its
        # own alignment failures; this rule only narrows splits it can prove bad.
        return ConstraintResult()

    # ``reduction_vars`` also lists the output's stick dim, which is no
    # reduction dim of the kernel: keep the loops the write does not index.
    write_vars = ctx.output_td.dep.index.free_symbols
    reduced = {v for v in ctx.reduction_vars if v not in write_vars}
    allowed_splits: dict[Symbol, frozenset[int]] = {}
    for symbol, parts in segments.items():
        if len(parts) < 2 or symbol not in ctx.it_space_adjusted:
            continue
        try:
            extent = concretize_expr(ctx.it_space_adjusted[symbol])
        except Exception:
            continue
        bases = [int(basis) for _, basis in parts]
        if math.prod(bases) != extent:
            continue
        allowed_splits[symbol] = frozenset(
            factor
            for factor in divisors(extent)
            if aligned_split_keeps_blocks(factor, bases)
            and (
                symbol not in reduced or aligned_split_segment_count(factor, bases) <= 1
            )
        )

    return ConstraintResult(allowed_splits=allowed_splits)


def coordinate_mask_blocked_vars(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Block reduction stick vars that cannot be split across cores.

    The backend cannot coordinate-mask a dim spread over cores (mirrors
    ``_get_coordinate_mask`` in codegen/superdsc.py). ``ctx.it_space`` must be
    the element-valued iteration space, since padding is defined on element
    counts.
    """
    blocked = {
        v
        for v in ctx.reduction_vars
        if v in ctx.stick_vars
        and concretize_expr(ctx.it_space[v]) % ctx.stick_vars[v] != 0
    }
    return ConstraintResult(blocked=blocked)


def conv_spatial_blocked_vars(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Block output image dims for strided convolutions.

    Splitting spatial dims produces incorrect per-core DSM addressing. Span-limit
    commitments win, handled uniformly by ``collect_work_division_constraints``.
    """
    if not config.disable_conv2d_spatial_split:
        return ConstraintResult()

    op_info = getattr(ctx.op.data, "op_info", None)
    if not isinstance(op_info, dict):
        return ConstraintResult()
    # Convs record their geometry under conv_params, pools under pool_params; the
    # same reasoning applies to both: a strided spatial split produces incorrect
    # per-core addressing.
    conv_params = op_info.get("conv_params")
    is_conv_op = isinstance(conv_params, dict)
    window_params = conv_params if is_conv_op else op_info.get("pool_params")
    if not isinstance(window_params, dict):
        return ConstraintResult()

    # Depthwise conv2d (#3510) records stride as stride_i/stride_j; forward
    # conv2d (#3284) and the pools record it as stride_h/stride_w. Accept either
    # spelling so the strided-spatial-split block covers every windowed path.
    stride_i = window_params.get("stride_i", window_params.get("stride_h", 1))
    stride_j = window_params.get("stride_j", window_params.get("stride_w", 1))
    if (stride_i or 1) <= 1 and (stride_j or 1) <= 1:
        return ConstraintResult()

    write = typing.cast(MemoryDep, next(iter(op_read_writes(ctx.op).writes)))
    # Conv blocks both output spatial dims; a strided pool only needs the
    # INNERMOST one blocked.
    spatial = list(write.ranges)[-2:] if is_conv_op else list(write.ranges)[-1:]
    blocked = {
        sym
        for sym in spatial
        if isinstance(sym, Symbol)
        and sym in ctx.it_space
        and concretize_expr(ctx.it_space[sym]) > 1
    }
    return ConstraintResult(blocked=blocked)


def padded_pool_spatial_blocked_vars(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Keep a padded pool's padded output spatial dims unsplit.

    The pad lanes are filled on chip by the backend, and a core slice that
    starts after the front pad gets its HBM start address shifted back by the
    pad.  On the bundle path that address is symbolic, and without backend
    support for shifting it the backend compiler rejects an undeclared symbol.
    A pad axis split down to fewer outputs per core than the pad, which the
    backend's own work division forbids, gives silently wrong results.  Batch
    and channel splits are unaffected.
    """
    if not isinstance(ctx.op.data, Reduction):
        return ConstraintResult()
    if ctx.op.data.reduction_type not in POOL_OPS:
        return ConstraintResult()
    op_info = getattr(ctx.op.data, "op_info", None)
    pool_params = op_info.get("pool_params") if isinstance(op_info, dict) else None
    if not isinstance(pool_params, dict):
        return ConstraintResult()
    padded = (
        int(pool_params.get("pad_h", 0)) > 0,
        int(pool_params.get("pad_w", 0)) > 0,
    )
    if not any(padded):
        return ConstraintResult()

    # The write's index vars follow the output dims [N, C, H_out, W_out] with
    # size-1 dims squeezed out, so pair the surviving dims with the vars in
    # order to find H_out/W_out without guessing from sizes.
    #
    # Fail closed: an unblocked padded split gives wrong results or a backend
    # error (see above), so when the padded vars cannot be identified the op is
    # rejected rather than left unconstrained.
    pads = (int(pool_params.get("pad_h", 0)), int(pool_params.get("pad_w", 0)))

    def _unidentified(reason: str) -> Unsupported:
        return Unsupported(
            f"{ctx.op.get_name()}: padded {ctx.op.data.reduction_type} "
            f"(pad={pads}): cannot identify its padded output spatial dims to "
            f"keep them unsplit ({reason})"
        )

    writes = list(op_read_writes(ctx.op).writes)
    if len(writes) != 1 or not isinstance(writes[0], MemoryDep):
        raise _unidentified(f"expected one MemoryDep write, got {writes}")
    write = writes[0]
    try:
        out_sizes = [int(concretize_expr(s)) for s in ctx.op.data.get_size()]
    except (TypeError, ValueError) as e:
        raise _unidentified(f"symbolic output size: {e}") from e
    surviving = [pos for pos, size in enumerate(out_sizes) if size > 1]
    write_vars = list(write.ranges)
    if len(surviving) != len(write_vars):
        raise _unidentified(
            f"{len(write_vars)} write vars for {len(surviving)} non-unit output "
            f"dims of {out_sizes}"
        )
    pos_to_var = dict(zip(surviving, write_vars))
    padded_vars: dict[Symbol, tuple[int, int]] = {}
    for pos, pad in zip((2, 3), pads):
        # A size-1 padded output dim has no var and nothing to split.
        if pad <= 0 or pos not in pos_to_var:
            continue
        var = pos_to_var[pos]
        if not isinstance(var, Symbol):
            raise _unidentified(
                f"write var {var!r} of output dim {pos} is not a Symbol"
            )
        padded_vars[var] = (out_sizes[pos], pad)
    if not config.pool_padded_spatial_split:
        return ConstraintResult(blocked=set(padded_vars))
    # With backend support, a split is legal while every core keeps more
    # outputs than the pad (1 output per core under pad 1 gave wrong results).
    return ConstraintResult(
        allowed_splits={
            var: frozenset(int(d) for d in divisors(size) if size // d > pad)
            or frozenset({1})
            for var, (size, pad) in padded_vars.items()
        }
    )


def padded_conv_spatial_blocked_vars(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Keep a padded depthwise conv's output channel and padded spatial dims unsplit.

    Same ground as ``padded_pool_spatial_blocked_vars`` for the spatial dims:
    the pad lanes are filled on chip by the backend, and a core slice that
    starts after the front pad gets its HBM start address shifted back by the
    pad; a pad axis split down to fewer outputs per core than the pad is wrong
    (the backend's own work division forbids it).

    The CHANNEL dim is blocked too, but only for a different reason: a
    channel-split padded depthwise conv reads its input slice from the wrong
    HBM address on every core past the first (channels after the first
    per-core block are garbage; verified down to a 2-way split of C=128,
    K=3, pad=1 -- correct at pad=0 and correct unsplit at any C).  The pool
    datapath splits channels under padding fine, so the defect is specific to
    the depthwise conv's per-core input addressing in the backend.  Block the
    split here until that is fixed; an unpadded conv keeps its full split
    domain.  Batch splits are unaffected.
    """
    if not isinstance(ctx.op.data, Reduction):
        return ConstraintResult()
    if ctx.op.data.reduction_type != DEPTHWISE_CONV2D_OP:
        return ConstraintResult()
    op_info = getattr(ctx.op.data, "op_info", None)
    conv_params = op_info.get("conv_params") if isinstance(op_info, dict) else None
    if not isinstance(conv_params, dict):
        return ConstraintResult()
    pads = (
        int(conv_params.get("pad_i", 0)),
        int(conv_params.get("pad_j", 0)),
    )
    if not any(pads):
        return ConstraintResult()

    # The write's index vars follow the output dims with size-1 dims squeezed
    # out -- [N, C, H_out, W_out] for a conv2d, [N, C, W_out] for a conv1d --
    # so pair the surviving dims with the vars in order to find the channel
    # and spatial dims without guessing from sizes.
    #
    # Fail closed, as padded_pool_spatial_blocked_vars does: an unblocked split
    # of these dims gives wrong results, so when they cannot be identified the
    # op is rejected rather than left unconstrained.
    def _unidentified(reason: str) -> Unsupported:
        return Unsupported(
            f"{ctx.op.get_name()}: padded {DEPTHWISE_CONV2D_OP} (pad={pads}): "
            f"cannot identify its channel and padded spatial dims to keep them "
            f"unsplit ({reason})"
        )

    writes = list(op_read_writes(ctx.op).writes)
    if len(writes) != 1 or not isinstance(writes[0], MemoryDep):
        raise _unidentified(f"expected one MemoryDep write, got {writes}")
    write = writes[0]
    try:
        out_sizes = [int(concretize_expr(s)) for s in ctx.op.data.get_size()]
    except (TypeError, ValueError) as e:
        raise _unidentified(f"symbolic output size: {e}") from e
    if len(out_sizes) not in (3, 4):
        raise _unidentified(f"expected a rank-3 or rank-4 output, got {out_sizes}")
    surviving = [pos for pos, size in enumerate(out_sizes) if size > 1]
    write_vars = list(write.ranges)
    if len(surviving) != len(write_vars):
        raise _unidentified(
            f"{len(write_vars)} write vars for {len(surviving)} non-unit output "
            f"dims of {out_sizes}"
        )
    pos_to_var = dict(zip(surviving, write_vars))
    # The channel dim (position 1) is blocked under any pad, spatial dims only
    # where that axis carries the pad.  A conv1d has no height axis: its only
    # spatial output is the width, pad_j, in the last position.
    if len(out_sizes) == 4:
        # (position, pad) per spatial axis: H at 2, W at 3.
        padded_axes: list[tuple[int, int]] = [(2, pads[0]), (3, pads[1])]
    else:
        # Rank-3 conv1d output [N, C, W_out]: the width, pad_j, is last.
        padded_axes = [(2, pads[1])]
    blocked: set[Symbol] = set()
    for pos in [1] + [pos for pos, pad in padded_axes if pad > 0]:
        # A size-1 dim has no var and nothing to split.
        if pos not in pos_to_var:
            continue
        var = pos_to_var[pos]
        if not isinstance(var, Symbol):
            raise _unidentified(
                f"write var {var!r} of output dim {pos} is not a Symbol"
            )
        blocked.add(var)
    return ConstraintResult(blocked=blocked)


def reduction_window_blocked_vars(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Keep pooling and convolution kernel windows local to each core."""

    if not isinstance(ctx.op.data, Reduction):
        return ConstraintResult()
    op = ctx.op.data.reduction_type
    if op in POOL_OPS:
        window_dims = ctx.reduction_vars
    elif op == CONV2D_FWD_OP:
        op_info = getattr(ctx.op.data, "op_info", None)
        conv_params = (
            op_info.get("conv_params", {}) if isinstance(op_info, dict) else {}
        )
        kernel_dims = sum(
            int(conv_params.get(name, 1)) > 1 for name in ("kernel_h", "kernel_w")
        )
        window_dims = ctx.reduction_vars[-kernel_dims:] if kernel_dims else []
    elif op == DEPTHWISE_CONV2D_OP:
        # The kernel window is what depthwise reduces over: the reduction vars
        # absent from the output index. Position in ``reduction_vars`` cannot
        # select it -- the output's stick dim (channel) is listed there too,
        # ahead of kh/kw. SuperDSC rejects a ki/kj split for every conv, and
        # the scheduler transport cannot carry one (the input read indexes the
        # output position; window offsets live in conv_params), so an unblocked
        # window split would be scored here and silently dropped before codegen.
        write_vars = ctx.output_td.dep.index.free_symbols
        window_dims = [v for v in ctx.reduction_vars if v not in write_vars]
    else:
        return ConstraintResult()

    return ConstraintResult(blocked=set(window_dims))


# Set on an operation whose coarse tiling and core division were chosen by one
# solver, together. It exempts the op from
# :func:`coarse_tile_local_dim_split_domains`, whose pin guards against
# *independent* per-op choosers -- see that function -- on the same ground as
# the user ``work_div`` hint exemption there. Keyed on the op rather than a
# config flag: the greedy passes run on the same graph and stay pinned, and an
# op the hint pass tiled is in its loop before the menu is enumerated, so
# its candidates respect the pin. Written by ``coarse_tiling.apply_tilings`` on
# each op it tiles or adds to a nest, and never cleared: nothing
# after scratchpad planning re-derives a work division, so its lifetime is the
# rest of the compile.
JOINT_TILING_AND_DIVISION_ATTR = "_work_division_chosen_with_tiling"


def _hinted_work_div_syms(ctx: WorkDivConstraintContext) -> set[Symbol]:
    """Symbols in ``ctx.it_space`` that carry an explicit user ``work_div`` hint.

    Mirrors ``_resolve_work_div_hint``'s name->symbol resolution
    (work_division.py) so a dim the user explicitly asked to split can be
    recognized here too, without importing work_division.py itself (it
    imports this module, so importing back would be circular). Kept as a
    plain set of symbols, not a split-count dict: this function only needs
    to know which symbols to leave unpinned -- the actual requested split
    value is validated and applied later, by work_division.py's own
    ``_apply_user_hint``.
    """
    dim_to_split: dict[str, int] = {}
    for _, hint_dict in sorted(get_op_hints(ctx.op).items()):
        dim_to_split.update(hint_dict.get("work_div") or {})
    if not dim_to_split:
        return set()

    loop_var_dims = getattr(ctx.op, "work_div_loop_info", {})
    hinted: set[Symbol] = set()
    for name in dim_to_split:
        for sym in ctx.it_space:
            if name in loop_var_dims.get(sym, []):
                hinted.add(sym)
                break
    return hinted


def coarse_tile_local_dim_split_domains(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Pin every coarse-tile-local dim's work-division split to 1, on every op.

    ``allowed_splits`` values are core-partition *counts* (legal divisors of
    a dim's extent), not the extent itself -- ``multi_dim_iteration_space_split``
    (work_division.py) initializes every dim's split to 1 by default, meaning
    "one partition covers the dim's full extent, walked serially inside the
    op's own loop" (see ``TensorWorkDivision.work_slices``'s docstring in
    ``op_spec.py``). A coarse-tile-local dim's extent is already the correct
    per-tile size decided by coarse_tile.py's own loop nest; work_division
    must never fragment it further across cores, or two ops in the same
    fused loop body could disagree about which core owns which slice of that
    dim (``committed_splits``/ownership is keyed by split count, so a split
    other than the deliberate, uniform value of 1 breaks that agreement).
    ``work_distribution`` and the joint solve divide each op in the graph
    independently, so without this pin an op's own greedy, size-priority core
    search (``_default_split`` -> ``multi_dim_iteration_space_split``) could
    otherwise choose a split > 1 for a dim that must stay whole -- confirmed
    by a minimal B+H coarse-tiled matmul repro producing stale cross-tile
    data when that happened.

    ``coarse_tile.py`` records, for every op it tiles, which dims each loop level
    tiles (``LoopMember``, held by the loop nodes once they are built and read
    through ``enclosing_loops``). ``loop_tiled_dims``/``loop_tiled_reduction_dims``
    name tiled dims by *raw position into ``op.data.ranges``/``reduction_ranges``*.
    ``loop_tiled_dims`` is the source: an access's per-trip advance (the index's
    loop-variable coefficient) says nothing about whether the op's own dim is
    tiled, so it could not be used to keep a tiled dim whole.
    ``loop_tiled_dims`` has no such caveat where it is *computed* (both the
    self-planning path and generated-copy construction derive it from the
    op's own ranges), but it can be *inherited* un-remapped by nodes inserted
    after coarse tiling planned the loop group (``insert_restickify``,
    ``_make_combine_buffer``), so ``pin()`` skips positions outside
    ``ctx.op``'s own space rather than trusting them.

    Each raw position is translated to an ``ctx.it_space`` symbol via
    ``ctx.op``'s own raw->squeezed table (mirroring
    ``_raw_to_squeezed_pos``'s convention -- squeezed index ``i`` names
    symbol ``d{i}``),
    rather than an independent survivor-count walk that silently assumes
    the raw numbering already matches ``ctx.op.data.ranges`` (that
    assumption is what this function's docstring above documents as
    trustworthy now, but the translation step itself must still go through
    the table rather than being conflated with squeezed indices directly).

    The symbol built from ``d{i}`` MUST use ``sympy_index_symbol`` (the same
    constructor ``coarse_tile.py`` uses everywhere it builds a ``d{i}``
    iteration symbol, e.g. its ``sizing_symbol``/``symbol`` locals), not a
    plain ``sympy.Symbol`` -- ``sympy_index_symbol`` stamps extra assumptions
    (``integer=True`` etc.) that make its symbols compare unequal to a
    plain ``Symbol`` of the same name despite printing identically. Every
    key in ``ctx.it_space`` is a ``sympy_index_symbol``, so a plain
    ``Symbol(f"d{squeezed}")`` here silently fails every ``sym not in
    ctx.it_space`` check and ``pin()`` never sets anything -- confirmed by
    direct trace: for ``buf0``, ``sym`` printed as ``d0`` and
    ``ctx.it_space`` printed as ``{d0: 2, ...}``, yet ``sym not in
    ctx.it_space`` was ``True``. This was the actual reason this
    constraint never forced any split, for any op, since it was written --
    the coordinate-space/copy-op issues above are real but were never the
    thing silently defeating this function; a mismatched ``Symbol``
    constructor was.

    ``loop_tiled_reduction_dims`` can be non-empty on an op whose own
    ``data`` is a ``Pointwise`` with no ``reduction_ranges`` at all: a
    reduction combine op (``_make_combine_buffer``, coarse_tile.py)
    deliberately inherits ``loop_tiled_reduction_dims`` verbatim from the
    ``Reduction`` op it combines into, purely so the scheduler places it in
    the same ``CountedLoopSchedulerNode`` -- the reduction dim has already
    been reduced away and does not exist in the combine op's own iteration
    space, so there is nothing of that dim left to pin here. Guard on
    ``ctx.op.data`` actually exposing ``reduction_ranges`` before indexing
    into it, rather than assuming a non-empty ``loop_tiled_reduction_dims``
    implies one exists.
    """
    if not is_looped(ctx.op):
        return ConstraintResult()
    levels = enclosing_loops(ctx.op)

    if getattr(ctx.op, JOINT_TILING_AND_DIVISION_ATTR, False):
        return ConstraintResult()  # see JOINT_TILING_AND_DIVISION_ATTR

    raw_to_squeezed = _raw_to_squeezed_pos(ctx.op)
    hinted_syms = _hinted_work_div_syms(ctx)

    def pin(raw_pos: int, ranges: typing.Sequence[Expr], raw_base: int = 0) -> None:
        # `raw_pos` is in loop_tiled_dims' raw numbering: output positions index
        # data.ranges, reduction positions are offset by len(data.ranges), which
        # the caller passes as raw_base.
        #
        # The extent is looked up here, not by the caller, so an inherited
        # position past this op's own rank is skipped by the guards below instead
        # of raising IndexError -- a restickify carrying its consumer's position 3
        # from a 4-D space, with 3-D ranges of its own, did exactly that. Skipping
        # matches pass_utils._excess_batch_vars and is right on the merits: such a
        # node reports no tiled dims of its own either, so there is nothing of
        # that dim in its space to pin.
        local_pos = raw_pos - raw_base
        if local_pos >= len(ranges):
            return
        squeezed = raw_to_squeezed.get(raw_pos)
        if squeezed is None:
            return
        extent = ranges[local_pos]
        sym = sympy_index_symbol(f"d{squeezed}")
        if sym not in ctx.it_space:
            return
        if sym in hinted_syms:
            # The user explicitly asked (via spyre_hint(work_div=...)) to
            # split this coarse-tile-local dim. Leave it unpinned here and
            # let work_division.py's _apply_user_hint validate and apply the
            # requested split -- it already checks divisibility, core
            # budget, and consistency with every OTHER constraint's
            # allowed_splits/blocked, so deferring to it does not reopen the
            # unhinted-greedy-search hazard this function otherwise guards
            # against for the remaining, un-hinted coarse-tile-local dims.
            return
        assert concretize_expr(extent) == concretize_expr(ctx.it_space[sym]), (
            f"{ctx.op.get_name()}: tiled-dim extent {extent} for {sym} "
            f"disagrees with its iteration-space extent {ctx.it_space[sym]}."
        )
        # allowed_splits values are core-partition COUNTS (divisors of the
        # dim's extent), not the extent itself -- work_division.py's
        # splits[var] defaults to 1 for every dim, meaning "one partition
        # covers the dim's full extent, walked serially inside the op's own
        # loop" (see TensorWorkDivision.work_slices' docstring). Pinning to
        # {1} is what forces work_division to leave this coarse-tile-local
        # dim whole rather than fragmenting it across cores -- every sibling
        # constraint in this file (qfp8wt_split_domains,
        # qfp8wt_matmul_k_split_domains, topk_split_domains,
        # indirect_access_split_domains) uses the same frozenset({1}) idiom.
        # Pinning to the extent itself (the old code here) asks
        # work_division for a split count equal to the dim's size, which
        # fails outright once that exceeds max_cores.
        allowed_splits[sym] = frozenset({1})

    allowed_splits: dict[Symbol, frozenset[int]] = {}
    output_ranges = ctx.op.data.ranges
    for level in levels:
        for pos in level.tiled_dims:
            pin(pos, output_ranges)

    n_output_dims = len(output_ranges)
    reduction_ranges = getattr(ctx.op.data, "reduction_ranges", None)
    if reduction_ranges is not None:
        for level in levels:
            for pos in level.tiled_reduction_dims:
                pin(n_output_dims + pos, reduction_ranges, raw_base=n_output_dims)

    return ConstraintResult(allowed_splits=allowed_splits)


def restickify_padding_blocked_vars(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Keep an unaligned restickify stick dimension on one core."""

    if (
        not isinstance(ctx.op.data, Pointwise)
        or len(ctx.input_tds) != 1
        or not is_restickify_coords(
            ctx.input_tds[0].device_coords, ctx.output_td.device_coords
        )
    ):
        return ConstraintResult()

    padded = {
        dim
        for dim, stick_size in ctx.stick_vars.items()
        if concretize_expr(ctx.it_space[dim]) % stick_size
    }
    return ConstraintResult(blocked=padded)


def _has_ea_tensor(
    tds: "list[TensorDep]", eas: "frozenset[ElementArrangement]"
) -> bool:
    """True if any tensor's device layout carries one of ``eas``.

    Layouts without an ``element_arrangement`` (the plain, non-EA case) simply
    do not match.
    """
    return any(
        hasattr(td.layout.device_layout, "element_arrangement")
        and td.layout.device_layout.element_arrangement in eas
        for td in tds
    )


def has_qfp8wt_tensor(tds: "list[TensorDep]") -> bool:
    """True if any tensor carries the QFP8WT (2D stick) element arrangement."""
    return _has_ea_tensor(tds, frozenset({ElementArrangement.QFP8WT}))


def has_staggered_ea_tensor(tds: "list[TensorDep]") -> bool:
    """True if any tensor carries a staggered EA (``FP32_TO_DL16`` / ``DL16_TO_FP32``)."""
    return _has_ea_tensor(tds, STAGGERED_EAS)


def _qfp8wt_unsplittable_coords(td: "TensorDep") -> list[Expr]:
    """The batch dims are returned too. Splitting one gives wrong results on
    device: with a [2, 12, 128, 128] weight written by qfp8wt in 12 head slices
    and read by batchmatmulfp8 in 4, only the first head of each read slice is
    correct, while the same graph on one core is exact.

    TODO: this pin is a workaround. The fix is to adjust the strides to reflect
    the 2D stick layout, which is not currently represented in the tensor's
    device_size; that would make the per-core addressing correct and let the
    pin be dropped.
    """
    if len(td.layout.size) <= 2:
        return [td.device_coords[-2]]
    return list(td.device_coords)


def qfp8wt_split_domains(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Restrict QFP8WT tensors' second stick dimension and batch dims to split=1.

    QFP8WT uses a 2D stick layout (2x64 elements, 128 bytes); both stick dims
    must stay atomic 128-byte units, so any iteration var indexing the second
    stick coordinate of the matmul kernel tensor (second input) or the output
    has the singleton legal domain ``{1}``. So does any var indexing one of the
    tensor's batch dims (see ``_qfp8wt_unsplittable_coords``).
    """
    all_tds = ctx.input_tds + [ctx.output_td]
    if not has_qfp8wt_tensor(all_tds):
        return ConstraintResult()

    allowed_splits: dict[Symbol, frozenset[int]] = {}

    if len(ctx.input_tds) > 1:
        kernel_td = ctx.input_tds[1]
        if len(kernel_td.device_coords) > 1 and has_qfp8wt_tensor([kernel_td]):
            for coord in _qfp8wt_unsplittable_coords(kernel_td):
                for var in coord.free_symbols:
                    if isinstance(var, Symbol):
                        allowed_splits[var] = frozenset({1})

    if len(ctx.output_td.device_coords) > 1 and has_qfp8wt_tensor([ctx.output_td]):
        for coord in _qfp8wt_unsplittable_coords(ctx.output_td):
            for var in coord.free_symbols:
                if isinstance(var, Symbol):
                    allowed_splits[var] = frozenset({1})

    return ConstraintResult(allowed_splits=allowed_splits)


def qfp8wt_matmul_k_split_domains(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Restrict reduction K to split=1 for QFP8WT / staggered-EA batchmatmul.

    Splitting K would require partial-sum accumulation across cores, which the
    QFP8WT matmul kernel does not support.

    The same restriction applies when an operand carries a staggered EA
    (``FP32_TO_DL16`` / ``DL16_TO_FP32``): those layouts reorder elements
    *within a stick* along the contraction (K) axis, so a K-split hands each
    core a strided slice of the staggered operand that the matmul's K-fast
    cohort accumulation mis-addresses -- silent wrong results.
    """
    if not isinstance(ctx.op.data, Reduction):
        return ConstraintResult()
    if ctx.op.data.reduction_type not in (BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP):
        return ConstraintResult()

    all_tds = ctx.input_tds + [ctx.output_td]
    if not (has_qfp8wt_tensor(all_tds) or has_staggered_ea_tensor(all_tds)):
        return ConstraintResult()

    return ConstraintResult(
        allowed_splits={v: frozenset({1}) for v in ctx.reduction_vars}
    )


def legal_topk_k_splits(k: int) -> frozenset[int]:
    """Core counts that split ``k`` topk results with at most four per core.

    Shared by the topk and keep_by_index constraints and by ``spyre_topk``,
    which pads an unsplittable search dim up to a size this accepts.
    """
    return frozenset(
        split
        for split in divisors(k)
        if split <= config.sencores and k // split <= TOPK_MAX_K_PER_CORE
    )


def _topk_output_k_var(ctx: WorkDivConstraintContext) -> Symbol | None:
    """Return TopK k var, absent from every input index expression."""
    input_vars = {
        var
        for td in ctx.input_tds
        for var in td.dep.index.free_symbols
        if isinstance(var, Symbol)
    }
    output_vars = {
        var for var in ctx.output_td.dep.index.free_symbols if isinstance(var, Symbol)
    }
    candidates = output_vars - input_vars
    return next(iter(candidates)) if len(candidates) == 1 else None


def topk_split_domains(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Restrict TopK K-splits to factors within the per-core result limit.

    The reduction/search axes stay unsplit. Expose every divisor of the output
    K axis that fits within ``SENCORES`` and leaves at most
    ``TOPK_MAX_K_PER_CORE`` results per core.
    """
    if (
        not isinstance(ctx.op.data, Reduction)
        or ctx.op.data.reduction_type not in TOPK_OPS
    ):
        return ConstraintResult()

    allowed_splits = {var: frozenset({1}) for var in ctx.reduction_vars}
    k_var = _topk_output_k_var(ctx)
    if k_var is None:
        return ConstraintResult(allowed_splits=allowed_splits)

    k_size = concretize_expr(ctx.it_space[k_var])
    legal_k_splits = legal_topk_k_splits(k_size)
    if not legal_k_splits:
        raise Unsupported(
            f"topk(k={k_size}): no divisor within {config.sencores} cores gives "
            f"k_per_core <= {TOPK_MAX_K_PER_CORE}."
        )
    allowed_splits[k_var] = legal_k_splits
    return ConstraintResult(allowed_splits=allowed_splits)


def scan_split_domains(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Keep the scanned dim of an ``ir.Scan`` whole on one core.

    A prefix scan carries state along its dim, and the backend does not combine
    partial scans across cores. The scan var is present in the output index, so
    it is not in ``ctx.reduction_vars`` (the set ``topk_split_domains`` pins);
    ``find_scan_var`` names it directly.
    """
    if not is_scan(ctx.op):
        return ConstraintResult()
    sym = find_scan_var(ctx.op)
    if sym not in ctx.it_space:
        raise Unsupported(
            f"{ctx.op.get_name()} (scan): scan symbol {sym} is not in the "
            f"iteration space {list(ctx.it_space)}"
        )
    return ConstraintResult(allowed_splits={sym: frozenset({1})})


def _keep_by_index_axes(ctx: WorkDivConstraintContext) -> set[Symbol] | None:
    """Return the index-only K axes of a keep_by_index / mask_by_index op."""
    if not (
        isinstance(ctx.op.data, Reduction)
        and ctx.op.data.reduction_type in INDEX_MASKING_OPS
    ):
        return None
    writes = op_read_writes(ctx.op).writes
    if not writes:
        return None
    iteration_vars = set(ctx.it_space)
    output_vars = {
        sym
        for sym in next(iter(writes)).index.free_symbols
        if isinstance(sym, Symbol) and sym in iteration_vars
    }
    # The indices input is the one that introduces K, a symbol absent from the
    # values/output index. This is structural rather than name-based: argument
    # names are scheduler-generated and therefore not a stable identifier.
    index_vars = set().union(
        *(
            {
                sym
                for sym in td.dep.index.free_symbols
                if isinstance(sym, Symbol) and sym in iteration_vars
            }
            for td in ctx.input_tds
            if td.dep.index.free_symbols & (iteration_vars - output_vars)
        )
    )
    if not index_vars:
        index_vars = set(ctx.reduction_vars)
    return index_vars - output_vars


def keep_by_index_k_split_constraint(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Pin index-only K to the smallest split that leaves at most four results/core."""
    axes = _keep_by_index_axes(ctx)
    if axes is None:
        return ConstraintResult()
    allowed_splits = {}
    for axis in axes:
        size = concretize_expr(ctx.it_space[axis])
        legal = legal_topk_k_splits(size)
        if not legal:
            raise Unsupported(
                f"keep_by_index(k={size}): no divisor within {config.sencores} "
                f"cores gives k_per_core <= {_MAX_K_PER_CORE}."
            )
        allowed_splits[axis] = frozenset({min(legal)})
    return ConstraintResult(allowed_splits=allowed_splits)


def _keep_by_index_search_axis(ctx: WorkDivConstraintContext) -> Symbol | None:
    """The iteration symbol of the keep/mask_by_index full-search output axis.

    The search axis is the simplest output device coordinate absent from the
    semantic indices operand. A broadcast indices input can omit unrelated
    output/batch axes, so select one simplest such coordinate rather than every
    absent symbol. Returns ``None`` for a non-index-masking op or when no such
    axis exists.
    """
    if (
        not (
            isinstance(ctx.op.data, Reduction)
            and ctx.op.data.reduction_type in INDEX_MASKING_OPS
        )
        or len(ctx.input_tds) < 2
    ):
        return None
    index_coords = ctx.input_tds[1].device_coords
    candidates = [
        coord
        for coord in ctx.output_td.device_coords
        if coord.free_symbols and not any(coord.equals(index) for index in index_coords)
    ]
    if not candidates:
        return None
    search_coord = min(
        candidates, key=lambda coord: (len(coord.free_symbols), str(coord))
    )
    return next(
        (axis for axis in ctx.it_space if axis in search_coord.free_symbols), None
    )


def keep_by_index_pinned_search_space_vars(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Keep the keep_by_index full-search output axis whole on each core."""
    search_axis = _keep_by_index_search_axis(ctx)
    return (
        ConstraintResult(allowed_splits={search_axis: frozenset({1})})
        if search_axis is not None
        else ConstraintResult()
    )


def keep_by_index_search_adjacent_blocked_vars(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Block the output dim that encloses a multi-stick keep_by_index search axis.

    keep_by_index masks each output search position by comparing its search
    coordinate against the K selected indices, and the datapath sweeps the whole
    search axis on each core as one unit. When the search axis is wider than one
    stick, splitting the output dim laid out immediately outside it -- the dim
    whose sweep the search axis is nested inside -- across cores corrupts that
    sweep: each core then compares only the first stick's worth of search
    positions, so kept values beyond the first stick come back as the fill value
    -- silently wrong (~1.5-2.4% of a 6x17x4x128 dim-3 keep_by_index) and a
    backend-compiler abort at some core counts. This is independent of
    co-optimization: the plain work-division pass hits it too whenever it happens
    to split that dim. The leading and other batch dims split correctly, so only
    the enclosing dim is blocked, and only when the search axis spans more than
    one stick (a single-stick search has no second stick to drop). Both split
    enumerators consume this.

    The enclosing dim is identified by stride rather than device-coordinate
    adjacency: it is the output-index symbol whose coefficient equals the search
    axis's coefficient times its extent (the dim one memory level out from
    search). This is stable across the stickified layout, where a multi-stick
    search axis itself decomposes into two device coordinates.
    """
    search_axis = _keep_by_index_search_axis(ctx)
    if search_axis is None:
        return ConstraintResult()

    # A search axis no wider than one stick has no second stick to drop, so the
    # datapath sweep is split-safe -- leave those parallel. stick_vars maps each
    # stick dim to its elements-per-stick, so the entry must be looked up by the
    # search axis: an op can have several stick vars (one per operand stick dim,
    # two for a QFP8WT 2D stick) inserted in tensor-dep order, and reading an
    # arbitrary one compares this axis's extent against an unrelated operand's
    # stick width -- which fails *open* into the wrong-code path above whenever
    # that operand's stick is wider. When the search axis is not a stick dim at
    # all, "spans more than one stick" does not apply and we block conservatively.
    search_extent = concretize_expr(ctx.it_space[search_axis])
    elems_per_stick = ctx.stick_vars.get(search_axis)
    if elems_per_stick is not None and search_extent <= elems_per_stick:
        return ConstraintResult()

    write_index = ctx.output_td.dep.index
    search_coeff = write_index.coeff(search_axis)
    if search_coeff == 0:
        return ConstraintResult()
    enclosing_coeff = search_coeff * search_extent
    blocked = {
        v
        for v in ctx.it_space
        if v != search_axis and write_index.coeff(v) == enclosing_coeff
    }
    return ConstraintResult(blocked=blocked)


_STRUCTURED_REDUCTION_TYPES: frozenset[str] = frozenset(
    {
        BATCH_MATMUL_OP,
        BATCH_MATMUL_FP8_OP,
        CONV2D_FWD_OP,
        DEPTHWISE_CONV2D_OP,
        *INDEX_MASKING_OPS,
        *TOPK_OPS,
        *POOL_OPS,
    }
)


def plain_reduction_k_split_domains(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Apply backend constraints on plain reduction K-splits.

    Multi-axis plain reductions: pin all reduction vars to split=1. The
    backend supports at most one split reduction dimension per op, and
    combining partial results across cores for arbitrary plain reduction
    types is not validated on the ordinary (non-sharded) path, so the
    frontend blocks them there. The shard-ring path is the validated
    exception (#6984): a cross-shard ring reduction combines partials
    across cores with every other reduction axis reduced shard-locally
    first (see the shard_ring_reduction branch below).

    Single-axis plain reductions: unconstrained — all types may K-split.

    Structured reductions (matmul, conv, topk, pool) have their own blocking
    or combine rules and are excluded via _STRUCTURED_REDUCTION_TYPES.
    """
    if not isinstance(ctx.op.data, Reduction):
        return ConstraintResult()
    if ctx.op.data.reduction_type in _STRUCTURED_REDUCTION_TYPES:
        return ConstraintResult()
    # A cross-shard reduction over the ring (sharded_hbm) splits exactly its
    # pinned shard dim, which is a reduction var, and nothing else. That is
    # the single split reduction dim the backend supports; keep every other
    # reduction var unsplit.
    if getattr(ctx.op, "shard_ring_reduction", False):
        pinned = set(getattr(ctx.op, "shard_pinned_splits", {}) or {})
        return ConstraintResult(
            allowed_splits={
                v: frozenset({1}) for v in ctx.reduction_vars if v not in pinned
            }
        )
    # Multi-axis: backend supports at most one split reduction dim.
    if len(ctx.reduction_vars) > 1:
        return ConstraintResult(
            allowed_splits={v: frozenset({1}) for v in ctx.reduction_vars}
        )
    return ConstraintResult()


def indirect_access_split_domains(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Keep indirect shared-data and unsafe partial-stick dims unsplit, and limit an
    index entry dim to per-core entry counts the backend accepts.

    A gather value table and scatter destination have one shared base on every
    core. Their data dims must therefore stay at split=1. A partial index stick
    also stays unsplit. Other index-entry dims remain available for multicore
    work.
    """
    allowed: dict[Symbol, frozenset[int]] = {
        sym: frozenset({1}) for sym in indirect_forbidden_split_syms(ctx.op)
    }
    # An index entry dim divided by entries: the backend needs each core's
    # entries along the split stick to divide the index stick size or be a
    # multiple of it, unless the whole index fits in one stick.
    for sym, eps in indirect_index_entry_stick_sizes(ctx.op).items():
        if sym in allowed or sym not in ctx.it_space:
            continue
        entries = concretize_expr(ctx.it_space[sym])
        allowed[sym] = frozenset(
            factor
            for factor in divisors(entries)
            if factor == 1
            or entries <= eps
            or eps % (entries // factor) == 0
            or (entries // factor) % eps == 0
        )
    return ConstraintResult(allowed_splits=allowed)


def _ordered_affine_coordinate_terms(
    coordinate: Expr, ranges: dict[Symbol, int]
) -> list[tuple[int, int, Symbol]] | None:
    """Affine terms in the inner-to-outer order used by normalize_coordinates.

    For an affine term, normalize_coordinates sorts by its step (``num``),
    then its iteration range (``mod``). Return None when that ordering cannot
    be determined for the whole coordinate.
    """
    # A slice before unfold adds a constant base offset. It changes where the
    # read starts, but not the stride ratio or the overlap between loop vars.
    _, variable_part = coordinate.as_coeff_Add()
    terms = []
    for term, coeff in variable_part.as_coefficients_dict().items():
        if not isinstance(term, Symbol) or term not in ranges or coeff <= 0:
            return None
        if ranges[term] > 1:
            terms.append((int(coeff), ranges[term], term))
    terms.sort(key=lambda t: (t[0], t[1], str(t[2])))
    return terms


def overlapping_coordinate_extents(
    coordinate: Expr, ranges: dict[Symbol, int]
) -> dict[Symbol, tuple[int, Symbol]]:
    """Overlapped variables of one device coordinate.

    A coordinate whose variables sweep overlapping element ranges, such as
    ``2*w + k`` with ``k`` in ``[0, 4)`` from ``x.unfold(dim, 4, 2)``, has no
    nested-dimension form. ``normalize_coordinates`` (views.py) splits the
    device dimension by stride ratio, so ``k`` gets a device dimension of size
    ``2`` while it iterates over ``4`` values. The backend lays every dimension
    out by its iteration extent, so with ``k`` sweeping 4 values and ``w``
    sweeping several on one core, ``w`` -- and every dimension outside it -- is
    addressed with ``4/2`` times its real stride (issue #5347).

    Returns ``{inner: (size, outer)}`` for every term whose range exceeds the
    device dimension ``size`` that ``normalize_coordinates`` gives it (same
    ``(num, mod)`` term order), ``outer`` being the term it overlaps.
    Coordinates with a non-linear term (``floor``, ``Mod``), or whose strides
    do not nest, are not analysed.
    """
    terms = _ordered_affine_coordinate_terms(coordinate, ranges)
    if terms is None:
        return {}
    overlaps: dict[Symbol, tuple[int, Symbol]] = {}
    for (step, extent, var), (next_step, _, outer) in zip(terms, terms[1:]):
        if next_step % step:
            return {}
        size = next_step // step
        if extent > size:
            overlaps[var] = (size, outer)
    return overlaps


def _moves_coordinate(coordinate: Expr, var: Symbol, extent: int) -> bool:
    """Whether ``var`` changes ``coordinate`` (``floor(c/64)`` with ``c < 64`` does not)."""
    others = {v: 0 for v in coordinate.free_symbols if v != var}
    base = coordinate.xreplace(others)
    return extent > 1 and base.xreplace({var: 0}) != base.xreplace({var: extent - 1})


def overlapping_window_split_domains(
    ctx: WorkDivConstraintContext,
) -> ConstraintResult:
    """Split an overlapping (unfold-style) read so no core sweeps an overlap.

    See ``overlapping_coordinate_extents``. Either of two divisions makes the
    in-core addressing exact:

    - the overlapped (window) variable keeps at most its device-dimension size
      on each core (``x.unfold(0, 3, 1)``'s window variable is split three
      ways); SuperDSC then emits that dimension with a negative backGap so its
      layout extent is the physical one, and the per-core start address carries
      the overlap;
    - or, when the window variable is reduced (``unfold(...).sum(-1)``) and so
      cannot be split across cores, every core gets a single value of the
      overlapping outer variable and of every variable on a device dimension
      outside it, so the inflated outer strides are never applied.

    A core budget too small for the required split surfaces as an Unsupported
    domain conflict rather than a kernel that reads the wrong rows. Pooling and
    convolution reads realize their windows through dedicated SDSC fields and
    are left alone.
    """
    # Convolution and pooling use dedicated window fields in SuperDSC. Other
    # structured reductions still use ordinary coordinates for their inputs.
    if isinstance(ctx.op.data, Reduction) and ctx.op.data.reduction_type in {
        CONV2D_FWD_OP,
        DEPTHWISE_CONV2D_OP,
        *POOL_OPS,
    }:
        return ConstraintResult()
    ranges = {
        v: int(concretize_expr(e))
        for v, e in ctx.it_space.items()
        if not getattr(e, "free_symbols", None)
    }
    symbolic_vars = ctx.it_space.keys() - ranges.keys()
    caps: dict[Symbol, int] = {}
    pinned: set[Symbol] = set()
    for td in ctx.input_tds:
        coords = td.device_coords
        for axis, coordinate in enumerate(coords[:-1]):
            coord_terms = coordinate.as_coeff_Add()[1].as_coefficients_dict()
            coord_ranges = ranges
            if symbolic_vars & coordinate.free_symbols:
                # An inner symbolic extent can grow past its stride-ratio box
                # at runtime. A symbolic outer extent does not affect that
                # ratio, provided it is unambiguously the outermost term.
                terms = [
                    (int(coeff), term)
                    for term, coeff in coord_terms.items()
                    if isinstance(term, Symbol)
                    and term in ctx.it_space
                    and coeff.is_Integer
                    and coeff > 0
                ]
                terms.sort(key=lambda term: term[0])
                loop_vars = coordinate.free_symbols & ctx.it_space.keys()
                if len(loop_vars) > 1 and {var for _, var in terms} != loop_vars:
                    raise Unsupported(
                        f"{ctx.op.get_name()}: symbolic read coordinate "
                        f"{coordinate} cannot be divided safely"
                    )
                if len(terms) > 1:
                    outer_step, outer_var = terms[-1]
                    if any(var in symbolic_vars for _, var in terms[:-1]) or (
                        outer_var in symbolic_vars and terms[-2][0] == outer_step
                    ):
                        raise Unsupported(
                            f"{ctx.op.get_name()}: symbolic overlapping read "
                            f"coordinate {coordinate} cannot be divided safely"
                        )
                    if outer_var in symbolic_vars:
                        coord_ranges = {**ranges, outer_var: 2}
            ordered_terms = _ordered_affine_coordinate_terms(coordinate, coord_ranges)
            overlaps = overlapping_coordinate_extents(coordinate, coord_ranges)
            for var, (size, outer) in overlaps.items():
                if var in ctx.reduction_vars and outer in symbolic_vars:
                    raise Unsupported(
                        f"{ctx.op.get_name()}: reduced overlapping read "
                        f"requires a concrete outer extent for {outer}"
                    )
                caps[var] = min(size, caps.get(var, size))
                if var in ctx.reduction_vars:
                    pinned.add(outer)
                    # Pin only terms after this window in the same ordered
                    # coordinate. Equal coefficients can describe different
                    # nesting levels: for w + k, k's shorter range puts it
                    # inside w, so pinning by coefficient would also pin k.
                    assert ordered_terms is not None
                    ordered_vars = [term for _, _, term in ordered_terms]
                    pinned.update(
                        term
                        for term in ordered_vars[ordered_vars.index(var) + 1 :]
                        if term in ranges
                    )
                    # Device axes need not be listed in physical stride order:
                    # a permuted layout can place a higher-stride batch axis
                    # after the overlapping row axis. Compare stride_map.
                    strides = td.layout.device_layout.stride_map
                    pinned.update(
                        v
                        for other_axis, c in enumerate(coords[:-1])
                        if other_axis != axis and strides[other_axis] > strides[axis]
                        for v in c.free_symbols
                        if v in ranges and _moves_coordinate(c, v, ranges[v])
                    )
    # Keep the per-core extent bound below in sync with the negative-backGap
    # guard in codegen.superdsc._create_sdsc_tensors.
    # A reduced window variable may also stay whole (split 1): its outer
    # variables are then pinned instead.
    allowed = {
        var: frozenset(
            s
            for s in divisors(ranges[var])
            if ranges[var] // s <= size or (s == 1 and var in ctx.reduction_vars)
        )
        for var, size in caps.items()
    }
    for var in pinned:
        allowed[var] = allowed.get(var, frozenset({ranges[var]})) & {ranges[var]}
    return ConstraintResult(allowed_splits=allowed)


def pitched_axes(
    coords: list[Expr], device_size: list[int], ranges: dict[Symbol, int]
) -> list[int]:
    """Device axes whose stride a view's uneven split leaves short.

    ``x[:256].view(4, 64, 64)`` of a ``[272, 64]`` fp32 tensor reads device
    row ``64*g + h`` of a 272-row axis.  ``normalize_coordinates`` splits
    that axis into ``g`` (4) and ``h`` (64), which cover 256 of its 272 rows,
    and the backend builds every stride outside it from those sizes: the next
    stick column is addressed 256 rows on instead of 272 (issue #6738).  No
    in-core layout can say otherwise: 272 is not a whole number of 64-row
    groups.  Returns the axes outside each such split, outermost first.
    """
    pitched: set[int] = set()
    for axis, coordinate in enumerate(coords[:-1]):
        terms = _ordered_affine_coordinate_terms(coordinate, ranges)
        if not terms or len(terms) < 2 or terms[0][0] != 1:
            continue
        # Only a dense split, each part exactly tiling the next: a window
        # (``2*i + k``, k in [0, 3)) overlaps instead, and is handled by
        # overlapping_window_split_domains.
        if any(
            outer != inner * extent
            for (inner, extent, _), (outer, _, _) in zip(terms, terms[1:])
        ):
            continue
        if int(device_size[axis]) % terms[-1][0]:
            pitched.update(range(axis))
    return sorted(pitched)


@functools.lru_cache(maxsize=1024)
def _single_value_splits(coordinate: Expr, var: Symbol, extent: int) -> frozenset[int]:
    """Splits of ``var`` that leave ``coordinate`` constant on every core.

    Cached: work division collects constraints many times per op.
    """
    others = {v: 0 for v in coordinate.free_symbols if v != var}
    values = [int(coordinate.xreplace({**others, var: i})) for i in range(extent)]
    # Positions where the coordinate changes; a split keeps it constant on
    # every core when each change falls on a core boundary.
    changes = [i for i in range(1, extent) if values[i] != values[i - 1]]
    return frozenset(
        s for s in divisors(extent) if all(i % (extent // s) == 0 for i in changes)
    )


def pitched_split_domains(ctx: WorkDivConstraintContext) -> ConstraintResult:
    """Give each core one value of every axis a view's uneven split leaves short.

    See ``pitched_axes``.  The backend builds in-core strides from the dim
    sizes, so a core that steps across such an axis lands short of the real
    data.  The per-core start addresses are emitted by SuperDSC from the true
    strides (``TensorArg.pitch_scale``), so a division that keeps each of those
    axes at a single value per core reads exactly, with no copy.  Convolution
    and pooling describe their windows through dedicated SDSC fields; the
    view lowering copies the slice for them.
    """
    if isinstance(ctx.op.data, Reduction) and ctx.op.data.reduction_type in {
        CONV2D_FWD_OP,
        DEPTHWISE_CONV2D_OP,
        *POOL_OPS,
    }:
        return ConstraintResult()
    ranges = {
        v: int(concretize_expr(e))
        for v, e in ctx.it_space.items()
        if not getattr(e, "free_symbols", None)
    }
    allowed: dict[Symbol, frozenset[int]] = {}
    # The output too: a write through an uneven split (the slice_scatter of an
    # in-place op on the view) steps across the same short stride.
    for td in [ctx.output_td, *ctx.input_tds]:
        coords = td.device_coords
        device_size = td.layout.device_layout.device_size
        for axis in pitched_axes(coords, device_size, ranges):
            coordinate = coords[axis]
            for var in coordinate.free_symbols:
                if var not in ranges or not _moves_coordinate(
                    coordinate, var, ranges[var]
                ):
                    continue
                splits = _single_value_splits(coordinate, var, ranges[var])
                allowed[var] = allowed.get(var, splits) & splits
    return ConstraintResult(allowed_splits=allowed)
