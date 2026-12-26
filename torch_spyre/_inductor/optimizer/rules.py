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

"""The work-division rules a graph class names with its ``RESTRICTIONS``.

``splits_while_stuck`` turns one flag into the split domains it forces on a node
or step, read from it and from a ``DivisionFrame``: the iteration space and tensor
deps the caller judges it in. ``constraints_for_op`` asks every flag of an op's
class and merges what they force. A rule keeps the name of the function it
replaced, which names it in the ``Unsupported`` error a conflict raises.
"""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import sympy
from sympy import Expr, Symbol, divisors
from torch._inductor.ir import ComputedBuffer

from torch_spyre._inductor import config
from torch_spyre._inductor.constants import (
    _MAX_K_PER_CORE,
    CONV2D_FWD_OP,
    DEPTHWISE_CONV2D_OP,
    POOL_OPS,
    TOPK_MAX_K_PER_CORE,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.optimizer.division_frame import (
    ConstraintResult,
    DivisionFrame,
    merge_constraint_results,
    port_facts,
)
from torch_spyre._inductor.optimizer.flags import PortFact, Restriction
from torch_spyre._inductor.optimizer.hardware import OpFactory, target_hardware
from torch_spyre._inductor.optimizer.nodes import (
    CoarseTileLocal,
    ComputeNode,
    KeepByIndexNode,
    OpNode,
    PointwiseNode,
    ReductionNode,
    ScanNode,
    TopKNode,
    WindowedReductionNode,
    known,
)
from torch_spyre._inductor.optimizer.steps import Restickify
from torch_spyre._inductor.core_mapping import (
    aligned_split_keeps_blocks,
    aligned_split_segment_count,
)
from torch_spyre._inductor.pass_utils import (
    AlignmentAccess,
    build_operation_alignment_inputs,
    concretize_expr,
    device_coordinates,
    is_restickify_coords,
    stick_dims,
)
from torch_spyre._inductor.views import align_tensors_pure

if TYPE_CHECKING:
    from torch_spyre._inductor.work_division import TensorDep

# A rule's first argument is of a class that carries its flag.
SplitRule = Callable[[Any, DivisionFrame], ConstraintResult]


def coordinate_mask_blocked_vars(
    node: OpNode | Restickify, frame: DivisionFrame
) -> ConstraintResult:
    """Block reduction stick vars that cannot be split across cores.

    The backend cannot coordinate-mask a dim spread over cores (mirrors
    ``_get_coordinate_mask`` in codegen/superdsc.py). ``frame.it_space`` must be
    the element-valued iteration space, since padding is defined on element
    counts.
    """
    return ConstraintResult(
        blocked={
            v
            for v in frame.reduction_vars
            if v in frame.stick_vars
            and concretize_expr(frame.it_space[v]) % frame.stick_vars[v] != 0
        }
    )


def qfp8wt_matmul_k_split_domains(
    node: OpNode | Restickify, frame: DivisionFrame
) -> ConstraintResult:
    """Restrict reduction K to split=1 when a port is QFP8WT or staggered-EA.

    Splitting K would require partial-sum accumulation across cores, which the
    QFP8WT matmul kernel does not support.

    The same restriction applies when an operand carries a staggered EA
    (``FP32_TO_DL16`` / ``DL16_TO_FP32``): those layouts reorder elements
    *within a stick* along the contraction (K) axis, so a K-split hands each
    core a strided slice of the staggered operand that the matmul's K-fast
    cohort accumulation mis-addresses -- silent wrong results.
    """
    encoded = PortFact.QFP8WT | PortFact.STAGGERED_EA
    if not any(port_facts(td) & encoded for td in frame.ports()):
        return ConstraintResult()
    return ConstraintResult(
        allowed_splits={v: frozenset({1}) for v in frame.reduction_vars}
    )


def _is_qfp8wt(td: "TensorDep") -> bool:
    """Whether the frame lays ``td`` out as QFP8WT."""
    return PortFact.QFP8WT in port_facts(td)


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


def qfp8wt_split_domains(
    node: OpNode | Restickify, frame: DivisionFrame
) -> ConstraintResult:
    """Restrict QFP8WT tensors' second stick dimension and batch dims to split=1.

    QFP8WT uses a 2D stick layout (2x64 elements, 128 bytes); both stick dims
    must stay atomic 128-byte units, so any iteration var indexing the second
    stick coordinate of the matmul kernel tensor (second input) or the output
    has the singleton legal domain ``{1}``. So does any var indexing one of the
    tensor's batch dims (see ``_qfp8wt_unsplittable_coords``).
    """
    if not any(_is_qfp8wt(td) for td in frame.ports()):
        return ConstraintResult()

    allowed_splits: dict[Symbol, frozenset[int]] = {}

    if len(frame.input_tds) > 1:
        kernel_td = frame.input_tds[1]
        if len(kernel_td.device_coords) > 1 and _is_qfp8wt(kernel_td):
            for coord in _qfp8wt_unsplittable_coords(kernel_td):
                for var in coord.free_symbols:
                    if isinstance(var, Symbol):
                        allowed_splits[var] = frozenset({1})

    if len(frame.output_td.device_coords) > 1 and _is_qfp8wt(frame.output_td):
        for coord in _qfp8wt_unsplittable_coords(frame.output_td):
            for var in coord.free_symbols:
                if isinstance(var, Symbol):
                    allowed_splits[var] = frozenset({1})

    return ConstraintResult(allowed_splits=allowed_splits)


def indirect_access_split_domains(
    node: ComputeNode, frame: DivisionFrame
) -> ConstraintResult:
    """Keep indirect shared-data and unsafe partial-stick dims unsplit, and limit an
    index entry dim to per-core entry counts the backend accepts.

    A gather value table and scatter destination have one shared base on every
    core. Their data dims must therefore stay at split=1. A partial index stick
    also stays unsplit. Other index-entry dims remain available for multicore
    work.
    """
    allowed: dict[Symbol, frozenset[int]] = {
        sym: frozenset({1}) for sym in known(node.indirect_unsplit)
    }
    # An index entry dim divided by entries: the backend needs each core's
    # entries along the split stick to divide the index stick size or be a
    # multiple of it, unless the whole index fits in one stick.
    for sym, eps in known(node.index_entry_stick_sizes).items():
        if sym in allowed or sym not in frame.it_space:
            continue
        entries = concretize_expr(frame.it_space[sym])
        allowed[sym] = frozenset(
            factor
            for factor in divisors(entries)
            if factor == 1
            or entries <= eps
            or eps % (entries // factor) == 0
            or (entries // factor) % eps == 0
        )
    return ConstraintResult(allowed_splits=allowed)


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


def _topk_output_k_var(frame: DivisionFrame) -> Symbol | None:
    """Return TopK k var, absent from every input index expression."""
    input_vars = {
        var
        for td in frame.input_tds
        for var in td.dep.index.free_symbols
        if isinstance(var, Symbol)
    }
    output_vars = {
        var for var in frame.output_td.dep.index.free_symbols if isinstance(var, Symbol)
    }
    candidates = output_vars - input_vars
    return next(iter(candidates)) if len(candidates) == 1 else None


def topk_split_domains(node: TopKNode, frame: DivisionFrame) -> ConstraintResult:
    """Restrict TopK K-splits to factors within the per-core result limit.

    The reduction/search axes stay unsplit. Expose every divisor of the output
    K axis that fits within ``SENCORES`` and leaves at most
    ``TOPK_MAX_K_PER_CORE`` results per core.
    """
    allowed_splits = {var: frozenset({1}) for var in frame.reduction_vars}
    k_var = _topk_output_k_var(frame)
    if k_var is None:
        return ConstraintResult(allowed_splits=allowed_splits)

    k_size = concretize_expr(frame.it_space[k_var])
    legal_k_splits = legal_topk_k_splits(k_size)
    if not legal_k_splits:
        raise Unsupported(
            f"topk(k={k_size}): no divisor within {config.sencores} cores gives "
            f"k_per_core <= {TOPK_MAX_K_PER_CORE}."
        )
    allowed_splits[k_var] = legal_k_splits
    return ConstraintResult(allowed_splits=allowed_splits)


def scan_split_domains(node: ScanNode, frame: DivisionFrame) -> ConstraintResult:
    """Keep the scanned dim of an ``ir.Scan`` whole on one core.

    A prefix scan carries state along its dim, and the backend does not combine
    partial scans across cores. The scan var is present in the output index, so
    it is not in ``frame.reduction_vars`` (the set ``topk_split_domains`` pins);
    ``find_scan_var`` names it directly, when the node is made.
    """
    sym = known(node.scan_var)
    if sym is None:
        return ConstraintResult()
    if sym not in frame.it_space:
        raise Unsupported(
            f"{node.name} (scan): scan symbol {sym} is not in the "
            f"iteration space {list(frame.it_space)}"
        )
    return ConstraintResult(allowed_splits={sym: frozenset({1})})


def _keep_by_index_axes(
    node: KeepByIndexNode, frame: DivisionFrame
) -> set[Symbol] | None:
    """Return the index-only K axes of a keep_by_index / mask_by_index op."""
    write_syms = known(node.write_index_syms)
    if write_syms is None:
        return None
    iteration_vars = set(frame.it_space)
    output_vars = {sym for sym in write_syms if sym in iteration_vars}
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
            for td in frame.input_tds
            if td.dep.index.free_symbols & (iteration_vars - output_vars)
        )
    )
    if not index_vars:
        index_vars = set(frame.reduction_vars)
    return index_vars - output_vars


def keep_by_index_k_split_constraint(
    node: KeepByIndexNode, frame: DivisionFrame
) -> ConstraintResult:
    """Pin index-only K to the smallest split that leaves at most four results/core."""
    axes = _keep_by_index_axes(node, frame)
    if axes is None:
        return ConstraintResult()
    allowed_splits = {}
    for axis in axes:
        size = concretize_expr(frame.it_space[axis])
        legal = legal_topk_k_splits(size)
        if not legal:
            raise Unsupported(
                f"keep_by_index(k={size}): no divisor within {config.sencores} "
                f"cores gives k_per_core <= {_MAX_K_PER_CORE}."
            )
        allowed_splits[axis] = frozenset({min(legal)})
    return ConstraintResult(allowed_splits=allowed_splits)


def _keep_by_index_search_axis(frame: DivisionFrame) -> Symbol | None:
    """The iteration symbol of the keep/mask_by_index full-search output axis.

    The search axis is the simplest output device coordinate absent from the
    semantic indices operand. A broadcast indices input can omit unrelated
    output/batch axes, so select one simplest such coordinate rather than every
    absent symbol. ``frame`` is a keep/mask_by_index op's. Returns ``None`` when
    the op has no indices operand or no such axis exists.
    """
    if len(frame.input_tds) < 2:
        return None
    index_coords = frame.input_tds[1].device_coords
    candidates = [
        coord
        for coord in frame.output_td.device_coords
        if coord.free_symbols and not any(coord.equals(index) for index in index_coords)
    ]
    if not candidates:
        return None
    search_coord = min(
        candidates, key=lambda coord: (len(coord.free_symbols), str(coord))
    )
    return next(
        (axis for axis in frame.it_space if axis in search_coord.free_symbols), None
    )


def keep_by_index_pinned_search_space_vars(
    node: KeepByIndexNode, frame: DivisionFrame
) -> ConstraintResult:
    """Keep the keep_by_index full-search output axis whole on each core."""
    search_axis = _keep_by_index_search_axis(frame)
    return (
        ConstraintResult(allowed_splits={search_axis: frozenset({1})})
        if search_axis is not None
        else ConstraintResult()
    )


def keep_by_index_search_adjacent_blocked_vars(
    node: KeepByIndexNode, frame: DivisionFrame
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
    search_axis = _keep_by_index_search_axis(frame)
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
    search_extent = concretize_expr(frame.it_space[search_axis])
    elems_per_stick = frame.stick_vars.get(search_axis)
    if elems_per_stick is not None and search_extent <= elems_per_stick:
        return ConstraintResult()

    write_index = frame.output_td.dep.index
    search_coeff = write_index.coeff(search_axis)
    if search_coeff == 0:
        return ConstraintResult()
    enclosing_coeff = search_coeff * search_extent
    blocked = {
        v
        for v in frame.it_space
        if v != search_axis and write_index.coeff(v) == enclosing_coeff
    }
    return ConstraintResult(blocked=blocked)


def conv_spatial_blocked_vars(
    node: WindowedReductionNode, frame: DivisionFrame
) -> ConstraintResult:
    """Block output image dims for strided convolutions and pools.

    Splitting spatial dims produces incorrect per-core DSM addressing. Span-limit
    commitments win, handled uniformly by ``merge_constraint_results``.
    """
    if not config.disable_conv2d_spatial_split:
        return ConstraintResult()
    return ConstraintResult(
        blocked={
            sym
            for sym in known(node.strided_spatial_syms)
            if sym in frame.it_space and concretize_expr(frame.it_space[sym]) > 1
        }
    )


def padded_pool_spatial_blocked_vars(
    node: WindowedReductionNode, frame: DivisionFrame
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
    padded_vars = known(node.padded_pool_vars)
    if not padded_vars:
        return ConstraintResult()
    if not config.pool_padded_spatial_split:
        return ConstraintResult(blocked={var for var, _, _ in padded_vars})
    # With backend support, a split is legal while every core keeps more
    # outputs than the pad (1 output per core under pad 1 gave wrong results).
    return ConstraintResult(
        allowed_splits={
            var: frozenset(int(d) for d in divisors(size) if size // d > pad)
            or frozenset({1})
            for var, size, pad in padded_vars
        }
    )


def padded_conv_spatial_blocked_vars(
    node: WindowedReductionNode, frame: DivisionFrame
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
    return ConstraintResult(blocked=set(known(node.padded_conv_vars)))


def reduction_window_blocked_vars(
    node: WindowedReductionNode, frame: DivisionFrame
) -> ConstraintResult:
    """Keep pooling and convolution kernel windows local to each core."""
    if node.reduction_type in POOL_OPS:
        window_dims = list(frame.reduction_vars)
    elif node.reduction_type == CONV2D_FWD_OP:
        kernel_dims = known(node.kernel_dims)
        window_dims = list(frame.reduction_vars[-kernel_dims:]) if kernel_dims else []
    elif node.reduction_type == DEPTHWISE_CONV2D_OP:
        # The kernel window is what depthwise reduces over: the reduction vars
        # absent from the output index. Position in ``reduction_vars`` cannot
        # select it -- the output's stick dim (channel) is listed there too,
        # ahead of kh/kw. SuperDSC rejects a ki/kj split for every conv, and
        # the scheduler transport cannot carry one (the input read indexes the
        # output position; window offsets live in conv_params), so an unblocked
        # window split would be scored here and silently dropped before codegen.
        write_vars = frame.output_td.dep.index.free_symbols
        window_dims = [v for v in frame.reduction_vars if v not in write_vars]
    else:
        return ConstraintResult()

    return ConstraintResult(blocked=set(window_dims))


def plain_reduction_k_split_domains(
    node: ReductionNode, frame: DivisionFrame
) -> ConstraintResult:
    """Apply backend constraints on plain reduction K-splits.

    Multi-axis plain reductions: pin all reduction vars to split=1. The
    backend supports at most one split reduction dimension per op, and
    combining partial results across cores for arbitrary plain reduction
    types is not validated on the ordinary (non-sharded) path, so the
    frontend blocks them there. The shard-ring path is the validated
    exception (#6984): a cross-shard ring reduction combines partials
    across cores with every other reduction axis reduced shard-locally
    first (see the ring_pinned_syms branch below).

    Single-axis plain reductions: unconstrained — all types may K-split.

    Structured reductions (matmul, conv, topk, pool, keep_by_index) have their
    own blocking or combine rules: their classes do not carry this one.
    """
    # A cross-shard reduction over the ring (sharded_hbm) splits exactly its
    # pinned shard dim, which is a reduction var, and nothing else. That is
    # the single split reduction dim the backend supports; keep every other
    # reduction var unsplit.
    if node.ring_pinned_syms is not None:
        return ConstraintResult(
            allowed_splits={
                v: frozenset({1})
                for v in frame.reduction_vars
                if v not in node.ring_pinned_syms
            }
        )
    # Multi-axis: backend supports at most one split reduction dim.
    if len(frame.reduction_vars) > 1:
        return ConstraintResult(
            allowed_splits={v: frozenset({1}) for v in frame.reduction_vars}
        )
    return ConstraintResult()


def restickify_padding_blocked_vars(
    node: OpNode | Restickify, frame: DivisionFrame
) -> ConstraintResult:
    """Keep an unaligned restickify stick dimension on one core.

    Carried by the elementwise ops and the pre-inserted restickifies, which are
    elementwise copies too; it applies to a single-input copy that moves the
    stick to another dim."""
    if len(frame.input_tds) != 1 or not is_restickify_coords(
        frame.input_tds[0].device_coords, frame.output_td.device_coords
    ):
        return ConstraintResult()

    padded = {
        dim
        for dim, stick_size in frame.stick_vars.items()
        if concretize_expr(frame.it_space[dim]) % stick_size
    }
    return ConstraintResult(blocked=padded)


def aligned_ownership_split_domains(
    node: OpNode | Restickify, frame: DivisionFrame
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
    tensor_deps = [*frame.input_tds, frame.output_td]
    accesses = [
        AlignmentAccess(td.layout.device_layout, td.dep.index) for td in tensor_deps
    ]
    try:
        alignment_inputs = build_operation_alignment_inputs(
            frame.it_space,
            accesses,
            {symbol: (extent, 1) for symbol, extent in frame.it_space.items()},
        )
        _, _, segments = align_tensors_pure(alignment_inputs)
    except Exception:
        # The alignment input is rebuilt ahead of codegen. Codegen reports its
        # own alignment failures; this rule only narrows splits it can prove bad.
        return ConstraintResult()

    # ``reduction_vars`` also lists the output's stick dim, which is no
    # reduction dim of the kernel: keep the loops the write does not index.
    write_vars = frame.output_td.dep.index.free_symbols
    reduced = {v for v in frame.reduction_vars if v not in write_vars}
    allowed_splits: dict[Symbol, frozenset[int]] = {}
    for symbol, parts in segments.items():
        if len(parts) < 2 or symbol not in frame.it_space_adjusted:
            continue
        try:
            extent = concretize_expr(frame.it_space_adjusted[symbol])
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
    node: OpNode | Restickify, frame: DivisionFrame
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
    are left alone: their class does not carry the rule. Other structured
    reductions still use ordinary coordinates for their inputs.
    """
    ranges = {
        v: int(concretize_expr(e))
        for v, e in frame.it_space.items()
        if not getattr(e, "free_symbols", None)
    }
    symbolic_vars = frame.it_space.keys() - ranges.keys()
    caps: dict[Symbol, int] = {}
    pinned: set[Symbol] = set()
    for td in frame.input_tds:
        coords = td.device_coords
        for axis, coordinate in enumerate(coords[:-1]):
            coord_terms = coordinate.as_coeff_Add()[1].as_coefficients_dict()
            coord_ranges = ranges
            if symbolic_vars & coordinate.free_symbols:
                # An inner symbolic extent can grow past its stride-ratio node
                # at runtime. A symbolic outer extent does not affect that
                # ratio, provided it is unambiguously the outermost term.
                terms = [
                    (int(coeff), term)
                    for term, coeff in coord_terms.items()
                    if isinstance(term, Symbol)
                    and term in frame.it_space
                    and coeff.is_Integer
                    and coeff > 0
                ]
                terms.sort(key=lambda term: term[0])
                loop_vars = coordinate.free_symbols & frame.it_space.keys()
                if len(loop_vars) > 1 and {var for _, var in terms} != loop_vars:
                    raise Unsupported(
                        f"{node.name}: symbolic read coordinate "
                        f"{coordinate} cannot be divided safely"
                    )
                if len(terms) > 1:
                    outer_step, outer_var = terms[-1]
                    if any(var in symbolic_vars for _, var in terms[:-1]) or (
                        outer_var in symbolic_vars and terms[-2][0] == outer_step
                    ):
                        raise Unsupported(
                            f"{node.name}: symbolic overlapping read "
                            f"coordinate {coordinate} cannot be divided safely"
                        )
                    if outer_var in symbolic_vars:
                        coord_ranges = {**ranges, outer_var: 2}
            ordered_terms = _ordered_affine_coordinate_terms(coordinate, coord_ranges)
            overlaps = overlapping_coordinate_extents(coordinate, coord_ranges)
            for var, (size, outer) in overlaps.items():
                if var in frame.reduction_vars and outer in symbolic_vars:
                    raise Unsupported(
                        f"{node.name}: reduced overlapping read "
                        f"requires a concrete outer extent for {outer}"
                    )
                caps[var] = min(size, caps.get(var, size))
                if var in frame.reduction_vars:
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
            if ranges[var] // s <= size or (s == 1 and var in frame.reduction_vars)
        )
        for var, size in caps.items()
    }
    for var in pinned:
        allowed[var] = allowed.get(var, frozenset({ranges[var]})) & {ranges[var]}
    return ConstraintResult(allowed_splits=allowed)


def direct_read_source_stick_split_domains(
    node: PointwiseNode | Restickify, frame: DivisionFrame
) -> ConstraintResult:
    """Keep a prospective direct HBM read on whole-stick core boundaries.

    Coarse tiling deliberately retains a staged copy through layout and work-
    division planning.  The staged layout can make an iteration dimension look
    freely splittable even when that same dimension is the physical stick of
    the original graph input.  Choosing such a split prevents the later,
    correctness-checked direct-read rewrite: a core cannot own four elements
    out of a 64-element stick.

    For the canonical ``(floor(v / eps), Mod(v, eps))`` representation, limit
    the saved direct-read candidate (the node's ``direct_read``, set only for a
    copy that runs often enough) to factors that leave every core an integral
    number of complete sticks.  The post-allocation proof still checks full
    physical/logical ownership equivalence; this rule only keeps the work-
    division search from choosing a candidate that is known to be impossible.
    """
    if node.direct_read is None:
        return ConstraintResult()
    source_dep, source_layout = node.direct_read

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
    for symbol, extent_expr in frame.it_space.items():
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


def _hinted_work_div_syms(local: CoarseTileLocal, frame: DivisionFrame) -> set[Symbol]:
    """The vars of ``frame.it_space`` a user ``work_div`` hint names: for each
    hinted dim, the first var whose loop info carries the name. Mirrors
    ``_resolve_work_div_hint`` (work_division.py), which validates and applies
    the split itself."""
    hinted: set[Symbol] = set()
    for name in local.hinted_dims:
        for sym in frame.it_space:
            if name in local.loop_var_dims.get(sym, []):
                hinted.add(sym)
                break
    return hinted


def coarse_tile_local_dim_split_domains(
    node: ComputeNode | Restickify, frame: DivisionFrame
) -> ConstraintResult:
    """Pin every coarse-tile-local dim's split to 1, on every kernel.

    A coarse-tile-local dim's extent is already the per-tile size coarse
    tiling's loop decided. Work division must not fragment it further across
    cores, or two ops in the same loop body could disagree about which core
    owns which slice of it: ownership is keyed by split count, so only the
    uniform split of 1 keeps them in agreement. Each op is divided on its own
    (``pin_work_divisions``, the joint solve), so without the pin an op's greedy
    core search could split such a dim -- a coarse-tiled B+H matmul read stale
    cross-tile data when it did. ``allowed_splits`` values are core-partition
    counts, so ``{1}`` leaves the dim whole, walked serially in the op's loop.

    A dim a user ``work_div`` hint names is left to ``_apply_user_hint``
    (work_division.py), which checks the requested split against every other
    rule. A tiled dim absent from ``frame`` has nothing to pin; one present must
    have the extent the op's ranges give it."""
    local = known(node.coarse_tile_local)
    if local is None:
        return ConstraintResult()
    hinted_syms = _hinted_work_div_syms(local, frame) if local.hinted_dims else set()
    allowed_splits: dict[Symbol, frozenset[int]] = {}
    for sym, extent in local.tiled:
        if sym not in frame.it_space or sym in hinted_syms:
            continue
        assert concretize_expr(extent) == concretize_expr(frame.it_space[sym]), (
            f"{node.name}: tiled-dim extent {extent} for {sym} "
            f"disagrees with its iteration-space extent {frame.it_space[sym]}."
        )
        allowed_splits[sym] = frozenset({1})
    return ConstraintResult(allowed_splits=allowed_splits)


# Every rule, in the order a kernel is asked them. A conflict is named for the
# first rule that meets it, so the order is part of the error a user sees.
SPLIT_RULES: dict[Restriction, SplitRule] = {
    Restriction.PADDED_REDUCTION_UNSPLIT: coordinate_mask_blocked_vars,
    Restriction.STRIDED_SPATIAL_UNSPLIT: conv_spatial_blocked_vars,
    Restriction.PADDED_POOL_SPATIAL: padded_pool_spatial_blocked_vars,
    Restriction.PADDED_CONV_SPATIAL: padded_conv_spatial_blocked_vars,
    Restriction.REDUCTION_WINDOW_UNSPLIT: reduction_window_blocked_vars,
    Restriction.COARSE_TILE_LOCAL_UNSPLIT: coarse_tile_local_dim_split_domains,
    Restriction.DIRECT_READ_SOURCE_STICKS: direct_read_source_stick_split_domains,
    Restriction.ALIGNED_OWNERSHIP: aligned_ownership_split_domains,
    Restriction.RESTICKIFY_PADDING_UNSPLIT: restickify_padding_blocked_vars,
    Restriction.QFP8WT_UNSPLIT: qfp8wt_split_domains,
    Restriction.ENCODED_K_UNSPLIT: qfp8wt_matmul_k_split_domains,
    Restriction.TOPK_SPLITS: topk_split_domains,
    Restriction.SCAN_AXIS_UNSPLIT: scan_split_domains,
    Restriction.KEEP_BY_INDEX_K_SPLIT: keep_by_index_k_split_constraint,
    Restriction.KEEP_BY_INDEX_SEARCH_UNSPLIT: keep_by_index_pinned_search_space_vars,
    Restriction.KEEP_BY_INDEX_ADJACENT_UNSPLIT: (
        keep_by_index_search_adjacent_blocked_vars
    ),
    Restriction.INDIRECT_ACCESS: indirect_access_split_domains,
    Restriction.MULTI_AXIS_REDUCTION_UNSPLIT: plain_reduction_k_split_domains,
    Restriction.OVERLAPPING_WINDOW: overlapping_window_split_domains,
}


def node_for_op(op: ComputedBuffer) -> OpNode | Restickify:
    """The graph object that carries ``op``'s rules, for a caller with no graph."""
    return OpFactory(target_hardware()).make(op)


def splits_while_stuck(
    node: OpNode | Restickify, flag: Restriction, frame: DivisionFrame
) -> tuple[str, ConstraintResult]:
    """The split domains ``flag`` forces on ``node`` in ``frame``, with the rule's
    name. Empty when ``node``'s class does not carry the flag. Raises
    ``Unsupported`` where the rule cannot divide the op at all."""
    rule = SPLIT_RULES[flag]
    if flag not in type(node).RESTRICTIONS:
        return rule.__name__, ConstraintResult()
    return rule.__name__, rule(node, frame)


def constraints_for_op(op: ComputedBuffer, frame: DivisionFrame) -> ConstraintResult:
    """Every rule of ``op``'s class in ``frame``, merged in ``SPLIT_RULES`` order.

    Raises ``Unsupported`` if a blocked dim or a hard domain conflicts with
    ``frame.committed_splits``, or two domains of a dim do not intersect; a rule
    after the first conflict is not asked."""
    node = node_for_op(op)
    return merge_constraint_results(
        op.get_name(),
        (splits_while_stuck(node, flag, frame) for flag in SPLIT_RULES),
        frame.committed_splits,
    )
