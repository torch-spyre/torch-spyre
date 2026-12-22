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

"""The program's ops as graph nodes. Each node is the node of the op's output."""

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from sympy import Expr, Symbol
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import (
    Buffer,
    ComputedBuffer,
    InputBuffer,
    Operation,
    Pointwise,
    Reduction,
    StorageBox,
    TensorBox,
)
from torch._inductor.utils import sympy_index_symbol
from torch._inductor.virtualized import V

from torch_spyre._inductor.constants import (
    BATCH_MATMUL_FP8_OP,
    BATCH_MATMUL_OP,
    CONV2D_FWD_OP,
    CONV_OPS,
    DEPTHWISE_CONV2D_OP,
    POOL_OPS,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_facts import (
    JOINT_TILING_AND_DIVISION_ATTR,
    enclosing_loops,
    is_looped,
)
from torch_spyre._inductor.optimizer.flags import Restriction
from torch_spyre._inductor.optimizer.graph import GraphNode
from torch_spyre._inductor.optimizer.tiling import TileSpec
from torch_spyre._inductor.pass_utils import (
    concretize_expr,
    find_scan_var,
    indirect_forbidden_split_syms,
    indirect_index_entry_stick_sizes,
    is_index_masking_op,
    is_scan,
    is_topk,
    op_read_writes,
)

if TYPE_CHECKING:
    from torch_spyre._inductor.cost_model import OpFeatures

_T = TypeVar("_T")


def derived(derive: Callable[[], _T]) -> _T | Exception:
    """What ``derive`` finds, or the exception it raises. A rule that reads the
    field raises it then, when the function the rule replaced did, so making a
    node never raises where the old order did not."""
    try:
        return derive()
    except Exception as error:  # noqa: BLE001 -- re-raised by the rule
        return error


def known(value: _T | Exception) -> _T:
    """A ``derived`` field's value; raises the exception deriving it raised."""
    if isinstance(value, Exception):
        raise value
    return value


# A direct-read source shapes the division only of a copy that runs at least
# this many times: below it the staged copy costs little.
_MIN_SOURCE_AWARE_DIRECT_READ_TRIPS = 3


def _enclosing_loop_trips(op: ComputedBuffer) -> int | None:
    """How many times ``op`` runs in its enclosing loops; None when a trip count
    does not concretize."""
    try:
        loop_trips = 1
        for level in enclosing_loops(op):
            loop_trips *= concretize_expr(level.trip_count)
    except Exception:
        return None
    return loop_trips


def direct_read_source_dep(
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


def direct_read_of(op: ComputedBuffer) -> tuple[MemoryDep, FixedTiledLayout] | None:
    """The graph-input read a looped staged copy may turn into, for its node's
    ``direct_read``: None when the copy runs fewer than
    ``_MIN_SOURCE_AWARE_DIRECT_READ_TRIPS`` times, the trip count is unknown,
    or no saved direct read can be recovered. The record is looked up only once
    the trip count passes."""
    loop_trips = _enclosing_loop_trips(op)
    if loop_trips is None or loop_trips < _MIN_SOURCE_AWARE_DIRECT_READ_TRIPS:
        return None
    return direct_read_source_dep(op)


@dataclass(frozen=True)
class CoarseTileLocal:
    """The dims of a looped op its coarse-tile loops tile, for the
    coarse-tile-local rule, with what the rule needs to leave a hinted one alone."""

    #: Each tiled dim's iteration var with its extent in the op's own ranges, in
    #: the order the loop levels name them, output dims before reduction dims.
    tiled: tuple[tuple[Symbol, Expr], ...]
    #: The dim names the op's ``work_div`` hints split.
    hinted_dims: tuple[str, ...]
    #: The op's ``work_div_loop_info``: the dim names behind each iteration var.
    loop_var_dims: Mapping[Symbol, list[str]]


def coarse_tile_local_of(op: ComputedBuffer) -> CoarseTileLocal | None:
    """The dims ``op``'s coarse-tile loops tile; None when ``op`` is in no loop,
    or its tiling and division were chosen together
    (``JOINT_TILING_AND_DIVISION_ATTR``).

    ``loop_tiled_dims`` and ``loop_tiled_reduction_dims`` name a tiled dim by its
    raw position in ``op.data.ranges`` and ``reduction_ranges``; ``op``'s own
    raw-to-squeezed table turns it into the iteration var ``d{i}``. The var MUST
    be a ``sympy_index_symbol``, as every key of an iteration space is: a plain
    ``Symbol`` of the same name compares unequal, and the rule would pin nothing.

    A position past ``op``'s own rank is skipped: nodes inserted after coarse
    tiling planned the loop group (``insert_restickify``,
    ``_make_combine_buffer``) can inherit positions un-remapped, and such a node
    has none of that dim in its space. A combine op is a ``Pointwise`` that
    inherits its reduction's ``loop_tiled_reduction_dims``; with no
    ``reduction_ranges`` it has no reduction dim to pin."""
    # Imported here: the coarse-tiling modules import the optimizer.
    from torch_spyre._inductor.propagate_hints import get_op_hints
    from torch_spyre._inductor.wsr.loop_tiling_common import _raw_to_squeezed_pos

    if not is_looped(op):
        return None
    levels = enclosing_loops(op)
    if getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False):
        return None

    raw_to_squeezed = _raw_to_squeezed_pos(op)
    hinted_dims: dict[str, int] = {}
    for _, hint_dict in sorted(get_op_hints(op).items()):
        hinted_dims.update(hint_dict.get("work_div") or {})

    tiled: list[tuple[Symbol, Expr]] = []

    def add(raw_pos: int, ranges: Any, raw_base: int = 0) -> None:
        # Output positions index data.ranges; reduction positions are offset by
        # len(data.ranges), which the caller passes as raw_base.
        local_pos = raw_pos - raw_base
        if local_pos >= len(ranges):
            return
        squeezed = raw_to_squeezed.get(raw_pos)
        if squeezed is None:
            return
        tiled.append((sympy_index_symbol(f"d{squeezed}"), ranges[local_pos]))

    output_ranges = op.data.ranges
    for level in levels:
        for pos in level.tiled_dims:
            add(pos, output_ranges)
    n_output_dims = len(output_ranges)
    reduction_ranges = getattr(op.data, "reduction_ranges", None)
    if reduction_ranges is not None:
        for level in levels:
            for pos in level.tiled_reduction_dims:
                add(n_output_dims + pos, reduction_ranges, raw_base=n_output_dims)

    return CoarseTileLocal(
        tiled=tuple(tiled),
        hinted_dims=tuple(hinted_dims),
        loop_var_dims=getattr(op, "work_div_loop_info", {}),
    )


@dataclass(eq=False)
class OpNode(GraphNode):
    """A graph input or an op of the program, as the node of its output. Never
    instantiated: every node is a concrete subclass, which
    :class:`~torch_spyre._inductor.optimizer.hardware.OpFactory` picks."""

    #: The work-division rules of ``optimizer/rules.py`` the op kind is held to.
    RESTRICTIONS: ClassVar[Restriction] = Restriction(0)


@dataclass(eq=False)
class InputNode(OpNode):
    """A graph input. As a node it is the input's LX clone, so every use of it is
    a read (``first_use_is_read``)."""


@dataclass(eq=False)
class ComputeNode(OpNode):
    """An op that runs as a Spyre kernel (a ``ComputedBuffer``)."""

    RESTRICTIONS: ClassVar[Restriction] = (
        Restriction.PADDED_REDUCTION_UNSPLIT
        | Restriction.ALIGNED_OWNERSHIP
        | Restriction.QFP8WT_UNSPLIT
        | Restriction.INDIRECT_ACCESS
        | Restriction.OVERLAPPING_WINDOW
        | Restriction.COARSE_TILE_LOCAL_UNSPLIT
    )

    # Set from the op's IR by ``OpFactory.make``, each as ``derived`` returns it.
    # The iteration vars an indirect access keeps on one core: a shared table's
    # data dims and a partial index stick's entry dim.
    indirect_unsplit: frozenset[Symbol] | Exception = field(
        default=frozenset(), kw_only=True
    )
    # Elements per index stick of each index entry dim that divides by entries.
    index_entry_stick_sizes: dict[Symbol, int] | Exception = field(
        default_factory=dict, kw_only=True
    )
    # The dims the op's coarse-tile loops tile (``coarse_tile_local_of``).
    coarse_tile_local: CoarseTileLocal | Exception | None = field(
        default=None, kw_only=True
    )
    # Set by the builder: the tilings the solve picks from for a span-overflow
    # op, and the op's features over the solver's symbols, which the cost
    # prices (``optimizer/cost.py``). None when there are none.
    span_overflow_menu: tuple[TileSpec, ...] | None = field(default=None, kw_only=True)
    features: "OpFeatures | None" = field(default=None, kw_only=True)

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        """Whether ``op`` is of this class's kind."""
        return isinstance(op, ComputedBuffer)

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        """The fields ``op``'s IR sets, for ``OpFactory.make``."""
        return {
            "indirect_unsplit": derived(
                lambda: frozenset(indirect_forbidden_split_syms(op))
            ),
            "index_entry_stick_sizes": derived(
                lambda: indirect_index_entry_stick_sizes(op)
            ),
            "coarse_tile_local": derived(lambda: coarse_tile_local_of(op)),
        }


@dataclass(eq=False)
class MatmulNode(ComputeNode):
    """A batched matmul: a reduction over K."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS | Restriction.ENCODED_K_UNSPLIT
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, Reduction)
            and op.data.reduction_type in (BATCH_MATMUL_OP, BATCH_MATMUL_FP8_OP)
        )


@dataclass(eq=False)
class TopKNode(ComputeNode):
    """A top-k: the search axes stay whole, and the output K axis splits only to
    factors that leave a core few enough results."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS | Restriction.TOPK_SPLITS
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return isinstance(op, Operation) and is_topk(op)


@dataclass(eq=False)
class ScanNode(ComputeNode):
    """A prefix scan (an ``ir.Scan``): it carries state along the dim it scans."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS | Restriction.SCAN_AXIS_UNSPLIT
    )

    # The iteration var of the scanned dim, as ``derived`` returns it; None on a
    # node made with no IR.
    scan_var: Symbol | Exception | None = field(default=None, kw_only=True)

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return isinstance(op, Operation) and is_scan(op)

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        return {
            **super().fields_from_ir(op),
            "scan_var": derived(lambda: find_scan_var(op)),
        }


def _write_index_syms(op: ComputedBuffer) -> frozenset[Symbol] | None:
    """The vars of ``op``'s first write's index; None when it writes nothing."""
    writes = op_read_writes(op).writes
    if not writes:
        return None
    return frozenset(
        sym for sym in next(iter(writes)).index.free_symbols if isinstance(sym, Symbol)
    )


@dataclass(eq=False)
class KeepByIndexNode(ComputeNode):
    """A keep_by_index or mask_by_index: it keeps the values at K selected
    indices along a search axis."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS
        | Restriction.KEEP_BY_INDEX_K_SPLIT
        | Restriction.KEEP_BY_INDEX_SEARCH_UNSPLIT
        | Restriction.KEEP_BY_INDEX_ADJACENT_UNSPLIT
    )

    # The vars of the output's index, as ``derived`` returns them; None when the
    # op writes nothing, or on a node made with no IR.
    write_index_syms: frozenset[Symbol] | Exception | None = field(
        default=None, kw_only=True
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return isinstance(op, Operation) and is_index_masking_op(op)

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        return {
            **super().fields_from_ir(op),
            "write_index_syms": derived(lambda: _write_index_syms(op)),
        }


def _conv_kernel_dims(op: ComputedBuffer) -> int:
    """How many of a forward conv's kernel dims are wider than one; 0 for any
    other windowed op."""
    assert isinstance(op.data, Reduction)
    if op.data.reduction_type != CONV2D_FWD_OP:
        return 0
    op_info = getattr(op.data, "op_info", None)
    conv_params = op_info.get("conv_params", {}) if isinstance(op_info, dict) else {}
    return sum(int(conv_params.get(name, 1)) > 1 for name in ("kernel_h", "kernel_w"))


def _strided_spatial_syms(op: ComputedBuffer) -> tuple[Symbol, ...]:
    """The output spatial vars of a strided pool or convolution: the last two a
    convolution writes, the last one a pool writes; none when unstrided."""
    op_info = getattr(op.data, "op_info", None)
    if not isinstance(op_info, dict):
        return ()
    # Convs record their geometry under conv_params, pools under pool_params; the
    # same reasoning applies to both: a strided spatial split produces incorrect
    # per-core addressing.
    conv_params = op_info.get("conv_params")
    is_conv_op = isinstance(conv_params, dict)
    window_params = conv_params if is_conv_op else op_info.get("pool_params")
    if not isinstance(window_params, dict):
        return ()

    # Depthwise conv2d (#3510) records stride as stride_i/stride_j; forward
    # conv2d (#3284) and the pools record it as stride_h/stride_w. Accept either
    # spelling so the strided-spatial-split block covers every windowed path.
    stride_i = window_params.get("stride_i", window_params.get("stride_h", 1))
    stride_j = window_params.get("stride_j", window_params.get("stride_w", 1))
    if (stride_i or 1) <= 1 and (stride_j or 1) <= 1:
        return ()

    write = next(iter(op_read_writes(op).writes))
    # Conv blocks both output spatial dims; a strided pool only needs the
    # INNERMOST one blocked.
    ranges = list(write.ranges)
    spatial = ranges[-2:] if is_conv_op else ranges[-1:]
    return tuple(sym for sym in spatial if isinstance(sym, Symbol))


def _output_dim_vars(
    op: ComputedBuffer,
    unidentified: Callable[[str], Unsupported],
    ranks: tuple[int, ...] = (),
) -> tuple[list[int], dict[int, Any]]:
    """``op``'s output sizes, and its write's index var per non-unit output dim.

    The write's index vars follow the output dims with size-1 dims squeezed out,
    so pairing the surviving dims with the vars in order finds each dim's var
    without guessing from sizes. Raises ``unidentified(reason)`` when they cannot
    be paired, or when the output's rank is not one of ``ranks`` (if given)."""
    assert isinstance(op.data, Reduction)
    writes = list(op_read_writes(op).writes)
    if len(writes) != 1 or not isinstance(writes[0], MemoryDep):
        raise unidentified(f"expected one MemoryDep write, got {writes}")
    try:
        out_sizes = [int(concretize_expr(s)) for s in op.data.get_size()]
    except (TypeError, ValueError) as e:
        raise unidentified(f"symbolic output size: {e}") from e
    if ranks and len(out_sizes) not in ranks:
        expected = " or ".join(f"rank-{rank}" for rank in ranks)
        raise unidentified(f"expected a {expected} output, got {out_sizes}")
    surviving = [pos for pos, size in enumerate(out_sizes) if size > 1]
    write_vars = list(writes[0].ranges)
    if len(surviving) != len(write_vars):
        raise unidentified(
            f"{len(write_vars)} write vars for {len(surviving)} non-unit output "
            f"dims of {out_sizes}"
        )
    return out_sizes, dict(zip(surviving, write_vars))


def _dim_var(
    pos_to_var: dict[int, Any], pos: int, unidentified: Callable[[str], Unsupported]
) -> Symbol:
    """The write var of output dim ``pos``, which must be a ``Symbol``."""
    var = pos_to_var[pos]
    if not isinstance(var, Symbol):
        raise unidentified(f"write var {var!r} of output dim {pos} is not a Symbol")
    return var


def _padded_pool_vars(op: ComputedBuffer) -> tuple[tuple[Symbol, int, int], ...]:
    """Each padded output spatial var of a padded pool, with its extent and pad.

    Fails closed: an unblocked padded split gives wrong results or a backend
    error, so when the padded vars cannot be identified the op is rejected rather
    than left unconstrained."""
    assert isinstance(op.data, Reduction)
    if op.data.reduction_type not in POOL_OPS:
        return ()
    op_info = getattr(op.data, "op_info", None)
    pool_params = op_info.get("pool_params") if isinstance(op_info, dict) else None
    if not isinstance(pool_params, dict):
        return ()
    pads = (int(pool_params.get("pad_h", 0)), int(pool_params.get("pad_w", 0)))
    if not any(pad > 0 for pad in pads):
        return ()

    reduction_type = op.data.reduction_type

    def unidentified(reason: str) -> Unsupported:
        return Unsupported(
            f"{op.get_name()}: padded {reduction_type} "
            f"(pad={pads}): cannot identify its padded output spatial dims to "
            f"keep them unsplit ({reason})"
        )

    # The output dims are [N, C, H_out, W_out].
    out_sizes, pos_to_var = _output_dim_vars(op, unidentified)
    # A size-1 padded output dim has no var and nothing to split.
    return tuple(
        (_dim_var(pos_to_var, pos, unidentified), out_sizes[pos], pad)
        for pos, pad in zip((2, 3), pads)
        if pad > 0 and pos in pos_to_var
    )


def _padded_conv_vars(op: ComputedBuffer) -> frozenset[Symbol]:
    """The channel var and each padded output spatial var of a padded depthwise
    conv. Fails closed, as ``_padded_pool_vars`` does: an unblocked split of these
    dims gives wrong results, so when they cannot be identified the op is rejected
    rather than left unconstrained."""
    assert isinstance(op.data, Reduction)
    if op.data.reduction_type != DEPTHWISE_CONV2D_OP:
        return frozenset()
    op_info = getattr(op.data, "op_info", None)
    conv_params = op_info.get("conv_params") if isinstance(op_info, dict) else None
    if not isinstance(conv_params, dict):
        return frozenset()
    pads = (int(conv_params.get("pad_i", 0)), int(conv_params.get("pad_j", 0)))
    if not any(pads):
        return frozenset()

    def unidentified(reason: str) -> Unsupported:
        return Unsupported(
            f"{op.get_name()}: padded {DEPTHWISE_CONV2D_OP} (pad={pads}): "
            f"cannot identify its channel and padded spatial dims to keep them "
            f"unsplit ({reason})"
        )

    # The output dims are [N, C, H_out, W_out] for a conv2d, [N, C, W_out] for a
    # conv1d.
    out_sizes, pos_to_var = _output_dim_vars(op, unidentified, ranks=(3, 4))
    # The channel dim (position 1) is blocked under any pad, spatial dims only
    # where that axis carries the pad.  A conv1d has no height axis: its only
    # spatial output is the width, pad_j, in the last position.
    if len(out_sizes) == 4:
        # (position, pad) per spatial axis: H at 2, W at 3.
        padded_axes: list[tuple[int, int]] = [(2, pads[0]), (3, pads[1])]
    else:
        # Rank-3 conv1d output [N, C, W_out]: the width, pad_j, is last.
        padded_axes = [(2, pads[1])]
    # A size-1 dim has no var and nothing to split.
    return frozenset(
        _dim_var(pos_to_var, pos, unidentified)
        for pos in [1] + [pos for pos, pad in padded_axes if pad > 0]
        if pos in pos_to_var
    )


@dataclass(eq=False)
class WindowedReductionNode(ComputeNode):
    """A pool or a convolution: a reduction over a kernel window that slides
    across the output's spatial dims."""

    # A pool's or a conv's window is read through SuperDSC's own window fields,
    # not ordinary coordinates, so it needs no overlapping-window split.
    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS & ~Restriction.OVERLAPPING_WINDOW
        | Restriction.STRIDED_SPATIAL_UNSPLIT
        | Restriction.PADDED_POOL_SPATIAL
        | Restriction.PADDED_CONV_SPATIAL
        | Restriction.REDUCTION_WINDOW_UNSPLIT
    )

    # The op's reduction type (a pool or a conv); empty on a node made with no IR.
    reduction_type: str = field(default="", kw_only=True)
    # Each set from the op's IR as ``derived`` returns it, empty on a node made
    # with no IR. A forward conv's kernel dims wider than one.
    kernel_dims: int | Exception = field(default=0, kw_only=True)
    # A strided window's output spatial vars.
    strided_spatial_syms: tuple[Symbol, ...] | Exception = field(
        default=(), kw_only=True
    )
    # A padded pool's padded output spatial vars, each with its extent and pad.
    padded_pool_vars: tuple[tuple[Symbol, int, int], ...] | Exception = field(
        default=(), kw_only=True
    )
    # A padded depthwise conv's channel and padded output spatial vars.
    padded_conv_vars: frozenset[Symbol] | Exception = field(
        default=frozenset(), kw_only=True
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, Reduction)
            and op.data.reduction_type in POOL_OPS | CONV_OPS
        )

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        assert isinstance(op.data, Reduction)
        return {
            **super().fields_from_ir(op),
            "reduction_type": op.data.reduction_type,
            "kernel_dims": derived(lambda: _conv_kernel_dims(op)),
            "strided_spatial_syms": derived(lambda: _strided_spatial_syms(op)),
            "padded_pool_vars": derived(lambda: _padded_pool_vars(op)),
            "padded_conv_vars": derived(lambda: _padded_conv_vars(op)),
        }


@dataclass(eq=False)
class ReductionNode(ComputeNode):
    """A plain reduction: a ``Reduction`` of no kind with rules of its own (a
    matmul, top-k, keep_by_index, pool or conv), whose partial results across
    cores the backend combines along at most one split reduction dim."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS | Restriction.MULTI_AXIS_REDUCTION_UNSPLIT
    )

    # The reduction vars a cross-shard ring reduction (sharded_hbm) splits; None
    # when the op is not one, or on a node made with no IR.
    ring_pinned_syms: frozenset[Symbol] | None = field(default=None, kw_only=True)

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, Reduction)
            and not any(kind.matches(op) for kind in _STRUCTURED_REDUCTIONS)
        )

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        return {
            **super().fields_from_ir(op),
            "ring_pinned_syms": (
                frozenset(getattr(op, "shard_pinned_splits", {}) or {})
                if getattr(op, "shard_ring_reduction", False)
                else None
            ),
        }


@dataclass(eq=False)
class PointwiseNode(ComputeNode):
    """An elementwise op (an ``ir.Pointwise``), such as a copy between two
    layouts."""

    RESTRICTIONS: ClassVar[Restriction] = (
        ComputeNode.RESTRICTIONS
        | Restriction.RESTICKIFY_PADDING_UNSPLIT
        | Restriction.DIRECT_READ_SOURCE_STICKS
    )

    # The graph-input read a looped staged copy may turn into (``direct_read_of``);
    # None for any other op, or on a node made with no IR.
    direct_read: tuple[MemoryDep, FixedTiledLayout] | None = field(
        default=None, kw_only=True
    )

    @classmethod
    def matches(cls, op: Operation | Buffer) -> bool:
        return isinstance(op, ComputedBuffer) and isinstance(op.data, Pointwise)

    @classmethod
    def fields_from_ir(cls, op: ComputedBuffer) -> dict[str, Any]:
        return {**super().fields_from_ir(op), "direct_read": direct_read_of(op)}


@dataclass(eq=False)
class OpaqueNode(OpNode):
    """An op that is no ``ComputedBuffer`` (an extern kernel, a fallback): the
    solve has no kernel to divide, and its output has no device size."""


# The reductions with rules of their own, which the plain-reduction rule leaves
# to them.
_STRUCTURED_REDUCTIONS: tuple[type[ComputeNode], ...] = (
    MatmulNode,
    TopKNode,
    KeepByIndexNode,
    WindowedReductionNode,
)

#: The kinds of compute op with rules of their own, each a ``ComputeNode``
#: subclass. No op matches two of them.
COMPUTE_KINDS: tuple[type[ComputeNode], ...] = (
    *_STRUCTURED_REDUCTIONS,
    ScanNode,
    ReductionNode,
    PointwiseNode,
)
