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

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import sympy
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import (
    ComputedBuffer,
    ExternKernel,
    InputBuffer,
    Layout,
    MutationLayoutSHOULDREMOVE,
    NopKernel,
    NoneLayout,
    Operation,
    Pointwise,
    Reduction,
    Scatter,
)
from torch._inductor.utils import sympy_index_symbol
from torch._inductor.virtualized import V

from torch_spyre._C import ElementArrangement
from torch_spyre._inductor.constants import (
    CONV2D_FWD_OP,
    CONV_OPS,
    POOL_OPS,
    STAGGERED_EAS,
)
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_facts import (
    JOINT_TILING_AND_DIVISION_ATTR,
    enclosing_loops,
    is_looped,
)
from torch_spyre._inductor.propagate_hints import get_op_hints
from torch_spyre._inductor.wsr.loop_tiling_common import _raw_to_squeezed_pos
from torch_spyre._inductor.loop_node import LoopCarryRecord
from torch_spyre._inductor.pass_utils import (
    _is_matmul_op,
    concretize_expr,
    direct_read_source_dep,
    find_matmul_generated_var,
    find_reduction_var,
    find_scan_var,
    get_matmul_n_size,
    host_coordinates,
    identify_matmul_inputs,
    indirect_info_from_op,
    is_index_masking_op,
    is_topk,
    partial_index_entry_syms,
    shared_indirect_data_syms,
    input_layout_for_operation,
    is_cpu_host_buffer,
    is_scan,
    iteration_space_from_op,
    op_read_writes,
)
from torch_spyre._inductor.scratchpad.sog.flags import PortFact, Restriction
from torch_spyre._inductor.scratchpad.sog.graph import (
    Axis,
    CoarseTileLocal,
    InPort,
    OutPort,
    WorkSplit,
)
from torch_spyre._inductor.scratchpad.sog.solve_facts import DivisionMenu
from torch_spyre._inductor.scratchpad.sog.steps import Restickify
from torch_spyre._inductor.scratchpad.sog.tiling import TileSpec

if TYPE_CHECKING:
    from torch._inductor.ir import Buffer

    from torch_spyre._inductor.scratchpad.sog.hardware import OpFactory
    from torch_spyre._inductor.work_division import TensorDep


_Port = TypeVar("_Port", InPort, OutPort)


def _ports_of_type(node: "OpNode", port_type: type[_Port]) -> Iterator[_Port]:
    for field in fields(node):
        value = getattr(node, field.name)
        for item in value if isinstance(value, tuple) else (value,):
            if isinstance(item, port_type):
                yield item


@dataclass(eq=False, kw_only=True)
class OpNode(ABC):
    """What every node has. Never instantiated: every node is a concrete subclass.

    ``view`` is the node's own per-core view and ``footprint`` the per-core bytes
    the solve placed. ``live_from`` and ``live_until`` are the program steps its
    lifetime starts at and is held to when that is not its first write and last
    read. ``matches`` tests an IR op with the predicates codegen uses; ``from_ir``
    reads the node from it.
    """

    name: str  # the op's buffer name in the GraphLowering
    layout: FixedTiledLayout | None
    loop_path: tuple[int, ...] = ()
    stick: int | None = None  # None: the solve decides
    resident: bool | None = None
    offset: int | None = None
    footprint: int | None = None
    view: PerCoreView | None = None
    live_from: int | None = None
    live_until: int | None = None
    # The ops that read this value's HBM drain, the collective first, when the
    # value is staged in LX and drained once before them.
    drain_readers: tuple[str, ...] = ()
    # The divisions the solve chooses from, when the builder was asked for them.
    division_menu: DivisionMenu | None = None

    def in_ports(self) -> tuple[InPort, ...]:
        """Every in port, in operand order."""
        return tuple(sorted(_ports_of_type(self, InPort), key=lambda p: p.operand))

    def out_port(self) -> OutPort | None:
        """The output port, ``None`` for a node that writes no buffer."""
        return next(_ports_of_type(self, OutPort), None)

    @classmethod
    @abstractmethod
    def matches(cls, op: "Operation | Buffer") -> bool: ...

    @classmethod
    @abstractmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "OpNode": ...


def stick_host_dim(layout: FixedTiledLayout) -> int | None:
    """The host dim the layout's stick runs along, or ``None`` when the stick is
    sparse (a reduction collapsed it)."""
    stick_stride = layout.device_layout.stride_map[-1]
    sizes = [concretize_expr(size) for size in layout.size]
    strides = [concretize_expr(stride) for stride in layout.stride]
    matching = [dim for dim, stride in enumerate(strides) if stride == stick_stride]
    # A size-1 dim shares its stride with the dim that holds the stick.
    return next((dim for dim in matching if sizes[dim] > 1), next(iter(matching), None))


def layout_facts(layout: FixedTiledLayout | None) -> PortFact:
    """The port facts a tensor's element arrangement gives."""
    if layout is None:
        return PortFact.NONE
    arrangement = layout.device_layout.element_arrangement
    facts = PortFact.NONE
    if arrangement == ElementArrangement.QFP8WT:
        facts |= PortFact.QFP8WT
    if arrangement in STAGGERED_EAS:
        facts |= PortFact.STAGGERED_EA
    return facts


def _tiled_layout_or_none(op: "Operation | Buffer") -> FixedTiledLayout | None:
    layout = op.maybe_get_layout()
    return layout if isinstance(layout, FixedTiledLayout) else None


@dataclass(eq=False, kw_only=True)
class InputNode(OpNode):
    out: OutPort

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, InputBuffer)

    @classmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "InputNode":
        return cls(name=op.get_name(), layout=_tiled_layout_or_none(op), out=OutPort())


def is_loop_carry_update(op: "Operation | Buffer") -> bool:
    """Whether a loop carry names ``op`` as the update that writes its storage."""
    record = getattr(op, "_loop_carry_record", None)
    return isinstance(record, LoopCarryRecord) and record.update_name == op.get_name()


def _is_unmodelled_mutation(op: "Operation | Buffer") -> bool:
    """An in-place write that is neither a loop-carry update nor a scatter."""
    return (
        isinstance(op, ComputedBuffer)
        and isinstance(op.layout, MutationLayoutSHOULDREMOVE)
        and not isinstance(op.data, Scatter)
        and not is_loop_carry_update(op)
    )


@dataclass(eq=False, kw_only=True)
class OpaqueNode(OpNode):
    """An op the solve does not plan: its output stays in HBM. ``out`` is ``None``
    when it writes no buffer."""

    inputs: tuple[InPort, ...]
    out: OutPort | None
    # The split factors the solve gave an op it does not model, by iteration symbol:
    # the op has no axes here, but it may still be divided (an in-place update).
    division: dict[sympy.Symbol, int] | None = None

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return (
            isinstance(op, (ExternKernel, NopKernel))
            or (isinstance(op, ComputedBuffer) and op.is_no_op())
            or is_cpu_host_buffer(op)
            or _is_unmodelled_mutation(op)
        )

    @classmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "OpaqueNode":
        reads = [dep for dep in op_read_writes(op).reads if hasattr(dep, "name")]
        layout = op.maybe_get_layout()
        return cls(
            name=op.get_name(),
            layout=_tiled_layout_or_none(op),
            resident=False,
            inputs=tuple(
                InPort(
                    name=f"in{i}",
                    operand=i,
                    index=dep.index if isinstance(dep, MemoryDep) else sympy.S.Zero,
                    source=dep.name,
                )
                for i, dep in enumerate(reads)
            ),
            out=None if layout is None or isinstance(layout, NoneLayout) else OutPort(),
        )


def _memory_reads(op: ComputedBuffer) -> list[MemoryDep]:
    return [dep for dep in op_read_writes(op).reads if isinstance(dep, MemoryDep)]


def _write(op: ComputedBuffer) -> MemoryDep:
    (write,) = op_read_writes(op).writes
    assert isinstance(write, MemoryDep)
    return write


def _host_layout(buffer: "Operation | Buffer") -> Layout:
    layout = buffer.get_layout()
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        return layout.real_layout()
    return layout


def _read_layout(op: ComputedBuffer, name: str) -> FixedTiledLayout | None:
    """The layout ``op`` reads buffer ``name`` in, after its input overrides."""
    layout = input_layout_for_operation(
        op, name, _host_layout(V.graph.get_buffer(name))
    )
    return layout if isinstance(layout, FixedTiledLayout) else None


def iteration_axes(op: ComputedBuffer) -> tuple[Axis, ...]:
    """One axis per iteration variable: the output's, then the reduction's."""
    written = _write(op).ranges
    reducing = isinstance(op.data, Reduction)
    return tuple(
        Axis(symbol, extent, reduction=reducing and symbol not in written)
        for symbol, extent in iteration_space_from_op(op).items()
    )


def _walks(
    layout: Layout,
    dep: MemoryDep,
    op: ComputedBuffer,
    axes: dict[sympy.Symbol, Axis],
) -> tuple[dict[Axis, int], dict[int, frozenset[Axis]]]:
    """The host dim of the tensor each axis walks (the first dim, if it walks two),
    and the axes that walk each host dim."""
    first: dict[Axis, int] = {}
    by_dim: dict[int, frozenset[Axis]] = {}
    for dim, coordinate in enumerate(host_coordinates(layout, dep, None, op=op)):
        walking = [axes[s] for s in coordinate.free_symbols if s in axes]
        for axis in walking:
            first.setdefault(axis, dim)
        by_dim[dim] = frozenset(walking)
    return first, by_dim


def _axis_map(
    layout: Layout,
    dep: MemoryDep,
    op: ComputedBuffer,
    axes: dict[sympy.Symbol, Axis],
) -> dict[Axis, int]:
    """The host dim of the tensor each axis walks; the first dim, if it walks two."""
    return _walks(layout, dep, op, axes)[0]


def stick_axis(
    op: ComputedBuffer, dep: MemoryDep, axes: dict[sympy.Symbol, Axis]
) -> Axis | None:
    """The axis that walks the stick dim of the tensor ``dep`` addresses, ``None``
    when that tensor's stick is sparse or no axis walks it."""
    layout = _host_layout(V.graph.get_buffer(dep.name))
    if not isinstance(layout, FixedTiledLayout):
        return None
    stick = stick_host_dim(layout)
    return next(
        (a for a, dim in _axis_map(layout, dep, op, axes).items() if dim == stick),
        None,
    )


def _in_port(
    name: str,
    operand: int,
    dep: MemoryDep,
    op: ComputedBuffer,
    axes: dict[sympy.Symbol, Axis],
) -> InPort:
    axis_map, axes_by_dim = _walks(
        _host_layout(V.graph.get_buffer(dep.name)), dep, op, axes
    )
    return InPort(
        name=name,
        operand=operand,
        index=dep.index,
        axis_map=axis_map,
        axes_by_dim=axes_by_dim,
        source=dep.name,
    )


def _destination_port(
    name: str, operand: int, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
) -> InPort:
    write = _write(op)
    axis_map, axes_by_dim = _walks(_host_layout(op), write, op, axes)
    return InPort(
        name=name,
        operand=operand,
        index=write.index,
        axis_map=axis_map,
        axes_by_dim=axes_by_dim,
    )


@dataclass(eq=False, kw_only=True)
class ComputeNode(OpNode):
    """An op that runs. Never instantiated.

    Each subclass says which IR ops it represents (``matches``) and how its ports
    read them (``operands_from_ir``).
    """

    RESTRICTIONS: ClassVar[Restriction]
    # What holds for every op kind, so no subclass lists it.
    COMMON_RESTRICTIONS: ClassVar[Restriction] = (
        Restriction.PADDED_REDUCTION_UNSPLIT
        | Restriction.ALIGNED_OWNERSHIP
        | Restriction.OVERLAPPING_WINDOW_UNSPLIT
        | Restriction.COARSE_TILE_LOCAL_UNSPLIT
    )
    # The common ones a class does not take.
    EXEMPT_RESTRICTIONS: ClassVar[Restriction] = Restriction(0)
    axes: tuple[Axis, ...]
    out: OutPort
    writes_into: OpNode | None = None
    work_split: WorkSplit | None = None
    # The factors each axis may take, ``None`` for an op with no work division.
    split_domain: dict[Axis, tuple[int, ...]] | None = None
    # The tensor deps the work-division rules judge the node by, ``None`` for an op
    # the work-division pass never divides.
    input_deps: "tuple[TensorDep, ...] | None" = None
    output_dep: "TensorDep | None" = None
    # The coarse-tile dims the op's loops tile; ``None`` for an op in no loop, or one
    # whose tiling and division were chosen together.
    coarse_tile_local: CoarseTileLocal | None = None
    tiling: TileSpec | None = None
    deferred_write: OpNode | None = None

    @classmethod
    @abstractmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        """The node's ports, and any field only this type has, by field name."""

    @classmethod
    def from_ir(cls, op: "Operation | Buffer", factory: "OpFactory") -> "ComputeNode":
        assert isinstance(op, ComputedBuffer)
        axes = iteration_axes(op)
        by_symbol = {axis.symbol: axis for axis in axes}
        axis_map, axes_by_dim = _walks(_host_layout(op), _write(op), op, by_symbol)
        out = OutPort(
            axis_map=axis_map, axes_by_dim=axes_by_dim, index=_write(op).index
        )
        node = cls(
            name=op.get_name(),
            layout=_tiled_layout_or_none(op),
            axes=axes,
            out=out,
            **cls.operands_from_ir(op, by_symbol),
        )
        node.coarse_tile_local = coarse_tile_local(op)
        node.out.facts = layout_facts(node.layout) & factory.hardware.facts
        for port in node.in_ports():
            layout = (
                node.layout if port.source is None else _read_layout(op, port.source)
            )
            port.facts = layout_facts(layout) & factory.hardware.facts
        return node


def coarse_tile_local(op: ComputedBuffer) -> CoarseTileLocal | None:
    """The dims the loops ``op`` sits in tile, with their extents.

    Each loop level names a tiled dim by its raw position in ``op.data.ranges`` (a
    reduction position is offset by their count); the raw-to-squeezed table gives
    its ``d{i}`` iteration symbol. A position past the op's own rank, inherited
    un-remapped by a node inserted after the loops were planned, has nothing of that
    dim in the op's space and is skipped.
    """
    if not is_looped(op) or getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False):
        return None
    raw_to_squeezed = _raw_to_squeezed_pos(op)
    output_ranges = op.data.ranges
    # A reduction combine buffer inherits its reduction's tiled dims but has no
    # reduction ranges of its own.
    reduction_ranges = getattr(op.data, "reduction_ranges", None)
    tiled: list[tuple[sympy.Symbol, sympy.Expr]] = []

    def collect(raw_pos: int, ranges: Sequence[sympy.Expr], raw_base: int) -> None:
        local_pos = raw_pos - raw_base
        squeezed = raw_to_squeezed.get(raw_pos)
        if local_pos < len(ranges) and squeezed is not None:
            tiled.append((sympy_index_symbol(f"d{squeezed}"), ranges[local_pos]))

    levels = enclosing_loops(op)
    for level in levels:
        for pos in level.tiled_dims:
            collect(pos, output_ranges, 0)
    if reduction_ranges is not None:
        for level in levels:
            for pos in level.tiled_reduction_dims:
                collect(len(output_ranges) + pos, reduction_ranges, len(output_ranges))
    hinted_dims: set[str] = set()
    for _, hint_dict in sorted(get_op_hints(op).items()):
        hinted_dims.update(hint_dict.get("work_div") or {})
    loop_var_dims = getattr(op, "work_div_loop_info", {})
    return CoarseTileLocal(
        tiled=tuple(tiled),
        hinted_dims=frozenset(hinted_dims),
        loop_var_dims=tuple(
            (sym, tuple(names)) for sym, names in loop_var_dims.items()
        ),
    )


def _derived(
    derive: Callable[[ComputedBuffer], set[sympy.Symbol]], op: ComputedBuffer
) -> "frozenset[sympy.Symbol] | Unsupported":
    """What ``derive`` finds for ``op``, or the ``Unsupported`` it raises: a rule
    reads the field when it runs, and raises it then."""
    try:
        return frozenset(derive(op))
    except Unsupported as error:
        return error


def _single(deps: list[MemoryDep], what: str, op: ComputedBuffer) -> MemoryDep:
    if len(deps) != 1:
        raise Unsupported(f"{op.get_name()}: expected one {what}, got {len(deps)}")
    return deps[0]


def _loop_trips(op: ComputedBuffer) -> int:
    """How many times the op's enclosing loops run it; 1 when a trip count is not a
    number."""
    try:
        trips = 1
        for level in enclosing_loops(op):
            trips *= concretize_expr(level.trip_count)
        return int(trips)
    except Exception:
        return 1


@dataclass(eq=False, kw_only=True)
class PointwiseNode(ComputeNode):
    RESTRICTIONS = (
        Restriction.WHOLE_STICKS
        | Restriction.POINTWISE_STICKS
        | Restriction.RESTICKIFY_PADDING_UNSPLIT
        | Restriction.DIRECT_READ_SOURCE_UNSPLIT
    )
    inputs: tuple[InPort, ...]
    # The graph input a staged copy was elided from, with its dep and layout, and how
    # many times the op runs; ``None`` and ``1`` when there is no such copy.
    direct_read: tuple[MemoryDep, FixedTiledLayout] | None = None
    loop_trips: int = 1
    # A copy that moves the stick, kept as a node of its own (a loop carry's
    # storage): its input and output stick on any axes.
    relayout: bool = False

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, ComputedBuffer) and isinstance(op.data, Pointwise)

    @classmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        reads = _memory_reads(op)
        return {
            "inputs": tuple(
                _in_port(f"in{i}", i, dep, op, axes) for i, dep in enumerate(reads)
            ),
            "direct_read": direct_read_source_dep(op),
            "loop_trips": _loop_trips(op),
        }


@dataclass(eq=False, kw_only=True)
class ScanNode(PointwiseNode):
    """A prefix scan: it reads and writes as a pointwise op does, and the dim it
    runs along stays on one core."""

    RESTRICTIONS = PointwiseNode.RESTRICTIONS | Restriction.SCAN_AXIS_UNSPLIT
    # The iteration var of the scanned dim, or the ``Unsupported`` that deriving it
    # raised.
    scan_syms: "frozenset[sympy.Symbol] | Unsupported" = frozenset()

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return is_scan(op)

    @classmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        return {
            **super().operands_from_ir(op, axes),
            "scan_syms": _derived(lambda scan: {find_scan_var(scan)}, op),
        }


@dataclass(eq=False, kw_only=True)
class MatmulNode(ComputeNode):
    RESTRICTIONS = (
        Restriction.WHOLE_STICKS
        | Restriction.MATMUL_STICKS
        | Restriction.ENCODED_K_UNSPLIT
    )
    x: InPort
    y: InPort
    k: Axis
    # ``None`` when N has size one: no loop symbol walks it.
    n: Axis | None

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, ComputedBuffer) and _is_matmul_op(op)

    @classmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        reads = _memory_reads(op)
        write = _write(op)
        x, y = identify_matmul_inputs(reads, write)
        return {
            "x": _in_port("x", 0, x, op, axes),
            "y": _in_port("y", 1, y, op, axes),
            "k": axes[find_reduction_var([x, y], write)],
            # With N of size one, ``find_matmul_generated_var`` would fall back to
            # the output's last var, a batch dim, as ``propagate_layouts`` knows.
            "n": (
                None
                if get_matmul_n_size(op) == 1
                else axes[find_matmul_generated_var(y, x, write, op)]
            ),
        }


@dataclass(eq=False, kw_only=True)
class ReductionNode(ComputeNode):
    RESTRICTIONS = Restriction.WHOLE_STICKS | Restriction.MULTI_AXIS_REDUCTION_UNSPLIT
    src: InPort | None  # None: an empty reduction reads nothing
    others: tuple[InPort, ...] = ()  # the reads after the first: a conv's weights
    # The dims a cross-shard ring reduction splits (sharded_hbm), ``None`` when the
    # op is not one.
    ring_pinned_syms: frozenset[sympy.Symbol] | None = None

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, ComputedBuffer) and isinstance(op.data, Reduction)

    @classmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        reads = _memory_reads(op)
        # A reduction over no elements (an empty output) loads nothing: Inductor
        # folds the body to its constant.
        src, *others = reads or [None]
        return {
            "src": None if src is None else _in_port("src", 0, src, op, axes),
            "others": tuple(
                _in_port(f"other{i}", i, dep, op, axes)
                for i, dep in enumerate(others, start=1)
            ),
            "ring_pinned_syms": (
                frozenset(getattr(op, "shard_pinned_splits", None) or {})
                if getattr(op, "shard_ring_reduction", False)
                else None
            ),
        }


# The reductions with a class of their own have their own blocking or combine rules,
# so the rule for plain reductions does not apply to them.
STRUCTURED_REDUCTION_RESTRICTIONS = (
    ReductionNode.RESTRICTIONS & ~Restriction.MULTI_AXIS_REDUCTION_UNSPLIT
)


@dataclass(eq=False, kw_only=True)
class TopKNode(ReductionNode):
    """A top-k: the search axes stay whole and the K axis splits in few enough
    results per core. ``k`` is the output axis absent from every read, ``None``
    when there is not exactly one."""

    RESTRICTIONS = STRUCTURED_REDUCTION_RESTRICTIONS | Restriction.TOPK_SPLITS
    k: Axis | None = None

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return is_topk(op)

    @classmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        read_symbols = {
            symbol
            for dep in _memory_reads(op)
            for symbol in dep.index.free_symbols
            if isinstance(symbol, sympy.Symbol)
        }
        candidates = [
            symbol
            for symbol in _write(op).index.free_symbols
            if isinstance(symbol, sympy.Symbol) and symbol not in read_symbols
        ]
        k = axes.get(candidates[0]) if len(candidates) == 1 else None
        return {**super().operands_from_ir(op, axes), "k": k}


def _strided_spatial_syms(op: ComputedBuffer) -> tuple[sympy.Symbol, ...]:
    """The output spatial vars a strided pool or convolution writes: the last two of
    a convolution, the last one of a pool. Splitting them produces incorrect
    per-core DSM addressing."""
    op_info = getattr(op.data, "op_info", None)
    if not isinstance(op_info, dict):
        return ()
    # Convs record their geometry under conv_params, pools under pool_params; the
    # same reasoning applies to both.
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
    ranges = list(_write(op).ranges)
    # A strided pool only needs the INNERMOST spatial dim blocked.
    return tuple(
        sym
        for sym in (ranges[-2:] if is_conv_op else ranges[-1:])
        if isinstance(sym, sympy.Symbol)
    )


@dataclass(eq=False, kw_only=True)
class WindowedReductionNode(ReductionNode):
    """A pool or a convolution: its kernel window stays on one core. ``kernel_dims``
    counts the kernel dims wider than 1 of a forward convolution, and
    ``strided_spatial_syms`` are the output spatial vars of a strided window: the
    last two of a convolution, the last one of a pool, none when unstrided."""

    # Their windows are realized through dedicated SDSC fields, not coordinates.
    EXEMPT_RESTRICTIONS = Restriction.OVERLAPPING_WINDOW_UNSPLIT
    RESTRICTIONS = (
        STRUCTURED_REDUCTION_RESTRICTIONS
        | Restriction.WINDOW_UNSPLIT
        | Restriction.STRIDED_SPATIAL_UNSPLIT
    )
    reduction_type: str
    kernel_dims: int = 0
    strided_spatial_syms: tuple[sympy.Symbol, ...] = ()

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, Reduction)
            and op.data.reduction_type in {*POOL_OPS, *CONV_OPS}
        )

    @classmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        assert isinstance(op.data, Reduction)
        op_info = getattr(op.data, "op_info", None)
        conv_params = (
            op_info.get("conv_params", {}) if isinstance(op_info, dict) else {}
        )
        kernel_dims = (
            sum(int(conv_params.get(name, 1)) > 1 for name in ("kernel_h", "kernel_w"))
            if op.data.reduction_type == CONV2D_FWD_OP
            else 0
        )
        return {
            **super().operands_from_ir(op, axes),
            "reduction_type": op.data.reduction_type,
            "kernel_dims": kernel_dims,
            "strided_spatial_syms": _strided_spatial_syms(op),
        }


@dataclass(eq=False, kw_only=True)
class KeepByIndexNode(ReductionNode):
    """A keep_by_index or mask_by_index: ``others`` holds the indices operand."""

    RESTRICTIONS = (
        STRUCTURED_REDUCTION_RESTRICTIONS
        | Restriction.KEEP_BY_INDEX_K_SPLIT
        | Restriction.KEEP_BY_INDEX_SEARCH_UNSPLIT
        | Restriction.KEEP_BY_INDEX_ADJACENT_UNSPLIT
    )

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return is_index_masking_op(op)


@dataclass(eq=False, kw_only=True)
class GatherNode(ComputeNode):
    RESTRICTIONS = (
        Restriction.WHOLE_STICKS
        | Restriction.INDIRECT_ACCESS
        | Restriction.RESTICKIFY_PADDING_UNSPLIT
    )
    table: InPort
    index: InPort
    # The iteration vars the table's data dims and a partial index stick's entry dim
    # walk, or the ``Unsupported`` that deriving them raised.
    shared_data_syms: "frozenset[sympy.Symbol] | Unsupported" = frozenset()
    partial_entry_syms: "frozenset[sympy.Symbol] | Unsupported" = frozenset()

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return (
            isinstance(op, ComputedBuffer)
            and isinstance(op.data, Pointwise)
            and any(dep.is_indirect() for dep in _memory_reads(op))
        )

    @classmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        index_names, _, _ = indirect_info_from_op(op)
        reads = _memory_reads(op)
        table = _single([d for d in reads if d.is_indirect()], "gather table", op)
        index = _single([d for d in reads if d.name in index_names], "index", op)
        return {
            "table": _in_port("table", 0, table, op, axes),
            "index": _in_port("index", 1, index, op, axes),
            "shared_data_syms": _derived(shared_indirect_data_syms, op),
            "partial_entry_syms": _derived(partial_index_entry_syms, op),
        }


@dataclass(eq=False, kw_only=True)
class ScatterNode(ComputeNode):
    RESTRICTIONS = Restriction.WHOLE_STICKS | Restriction.INDIRECT_ACCESS
    dest: InPort
    index: InPort
    values: InPort | None  # None: the scatter stores a constant
    # As for a gather, for the destination's data dims.
    shared_data_syms: "frozenset[sympy.Symbol] | Unsupported" = frozenset()
    partial_entry_syms: "frozenset[sympy.Symbol] | Unsupported" = frozenset()

    @classmethod
    def matches(cls, op: "Operation | Buffer") -> bool:
        return isinstance(op, ComputedBuffer) and isinstance(op.data, Scatter)

    @classmethod
    def operands_from_ir(
        cls, op: ComputedBuffer, axes: dict[sympy.Symbol, Axis]
    ) -> dict[str, Any]:
        index_names, _, _ = indirect_info_from_op(op)
        reads = _memory_reads(op)
        if not index_names:
            # Into a size-1 dim Inductor folds the index to 0 in the store address,
            # so only the load in the store function still reads it: the index is
            # the read the value function does not make.
            value_names = {dep.name for dep in op.data.get_reads()}
            index_names = {d.name for d in reads if d.name not in value_names}
        index = _single([d for d in reads if d.name in index_names], "index", op)
        # A scatter of a constant (``scatter_(dim, index, value)``) reads only its
        # index.
        value_reads = [d for d in reads if d.name not in index_names]
        values = _single(value_reads, "values", op) if value_reads else None
        return {
            "dest": _destination_port("dest", 0, op, axes),
            "index": _in_port("index", 1, index, op, axes),
            "values": None
            if values is None
            else _in_port("values", 2, values, op, axes),
            "shared_data_syms": _derived(shared_indirect_data_syms, op),
            "partial_entry_syms": _derived(partial_index_entry_syms, op),
        }


# The card's op classes decide the restrictions here. For more than one card each
# node should instead hold a card-side OpCard, chosen by the op factory, carrying
# the restrictions and the behaviour that varies by card. See "Subclass per card, or
# a bridge" in the spyre-roadmap plan plans/lx-allocator.md.
def restrictions(node: ComputeNode | Restickify) -> Restriction:
    return (type(node).RESTRICTIONS | ComputeNode.COMMON_RESTRICTIONS) & ~(
        type(node).EXEMPT_RESTRICTIONS
    )
