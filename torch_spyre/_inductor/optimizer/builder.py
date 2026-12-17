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

from collections.abc import Iterable, Mapping

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    Operation,
    Reduction,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V

from torch_spyre._C import ElementArrangement
from torch_spyre._inductor.constants import CONV_OPS, POOL_OPS, STAGGERED_EAS
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_facts import counted_loop_path, enclosing_loops
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.padding import _restickify_input, is_restickify_op
from torch_spyre._inductor.pass_utils import (
    op_read_writes,
    trip_count_estimate,
    try_device_coordinates,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.scratchpad.boundary_clones import validated_drain_plans
from torch_spyre._inductor.optimizer.buffer_reader import read_solve_facts
from torch_spyre._inductor.optimizer.division_menus import DivisionMenus
from torch_spyre._inductor.optimizer.division_pairs import read_division_pairs
from torch_spyre._inductor.optimizer.flags import PortFact, common, union
from torch_spyre._inductor.optimizer.graph import (
    DataEdge,
    InPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.work_division import (
    Axis,
    CoreDivision,
    WorkDivisionContext,
    _has_span_floors,
    deferred_work_division,
    op_axes,
    work_division_context_for_op,
)
from torch_spyre._inductor.optimizer.hardware import (
    Hardware,
    OpFactory,
    UnsupportedOp,
)
from torch_spyre._inductor.optimizer.nodes import (
    ComputeNode,
    InputNode,
    OpNode,
    OpaqueNode,
    ScatterNode,
    is_loop_carry_update,
    _write,
    stick_axis,
    stick_host_dim,
)
from torch_spyre._inductor.optimizer.relayout_edges import read_relayout_edges
from torch_spyre._inductor.optimizer.solve_facts import SolveReadOptions
from torch_spyre._inductor.optimizer.steps import Restickify, Step
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec
from torch_spyre._inductor.scratchpad.utils import (
    buffer_lifetimes,
    is_loop_carry_storage,
)
from torch_spyre._inductor.work_division_constraints import (
    _direct_read_source_dep,
    overlapping_coordinate_extents,
)

# Reads these ops make through dedicated window fields, not overlapping coordinates.
_WINDOWED_OPS = frozenset({*CONV_OPS, *POOL_OPS})


def layout_facts(layout: FixedTiledLayout | None) -> PortFact | None:
    """The port facts a tensor's element arrangement gives; None when it gives
    none."""
    if layout is None:
        return None
    arrangement = layout.device_layout.element_arrangement
    facts: PortFact | None = None
    if arrangement == ElementArrangement.QFP8WT:
        facts = PortFact.QFP8WT
    if arrangement in STAGGERED_EAS:
        facts = union(facts, PortFact.STAGGERED_EA)
    return facts


def reads_overlapping_window(layout: FixedTiledLayout, dep: MemoryDep) -> bool:
    """Whether a read's device coordinates sweep overlapping element ranges."""
    coordinates = try_device_coordinates(layout.device_layout, dep, None)
    for coordinate in coordinates[:-1] if coordinates else ():
        symbols = coordinate.free_symbols
        if any(symbol not in dep.ranges for symbol in symbols):
            continue
        try:
            ranges = {symbol: int(dep.ranges[symbol]) for symbol in symbols}
        except TypeError:
            continue
        if overlapping_coordinate_extents(coordinate, ranges):
            return True
    return False


def committed_core_division(
    op: Operation, axes: tuple[Axis, ...], deferred: set[str], division_is_fixed: bool
) -> CoreDivision | None:
    """The division the work-division pass committed for ``op``, pinned only where
    the allocator keeps it (``division_is_fixed``); ``None`` where the solve decides
    it, as for every op under co-optimization or while the op is deferred."""
    if not division_is_fixed or op.get_name() in deferred:
        return None
    ownership = getattr(op, "iteration_space_ownership", None)
    slices = {} if ownership is None else ownership.work_slices
    return CoreDivision(
        tuple(
            (axis, int(slices[axis.symbol]))
            for axis in axes
            if int(slices.get(axis.symbol, 1)) > 1
        )
    )


def division_context(
    op: Operation, tiling: TileSpec | None = None, node: ComputeNode | None = None
) -> WorkDivisionContext | None:
    """What ``op`` is divided by, under a ``tiling`` the factors of one tile (a tile
    can lift a span floor the whole op has). ``None`` for an op the work-division
    pass never divides, one whose span floors cannot be met, or a tiling with no
    per-tile frame. ``node`` carries the op's rules, made from ``op`` when ``None``."""
    if not _has_span_floors(op):
        return None
    assert isinstance(op, ComputedBuffer)
    try:
        context = work_division_context_for_op(op, tiling=tiling, node=node)
    except Unsupported:
        return None
    if context is None:
        assert tiling is not None, "an untiled op always has a context"
    return context


def domain_of(
    context: WorkDivisionContext, axes: tuple[Axis, ...]
) -> dict[Axis, tuple[int, ...]]:
    """The factors each axis may be split by in ``context``: whole sticks where the
    axis is stuck, inside the op's allowed splits and its span floors, and only 1
    where the op blocks splitting."""
    domain: dict[Axis, tuple[int, ...]] = {}
    for axis in axes:
        if axis.symbol not in context.it_space_adjusted:
            continue
        factors = context.factor_domain(axis.symbol)
        if axis.symbol in context.constraints.blocked:
            factors = [factor for factor in factors if factor == 1]
        domain[axis] = tuple(factors)
    return domain


def split_domain(
    op: Operation, axes: tuple[Axis, ...], tiling: TileSpec | None = None
) -> dict[Axis, tuple[int, ...]] | None:
    """The factors each axis of ``op`` may be split by (see :func:`domain_of`).
    ``None`` where :func:`division_context` has no context."""
    context = division_context(op, tiling)
    return None if context is None else domain_of(context, axes)


def loop_tiling(op: Operation) -> TileSpec | None:
    """The tiling of the counted loops around ``op``; ``None`` outside a loop."""
    levels = enclosing_loops(op)
    if not levels:
        return None
    count = [trip_count_estimate(level.trip_count) for level in levels]
    return TileSpec(
        tuple(
            TileAxis(host_dim=dim, count=trips, is_reduction=reduction)
            for level, trips in zip(levels, count)
            for dims, reduction in (
                (level.tiled_dims, False),
                (level.tiled_reduction_dims, True),
            )
            for dim in dims
        )
    )


def _unwrapped(buffer):
    while isinstance(buffer, (TensorBox, StorageBox)):
        buffer = buffer.data
    return buffer


class Builder:
    """Reads a lowered graph into a SpyreOptimizationGraph for one card, changing
    nothing in it."""

    def __init__(self, hardware: Hardware) -> None:
        self.hardware = hardware
        self.ops = OpFactory(hardware)
        # "name (IR class)" of each op of the last build that no node class
        # matched.
        self.unmatched: list[tuple[str, str]] = []

    def build(
        self,
        lowering: GraphLowering,
        *,
        division_is_fixed: bool = False,
        solve: SolveReadOptions | None = None,
        menus: DivisionMenus | None = None,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> SpyreOptimizationGraph:
        """``division_is_fixed`` is the allocator's: the committed work divisions are
        pinned, and a drain is planned only when the solve chooses the division.
        ``solve`` asks for what the solve reads of each buffer, which depends on what
        the allocator collected before the build. With ``menus``, which needs
        ``solve``, every op also carries the divisions the solve chooses from; an op
        in ``span_overflow_menus`` chooses among its menu's tilings only."""
        with V.set_graph_handler(lowering):
            state = _Build(
                self, lowering, division_is_fixed, solve, menus, span_overflow_menus
            )
            graph = state.run()
        self.unmatched = state.unmatched
        return graph


class _Build:
    def __init__(
        self,
        builder: Builder,
        lowering: GraphLowering,
        division_is_fixed: bool,
        solve: SolveReadOptions | None,
        menus: DivisionMenus | None,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None,
    ) -> None:
        self.hardware = builder.hardware
        self.factory = builder.ops
        self.lowering = lowering
        self.division_is_fixed = division_is_fixed
        self.solve = solve
        self.menus = menus
        self.span_overflow_menus = span_overflow_menus
        self.graph = SpyreOptimizationGraph(division_is_fixed=division_is_fixed)
        self.leaf_ops = list(all_ops(lowering.operations))
        self.op_of = {op.get_name(): op for op in self.leaf_ops}
        self.deferred = deferred_work_division(lowering)
        # A loop carry's storage is written again by its update, so it is a node of
        # its own even when its first value is a restickify copy.
        self.restickify_ops = {
            name: op
            for name, op in self.op_of.items()
            if is_restickify_op(op, lowering) and not is_loop_carry_storage(op)
        }
        self.node_of: dict[str, OpNode] = {}
        self.step_of: dict[str, Restickify] = {}
        self.restickify_source: dict[str, str] = {}
        self.depth_of: dict[str, int] = {}
        self.unmatched: list[tuple[str, str]] = []

    def run(self) -> SpyreOptimizationGraph:
        self._add_inputs()
        for op in self.leaf_ops:
            name = op.get_name()
            if name in self.restickify_ops:
                self._add_restickify(op)
            else:
                self._add_node(op)
        self._connect_edges()
        self._set_port_facts()
        self._set_deferred_writes()
        self._set_lifetimes()
        if self.solve is not None:
            self.graph.solve = read_solve_facts(
                self.lowering, self.solve, division_is_fixed=self.division_is_fixed
            )
        self._set_division_menus()
        return self.graph

    def _set_division_menus(self) -> None:
        if self.menus is None:
            return
        assert self.solve is not None, "the division menus are read with the solve"
        entry_of: dict[str, OpNode | Restickify] = {**self.node_of, **self.step_of}
        menus = self.menus.build(
            self.lowering,
            program=self.solve.program,
            allow_deferred_read_candidates=True,
            span_overflow_menus=self.span_overflow_menus,
        )
        for name, menu in menus.items():
            entry_of[name].division_menu = menu
        assert self.graph.solve is not None
        self.graph.solve.pairs = read_division_pairs(
            self.lowering, menus, self.graph.solve
        )
        if self.solve.relayout_pricing is not None:
            self.graph.solve.relayouts = read_relayout_edges(
                self.lowering,
                menus,
                self.graph.solve,
                self.solve.relayout_pricing,
                program=self.solve.program,
            )

    def _read_names(self) -> Iterable[str]:
        for op in self.leaf_ops:
            for dep in op_read_writes(op).reads:
                if hasattr(dep, "name"):
                    yield dep.name

    def _add_inputs(self) -> None:
        read = dict.fromkeys(self._read_names())
        graph_inputs = [n for n in self.lowering.graph_input_names if n in read]
        others = [n for n in read if n not in self.op_of and n not in graph_inputs]
        for name in (*graph_inputs, *others):
            buffer = _unwrapped(self.lowering.get_buffer(name))
            if buffer is None:
                raise Unsupported(f"{name}: read, but no buffer of that name exists")
            node = self.factory.make(buffer)
            assert isinstance(node, InputNode)
            if name not in graph_inputs:
                node.resident = False
            node.stick = self._stick(node)
            self.graph.add(node)
            self.node_of[name] = node

    def _stick(self, node: OpNode) -> int | None:
        return None if node.layout is None else stick_host_dim(node.layout)

    def _add_node(self, op: Operation) -> None:
        try:
            node = self.factory.make(op)
        except UnsupportedOp:
            # The rest of the graph is still planned: the op's output stays in HBM.
            self.unmatched.append((op.get_name(), type(op).__name__))
            node = OpaqueNode.from_ir(op, self.factory)
        node.loop_path = counted_loop_path(op)
        node.stick = self._stick(node)
        if isinstance(node, ComputeNode):
            node.core_division = committed_core_division(
                op, node.axes, self.deferred, self.division_is_fixed
            )
            context = division_context(op, node=node)
            if context is not None:
                node.split_domain = domain_of(context, node.axes)
                node.division_frame = context.frame()
            node.tiling = loop_tiling(op)
            if is_loop_carry_update(op):
                node.writes_into = self.node_of[op._loop_carry_record.storage_name]
        self.graph.add(node)
        self.node_of[op.get_name()] = node

    def _add_restickify(self, op: ComputedBuffer) -> None:
        assert isinstance(op.layout, FixedTiledLayout)
        source = _restickify_input(op, self.lowering)[0].name
        depth = self.depth_of[source] + 1 if source in self.depth_of else 0
        axes = op_axes(op)
        by_symbol = {axis.symbol: axis for axis in axes}
        (read,) = [
            dep for dep in op_read_writes(op).reads if isinstance(dep, MemoryDep)
        ]
        step = Restickify(
            read_stick_axis=stick_axis(op, read, by_symbol),
            write_stick_axis=stick_axis(op, _write(op), by_symbol),
            name=op.get_name(),
            axes=axes,
            core_division=committed_core_division(
                op, axes, self.deferred, self.division_is_fixed
            ),
            split_domain=split_domain(op, axes),
            pinned=True,
            position=depth,
            layout=op.layout,
        )
        self.graph.add_pinned_step(step)
        self.step_of[op.get_name()] = step
        self.restickify_source[op.get_name()] = source
        self.depth_of[op.get_name()] = depth

    def _connect_edges(self) -> None:
        for node in self.graph.nodes:
            for port in node.in_ports():
                if port.source is None:
                    continue
                steps: list[Restickify] = []
                source = port.source
                while source in self.restickify_source:
                    steps.append(self.step_of[source])
                    source = self.restickify_source[source]
                producer = self.node_of[source]
                out = producer.out_port()
                if out is None:
                    # An ordering dependency on an op that writes no buffer.
                    continue
                edge = self.graph.connect(out, port)
                edge.steps.extend(reversed(steps))
                if isinstance(node, ComputeNode) and node.writes_into is producer:
                    edge.in_place = True

    def _set_port_facts(self) -> None:
        for node in self.graph.nodes:
            op = self.op_of.get(node.name)
            out = node.out_port()
            if out is not None:
                layout = node.layout
                if layout is None and isinstance(node, ComputeNode):
                    layout = node.writes_into.layout if node.writes_into else None
                out.facts = common(layout_facts(layout), self.hardware.facts)
            for port in node.in_ports():
                if port.edge is None:
                    layout = node.layout if isinstance(node, ScatterNode) else None
                    port.facts = common(layout_facts(layout), self.hardware.facts)
                    continue
                layout = self._read_layout(port.edge)
                facts = layout_facts(layout)
                if isinstance(node, ComputeNode):
                    assert op is not None and isinstance(op, ComputedBuffer)
                    if (
                        layout is not None
                        and self._overlaps(op)
                        and reads_overlapping_window(layout, self._read_dep(op, port))
                    ):
                        facts = union(facts, PortFact.OVERLAPPING_READ)
                    record = getattr(op, "_read_copy_elision_record", None)
                    if (
                        record is not None
                        and port.source == record.copy_name
                        and _direct_read_source_dep(op) is not None
                    ):
                        facts = union(facts, PortFact.DIRECT_READ_SOURCE)
                port.facts = common(facts, self.hardware.facts)

    @staticmethod
    def _read_layout(edge: DataEdge) -> FixedTiledLayout | None:
        """The layout the consumer reads, ``None`` for a producer with no tiled one."""
        producer = edge.src.node
        assert producer is not None
        if not edge.steps and producer.layout is None:
            return None
        return edge.read_layout()

    @staticmethod
    def _overlaps(op: ComputedBuffer) -> bool:
        return not (
            isinstance(op.data, Reduction) and op.data.reduction_type in _WINDOWED_OPS
        )

    @staticmethod
    def _read_dep(op: ComputedBuffer, port: InPort) -> MemoryDep:
        return next(
            dep
            for dep in op_read_writes(op).reads
            if isinstance(dep, MemoryDep)
            and dep.name == port.source
            and dep.index == port.index
        )

    def _set_deferred_writes(self) -> None:
        plans = validated_drain_plans(
            self.lowering,
            division_is_fixed=self.division_is_fixed,
            program=LoopProgram(self.lowering),
        )
        for storage_name, plan in plans.items():
            storage = self.node_of[storage_name]
            if isinstance(storage, ComputeNode):
                storage.deferred_write = self.node_of[plan.anchor_op.get_name()]
                if plan.collective is None:
                    # The storage is held to the graph exit so nothing shares its
                    # address before the drain reads it.
                    storage.live_until = len(self.graph.order) - 1

    def _set_lifetimes(self) -> None:
        """Record where a lifetime is not first write to last read: a graph input
        is live from its first read, and a loop holds a value that crosses it for
        as long as :func:`buffer_lifetimes` says. Only a widening is recorded: the
        last read is the graph's own, and a relayout ends its source's life at the
        copy, before the read."""
        graph = self.graph
        entry_of: dict[str, OpNode | Step] = {**self.node_of, **self.step_of}
        program = LoopProgram(self.lowering)
        lifetimes = buffer_lifetimes(program)
        position = [graph.step(entry_of[op.get_name()]) for op in self.leaf_ops]
        for node in graph.nodes:
            if isinstance(node, InputNode):
                reads = [graph.step(r) for _, r in graph.readers(node)]
                if reads:
                    node.live_from = min(reads)
        for name, (start, end) in lifetimes.items():
            entry = entry_of.get(name)
            if entry is None:
                continue
            uses = program.uses(name)
            if start < uses[0]:
                first = (
                    graph.step(entry) if entry.live_from is None else entry.live_from
                )
                entry.live_from = min(first, position[start])
            if end > uses[-1] + 1:
                last = position[min(end, len(position)) - 1]
                entry.live_until = max(last, entry.live_until or 0)
