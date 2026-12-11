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

from collections.abc import Callable, Iterable, Mapping
from typing import Any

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

from torch_spyre._inductor.constants import CONV_OPS, POOL_OPS
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.insert_restickify import _fixed_tiled
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_facts import counted_loop_path, enclosing_loops
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.padding import _restickify_input, is_restickify_op
from torch_spyre._inductor.propagate_layouts import LayoutCandidate
from torch_spyre._inductor.pass_utils import (
    direct_read_source_dep,
    overlapping_coordinate_extents,
    op_read_writes,
    trip_count_estimate,
    try_device_coordinates,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    validated_drain_plans,
)
from torch_spyre._inductor.scratchpad.sog.buffer_reader import (
    loop_widenings,
    read_solve_facts,
)
from torch_spyre._inductor.scratchpad.sog.division_menus import DivisionMenus
from torch_spyre._inductor.scratchpad.sog.division_pairs import read_division_pairs
from torch_spyre._inductor.scratchpad.sog.flags import PortFact
from torch_spyre._inductor.scratchpad.sog.graph import (
    Axis,
    DataEdge,
    InPort,
    SpyreOptimizationGraph,
    WorkSplit,
)
from torch_spyre._inductor.scratchpad.sog.hardware import Hardware, OpFactory
from torch_spyre._inductor.scratchpad.sog.nodes import (
    ComputeNode,
    InputNode,
    OpNode,
    PointwiseNode,
    ScatterNode,
    coarse_tile_local,
    iteration_axes,
    is_loop_carry_update,
    layout_facts,
    _write,
    stick_axis,
    stick_host_dim,
)
from torch_spyre._inductor.scratchpad.sog.pinned_sticks import pinned_stick_ops
from torch_spyre._inductor.scratchpad.sog.relayout_edges import read_relayout_edges
from torch_spyre._inductor.scratchpad.sog.solve_facts import SolveReadOptions
from torch_spyre._inductor.scratchpad.sog.steps import Restickify, Step
from torch_spyre._inductor.scratchpad.sog.sticks import candidates_by_stick
from torch_spyre._inductor.scratchpad.sog.tiling import TileAxis, TileSpec
from torch_spyre._inductor.scratchpad.utils import is_loop_carry_storage
from torch_spyre._inductor.work_division import (
    TensorDep,
    _has_span_floors,
    deferred_work_division,
    division_tensor_deps,
    work_division_context_for_op,
)


# Reads these ops make through dedicated window fields, not overlapping coordinates.
_WINDOWED_OPS = frozenset({*CONV_OPS, *POOL_OPS})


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


def committed_work_split(
    op: Operation, axes: tuple[Axis, ...], deferred: set[str], pinned: bool
) -> WorkSplit | None:
    """The division the work-division pass committed for ``op``, held only where the
    solve keeps it (``pinned``); ``None`` where the solve decides it, as for every op
    under co-optimization or while the op is deferred."""
    if not pinned or op.get_name() in deferred:
        return None
    ownership = getattr(op, "iteration_space_ownership", None)
    slices = {} if ownership is None else ownership.work_slices
    return WorkSplit(
        tuple(
            (axis, int(slices[axis.symbol]))
            for axis in axes
            if int(slices.get(axis.symbol, 1)) > 1
        )
    )


def split_domain(
    op: Operation,
    axes: tuple[Axis, ...],
    node: ComputeNode | None = None,
    tiling: TileSpec | None = None,
) -> dict[Axis, tuple[int, ...]] | None:
    """The factors each axis of ``op`` may be split by: whole sticks where the axis
    is stuck, inside the op's allowed splits and its span floors, and only 1 where
    the op blocks splitting. Under a ``tiling`` they are the factors of one tile,
    the frame the solve's menu offers that tiling's divisions in. ``None`` for an
    op the work-division pass never divides, one whose span floors cannot be met,
    or a tiling with no per-tile frame."""
    if not _has_span_floors(op):
        return None
    assert isinstance(op, ComputedBuffer)
    try:
        context = work_division_context_for_op(op, tiling=tiling, node=node)
    except Unsupported:
        return None
    if context is None:
        assert tiling is not None, "an untiled op always has a context"
        return None
    domain: dict[Axis, tuple[int, ...]] = {}
    for axis in axes:
        if axis.symbol not in context.it_space_adjusted:
            continue
        factors = context.factor_domain(axis.symbol)
        if axis.symbol in context.constraints.blocked:
            factors = [factor for factor in factors if factor == 1]
        domain[axis] = tuple(factors)
    return domain


def division_deps(
    op: Operation,
) -> tuple[tuple[TensorDep, ...] | None, TensorDep | None]:
    """The tensor deps the work-division rules judge ``op`` by, ``(None, None)`` for
    an op the work-division pass never divides or one it cannot divide."""
    if not _has_span_floors(op):
        return None, None
    assert isinstance(op, ComputedBuffer)
    try:
        input_tds, output_td = division_tensor_deps(op)
    except Unsupported:
        return None, None
    return tuple(input_tds), output_td


def restickify_fields(op: ComputedBuffer) -> dict[str, Any]:
    """The fields of a ``Restickify`` step that the op performing it decides: all
    but its name, its division and its place in the program."""
    axes = iteration_axes(op)
    by_symbol = {axis.symbol: axis for axis in axes}
    (read,) = [dep for dep in op_read_writes(op).reads if isinstance(dep, MemoryDep)]
    input_deps, output_dep = division_deps(op)
    return {
        "axes": axes,
        "read_stick_axis": stick_axis(op, read, by_symbol),
        "write_stick_axis": stick_axis(op, _write(op), by_symbol),
        "split_domain": split_domain(op, axes),
        "input_deps": input_deps,
        "output_dep": output_dep,
        "coarse_tile_local": coarse_tile_local(op),
    }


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

    def build(
        self,
        lowering: GraphLowering,
        *,
        solve: SolveReadOptions | None = None,
        menus: DivisionMenus | None = None,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
        solve_sticks: bool = False,
    ) -> SpyreOptimizationGraph:
        """``solve`` asks for what the solve reads of each buffer, which depends on
        what the allocator collected before the build. With ``menus``, every op also
        carries the divisions the solve chooses from; an op in ``span_overflow_menus``
        chooses among its menu's tilings only. With ``solve_sticks`` the stick of
        every op the layout passes did not pin, and the position of every step, is
        left to the solve."""
        with V.set_graph_handler(lowering):
            return _Build(
                self,
                lowering,
                solve,
                menus,
                span_overflow_menus,
                solve_sticks,
            ).run()


class _Build:
    def __init__(
        self,
        builder: Builder,
        lowering: GraphLowering,
        solve: SolveReadOptions | None,
        menus: DivisionMenus | None,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None,
        solve_sticks: bool,
    ) -> None:
        self.hardware = builder.hardware
        self.solve_sticks = solve_sticks
        self.pinned_sticks = pinned_stick_ops(lowering) if solve_sticks else set()
        # The layouts the stick rules offer each op whose stick is left open.
        self.open_candidates: dict[str, dict[int | None, list[LayoutCandidate]]] = {}
        self.factory = builder.ops
        self.lowering = lowering
        self.solve = solve
        self.menus = menus
        self.span_overflow_menus = span_overflow_menus
        # Whether every op's division is held at the one work division committed.
        self.divisions_pinned = menus is not None and menus.pin_all
        self.graph = SpyreOptimizationGraph()
        self.leaf_ops = list(all_ops(lowering.operations))
        self.program = LoopProgram(lowering)
        self.op_of = {op.get_name(): op for op in self.leaf_ops}
        self.deferred = deferred_work_division(lowering)
        relayouts = {
            name for name, op in self.op_of.items() if is_restickify_op(op, lowering)
        }
        # A loop carry's storage is written again by its update, so it is a node of
        # its own even when its first value is a relayout copy.
        self.relayout_nodes = {
            name for name in relayouts if is_loop_carry_storage(self.op_of[name])
        }
        self.restickify_ops = {
            name: self.op_of[name] for name in relayouts - self.relayout_nodes
        }
        self.node_of: dict[str, OpNode] = {}
        self.step_of: dict[str, Restickify] = {}
        self.restickify_source: dict[str, str] = {}
        self.depth_of: dict[str, int] = {}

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
        drain_plans = validated_drain_plans(self.lowering, program=self.program)
        self._set_deferred_writes(drain_plans)
        self._set_lifetimes()
        if self.solve is not None:
            self.graph.solve = read_solve_facts(
                self.lowering,
                options=self.solve,
                drain_plans=drain_plans,
                program=self.program,
            )
        self._set_division_menus()
        return self.graph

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

    def _stick(self, node: OpNode, op: Operation | None = None) -> int | None:
        if node.layout is None:
            return None
        if op is not None and self._leaves_stick_open(node, op):
            return None
        return stick_host_dim(node.layout)

    def _leaves_stick_open(self, node: OpNode, op: Operation) -> bool:
        """Whether the solve chooses ``node``'s stick: it is a compute op no layout
        pass pinned, and the stick rules still offer the layout the passes gave it."""
        if (
            not self.solve_sticks
            or not isinstance(node, ComputeNode)
            or not isinstance(op, ComputedBuffer)
            or node.layout is None
            or node.name in self.pinned_sticks
        ):
            return False
        offered = candidates_by_stick(op)
        if not any(
            candidate.layout == node.layout.device_layout
            for candidates in offered.values()
            for candidate in candidates
        ):
            return False
        self.open_candidates[node.name] = offered
        return True

    def _add_node(self, op: Operation) -> None:
        node = self.factory.make(op)
        node.loop_path = counted_loop_path(op)
        node.stick = self._stick(node, op)
        if isinstance(node, PointwiseNode) and node.name in self.relayout_nodes:
            node.relayout = True
        if isinstance(node, ComputeNode):
            node.work_split = committed_work_split(
                op, node.axes, self.deferred, self.divisions_pinned
            )
            node.split_domain = split_domain(op, node.axes, node)
            node.input_deps, node.output_dep = division_deps(op)
            node.tiling = loop_tiling(op)
            if is_loop_carry_update(op):
                node.writes_into = self.node_of[op._loop_carry_record.storage_name]
        self.graph.add(node)
        self.node_of[op.get_name()] = node

    def _add_restickify(self, op: ComputedBuffer) -> None:
        assert isinstance(op.layout, FixedTiledLayout)
        source = _restickify_input(op, self.lowering)[0].name
        depth = self.depth_of[source] + 1 if source in self.depth_of else 0
        fields = restickify_fields(op)
        step = Restickify(
            **fields,
            name=op.get_name(),
            work_split=committed_work_split(
                op, fields["axes"], self.deferred, self.divisions_pinned
            ),
            pinned=True,
            position=None if self.solve_sticks else depth,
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
                out.facts = layout_facts(layout) & self.hardware.facts
                if node.name in self.open_candidates:
                    out.facts_by_stick = self._facts_by_stick(node)
            for port in node.in_ports():
                if port.edge is None:
                    layout = node.layout if isinstance(node, ScatterNode) else None
                    port.facts = layout_facts(layout) & self.hardware.facts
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
                        facts |= PortFact.OVERLAPPING_READ
                    record = getattr(op, "_read_copy_elision_record", None)
                    if (
                        record is not None
                        and port.source == record.copy_name
                        and direct_read_source_dep(op) is not None
                    ):
                        facts |= PortFact.DIRECT_READ_SOURCE
                port.facts = facts & self.hardware.facts
                producer = port.edge.src.node
                if (
                    producer is not None
                    and producer.name in self.open_candidates
                    and not port.edge.steps
                ):
                    port.facts_by_stick = self._facts_by_stick(
                        producer,
                        self._overlap_fact(op, port)
                        if isinstance(node, ComputeNode)
                        else None,
                    )

    def _facts_by_stick(
        self,
        node: OpNode,
        extra: Callable[[FixedTiledLayout], PortFact] | None = None,
    ) -> dict[int | None, PortFact]:
        """The facts of ``node``'s layout under each stick it may take: those of any
        candidate with that stick, plus what ``extra`` finds in the layout."""
        assert node.layout is not None
        table: dict[int | None, PortFact] = {}
        for stick, candidates in self.open_candidates[node.name].items():
            facts = PortFact.NONE
            for candidate in candidates:
                layout = _fixed_tiled(node.layout, candidate.layout)
                facts |= layout_facts(layout)
                if extra is not None:
                    facts |= extra(layout)
            table[stick] = facts & self.hardware.facts
        return table

    def _overlap_fact(
        self, op: ComputedBuffer, port: InPort
    ) -> Callable[[FixedTiledLayout], PortFact]:
        dep = self._read_dep(op, port) if self._overlaps(op) else None

        def overlap(layout: FixedTiledLayout) -> PortFact:
            if dep is not None and reads_overlapping_window(layout, dep):
                return PortFact.OVERLAPPING_READ
            return PortFact.NONE

        return overlap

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

    def _set_deferred_writes(self, plans: dict[str, DrainPlan]) -> None:
        for storage_name, plan in plans.items():
            storage = self.node_of[storage_name]
            if not isinstance(storage, ComputeNode):
                continue
            storage.deferred_write = self.node_of[plan.anchor_op.get_name()]
            if plan.collective is None:
                # The storage is held to the graph exit so nothing shares its
                # address before the drain reads it.
                storage.live_until = len(self.graph.order) - 1
            # The push repoints every post-loop access at the drain.
            accesses = {op.get_name() for op in plan.post_loop_accesses}
            for edge in storage.out.edges:
                if edge.dst.node is not None and edge.dst.node.name in accesses:
                    edge.reads_drain = True

    def _set_division_menus(self) -> None:
        if self.menus is None:
            return
        entry_of: dict[str, OpNode | Restickify] = {**self.node_of, **self.step_of}
        menus = self.menus.build(
            self.lowering,
            allow_deferred_read_candidates=True,
            span_overflow_menus=self.span_overflow_menus,
            program=self.program,
        )
        for name, menu in menus.items():
            entry_of[name].division_menu = menu
        if self.graph.solve is not None:
            self.graph.solve.pairs = read_division_pairs(
                self.lowering, menus, self.graph.solve
            )
            if self.solve is not None and self.solve.relayout_pricing is not None:
                self.graph.solve.relayouts = read_relayout_edges(
                    self.lowering,
                    menus,
                    self.graph.solve,
                    self.solve.relayout_pricing,
                    program=self.program,
                )

    def _set_lifetimes(self) -> None:
        """Record where a lifetime is not first write to last read: a graph input
        is live from its first read, and a counted loop holds a value that crosses
        it for the loop's whole body."""
        graph = self.graph
        entry_of: dict[str, OpNode | Step] = {**self.node_of, **self.step_of}
        # The program's slots are the flat positions of ``self.leaf_ops``.
        self.program.check_current(self.lowering, where="_set_lifetimes")
        starts, ends = loop_widenings(self.program)
        position = [graph.step(entry_of[op.get_name()]) for op in self.leaf_ops]
        for node in graph.nodes:
            if isinstance(node, InputNode):
                reads = [graph.step(r) for _, r in graph.readers(node)]
                if reads:
                    node.live_from = min(reads)
        for name, start in starts.items():
            entry = entry_of.get(name)
            if entry is not None:
                first = (
                    graph.step(entry) if entry.live_from is None else entry.live_from
                )
                entry.live_from = min(first, position[start])
        for name, end in ends.items():
            entry = entry_of.get(name)
            if entry is not None and end > 0:
                last = position[min(end, len(position)) - 1]
                entry.live_until = max(last, entry.live_until or 0)
