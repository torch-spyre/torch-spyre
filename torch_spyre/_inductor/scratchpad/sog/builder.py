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

from collections.abc import Iterable
from typing import TYPE_CHECKING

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

from torch_spyre._C import ElementArrangement, get_device_size_in_bytes
from torch_spyre._inductor.constants import CONV_OPS, POOL_OPS, STAGGERED_EAS
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_facts import counted_loop_path, enclosing_loops
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.padding import _restickify_input, is_restickify_op
from torch_spyre._inductor.pass_utils import (
    concretize_expr,
    op_read_writes,
    trip_count_estimate,
    try_device_coordinates,
)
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
    ScatterNode,
    iteration_axes,
    is_loop_carry_update,
)
from torch_spyre._inductor.scratchpad.sog.steps import Restickify
from torch_spyre._inductor.scratchpad.sog.tiling import TileAxis, TileSpec
from torch_spyre._inductor.work_division import deferred_work_division
from torch_spyre._inductor.work_division_constraints import (
    _direct_read_source_dep,
    overlapping_coordinate_extents,
)

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.allocator import DrainPlan

# Reads these ops make through dedicated window fields, not overlapping coordinates.
_WINDOWED_OPS = frozenset({*CONV_OPS, *POOL_OPS})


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
    op: Operation, axes: tuple[Axis, ...], deferred: set[str]
) -> WorkSplit | None:
    """The division the work-division pass committed for ``op``; ``None`` while the
    solve still owns it."""
    if op.get_name() in deferred:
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
        self, lowering: GraphLowering, *, division_is_fixed: bool = False
    ) -> SpyreOptimizationGraph:
        """``division_is_fixed`` is the allocator's: a drain is planned only when the
        solve chooses the division."""
        with V.set_graph_handler(lowering):
            return _Build(self, lowering, division_is_fixed).run()


class _Build:
    def __init__(
        self, builder: Builder, lowering: GraphLowering, division_is_fixed: bool
    ) -> None:
        self.hardware = builder.hardware
        self.factory = builder.ops
        self.lowering = lowering
        self.division_is_fixed = division_is_fixed
        self.graph = SpyreOptimizationGraph()
        self.leaf_ops = list(all_ops(lowering.operations))
        self.op_of = {op.get_name(): op for op in self.leaf_ops}
        self.deferred = deferred_work_division(lowering)
        self.restickify_ops = {
            name: op
            for name, op in self.op_of.items()
            if is_restickify_op(op, lowering)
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
        self._set_deferred_writes()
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

    def _stick(self, node: OpNode) -> int | None:
        return None if node.layout is None else stick_host_dim(node.layout)

    def _add_node(self, op: Operation) -> None:
        node = self.factory.make(op)
        node.loop_path = counted_loop_path(op)
        node.stick = self._stick(node)
        if isinstance(node, ComputeNode):
            node.work_split = committed_work_split(op, node.axes, self.deferred)
            node.tiling = loop_tiling(op)
            if is_loop_carry_update(op):
                node.writes_into = self.node_of[op._loop_carry_record.storage_name]
        self.graph.add(node)
        self.node_of[op.get_name()] = node

    def _add_restickify(self, op: ComputedBuffer) -> None:
        assert isinstance(op.layout, FixedTiledLayout)
        source = _restickify_input(op, self.lowering)[0].name
        depth = self.depth_of[source] + 1 if source in self.depth_of else 0
        axes = iteration_axes(op)
        step = Restickify(
            name=op.get_name(),
            axes=axes,
            work_split=committed_work_split(op, axes, self.deferred),
            pinned=True,
            position=depth,
            layout=op.layout,
            footprint=get_device_size_in_bytes(op.layout.device_layout),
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
                        and _direct_read_source_dep(op) is not None
                    ):
                        facts |= PortFact.DIRECT_READ_SOURCE
                port.facts = facts & self.hardware.facts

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
        from torch_spyre._inductor.scratchpad.allocator import validated_drain_plans

        plans: dict[str, DrainPlan] = validated_drain_plans(
            self.lowering,
            division_is_fixed=self.division_is_fixed,
            program=LoopProgram(self.lowering),
        )
        for storage_name, plan in plans.items():
            storage = self.node_of[storage_name]
            if isinstance(storage, ComputeNode):
                storage.deferred_write = self.node_of[plan.anchor_op.get_name()]
