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

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    Operation,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V

from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.pass_utils import (
    op_read_writes,
)
from torch_spyre._inductor.optimizer.graph import (
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.work_division import (
    Axis,
    CoreDivision,
    _has_span_floors,
    deferred_work_division,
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
    OpaqueNode,
)


def committed_core_division(
    op: Operation, axes: tuple[Axis, ...], deferred: set[str]
) -> CoreDivision | None:
    """The division the work-division pass committed for ``op``; ``None`` while the
    solve still owns it."""
    if op.get_name() in deferred:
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


def split_domain(
    op: Operation, axes: tuple[Axis, ...]
) -> dict[Axis, tuple[int, ...]] | None:
    """The factors each axis of ``op`` may be split by: whole sticks where the axis
    is stuck, inside the op's allowed splits and its span floors, and only 1 where
    the op blocks splitting. ``None`` for an op the work-division pass never
    divides, or one whose span floors cannot be met."""
    if not _has_span_floors(op):
        return None
    assert isinstance(op, ComputedBuffer)
    try:
        context = work_division_context_for_op(op)
    except Unsupported:
        return None
    assert context is not None, "an untiled op always has a context"
    domain: dict[Axis, tuple[int, ...]] = {}
    for axis in axes:
        if axis.symbol not in context.it_space_adjusted:
            continue
        factors = context.factor_domain(axis.symbol)
        if axis.symbol in context.constraints.blocked:
            factors = [factor for factor in factors if factor == 1]
        domain[axis] = tuple(factors)
    return domain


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

    def build(self, lowering: GraphLowering) -> SpyreOptimizationGraph:
        with V.set_graph_handler(lowering):
            state = _Build(self, lowering)
            graph = state.run()
        self.unmatched = state.unmatched
        return graph


class _Build:
    def __init__(self, builder: Builder, lowering: GraphLowering) -> None:
        self.factory = builder.ops
        self.lowering = lowering
        self.graph = SpyreOptimizationGraph()
        self.leaf_ops = list(all_ops(lowering.operations))
        self.op_of = {op.get_name(): op for op in self.leaf_ops}
        self.deferred = deferred_work_division(lowering)
        self.unmatched: list[tuple[str, str]] = []

    def run(self) -> SpyreOptimizationGraph:
        self._add_inputs()
        for op in self.leaf_ops:
            self._add_node(op)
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
            self.graph.add(node)

    def _add_node(self, op: Operation) -> None:
        try:
            node = self.factory.make(op)
        except UnsupportedOp:
            # The rest of the graph is still planned: the op's output stays in HBM.
            self.unmatched.append((op.get_name(), type(op).__name__))
            node = OpaqueNode.from_ir(op, self.factory)
        if isinstance(node, ComputeNode):
            node.core_division = committed_core_division(op, node.axes, self.deferred)
            node.split_domain = split_domain(op, node.axes)
        self.graph.add(node)
