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

import bisect
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import sympy

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.scratchpad.sog.flags import PortFact
from torch_spyre._inductor.scratchpad.sog.steps import Step

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.sog.nodes import OpNode


@dataclass(frozen=True)
class Axis:
    """One iteration variable of an op."""

    symbol: sympy.Symbol
    extent: sympy.Expr
    reduction: bool = False


@dataclass(frozen=True)
class WorkSplit:
    """How an op's work divides across cores: a factor above 1 per split axis, in
    the node's axis order."""

    factors: tuple[tuple[Axis, int], ...] = ()

    def factor(self, axis: Axis) -> int:
        return next((factor for a, factor in self.factors if a == axis), 1)

    @property
    def cores_used(self) -> int:
        return math.prod(factor for _, factor in self.factors)


@dataclass(eq=False, kw_only=True)
class InPort:
    """How one operand is read: its index expression and the tensor dim each axis
    walks in it."""

    name: str
    operand: int
    index: sympy.Expr
    axis_map: dict[Axis, int] = field(default_factory=dict)
    facts: PortFact = PortFact.NONE
    node: "OpNode | None" = None
    edge: "DataEdge | None" = None


@dataclass(eq=False, kw_only=True)
class OutPort:
    """How an op writes its output: the tensor dim each axis walks."""

    axis_map: dict[Axis, int] = field(default_factory=dict)
    facts: PortFact = PortFact.NONE
    node: "OpNode | None" = None
    edges: list["DataEdge"] = field(default_factory=list)


def _position(step: Step) -> int:
    assert step.position is not None, "a step on an edge needs its position"
    return step.position


@dataclass(eq=False, kw_only=True)
class DataEdge:
    """A value passing from one op's out port to another's in port, through steps."""

    src: OutPort
    dst: InPort
    in_place: bool | None = None
    steps: list[Step] = field(default_factory=list)

    def read_layout(self) -> FixedTiledLayout:
        """The layout the consumer reads: the last step's, else the producer's."""
        for step in reversed(sorted(self.steps, key=_position)):
            if step.layout is not None:
                return step.layout
        assert self.src.node is not None and self.src.node.layout is not None
        return self.src.node.layout

    def read_view(self) -> PerCoreView | None:
        """The view the consumer reads: the last step's, else the producer's."""
        for step in reversed(sorted(self.steps, key=_position)):
            if step.view is not None:
                return step.view
        assert self.src.node is not None
        return self.src.node.view


def _consumer(edge: DataEdge) -> "OpNode":
    assert edge.dst.node is not None, "the consumer is not in a graph"
    return edge.dst.node


@dataclass(eq=False)
class SpyreOptimizationGraph:
    """The program the allocator plans over: op nodes in program order, joined by
    data edges.

    ``cuts`` holds the positions in ``nodes`` where the solve cut a loop nest.
    """

    nodes: list["OpNode"] = field(default_factory=list)
    data_edges: list[DataEdge] = field(default_factory=list)
    cuts: set[int] = field(default_factory=set)
    _steps: dict["OpNode", int] = field(default_factory=dict, repr=False)

    def add(self, node: "OpNode") -> "OpNode":
        self._steps[node] = len(self.nodes)
        self.nodes.append(node)
        for port in (*node.in_ports(), node.out_port()):
            port.node = node
        return node

    def connect(self, out: OutPort, in_port: InPort) -> DataEdge:
        """Join an out port to the in port it feeds, keeping ``data_edges`` in
        topological order."""
        assert in_port.edge is None, "an in port has one edge"
        edge = DataEdge(src=out, dst=in_port)
        in_port.edge = edge
        out.edges.append(edge)
        bisect.insort(self.data_edges, edge, key=self._consumer_order)
        return edge

    def step(self, node: "OpNode") -> int:
        """The node's position in program order."""
        return self._steps[node]

    def lifetime(self, node: "OpNode") -> tuple[int, int]:
        """The program steps the node's output is live over, first write to last
        read."""
        assert getattr(node, "writes_into", None) is None, (
            "a node that writes into another has no lifetime of its own"
        )
        first = self.step(node)
        readers = (self.step(_consumer(edge)) for edge in node.out_port().edges)
        return first, max(readers, default=first)

    def _consumer_order(self, edge: DataEdge) -> tuple[int, int]:
        return self.step(_consumer(edge)), _consumer(edge).in_ports().index(edge.dst)
