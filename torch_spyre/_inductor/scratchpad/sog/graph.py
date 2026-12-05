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
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import sympy

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.scratchpad.sog.flags import PortFact
from torch_spyre._inductor.scratchpad.sog.solve_facts import SolveFacts
from torch_spyre._inductor.scratchpad.sog.steps import Relayout, Step

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.sog.nodes import OpNode


@dataclass(frozen=True)
class Axis:
    """One iteration variable of an op."""

    symbol: sympy.Symbol
    extent: sympy.Expr
    reduction: bool = False


@dataclass(frozen=True)
class CoarseTileLocal:
    """What the coarse-tile loops an op sits in tile, for the rule that keeps those
    dims whole: each tiled dim's iteration symbol with its extent in the op's own
    ranges, and the user ``work_div`` hints (dim names, and the dim names each
    iteration symbol walks) that let a dim split anyway."""

    tiled: tuple[tuple[sympy.Symbol, sympy.Expr], ...] = ()
    hinted_dims: frozenset[str] = frozenset()
    loop_var_dims: tuple[tuple[sympy.Symbol, tuple[str, ...]], ...] = ()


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
    # The axes that walk each tensor dim; an axis that walks two dims is in both.
    axes_by_dim: dict[int, frozenset[Axis]] = field(default_factory=dict)
    facts: PortFact = PortFact.NONE
    # The facts the read has under each stick its producer may take, when the stick
    # is open; ``None`` when they hold whatever the stick.
    facts_by_stick: dict[int | None, PortFact] | None = None
    source: str | None = None  # the buffer the operand reads, None if it reads none
    view: PerCoreView | None = None  # how the consumer slices what it reads
    node: "OpNode | None" = None
    edge: "DataEdge | None" = None


@dataclass(eq=False, kw_only=True)
class OutPort:
    """How an op writes its output: its index expression and the tensor dim each
    axis walks."""

    axis_map: dict[Axis, int] = field(default_factory=dict)
    # The axes that walk each tensor dim; an axis that walks two dims is in both.
    axes_by_dim: dict[int, frozenset[Axis]] = field(default_factory=dict)
    facts: PortFact = PortFact.NONE
    # The facts under each stick the node may take, when its stick is open.
    facts_by_stick: dict[int | None, PortFact] | None = None
    index: sympy.Expr | None = None  # None for a node that writes no index
    node: "OpNode | None" = None
    edges: list["DataEdge"] = field(default_factory=list)


@dataclass(eq=False, kw_only=True)
class DataEdge:
    """A value passing from one op's out port to another's in port, through steps."""

    src: OutPort
    dst: InPort
    in_place: bool | None = None
    steps: list[Step] = field(default_factory=list)

    def ordered_steps(self) -> list[Step]:
        """The steps in the order the data passes through them: by position, or as
        listed while the solve has not placed them."""
        placed = [step.position is not None for step in self.steps]
        if not any(placed):
            return list(self.steps)
        assert all(placed), "an edge's steps are all placed or none is"
        return sorted(self.steps, key=lambda step: step.position or 0)

    def step_after(self, entry: "OpNode | Step") -> Step | None:
        """The step that reads ``entry``'s value on this edge: the first one for the
        producer, the next one by position for a step; ``None`` when the consumer
        reads it."""
        ordered = self.ordered_steps()
        if isinstance(entry, Step):
            ordered = ordered[ordered.index(entry) + 1 :]
        return ordered[0] if ordered else None

    def read_layout(self) -> FixedTiledLayout:
        """The layout the consumer reads: the last step's, else the producer's."""
        for step in reversed(self.ordered_steps()):
            if step.layout is not None:
                return step.layout
        assert self.src.node is not None and self.src.node.layout is not None
        return self.src.node.layout

    def read_view(self) -> PerCoreView | None:
        """The view the consumer reads: the last step's, else the producer's."""
        for step in reversed(self.ordered_steps()):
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

    ``order`` holds the nodes and the pinned steps that were already ops, in program
    order. ``cuts`` holds the positions in ``order`` where the solve cut a loop nest.
    ``division_is_fixed`` says the planner kept every work division as committed, so
    it plans no drain and stages no collective output. ``solve`` holds what the solve
    reads of each buffer, ``None`` when the graph was built without a read for it.
    ``relayouts`` holds each relayout copy the solve chose, once. The edges it serves
    carry it too, but a copy into a restickify whose output no node reads is on no
    edge, because that restickify is on none.
    """

    nodes: list["OpNode"] = field(default_factory=list)
    order: list["OpNode | Step"] = field(default_factory=list)
    data_edges: list[DataEdge] = field(default_factory=list)
    cuts: set[int] = field(default_factory=set)
    division_is_fixed: bool = False
    relayouts: list[Relayout] = field(default_factory=list)
    solve: SolveFacts | None = None
    _steps: dict["OpNode | Step", int] = field(default_factory=dict, repr=False)

    def add(self, node: "OpNode") -> "OpNode":
        self._place(node)
        self.nodes.append(node)
        out = node.out_port()
        for port in (*node.in_ports(), *(() if out is None else (out,))):
            port.node = node
        return node

    def add_pinned_step(self, step: Step) -> Step:
        """Place a step that was already an op in the program."""
        assert step.pinned, "only a pinned step was an op"
        self._place(step)
        return step

    def place_step_before(self, step: Step, entry: "OpNode | Step") -> None:
        """Place a step that has become an op just before ``entry`` in program
        order, moving the cuts and positions of everything after it."""
        assert step not in self._steps, "the step is already placed"
        index = self.step(entry)
        self.order.insert(index, step)
        self._steps = {item: i for i, item in enumerate(self.order)}
        self.cuts = {cut + (cut >= index) for cut in self.cuts}
        for item in self.order:
            if item.live_from is not None and item.live_from >= index:
                item.live_from += 1
            if item.live_until is not None and item.live_until >= index:
                item.live_until += 1

    def connect(self, out: OutPort, in_port: InPort) -> DataEdge:
        """Join an out port to the in port it feeds, keeping ``data_edges`` in
        topological order."""
        assert in_port.edge is None, "an in port has one edge"
        edge = DataEdge(src=out, dst=in_port)
        in_port.edge = edge
        out.edges.append(edge)
        bisect.insort(self.data_edges, edge, key=self._consumer_order)
        return edge

    def step(self, entry: "OpNode | Step") -> int:
        """The entry's position in program order."""
        return self._steps[entry]

    def readers(self, entry: "OpNode | Step") -> list[tuple[DataEdge, "OpNode | Step"]]:
        """Each edge that carries the entry's value, with what reads it there: the
        first step after it that was an op, else the consumer."""
        if isinstance(entry, Step):
            edges: Iterable[DataEdge] = (
                edge
                for edge in self.data_edges
                if any(step is entry for step in edge.steps)
            )
        else:
            out = entry.out_port()
            edges = () if out is None else out.edges
        found: list[tuple[DataEdge, OpNode | Step]] = []
        for edge in edges:
            following = edge.step_after(entry)
            while following is not None and not following.pinned:
                following = edge.step_after(following)
            found.append((edge, _consumer(edge) if following is None else following))
        return found

    def lifetime(self, entry: "OpNode | Step") -> tuple[int, int]:
        """The program steps the entry's output is live over, first write to last
        read, widened by its ``live_from`` and ``live_until``."""
        assert getattr(entry, "writes_into", None) is None, (
            "a node that writes into another has no lifetime of its own"
        )
        first = self.step(entry) if entry.live_from is None else entry.live_from
        last = max(
            (self.step(reader) for _, reader in self.readers(entry)), default=first
        )
        if entry.live_until is not None:
            last = max(last, entry.live_until)
        return first, last

    def _place(self, entry: "OpNode | Step") -> None:
        self._steps[entry] = len(self.order)
        self.order.append(entry)

    def _consumer_order(self, edge: DataEdge) -> tuple[int, int]:
        return self.step(_consumer(edge)), _consumer(edge).in_ports().index(edge.dst)
