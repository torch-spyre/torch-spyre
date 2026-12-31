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

"""Nodes and graphs for solver tests, as the allocator builds them."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields, replace
from typing import Any, Optional, TYPE_CHECKING

from torch_spyre._inductor.optimizer.builder import connect, set_division_pairs
from torch_spyre._inductor.optimizer.graph import (
    GraphNode,
    DataEdge,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.memory_block import MemoryBlock
from torch_spyre._inductor.optimizer.nodes import ComputeNode, InputNode

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads
    from torch_spyre._inductor.scratchpad.lx_relayout import (
        ChosenRelayout,
        RelayoutCandidate,
    )
    from torch_spyre._inductor.work_division import ResidencyEdge


_BLOCK_FIELDS = frozenset(f.name for f in fields(MemoryBlock))


def make_node(name: str, size: int, uses: list[int], **given: Any) -> GraphNode:
    """A node with a :class:`MemoryBlock` of ``name``, ``size`` and ``uses``: a
    graph input's (:class:`InputNode`) when ``first_use_is_read``, else an op
    output's (:class:`ComputeNode`). Each of ``given`` goes to the block or to the
    node, whichever has that field."""
    block = {k: given.pop(k) for k in list(given) if k in _BLOCK_FIELDS}
    cls = InputNode if block.get("first_use_is_read") else ComputeNode
    return cls(MemoryBlock(name, size, uses, **block), **given)


Pairs = Sequence[tuple[int, int]]


def connect_names(
    child: GraphNode,
    names: Iterable[str],
    nodes: dict[str, GraphNode],
    *,
    drained: Iterable[str] = (),
) -> None:
    """Connect a read of each of ``names`` to ``child``, in order. ``nodes``
    holds the nodes by name; a read of one it lacks gets an :class:`InputNode`
    there that is no node, as a graph input the solve does not place. A name in
    ``drained`` is read after its post-loop drain."""
    drained = set(drained)
    for name in names:
        parent = nodes.get(name)
        if parent is None:
            parent = nodes[name] = make_node(name, 0, [], first_use_is_read=True)
        connect(parent, child, drained=name in drained)


def edge(
    parent: GraphNode,
    child: GraphNode,
    *,
    pairs: Optional[Pairs] = None,
    in_place: bool = False,
    drained: bool = False,
    relayouts: Sequence["RelayoutCandidate"] = (),
    residency: Optional["ResidencyEdge"] = None,
    tile_reads: Optional["TileReads"] = None,
) -> DataEdge:
    """A read of ``parent`` by ``child`` whose residency gate admits the
    ``(parent division, child division)`` ``pairs``; with ``in_place`` also the
    next of ``child``'s in-place parents. ``relayouts``, ``residency`` and
    ``tile_reads`` go on the read as given."""
    joined = connect(parent, child, drained=drained)
    if pairs is not None:
        joined.division_pairs = tuple((a, b) for a, b in pairs)
    joined.relayouts = tuple(relayouts)
    joined.residency = residency
    joined.tile_reads = tile_reads
    if in_place:
        child.in_place = (*child.in_place, joined)
    return joined


def wire(
    nodes: Iterable[GraphNode], reads: Mapping[str, Mapping[str, Optional[Pairs]]]
) -> None:
    """Join ``nodes`` by name as the allocator does: each child in ``reads``
    reads the parents named there, in order, with the division pairs given for
    each (``None``: the gate built no edge for it). A name no node has is a graph
    input outside the solve."""
    by_name = {b.name: b for b in nodes}
    for child, by_parent in reads.items():
        connect_names(by_name[child], by_parent, by_name)
        set_division_pairs(
            by_name[child],
            {name: pairs for name, pairs in by_parent.items() if pairs is not None},
        )


def chosen_relayouts(child: GraphNode) -> dict[str, "ChosenRelayout"]:
    """The relayouts a solve fired for ``child``'s reads, by parent name."""
    return {
        read.parent.name: read.chosen_relayout
        for read in child.reads()
        if read.chosen_relayout is not None
    }


def in_place(child: GraphNode, *parents: GraphNode) -> GraphNode:
    """``child`` reading each of ``parents`` and allowed to take its slot in
    place, in that order. Returns ``child``."""
    for parent in parents:
        edge(parent, child, in_place=True)
    return child


def graph_of(
    nodes: Iterable[GraphNode],
    size: int,
    alignment: Optional[int] = None,
    *,
    lowering: Any = None,
) -> SpyreOptimizationGraph:
    """A graph of ``planned`` with ``size`` bytes of LX, on the Spyre card, or
    on one like it with another ``alignment``. A step that reads or edits the
    program needs its ``lowering`` too."""
    hardware = SPYRE_V1 if alignment is None else replace(SPYRE_V1, alignment=alignment)
    return SpyreOptimizationGraph(lowering, list(nodes), size, hardware)


def solve_with_cost(solver, cost_expr):
    """``solver.plan_layout_and_core_divisions()`` under ``cost_expr``: the
    solver's graph takes a card whose cost is ``cost_expr`` whatever the graph
    holds, so a test hands the family an objective of its own."""
    solver.graph.hardware = replace(
        solver.graph.hardware, cost=lambda _graph: cost_expr
    )
    return solver.plan_layout_and_core_divisions()
