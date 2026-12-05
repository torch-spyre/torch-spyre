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

"""Decodes a family's solution onto the optimization graph, writing only the fields
the builder left undecided."""

import sympy
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.scratchpad.lx_relayout import FiredRelayoutGroup
from torch_spyre._inductor.scratchpad.sog.family import NodeDecision, Solution
from torch_spyre._inductor.scratchpad.sog.graph import (
    SpyreOptimizationGraph,
    WorkSplit,
)
from torch_spyre._inductor.scratchpad.sog.nodes import ComputeNode, OpaqueNode, OpNode
from torch_spyre._inductor.scratchpad.sog.read_back_allocation import (
    _fill,
    _fill_edge_in_place,
    _loop_groups,
    _read_cuts,
    _read_relayouts,
)
from torch_spyre._inductor.scratchpad.sog.steps import Restickify, Step


def _work_split(
    node: ComputeNode | Restickify, splits: dict[sympy.Symbol, int]
) -> WorkSplit:
    """The chosen division as a split of the node's axes."""
    by_symbol = {axis.symbol: axis for axis in node.axes}
    assert set(splits) <= set(by_symbol), (
        f"{node.name}: the division splits {set(splits) - set(by_symbol)}, "
        "which are not axes of its node"
    )
    return WorkSplit(
        tuple(
            (axis, int(splits[axis.symbol]))
            for axis in node.axes
            if splits.get(axis.symbol, 1) > 1
        )
    )


def _read_decision(entry: OpNode | Step, decision: NodeDecision) -> bool:
    """Write what the solve decided for one box; whether it chose a tiling."""
    resident = decision.address is not None
    _fill(entry, resident=resident)
    if resident:
        _fill(
            entry,
            offset=decision.address,
            footprint=decision.footprint,
            view=decision.view,
        )
    if decision.division is None:
        return False
    assert decision.splits is not None and decision.tiling is not None
    if isinstance(entry, OpaqueNode):
        _fill(entry, division=dict(decision.splits))
    elif isinstance(entry, (ComputeNode, Restickify)):
        _fill(entry, work_split=_work_split(entry, decision.splits))
        if isinstance(entry, ComputeNode) and entry.tiling is None:
            entry.tiling = decision.tiling
            return not decision.tiling.is_untiled
    return False


def _read_in_place(graph: SpyreOptimizationGraph, solution: Solution) -> None:
    """A child and a declared parent that share an address and meet at one tick took
    the parent's storage over, when the child reads the parent itself."""
    nodes = {node.name: node for node in graph.nodes}
    for child in solution.decisions.values():
        node = nodes.get(child.name)
        for parent_name in child.in_place_parents:
            parent = solution.decisions.get(parent_name)
            if (
                node is None
                or parent is None
                or child.address is None
                or parent.address != child.address
                or parent.end_time != child.start_time + 1
            ):
                continue
            written = node.out_port()
            # A consumer that reads a copy or a copy-out does not read the parent in
            # place; the two only share bytes once the parent is dead.
            ports = [
                port
                for port in node.in_ports()
                if port.source == parent_name
                and port.edge is not None
                and all(step.pinned for step in port.edge.steps)
            ]
            at_write_index = [
                port
                for port in ports
                if written is not None and port.index == written.index
            ]
            for port in (at_write_index or ports)[:1]:
                assert port.edge is not None
                _fill_edge_in_place(port.edge)
    for edge in graph.data_edges:
        _fill_edge_in_place(edge, False)


def decode_solution(
    graph: SpyreOptimizationGraph,
    solution: Solution,
    alignment: int,
    lowering: GraphLowering,
) -> None:
    """Write the solution onto ``graph``: residency, address, size and view per
    box, the chosen division and tiling, the in-place edges, the relayouts and
    the cuts, at the loop groups the chosen tilings form in ``lowering``."""
    entries: dict[str, OpNode | Step] = {n.name: n for n in graph.nodes}
    entries.update(
        {s.name: s for s in graph.order if isinstance(s, Step) and s.name is not None}
    )
    tiled: set[str] = set()
    for decision in solution.decisions.values():
        entry = entries.get(decision.name)
        if decision.synthetic or entry is None:
            continue
        if _read_decision(entry, decision):
            tiled.add(decision.name)
    fired = FiredRelayoutGroup.from_chosen(
        chosen
        for decision in solution.decisions.values()
        for chosen in decision.relayouts.values()
    )
    address = {name: d.address for name, d in solution.decisions.items()}
    plans = []
    for group in fired:
        source_address = address[group.parent]
        assert source_address is not None, f"relayout source {group.parent} not in LX"
        plans.append(group.plan(source_address))
    _read_relayouts(graph, plans, alignment)
    _read_cuts(
        graph,
        tiled,
        {name for name, d in solution.decisions.items() if d.is_output},
        _loop_groups(graph, lowering, tiled),
    )
    _read_in_place(graph, solution)
