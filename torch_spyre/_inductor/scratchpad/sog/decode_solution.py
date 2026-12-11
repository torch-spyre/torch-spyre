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

import math
from collections.abc import Mapping, Sequence
from typing import Any

import sympy
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.scratchpad.coarse_tiling import derive_tiling_groups
from torch_spyre._inductor.scratchpad.lx_relayout import (
    FiredRelayoutGroup,
    LXRelayoutPlan,
)
from torch_spyre._inductor.scratchpad.sog.builder import split_domain
from torch_spyre._inductor.scratchpad.sog.family import NodeDecision, Solution
from torch_spyre._inductor.scratchpad.sog.graph import (
    DataEdge,
    SpyreOptimizationGraph,
    WorkSplit,
)
from torch_spyre._inductor.scratchpad.sog.nodes import (
    ComputeNode,
    InputNode,
    OpaqueNode,
    OpNode,
)
from torch_spyre._inductor.scratchpad.sog.steps import (
    CopyOut,
    Relayout,
    Restickify,
    Step,
)
from torch_spyre._inductor.scratchpad.utils import round_up_to_alignment


def _fill(entry: OpNode | Step, **values: Any) -> None:
    """Set each field that is still undecided; a pinned one keeps its value."""
    for name, value in values.items():
        if getattr(entry, name) is None:
            setattr(entry, name, value)


def _fill_edge_in_place(edge: DataEdge, value: bool = True) -> None:
    if edge.in_place is None:
        edge.in_place = value


def _reduction_split(
    producer: OpNode | Step | None, plan: LXRelayoutPlan
) -> int | None:
    work_split = getattr(producer, "work_split", None)
    if not plan.completed_producer_cores or work_split is None:
        return None
    return math.prod(factor for axis, factor in work_split.factors if axis.reduction)


def _read_relayouts(
    graph: SpyreOptimizationGraph,
    accepted_relayouts: Sequence[LXRelayoutPlan],
    alignment: int,
) -> None:
    """One relayout step per accepted plan, on the graph and on every consumer edge it
    serves."""
    entries: dict[str, OpNode | Step] = {n.name: n for n in graph.nodes}
    entries.update(
        {s.name: s for s in graph.order if isinstance(s, Step) and s.name is not None}
    )
    for plan in accepted_relayouts:
        step = Relayout(
            resident=plan.destination_address is not None,
            offset=plan.destination_address,
            footprint=round_up_to_alignment(
                plan.destination_footprint_bytes, alignment
            ),
            view=plan.destination_view,
            reduction_split=_reduction_split(entries.get(plan.source_name), plan),
            source_name=plan.source_name,
            consumer_names=plan.consumer_names,
            source_view=plan.source_view,
            source_address=plan.source_address,
            num_cores=plan.num_cores,
            source_footprint_bytes=plan.source_footprint_bytes,
            destination_footprint_bytes=plan.destination_footprint_bytes,
            completed_producer_cores=plan.completed_producer_cores,
        )
        graph.relayouts.append(step)
        for consumer_name in plan.consumer_names:
            consumer = entries.get(consumer_name)
            if isinstance(consumer, Restickify):
                # The restickify op reads the copy, so the copy comes first.
                assert consumer.position is not None
                step.position = consumer.position - 1
                for edge in graph.data_edges:
                    if any(s is consumer for s in edge.steps):
                        edge.steps.append(step)
            elif isinstance(consumer, OpNode):
                for port in consumer.in_ports():
                    if port.source == plan.source_name and port.edge is not None:
                        step.position = len(port.edge.steps)
                        port.edge.steps.append(step)


def _loop_groups(
    graph: SpyreOptimizationGraph, lowering: GraphLowering, tiled: set[str]
) -> dict[str, int]:
    """The loop group the apply will put each tiled op in, by op name: the groups
    ``derive_tiling_groups`` forms from the chosen tilings, which split a nest where
    a consumer does not read its producer tile by tile."""
    ops = {op.get_name(): op for op in lowering.operations}
    choices = {
        ops[node.name].get_operation_name(): node.tiling
        for node in graph.nodes
        if node.name in tiled
        and isinstance(node, ComputeNode)
        and node.tiling is not None
        and not node.loop_path
    }
    if not choices:
        return {}
    return {
        op.get_name(): index
        for index, (group_ops, _) in enumerate(derive_tiling_groups(lowering, choices))
        for op in group_ops
    }


def _read_cuts(
    graph: SpyreOptimizationGraph,
    tiled: set[str],
    outputs: set[str],
    group_of: Mapping[str, int],
) -> None:
    """A cut is where a chosen tiling ends: a tiled node read by a node of another
    loop group, or written out as a graph output. Each edge across one copies out,
    unless the tiling is along a reduction axis."""
    for node in graph.nodes:
        if node.name not in tiled or not isinstance(node, ComputeNode):
            continue
        assert node.tiling is not None
        nest = node.tiling.level_counts
        out = node.out_port()

        def in_same_loop(dst: OpNode | None, node: ComputeNode = node) -> bool:
            if not isinstance(dst, ComputeNode) or dst.tiling is None:
                return False
            if node.name in group_of and dst.name in group_of:
                return group_of[node.name] == group_of[dst.name]
            return dst.tiling.level_counts == nest

        crossing = [
            edge
            for edge in (out.edges if out is not None else ())
            if not in_same_loop(edge.dst.node)
        ]
        # The lowering copies a tile out only when it is not along a reduction axis
        # (``TileAxis.is_reduction``, the ``TiledDim.in_reduction`` of the lowering):
        # a reduction tile accumulates in place.
        for edge in crossing if node.tiling.is_clean else ():
            edge.steps.append(CopyOut(resident=False, position=len(edge.steps)))
        if crossing or node.name in outputs:
            graph.cuts.add(graph.step(node))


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


def _check_merged_or_disjoint(parent: NodeDecision | None, child: NodeDecision) -> None:
    """A placed declared pair shares one address or keeps disjoint per-core bytes."""
    if (
        parent is None
        or parent.address is None
        or child.address is None
        or parent.address == child.address
        or parent.footprint is None
        or child.footprint is None
    ):
        return
    if (
        child.address < parent.address + parent.footprint
        and parent.address < child.address + child.footprint
    ):
        raise RuntimeError(
            f"in-place child {child.name} at "
            f"[{child.address:#x}, +{child.footprint:#x}) partly overlaps its "
            f"parent {parent.name} at [{parent.address:#x}, +{parent.footprint:#x}): "
            "a solve either merges a declared pair at one address or keeps it in "
            "disjoint bytes"
        )


def _read_in_place(graph: SpyreOptimizationGraph, solution: Solution) -> None:
    """A child and a declared parent that share an address and meet at one tick took
    the parent's storage over, when the child reads the parent itself.

    The input-clone hoist trusts that a solve hands an input's bytes to a declared
    child only this way (``in_place_handoff_children`` in ``apply_plan``), so the
    premise is checked rather than assumed: a declared child of a graph input at
    another address whose bytes partly overlap the input's raises ``RuntimeError``.
    """
    nodes = {node.name: node for node in graph.nodes}
    for child in solution.decisions.values():
        node = nodes.get(child.name)
        for parent_name in child.in_place_parents:
            parent = solution.decisions.get(parent_name)
            if isinstance(nodes.get(parent_name), InputNode):
                _check_merged_or_disjoint(parent, child)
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


def _refresh_tiled_split_domains(
    graph: SpyreOptimizationGraph, lowering: GraphLowering, tiled: set[str]
) -> None:
    """Judge a tiling the solve chose by one tile's factors.

    The builder takes each node's ``split_domain`` from the whole op, before any
    tiling. The solve offers a tiling's divisions in the per-tile frame, where an
    uneven tiling (10 rows padded to 12, in 3 tiles of 4) may split a tile 4 ways
    although 4 does not divide 10. Without this the check would refuse such a
    division."""
    if not tiled:
        return
    ops = {op.get_name(): op for op in lowering.operations}
    for node in graph.nodes:
        if (
            node.name in tiled
            and isinstance(node, ComputeNode)
            and node.split_domain is not None
            and node.name in ops
        ):
            node.split_domain = split_domain(
                ops[node.name], node.axes, node, tiling=node.tiling
            )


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
    _refresh_tiled_split_domains(graph, lowering, tiled)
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
