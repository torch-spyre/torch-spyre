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

"""Decodes the plan today's allocator produced onto the optimization graph, so the
check can judge it. It goes when the last solver becomes a family; it writes only
the fields the builder left undecided."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.scratchpad.coarse_tiling import derive_tiling_groups
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.plan_solver import (
    RELAYOUT_COPY_PREFIX,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
)
from torch_spyre._inductor.scratchpad.sog.graph import (
    DataEdge,
    SpyreOptimizationGraph,
    WorkSplit,
)
from torch_spyre._inductor.scratchpad.sog.hardware import Hardware
from torch_spyre._inductor.scratchpad.sog.nodes import ComputeNode, OpaqueNode, OpNode
from torch_spyre._inductor.scratchpad.sog.steps import (
    CopyOut,
    Relayout,
    Restickify,
    Step,
)
from torch_spyre._inductor.scratchpad.utils import round_up_to_alignment

_RELAYOUT_DESTINATION_PREFIX = "__spyre_lx_relayout__"


def _fill(entry: OpNode | Step, **values: Any) -> None:
    """Set each field that is still undecided; a pinned one keeps its value."""
    for name, value in values.items():
        if getattr(entry, name) is None:
            setattr(entry, name, value)


def _footprint(buffer: LifetimeBoundBuffer, alignment: int) -> int | None:
    """The per-core bytes the solver placed for ``buffer``, in its aligned form."""
    if isinstance(buffer, CoreDivisionBuffer) and buffer.core_divisions:
        if buffer.chosen_division is None:
            return None
        return round_up_to_alignment(
            buffer.per_core_size(buffer.chosen_division), alignment
        )
    return round_up_to_alignment(buffer.size, alignment)


def _work_split(node: ComputeNode | Restickify, buffer: CoreDivisionBuffer):
    """The chosen division as a split of the node's axes."""
    assert buffer.chosen_division is not None
    division = buffer.core_divisions[buffer.chosen_division]
    by_symbol = {axis.symbol: axis for axis in node.axes}
    assert set(division.splits) <= set(by_symbol), (
        f"{node.name}: the division splits {set(division.splits) - set(by_symbol)}, "
        "which are not axes of its node"
    )
    return WorkSplit(
        tuple(
            (axis, int(division.splits[axis.symbol]))
            for axis in node.axes
            if division.splits.get(axis.symbol, 1) > 1
        )
    ), division.tiling


def _read_buffer(
    entry: OpNode | Step, buffer: LifetimeBoundBuffer, alignment: int
) -> bool:
    """Write what the solver decided for one buffer; whether it chose a tiling."""
    resident = buffer.address is not None
    _fill(entry, resident=resident)
    if resident:
        _fill(
            entry,
            offset=buffer.address,
            footprint=_footprint(buffer, alignment),
            view=buffer.lx_view,
        )
    tiled = False
    if (
        isinstance(buffer, CoreDivisionBuffer)
        and buffer.chosen_division is not None
        and isinstance(entry, OpaqueNode)
    ):
        division = buffer.core_divisions[buffer.chosen_division]
        _fill(entry, division=dict(division.splits))
    elif (
        isinstance(buffer, CoreDivisionBuffer)
        and buffer.chosen_division is not None
        and isinstance(entry, (ComputeNode, Restickify))
    ):
        split, tiling = _work_split(entry, buffer)
        assert isinstance(entry, ComputeNode) or tiling.is_untiled, (
            f"the solve tiled {entry.name}, a step, which holds no tiling"
        )
        _fill(entry, work_split=split)
        if isinstance(entry, ComputeNode) and entry.tiling is None:
            entry.tiling = tiling
            tiled = not tiling.is_untiled
    return tiled


def _read_in_place(
    graph: SpyreOptimizationGraph, allocation: Sequence[LifetimeBoundBuffer]
) -> None:
    """A child and a declared parent that share an address and meet at one tick took
    the parent's storage over, when the child reads the parent itself."""
    by_name = {buffer.name: buffer for buffer in allocation}
    nodes = {node.name: node for node in graph.nodes}
    for child in allocation:
        node = nodes.get(child.name)
        for parent_name in child.in_place_parents:
            parent = by_name.get(parent_name)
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


def read_back_allocation(
    graph: SpyreOptimizationGraph,
    hardware: Hardware,
    lowering: GraphLowering,
    allocation: Sequence[LifetimeBoundBuffer],
    accepted_relayouts: Sequence[LXRelayoutPlan],
) -> None:
    """Write the solver's plan onto ``graph``: residency, address, size and view per
    buffer, the chosen division and tiling, the in-place edges, the relayouts and
    the cuts."""
    entries: dict[str, OpNode | Step] = {n.name: n for n in graph.nodes}
    entries.update(
        {s.name: s for s in graph.order if isinstance(s, Step) and s.name is not None}
    )
    tiled: set[str] = set()
    for buffer in allocation:
        if buffer.name.startswith((RELAYOUT_COPY_PREFIX, _RELAYOUT_DESTINATION_PREFIX)):
            continue
        entry = entries.get(buffer.name)
        if entry is not None and _read_buffer(entry, buffer, hardware.alignment):
            tiled.add(buffer.name)
    _read_relayouts(graph, accepted_relayouts, hardware.alignment)
    _read_cuts(
        graph,
        tiled,
        set(lowering.get_output_names()),
        _loop_groups(graph, lowering, tiled),
    )
    _read_in_place(graph, allocation)
