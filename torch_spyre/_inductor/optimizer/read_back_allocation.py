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

"""Decodes the plan today's allocator produced onto the optimization graph, which
the check judges and ``apply_plan`` writes. It goes when the last solver becomes a family; it writes only
the fields the builder left undecided."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, Operation

from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.pass_utils import _per_core_view_on_buf, op_read_writes
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.plan_solver import (
    RELAYOUT_COPY_PREFIX,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
)
from torch_spyre._inductor.optimizer.builder import split_domain
from torch_spyre._inductor.optimizer.graph import (
    DataEdge,
    InPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.work_division import CoreDivision
from torch_spyre._inductor.optimizer.hardware import Hardware
from torch_spyre._inductor.optimizer.nodes import ComputeNode, OpNode
from torch_spyre._inductor.optimizer.steps import (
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


def _core_division(node: ComputeNode | Restickify, buffer: CoreDivisionBuffer):
    """The chosen division as a split of the node's axes."""
    assert buffer.chosen_division is not None
    division = buffer.core_divisions[buffer.chosen_division]
    by_symbol = {axis.symbol: axis for axis in node.axes}
    assert set(division.splits) <= set(by_symbol), (
        f"{node.name}: the division splits {set(division.splits) - set(by_symbol)}, "
        "which are not axes of its node"
    )
    return CoreDivision(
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
        and isinstance(entry, (ComputeNode, Restickify))
    ):
        split, tiling = _core_division(entry, buffer)
        _fill(entry, core_division=split)
        if entry.tiling is None:
            entry.tiling = tiling
            tiled = not tiling.is_untiled
    return tiled


def _read_dependency(op: ComputedBuffer, port: InPort) -> MemoryDep | None:
    """The op's read of the port's buffer: the one at the port's index, else the
    only one (tiling rewrites the index)."""
    reads = [
        dep
        for dep in op_read_writes(op).reads
        if isinstance(dep, MemoryDep) and dep.name == port.source
    ]
    exact = [dep for dep in reads if dep.index == port.index]
    return exact[0] if exact else reads[0] if len(reads) == 1 else None


def _read_restickify_views(
    graph: SpyreOptimizationGraph, ops: dict[str, Any], cache: dict
) -> None:
    for step in graph.order:
        if not isinstance(step, Restickify) or step.name is None:
            continue
        op = ops.get(step.name)
        if not isinstance(op, ComputedBuffer) or step.read_view is not None:
            continue
        reads = [dep for dep in op_read_writes(op).reads if isinstance(dep, MemoryDep)]
        if len(reads) != 1 or reads[0].is_indirect():
            continue
        view, partial, representable = _per_core_view_on_buf(
            op, reads[0], reads[0].name, cache
        )
        if representable and not partial:
            step.read_view = view


def _read_views(graph: SpyreOptimizationGraph, lowering: GraphLowering) -> None:
    ops = {op.get_name(): op for op in all_ops(lowering.operations)}
    cache: dict = {}
    _read_restickify_views(graph, ops, cache)
    for node in graph.nodes:
        op = ops.get(node.name)
        if not isinstance(op, ComputedBuffer):
            continue
        for port in node.in_ports():
            if port.view is not None or port.edge is None:
                continue
            dep = _read_dependency(op, port)
            if dep is None:
                continue
            view, _, representable = _per_core_view_on_buf(op, dep, dep.name, cache)
            if representable:
                port.view = view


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
    core_division = getattr(producer, "core_division", None)
    if not plan.completed_producer_cores or core_division is None:
        return None
    return math.prod(factor for axis, factor in core_division.factors if axis.reduction)


def _read_relayouts(
    graph: SpyreOptimizationGraph,
    accepted_relayouts: Sequence[LXRelayoutPlan],
    alignment: int,
) -> None:
    """One relayout step per accepted plan, on the graph and on every consumer edge
    it serves."""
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
            plan=plan,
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


def _read_cuts(
    graph: SpyreOptimizationGraph, tiled: set[str], outputs: set[str]
) -> None:
    """A cut is where a chosen tiling ends: a tiled node read by a node of another
    nest, or written out as a graph output. Each edge across one copies out, unless
    the tiling is along a reduction axis."""
    for node in graph.nodes:
        if node.name not in tiled or not isinstance(node, ComputeNode):
            continue
        assert node.tiling is not None
        nest = node.tiling.level_counts
        out = node.out_port()
        crossing = [
            edge
            for edge in (out.edges if out is not None else ())
            if not (
                isinstance(edge.dst.node, ComputeNode)
                and edge.dst.node.tiling is not None
                and edge.dst.node.tiling.level_counts == nest
            )
        ]
        # The lowering copies a tile out only when it is not along a reduction
        # axis: a reduction tile accumulates in place.
        for edge in crossing if node.tiling.is_clean else ():
            edge.steps.append(CopyOut(resident=False, position=len(edge.steps)))
        if crossing or node.name in outputs:
            graph.cuts.add(graph.step(node))


def _read_tiled_domains(
    graph: SpyreOptimizationGraph, lowering: GraphLowering, tiled: set[str]
) -> None:
    """Give each op the solve tiled the factors its division may take in one tile.
    The solve judged the division in that frame, where a span floor the whole op
    has can be lifted, so the domain the builder read off the untiled op does not
    apply."""
    if not tiled:
        return
    ops = {op.get_name(): op for op in all_ops(lowering.operations)}
    for entry in graph.order:
        if entry.name in tiled and isinstance(entry, ComputeNode):
            assert entry.tiling is not None
            entry.split_domain = split_domain(ops[entry.name], entry.axes, entry.tiling)


def read_back_allocation(
    graph: SpyreOptimizationGraph,
    hardware: Hardware,
    lowering: GraphLowering,
    allocation: Sequence[LifetimeBoundBuffer],
    accepted_relayouts: Sequence[LXRelayoutPlan],
    *,
    handoffs: Mapping[str, str] | None = None,
    collective_stages: Mapping[str, Sequence[Operation]] | None = None,
) -> None:
    """Write the solver's plan onto ``graph``: residency, address, size and view per
    buffer, the chosen division and tiling, the in-place edges, the consumers'
    read views, the relayouts and the cuts.

    ``handoffs`` maps a graph input to the buffer that took its address in place,
    and ``collective_stages`` a staged result to the accesses its drain takes."""
    entries: dict[str, OpNode | Step] = {n.name: n for n in graph.nodes}
    entries.update(
        {s.name: s for s in graph.order if isinstance(s, Step) and s.name is not None}
    )
    tiled: set[str] = set()
    for buffer in allocation:
        if buffer.name.startswith((RELAYOUT_COPY_PREFIX, _RELAYOUT_DESTINATION_PREFIX)):
            continue
        entry = entries.get(buffer.name)
        if entry is None:
            # A placement with nothing to hold it would be lost.
            assert buffer.address is None, (
                f"{buffer.name}: placed in LX, but the graph has no node or step"
            )
        elif _read_buffer(entry, buffer, hardware.alignment):
            tiled.add(buffer.name)
    _read_tiled_domains(graph, lowering, tiled)
    _read_views(graph, lowering)
    _read_relayouts(graph, accepted_relayouts, hardware.alignment)
    _read_cuts(graph, tiled, set(lowering.get_output_names()))
    _read_in_place(graph, allocation)
    for node in graph.nodes:
        node.handoff_child = (handoffs or {}).get(node.name)
        node.drain_readers = tuple(
            op.get_name() for op in (collective_stages or {}).get(node.name, ())
        )
