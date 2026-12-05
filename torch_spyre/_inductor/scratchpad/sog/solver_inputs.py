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

"""The solver's inputs, built from what the optimization graph holds."""

from collections import defaultdict
from collections.abc import Collection, Sequence

from torch_spyre._inductor.constants import SPYRE_LX_ALLOCATION_GRANULARITY_BYTES
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.plan_solver import LifetimeBoundBuffer
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.solve_facts import SolveFacts
from torch_spyre._inductor.scratchpad.utils import round_up_to_alignment


def solve_facts(graph: SpyreOptimizationGraph) -> SolveFacts:
    assert graph.solve is not None, "the graph was built without a read for the solve"
    return graph.solve


def op_buffer_names(graph: SpyreOptimizationGraph) -> list[str]:
    """The ops' buffer names in program order."""
    return [
        name
        for name, facts in solve_facts(graph).buffers.items()
        if facts.tick is not None
    ]


def uses_by_name(graph: SpyreOptimizationGraph) -> dict[str, list[int]]:
    """The ticks that access each buffer, ops and graph inputs."""
    return {
        name: list(facts.uses) for name, facts in solve_facts(graph).buffers.items()
    }


def widened_start_overrides(graph: SpyreOptimizationGraph) -> dict[str, int]:
    return {
        name: facts.start_override
        for name, facts in solve_facts(graph).buffers.items()
        if facts.start_override is not None
    }


def widened_end_overrides(
    graph: SpyreOptimizationGraph, *, with_drains: bool = False
) -> dict[str, int]:
    """Where each loop-widened lifetime ends; with ``with_drains``, a storage held to
    the graph's exit by its drain ends there."""
    facts = solve_facts(graph)
    ends = {
        name: buffer.end_override
        for name, buffer in facts.buffers.items()
        if buffer.end_override is not None
    }
    if with_drains:
        for name, buffer in facts.buffers.items():
            if buffer.drain_held:
                ends[name] = max(ends.get(name, 0), facts.operation_count)
    return ends


def in_place_candidates(graph: SpyreOptimizationGraph) -> dict[str, list[str]]:
    """Each op's reads whose slot it may take over in place."""
    return {
        name: list(facts.in_place_parents)
        for name, facts in solve_facts(graph).buffers.items()
        if facts.tick is not None
    }


def residency_by_buffer(
    graph: SpyreOptimizationGraph, tileable: Collection[str] = ()
) -> dict[str, str | None]:
    """Why each op's buffer may not reside in LX, ``None`` where it may; an op the
    solve may tile is not barred for being untiled."""
    return {
        name: (
            facts.tiled_residency_reason if name in tileable else facts.residency_reason
        )
        for name, facts in solve_facts(graph).buffers.items()
        if facts.tick is not None
    }


def clear_lx_relayout_groups(
    allocation: Sequence[LifetimeBoundBuffer], sources: set[str]
) -> None:
    by_name = {buffer.name: buffer for buffer in allocation}
    names = set(sources)
    for source_name in sources:
        source = by_name[source_name]
        names.update(plan.destination_name for plan in source.lx_relayout_plans)
        source.lx_relayout_plans = []
    for buffer in allocation:
        if buffer.name in names:
            buffer.address = None


def placement_buffers(
    graph: SpyreOptimizationGraph, lx_relayout_plans: Sequence[LXRelayoutPlan] = ()
) -> list[LifetimeBoundBuffer]:
    """One buffer per op output and graph input under the committed work divisions,
    barred or not.

    Nothing is dropped for eligibility: an ineligible buffer is handed over carrying
    its ``residency_reason`` and the solver declines to place it. Only buffers with
    no lifetime at all are skipped -- an unused graph input has no ``uses[0]``, so
    there is no interval to reason about.
    """
    buffers: list[LifetimeBoundBuffer] = []
    for name, facts in solve_facts(graph).buffers.items():
        if not facts.uses:
            continue
        buffers.append(
            LifetimeBoundBuffer(
                name,
                # An unsized (-1) or core-div-mismatched (negative) entry is always
                # barred, so its footprint is never used; clamp it so a nonsense
                # size can never look placeable.
                max(0, facts.size_per_core),
                list(facts.uses),
                first_use_is_read=facts.tick is None,
                in_place_parents=list(facts.in_place_parents),
                residency_reason=facts.residency_reason,
                lifetime_start_override=facts.start_override,
                lifetime_end_override=facts.end_override,
                lx_view=facts.lx_view,
            )
        )
    if lx_relayout_plans:
        by_name = {buffer.name: buffer for buffer in buffers}
        for plan in lx_relayout_plans:
            by_name[plan.source_name].lx_relayout_plans.append(plan)
    append_lx_relayout_destinations(graph, buffers)
    return buffers


def append_lx_relayout_destinations(
    graph: SpyreOptimizationGraph, buffers: list[LifetimeBoundBuffer]
) -> None:
    """Add each planned relayout's private destination next to its source, and move
    every tick to the odd half-ticks so a transfer fits between two ops."""
    ticks = {
        name: facts.tick
        for name, facts in solve_facts(graph).buffers.items()
        if facts.tick is not None
    }
    entries = []
    invalid = set()
    for source in buffers:
        for plan in source.lx_relayout_plans:
            consumer_ticks = [ticks[name] for name in plan.consumer_names]
            assert all(tick in source.uses for tick in consumer_ticks)
            if source.residency_reason is not None:
                invalid.add(plan.source_name)
            else:
                entries.append((source, plan, consumer_ticks))
    if invalid:
        entries = [entry for entry in entries if entry[0].name not in invalid]
        clear_lx_relayout_groups(buffers, invalid)
    planned_sources = {source.name for source, _, _ in entries}
    for buffer in buffers:
        buffer.in_place_parents = [
            parent
            for parent in buffer.in_place_parents
            if parent not in planned_sources
        ]
    if not entries:
        return
    for buffer in buffers:
        buffer.uses = [2 * use + 1 for use in buffer.uses]
        if buffer.lifetime_start_override is not None:
            buffer.lifetime_start_override *= 2
        if buffer.lifetime_end_override is not None:
            buffer.lifetime_end_override *= 2

    # Adjacent half-ticks rely on DSCs within a bundle executing serially;
    # otherwise the allocator's lifetime reuse is unsound beyond relayout too.
    entries_by_source: dict[
        str, list[tuple[LifetimeBoundBuffer, LXRelayoutPlan, list[int]]]
    ] = defaultdict(list)
    for entry in entries:
        entries_by_source[entry[0].name].append(entry)

    for source_entries in entries_by_source.values():
        source = source_entries[0][0]
        original_start = source.lifetime_start_override
        original_end = source.lifetime_end_override
        transfer_ticks = []
        for _, plan, original_ticks in source_entries:
            consumer_ticks = [2 * tick + 1 for tick in original_ticks]
            transfer_tick = consumer_ticks[0] - 1
            transfer_ticks.append(transfer_tick)
            source.uses = sorted(
                {use for use in source.uses if use not in consumer_ticks}
                | {transfer_tick}
            )
            nominal_destination_end = consumer_ticks[-1] + 1
            destination_end = (
                original_end
                if original_end is not None and original_end > nominal_destination_end
                else None
            )
            destination = LifetimeBoundBuffer(
                plan.destination_name,
                round_up_to_alignment(
                    plan.destination_footprint_bytes or source.size,
                    SPYRE_LX_ALLOCATION_GRANULARITY_BYTES,
                ),
                [transfer_tick, *consumer_ticks],
                lifetime_start_override=original_start,
                lifetime_end_override=destination_end,
                lx_view=plan.destination_view,
            )
            buffers.insert(buffers.index(source), destination)
            source.paired_with.append(destination)

        # Once relayout owns every later read, the extended lifetime moves
        # from the source to its destinations. A same-view reader after the
        # last transfer still needs the original source through the loop.
        remaining_reads = source.uses[0 if source.first_use_is_read else 1 :]
        if not any(use > max(transfer_ticks) for use in remaining_reads):
            source.lifetime_start_override = None
            source.lifetime_end_override = None
