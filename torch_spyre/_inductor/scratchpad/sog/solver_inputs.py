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

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Optional

from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
)
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.solve_facts import RelayoutEdge, SolveFacts

logger = get_inductor_logger("scratchpad.solver_inputs")

Pairs = list[tuple[int, int]]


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


def with_widening(
    uses: Sequence[int], start: Optional[int], end: Optional[int]
) -> tuple[int, int]:
    """The lifetime ``(start, exclusive end)`` of a buffer with ``uses``, widened
    to ``start`` and ``end`` where they lie outside the uses' span; ``None`` is
    no widening.  ``uses`` must be non-empty: a buffer without uses has no span
    to widen."""
    assert uses, "a lifetime needs at least one use"
    lo, hi = uses[0], uses[-1] + 1
    return (
        lo if start is None else min(lo, start),
        hi if end is None else max(hi, end),
    )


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


def drained_accesses(graph: SpyreOptimizationGraph) -> dict[str, frozenset[str]]:
    """Each carry storage to the post-loop accesses its drain takes over."""
    return {
        storage: drain.drained_accesses
        for storage, drain in solve_facts(graph).drains.items()
        if drain.drained_accesses
    }


def _renumbered(
    pairs: Collection[tuple[int, int]],
    parent_indices: Sequence[int],
    consumer_indices: Sequence[int],
) -> Pairs:
    """``pairs`` over the full menus, kept where both divisions are among the ones
    the solve chooses from, renumbered to their positions there."""
    parents = {entry: position for position, entry in enumerate(parent_indices)}
    consumers = {entry: position for position, entry in enumerate(consumer_indices)}
    return [
        (parents[parent], consumers[consumer])
        for parent, consumer in pairs
        if parent in parents and consumer in consumers
    ]


def producer_division_pairs(
    graph: SpyreOptimizationGraph,
    consumer: str,
    parent_names: Sequence[str],
    indices: Mapping[str, Sequence[int]],
    residency_by_buf: Mapping[str, str | None],
) -> dict[str, Pairs]:
    """The division pairs of ``consumer`` with each producer it reads that may reside
    in LX, in the order of ``parent_names``."""
    table = solve_facts(graph).pairs.producers.get(consumer, {})
    return {
        parent: _renumbered(table[parent], indices[parent], indices[consumer])
        for parent in parent_names
        if parent in table and residency_by_buf.get(parent, "not in graph") is None
    }


def relayout_edge_over_kept_divisions(
    graph: SpyreOptimizationGraph,
    consumer: str,
    parent: str,
    indices: Mapping[str, Sequence[int]],
) -> RelayoutEdge | None:
    """The relayout options of ``consumer``'s read of ``parent``, kept where both
    divisions are among the ones the solve chooses from and renumbered to their
    positions there; ``None`` where none is left."""
    edge = solve_facts(graph).relayouts.get(consumer, {}).get(parent)
    if edge is None:
        return None
    parent_positions = {entry: at for at, entry in enumerate(indices[parent])}
    consumer_positions = {entry: at for at, entry in enumerate(indices[consumer])}
    options = tuple(
        replace(
            option,
            source_division=parent_positions[option.source_division],
            consumer_division=consumer_positions[option.consumer_division],
        )
        for option in edge.options
        if option.source_division in parent_positions
        and option.consumer_division in consumer_positions
    )
    if not options:
        return None
    costs = edge.consumer_costs
    return replace(
        edge,
        options=options,
        consumer_costs=None
        if costs is None
        else {
            consumer_positions[entry]: cost
            for entry, cost in costs.items()
            if entry in consumer_positions
        },
    )


@dataclass
class CarryOwnership:
    """The loop-carry storages whose ownership the solve ties to their writers.

    ``writer_pairs`` maps each writer of a kept storage to the storage and the pairs
    of its divisions with the storage's. ``writers`` lists the writers of a storage
    besides its update.
    """

    writer_pairs: dict[str, tuple[str, Pairs]] = field(default_factory=dict)
    writers: dict[str, list[str]] = field(default_factory=dict)


def carry_ownership(
    graph: SpyreOptimizationGraph,
    indices: Mapping[str, Sequence[int]],
    residency_by_buf: dict[str, str | None],
) -> CarryOwnership:
    """Tie each resident-eligible loop-carry storage to its update and its other
    writers, e.g. the copy-back of an all_reduce_ into the loop result.

    A storage whose update or a writer has no ownership edge stays in HBM, which this
    records in ``residency_by_buf``, and loses every edge on it.
    """
    carry = CarryOwnership()
    writes = solve_facts(graph).pairs.carry_writes
    for name, write in writes.items():
        if not write.tagged_update:
            continue
        if write.pairs is None:
            if residency_by_buf.get(write.storage_name) is None:
                residency_by_buf[write.storage_name] = (
                    "loop carry update ownership unavailable"
                )
        elif residency_by_buf.get(write.storage_name) is None:
            carry.writer_pairs[name] = (
                write.storage_name,
                _renumbered(write.pairs, indices[write.storage_name], indices[name]),
            )
    for name, write in writes.items():
        if (
            not write.mutates_storage
            or name in carry.writer_pairs
            or residency_by_buf.get(write.storage_name) is not None
        ):
            continue
        if write.pairs is not None:
            carry.writer_pairs[name] = (
                write.storage_name,
                _renumbered(write.pairs, indices[write.storage_name], indices[name]),
            )
            carry.writers.setdefault(write.storage_name, []).append(name)
            continue
        logger.warning(
            "loop carry %s stays in HBM: its writer %s has no ownership edge",
            write.storage_name,
            name,
        )
        # Warned here, so the spilled-carry warning must not warn again.
        carry.writers.pop(write.storage_name, None)
        residency_by_buf[write.storage_name] = "loop carry writer ownership unavailable"
        carry.writer_pairs = {
            writer: owned
            for writer, owned in carry.writer_pairs.items()
            if owned[0] != write.storage_name
        }
    return carry


def carry_read_pairs(
    graph: SpyreOptimizationGraph,
    carry: CarryOwnership,
    consumer: str,
    indices: Mapping[str, Sequence[int]],
) -> dict[str, Pairs]:
    """The pairs of ``consumer`` with each kept carry storage it reads through a
    writer, in the order of its reads."""
    kept = {storage for storage, _ in carry.writer_pairs.values()}
    return {
        storage: _renumbered(pairs, indices[storage], indices[consumer])
        for storage, pairs in solve_facts(graph)
        .pairs.carry_reads.get(consumer, {})
        .items()
        if storage in kept
    }


def input_clone_divisions(
    graph: SpyreOptimizationGraph, input_name: str, indices: Mapping[str, Sequence[int]]
) -> tuple[list[CoreDivision], dict[str, Pairs]]:
    """The divisions of a graph input's clone, one per distinct slicing its
    consumers read it by, and each consumer's pairs with them. Empty where no
    consumer division can read a clone."""
    divisions: list[CoreDivision] = []
    clone_of_partition: dict[int, int] = {}
    matches: dict[str, Pairs] = {}
    for read in solve_facts(graph).pairs.clone_reads.get(input_name, ()):
        pairs: Pairs = []
        for position, entry_index in enumerate(indices[read.consumer]):
            entry = read.entries[entry_index] if read.entries else None
            if entry is None:
                continue
            if entry.partition not in clone_of_partition:
                clone_of_partition[entry.partition] = len(divisions)
                # A clone op cannot have a reduction split.
                divisions.append(
                    CoreDivision(splits=dict(entry.splits), reduction_syms=frozenset())
                )
            pairs.append((clone_of_partition[entry.partition], position))
        matches[read.consumer] = pairs
    return divisions, matches
