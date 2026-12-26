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

import heapq
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from torch_spyre._inductor.optimizer.graph import (
    GraphNode,
    SpyreOptimizationGraph,
    check_in_place_edges,
)
from torch_spyre._inductor.scratchpad.utils import round_up_to_alignment

__all__ = ["best_fit", "first_fit", "fit_permutation", "note_no_room"]


@dataclass(frozen=True)
class Gap:
    start: int
    end: int
    in_place_parents: list[str] = field(default_factory=list)


def _topological_sort(
    buffers: list[GraphNode],
    f: Callable[[GraphNode], float] = lambda b: 0,
) -> list[GraphNode]:
    """Topological sort via Kahn's algorithm; ties broken by (f, original_index)."""
    name_to_idx = {b.name: i for i, b in enumerate(buffers)}
    in_degree = [0] * len(buffers)
    children: list[list[int]] = [[] for _ in buffers]

    for i, child in enumerate(buffers):
        for edge in child.in_place:
            parent_name = edge.parent.name
            # A parent barred from LX (or otherwise absent from the candidate
            # set) imposes no ordering: there is no slot for the child to
            # inherit, so it is placed on its own like any other buffer.
            p = name_to_idx.get(parent_name)
            if p is None:
                continue
            children[p].append(i)
            in_degree[i] += 1

    heap: list[tuple[float, int]] = []
    for i, buf in enumerate(buffers):
        if in_degree[i] == 0:
            heapq.heappush(heap, (f(buf), i))

    result: list[GraphNode] = []
    while heap:
        _, i = heapq.heappop(heap)
        result.append(buffers[i])
        for j in children[i]:
            in_degree[j] -= 1
            if in_degree[j] == 0:
                # Use the same key function as the roots so the tie-break is
                # consistent across the whole sort, not just the initial frontier.
                heapq.heappush(heap, (f(buffers[j]), j))

    assert len(result) == len(buffers), (
        "Cycle detected in in-place parent relationships"
    )
    return result


def _all_minus(
    gaps: list[Gap],
    interval: tuple[int, int],
    minimum_size: int,
) -> list[Gap]:
    """Return gaps with interval subtracted, dropping remainders < minimum_size."""
    result = []
    for gap in gaps:
        a, b = gap.start, gap.end
        if a < interval[0]:
            if b < interval[0]:
                if b - a >= minimum_size:
                    result.append(Gap(a, b))
            else:
                if interval[0] - a >= minimum_size:
                    result.append(Gap(a, interval[0]))
        if b > interval[1]:
            if a > interval[1]:
                if b - a >= minimum_size:
                    result.append(Gap(a, b))
            else:
                if b - interval[1] >= minimum_size:
                    result.append(Gap(interval[1], b))
    return result


def free_gaps(
    buffer: GraphNode,
    placed: list[GraphNode],
    limit: int,
    *,
    reuse_in_place_parents: bool = True,
) -> list[Gap]:
    """Build free gaps below ``limit`` for buffer, annotated with valid in-place
    parent addresses.

    Pass 1: subtract address intervals of all already-placed buffers that overlap
    buffer's lifetime. During the in-place attempt, declared parents are kept as
    reuse candidates rather than conflicts. During ordinary fallback placement,
    they are conflicts like every other live buffer.
    Pass 2: for each remaining gap, record which declared parents fit entirely within it.
    """
    gaps: list[Gap] = [Gap(0, limit)]
    parent_names = (
        {edge.parent.name for edge in buffer.in_place}
        if reuse_in_place_parents
        else set()
    )

    for other in placed:
        if other.memory_block.address is None:
            continue
        if other.name in parent_names:
            continue
        if not (
            other.memory_block.start_time < buffer.memory_block.end_time
            and buffer.memory_block.start_time < other.memory_block.end_time
        ):
            continue
        gaps = _all_minus(
            gaps,
            (
                other.memory_block.address,
                other.memory_block.address + other.memory_block.size,
            ),
            buffer.memory_block.size,
        )

    placed_by_name = {b.name: b for b in placed}
    for i, gap in enumerate(gaps):
        new_parents = list(gap.in_place_parents)
        # Don't use the set for iteration: placement reuses in_place_parents[0], so
        # a hash-ordered append here would pick a different in-place parent (hence
        # a different address) run-to-run under PYTHONHASHSEED.
        for edge in buffer.in_place:
            parent_name = edge.parent.name
            parent = placed_by_name.get(parent_name)
            if parent is None or parent.memory_block.address is None:
                continue
            addr_p = parent.memory_block.address
            if gap.start <= addr_p and addr_p + parent.memory_block.size <= gap.end:
                new_parents.append(parent_name)
        gaps[i] = replace(gap, in_place_parents=new_parents)

    return gaps


def first_gap(gaps: list[Gap], size: int, alignment: int) -> Optional[Gap]:
    """Return the first fitting gap, or None."""
    for gap in gaps:
        addr = round_up_to_alignment(gap.start, alignment)
        if addr + size <= gap.end:
            return gap
    return None


def tightest_gap(gaps: list[Gap], size: int, alignment: int) -> Optional[Gap]:
    """Return the tightest fitting gap, or None."""
    best_gap: Optional[Gap] = None
    best_waste: int = 0
    for gap in gaps:
        addr = round_up_to_alignment(gap.start, alignment)
        if addr + size <= gap.end:
            waste = gap.end - addr - size
            if best_gap is None or waste < best_waste:
                best_gap = gap
                best_waste = waste
    return best_gap


def note_no_room(nodes: list[GraphNode]) -> None:
    """Give every spilled node that has no reason the capacity one: it did not
    fit once the higher-value buffers were placed."""
    for b in nodes:
        if b.memory_block.address is None and not b.memory_block.spill_reason:
            b.memory_block.spill_reason = (
                f"no room on scratchpad (t={b.memory_block.start_time}-{b.memory_block.end_time},"
                f" size={b.memory_block.size // 1024} KB)"
            )


def _fit(
    graph: SpyreOptimizationGraph,
    pick_gap: Callable[[list[Gap], int, int], Optional[Gap]],
) -> list[GraphNode]:
    """Pin an LX address on each node of ``graph`` by priority score, in the gap
    ``pick_gap`` chooses, and return its nodes.

    Nodes are sorted topologically (parents before children) with ties broken by
    ascending ``(end_time - start_time - discount) / (len(uses) + write_bonus)``.
    ``discount`` is 0.25 for each in-place relationship the node participates in
    (as a child, as a parent, or both, capped at 0.5); ``write_bonus`` is 0.5 when
    the node's first use is a write (i.e. ``not first_use_is_read``) and 0
    otherwise, since pinning such a node also saves the more expensive first write
    to HBM. Lower score = higher priority = placed first. For each node, free
    address gaps during its lifetime are computed, and the node is placed at the
    start of the chosen gap (rounded up to alignment). In-place reuse is
    attempted first: if a declared parent has already been placed and its address
    falls within a free gap, the child inherits that address. Nodes barred from
    LX, or that do not fit within the graph's capacity, are left spilled
    (``address=None``) with their reason (:func:`note_no_room`).
    """
    buffers = list(graph.planned)
    if not buffers:
        return []
    assert all(buf.memory_block.address is None for buf in buffers), (
        "Buffers cannot be previously or partially planned"
    )
    check_in_place_edges(buffers)
    limit = graph.capacity
    alignment = graph.hardware.alignment

    # Barred buffers keep address=None and are never candidates for a gap,
    # nor obstacles in one (they occupy no LX).
    excluded = graph.record_exclusions(lift_untiled_bar=False)
    buffers_filtered = [
        buffer
        for buffer in buffers
        if buffer.name not in excluded
        and buffer.memory_block.end_time >= buffer.memory_block.start_time + 1
    ]
    parent_names = {e.parent.name for b in buffers_filtered for e in b.in_place}

    def _sort_key(b: GraphNode) -> tuple[float, int]:
        span = b.memory_block.end_time - b.memory_block.start_time
        discount = 0.25 * bool(b.in_place) + 0.25 * (b.name in parent_names)
        # A buffer whose first use is a write (not first_use_is_read) also
        # saves a *write* to HBM on its first step when pinned in LX, on top
        # of the reads saved on later steps. Writes are more expensive than
        # reads, so count that first write as worth 0.5 of an extra use,
        # inflating the denominator to give such buffers a better score.
        # TODO(#6905 follow-up): weigh by b.residency_reads, as the spill
        # costs do; len(uses) counts a read inside a loop once, however
        # many trips re-read it.
        uses = len(b.memory_block.uses) + (
            0.0 if b.memory_block.first_use_is_read else 0.5
        )
        return (span - discount) / uses, span

    buffers_filtered.sort(key=_sort_key)
    buffers_sorted = _topological_sort(buffers_filtered)

    names_to_addresses: dict[str, int] = {}
    for i, buffer in enumerate(buffers_sorted):
        placed = buffers_sorted[:i]
        gaps = free_gaps(buffer, placed, limit)
        gap = pick_gap(
            [gap for gap in gaps if gap.in_place_parents],
            buffer.memory_block.size,
            alignment,
        )
        if gap is not None:
            parent = gap.in_place_parents[0]
            buffer.memory_block.address = names_to_addresses[parent]
            names_to_addresses[buffer.name] = buffer.memory_block.address
        else:
            # Exact parent-slot reuse was not legal, usually because a third
            # live buffer occupies part of that slot. Rebuild the ordinary
            # gaps with the parent treated as a conflict; otherwise a shifted
            # placement can partially overlap the still-live parent.
            gaps = free_gaps(buffer, placed, limit, reuse_in_place_parents=False)
            gap = pick_gap(gaps, buffer.memory_block.size, alignment)
            if gap is not None:
                buffer.memory_block.address = round_up_to_alignment(
                    gap.start, alignment
                )
                names_to_addresses[buffer.name] = buffer.memory_block.address

    note_no_room(buffers)
    return buffers


def first_fit(graph: SpyreOptimizationGraph) -> list[GraphNode]:
    """Pin each node of ``graph`` in the first gap that fits (:func:`_fit`)."""
    return _fit(graph, first_gap)


def best_fit(graph: SpyreOptimizationGraph) -> list[GraphNode]:
    """Pin each node of ``graph`` in the gap that leaves the smallest remainder
    (:func:`_fit`)."""
    return _fit(graph, tightest_gap)


def fit_permutation(
    placement: Callable[[SpyreOptimizationGraph], list[GraphNode]],
    graph: SpyreOptimizationGraph,
    buffers: list[GraphNode],
) -> list[int]:
    """Lay out ``graph`` with ``placement``, then sort ``buffers`` by the
    resulting addresses (looked up by name). Any non-allocated buffers come
    after all allocated buffers. Return this ordering as a list of indices; the
    first index is i such that buffers[i] is one of the buffers allocated at
    address 0, etc. This yields a permutation that gives the given layout, or an
    equivalent one, or occasionally even a better one.

    ``buffers`` need not be (and, to protect them from mutation, should not be)
    the nodes of ``graph`` -- only their names need to match, which is how the
    resulting addresses are looked up."""
    allocated_buffers = placement(graph)

    max_address = max(
        (
            b.memory_block.address
            for b in allocated_buffers
            if b.memory_block.address is not None
        ),
        default=0,
    )
    name_to_address = {
        b.name: (
            b.memory_block.address
            if b.memory_block.address is not None
            else max_address + 1
        )
        for b in allocated_buffers
    }
    return sorted(
        list(range(len(buffers))), key=lambda i: name_to_address[buffers[i].name]
    )
