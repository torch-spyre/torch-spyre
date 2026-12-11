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
from collections.abc import Sequence
from typing import Optional, Callable

from torch_spyre._inductor.scratchpad.plan_solver import (
    LifetimeBoundBuffer,
    _check_in_place_relationships,
)
from torch_spyre._inductor.scratchpad.utils import round_up_to_alignment

__all__ = [
    "FirstFitLayoutSolver",
    "BestFitLayoutSolver",
    "_check_in_place_relationships",
]


@dataclass(frozen=True)
class Gap:
    start: int
    end: int
    in_place_parents: list[str] = field(default_factory=list)


def _topological_sort(
    buffers: list[LifetimeBoundBuffer],
    f: Callable[[LifetimeBoundBuffer], float] = lambda b: 0,
) -> list[LifetimeBoundBuffer]:
    """Topological sort via Kahn's algorithm; ties broken by (f, original_index)."""
    name_to_idx = {b.name: i for i, b in enumerate(buffers)}
    in_degree = [0] * len(buffers)
    children: list[list[int]] = [[] for _ in buffers]

    for i, child in enumerate(buffers):
        for parent_name in child.in_place_parents:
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

    result: list[LifetimeBoundBuffer] = []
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


class FirstFitLayoutSolver:
    """Allocates buffers by priority score, placing each in the first gap that fits.

    Buffers are sorted topologically (parents before children) with ties broken by ascending
    ``(end_time - start_time - discount) / (len(uses) + write_bonus)``. ``discount`` is 0.25 for
    each in-place relationship the buffer participates in (as a child, as a parent, or both,
    capped at 0.5); ``write_bonus`` is 0.5 when the buffer's first use is a write (i.e.
    ``not first_use_is_read``) and 0 otherwise, since pinning such a buffer also saves the more
    expensive first write to HBM. Lower score = higher priority = placed first.  For each buffer,
    free address gaps during its lifetime are computed; the buffer is placed at the start of the
    first gap large enough to hold it (rounded up to alignment). In-place reuse is attempted
    first: if a declared parent has already been placed and its address falls within a free gap,
    the child inherits that address.  Buffers that cannot fit within self.limit are evicted
    (address=None).
    """

    def __init__(
        self, buffers: Sequence[LifetimeBoundBuffer], size: int, alignment: int = 128
    ):
        """A packer over ``buffers`` for a scratchpad of ``size`` bytes, every
        placement aligned to ``alignment`` (one Spyre stick by default). It is
        single-use: make a fresh one for each buffer set to plan."""
        self.buffers: list[LifetimeBoundBuffer] = list(buffers)
        self.limit = size
        self.alignment = alignment

    def excluded(self, buffer: LifetimeBoundBuffer) -> Optional[str]:
        """Why ``buffer`` may not reside in LX, or ``None`` if it may."""
        if buffer.residency_reason is not None:
            return buffer.residency_reason
        if buffer.untiled_bar is not None:
            return buffer.untiled_bar
        if buffer.min_footprint > self.limit:
            return (
                f"min footprint {buffer.min_footprint} B > LX capacity {self.limit} B"
            )
        return None

    def partition(
        self,
    ) -> tuple[list[LifetimeBoundBuffer], list[LifetimeBoundBuffer]]:
        """Split :attr:`buffers` into ``(placeable, excluded)``, recording each
        exclusion reason on its buffer's ``spill_reason``."""
        for buffer in self.buffers:
            buffer.spill_reason = self.excluded(buffer)
        placeable = [b for b in self.buffers if b.spill_reason is None]
        excluded = [b for b in self.buffers if b.spill_reason is not None]
        return placeable, excluded

    def _all_minus(
        self,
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

    def _build_gaps(
        self,
        buffer: LifetimeBoundBuffer,
        placed: list[LifetimeBoundBuffer],
        *,
        reuse_in_place_parents: bool = True,
    ) -> list[Gap]:
        """Build free gaps for buffer, annotated with valid in-place parent addresses.

        Pass 1: subtract address intervals of all already-placed buffers that overlap
        buffer's lifetime. During the in-place attempt, declared parents are kept as
        reuse candidates rather than conflicts. During ordinary fallback placement,
        they are conflicts like every other live buffer.
        Pass 2: for each remaining gap, record which declared parents fit entirely within it.
        """
        gaps: list[Gap] = [Gap(0, self.limit)]
        parent_names = set(buffer.in_place_parents) if reuse_in_place_parents else set()

        for other in placed:
            if other.address is None:
                continue
            if other.name in parent_names:
                continue
            if not (
                other.start_time < buffer.end_time
                and buffer.start_time < other.end_time
            ):
                continue
            gaps = self._all_minus(
                gaps, (other.address, other.address + other.size), buffer.size
            )

        placed_by_name = {b.name: b for b in placed}
        for i, gap in enumerate(gaps):
            new_parents = list(gap.in_place_parents)
            # Don't use the set for iteration: plan_layout reuses in_place_parents[0], so a
            # hash-ordered append here would pick a different in-place parent (hence
            # a different address) run-to-run under PYTHONHASHSEED.
            for parent_name in buffer.in_place_parents:
                parent = placed_by_name.get(parent_name)
                if parent is None or parent.address is None:
                    continue
                addr_p = parent.address
                if gap.start <= addr_p and addr_p + parent.size <= gap.end:
                    new_parents.append(parent_name)
            gaps[i] = replace(gap, in_place_parents=new_parents)

        return gaps

    def _pick_gap(
        self,
        gaps: list[Gap],
        size: int,
    ) -> Optional[Gap]:
        """Return the first fitting gap, or None."""
        for gap in gaps:
            addr = round_up_to_alignment(gap.start, self.alignment)
            if addr + size <= gap.end:
                return gap
        return None

    def plan_layout(self, log_lx_usage: bool = False) -> list[LifetimeBoundBuffer]:
        buffers = self.buffers
        if not buffers:
            return []
        assert all(buf.address is None for buf in buffers), (
            "Buffers cannot be previously or partially planned"
        )
        _check_in_place_relationships(buffers)

        # Barred buffers keep address=None and are never candidates for a gap,
        # nor obstacles in one (they occupy no LX).
        placeable, _ = self.partition()
        buffers_filtered = [
            buffer for buffer in placeable if buffer.end_time >= buffer.start_time + 1
        ]
        parent_names = {p for b in buffers_filtered for p in b.in_place_parents}

        def _sort_key(b: LifetimeBoundBuffer) -> tuple[float, int]:
            span = b.end_time - b.start_time
            discount = 0.25 * bool(b.in_place_parents) + 0.25 * (b.name in parent_names)
            # A buffer whose first use is a write (not first_use_is_read) also
            # saves a *write* to HBM on its first step when pinned in LX, on top
            # of the reads saved on later steps. Writes are more expensive than
            # reads, so count that first write as worth 0.5 of an extra use,
            # inflating the denominator to give such buffers a better score.
            uses = len(b.uses) + (0.0 if b.first_use_is_read else 0.5)
            return (span - discount) / uses, span

        buffers_filtered.sort(key=_sort_key)
        buffers_sorted = _topological_sort(buffers_filtered)

        names_to_addresses: dict[str, int] = {}
        for i, buffer in enumerate(buffers_sorted):
            placed = buffers_sorted[:i]
            gaps = self._build_gaps(buffer, placed)
            gap = self._pick_gap(
                [gap for gap in gaps if gap.in_place_parents],
                buffer.size,
            )
            if gap is not None:
                parent = gap.in_place_parents[0]
                buffer.address = names_to_addresses[parent]
                names_to_addresses[buffer.name] = buffer.address
            else:
                # Exact parent-slot reuse was not legal, usually because a third
                # live buffer occupies part of that slot. Rebuild the ordinary
                # gaps with the parent treated as a conflict; otherwise a shifted
                # placement can partially overlap the still-live parent.
                gaps = self._build_gaps(
                    buffer,
                    placed,
                    reuse_in_place_parents=False,
                )
                gap = self._pick_gap(gaps, buffer.size)
                if gap is not None:
                    buffer.address = round_up_to_alignment(gap.start, self.alignment)
                    names_to_addresses[buffer.name] = buffer.address

        return list(buffers)


class BestFitLayoutSolver(FirstFitLayoutSolver):
    """Like FirstFitLayoutSolver but places each buffer in the tightest fitting gap.

    Inherits all logic from FirstFitLayoutSolver; only the gap-selection policy
    differs: instead of picking the first gap large enough to hold the buffer,
    this picks the gap that minimises leftover space after placement.
    """

    def _pick_gap(
        self,
        gaps: list[Gap],
        size: int,
    ) -> Optional[Gap]:
        """Return the tightest fitting gap, or None."""
        best_gap: Optional[Gap] = None
        best_waste: int = 0
        for gap in gaps:
            addr = round_up_to_alignment(gap.start, self.alignment)
            if addr + size <= gap.end:
                waste = gap.end - addr - size
                if best_gap is None or waste < best_waste:
                    best_gap = gap
                    best_waste = waste
        return best_gap
