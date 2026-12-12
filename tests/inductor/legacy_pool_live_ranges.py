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

"""The HBM pool's live-range rule before loop queries A4b: the parity oracle.

``hbm_pool_planning`` took this rule from production when it switched to
``ScheduledProgram.storage_live_interval``. It is kept here, verbatim, so
``test_scheduled_queries_parity`` can keep checking that the program's intervals
lie inside it. Nothing in ``torch_spyre`` imports it.
"""

from typing import Callable

from torch._inductor.scheduler import BaseSchedulerNode

from torch_spyre._inductor.scheduler import CountedLoopSchedulerNode


def compute_live_ranges(
    nodes: list[BaseSchedulerNode],
    pool_candidates: set[str],
    alloc_id_of: "Callable[[str], int | None]",
) -> dict[str, tuple[int, int]]:
    """Return {buf_name: (start_step, end_step)} for each pool candidate.

    start_step: timestep of the node that writes the buffer.
    end_step: last timestep at which any node reads the buffer.

    Two or more candidate names can share the same underlying
    FixedTiledLayout.allocation dict object -- see `_alloc_id` -- when a
    MutationLayoutSHOULDREMOVE retarget (e.g. the copy-in/retarget/copy-back
    sequence enforce_indirect_access_layout.py's
    _insert_mutation_relayout_copy inserts for a non-compliant scatter
    destination) makes one op's layout literally *be* another buffer's
    layout instance. Since they are truly one physical storage location,
    their live range must be the union of every aliased name's individual
    range -- not each name's own range in isolation -- or the allocator
    could place another buffer's block on top of storage one of the
    aliased names still needs. Every name in such a group gets the exact
    same merged (start, end) here so the caller can allocate it once (via
    `alloc_id_of`) using a range that is safe for every alias.
    """
    start: dict[str, int] = {}
    end: dict[str, int] = {}

    for idx, node in enumerate(nodes):
        rw = node.read_writes
        for dep in rw.writes:
            if dep.name in pool_candidates:
                start[dep.name] = idx
                if isinstance(node, CountedLoopSchedulerNode):
                    # A counted loop is one opaque step: a buffer it writes is
                    # live at least through that step (every trip), whether
                    # or not its node keeps the internal read (a
                    # LoopSchedulerNode keeps external reads only).  Without
                    # this, such a buffer would stay live to the end of the
                    # bundle and block reuse by a later sibling loop.
                    end[dep.name] = max(end.get(dep.name, idx), idx)
        for dep in rw.reads:
            if dep.name in pool_candidates:
                end[dep.name] = idx

    live_ranges: dict[str, tuple[int, int]] = {}
    for name in pool_candidates:
        if name in start:
            live_ranges[name] = (start[name], end.get(name, len(nodes) + 1))

    # Merge ranges within each alias group (same id(layout.allocation)).
    group_range: dict[int, tuple[int, int]] = {}
    for name, (s, e) in live_ranges.items():
        alloc_id = alloc_id_of(name)
        if alloc_id is None:
            continue
        gs, ge = group_range.get(alloc_id, (s, e))
        group_range[alloc_id] = (min(gs, s), max(ge, e))
    for name in live_ranges:
        alloc_id = alloc_id_of(name)
        if alloc_id is not None and alloc_id in group_range:
            live_ranges[name] = group_range[alloc_id]

    return live_ranges
