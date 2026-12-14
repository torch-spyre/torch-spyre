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

"""The pre-``LoopProgram`` lifetime computations, kept only as a parity oracle.

``calculate_liveness`` and ``counted_loop_lifetime_overrides`` are the flat-graph
computations the scratchpad allocator used before it took lifetimes from
``LoopProgram.live_interval``.  Tests compare ``buffer_lifetimes`` with them
(epic #6675, A3e); nothing else uses them.
"""

from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.loop_facts import counted_loop_path
from torch_spyre._inductor.pass_utils import op_read_writes


def calculate_liveness(graph: GraphLowering) -> dict[str, list[int]]:
    """Return a dict mapping each buffer name to the sorted list of operation indices
    at which that buffer is accessed (read or written).  Graph inputs are seeded with
    an empty list; unused inputs remain empty.

    Indices are *distinct*: one entry per accessing operation, not per access.
    ``rw.reads | rw.writes`` is a set of dependencies rather than of names, so an
    op that touches one buffer through two different index expressions -- e.g. the
    fused ``x[:, 0:512] + x[:, 512:1024]``, which reads ``arg0_1`` at
    ``1024*d0 + d1`` and at ``1024*d0 + d1 + 512`` -- contributes two deps naming
    it, and appending per dep would repeat that op's index.  A repeat is not
    meaningful here (``start_time``/``end_time`` bracket the list and cannot see
    it) and it inflates ``read_count``, so it is dropped.  This is what lets
    :class:`~torch_spyre._inductor.scratchpad.plan_solver.LifetimeBoundBuffer`
    require strictly increasing ``uses``, and makes ``read_count == 0`` mean
    exactly "written but never read" for a computed buffer.

    Note: previously, unused graph inputs did not appear in the returned dict at
    all.  Now they appear with an empty list, and ``_build_bound_buffers`` skips
    them on ``not uses``."""
    liveness: dict[str, list[int]] = {}
    for input_name in graph.graph_input_names:
        liveness[input_name] = []
    for i, op in enumerate(graph.operations):
        rw = op_read_writes(op)
        for mem_dep in rw.reads | rw.writes:
            buf_name = mem_dep.name
            uses = liveness.setdefault(buf_name, [])
            # Ops are walked in order, so only the tail can repeat i.
            if not uses or uses[-1] != i:
                uses.append(i)
    return liveness


def counted_loop_lifetime_overrides(
    graph: GraphLowering,
) -> tuple[dict[str, int], dict[str, int]]:
    """Return lifetime bounds for values reused by counted loops.

    The graph contains one textual copy of a loop body.  Ordinary liveness
    therefore sees only the first runtime iteration and may reuse a value's LX
    address later in that body, even though the next iteration reads it again.
    A value born outside a loop and read inside it must stay alive through that
    loop, including the backedge from its last textual read to its first read in
    the next iteration. Model it as live for the loop's full textual interval.
    This records that storage fact without adding fake reads to the flat uses
    (:func:`liveness`), while unrelated loop-local temporaries retain
    their ordinary per-iteration lifetimes.
    """

    group_path = counted_loop_path

    loop_start: dict[tuple[int, ...], int] = {}
    loop_end: dict[tuple[int, ...], int] = {}
    birth_group: dict[str, tuple[int, ...]] = {
        name: () for name in graph.graph_input_names
    }
    first_access: dict[str, int] = {}
    last_access: dict[str, int] = {}

    for index, op in enumerate(graph.operations):
        path = group_path(op)
        for depth in range(1, len(path) + 1):
            loop = path[:depth]
            loop_start.setdefault(loop, index)
            loop_end[loop] = index
        rw = op_read_writes(op)
        for dep in rw.writes:
            birth_group.setdefault(dep.name, path)
            first_access.setdefault(dep.name, index)
            last_access[dep.name] = index
        for dep in rw.reads:
            birth_group.setdefault(dep.name, ())
            first_access.setdefault(dep.name, index)
            last_access[dep.name] = index

    start_overrides: dict[str, int] = {}
    end_overrides: dict[str, int] = {}
    for index, op in enumerate(graph.operations):
        consumer_path = group_path(op)
        if not consumer_path:
            continue
        for dep in op_read_writes(op).reads:
            producer_path = birth_group.get(dep.name, ())
            common = 0
            while (
                common < len(producer_path)
                and common < len(consumer_path)
                and producer_path[common] == consumer_path[common]
            ):
                common += 1
            if common == len(consumer_path):
                continue
            enclosing_loop = consumer_path[: common + 1]
            start = loop_start[enclosing_loop]
            end = loop_end[enclosing_loop] + 1
            # Each bound is decided on its own, for every crossing value and not
            # only tagged carries. A loop-invariant read inside the body is also
            # read on every iteration, so a loop-local that dies before its first
            # in-loop read can share its address and clobber it across the
            # backedge; and gating the start on the end's condition skips it
            # entirely for a value that is also read after the loop.
            if start < first_access.get(dep.name, index):
                start_overrides[dep.name] = min(
                    start_overrides.get(dep.name, start), start
                )
            if end > last_access.get(dep.name, index) + 1:
                end_overrides[dep.name] = max(end_overrides.get(dep.name, 0), end)
    return start_overrides, end_overrides


def legacy_lifetimes(graph: GraphLowering) -> dict[str, tuple[int, int]]:
    """``(start, end)`` of each buffer with uses, as the allocator once built them."""
    starts, ends = counted_loop_lifetime_overrides(graph)
    return {
        name: (starts.get(name, uses[0]), ends.get(name, uses[-1] + 1))
        for name, uses in calculate_liveness(graph).items()
        if uses
    }
