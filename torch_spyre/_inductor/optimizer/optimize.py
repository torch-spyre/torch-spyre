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

"""The optimizer as one pre-scheduling pass: IR in, IR out.

:func:`optimize` builds the optimization graph of the lowering, plans on it,
writes the plan back to the lowering, and drops the graph. The pass list
(``passes.CustomPreSchedulingPasses``) is the same for every configuration.
What depends on the configuration is which decisions :func:`generate` pins on
the graph and which it leaves to the solve.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from torch_spyre._inductor import timing_recorder
from torch_spyre._inductor.parallel_precompile import report_output_layouts
from torch_spyre._inductor.sharded_hbm import plan_sharded_hbm
from torch_spyre._inductor.work_division import pin_work_divisions
from torch_spyre._inductor.optimizer.pins import (
    build_optimization_graph,
    divide_later,
    drop_optimization_graph,
    optimization_graph,
)
from torch_spyre._inductor.scratchpad.allocator import (
    plan_allocation,
    solve_decides_span_overflow_tiling,
    solve_decides_work_division,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import apply_pinned_tilings
from torch_spyre._inductor.loop_checker import check_loops
from torch_spyre._inductor.loop_node import build_pending_loop_nodes
from torch_spyre._inductor.read_copy_elision import elide_proven_read_copies
from torch_spyre._inductor.wsr.coarse_tile_span_overflow import span_overflow_groups

if TYPE_CHECKING:
    from torch._inductor.graph import GraphLowering


def optimize(lowering: "GraphLowering") -> None:
    """Pre-scheduling pass: tile, divide and place ``lowering``'s ops.

    Every buffer must have its final device layout (``FixedTiledLayout``). The
    optimization graph lives only as long as this call: it starts from the ops
    as they are now, not from what the layout passes noted on theirs, and
    nothing after this pass reads it.
    """
    drop_optimization_graph(lowering)
    try:
        generate(lowering)
        # The graph outputs' layouts are final here. A forked precompile child
        # reports them to its parent before the solve (parallel_precompile).
        with _step(lowering, "report_output_layouts"):
            report_output_layouts(lowering)
        with _step(lowering, "plan_allocation"):
            plan_allocation(lowering)
        # Copies are kept through physical planning; then only those whose
        # direct-read form is proven equivalent are removed.
        with _step(lowering, "elide_proven_read_copies"):
            elide_proven_read_copies(lowering)
    finally:
        drop_optimization_graph(lowering)


def generate(lowering: "GraphLowering") -> None:
    """Build ``lowering``'s optimization graph, and pin on it every decision
    the configured solve does not take itself.

    Under CP-SAT the solve takes both the span-overflow tilings and the work
    divisions, the annealer the work divisions, and the greedy placement (or no
    LX planning) neither. The shard plan is pinned for all of them.
    """
    with _step(lowering, "build_optimization_graph"):
        build_optimization_graph(lowering)

    # A solve that cannot choose a tiling gets the planner's, on the lowering,
    # as each op's only one. Only ops in an indirect access are planned when the
    # span hints are off (span_overflow_groups), so that flag is not read here.
    if not solve_decides_span_overflow_tiling(lowering):
        with _step(lowering, "tile_span_overflow"):
            span_overflow_groups(optimization_graph(lowering))
            apply_pinned_tilings(lowering)

    # The shard plan pins the split of ops on sharded operands before any other
    # division. It must also run before anything that could insert a consumer of
    # a sharded buffer: its rejection loops only see the graph as of this point
    # (compute_ops' all-sharded check is the second net). Tiling later, from the
    # solve, adds no such consumer: a group that touches sharded storage is
    # refused (span_overflow_tilings).
    with _step(lowering, "plan_sharded_hbm"):
        plan_sharded_hbm(lowering)

    # Every division computes the op's span floors itself.
    with _step(lowering, "divide_work"):
        graph = optimization_graph(lowering)
        if solve_decides_work_division():
            divide_later(graph, [node for node in graph.nodes if node.divisible])
        else:
            pin_work_divisions(graph)


@contextmanager
def _step(lowering: "GraphLowering", name: str) -> Iterator[None]:
    """Time one step of the pass and leave the loop tree whole after it: the
    loops it lowered become nodes, and a broken tree is reported by step."""
    with timing_recorder.stage(f"stage:optimize:{name}"):
        yield
        build_pending_loop_nodes(lowering)
    check_loops(lowering, where=f"optimize:{name}")
