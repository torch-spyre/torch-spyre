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

:func:`optimize` calls the steps in order: generate the optimization graph, and
plan on it (:func:`~torch_spyre._inductor.scratchpad.allocator.plan_allocation`),
which writes the plan back to the lowering. Each step is a function, called and
timed by :func:`timed_block`.

The pass list (``passes.CustomPreSchedulingPasses``) is the same for every
configuration. What depends on it is which decisions :func:`generate` pins on
the graph, and which it leaves to the solve.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Concatenate, Generic, ParamSpec, TypeVar

from torch_spyre._inductor import timing_recorder
from torch_spyre._inductor.loop_checker import check_loops
from torch_spyre._inductor.loop_node import build_pending_loop_nodes
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.pins import divide_later
from torch_spyre._inductor.parallel_precompile import report_output_layouts
from torch_spyre._inductor.scratchpad.allocator import (
    plan_allocation,
    solve_decides_span_overflow_tiling,
    solve_decides_work_division,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import apply_pinned_tilings
from torch_spyre._inductor.sharded_hbm import plan_sharded_hbm
from torch_spyre._inductor.work_division import pin_work_divisions
from torch_spyre._inductor.wsr.coarse_tile_span_overflow import span_overflow_groups

if TYPE_CHECKING:
    from torch._inductor.graph import GraphLowering

P = ParamSpec("P")
R = TypeVar("R")


class TimedBlock(Generic[P, R]):
    """What :func:`timed_block` yields: :meth:`run` calls the step it times."""

    def __init__(self, step: Callable[Concatenate[GraphLowering, P], R]) -> None:
        self._step = step
        self.lowering: GraphLowering | None = None

    def run(self, lowering: GraphLowering, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call the step on ``lowering`` and return its result."""
        self.lowering = lowering
        return self._step(lowering, *args, **kwargs)


@contextmanager
def timed_block(
    step: Callable[Concatenate[GraphLowering, P], R],
) -> Iterator[TimedBlock[P, R]]:
    """Time a block that runs ``step``, a function whose first argument is the
    lowering, as ``stage:optimize:<name of the function>``::

        with timed_block(divide_work) as block:
            block.run(lowering, graph)

    The block leaves the loop tree whole: the loops it lowered become nodes, and
    a broken tree is reported by step.
    """
    name = step.__name__
    block = TimedBlock(step)
    with timing_recorder.stage(f"stage:optimize:{name}"):
        yield block
        assert block.lowering is not None, f"the block of {name} did not run it"
        build_pending_loop_nodes(block.lowering)
    check_loops(block.lowering, where=f"optimize:{name}")


def optimize(lowering: GraphLowering) -> None:
    """Pre-scheduling pass: tile, divide and place ``lowering``'s ops.

    Every buffer must have its final device layout (``FixedTiledLayout``), and
    the ops must be in topological order, as GraphLowering guarantees.
    :func:`generate` makes the optimization graph of ``lowering``, and the
    planning takes it as an argument: nothing outside this call holds it.
    """
    with timed_block(generate) as block:
        graph = block.run(lowering)
    with timed_block(plan_allocation) as block:
        block.run(lowering, graph)


def generate(lowering: GraphLowering) -> SpyreOptimizationGraph:
    """Make the optimization graph, and pin on it every decision the solve
    does not take itself. Return it.

    Under CP-SAT the solve takes both the span-overflow tilings and the work
    divisions, the annealer the work divisions, and the greedy placement (or no
    LX planning) neither. The shard plan is pinned for all of them.
    """
    graph = SpyreOptimizationGraph(lowering)
    if not solve_decides_span_overflow_tiling(lowering):
        with timed_block(tile_span_overflow) as block:
            block.run(lowering, graph)
    # Before any other division, and before anything that could insert a consumer
    # of a sharded buffer: its rejection loops only see the graph as of this point
    # (``compute_ops``' all-sharded check is the second net). Tiling later, from
    # the solve, adds no such consumer: a group that touches sharded storage is
    # refused (``span_overflow_tilings``).
    with timed_block(plan_sharded_hbm) as block:
        block.run(lowering, graph)
    with timed_block(divide_work) as block:
        block.run(lowering, graph)
    # The graph outputs' layouts are final here: a forked precompile child sends
    # them to its parent before the solve (``parallel_precompile``).
    with timed_block(report_output_layouts) as block:
        block.run(lowering)
    return graph


def tile_span_overflow(lowering: GraphLowering, graph: SpyreOptimizationGraph) -> None:
    """Tile the lowering with the span-overflow planner's tilings, for a solve
    that cannot choose one: each becomes its op's only tiling.

    Only ops in an indirect access are planned when the span hints are off
    (``span_overflow_groups``), so that flag is not read here.
    """
    span_overflow_groups(graph)
    apply_pinned_tilings(graph, lowering)


def divide_work(lowering: GraphLowering, graph: SpyreOptimizationGraph) -> None:
    """Pin every op's division, or leave them to a solve that divides the work.
    Every division computes the op's span floors itself."""
    if solve_decides_work_division():
        divide_later(graph, [node for node in graph.nodes if node.divisible])
    else:
        pin_work_divisions(graph)
