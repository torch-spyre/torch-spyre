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

:func:`optimize_for` calls the steps in order: generate the optimization graph,
build what the solver decides over, decide, and apply the plan to the lowering.
Each step is a :class:`TimedStep`.

The pass list (``passes.CustomPreSchedulingPasses``) is the same for every
configuration. What depends on it is the solver type
(:func:`~torch_spyre._inductor.optimizer.solver.solver_type.configured_solver`):
which decisions :class:`Generate` pins on the graph, and which it leaves to the
solve.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Generic, ParamSpec, TypeVar

import regex as re
from torch._inductor.ir import ComputedBuffer

from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_checker import check_loops
from torch_spyre._inductor.loop_node import all_ops, build_pending_loop_nodes
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.optimizer.apply_plan import apply_plan
from torch_spyre._inductor.optimizer.builder import Builder
from torch_spyre._inductor.optimizer.cost_record import dump_solve
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import Hardware, target_hardware
from torch_spyre._inductor.optimizer.pins import (
    build_optimization_graph,
    divide_later,
    drop_optimization_graph,
)
from torch_spyre._inductor.optimizer.solver.errors import InfeasiblePlan, SolveError
from torch_spyre._inductor.optimizer.solver.sa_cooptimizer import SAFamily
from torch_spyre._inductor.optimizer.solver.solver_type import (
    SolverType,
    configured_solver,
)
from torch_spyre._inductor.optimizer.tiling import TileSpec
from torch_spyre._inductor.parallel_precompile import report_output_layouts
from torch_spyre._inductor.read_copy_elision import elide_proven_read_copies
from torch_spyre._inductor.scratchpad.boundary_clones import validated_drain_plans
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    apply_pinned_tilings,
    span_overflow_tilings,
)
from torch_spyre._inductor.scratchpad.lx_context_switching import (
    LxContextSwitchingPass,
)
from torch_spyre._inductor.scratchpad.lx_relayout import anchor_lx_relayout_ownership
from torch_spyre._inductor.sharded_hbm import plan_sharded_hbm
from torch_spyre._inductor.work_division import has_work_div_hint, pin_work_divisions
from torch_spyre._inductor.wsr.coarse_tile_span_overflow import span_overflow_groups

if TYPE_CHECKING:
    from torch._inductor.graph import GraphLowering

# The allocator's: the logs keep the name they are filtered by.
logger = get_inductor_logger("scratchpad.allocator")

P = ParamSpec("P")
R = TypeVar("R")


class TimedStep(ABC, Generic[P, R]):
    """One step of the optimizer: ``TimedStep[[<types of its arguments after the
    lowering>], <type of its result>]``. A subclass does its work in
    :meth:`_run_impl`; callers call :meth:`run`.
    """

    def run(self, lowering: "GraphLowering", *args: P.args, **kwargs: P.kwargs) -> R:
        """Time the step and leave the loop tree whole after it: the loops it
        lowered become nodes, and a broken tree is reported by step."""
        name = self.name()
        with timing_recorder.stage(f"stage:optimize:{name}"):
            result = self._run_impl(lowering, *args, **kwargs)
            build_pending_loop_nodes(lowering)
        check_loops(lowering, where=f"optimize:{name}")
        return result

    @classmethod
    def name(cls) -> str:
        """The name the step is timed under: its class name, in snake case."""
        return re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).lower()

    @abstractmethod
    def _run_impl(
        self, lowering: "GraphLowering", *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """The step's work on ``lowering``."""


def optimize(lowering: "GraphLowering") -> None:
    """Pre-scheduling pass: tile, divide and place ``lowering``'s ops, for the
    target card and with the solver config asks for."""
    optimize_for(lowering, target_hardware(), configured_solver())


def optimize_for(
    lowering: "GraphLowering", hardware: Hardware, solver: SolverType | None
) -> None:
    """Tile, divide and place ``lowering``'s ops for ``hardware``, with
    ``solver`` (None: LX planning is off, so every decision is pinned and
    nothing is placed).

    Every buffer must have its final device layout (``FixedTiledLayout``), and
    the ops must be in topological order, as GraphLowering guarantees.
    :class:`Generate` makes the optimization graph from the ops as they are
    now, and every later step takes it as an argument: nothing outside this
    call holds it.
    """
    # The layout passes' own graph: they are done with it.
    drop_optimization_graph(lowering)
    graph = Generate().run(lowering, solver)

    if solver is None:
        # There is no plan to apply, and so no apply_plan to remove the read
        # copies: remove them here.
        ElideReadCopies().run(lowering)
        return

    try:
        menus: Mapping[str, tuple[TileSpec, ...]] = {}
        if solver.plans_span_overflow:
            menus = TilingMenus().run(lowering, graph)
        program = BuildOptions().run(lowering, graph, hardware, solver, menus)
        Decide().run(lowering, graph, solver, program)
    except InfeasiblePlan as error:
        raise InfeasiblePlan(_infeasible_message(error, lowering)) from error
    except SolveError as error:
        # Strong exception guarantee: a SolveError comes from the solve, or from
        # the span-overflow menu check before it (DivisionCandidates.division_map),
        # before apply_plan commits divisions, relayouts or addresses. So the
        # annealer plans the graph from the start. If it fails too, the compile
        # fails.
        solver = Replan().run(lowering, graph, solver, error)
        program = BuildOptions().run(lowering, graph, hardware, solver, {})
        Decide().run(lowering, graph, solver, program)

    ApplyPlan().run(lowering, graph, solver)


class Generate(TimedStep[[SolverType | None], SpyreOptimizationGraph]):
    """Build the optimization graph, and pin on it every decision the solve
    does not take itself. Return it.

    Under CP-SAT the solve takes both the span-overflow tilings and the work
    divisions, the annealer the work divisions, and the greedy placement (or no
    LX planning) neither. The shard plan is pinned for all of them.
    """

    def _run_impl(
        self, lowering: "GraphLowering", solver: SolverType | None
    ) -> SpyreOptimizationGraph:
        graph = BuildOptimizationGraph().run(lowering)
        if solver is None or not solver.plans_span_overflow:
            TileSpanOverflow().run(lowering, graph)
        PlanShardedHbm().run(lowering, graph)
        DivideWork().run(lowering, graph, solver)
        ReportOutputLayouts().run(lowering)
        return graph


class BuildOptimizationGraph(TimedStep[[], SpyreOptimizationGraph]):
    """Build the graph the pins go on, a node per op. Return it."""

    def _run_impl(self, lowering: "GraphLowering") -> SpyreOptimizationGraph:
        return build_optimization_graph(lowering)


class TileSpanOverflow(TimedStep[[SpyreOptimizationGraph], None]):
    """Tile the lowering with the span-overflow planner's tilings, for a solve
    that cannot choose one: each becomes its op's only tiling.

    Only ops in an indirect access are planned when the span hints are off
    (``span_overflow_groups``), so that flag is not read here.
    """

    def _run_impl(
        self, lowering: "GraphLowering", graph: SpyreOptimizationGraph
    ) -> None:
        span_overflow_groups(graph)
        apply_pinned_tilings(graph, lowering)


class PlanShardedHbm(TimedStep[[SpyreOptimizationGraph], None]):
    """Pin the split of ops on sharded operands, before any other division.

    It must also run before anything that could insert a consumer of a sharded
    buffer: its rejection loops only see the graph as of this point
    (``compute_ops``' all-sharded check is the second net). Tiling later, from
    the solve, adds no such consumer: a group that touches sharded storage is
    refused (``span_overflow_tilings``).
    """

    def _run_impl(
        self, lowering: "GraphLowering", graph: SpyreOptimizationGraph
    ) -> None:
        plan_sharded_hbm(graph, lowering)


class DivideWork(TimedStep[[SpyreOptimizationGraph, SolverType | None], None]):
    """Pin every op's division, or leave them to a solve that divides the work.
    Every division computes the op's span floors itself."""

    def _run_impl(
        self,
        lowering: "GraphLowering",
        graph: SpyreOptimizationGraph,
        solver: SolverType | None,
    ) -> None:
        if solver is not None and solver.divides_work:
            divide_later(graph, [node for node in graph.nodes if node.divisible])
        else:
            pin_work_divisions(graph)


class ReportOutputLayouts(TimedStep[[], None]):
    """Report the graph outputs' layouts, which are final here: a forked
    precompile child sends them to its parent before the solve
    (``parallel_precompile``)."""

    def _run_impl(self, lowering: "GraphLowering") -> None:
        report_output_layouts(lowering)


class ElideReadCopies(TimedStep[[], None]):
    """Remove the read copies whose direct read is proven equivalent, where no
    :class:`ApplyPlan` does it."""

    def _run_impl(self, lowering: "GraphLowering") -> None:
        elide_proven_read_copies(lowering)


class TilingMenus(
    TimedStep[[SpyreOptimizationGraph], Mapping[str, tuple[TileSpec, ...]]]
):
    """Run the span-overflow planner for a solve that picks the tilings
    (``SolverType.plans_span_overflow``); otherwise :class:`Generate` ran it.
    Return the tilings the solve picks from, by the name of the op.

    A group the solve cannot take is tiled at once, with the planner's tilings,
    before the options are built. :class:`Replan` tiles the other groups if the
    solve fails.
    """

    def _run_impl(
        self, lowering: "GraphLowering", graph: SpyreOptimizationGraph
    ) -> Mapping[str, tuple[TileSpec, ...]]:
        with timing_recorder.stage(
            "stage:CoOptimizingAllocator:span_overflow_tilings"
        ) as event:
            tilings = span_overflow_tilings(graph, lowering)
        event.meta["menu_ops"] = len(tilings.menus)
        event.meta["left_groups"] = len(tilings.left)
        event.meta["kept_groups"] = len(tilings.kept)
        apply_pinned_tilings(graph, lowering)
        return tilings.menus


class BuildOptions(
    TimedStep[
        [
            SpyreOptimizationGraph,
            Hardware,
            SolverType,
            Mapping[str, tuple[TileSpec, ...]],
        ],
        LoopProgram,
    ]
):
    """Build on the graph what the solver decides over (:class:`Builder`): the
    boxes with their divisions, tilings and residency, and the relayout copies.
    Return the loop program they were built from.
    """

    def _run_impl(
        self,
        lowering: "GraphLowering",
        graph: SpyreOptimizationGraph,
        hardware: Hardware,
        solver: SolverType,
        menus: Mapping[str, tuple[TileSpec, ...]],
    ) -> LoopProgram:
        # The canonical owner order of the LX-relayout sources.
        anchor_lx_relayout_ownership(lowering)
        # The program the solve prices: built once and passed on. Nothing edits
        # the graph between here and the solve (measured over 419 allocator runs
        # for loop queries A1). While the loop checks are on, ``check_current``
        # detects a change to the op list (an op's identity or order) or to the
        # loops each op runs in (an op re-wrapped in a new node, or moved into or
        # out of a body). A rewrite that reconstructs an op
        # (``redirect_computed_buffer_reads``) is a new op and is caught; a change
        # made in place to the same op object is not.
        # An op the program does not hold raises ``KeyError``.
        program = LoopProgram(lowering)
        with timing_recorder.stage("stage:Scratchpad:prepare_buffers"):
            if solver.placement is not None and config.lx_planner_relayout:
                logger.debug(
                    "LX relayout is not supported by %s; continuing without relayout",
                    solver.name,
                )
            Builder(hardware, solver).build(
                graph,
                lowering,
                program=program,
                # Validate the post-loop drain plans exactly once, here, before
                # the solve: the residency gate, the lifetime extension and the
                # push must all consume this same object. Re-deriving it after
                # the solve could disagree with what residency actually admitted.
                drain_plans=validated_drain_plans(
                    lowering,
                    division_is_fixed=not graph.divides_later,
                    program=program,
                ),
                menus=menus,
            )
        return program


class Decide(TimedStep[[SpyreOptimizationGraph, SolverType, LoopProgram], None]):
    """Decide every open choice of ``graph``: the greedy routine places every
    box, or the family solves what the pins left open."""

    def _run_impl(
        self,
        lowering: "GraphLowering",
        graph: SpyreOptimizationGraph,
        solver: SolverType,
        program: LoopProgram,
    ) -> None:
        if solver.placement is not None:
            solver.placement(graph, lowering, program)
        elif graph.under_constrained:
            assert solver.family is not None
            with timing_recorder.stage("stage:Scratchpad:build_solver"):
                engine = solver.family(graph)
            with timing_recorder.stage("stage:Scratchpad:solve"):
                solve(engine, lowering)


def solve(engine: Any, lowering: "GraphLowering") -> Any:
    """Run ``engine``, a family built over ``lowering``'s graph. Return its
    boxes."""
    result = engine.plan_layout_and_core_divisions()
    if config.dump_cost_expr_file and engine.cost_expr is not None:
        dump_solve(engine, result, lowering)
    return result


class Replan(TimedStep[[SpyreOptimizationGraph, SolverType, SolveError], SolverType]):
    """Get ``lowering`` ready to be planned again, after a solve that ended
    without a plan and without the proof that there is none (``error``). Return
    the solver type that plans it: the annealer, which chooses the work division
    the failed solve was left."""

    def _run_impl(
        self,
        lowering: "GraphLowering",
        graph: SpyreOptimizationGraph,
        solver: SolverType,
        error: SolveError,
    ) -> SolverType:
        logger.warning(
            "LX layout solve failed with layout_solver=%s (%s); planning with the "
            "simulated annealing solver instead",
            config.layout_solver,
            error,
        )
        # Tile what was left to the failed solve, as the generation would have;
        # the annealer divides what was left, and apply_plan anything it leaves.
        apply_pinned_tilings(graph, lowering, solve_failed=True)
        # Only the family changes. In particular the plan still switches context
        # where the failed solver's would have: the flag that asks for it also
        # lets residency skip the extern-kernel liveness guard, so dropping it
        # would leave LX buffers unprotected across FallbackKernel calls.
        return replace(solver, family=SAFamily, placement=None)


class ApplyPlan(TimedStep[[SpyreOptimizationGraph, SolverType], None]):
    """Write the decided ``graph`` to ``lowering``: tilings, divisions,
    relayouts, LX views and addresses, then the context switches."""

    def _run_impl(
        self,
        lowering: "GraphLowering",
        graph: SpyreOptimizationGraph,
        solver: SolverType,
    ) -> None:
        apply_plan(graph, lowering)
        with timing_recorder.stage("stage:Scratchpad:run_passes"):
            if solver.switches_context:
                LxContextSwitchingPass().apply_pass(lowering)


def _infeasible_message(error: InfeasiblePlan, lowering: "GraphLowering") -> str:
    """The message of a compile that fails because no plan can meet the
    constraints: the reason, and the ops whose user hints may be what made it so."""
    hinted = (
        []
        if config.ignore_work_division_hints
        else [
            op.get_name()
            for op in all_ops(lowering.operations)
            if isinstance(op, ComputedBuffer) and has_work_div_hint(op)
        ]
    )
    if hinted:
        cause = (
            "Ops with user work_div hints, which the card may not be able to meet "
            f"together: {', '.join(hinted)}."
        )
    else:
        cause = (
            "No op has a user work_div hint, so a decision a compiler pass pinned "
            "breaks a rule; this is a compiler bug."
        )
    return f"LX planning proved that no plan meets the constraints. {cause} {error}"
