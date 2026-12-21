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

An :class:`Optimizer` is a card and a solver type, and a run of it is a state
machine over one lowering. Each :class:`State` does its step on the lowering and
returns the state that follows, or None when the lowering is planned::

    Generate -> [TilingMenus] -> BuildOptions -> Decide -> ApplyPlan
        |                             ^             |
        v                             +-- Replan <--+  (solve without a plan)
    ElideReadCopies  (no solver)

The pass list (``passes.CustomPreSchedulingPasses``) is the same for every
configuration. What depends on it is the solver type
(:func:`~torch_spyre._inductor.optimizer.solver.solver_type.configured_solver`):
which decisions :class:`Generate` pins on the graph, and which it leaves to the
solve.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar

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
    optimization_graph,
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


def optimize(lowering: "GraphLowering") -> None:
    """Pre-scheduling pass: tile, divide and place ``lowering``'s ops, for the
    target card and with the solver config asks for."""
    Optimizer(target_hardware(), configured_solver()).run(lowering)


class Optimizer:
    """Plans a lowering for one card with one solver type (None: LX planning is
    off, so every decision is pinned and nothing is placed). It holds nothing
    of a run: the states do."""

    def __init__(self, hardware: Hardware, solver: SolverType | None) -> None:
        self.hardware = hardware
        self.solver = solver

    def run(self, lowering: "GraphLowering") -> None:
        """Tile, divide and place ``lowering``'s ops.

        Every buffer must have its final device layout (``FixedTiledLayout``).
        The optimization graph lives only as long as this call: it starts from
        the ops as they are now, not from what the layout passes noted on
        theirs, and nothing after it reads the graph.
        """
        drop_optimization_graph(lowering)
        try:
            self.run_from(Generate(lowering, self.hardware, self.solver))
        finally:
            drop_optimization_graph(lowering)

    def plan(self, lowering: "GraphLowering") -> None:
        """Plan ``lowering`` over the decisions already pinned on its
        optimization graph: a run without :class:`Generate`."""
        self.run_from(_after_generate(lowering, self.hardware, self.solver))

    @staticmethod
    def run_from(state: "State | None") -> None:
        """Run ``state`` and every state that follows it."""
        while state is not None:
            current = state
            try:
                with _step(current.lowering, current.step):
                    state = current.run()
            except SolveError as error:
                state = current.without_plan(error)


@contextmanager
def _step(lowering: "GraphLowering", name: str) -> Iterator[None]:
    """Time one step of the pass and leave the loop tree whole after it: the
    loops it lowered become nodes, and a broken tree is reported by step."""
    with timing_recorder.stage(f"stage:optimize:{name}"):
        yield
        build_pending_loop_nodes(lowering)
    check_loops(lowering, where=f"optimize:{name}")


@dataclass
class State(ABC):
    """One state of a run: the lowering, the card and the solver type it plans
    for, and what the states before it left for it."""

    lowering: "GraphLowering"
    hardware: Hardware
    solver: SolverType | None

    #: The step's name in ``stage:optimize:<step>`` and in the loop checks.
    step: ClassVar[str]

    @abstractmethod
    def run(self) -> "State | None":
        """Do this state's step on the lowering. Return the next state, or None
        when the lowering is planned."""

    def without_plan(self, error: SolveError) -> "State":
        """The state that follows a step that raised ``error``; it is raised
        again where nothing can follow."""
        raise error


@dataclass
class Generate(State):
    """Build the optimization graph, and pin on it every decision the solve
    does not take itself.

    Under CP-SAT the solve takes both the span-overflow tilings and the work
    divisions, the annealer the work divisions, and the greedy placement (or no
    LX planning) neither. The shard plan is pinned for all of them.
    """

    step = "generate"

    def run(self) -> State:
        lowering, solver = self.lowering, self.solver
        with _step(lowering, "build_optimization_graph"):
            build_optimization_graph(lowering)

        # A solve that cannot choose a tiling gets the planner's, on the lowering,
        # as each op's only one. Only ops in an indirect access are planned when the
        # span hints are off (span_overflow_groups), so that flag is not read here.
        if solver is None or not solver.plans_span_overflow:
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
            if solver is not None and solver.divides_work:
                divide_later(graph, [node for node in graph.nodes if node.divisible])
            else:
                pin_work_divisions(graph)

        # The graph outputs' layouts are final here. A forked precompile child
        # reports them to its parent before the solve (parallel_precompile).
        with _step(lowering, "report_output_layouts"):
            report_output_layouts(lowering)
        return _after_generate(lowering, self.hardware, solver)


def _after_generate(
    lowering: "GraphLowering", hardware: Hardware, solver: SolverType | None
) -> State:
    """The state that plans over a generated graph."""
    if solver is None:
        return ElideReadCopies(lowering, hardware, solver)
    if solver.plans_span_overflow:
        return TilingMenus(lowering, hardware, solver)
    return BuildOptions(lowering, hardware, solver)


@dataclass
class ElideReadCopies(State):
    """Without LX planning there is no plan to apply, and so no ``apply_plan``
    to remove the read copies: remove them here."""

    step = "elide_read_copies"

    def run(self) -> None:
        elide_proven_read_copies(self.lowering)


@dataclass
class _Planning(State):
    """A state of a plan with a solver, which :class:`Replan` takes over when
    the solve ends without a plan and without the proof that there is none."""

    solver: SolverType
    #: Name of each op whose span-overflow tiling is left to the solve -> the
    #: tilings the solve picks from.
    menus: Mapping[str, tuple[TileSpec, ...]] = field(default_factory=dict)
    #: Whether this is the plan made after a solve failed; it has no other.
    replanned: bool = False

    def without_plan(self, error: SolveError) -> State:
        if self.replanned:
            raise error
        if isinstance(error, InfeasiblePlan):
            raise InfeasiblePlan(_infeasible_message(error, self.lowering)) from error
        return Replan(self.lowering, self.hardware, self.solver, error)


@dataclass
class TilingMenus(_Planning):
    """Run the span-overflow planner for a solve that picks the tilings
    (``SolverType.plans_span_overflow``); otherwise :class:`Generate` ran it.

    A group the solve cannot take is tiled at once, with the planner's tilings,
    before the options are built. The ops of the other groups go on with their
    menus, and :class:`Replan` tiles those groups if the solve fails.
    """

    step = "tiling_menus"

    def run(self) -> State:
        with timing_recorder.stage(
            "stage:CoOptimizingAllocator:span_overflow_tilings"
        ) as event:
            tilings = span_overflow_tilings(self.lowering)
        event.meta["menu_ops"] = len(tilings.menus)
        event.meta["left_groups"] = len(tilings.left)
        event.meta["kept_groups"] = len(tilings.kept)
        apply_pinned_tilings(self.lowering)
        return BuildOptions(
            self.lowering, self.hardware, self.solver, menus=tilings.menus
        )


@dataclass
class BuildOptions(_Planning):
    """Build what the solver decides over (:class:`Builder`): the boxes with
    their divisions, tilings and residency, and the relayout copies.

    The lowering's ops are expected in topological order, as GraphLowering
    guarantees.
    """

    step = "build_options"

    def run(self) -> State:
        lowering, solver = self.lowering, self.solver
        if not self.replanned:
            # The canonical owner order of the LX-relayout sources.
            anchor_lx_relayout_ownership(lowering)
        # The state the solve prices: built once and passed on. Nothing edits the
        # graph between here and the solve (measured over 419 allocator runs for
        # loop queries A1). While the loop checks are on, ``check_current``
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
            graph = Builder(self.hardware, solver).build(
                lowering,
                program=program,
                # Validate the post-loop drain plans exactly once, here, before the
                # solve: the residency gate, the lifetime extension and the push
                # must all consume this same object. Re-deriving it after the solve
                # could disagree with what residency actually admitted.
                drain_plans=validated_drain_plans(
                    lowering,
                    division_is_fixed=not optimization_graph(lowering).divides_later,
                    program=program,
                ),
                menus=self.menus,
            )
        return Decide(
            lowering,
            self.hardware,
            solver,
            self.menus,
            self.replanned,
            graph=graph,
            program=program,
        )


@dataclass
class Decide(_Planning):
    """Decide every open choice of the graph: the greedy routine places every
    box, or the family solves what the pins left open."""

    graph: SpyreOptimizationGraph = field(kw_only=True)
    program: LoopProgram = field(kw_only=True)

    step = "decide"

    def run(self) -> State:
        if self.solver.placement is not None:
            self.solver.placement(self.graph, self.lowering, self.program)
        elif self.graph.under_constrained:
            assert self.solver.family is not None
            with timing_recorder.stage("stage:Scratchpad:build_solver"):
                engine = self.solver.family(self.graph)
            with timing_recorder.stage("stage:Scratchpad:solve"):
                self.solve(engine)
        return ApplyPlan(self.lowering, self.hardware, self.solver, graph=self.graph)

    def solve(self, engine: Any) -> Any:
        """Run ``engine``, a family built over the graph. Return its boxes."""
        result = engine.plan_layout_and_core_divisions()
        if config.dump_cost_expr_file and engine.cost_expr is not None:
            dump_solve(engine, result, self.lowering)
        return result


@dataclass
class Replan(State):
    """Plan again with the annealer, after a solve that ended without a plan and
    without the proof that there is none.

    Strong exception guarantee: a :class:`SolveError` comes from the solve, or
    from the span-overflow menu check before it
    (``DivisionCandidates.division_map``), before :class:`ApplyPlan` commits
    divisions, relayouts or addresses. So the annealer plans the graph from the
    start, choosing the work division the failed solve was left.
    """

    solver: SolverType
    error: SolveError

    step = "replan"

    def run(self) -> State:
        logger.warning(
            "LX layout solve failed with layout_solver=%s (%s); planning with the "
            "simulated annealing solver instead",
            config.layout_solver,
            self.error,
        )
        # Tile what was left to the failed solve, as the generation would have; the
        # annealer divides what was left, and apply_plan anything it leaves.
        apply_pinned_tilings(self.lowering, solve_failed=True)
        # Only the family changes. In particular the plan still switches context
        # where the failed solver's would have: the flag that asks for it also
        # lets residency skip the extern-kernel liveness guard, so dropping it
        # would leave LX buffers unprotected across FallbackKernel calls.
        return BuildOptions(
            self.lowering,
            self.hardware,
            replace(self.solver, family=SAFamily, placement=None),
            replanned=True,
        )


@dataclass
class ApplyPlan(State):
    """Write what was decided -- tilings, divisions, relayouts, LX views and
    addresses -- into the lowering (:func:`apply_plan`), then save and restore
    LX around opaque device calls where the solver type asks for it."""

    solver: SolverType
    graph: SpyreOptimizationGraph

    step = "apply_plan"

    def run(self) -> None:
        apply_plan(self.graph, self.lowering)
        with timing_recorder.stage("stage:Scratchpad:run_passes"):
            if self.solver.switches_context:
                LxContextSwitchingPass().apply_pass(self.lowering)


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
