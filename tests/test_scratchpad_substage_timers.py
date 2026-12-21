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

"""The LX planner's substage timers: the regions each state of a plan records.

A run of the optimizer (``torch_spyre/_inductor/optimizer/optimizer.py``) runs
its steps in order. Each is a function, which ``timed_block`` times as
``stage:optimize:<name of the function>``, and some time a part of their own work
inside that as ``stage:Scratchpad:<part>``. The nightly sweep keeps one series per
region name, so a region that is renamed or dropped is a metric that disappears with
nothing raised.

So the tests below run the real optimizer, with the work of its steps mocked, and
compare **every** region it records, by name, order and enclosing region. A rename
should fail here, on the change that made it, rather than show up as a flat line on
a chart three weeks later -- which is what happened when ``pre_passes`` and
``post_passes`` became ``run_passes``: twelve nights of sweeps hold the old names and
nothing said so.

It sits here rather than under ``tests/inductor`` deliberately: that directory's
``conftest.py`` poisons device HBM in a session-scoped autouse fixture, which
makes every test in it need a device. Nothing here does -- the steps and the
solvers are driven with mocks -- so it keeps company with
``test_frontend_timing_summarize.py`` instead.

The expected names are written out here, and deliberately not keyed to the subset the
nightly report charts: that list lives in ``tools/frontend_timing/nightly``, which is
not in this repository, so a copy of it here would drift with nothing to catch it.
"""

import contextlib
from types import SimpleNamespace
from unittest import mock

from torch.testing._internal.common_utils import TestCase, run_tests

from torch_spyre._inductor import config
from torch_spyre._inductor.optimizer import optimizer as optimizer_module
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.solver.errors import SolveError
from torch_spyre._inductor.optimizer.solver.solver_type import SolverType
from torch_spyre._inductor.scratchpad.coarse_tiling import SpanOverflowTilings
from torch_spyre._inductor.timing_recorder import RECORDER


def regions(events):
    return [event.name for event in events]


def nested(events):
    """Each region's name after the names of the regions that enclose it."""
    paths = {}
    for event in events:
        outer = paths.get(event.parent_ordinal, ())
        paths[event.ordinal] = (*outer, event.name)
    return list(paths.values())


def step(name, *inner):
    """The regions of the step ``name``, as ``nested`` lists them:
    its own, then the ``inner`` ones it records."""
    outer = f"stage:optimize:{name}"
    return [(outer,), *((outer, region) for region in inner)]


def generate(*, tiles):
    """The regions of ``generate``; ``tiles`` where it pins the planner's tilings
    itself, because the solve does not pick them."""
    return step(
        "generate",
        "stage:optimize:build_optimization_graph",
        *(["stage:optimize:tile_span_overflow"] if tiles else []),
        "stage:optimize:plan_sharded_hbm",
        "stage:optimize:divide_work",
        "stage:optimize:report_output_layouts",
    )


TILING_MENUS = step("tiling_menus", "stage:CoOptimizingAllocator:span_overflow_tilings")
BUILD_OPTIONS = step("build_options", "stage:Scratchpad:prepare_buffers")
DECIDE = step("decide", "stage:Scratchpad:build_solver", "stage:Scratchpad:solve")
APPLY_PLAN = step("apply_plan", "stage:Scratchpad:run_passes")

# The work of the steps, which these tests replace.
_WORK = (
    "Builder",
    "LoopProgram",
    "LxContextSwitchingPass",
    "anchor_lx_relayout_ownership",
    "apply_pinned_tilings",
    "apply_plan",
    "build_optimization_graph",
    "divide_later",
    "elide_proven_read_copies",
    "pin_work_divisions",
    "plan_sharded_hbm",
    "report_output_layouts",
    "span_overflow_groups",
    "validated_drain_plans",
)


def family(*, generates_divisions=False, error=None):
    """A stand-in solver family, whose solve raises ``error`` if there is one."""
    stand_in = mock.Mock()
    stand_in.generates_divisions.return_value = generates_divisions
    engine = stand_in.return_value
    engine.cost_expr = None
    engine.plan_layout_and_core_divisions.side_effect = error
    return stand_in


class TestStepRegions(TestCase):
    """The regions of a whole run, for each kind of solver."""

    def setUp(self):
        super().setUp()
        RECORDER._reset()
        self.addCleanup(RECORDER._reset)

    def run_optimizer(self, solver, *, annealer=None, timing=True):
        """Run the optimizer with ``solver``. ``annealer`` is the family that
        plans after a failed solve. Return the mocked work, by name."""
        # Some are steps, and a step is timed under its name.
        work = {name: mock.MagicMock(__name__=name) for name in _WORK}
        # The built graph leaves something for a family to solve.
        work["build_optimization_graph"].return_value.under_constrained = True
        tilings = SpanOverflowTilings(
            {"buf0": (), "buf1": ()}, left=[["buf0", "buf1"]], kept=[["buf2"]]
        )
        with (
            config.patch(
                {
                    "timing": timing,
                    "ignore_span_overflow_hints": False,
                    "dump_cost_expr_file": "",
                }
            ),
            mock.patch.multiple(
                optimizer_module,
                span_overflow_tilings=lambda graph, lowering: tilings,
                SAFamily=annealer or optimizer_module.SAFamily,
                **work,
            ),
        ):
            lowering = SimpleNamespace(operations=[])
            optimizer_module.optimize_for(lowering, SPYRE_V1, solver)
        return work

    def test_a_solve_that_picks_the_tilings(self):
        solver = SolverType(family=family(), divides_work=True)
        self.run_optimizer(solver)
        self.assertEqual(
            nested(RECORDER.events),
            [
                *generate(tiles=False),
                *TILING_MENUS,
                *BUILD_OPTIONS,
                *DECIDE,
                *APPLY_PLAN,
            ],
        )
        meta = {e.name: e for e in RECORDER.events}[
            "stage:CoOptimizingAllocator:span_overflow_tilings"
        ].meta
        self.assertEqual(meta, {"menu_ops": 2, "left_groups": 1, "kept_groups": 1})

    def test_a_solve_that_generates_the_divisions(self):
        solver = SolverType(family=family(generates_divisions=True), divides_work=True)
        self.run_optimizer(solver)
        self.assertEqual(
            nested(RECORDER.events),
            [*generate(tiles=True), *BUILD_OPTIONS, *DECIDE, *APPLY_PLAN],
        )

    def test_a_greedy_placement_builds_and_solves_nothing(self):
        placed = []

        def place(graph, lowering, program):
            placed.append(graph)

        self.run_optimizer(SolverType(placement=place))
        self.assertEqual(len(placed), 1)
        self.assertEqual(
            nested(RECORDER.events),
            [*generate(tiles=True), *BUILD_OPTIONS, *step("decide"), *APPLY_PLAN],
        )

    def test_without_lx_planning_only_the_read_copies_are_elided(self):
        work = self.run_optimizer(None)
        work["elide_proven_read_copies"].assert_called_once()
        self.assertEqual(
            nested(RECORDER.events),
            [*generate(tiles=True), *step("elide_read_copies")],
        )

    def test_a_failed_solve_records_the_replan_and_its_plan(self):
        """The failed solve's regions stay in the record, marked with the error,
        and the annealer's plan records the same regions again."""
        failing = family(error=SolveError("failed by the test"))
        annealer = family(generates_divisions=True)
        self.run_optimizer(
            SolverType(family=failing, divides_work=True), annealer=annealer
        )
        annealer.return_value.plan_layout_and_core_divisions.assert_called_once()
        self.assertEqual(
            nested(RECORDER.events),
            [
                *generate(tiles=False),
                *TILING_MENUS,
                *BUILD_OPTIONS,
                *DECIDE,
                *step("replan"),
                *BUILD_OPTIONS,
                *DECIDE,
                *APPLY_PLAN,
            ],
        )
        failed = [(e.name, e.error) for e in RECORDER.events if e.error is not None]
        error = "SolveError: failed by the test"
        self.assertEqual(
            failed,
            [("stage:optimize:decide", error), ("stage:Scratchpad:solve", error)],
        )

    def test_context_switching_runs_inside_the_run_passes_region(self):
        """``run_passes`` is recorded whether or not there is a pass to run."""
        for switches in (False, True):
            with self.subTest(switches=switches):
                RECORDER._reset()
                solver = SolverType(
                    family=family(), divides_work=True, switches_context=switches
                )
                work = self.run_optimizer(solver)
                apply_pass = work["LxContextSwitchingPass"].return_value.apply_pass
                self.assertEqual(apply_pass.call_count, int(switches))
                self.assertEqual(nested(RECORDER.events)[-2:], APPLY_PLAN)

    def test_nothing_is_recorded_when_timing_is_off(self):
        solver = SolverType(family=family(), divides_work=True)
        work = self.run_optimizer(solver, timing=False)
        work["apply_plan"].assert_called_once()
        self.assertEqual(RECORDER.events, ())


class TestCpSatSolveStage(TestCase):
    """The solver's own region, which carries the model size the sweep tracks."""

    def setUp(self):
        super().setUp()
        RECORDER._reset()
        self.addCleanup(RECORDER._reset)

    def test_the_solve_region_carries_the_model_size_and_the_status(self):
        from torch_spyre._inductor.optimizer.solver import ilp_solver_ortools as ilp

        solver_cls = ilp.OrToolsFamily
        proto = mock.Mock(variables=[0] * 1200, constraints=[0] * 900)
        model = mock.Mock(proto=proto)
        solver = mock.Mock()
        solver.Solve.return_value = "OPTIMAL_SENTINEL"
        solver.StatusName.return_value = "OPTIMAL"
        solver.WallTime.return_value = 1.2345
        # A real solver's default: no time limit.
        solver.parameters.max_time_in_seconds = float("inf")
        # `buffers` has to be a real sequence: OrToolsFamily.__init__ sets it
        # to list(buffers), and a bare Mock attribute has no len().
        this = mock.Mock(spec=solver_cls)
        this.buffers = [object()] * 48

        with config.patch({"timing": True}):
            solver_cls._solve_and_record(this, solver, model, objective=True)

        events = {event.name: event for event in RECORDER.events}
        self.assertIn("stage:Scratchpad:cpsat_solve", events)
        meta = events["stage:Scratchpad:cpsat_solve"].meta
        self.assertEqual(meta["buffers"], 48)
        self.assertEqual(meta["variables"], 1200)
        self.assertEqual(meta["constraints"], 900)
        self.assertEqual(meta["status"], "OPTIMAL")
        self.assertEqual(meta["solver_wall_s"], 1.234)
        # ``objective`` is the bool the parameter declares, and the summarizer
        # drops booleans, so it stays provenance in the raw record rather than
        # becoming a counter series. Asserted as a bool to keep this test from
        # claiming a contract the callers cannot produce: they pass True or
        # nothing.
        self.assertIs(meta["objective"], True)

    def test_the_solve_region_defaults_the_objective_flag_to_false(self):
        from torch_spyre._inductor.optimizer.solver import ilp_solver_ortools as ilp

        solver_cls = ilp.OrToolsFamily
        model = mock.Mock(proto=mock.Mock(variables=[0] * 3, constraints=[0] * 4))
        solver = mock.Mock()
        solver.StatusName.return_value = "FEASIBLE"
        solver.WallTime.return_value = 0.5
        solver.parameters.max_time_in_seconds = float("inf")
        this = mock.Mock(spec=solver_cls)
        this.buffers = []

        with config.patch({"timing": True}):
            solver_cls._solve_and_record(this, solver, model)

        meta = {e.name: e for e in RECORDER.events}["stage:Scratchpad:cpsat_solve"].meta
        self.assertIs(meta["objective"], False)
        self.assertEqual(meta["variables"], 3)
        # A measured zero, not a gap -- the summarizer keeps it.
        self.assertEqual(meta["buffers"], 0)


class TestApplyPlanStages(TestCase):
    """``apply_plan`` times its own steps. The nightly sweep keeps one series per
    region name, so the names are fixed."""

    def setUp(self):
        super().setUp()
        RECORDER._reset()
        self.addCleanup(RECORDER._reset)

    def test_each_step_records_its_region_in_order(self):
        from torch_spyre._inductor.optimizer import apply_plan as apply_plan_module

        steps = (
            "fired_relayout_plans",
            "apply_chosen_tilings",
            "check_priced_footprints",
            "commit_divisions",
            "decide_left_divisions",
            "check_completed_reduction_plans",
            "commit_lx_views",
            "_stage_collective_outputs",
            "log_solver_decisions",
            "_warn_spilled_carries",
            "_push_allocation",
            "_log_lx_pinning",
            "elide_proven_read_copies",
        )
        with contextlib.ExitStack() as stack:
            stack.enter_context(config.patch({"timing": True}))
            for step in steps:
                stack.enter_context(mock.patch.object(apply_plan_module, step))
            stack.enter_context(
                mock.patch.object(apply_plan_module, "_spill_reasons", return_value={})
            )
            # A solve that chose the divisions, so the post-solve region runs
            # every step.
            stack.enter_context(
                mock.patch.object(
                    apply_plan_module, "_chose_divisions", return_value=True
                )
            )
            apply_plan_module.apply_plan(mock.Mock(), mock.Mock())
        self.assertEqual(
            regions(RECORDER.events),
            [
                "stage:Scratchpad:finalize_relayout",
                "stage:Scratchpad:post_solve",
                "stage:Scratchpad:spill_reasons",
                "stage:Scratchpad:push_allocation",
                "stage:Scratchpad:log_pinning",
                "stage:Scratchpad:elide_read_copies",
            ],
        )


if __name__ == "__main__":
    run_tests()
