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

"""The allocator's substage timers: the regions ``plan_allocation`` records.

The per-pass timer sees the whole LX planning pass as one region, a significant
fraction of frontend compile with nothing to say which part. ``plan_allocation``
therefore wraps each of its steps in ``timing_recorder.stage("stage:Scratchpad:...")``.
The nightly sweeps hold those names, so they are asserted here, in order: a rename
or a dropped region fails on the change that made it rather than showing up as a
flat line on a chart three weeks later (which is what happened when ``pre_passes``
and ``post_passes`` became ``run_passes``).

It sits here rather than under ``tests/inductor`` deliberately: that directory's
``conftest.py`` poisons device HBM in a session-scoped autouse fixture, which makes
every test in it need a device. Nothing here does: every step is replaced.
"""

import unittest
from unittest import mock

from torch.testing._internal.common_utils import TestCase, run_tests

from torch_spyre._inductor import config
from torch_spyre._inductor.timing_recorder import RECORDER
from torch_spyre._inductor.scratchpad import allocator as allocator_module
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.solve_facts import SolveFacts
from torch_spyre._inductor.scratchpad.allocator import AllocatorSettings


def regions(events):
    return [event.name for event in events]


# The regions of one plan, in the order they are entered. ``run_passes`` is entered
# before and after the solve.
EXPECTED_REGIONS = [
    "stage:Scratchpad:run_passes",
    "stage:Scratchpad:build_graph",
    "stage:Scratchpad:prepare_buffers",
    "stage:Scratchpad:build_solver",
    "stage:Scratchpad:solve",
    "stage:Scratchpad:finalize_relayout",
    "stage:Scratchpad:post_solve",
    "stage:Scratchpad:push_allocation",
    "stage:Scratchpad:spill_reasons",
    "stage:Scratchpad:log_pinning",
    "stage:Scratchpad:run_passes",
]


class TestPlanAllocationRegions(unittest.TestCase):
    # Not the torch TestCase: its setUp seeds the Spyre device, and nothing here
    # needs the card.
    def setUp(self):
        RECORDER._reset()
        self.addCleanup(RECORDER._reset)

    def _plan(self, timing=True):
        from types import SimpleNamespace

        from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
        from torch_spyre._inductor.optimizer.sa_family import SAFamily
        from torch_spyre._inductor.optimizer.solver_inputs import CarryOwnership

        settings = AllocatorSettings(SAFamily, size=1024)
        module = allocator_module

        def build_graph(graph, settings, **kwargs):
            # The one region ``plan_allocation`` does not open itself.
            with module.timing_recorder.stage("stage:Scratchpad:build_graph"):
                pass
            return SpyreOptimizationGraph(solve=SolveFacts()), SPYRE_V1

        with (
            mock.patch.object(module, "LoopProgram"),
            mock.patch.object(module, "build_optimization_graph", build_graph),
            mock.patch.object(
                module, "prepare_buffers", return_value=([], CarryOwnership())
            ),
            mock.patch.object(module, "build_solver"),
            mock.patch.object(module, "solve_allocation", return_value=[]),
            mock.patch.object(module, "finalize_lx_relayouts", return_value=[]),
            mock.patch.object(module, "post_solve"),
            mock.patch.object(module, "apply_allocation"),
            mock.patch.object(module, "spill_reasons", return_value={}),
            mock.patch.object(module, "log_solver_decisions"),
            mock.patch.object(module, "warn_spilled_carries"),
            mock.patch.object(module, "log_lx_pinning"),
            config.patch({"timing": timing}),
        ):
            module.plan_allocation(SimpleNamespace(operations=[]), settings)

    def test_one_plan_records_every_region_in_order(self):
        self._plan()
        self.assertEqual(regions(RECORDER.events), EXPECTED_REGIONS)

    def test_no_region_is_recorded_when_timing_is_off(self):
        self._plan(timing=False)
        self.assertEqual(regions(RECORDER.events), [])


class TestCpSatSolveStage(TestCase):
    """The solver's own region, which carries the model size the sweep tracks."""

    def setUp(self):
        super().setUp()
        RECORDER._reset()
        self.addCleanup(RECORDER._reset)

    def test_the_solve_region_carries_the_model_size_and_the_status(self):
        from torch_spyre._inductor.optimizer import ortools_family as ilp

        solver_cls = ilp.OrToolsFamily
        proto = mock.Mock(variables=[0] * 1200, constraints=[0] * 900)
        model = mock.Mock(proto=proto)
        solver = mock.Mock()
        solver.Solve.return_value = "OPTIMAL_SENTINEL"
        solver.StatusName.return_value = "OPTIMAL"
        solver.WallTime.return_value = 1.2345
        # A real solver's default: no time limit.
        solver.parameters.max_time_in_seconds = float("inf")
        # `buffers` has to be a real sequence: the solver sets it to
        # list(buffers), and a bare Mock attribute has no len().
        this = mock.Mock(spec=solver_cls)
        this._buffer_count = 48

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
        from torch_spyre._inductor.optimizer import ortools_family as ilp

        solver_cls = ilp.OrToolsFamily
        model = mock.Mock(proto=mock.Mock(variables=[0] * 3, constraints=[0] * 4))
        solver = mock.Mock()
        solver.StatusName.return_value = "FEASIBLE"
        solver.WallTime.return_value = 0.5
        solver.parameters.max_time_in_seconds = float("inf")
        this = mock.Mock(spec=solver_cls)
        this._buffer_count = 0

        with config.patch({"timing": True}):
            solver_cls._solve_and_record(this, solver, model)

        meta = {e.name: e for e in RECORDER.events}["stage:Scratchpad:cpsat_solve"].meta
        self.assertIs(meta["objective"], False)
        self.assertEqual(meta["variables"], 3)
        # A measured zero, not a gap -- the summarizer keeps it.
        self.assertEqual(meta["buffers"], 0)


if __name__ == "__main__":
    run_tests()
