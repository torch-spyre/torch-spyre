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

"""The LX planning substage timers: which functions ``_timed`` wraps, and what it
does.

A function that upstream renames or drops silently loses its metric from the
nightly sweep, with nothing raised and no test failing. So the table below lists,
for **every** stage the sweeps hold, the function that records it, and a rename
fails here, on the change that made it, rather than show up as a flat line on a
chart three weeks later -- which is what happened when ``pre_passes`` and
``post_passes`` became ``run_passes``: twelve nights of sweeps hold the old names
and nothing said so.

It sits here rather than under ``tests/inductor`` deliberately: that directory's
``conftest.py`` poisons device HBM in a session-scoped autouse fixture, which
makes every test in it need a device. Nothing here does -- the decorator is plain
Python and the solver is driven with mocks -- so it keeps company with
``test_frontend_timing_summarize.py`` instead.

Strict rather than tolerant, and deliberately not keyed to the subset the nightly
report charts: that list lives in ``tools/frontend_timing/nightly``, which is not
in this repository, so a copy of it here would drift with nothing to catch it.
"""

import unittest
from unittest import mock

from torch_spyre._inductor import config
from torch_spyre._inductor.timing_recorder import RECORDER
from torch_spyre._inductor.scratchpad import allocator

# Stage suffix -> the function that records it. Keep a suffix when its function is
# renamed, so the metric stays comparable with the nights already recorded under it.
TIMED_FUNCTIONS = {
    "run_passes": "_run_passes",
    "prepare_buffers": "_prepare_buffers",
    "solve": "_solve",
    "finalize_relayout": "_finalize_lx_relayout_allocation",
    "post_solve": "_post_solve",
    "spill_reasons": "_get_spill_reasons",
    "push_allocation": "_push_allocation",
    "log_pinning": "_log_lx_pinning",
}


def regions(events):
    return [event.name for event in events]


class TestStageCoverage(unittest.TestCase):
    """What ``_timed`` wrapped in ``allocator`` as it stands."""

    def test_every_stage_is_recorded_by_a_function_that_is_timed(self):
        for suffix, name in sorted(TIMED_FUNCTIONS.items()):
            with self.subTest(suffix=suffix):
                self.check_stage(suffix, name)

    def check_stage(self, suffix, name):
        function = getattr(allocator, name, None)
        self.assertIsNotNone(
            function,
            f"allocator has no {name!r}, so stage:Scratchpad:{suffix} is recorded "
            f"nowhere. If it was renamed, update TIMED_FUNCTIONS and keep "
            f"{suffix!r} as the suffix. If it is gone for good, delete the entry "
            f"in the same change.",
        )
        self.assertEqual(
            getattr(function, "_stage", None), f"stage:Scratchpad:{suffix}"
        )

    def test_no_function_is_timed_without_being_listed(self):
        timed = {
            name
            for name, value in vars(allocator).items()
            if getattr(value, "_stage", None)
        }
        self.assertEqual(timed, set(TIMED_FUNCTIONS.values()))


class TestTimed(unittest.TestCase):
    """The decorator's own contract, on functions built for the test."""

    def setUp(self):
        super().setUp()
        RECORDER._reset()
        self.addCleanup(RECORDER._reset)

    def test_a_timed_function_records_its_region_and_returns_its_value(self):
        @allocator._timed("solve")
        def solve(value):
            return value * 2

        with config.patch({"timing": True}):
            self.assertEqual(solve(21), 42)
        self.assertEqual(regions(RECORDER.events), ["stage:Scratchpad:solve"])

    def test_a_timed_function_keeps_its_name(self):
        @allocator._timed("solve")
        def solve():
            """Docs."""

        self.assertEqual((solve.__name__, solve.__doc__), ("solve", "Docs."))

    def test_each_call_records_one_region(self):
        @allocator._timed("run_passes")
        def run_passes(graph):
            return f"ran {graph}"

        with config.patch({"timing": True}):
            self.assertEqual(run_passes("g"), "ran g")
            self.assertEqual(run_passes("h"), "ran h")
        self.assertEqual(regions(RECORDER.events), ["stage:Scratchpad:run_passes"] * 2)

    def test_nothing_is_recorded_when_timing_is_off(self):
        @allocator._timed("solve")
        def solve():
            return "value"

        with config.patch({"timing": False}):
            self.assertEqual(solve(), "value")
        self.assertEqual(RECORDER.events, ())


class TestCpSatSolveStage(unittest.TestCase):
    """The solver's own region, which carries the model size the sweep tracks."""

    def setUp(self):
        super().setUp()
        RECORDER._reset()
        self.addCleanup(RECORDER._reset)

    def test_the_solve_region_carries_the_model_size_and_the_status(self):
        from torch_spyre._inductor.scratchpad.sog import ortools_family as ilp

        solver_cls = ilp.OrToolsFamily
        proto = mock.Mock(variables=[0] * 1200, constraints=[0] * 900)
        # `facts` has to be a real sequence: a bare Mock attribute has no len().
        model = mock.Mock(model=mock.Mock(proto=proto), facts=[object()] * 48)
        solver = mock.Mock()
        solver.Solve.return_value = "OPTIMAL_SENTINEL"
        solver.StatusName.return_value = "OPTIMAL"
        solver.WallTime.return_value = 1.2345
        this = mock.Mock(spec=solver_cls)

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
        from torch_spyre._inductor.scratchpad.sog import ortools_family as ilp

        solver_cls = ilp.OrToolsFamily
        model = mock.Mock(
            model=mock.Mock(proto=mock.Mock(variables=[0] * 3, constraints=[0] * 4)),
            facts=[],
        )
        solver = mock.Mock()
        solver.StatusName.return_value = "FEASIBLE"
        solver.WallTime.return_value = 0.5
        this = mock.Mock(spec=solver_cls)

        with config.patch({"timing": True}):
            solver_cls._solve_and_record(this, solver, model)

        meta = {e.name: e for e in RECORDER.events}["stage:Scratchpad:cpsat_solve"].meta
        self.assertIs(meta["objective"], False)
        self.assertEqual(meta["variables"], 3)
        # A measured zero, not a gap -- the summarizer keeps it.
        self.assertEqual(meta["buffers"], 0)


if __name__ == "__main__":
    unittest.main()
