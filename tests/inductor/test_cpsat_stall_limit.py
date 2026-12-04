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

"""``cpsat_stall_limit_seconds``: stop a CP-SAT solve that stops improving (no device)."""

import itertools
import threading
import time

import pytest

from torch_spyre._inductor import config

cp_model = pytest.importorskip("ortools.sat.python.cp_model")

from torch_spyre._inductor.scratchpad import ilp_solver_ortools  # noqa: E402
from torch_spyre._inductor.scratchpad.ilp_solver_ortools import (  # noqa: E402
    CpSatLayoutSolver,
    _solve_until_stall,
)
from torch_spyre._inductor.scratchpad.plan_solver import LifetimeBoundBuffer  # noqa: E402

_STALL_S = 0.2


def _golomb_ruler(marks: int):
    """Shortest ruler whose pairwise mark distances all differ. CP-SAT finds good
    rulers within a second but takes minutes to prove one shortest."""
    model = cp_model.CpModel()
    span = marks * marks
    x = [model.new_int_var(0, span, f"x{i}") for i in range(marks)]
    model.add(x[0] == 0)
    for a, b in itertools.pairwise(x):
        model.add(a < b)
    model.add_all_different([b - a for a, b in itertools.combinations(x, 2)])
    model.minimize(x[-1])
    return model, x


class _ScriptedSolver:
    """Stands in for ``CpSolver``: reports a solution after ``first_after`` seconds,
    then waits up to ``wait`` seconds for a stop before returning ``status``."""

    def __init__(self, first_after: float, wait: float, status) -> None:
        self.first_after, self.wait, self.status = first_after, wait, status
        self.solution_at = None
        self.stops: list[float] = []

    def Solve(self, model, callback):
        time.sleep(self.first_after)
        self.stops_before_the_solution = list(self.stops)
        self.solution_at = time.monotonic()
        callback.on_solution_callback()
        deadline = self.solution_at + self.wait
        while not self.stops and time.monotonic() < deadline:
            time.sleep(0.005)
        return self.status

    def StopSearch(self) -> None:
        self.stops.append(time.monotonic())


def test_a_stalled_search_returns_its_best_plan_before_the_time_limit():
    model, x = _golomb_ruler(11)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 60.0
    solver.parameters.num_search_workers = 8
    started = time.monotonic()
    status, stalled = _solve_until_stall(solver, model, 1.0)
    elapsed = time.monotonic() - started
    assert (cp_model.CpSolver.StatusName(solver, status), stalled) == ("FEASIBLE", True)
    assert 1.0 <= elapsed < 30.0
    marks = [solver.Value(v) for v in x]
    distances = [b - a for a, b in itertools.combinations(marks, 2)]
    assert len(set(distances)) == len(distances)


def test_the_stall_clock_starts_at_the_first_solution():
    solver = _ScriptedSolver(
        first_after=3 * _STALL_S, wait=20 * _STALL_S, status=cp_model.FEASIBLE
    )
    status, stalled = _solve_until_stall(solver, None, _STALL_S)
    assert (status, stalled) == (cp_model.FEASIBLE, True)
    assert solver.stops_before_the_solution == []
    assert len(solver.stops) == 1
    assert solver.stops[0] - solver.solution_at >= _STALL_S


def test_a_search_that_ends_first_is_not_stopped():
    solver = _ScriptedSolver(first_after=0, wait=0, status=cp_model.OPTIMAL)
    assert _solve_until_stall(solver, None, 10.0) == (cp_model.OPTIMAL, False)
    assert solver.stops == []
    assert not any(t.name == "cpsat-stall-watchdog" for t in threading.enumerate())


def test_a_stop_that_races_the_proof_is_not_reported_as_a_stall():
    """The stop fired, but the search proved its plan anyway: not a stalled plan."""
    solver = _ScriptedSolver(first_after=0, wait=20 * _STALL_S, status=cp_model.OPTIMAL)
    assert _solve_until_stall(solver, None, _STALL_S) == (cp_model.OPTIMAL, False)
    assert len(solver.stops) == 1


def _three_buffers():
    return [LifetimeBoundBuffer(f"b{i}", 3, [0, 1]) for i in range(3)]


@pytest.mark.parametrize("stall_limit", [0.0, 5.0])
def test_the_planner_solves_through_the_watchdog_only_when_set(
    monkeypatch, stall_limit
):
    calls = []
    original = ilp_solver_ortools._solve_until_stall

    def spy(solver, model, seconds):
        calls.append(seconds)
        return original(solver, model, seconds)

    monkeypatch.setattr(ilp_solver_ortools, "_solve_until_stall", spy)
    with config.patch(cpsat_stall_limit_seconds=stall_limit):
        solver = CpSatLayoutSolver(_three_buffers(), 10, 1)
        placed = solver.plan_layout()
    assert sorted(b.address for b in placed) == [0, 3, 6]
    assert calls == ([stall_limit] if stall_limit else [])
    stats = solver.last_solve_stats
    assert stats["stall_limit_s"] == (stall_limit or None)
    assert stats["stopped_on_stall"] is False  # three buffers solve to OPTIMAL at once


def test_the_stall_limit_is_part_of_the_inductor_cache_key():
    """It changes the plan a compile caches, as the time limit does."""

    def key():
        return config.save_config_portable(
            ignore_private_configs=False, readonly_values=True
        )

    base = key()
    with config.patch(cpsat_stall_limit_seconds=config.cpsat_stall_limit_seconds + 5):
        assert key() != base
