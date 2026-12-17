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

"""The OR-Tools solver's model, built and solved in two steps. No device: each test
plans two hand-made buffers."""

import importlib.util

import pytest

from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
)

needs_ortools = pytest.mark.skipif(
    importlib.util.find_spec("ortools") is None,
    reason="a solve needs ortools, which is not installed on s390x or ppc64le",
)


def _buffers() -> list[CoreDivisionBuffer]:
    return [
        CoreDivisionBuffer(
            "a",
            128,
            [0, 1],
            core_divisions=[
                CoreDivisionAndTiling(splits={"x": 1}),
                CoreDivisionAndTiling(splits={"x": 4}),
            ],
        ),
        CoreDivisionBuffer("b", 128, [1, 3], core_divisions=[CoreDivisionAndTiling()]),
    ]


def _settings():
    from torch_spyre._inductor.optimizer.family import SolveSettings

    return SolveSettings(workers=1)


def _solver(buffers):
    from torch_spyre._inductor.optimizer.ortools_family import CpSatLayoutSolver

    return CpSatLayoutSolver(buffers, 1 << 20, alignment=1)


@needs_ortools
def test_encode_builds_the_model_without_solving():
    buffers = _buffers()
    solver = _solver(buffers)
    enc = solver.encode(None)
    assert list(enc.tensors) == ["a", "b"]
    assert not enc.priced and enc.cut_traffic is None
    assert enc.model.proto.constraints  # the placement and division posts
    assert solver.last_solve_stats == {}  # nothing was solved
    assert all(b.address is None for b in buffers)  # nothing was written back


@needs_ortools
def test_solve_reads_the_plan_off_the_model_encode_built():
    solver = _solver(_buffers())
    solved = solver.solve(solver.encode(None), _settings())
    assert set(solved) == {"a", "b"}
    assert solver.last_solve_stats["status"] in ("OPTIMAL", "FEASIBLE")
    assert solver.last_solve_stats["objective_used"] is False


@needs_ortools
def test_a_cost_expression_the_tables_lower_is_the_model_objective():
    buffers = _buffers()
    cost = 32_000 / buffers[0].sym_cores + 4000 * (1 - buffers[1].sym_is_lx)
    solver = _solver(buffers)
    enc = solver.encode(cost)
    assert enc.priced and enc.model.has_objective()
    solver.solve(enc, _settings())
    assert solver.last_solve_stats["objective_used"] is True


@needs_ortools
def test_the_settings_reach_the_solver_parameters():
    from unittest import mock

    from ortools.sat.python import cp_model

    from torch_spyre._inductor.optimizer.family import SolveSettings

    seen = []
    original = cp_model.CpSolver.solve

    def spy(solver, model, *args, **kwargs):
        seen.append(
            (
                solver.parameters.max_time_in_seconds,
                solver.parameters.num_search_workers,
            )
        )
        return original(solver, model, *args, **kwargs)

    for settings, expected in (
        (SolveSettings(time_limit_seconds=7, workers=3), (7.0, 3)),
        (SolveSettings(time_limit_seconds=7, workers=3, deterministic=True), (7.0, 1)),
    ):
        seen.clear()
        solver = _solver(_buffers())
        enc = solver.encode(None)
        with mock.patch.object(cp_model.CpSolver, "solve", spy):
            solver.solve(enc, settings)
        assert set(seen) == {expected}


@needs_ortools
def test_encode_records_the_rule_each_constraint_came_from():
    enc = _solver(_buffers()).encode(None)
    model = enc.model
    model.untag()
    rules = {entry.rule for entry in model.provenance}
    assert {"split_in_domain", "lx_fit", "lx_no_overlap"} <= rules
    # The spans never overlap, and each lies inside the model's constraints.
    ends = [entry.first + entry.count for entry in model.provenance]
    firsts = [entry.first for entry in model.provenance]
    assert all(a <= b for a, b in zip(ends, firsts[1:]))
    assert ends[-1] <= len(model.proto.constraints)


@needs_ortools
def test_a_rule_that_cuts_a_table_records_what_it_left():
    a, b = _buffers()
    b.parents = ["a"]
    b.cd_parent_matches = {"a": [(1, 0)]}
    enc = _solver([a, b]).encode(None)
    (cut,) = [p for p in enc.model.pruned if p.subject == "a->b"]
    # a has two divisions and b one: one of the two pairs was kept.
    assert (cut.rule, cut.table, cut.kept, cut.of) == (
        "residency",
        "division pairs",
        1,
        2,
    )


def test_the_rules_behind_a_model_are_counted_and_the_rest_is_unattributed():
    from torch_spyre._inductor.optimizer.family import (
        Provenance,
        Pruned,
        constraints_by_rule,
        describe,
    )

    provenance = [Provenance("a", "residency", 0, 3), Provenance("b", "lx_fit", 3, 2)]
    assert constraints_by_rule(provenance, 7) == {
        "residency": 3,
        "lx_fit": 2,
        "unattributed": 2,
    }
    text = describe(provenance, [Pruned("a->b", "residency", "pairs", 1, 4)], 7)
    assert "residency 3" in text and "residency 1 of 4" in text


@needs_ortools
def test_a_solve_without_a_plan_names_the_rules_behind_its_model():
    from unittest import mock

    from ortools.sat.python import cp_model

    from torch_spyre._inductor.optimizer.ortools_family import CpSatLayoutSolver
    from torch_spyre._inductor.scratchpad.plan_solver import SolveError

    solver = _solver(_buffers())
    with (
        mock.patch.object(
            CpSatLayoutSolver, "_solve_and_record", return_value=cp_model.INFEASIBLE
        ),
        mock.patch.object(cp_model.CpSolver, "WallTime", return_value=0.0),
        mock.patch.object(cp_model.CpSolver, "StatusName", return_value="INFEASIBLE"),
    ):
        with pytest.raises(SolveError, match="constraints by rule: .*lx_no_overlap"):
            solver.plan_layout_and_core_divisions(None)
