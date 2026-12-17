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
from dataclasses import replace

import pytest

from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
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


def _family():
    from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily

    return OrToolsFamily(replace(SPYRE_V1, lx_bytes=1 << 20, alignment=1))


def _settings():
    from torch_spyre._inductor.optimizer.family import SolveSettings

    return SolveSettings(workers=1)


@needs_ortools
def test_encode_builds_the_model_without_solving():
    buffers = _buffers()
    family = _family()
    enc = family.encode(buffers, None)
    assert list(enc.tensors) == ["a", "b"]
    assert not enc.priced and enc.cut_traffic is None
    assert enc.model.proto.constraints  # the placement and division posts
    assert family.last_solve_stats == {}  # nothing was solved
    assert all(b.address is None for b in buffers)  # nothing was written back


@needs_ortools
def test_solve_decides_each_buffer_the_model_encode_built_holds():
    family = _family()
    solution = family.solve(family.encode(_buffers(), None), _settings())
    assert set(solution.decisions) == {"a", "b"}
    assert all(d.division is not None for d in solution.decisions.values())
    assert solution.stats["status"] in ("OPTIMAL", "FEASIBLE")
    assert solution.stats["objective_used"] is False


@needs_ortools
def test_a_cost_expression_the_tables_lower_is_the_model_objective():
    buffers = _buffers()
    cost = 32_000 / buffers[0].sym_cores + 4000 * (1 - buffers[1].sym_is_lx)
    family = _family()
    enc = family.encode(buffers, cost)
    assert enc.priced and enc.model.has_objective()
    solution = family.solve(enc, _settings())
    assert solution.stats["objective_used"] is True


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
        family = _family()
        enc = family.encode(_buffers(), None)
        with mock.patch.object(cp_model.CpSolver, "solve", spy):
            family.solve(enc, settings)
        assert set(seen) == {expected}


@needs_ortools
def test_encode_records_the_rule_each_constraint_came_from():
    enc = _family().encode(_buffers(), None)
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
    enc = _family().encode([a, b], None)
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

    from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily
    from torch_spyre._inductor.scratchpad.plan_solver import InfeasiblePlan

    family = _family()
    enc = family.encode(_buffers(), None)
    with (
        mock.patch.object(
            OrToolsFamily, "_solve_and_record", return_value=cp_model.INFEASIBLE
        ),
        mock.patch.object(cp_model.CpSolver, "WallTime", return_value=0.0),
        mock.patch.object(cp_model.CpSolver, "StatusName", return_value="INFEASIBLE"),
    ):
        with pytest.raises(
            InfeasiblePlan, match="constraints by rule: .*lx_no_overlap"
        ):
            family.solve(enc, _settings())


@needs_ortools
def test_a_solve_out_of_time_is_not_a_proof_of_infeasibility():
    """``UNKNOWN`` proves nothing: it is a plain ``SolveError``, which the
    allocator answers by solving with the annealer, not an ``InfeasiblePlan``."""
    from unittest import mock

    from ortools.sat.python import cp_model

    from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily
    from torch_spyre._inductor.scratchpad.plan_solver import (
        InfeasiblePlan,
        SolveError,
    )

    family = _family()
    enc = family.encode(_buffers(), None)
    with (
        mock.patch.object(
            OrToolsFamily, "_solve_and_record", return_value=cp_model.UNKNOWN
        ),
        mock.patch.object(cp_model.CpSolver, "WallTime", return_value=0.0),
        mock.patch.object(cp_model.CpSolver, "StatusName", return_value="UNKNOWN"),
    ):
        with pytest.raises(SolveError, match="UNKNOWN without a plan") as raised:
            family.solve(enc, _settings())
    assert not isinstance(raised.value, InfeasiblePlan)


@needs_ortools
def test_family_for_makes_the_family_a_solver_name_selects():
    from torch_spyre._inductor.optimizer.family import family_for
    from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily

    family = family_for("cpsat", SPYRE_V1)
    assert isinstance(family, OrToolsFamily) and family.hardware is SPYRE_V1
    with pytest.raises(ValueError, match="no solver family"):
        family_for("firstfit", SPYRE_V1)


@needs_ortools
def test_the_allocator_plans_its_buffers_through_the_family_for_its_solver():
    from torch_spyre._inductor.optimizer.family_buffers import BufferedFamily
    from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily
    from torch_spyre._inductor.scratchpad.allocator import (
        AllocatorSettings,
        build_solver,
    )

    settings = AllocatorSettings(OrToolsFamily, size=1 << 20)
    planned = build_solver(settings, replace(SPYRE_V1, lx_bytes=1 << 20), _buffers())
    assert isinstance(planned, BufferedFamily)
    assert isinstance(planned.family, OrToolsFamily)
    result = planned.plan()
    assert [b.name for b in result] == ["a", "b"]
    assert planned.solution is not None and set(planned.solution.decisions) == {
        "a",
        "b",
    }
    assert all(b.chosen_division is not None for b in result)
