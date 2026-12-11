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
"""The table lowering inside the CP-SAT layout solver, behind
config.cpsat_table_lowering. No device: each test plans two buffers. The last test
needs no ortools, so this file has no module-level skip."""

import contextlib
import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest
import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
    solved_bindings,
)

# The solver-class adapter over OrToolsFamily lives with the inductor solver tests.
sys.path.insert(0, str(Path(__file__).parent / "inductor"))
from ortools_family_solver import OrToolsFamilySolver  # noqa: E402

needs_ortools = pytest.mark.skipif(
    importlib.util.find_spec("ortools") is None,
    reason="a solve needs ortools, which is not installed on s390x or ppc64le",
)


def _buffers() -> list[CoreDivisionBuffer]:
    """A buffer whose two divisions use 8 and 32 cores, and one whose residency the
    objective prices."""
    return [
        CoreDivisionBuffer(
            "reduction_out",
            128,
            [0, 1],
            core_divisions=[
                CoreDivision(splits={"b": 1, "h": 4, "q": 2}),
                CoreDivision(splits={"b": 2, "h": 4, "q": 4}),
            ],
            residency_reason="no consumer reads it from LX",
        ),
        CoreDivisionBuffer("b1", 128, [1, 3], core_divisions=[CoreDivision()]),
    ]


def _cost(buffers: list[CoreDivisionBuffer]) -> sympy.Expr:
    first, second = buffers
    return 32_000 / first.sym_cores + 4000 * (1 - second.sym_is_lx)


@needs_ortools
def test_with_the_flag_the_solve_lowers_from_tables_and_never_the_printer():
    """OPTIMAL with the objective used, and its plan's exact cost no higher than the
    printer's plan's."""
    from torch_spyre._inductor.scratchpad.sog import ortools_family

    exact = {}
    for flag in (False, True):
        buffers = _buffers()
        cost = _cost(buffers)
        solver = OrToolsFamilySolver(buffers, 1 << 20, alignment=1)
        printer = mock.patch.object(
            ortools_family,
            "cost_expr_to_cpsat",
            side_effect=AssertionError("the printer was called"),
        )
        with config.patch({"cpsat_table_lowering": flag}):
            with printer if flag else contextlib.nullcontext():
                result = solver.plan_layout_and_core_divisions(cost)
        stats = solver.last_solve_stats
        assert (stats["status"], stats["objective_used"]) == ("OPTIMAL", True)
        exact[flag] = float(cost.xreplace(solved_bindings(result)))
    assert exact[True] <= exact[False]


@needs_ortools
def test_without_the_flag_the_solve_never_calls_the_table_lowering():
    from torch_spyre._inductor.scratchpad import cpsat_table_lowering

    buffers = _buffers()
    solver = OrToolsFamilySolver(buffers, 1 << 20, alignment=1)
    with mock.patch.object(
        cpsat_table_lowering,
        "lower_cost_with_tables",
        side_effect=AssertionError("the table lowering was called"),
    ):
        solver.plan_layout_and_core_divisions(_cost(buffers))
    assert solver.last_solve_stats["objective_used"]


@needs_ortools
@pytest.mark.parametrize("failure", ["refusal", "ValueError"])
def test_with_the_flag_a_failure_in_the_lowering_leaves_the_solve(failure):
    """As TableLoweringError, which the solver's except around the objective does not
    catch into its fallback objective, even where _cpsat_warn_on_cost_expr lets the
    printer's failures fall back: a node of a class the numpy core has no function
    for, and a ValueError raised inside the lowering."""
    from torch_spyre._inductor.scratchpad import cpsat_table_lowering

    buffers = _buffers()
    cost = _cost(buffers)
    patch: contextlib.AbstractContextManager = contextlib.nullcontext()
    if failure == "refusal":
        cost = cost + sympy.Function("NoSuchNode")(buffers[1].sym_is_lx)
    else:
        patch = mock.patch.object(
            cpsat_table_lowering.TableLowering, "print", side_effect=ValueError("boom")
        )
    solver = OrToolsFamilySolver(buffers, 1 << 20, alignment=1)
    flags = {"cpsat_table_lowering": True, "_cpsat_warn_on_cost_expr": True}
    with config.patch(flags), patch:
        with pytest.raises(cpsat_table_lowering.TableLoweringError):
            solver.plan_layout_and_core_divisions(cost)
    assert solver.last_solve_stats == {}  # no fallback solve followed


@needs_ortools
def test_with_the_flag_the_solver_takes_a_cost_expression_that_is_not_linear():
    """linear_cost_only is the printer's limit: with the tables the allocator hands
    the solver auto coarse tiling's cost expression too."""
    from torch_spyre._inductor.scratchpad.sog.ortools_family import OrToolsFamily

    for flag in (False, True):
        with config.patch({"cpsat_table_lowering": flag}):
            assert OrToolsFamily.linear_cost_only() is not flag


def test_the_table_lowering_and_the_solver_import_without_ortools():
    """In a fresh interpreter that cannot import ortools, as on s390x and ppc64le, the
    table module imports with cp_model None, and so does ortools_family."""
    code = textwrap.dedent(
        """
        import sys
        sys.modules["ortools"] = None
        import torch
        from torch_spyre._inductor.scratchpad import cpsat_table_lowering
        from torch_spyre._inductor.scratchpad.sog import ortools_family
        assert cpsat_table_lowering.cp_model is None
        assert ortools_family.cp_model is None
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-3000:]
