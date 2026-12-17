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
"""The table lowering inside the CP-SAT layout solver, which lowers its cost objective
from tables. No device: each test plans two buffers. The last test needs no ortools,
so this file has no module-level skip."""

import contextlib
import importlib.util
import os
import subprocess
import sys
import textwrap
from unittest import mock

import pytest
import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.solve_facts import SolveFacts
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
    solved_bindings,
)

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
                CoreDivisionAndTiling(splits={"b": 1, "h": 4, "q": 2}),
                CoreDivisionAndTiling(splits={"b": 2, "h": 4, "q": 4}),
            ],
            residency_reason="no consumer reads it from LX",
        ),
        CoreDivisionBuffer("b1", 128, [1, 3], core_divisions=[CoreDivisionAndTiling()]),
    ]


def _cost(buffers: list[CoreDivisionBuffer]) -> sympy.Expr:
    first, second = buffers
    return 32_000 / first.sym_cores + 4000 * (1 - second.sym_is_lx)


@needs_ortools
def test_the_solve_lowers_its_objective_from_tables_at_its_optimum():
    """OPTIMAL with the objective used: 32 cores for the reduction and the second
    buffer resident, the plan of least exact cost."""
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver

    buffers = _buffers()
    cost = _cost(buffers)
    solver = CpSatLayoutSolver(buffers, 1 << 20, alignment=1)
    result = solver.plan_layout_and_core_divisions(cost)
    stats = solver.last_solve_stats
    assert (stats["status"], stats["objective_used"]) == ("OPTIMAL", True)
    assert float(cost.xreplace(solved_bindings(result))) == 1000.0


def _failing(
    failure: str, buffers: list[CoreDivisionBuffer]
) -> tuple[sympy.Expr, contextlib.AbstractContextManager]:
    """A cost the lowering fails on, and the patch to lower it under: a node of a
    class the numpy core has no function for ("refusal"), or a ValueError raised
    inside the lowering."""
    from torch_spyre._inductor.scratchpad import cpsat_table_lowering

    cost = _cost(buffers)
    if failure == "refusal":
        cost = cost + sympy.Function("NoSuchNode")(buffers[1].sym_is_lx)
        return cost, contextlib.nullcontext()
    return cost, mock.patch.object(
        cpsat_table_lowering.TableLowering, "print", side_effect=ValueError("boom")
    )


@needs_ortools
@pytest.mark.parametrize("failure", ["refusal", "ValueError"])
def test_a_failure_in_the_lowering_leaves_the_solve(failure):
    """As TableLoweringError, by default: config.cpsat_table_lowering_fallback is
    off, and _cpsat_warn_on_cost_expr, which lets another failure of the cost solve
    fall back, does not apply to it."""
    from torch_spyre._inductor.scratchpad import cpsat_table_lowering
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver

    if "CPSAT_TABLE_LOWERING_FALLBACK" not in os.environ:
        assert config.cpsat_table_lowering_fallback is False  # off unless asked for
    buffers = _buffers()
    cost, patch = _failing(failure, buffers)
    solver = CpSatLayoutSolver(buffers, 1 << 20, alignment=1)
    settings = {
        "_cpsat_warn_on_cost_expr": True,
        "cpsat_table_lowering_fallback": False,
    }
    with config.patch(settings), patch:
        with pytest.raises(cpsat_table_lowering.TableLoweringError):
            solver.plan_layout_and_core_divisions(cost)
    assert solver.last_solve_stats == {}  # no fallback solve followed


@needs_ortools
@pytest.mark.parametrize("failure", ["refusal", "ValueError"])
def test_with_the_fallback_configured_a_refused_cost_is_solved_by_the_ladder(failure):
    """config.cpsat_table_lowering_fallback turns the refusal into a warning that
    names the reason and the variable, and the solve completes by the ladder: no
    objective used, and the plan of a solve handed no cost."""
    from torch_spyre._inductor.scratchpad import ilp_solver_ortools
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver

    def plan(planned):
        # Residency, not the address: two workers may place equal plans apart.
        return [(b.name, b.address is not None, b.chosen_division) for b in planned]

    ladder = CpSatLayoutSolver(_buffers(), 1 << 20, alignment=1)
    expected = plan(ladder.plan_layout_and_core_divisions())
    buffers = _buffers()
    cost, patch = _failing(failure, buffers)
    solver = CpSatLayoutSolver(buffers, 1 << 20, alignment=1)
    with (
        config.patch({"cpsat_table_lowering_fallback": True}),
        mock.patch.object(ilp_solver_ortools.logger, "warning") as warned,
        patch,
    ):
        planned = solver.plan_layout_and_core_divisions(cost)
    stats = solver.last_solve_stats
    assert (stats["status"], stats["objective_used"]) == ("OPTIMAL", False)
    assert plan(planned) == expected
    warned.assert_called_once()
    message, *args = warned.call_args.args
    warning = message % tuple(args)
    assert "CPSAT_TABLE_LOWERING_FALLBACK" in warning
    assert ("NoSuchNode" if failure == "refusal" else "ValueError: boom") in warning


@needs_ortools
@pytest.mark.parametrize("auto_coarse_tiling", [False, True])
def test_under_auto_coarse_tiling_the_solve_sets_its_cost_aside(auto_coarse_tiling):
    """With auto coarse tiling on, the solve ranks by its ladder and does not use the
    cost it is handed: a cost solve would skip the ladder, and the cost model ranks
    tilings unlike it. Off, the cost is the objective."""
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver

    buffers = _buffers()
    solver = CpSatLayoutSolver(buffers, 1 << 20, alignment=1)
    with config.patch({"auto_coarse_tiling": auto_coarse_tiling}):
        solver.plan_layout_and_core_divisions(_cost(buffers))
    stats = solver.last_solve_stats
    assert (stats["status"], stats["objective_used"]) == (
        "OPTIMAL",
        not auto_coarse_tiling,
    )


@pytest.mark.parametrize(
    "auto_coarse_tiling, ranks_by_cost, built",
    [(True, True, True), (True, False, False), (False, False, True)],
    ids=["ranks_by_cost", "ranks_by_its_own", "auto_tiling_off"],
)
def test_the_allocator_builds_no_cost_for_a_solver_that_ranks_auto_tilings_itself(
    auto_coarse_tiling, ranks_by_cost, built
):
    """Whether the cost ranks the tilings of auto coarse tiling is the solver's to
    say (ranks_auto_tilings_by_cost). One that says so is handed the expression, an
    empty graph's 0, which is not None. One that does not is handed None, and
    nothing is built for it: the graph's memory usage is not read. With auto coarse
    tiling off the answer is not asked, and the expression is built."""
    from types import SimpleNamespace

    import torch_spyre._inductor.scratchpad.allocator as allocator_module
    from torch_spyre._inductor.loop_queries import LoopProgram

    solver = mock.create_autospec(
        allocator_module.CoreDivisionLayoutSolver, instance=True
    )
    solver.buffers = []
    solver.chooses_tilings.return_value = True
    solver.ranks_auto_tilings_by_cost.return_value = ranks_by_cost
    solver.plan_layout_and_core_divisions.return_value = []
    allocator = allocator_module.CoOptimizingAllocator(
        # Never built: the test hands _solve the mock directly.
        layout_planning=allocator_module.SaCoOptimizingSolver,
        size=0,
    )
    graph = SimpleNamespace(operations=[], get_output_names=lambda: [])
    allocator._hardware = SPYRE_V1
    allocator._optimization_graph = SpyreOptimizationGraph(solve=SolveFacts())
    with (
        config.patch({"auto_coarse_tiling": auto_coarse_tiling}),
        mock.patch(
            "torch_spyre._inductor.optimizer.solver_inputs.op_buffer_names",
            return_value=[],
        ) as mem_usage,
    ):
        allocator._solve(solver, graph, program=LoopProgram([], input_names=()))
    solver.plan_layout_and_core_divisions.assert_called_once_with(0 if built else None)
    assert mem_usage.called == built


def test_the_table_lowering_and_the_solver_import_without_ortools():
    """In a fresh interpreter that cannot import ortools, as on s390x and ppc64le, the
    table module imports with cp_model None, and so does ilp_solver_ortools."""
    code = textwrap.dedent(
        """
        import sys
        sys.modules["ortools"] = None
        import torch
        from torch_spyre._inductor.scratchpad import cpsat_table_lowering
        from torch_spyre._inductor.scratchpad import ilp_solver_ortools
        assert cpsat_table_lowering.cp_model is None
        assert ilp_solver_ortools.cp_model is None
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-3000:]
