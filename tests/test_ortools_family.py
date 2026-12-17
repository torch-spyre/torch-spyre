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
    solved = solver.solve(solver.encode(None))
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
    solver.solve(enc)
    assert solver.last_solve_stats["objective_used"] is True
