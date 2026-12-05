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

"""``SAFamilySolver``: the solver-class API over ``SAFamily``, so the solver tests that
build a solver over buffers and ask it for a plan run through the family."""

from dataclasses import replace
from typing import Optional, Sequence

import sympy

from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
)
from torch_spyre._inductor.scratchpad.sa_cooptimizer import AnnealModel, SAFamily
from torch_spyre._inductor.scratchpad.sog.family import SolveSettings
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.hardware import SPYRE_V1
from torch_spyre._inductor.scratchpad.sog.ortools_inputs import plan_buffers


class SAFamilySolver(SAFamily):
    def __init__(
        self,
        buffers: Sequence[LifetimeBoundBuffer],
        size: int,
        alignment: int = 128,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(replace(SPYRE_V1, lx_bytes=size, alignment=alignment), seed)
        self._bufs: list[CoreDivisionBuffer] = list(buffers)  # type: ignore[arg-type]
        # The last solve's stats, as the solver class kept them.
        self.last_solve_stats: dict = {}

    def encode_buffers(self, cost_expr: Optional[sympy.Expr]) -> AnnealModel:
        """The model of the buffers this solver was built with."""
        return self.encode(SpyreOptimizationGraph(), self._bufs, cost_expr)

    def plan_layout_and_core_divisions(
        self, cost_expr: Optional[sympy.Expr] = None
    ) -> list[CoreDivisionBuffer]:
        self.solution = plan_buffers(
            self,
            SpyreOptimizationGraph(),
            self._bufs,
            cost_expr,
            SolveSettings(),
            joint=True,
        )
        self.last_solve_stats = self.solution.stats
        return list(self._bufs)
