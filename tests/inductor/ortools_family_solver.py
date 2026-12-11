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

"""``OrToolsFamilySolver``: the solver-class API over ``OrToolsFamily``, so the
solver tests that build a solver over buffers and ask it for a plan run through the
family."""

from dataclasses import replace
from typing import Optional, Sequence

import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
)
from torch_spyre._inductor.scratchpad.sog.family import SolveSettings
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.hardware import SPYRE_V1
from torch_spyre._inductor.scratchpad.sog.ortools_family import OrToolsFamily
from torch_spyre._inductor.scratchpad.sog.ortools_inputs import plan_buffers


class OrToolsFamilySolver:
    def __init__(
        self,
        buffers: Sequence[LifetimeBoundBuffer],
        size: int,
        alignment: int = 128,
        time_limit_seconds: Optional[float] = None,
        bottom_justify: bool = True,
    ) -> None:
        self.buffers: list[LifetimeBoundBuffer] = list(buffers)
        self.limit = size
        self.alignment = alignment
        self.family = OrToolsFamily(
            replace(SPYRE_V1, lx_bytes=size, alignment=alignment),
            bottom_justify=bottom_justify,
        )
        self._time_limit_seconds = (
            config.cpsat_time_limit_seconds
            if time_limit_seconds is None
            else time_limit_seconds
        )
        # What the last solve cost and returned; empty until a solve.
        self.last_solve_stats: dict = {}

    def _plan(self, cost_expr: Optional[sympy.Expr]) -> list:
        settings = replace(
            SolveSettings.from_config(), time_limit_seconds=self._time_limit_seconds
        )
        solution = plan_buffers(
            self.family,
            SpyreOptimizationGraph(),
            self.buffers,
            cost_expr,
            settings,
        )
        self.last_solve_stats = solution.stats
        return list(self.buffers)

    def plan_layout_and_core_divisions(
        self, cost_expr: sympy.Expr | None = None
    ) -> list[CoreDivisionBuffer]:
        return self._plan(cost_expr)  # type: ignore[return-value]

    def off_expression_ns(self) -> dict[str, float]:
        """What the last cost solve added to ``cost_expr``, in ns, for the plan it
        chose. Empty when it added none."""
        return dict(self.last_solve_stats.get("off_expression_ns", {}))

    def _ns_per_unit(self) -> float:
        """HBM time, in ns, of one alignment unit."""
        return self.family._ns_per_unit()
