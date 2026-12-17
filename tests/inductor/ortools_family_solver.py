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
from torch_spyre._inductor.optimizer.family import SolveSettings
from torch_spyre._inductor.optimizer.family_buffers import BufferedFamily
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.ortools_family import OrToolsFamily
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionBuffer,
    CoreDivisionLayoutSolver,
    LifetimeBoundBuffer,
)


class OrToolsFamilySolver(CoreDivisionLayoutSolver):
    @classmethod
    def supports_paired_buffers(cls) -> bool:
        return OrToolsFamily.supports_paired_buffers()

    @classmethod
    def decides_lx_relayouts(cls) -> bool:
        return OrToolsFamily.decides_lx_relayouts()

    @classmethod
    def generates_divisions(cls) -> bool:
        return OrToolsFamily.generates_divisions()

    @classmethod
    def chooses_tilings(cls) -> bool:
        return OrToolsFamily.chooses_tilings()

    @classmethod
    def tilings_from_menu(cls) -> bool:
        return OrToolsFamily.tilings_from_menu()

    @classmethod
    def ranks_auto_tilings_by_cost(cls) -> bool:
        return OrToolsFamily.ranks_auto_tilings_by_cost()

    def __init__(
        self,
        buffers: Sequence[LifetimeBoundBuffer],
        size: int,
        alignment: int = 128,
        time_limit_seconds: Optional[float] = None,
        bottom_justify: bool = True,
    ) -> None:
        super().__init__(buffers, size, alignment)
        self.family = OrToolsFamily(
            replace(SPYRE_V1, lx_bytes=size, alignment=alignment),
            bottom_justify=bottom_justify,
        )
        self._time_limit_seconds = (
            config.cpsat_time_limit_seconds
            if time_limit_seconds is None
            else time_limit_seconds
        )

    @property
    def last_solve_stats(self) -> dict:
        """What the last solve cost and returned; empty until a solve."""
        return self.family.last_solve_stats

    def off_expression_ns(self) -> dict[str, float]:
        return self._planned.off_expression_ns()

    def _ns_per_unit(self) -> float:
        return self.family._ns_per_unit()

    def _plan(self, cost_expr: Optional[sympy.Expr], joint: bool) -> list:
        settings = replace(
            SolveSettings.from_config(), time_limit_seconds=self._time_limit_seconds
        )
        self._planned = BufferedFamily(self.family, self.buffers)
        return self._planned.plan(cost_expr, settings, joint=joint)

    def plan_layout(self, log_lx_usage: bool = False) -> list[LifetimeBoundBuffer]:
        return self._plan(None, joint=False)

    def plan_layout_and_core_divisions(
        self, cost_expr: sympy.Expr | None = None
    ) -> list[CoreDivisionBuffer]:
        return self._plan(cost_expr, joint=True)  # type: ignore[return-value]
