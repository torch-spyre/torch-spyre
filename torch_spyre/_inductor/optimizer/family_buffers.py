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

"""The allocator's buffers and a solver family: the family plans them, and the
decisions it returns are written back onto them."""

from collections.abc import Sequence
from dataclasses import dataclass

import sympy

from torch_spyre._inductor.optimizer.family import Family, Solution, SolveSettings
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
)


@dataclass
class BufferedFamily:
    """The family bound to the buffers one allocator pass hands it. The allocator's
    ``_solve`` hook asks it to plan them."""

    family: Family
    buffers: list[LifetimeBoundBuffer]
    solution: Solution | None = None

    def chooses_tilings(self) -> bool:
        return self.family.chooses_tilings()

    def ranks_auto_tilings_by_cost(self) -> bool:
        return self.family.ranks_auto_tilings_by_cost()

    def off_expression_ns(self) -> dict[str, float]:
        """What the last solve's objective added to the cost expression, in ns."""
        return dict(self.solution.off_expression_ns) if self.solution else {}

    def score_ns(self) -> float | None:
        """The total the last solve minimized, in ns, where that is not the cost
        expression alone."""
        return self.solution.score_ns if self.solution else None

    def plan(
        self,
        cost_expr: sympy.Expr | None = None,
        settings: SolveSettings | None = None,
        *,
        joint: bool = True,
    ) -> list[LifetimeBoundBuffer]:
        """Encode the buffers, solve, and write the decisions onto them. A joint
        plan needs every buffer to carry a menu of divisions."""
        if not self.buffers:
            return []
        if joint:
            assert all(
                len(getattr(b, "core_divisions", ())) != 0 for b in self.buffers
            ), "All buffers must have at least 1 valid core division"
        encoding = self.family.encode(self.buffers, cost_expr)
        self.solution = self.family.solve(
            encoding, settings or SolveSettings.from_config()
        )
        write_decisions(self.solution, self.buffers)
        return self.buffers


def write_decisions(solution: Solution, buffers: Sequence[LifetimeBoundBuffer]) -> None:
    """Write what the solve decided onto the buffers it was made from."""
    for buffer in buffers:
        decision = solution.decisions[buffer.name]
        buffer.address = decision.address
        buffer.spill_reason = decision.spill_reason
        if isinstance(buffer, CoreDivisionBuffer):
            if decision.appended_division is not None:
                buffer.core_divisions.append(decision.appended_division)
                assert decision.division == len(buffer.core_divisions) - 1, (
                    f"{buffer.name}: the decision appends a division at "
                    f"{decision.division}, but the menu now ends at "
                    f"{len(buffer.core_divisions) - 1}"
                )
            buffer.chosen_division = decision.division
            buffer.chosen_relayouts = dict(decision.relayouts)
