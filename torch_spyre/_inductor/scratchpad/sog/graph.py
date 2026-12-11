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


import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import sympy


@dataclass(frozen=True)
class Axis:
    """One iteration variable of an op."""

    symbol: sympy.Symbol
    extent: sympy.Expr
    reduction: bool = False


@dataclass(frozen=True)
class WorkSplit:
    """How an op's work divides across cores: a factor above 1 per split axis, in
    the node's axis order."""

    factors: tuple[tuple[Axis, int], ...] = ()

    @classmethod
    def over(
        cls, axes: Iterable[Axis], factors: Mapping[sympy.Symbol, int]
    ) -> "WorkSplit":
        """The split that ``factors``, keyed by iteration symbol, makes of ``axes``.
        A symbol with no factor, or a factor of 1, stays whole; a symbol that is
        not one of ``axes`` is not part of the op and is left out."""
        return cls(
            tuple(
                (axis, int(factors[axis.symbol]))
                for axis in axes
                if int(factors.get(axis.symbol, 1)) > 1
            )
        )

    def factor(self, axis: Axis) -> int:
        return next((factor for a, factor in self.factors if a == axis), 1)

    def by_symbol(self) -> dict[sympy.Symbol, int]:
        """The factor of each split axis, keyed by its iteration symbol: the form
        the work-division transport and the ownership commit read."""
        return {axis.symbol: factor for axis, factor in self.factors}

    @property
    def cores_used(self) -> int:
        return math.prod(factor for _, factor in self.factors)
