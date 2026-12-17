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

"""What a work-division rule judges and what it answers.

A rule reads a ``DivisionFrame``, the iteration space and tensor deps an op is
divided in, and answers with a ``ConstraintResult``. ``merge_constraint_results``
combines the answers of every rule that applies to one op. This module imports no
node class, so the work-division passes can read it without a cycle.
"""

import dataclasses
from collections.abc import Iterable
from typing import TYPE_CHECKING

import sympy

from torch_spyre._inductor.errors import Unsupported

if TYPE_CHECKING:
    from torch_spyre._inductor.work_division import OpIterationSpace, TensorDep


@dataclasses.dataclass
class ConstraintResult:
    """A rule's verdict on an op's iteration space.

    ``blocked`` dims must remain unsplit (composes by union across rules).
    ``allowed_splits`` maps each dim to its hard legal factors (composes by
    intersection).
    """

    blocked: set[sympy.Symbol] = dataclasses.field(default_factory=set)
    allowed_splits: dict[sympy.Symbol, frozenset[int]] = dataclasses.field(
        default_factory=dict
    )


@dataclasses.dataclass(frozen=True)
class CoarseTileLocal:
    """What the coarse-tile loops an op sits in tile, for the rule that keeps those
    dims whole: each tiled dim's iteration symbol with its extent in the op's own
    ranges, and the user ``work_div`` hints (dim names, and the dim names each
    iteration symbol walks) that let a dim split anyway."""

    tiled: tuple[tuple[sympy.Symbol, sympy.Expr], ...] = ()
    hinted_dims: frozenset[str] = frozenset()
    loop_var_dims: tuple[tuple[sympy.Symbol, tuple[str, ...]], ...] = ()


@dataclasses.dataclass(kw_only=True)
class DivisionFrame:
    """The iteration space and tensor deps an op is judged in.

    ``it_space`` is element-valued (per tile when a tiling is given),
    ``it_space_adjusted`` counts stick vars in sticks, ``stick_vars`` maps each stick
    var to its elements per stick, and ``reduction_vars`` are the vars absent from the
    output's device coordinates. ``committed_splits`` are the span floors a rule must
    not contradict.
    """

    it_space: dict[sympy.Symbol, sympy.Expr]
    it_space_adjusted: dict[sympy.Symbol, sympy.Expr]
    output_td: "TensorDep"
    input_tds: "list[TensorDep]"
    stick_vars: dict[sympy.Symbol, int]
    reduction_vars: list[sympy.Symbol]
    committed_splits: dict[sympy.Symbol, int] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_op_iteration_space(
        cls,
        oi_space: "OpIterationSpace",
        committed_splits: dict[sympy.Symbol, int] | None = None,
    ) -> "DivisionFrame":
        """The frame of ``oi_space``, whose extents (padded, or a tiled frame's) the
        rules then judge."""
        return cls(
            it_space=oi_space.it_space,
            it_space_adjusted=oi_space.it_space_adjusted,
            output_td=oi_space.output_td,
            input_tds=oi_space.input_tds,
            stick_vars=oi_space.stick_vars,
            reduction_vars=oi_space.reduction_vars,
            committed_splits=committed_splits or {},
        )


def merge_constraint_results(
    op_name: str,
    results: Iterable[tuple[str, ConstraintResult]],
    committed_splits: dict[sympy.Symbol, int],
) -> ConstraintResult:
    """Union the blocked dims and intersect the allowed domains of ``results``, each
    named for the error it can raise.

    Raises ``Unsupported`` if a blocked dimension or hard domain conflicts with a
    prior span-limit commitment, or intersections between domains are empty.
    """
    blocked: set[sympy.Symbol] = set()
    allowed_splits: dict[sympy.Symbol, frozenset[int]] = {}
    for name, result in results:
        forced = {s for s in result.blocked if committed_splits.get(s, 1) > 1}
        if forced:
            raise Unsupported(
                f"{op_name}: blocked dim(s) "
                f"{sorted(str(s) for s in forced)} conflict with hardware "
                f"memory-span split(s) "
                f"{[(str(s), committed_splits[s]) for s in forced]} "
                f"({name})."
            )
        blocked |= result.blocked

        for sym, allowed in result.allowed_splits.items():
            allowed = frozenset(allowed)
            if not allowed:
                raise Unsupported(
                    f"{op_name}: empty legal split domain for {sym} ({name})."
                )
            if sym in allowed_splits:
                allowed &= allowed_splits[sym]
                if not allowed:
                    raise Unsupported(
                        f"{op_name}: conflicting legal split domains "
                        f"for {sym} ({name})."
                    )
            committed_split = committed_splits.get(sym)
            if committed_split is not None and committed_split not in allowed:
                raise Unsupported(
                    f"{op_name}: legal split domain for {sym} is "
                    f"{sorted(allowed)} ({name}), but hardware "
                    f"memory-span limit committed {committed_split}."
                )
            allowed_splits[sym] = allowed

    return ConstraintResult(blocked=blocked, allowed_splits=allowed_splits)
