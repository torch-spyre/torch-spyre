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
graph class, so the work-division passes can read it without a cycle.
"""

import dataclasses
from collections.abc import Iterable
from typing import TYPE_CHECKING

from sympy import Expr, Symbol

from torch_spyre._C import ElementArrangement
from torch_spyre._inductor.constants import STAGGERED_EAS
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.optimizer.flags import PortFact

if TYPE_CHECKING:
    from torch_spyre._inductor.work_division import TensorDep


@dataclasses.dataclass
class ConstraintResult:
    """A rule's verdict on the iteration space of a ``DivisionFrame``.

    ``blocked`` dims must remain unsplit (composes by union across rules).
    ``allowed_splits`` maps each dim to its hard legal factors (composes by
    intersection).
    """

    blocked: set[Symbol] = dataclasses.field(default_factory=set)
    allowed_splits: dict[Symbol, frozenset[int]] = dataclasses.field(
        default_factory=dict
    )


@dataclasses.dataclass(kw_only=True)
class DivisionFrame:
    """The iteration space and tensor deps an op is judged in.

    ``it_space`` is element-valued (per tile when a tiling is given),
    ``it_space_adjusted`` counts stick vars in sticks, ``stick_vars`` maps each
    stick var to its elements per stick, and ``reduction_vars`` are the vars absent
    from the output's device coordinates. ``committed_splits`` are the span floors
    a rule must not contradict.
    """

    it_space: dict[Symbol, Expr]
    it_space_adjusted: dict[Symbol, Expr]
    output_td: "TensorDep"
    input_tds: "list[TensorDep]"
    stick_vars: dict[Symbol, int]
    reduction_vars: list[Symbol]
    committed_splits: dict[Symbol, int]

    def ports(self) -> "list[TensorDep]":
        """The op's operands as the frame lays them out: the inputs, then the
        output."""
        return [*self.input_tds, self.output_td]


def port_facts(td: "TensorDep") -> PortFact:
    """What is special about the tensor behind ``td``, read from the device layout
    the frame gives it. A layout without an ``element_arrangement`` (the plain,
    non-EA case) has no fact."""
    arrangement = getattr(td.layout.device_layout, "element_arrangement", None)
    facts = PortFact(0)
    if arrangement == ElementArrangement.QFP8WT:
        facts |= PortFact.QFP8WT
    if arrangement in STAGGERED_EAS:
        facts |= PortFact.STAGGERED_EA
    return facts


def has_qfp8wt_tensor(tds: "list[TensorDep]") -> bool:
    """True if any tensor carries the QFP8WT (2D stick) element arrangement."""
    return any(PortFact.QFP8WT in port_facts(td) for td in tds)


def merge_constraint_results(
    op_name: str,
    results: Iterable[tuple[str, ConstraintResult]],
    committed_splits: dict[Symbol, int],
) -> ConstraintResult:
    """Union the blocked dims and intersect the allowed domains of ``results``, each
    named for the error it can raise. ``results`` is read lazily, so a rule after
    the first conflict is not asked.

    Raises ``Unsupported`` if a blocked dimension or hard domain conflicts with a
    prior span-limit commitment, or intersections between domains are empty.
    """
    blocked: set[Symbol] = set()
    allowed_splits: dict[Symbol, frozenset[int]] = {}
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
                        f"{op_name}: conflicting legal split domains for {sym} "
                        f"({name})."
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
