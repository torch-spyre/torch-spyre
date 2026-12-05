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

"""The work-division rules a node class names with its ``RESTRICTIONS``.

``splits_while_stuck`` turns one flag into the split domains it forces on a node,
read from the node's fields and from a ``DivisionFrame``: the iteration space and
tensor deps the caller judges the node in. Every caller reads a rule here: the
enumerator, the passes that divide before planning, and ``check_decisions``.
"""

import dataclasses
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING

import sympy
from torch._inductor.ir import ComputedBuffer

from torch_spyre._inductor import config
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.pass_utils import concretize_expr
from torch_spyre._inductor.scratchpad.sog.flags import PortFact, Restriction
from torch_spyre._inductor.scratchpad.sog.hardware import HARDWARE, OpFactory
from torch_spyre._inductor.scratchpad.sog.nodes import ComputeNode, restrictions

if TYPE_CHECKING:
    from torch_spyre._inductor.work_division import TensorDep


@dataclasses.dataclass
class ConstraintResult:
    """A rule's verdict on a node's iteration space.

    ``blocked`` dims must remain unsplit (composes by union across rules).
    ``allowed_splits`` maps each dim to its hard legal factors (composes by
    intersection).
    """

    blocked: set[sympy.Symbol] = dataclasses.field(default_factory=set)
    allowed_splits: dict[sympy.Symbol, frozenset[int]] = dataclasses.field(
        default_factory=dict
    )


@dataclasses.dataclass(kw_only=True)
class DivisionFrame:
    """The iteration space and tensor deps a node is judged in.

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


ENCODED_FACTS = PortFact.QFP8WT | PortFact.STAGGERED_EA

SplitRule = Callable[[ComputeNode, DivisionFrame], ConstraintResult]


def _padded_reduction_unsplit(
    node: ComputeNode, frame: DivisionFrame
) -> ConstraintResult:
    """A reduction stick var whose element extent is not a whole number of sticks
    stays on one core: the backend cannot coordinate-mask a dim spread over cores
    (mirrors ``_get_coordinate_mask`` in codegen/superdsc.py). Padding is defined on
    element counts, so ``frame.it_space`` is the element-valued space."""
    return ConstraintResult(
        blocked={
            v
            for v in frame.reduction_vars
            if v in frame.stick_vars
            and concretize_expr(frame.it_space[v]) % frame.stick_vars[v] != 0
        }
    )


def _encoded_k_unsplit(node: ComputeNode, frame: DivisionFrame) -> ConstraintResult:
    """K stays unsplit when a port is QFP8WT or STAGGERED_EA. Splitting K would need
    partial-sum accumulation across cores, which the QFP8WT matmul kernel does not
    support; a staggered EA reorders elements within a stick along K, so a K-split
    hands each core a strided slice that the matmul's K-fast cohort accumulation
    mis-addresses."""
    ports = (*node.in_ports(), node.out)
    if not any(port.facts & ENCODED_FACTS for port in ports):
        return ConstraintResult()
    return ConstraintResult(
        allowed_splits={v: frozenset({1}) for v in frame.reduction_vars}
    )


# In evaluation order; an error names the first rule that finds a conflict.
SPLIT_RULES: dict[Restriction, SplitRule] = {
    Restriction.PADDED_REDUCTION_UNSPLIT: _padded_reduction_unsplit,
    Restriction.ENCODED_K_UNSPLIT: _encoded_k_unsplit,
}


def node_for_op(op: ComputedBuffer) -> ComputeNode:
    """The node that carries ``op``'s rules, for a caller with no graph."""
    return OpFactory(HARDWARE[config.hardware]).make_compute(op)


def frame_from_node(node: ComputeNode) -> DivisionFrame | None:
    """The frame a node was built to be judged in, ``None`` for a node the
    work-division pass never divides."""
    if node.input_deps is None or node.output_dep is None:
        return None
    from torch_spyre._inductor.work_division import division_frame

    return division_frame(
        {axis.symbol: axis.extent for axis in node.axes},
        list(node.input_deps),
        node.output_dep,
    )


def splits_while_stuck(
    node: ComputeNode, flag: Restriction, frame: DivisionFrame | None = None
) -> ConstraintResult:
    """The split domains ``flag`` forces on ``node`` while its sticks are as they
    are. Empty when the node's class does not carry the flag. ``frame`` defaults to
    the one the node was built with. Raises ``Unsupported`` where the rule cannot
    divide the op at all."""
    rule = SPLIT_RULES.get(flag)
    if rule is None or flag not in restrictions(node):
        return ConstraintResult()
    if frame is None:
        frame = frame_from_node(node)
        assert frame is not None, f"{node.name} has no division frame"
    return rule(node, frame)


def stuck_flags(node: ComputeNode) -> list[Restriction]:
    """The flags of ``node``'s class that carry a split rule, in evaluation order."""
    return [flag for flag in SPLIT_RULES if flag in restrictions(node)]


def node_constraint_results(
    node: ComputeNode, frame: DivisionFrame
) -> Iterator[tuple[str, ConstraintResult]]:
    """Every rule of ``node``'s class against ``frame``, each with its name."""
    for flag in stuck_flags(node):
        yield str(flag.name), splits_while_stuck(node, flag, frame)


def merge_constraint_results(
    op_name: str,
    results: Iterable[tuple[str, ConstraintResult]],
    committed_splits: dict[sympy.Symbol, int],
) -> ConstraintResult:
    """Union the blocked dims and intersect the allowed domains of ``results``.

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
