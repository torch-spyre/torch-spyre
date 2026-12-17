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

from collections.abc import Callable, Iterator

from torch._inductor.ir import ComputedBuffer

from torch_spyre._inductor import config
from torch_spyre._inductor.optimizer.division_frame import (
    ConstraintResult,
    DivisionFrame,
)
from torch_spyre._inductor.optimizer.flags import PortFact, Restriction
from torch_spyre._inductor.optimizer.hardware import HARDWARE, OpFactory, UnsupportedOp
from torch_spyre._inductor.optimizer.nodes import ComputeNode, restrictions
from torch_spyre._inductor.pass_utils import concretize_expr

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
    hands each core a strided slice of the staggered operand that the matmul's
    K-fast cohort accumulation mis-addresses, with silent wrong results."""
    ports = (*node.in_ports(), node.out)
    if not any(port.facts is not None and port.facts & ENCODED_FACTS for port in ports):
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
        frame = node.division_frame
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


def constraint_results_for_op(
    op: ComputedBuffer, frame: DivisionFrame, node: ComputeNode | None = None
) -> Iterator[tuple[str, ConstraintResult]]:
    """Every rule that applies to ``op`` against ``frame``, each with its name. The
    node that carries them is made from ``op`` when the caller has none. An op no node
    class matches names no rule, so every axis of it stays on one core."""
    if node is None:
        try:
            node = node_for_op(op)
        except UnsupportedOp:
            yield "UNMATCHED_OP", ConstraintResult(blocked=set(frame.it_space))
            return
    yield from node_constraint_results(node, frame)
