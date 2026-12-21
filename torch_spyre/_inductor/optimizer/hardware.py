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

"""The accelerator cards the optimizer plans for."""

from collections.abc import Callable
from dataclasses import dataclass

import sympy
from torch._inductor.ir import Buffer, ComputedBuffer, Operation

from torch_spyre._inductor.constants import SPYRE_LX_ALLOCATION_GRANULARITY_BYTES
from torch_spyre._inductor.optimizer.cost import spyre_v1_cost
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.nodes import (
    COMPUTE_KINDS,
    ComputeNode,
    OpaqueNode,
    OpNode,
)
from torch_spyre._inductor.optimizer.steps import Restickify
from torch_spyre._inductor.pass_utils import op_short_name


@dataclass(frozen=True)
class Hardware:
    """One accelerator card: everything about it the optimizer depends on."""

    name: str
    #: The most bytes one core may span in one tensor access.
    span_limit: int
    #: Byte boundary every LX address is a multiple of.
    alignment: int = SPYRE_LX_ALLOCATION_GRANULARITY_BYTES
    #: The objective a joint solve minimizes over a graph on this card, or
    #: None where there is none to solve by.
    cost: Callable[[SpyreOptimizationGraph], sympy.Expr | None] = spyre_v1_cost


SPYRE_V1 = Hardware(name="spyre_v1", span_limit=256 * 1024 * 1024)


def target_hardware() -> Hardware:
    """The card this process compiles for."""
    return SPYRE_V1


def span_limit() -> int:
    """The target card's :attr:`Hardware.span_limit`. Every span check asks this,
    so an option over the limit is refused on every card by the same code."""
    return target_hardware().span_limit


class OpFactory:
    """Picks the graph class of each op of the program, by its IR type."""

    def __init__(self, hardware: Hardware) -> None:
        self.hardware = hardware

    def box_class(self, op: Operation | Buffer) -> type[OpNode | Restickify]:
        """The class of the box of ``op``'s output."""
        if not isinstance(op, ComputedBuffer):
            return OpaqueNode
        if op_short_name(op) == "restickify":
            return Restickify
        for kind in COMPUTE_KINDS:
            if kind.matches(op):
                return kind
        return ComputeNode

    def make(self, op: Operation | Buffer) -> OpNode | Restickify:
        """The graph object of ``op`` outside any graph, for a caller that asks
        about the op's kind: it has no size and no uses, and the fields of a
        kernel's object (a compute node or a restickify) are set from ``op``'s
        IR."""
        cls = self.box_class(op)
        fields = {}
        if issubclass(cls, (ComputeNode, Restickify)):
            assert isinstance(op, ComputedBuffer)
            fields = cls.fields_from_ir(op)
        return cls(name=op.get_name(), size=0, uses=[], **fields)
