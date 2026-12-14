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

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import sympy

from torch._inductor.ir import Buffer, Operation

from torch_spyre._inductor.constants import (
    SPYRE_CORES,
    SPYRE_LX_ALLOCATION_GRANULARITY_BYTES,
    SPYRE_LX_BYTES,
    SPYRE_STICK_BYTES,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.scratchpad.sog.cost import spyre_v1_cost
from torch_spyre._inductor.scratchpad.sog.flags import Optimization, PortFact, Rule
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.nodes import (
    ComputeNode,
    GatherNode,
    InputNode,
    KeepByIndexNode,
    MatmulNode,
    OpaqueNode,
    OpNode,
    PointwiseNode,
    ReductionNode,
    ScanNode,
    ScatterNode,
    TopKNode,
    WindowedReductionNode,
)
from torch_spyre._inductor.scratchpad.sog.steps import (
    CopyOut,
    Relayout,
    Restickify,
    Step,
)

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.sog.cost_inputs import CostInputs


@dataclass(frozen=True)
class Hardware:
    """One accelerator card: everything about it the optimizer depends on."""

    name: str
    cores: int
    lx_bytes: int
    alignment: int
    stick_bytes: int
    facts: PortFact
    rules: Rule
    steps: frozenset[type[Step]]
    optimizations: Optimization
    cost_model: Callable[[SpyreOptimizationGraph, "CostInputs"], sympy.Expr]


SPYRE_V1 = Hardware(
    name="spyre_v1",
    cores=SPYRE_CORES,
    lx_bytes=SPYRE_LX_BYTES,
    alignment=SPYRE_LX_ALLOCATION_GRANULARITY_BYTES,
    stick_bytes=SPYRE_STICK_BYTES,
    facts=~PortFact.NONE,
    rules=~Rule.NONE,
    steps=frozenset({CopyOut, Restickify, Relayout}),
    optimizations=~Optimization.NONE,
    cost_model=spyre_v1_cost,
)

HARDWARE = {hardware.name: hardware for hardware in (SPYRE_V1,)}

# Most specific first: the first class whose ``matches`` holds makes the node. A
# matmul is a Reduction and a gather is a Pointwise in Inductor's IR, so the broad
# classes come last.
SHARED_NODE_CLASSES: tuple[type[OpNode], ...] = (
    InputNode,
    OpaqueNode,
    GatherNode,
    ScatterNode,
    MatmulNode,
    TopKNode,
    KeepByIndexNode,
    WindowedReductionNode,
    ReductionNode,
    ScanNode,
    PointwiseNode,
)


def replace_class(
    classes: Sequence[type[OpNode]], old: type[OpNode], new: type[OpNode]
) -> tuple[type[OpNode], ...]:
    """The tuple with ``new`` in ``old``'s place, so a card keeps the shared order."""
    assert issubclass(new, old), f"{new.__name__} is not a subclass of {old.__name__}"
    position = classes.index(old)
    return (*classes[:position], new, *classes[position + 1 :])


# One tuple of node classes per card. For more than one card each node should
# instead hold a card-side OpCard, chosen by the op factory, carrying the
# restrictions and the behaviour that varies by card. See "Subclass per card, or a
# bridge" in the spyre-roadmap plan plans/lx-allocator.md.
NODE_CLASSES: dict[str, tuple[type[OpNode], ...]] = {
    SPYRE_V1.name: SHARED_NODE_CLASSES,
}


class UnsupportedOp(Unsupported):
    """No node class of the card represents this IR op."""

    def __init__(self, op: Operation | Buffer) -> None:
        super().__init__(f"IR op {op.get_name()} ({type(op).__name__})")
        self.op = op


class OpFactory:
    """Makes the card's node class for each IR op.

    For more than one card each node should hold a card-side OpCard, chosen here,
    instead of the factory choosing a class per card. See "Subclass per card, or a
    bridge" in the spyre-roadmap plan plans/lx-allocator.md.
    """

    def __init__(self, hardware: Hardware) -> None:
        self.hardware = hardware
        self.classes = NODE_CLASSES[hardware.name]

    def make(self, op: Operation | Buffer) -> OpNode:
        for cls in self.classes:
            if cls.matches(op):
                return cls.from_ir(op, self)
        raise UnsupportedOp(op)

    def make_compute(self, op: Operation | Buffer) -> ComputeNode:
        """The card's compute node for an IR op that has axes, even one the graph
        keeps out of the solve (an in-place update). For callers with no graph."""
        for cls in self.classes:
            if issubclass(cls, ComputeNode) and cls.matches(op):
                node = cls.from_ir(op, self)
                assert isinstance(node, ComputeNode)
                return node
        raise UnsupportedOp(op)
