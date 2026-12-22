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

from torch_spyre._inductor import config
from torch_spyre._inductor.constants import (
    SPYRE_LX_ALLOCATION_GRANULARITY_BYTES,
    SPYRE_LX_BYTES,
)
from torch_spyre._inductor.optimizer.cost import spyre_v1_cost
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.memory_block import MemoryBlock
from torch_spyre._inductor.optimizer.nodes import (
    COMPUTE_KINDS,
    ComputeNode,
    OpaqueNode,
    OpNode,
)
from torch_spyre._inductor.optimizer.steps import Restickify
from torch_spyre._inductor.pass_utils import op_short_name
from torch_spyre._inductor.scratchpad.utils import round_up_to_alignment

# Keep these values synchronized with Deeptools' LX memory tracker:
#
# * ``SenSystemDef`` removes 64 KiB of the physical 2 MiB LX for program and
#   debug data (``dsc/sysdef.cpp``).
# * ``MemTrackBundle::initializeMemoryTrackers`` uses one 128-byte stick as the
#   LX allocation granularity (``sharedtools/mem_track_bundle.cpp``).
#
# Torch and the backend compiler independently consume ``DXP_LX_FRAC_AVAIL``:
# dbo reads it in ``dbo/src/Transforms/ProgramLayout.cpp`` with the same 0.2
# default.  The ``DXP_`` prefix is historical -- the variable is a cross-compiler
# contract, so it cannot be renamed from this side alone without silently
# reintroducing the ownership mismatch of issue #3222 (Torch would read the new
# name while the backend kept defaulting the old one).  These constants define
# the fixed part of that contract.
_LX_PROGRAM_DEBUG_RESERVATION_BYTES = 64 << 10
_LX_TRACKER_CAPACITY_BYTES = SPYRE_LX_BYTES - _LX_PROGRAM_DEBUG_RESERVATION_BYTES


def spyre_v1_lx_capacity() -> int:
    """Return the frontend LX reservation, matching Deeptools exactly.

    The shared Torch/DXP contract partitions Deeptools' allocatable LX capacity,
    not the physical 2 MiB.  The frontend reserves
    ``1 - DXP_LX_FRAC_AVAIL`` from address zero, truncates the fractional byte
    count to an integer, and rounds that reservation up to the memory tracker's
    128-byte allocation granularity.  DXP marks that interval unavailable and
    allocates at or above the returned exclusive upper bound.  This is the
    ownership boundary whose mismatch was reported in torch-spyre issue #3222,
    not a safety margin.
    """
    backend_fraction = config.dxp_lx_frac_avail
    if not 0.0 <= backend_fraction <= 1.0:
        raise ValueError("DXP_LX_FRAC_AVAIL must be >=0 and <=1")

    frontend_reservation = int(_LX_TRACKER_CAPACITY_BYTES * (1.0 - backend_fraction))
    return round_up_to_alignment(
        frontend_reservation, SPYRE_LX_ALLOCATION_GRANULARITY_BYTES
    )


@dataclass(frozen=True)
class Hardware:
    """One accelerator card: everything about it the optimizer depends on."""

    name: str
    #: The most bytes one core may span in one tensor access.
    span_limit: int
    #: Byte boundary every LX address is a multiple of.
    alignment: int = SPYRE_LX_ALLOCATION_GRANULARITY_BYTES
    #: The bytes of one core's LX a plan may fill, from address zero.
    lx_capacity: Callable[[], int] = spyre_v1_lx_capacity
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

    def node_class(self, op: Operation | Buffer) -> type[OpNode | Restickify]:
        """The class of the node of ``op``'s output."""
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
        cls = self.node_class(op)
        fields = {}
        if issubclass(cls, (ComputeNode, Restickify)):
            assert isinstance(op, ComputedBuffer)
            fields = cls.fields_from_ir(op)
        return cls(MemoryBlock(op.get_name(), 0, []), **fields)
