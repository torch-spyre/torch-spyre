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

"""The graph the LX allocator plans over: what the solve places, and the graph.

Plain data types. This module imports no solver.
"""

from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

import sympy

if TYPE_CHECKING:
    from torch_spyre._inductor.optimizer.hardware import Hardware
    from torch_spyre._inductor.pass_utils import PerCoreView


@dataclass
class Box:
    """
    What the solve places: one LX allocation, with its lifetime and residency.

    The base of every graph object the solve sees (an op node or a step). A
    plain ``Box`` is a solver-side scratch footprint (a packer or gap probe).

    ``uses`` is the strictly increasing list of operation indices at which the
    buffer is accessed (the program's uses, as returned by ``liveness``).  It is
    normally non-empty, and callers that read ``start_time``/``end_time`` require that,
    since those properties index into it; the FirstFit/BestFit scoring divides
    by ``len(uses)`` plus a write bonus, which is non-zero for a computed buffer
    even when ``uses`` is empty.  Emptiness is nevertheless allowed at
    construction -- see :meth:`__post_init__` for the registration state that
    needs it.  ``first_use_is_read`` is True for graph inputs (all accesses are
    reads) and False for computed buffers (first access is a write, all
    subsequent accesses are reads).

    Both properties of ``uses`` are asserted in ``__post_init__``.  Strictness
    is what makes ``read_count`` trustworthy: one entry per accessing op means
    that for a computed buffer ``read_count == 0`` is exactly "written, never
    read", which the in-place invariants rely on (see
    :func:`check_in_place_parent_is_read`).  A repeated index would describe a
    buffer written and read by the same op, i.e. with a single live tick, and
    would let such a buffer pass as an in-place parent.

    ``start_time`` and ``end_time`` are convenience properties: the bounds of
    ``lifetime`` when it is set (the buffer's interval, which a loop can widen
    past ``uses``), and otherwise the span of ``uses`` itself.
    """

    name: str
    size: int
    uses: list[int]
    first_use_is_read: bool = False
    address: Optional[int] = None
    in_place_parents: list[str] = field(default_factory=list)
    # define the reason for excluding the buffer based on allocator
    # or solver logic paths.
    residency_reason: Optional[str] = None
    # Why the buffer cannot reside while its op is untiled, set instead of
    # ``residency_reason`` when the solve may tile the op: the solver keeps the
    # buffer out of LX unless it chooses a tiling for it.
    untiled_bar: Optional[str] = None
    # The buffer's lifetime as ``(first tick, exclusive end)``, which a counted
    # loop can widen past ``uses`` (a value read inside a loop stays alive
    # through it). ``None`` means the lifetime is the uses' own span. Keep it
    # separate from ``uses``: it changes address overlap, but must not
    # manufacture reads or inflate residency/spill benefit. The lifetime must
    # contain ``uses``: whoever reassigns ``uses`` must rebuild ``lifetime``
    # (``start_time``/``end_time`` assert it, since ``__post_init__`` only sees
    # the uses given at construction).
    lifetime: Optional[tuple[int, int]] = None
    # The physical per-core ownership accepted by the residency judge. Placement
    # writes this beside the LX address; it must never derive another view.
    lx_view: Optional["PerCoreView"] = field(default=None, repr=False, compare=False)
    # Written by the solver: why it left the buffer out of LX, when it says.
    spill_reason: Optional[str] = field(default=None, compare=False)
    # The reads residency would serve, loop trips included
    # (``scratchpad.utils.served_reads_by_buffer``): what the spill costs price.
    # ``None`` (a buffer not built by the allocator) falls back to the flat count;
    # see :attr:`residency_reads`.
    served_reads: Optional[int] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        # Not also asserted non-empty: buffers are sometimes registered before
        # their uses are known and filled in afterwards (see
        # ``make_buffer_registry`` in tests/inductor/test_scratchpad_patterns.py),
        # and an empty list is vacuously strictly increasing. Callers that read
        # ``start_time``/``end_time`` still require a non-empty list.
        #
        # This runs at construction only, so it does not see later mutation of
        # ``uses``; the in-place invariants therefore test the property they need
        # directly rather than inferring it from ``read_count``.
        assert all(a < b for a, b in zip(self.uses, self.uses[1:])), (
            f"buffer {self.name} has uses={self.uses}, which is not strictly "
            "increasing; uses carries one distinct index per accessing operation"
        )
        if self.lifetime is not None and self.uses:
            start, end = self.lifetime
            assert start <= self.uses[0], (
                f"buffer {self.name} has lifetime={self.lifetime}, which starts "
                f"after nominal start {self.uses[0]}"
            )
            assert end >= self.uses[-1] + 1, (
                f"buffer {self.name} has lifetime={self.lifetime}, which ends "
                f"before nominal exclusive end {self.uses[-1] + 1}"
            )

    @property
    def read_count(self) -> int:
        """Number of reads.  For a computed buffer the first use is the producing
        write, so every use but that one is a read; when ``first_use_is_read``
        (a graph input) every use is a read.  Exact because ``uses`` holds one
        distinct index per accessing op.

        This counts the accessing ops, not the reads residency would save: it
        counts an input's clone-in, and a read inside a loop once however many
        trips it runs. The cost models price :attr:`residency_reads` instead.
        The ``max`` only guards the transient empty-``uses`` state described in
        :meth:`__post_init__`.
        """
        return max(0, len(self.uses) - (0 if self.first_use_is_read else 1))

    @property
    def residency_reads(self) -> int:
        """The reads residency would serve from LX: :attr:`served_reads` when the
        allocator set it (a read inside a loop counts each trip it re-reads the
        same data), else :attr:`read_count` less an input's clone-in, which
        pinning cannot avoid."""
        if self.served_reads is not None:
            return self.served_reads
        return max(0, self.read_count - (1 if self.first_use_is_read else 0))

    @property
    def start_time(self) -> int:
        if self.lifetime is not None:
            assert self.lifetime[0] <= self.uses[0], (
                f"buffer {self.name} has lifetime={self.lifetime}, which starts "
                f"after its first use {self.uses[0]}; whoever reassigned uses "
                "must rebuild lifetime"
            )
            return self.lifetime[0]
        return self.uses[0]

    @property
    def end_time(self) -> int:
        if self.lifetime is not None:
            assert self.lifetime[1] >= self.uses[-1] + 1, (
                f"buffer {self.name} has lifetime={self.lifetime}, which ends "
                f"before its last use {self.uses[-1]}; whoever reassigned uses "
                "must rebuild lifetime"
            )
            return self.lifetime[1]
        return self.uses[-1] + 1

    @property
    def min_footprint(self) -> int:
        """Smallest LX footprint the buffer can take, for the capacity check"""
        return self.size

    def overlaps_in_time(self, other: "Box") -> bool:
        """Returns true iff self and other overlap in time."""
        return self.start_time < other.end_time and other.start_time < self.end_time

    @property
    def sym_is_lx(self) -> sympy.Symbol:
        return sympy.Symbol(f"is_lx_{self.name}", integer=True, nonnegative=True)


@dataclass
class SpyreOptimizationGraph:
    """What one solve plans over: its boxes, the LX capacity they share, and
    the card.

    ``boxes`` is in the order the allocator built them, which is the order
    every solver visits them in (CP-SAT creates its variables in it).
    ``capacity`` is the per-core LX budget in bytes.
    """

    boxes: list[Box]
    capacity: int
    hardware: "Hardware"

    def excluded(self, box: Box, *, lift_untiled_bar: bool) -> Optional[str]:
        """Why ``box`` may not reside in LX, or ``None`` if it may.
        ``lift_untiled_bar`` is for a solver that chooses among the menu's
        tilings, the only one that can lift an ``untiled_bar``."""
        if box.residency_reason is not None:
            return box.residency_reason
        if box.untiled_bar is not None and not lift_untiled_bar:
            return box.untiled_bar
        if box.min_footprint > self.capacity:
            return (
                f"min footprint {box.min_footprint} B > LX capacity {self.capacity} B"
            )
        return None
