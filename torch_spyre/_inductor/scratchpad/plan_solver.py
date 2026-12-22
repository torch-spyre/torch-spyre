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


from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING
from abc import ABC, abstractmethod
import itertools
import math
import sympy
from torch_spyre._inductor.logging_utils import get_inductor_logger

from enum import Enum

if TYPE_CHECKING:
    from torch_spyre._inductor.pass_utils import PerCoreView
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads
    from torch_spyre._inductor.work_division import (
        OpSplitSpace,
        ResidencyEdge,
    )
    from torch_spyre._inductor.scratchpad.lx_relayout import (
        ChosenRelayout,
        LXRelayoutPlan,
        RelayoutCandidate,
    )

logger = get_inductor_logger("scratchpad.plan_solver")


class SolveError(Exception):
    """Raised when a solver is unable to find a solution"""


class BufferType(Enum):
    Intermediate = 0
    Input = 1
    Output = 2


def ceil_div(a: int, b: int) -> int:
    """Integer ceiling division. Used wherever a footprint is divided down by a
    core count, so every such site rounds identically (no float intermediate)."""
    return -(-a // b)


@dataclass
class LifetimeBoundBuffer:
    """
    Defines the data fields required for a plan solver.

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
    # Buffers that must be placed atomically with this one. Despite the name,
    # this is one-to-many: only the group root carries the complete partner list.
    paired_with: list["LifetimeBoundBuffer"] = field(
        default_factory=list, repr=False, compare=False
    )
    # LX relayout plans for which this buffer is the source.
    lx_relayout_plans: list["LXRelayoutPlan"] = field(
        default_factory=list, repr=False, compare=False
    )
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

    def overlaps_in_time(self, other: "LifetimeBoundBuffer") -> bool:
        """Returns true iff self and other overlap in time."""
        return self.start_time < other.end_time and other.start_time < self.end_time

    @property
    def sym_is_lx(self) -> sympy.Symbol:
        return sympy.Symbol(f"is_lx_{self.name}", integer=True, nonnegative=True)


@dataclass(frozen=True)
class TileAxis:
    """One coarse-tiling level.

    ``host_dim`` is a *positional* index: into ``op_out_coords(op)`` for an
    output axis, or into the op's ordered reduction loop variables (see
    :func:`wsr.coarse_tile.reduction_loop_vars`) for a reduction axis.
    ``is_reduction`` selects which frame ``host_dim`` indexes. ``count`` is the
    split factor -- how many equal tiles the axis is cut into.
    """

    host_dim: int
    count: int
    is_reduction: bool = False


@dataclass(frozen=True)
class TileSpec:
    """An ordered, outermost-first tuple of :class:`TileAxis` levels.

    Ordered -- where the core-division splits are dicts and so order-free --
    because tile levels *nest*: swapping two levels is a different plan. Frozen
    and hashable. The empty spec is *untiled*, and is the inert default every
    :class:`CoreDivisionAndTiling` carries unless a solver chose otherwise.
    """

    axes: tuple[TileAxis, ...] = ()

    @property
    def is_untiled(self) -> bool:
        return not self.axes

    @property
    def depth(self) -> int:
        """Number of nested tile levels."""
        return len(self.axes)

    @property
    def tile_count(self) -> int:
        """Total number of loop tiles across every level (all axes)."""
        return math.prod(a.count for a in self.axes)

    @property
    def level_counts(self) -> tuple[int, ...]:
        """Trip count of each level, outermost first: the loop nest alone,
        without the dims it tiles. ``host_dim`` is positional in each op's own
        output, so two specs can be equal and tile different dims of a buffer
        they share, or differ and tile the same one. Ops therefore share a loop
        group on equal nests (``derive_tiling_groups``), and whether a consumer
        reads its producer tile by tile is checked per edge."""
        return tuple(a.count for a in self.axes)

    @property
    def output_tile_count(self) -> int:
        """Product of the split factors over output (non-reduction) axes only.

        This is the factor by which a tiled op's own per-tile scratch shrinks,
        and so the factor :attr:`CoreDivisionBuffer.min_footprint` divides by. A
        reduction-tiled level does *not* shrink that buffer -- the op's own
        output is the accumulator, which keeps the full output extent -- so
        reduction axes are excluded here even though they count in
        :attr:`tile_count`.
        """
        return math.prod(a.count for a in self.axes if not a.is_reduction)

    def count_for(self, key: tuple[int, bool]) -> int:
        """Total split factor this spec puts on the axis ``key``, a
        ``(host_dim, is_reduction)`` pair; 1 for an axis it does not tile."""
        return math.prod(
            a.count for a in self.axes if (a.host_dim, a.is_reduction) == key
        )

    @property
    def is_clean(self) -> bool:
        """True when no reduction axis is tiled, so every tile produces a
        finished slice of the output rather than a partial accumulation.
        ``not is_clean`` is how the CP-SAT solve tells a reduction (K) tiling
        apart (``_k_tiled_literal``, ``_k_tile_traffic_terms``,
        ``_tiling_refusal``).

        A K tiling adds up partial results tile by tile, which is numerically
        fragile on some ops, such as softmax's max and sum. So auto coarse
        tiling (``CoOptimizingAllocator._tiling_candidates``) offers only clean
        tilings. A span-overflow menu also offers K tilings, but only where
        ``_reduction_range_tiling_active`` holds. That is the gate the planner
        uses before it tiles an op's reduction range itself, so the solve gets
        a K tiling only where the pass could already apply one. The gate also
        honours the ``config.enable_reduction_tiling`` kill switch (BMM aside;
        for BMM, ``enumerate_tile_options`` emits no K tiling without it)."""
        return not any(a.is_reduction for a in self.axes)

    @property
    def label(self) -> str:
        if not self.axes:
            return "untiled"
        return "/".join(
            f"{'~' if a.is_reduction else ''}d{a.host_dim}:{a.count}" for a in self.axes
        )


@dataclass
class CoreDivisionAndTiling:
    """One permissible core-division of a buffer's producing op.

    ``splits`` is keyed by the producer's iteration symbols -- one entry per
    axis with a split factor.
    ``reduction_syms`` names the subset of those keys that split a reduction
    axis rather than an output axis.
    ``tiling`` pairs a coarse tiling onto this division as one candidate. The
    empty :class:`TileSpec` is untiled and inert.
    ``tile_splits`` is that tiling in the keys ``splits`` uses: one
    ``(iteration symbol, trip count)`` per level, outermost first. A tiling is
    a split in time the way a core division is a split in space, so a view can
    carry both and be matched the same way. Empty when untiled.
    """

    splits: dict[sympy.Symbol, int] = field(default_factory=dict)
    reduction_syms: frozenset[sympy.Symbol] = field(default_factory=frozenset)
    tiling: TileSpec = field(default_factory=TileSpec)
    tile_splits: tuple[tuple[sympy.Symbol, int], ...] = ()

    @property
    def cores_used(self) -> int:
        return math.prod(self.splits.values())

    @property
    def output_splits(self) -> dict[sympy.Symbol, int]:
        return {s: v for s, v in self.splits.items() if s not in self.reduction_syms}

    @property
    def reduction_splits(self) -> dict[sympy.Symbol, int]:
        return {s: v for s, v in self.splits.items() if s in self.reduction_syms}

    @property
    def output_partition(self) -> int:
        """How many cores the output buffer is sliced across."""
        return math.prod(self.output_splits.values())

    @property
    def label(self) -> str:
        """Human-readable rendering of this division's splits, e.g.
        ``"s0/4 ~s1/2"`` (output split by 4 on symbol 0, reduction split by 2
        on symbol 1), or ``"whole"`` for the untouched, undivided candidate."""
        out = ",".join(
            f"s{s}/{f}"
            for s, f in sorted(self.output_splits.items(), key=lambda i: str(i[0]))
        )
        red = ",".join(
            f"~s{s}/{f}"
            for s, f in sorted(self.reduction_splits.items(), key=lambda i: str(i[0]))
        )
        return " ".join(p for p in (out, red) if p) or "whole"


@dataclass
class CoreDivisionBuffer(LifetimeBoundBuffer):
    """A :class:`LifetimeBoundBuffer` carrying the joint core-division metadata

    The placement-only solvers (first-fit/best-fit) never look at these
    fields, so they stay on this subclass rather than the shared base.
    """

    core_divisions: list[CoreDivisionAndTiling] = field(default_factory=list)
    # Producer buffer names; defines the producer->consumer edges for matching.
    parents: list[str] = field(default_factory=list[str])
    # parent_buf_name -> (parent_div_idx, this_div_idx) pairs that induce the
    # *same per-core slicing of the parent*, precomputed by the allocator via
    # ``_per_core_view_on_buf`` (physical device-dim view equality, correct
    # across reductions/reshapes). These are the sole slicing-match predicate;
    # an absent/empty entry means no compatible division, so the gate forbids
    # the merge/residency across that edge.
    cd_parent_matches: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    # parent_buf_name -> priced ``RelayoutCandidate`` records for the division
    # pairs where the parent could stay LX-resident by RELAYING OUT to this
    # consumer's slicing: the two views differ but are relayout-compatible (a
    # permutation), priced by the fitted relayout law. Sibling of
    # ``cd_parent_matches`` (which holds the free, equal-view pairs); populated
    # only for a solver whose ``decides_lx_relayouts()`` holds, for its
    # relayout decision variables. The record carries the views, core count,
    # group and price, so the solver and the commit path never re-derive them.
    cd_parent_relayouts: dict[str, list["RelayoutCandidate"]] = field(
        default_factory=dict
    )
    # The same relation per candidate rather than per pair: one edge per divided
    # producer this buffer reads, keyed as ``cd_parent_matches`` is. A solver
    # that generates divisions asks these instead of indexing the table, and
    # constructs the division on the other end of an edge by inverting the view.
    # Empty where the allocator has not built them (they need the live ops).
    residency_edges: dict[str, "ResidencyEdge"] = field(default_factory=dict)
    # This buffer's producing op's legal divisions as a space to move in --
    # ``core_divisions`` without materializing it. ``None`` where the allocator
    # built none (see ``allocator._DivisionMap``).
    division_space: Optional["OpSplitSpace"] = None
    # Index of this buffer's producing operation in ``graph.operations``, which
    # is what a coarse-tiling *run* is measured over: a group has to occupy one
    # contiguous stretch of that list, and buffer order is not operation order
    # (input clones are prepended, and an operation producing no solver buffer
    # has no index at all). ``None`` where there is no producing operation -- an
    # input clone -- or where the caller does not supply one, which is what a
    # solver reads as "operation order is unknown here, so no tiling may span
    # more than nothing".
    op_position: Optional[int] = None
    # Parent name -> whether this buffer's op reads that computed parent tile
    # by tile under a pair of specs; a pair it does not breaks a run there
    # (``derive_tiling_groups``). Filled only where the solver chooses tilings,
    # off its split space or off the menu.
    tile_reads: dict[str, "TileReads"] = field(default_factory=dict)
    chosen_division: Optional[int] = None
    # Solver-chosen relayouts feeding this consumer: parent_buf_name -> the
    # fired candidate with the destination address (bytes) of the group's copy
    # (:class:`RelayoutCopyBuffer`). Written back by the solver when this
    # consumer reads the parent through a resident copy. Every consumer served
    # by one copy carries the same address; the commit path materializes one
    # plan per fired group (``FiredRelayoutGroup.from_chosen``).
    chosen_relayouts: dict[str, "ChosenRelayout"] = field(default_factory=dict)
    boundary: BufferType = BufferType.Intermediate
    # Tiling -> device bytes of one tile, for each tiling of this buffer's op
    # whose count does not divide the range it tiles (#741 stage 2): every tile
    # is ``ceil(extent / count)`` long, so ``size / count`` would understate
    # it. Filled by the allocator from the predicted tile layout; a tiling it
    # does not hold divides ``size``.
    tile_sizes: dict[TileSpec, int] = field(default_factory=dict)
    # Output range -> (its extent, the device extent of the dim it tiles), for
    # each output range some tiling of this buffer's op divides unevenly (#741
    # stage 2). The last tile runs into padding, so the op computes and writes
    # ``count * ceil(extent / count)`` along that dim, not the device extent
    # (:meth:`padded_extent`). Filled by the allocator.
    padded_extents: dict[int, tuple[int, int]] = field(default_factory=dict)

    def padded_extent(self, host_dim: int, tiling: TileSpec) -> int:
        """How far ``tiling`` makes this buffer's op run along the device dim
        that output range ``host_dim`` tiles: the device extent, or the
        padded one when ``tiling`` divides the range unevenly into more. An
        untiled or evenly tiled range stays inside the device extent, which
        already holds the range."""
        extent, device = self.padded_extents[host_dim]
        count = tiling.count_for((host_dim, False))
        return max(device, count * ceil_div(extent, count))

    def padding(self, host_dim: int, tiling: TileSpec) -> int:
        """How far :meth:`padded_extent` runs past the device extent: 0 unless
        ``tiling`` divides output range ``host_dim`` unevenly, and then less
        than the tile count, since ``count * ceil(extent / count) < extent +
        count`` and the device extent holds the range. The cost model's symbol
        (:attr:`sym_paddings`) is this rather than the padded extent. That was
        chosen for the bound, when CP-SAT multiplied solver variables and a
        product over the padded extent of a long dim passed its integer bound;
        the table lowering computes the term in floating point before the
        solve and needs no such bound."""
        _, device = self.padded_extents[host_dim]
        return self.padded_extent(host_dim, tiling) - device

    def padded_size(self, tiling: TileSpec) -> int:
        """Bytes of this buffer once ``tiling`` has run its op: :attr:`size`
        grown along each dim the tiling pads (:meth:`padded_extent` over the
        device extent), rounded up. An uneven tiling pads the full buffer
        (``padded_full_device_layout``), so the copy op that fills it from the
        tiles moves this many bytes; a consumer that reads it reads only its
        own extent, :attr:`size`."""
        size = self.size
        for dim, (_, device) in self.padded_extents.items():
            padded = self.padded_extent(dim, tiling)
            if padded != device:
                size = ceil_div(size * padded, device)
        return size

    def per_core_size(self, division: int) -> int:
        """Bytes per core after output partitioning and output tiling.

        Reduction splits retain a full output part.
        """
        cd = self.core_divisions[division]
        if cd.tiling in self.tile_sizes:
            return ceil_div(self.tile_sizes[cd.tiling], cd.output_partition)
        return ceil_div(self.size, cd.output_partition * cd.tiling.output_tile_count)

    @property
    def min_footprint(self) -> int:
        """Smallest :meth:`per_core_size` any candidate division allows. With no
        candidates there is nothing to divide by, so it falls back to ``size``
        (the placement-only case ``_wrap`` also dispatches on)."""
        if not self.core_divisions:
            return self.size
        return min(self.per_core_size(i) for i in range(len(self.core_divisions)))

    @property
    def sym_cores(self) -> sympy.Symbol:
        return math.prod(self.sym_core_divs.values())

    @property
    def sym_division(self) -> sympy.Symbol:
        """The chosen index into ``core_divisions`` as an objective unknown.

        The per-axis split symbols (:attr:`sym_core_divs`) carry the division's
        *shape* into the cost model; this carries its *identity*, for terms that
        are tables over candidates rather than functions of the splits - the
        relayout price (:meth:`RelayoutCopyBuffer.cost_term`) is one. Engines
        bind it to their division variable (CP-SAT) or to the chosen index (the
        annealer's ``chosen``)."""
        return division_symbol(self.name)

    @property
    def sym_core_divs(self) -> dict[sympy.Symbol, sympy.Symbol]:
        """Symbolic stand-in for a chosen ``op_it_space_splits``: one symbol per
        stride coefficient seen across this buffer's candidate divisions, so the
        cost model can carry an undecided split as an unknown rather than a
        concrete value."""
        core_divs = self.core_divisions

        def unique(args):
            d = dict.fromkeys(args)
            return list(d)

        keys = unique(itertools.chain.from_iterable(cd.splits for cd in core_divs))

        return {
            key: sympy.Symbol(f"split_{self.name}_{key}", integer=True, positive=True)
            for key in keys
        }

    @property
    def sym_tile_counts(self) -> dict[tuple[int, bool], sympy.Symbol]:
        """Symbolic stand-in for a chosen ``tiling``, the coarse-tiling sibling
        of :attr:`sym_core_divs`: one symbol per tiled axis (a
        ``(host_dim, is_reduction)`` pair) seen across this buffer's candidate
        divisions, bound to that candidate's count on the axis, 1 where it
        leaves the axis untiled. Keyed on the axis rather than the nesting level, so the
        symbols do not depend on how a candidate orders its levels -- the cost
        of a nest (a product of per-level trip counts) does not either. Empty
        while no candidate is tiled.

        The SA co-optimizer generates its tilings from :attr:`division_space`
        instead of listing them as candidates, so every output dim that space
        may tile is declared too."""
        keys = dict.fromkeys(
            (axis.host_dim, axis.is_reduction)
            for cd in self.core_divisions
            for axis in cd.tiling.axes
        )
        space = self.division_space
        if space is not None and space.tiling is not None:
            keys.update(dict.fromkeys((dim, False) for dim in space.tiling.output_dims))
        return {
            (dim, is_red): sympy.Symbol(
                f"tile_{self.name}_{'r' if is_red else 'o'}{dim}",
                integer=True,
                positive=True,
            )
            # keys is an ordered set of (dim, is_red) tuples (dict.fromkeys).
            for (dim, is_red) in keys  # NOSONAR
        }

    @property
    def sym_paddings(self) -> dict[int, sympy.Symbol]:
        """Symbolic stand-in for :meth:`padding` under the chosen division: one
        symbol per output range in :attr:`padded_extents`, bound like the tile
        counts (:attr:`sym_tile_counts`) are. The cost model scales the op's
        output work by ``1 + padding / device extent``."""
        return {
            dim: sympy.Symbol(
                f"padding_{self.name}_o{dim}", integer=True, nonnegative=True
            )
            for dim in self.padded_extents
        }


def division_symbol(buffer_name: str) -> sympy.Symbol:
    """The objective symbol for ``buffer_name``'s chosen division index (see
    :attr:`CoreDivisionBuffer.sym_division`). One constructor so a term built
    from a buffer's *name* (a relayout copy pricing its source) and the
    engine's binding built from the buffer agree on name and assumptions."""
    return sympy.Symbol(f"division_{buffer_name}", integer=True, nonnegative=True)


class RelayoutCharge(sympy.Function):
    """``RelayoutCharge(is_lx, division, price_0, ..., price_n)``: the shuffle
    price of a relayout copy as one objective node, ``is_lx * price[division]``.

    A table lookup written as algebra (``is_lx * sum_i price_i *
    KroneckerDelta(division, i)``) is one boolean product per priced division
    once ``expand`` has been over it: on the 304-op spyre_attn decode graph its
    5789 copies made a 39,948-term objective and 183 to 305 s of rewriting
    before the solver saw it. As a single function node the term is opaque to
    the rewrite passes and each engine lowers it in its own vocabulary: CP-SAT
    as one list on the source's division gated by residency
    (``TableLowering._print_RelayoutCharge`` in ``cpsat_table_lowering.py``),
    ``lambdify`` through :meth:`_imp_`. The table is indexed by the source's division index and an
    index past its end reads 0 (an unpriced division, which the engine forbids
    while the copy is resident anyway).

    ``eval`` folds the node to a number as soon as ``is_lx`` is 0 or both
    ``is_lx`` and ``division`` are numeric, so a substituted objective
    simplifies the way the algebraic form did.
    """

    is_real = True
    is_nonnegative = True

    @classmethod
    def eval(cls, is_lx, division, *prices):
        if is_lx.is_Number:
            if is_lx.is_zero:
                return sympy.S.Zero
            if division.is_Integer:
                i = int(division)
                return is_lx * (prices[i] if 0 <= i < len(prices) else sympy.S.Zero)
        return None

    @staticmethod
    def _imp_(is_lx, division, *prices):
        i = int(round(division))
        return is_lx * (prices[i] if 0 <= i < len(prices) else 0)

    def _sympystr(self, printer):
        """``str()`` names the priced divisions only, ``prices={4: 65, 12: 147}``:
        the table is mostly zeros (a copy is priced on few of its source's
        divisions), and positional prices make the reader count to find which
        division a price belongs to. ``srepr`` is untouched, so the dump stays
        lossless."""
        is_lx, division, *prices = self.args
        priced = ", ".join(
            f"{i}: {printer._print(p)}" for i, p in enumerate(prices) if p != 0
        )
        return (
            f"{self.func.__name__}({printer._print(is_lx)}, "
            f"{printer._print(division)}, prices={{{priced}}})"
        )


def solved_bindings(buffers: Sequence["LifetimeBoundBuffer"]) -> dict:
    """The objective's symbols as the solved plan fixes them: ``is_lx`` is 1
    for a placed buffer and 0 for a spilled one; a core-division buffer with a
    chosen division binds its ``division`` index and each per-axis split
    symbol to that division's split (1 for an axis it does not split), and
    each tile-count symbol to that division's tile count (1 for an axis it
    does not tile), and each padding symbol to that division's padding. The
    same reading the annealer applies to a candidate plan."""
    bindings: dict = {}
    for buf in buffers:
        bindings[buf.sym_is_lx] = 1 if buf.address is not None else 0
        chosen = getattr(buf, "chosen_division", None)
        divisions = getattr(buf, "core_divisions", None)
        if chosen is None or not divisions or not 0 <= chosen < len(divisions):
            continue
        bindings[buf.sym_division] = chosen
        splits = divisions[chosen].splits
        for key, sym in buf.sym_core_divs.items():
            bindings[sym] = splits.get(key, 1)
        tiling = divisions[chosen].tiling
        for key, sym in buf.sym_tile_counts.items():
            bindings[sym] = tiling.count_for(key)
        for dim, sym in buf.sym_paddings.items():
            bindings[sym] = buf.padding(dim, tiling)
    return bindings


def _evaluate(expr: sympy.Expr, bindings: dict) -> float | None:
    try:
        return float(sympy.sympify(expr).xreplace(bindings).evalf())
    except (TypeError, ValueError, AttributeError):
        return None


def cost_expr_record(
    cost_expr: sympy.Expr,
    bundle_terms: Sequence[tuple[list[str], sympy.Expr]],
    buffers: Sequence["LifetimeBoundBuffer"],
    params: object = None,
    off_expression_ns: Mapping[str, float] | None = None,
    score_ns: float | None = None,
    *,
    context: dict | None = None,
    core_tiebreak: sympy.Expr | None = None,
    tile_tiebreak: sympy.Expr | None = None,
) -> dict:
    """One dump record for a solved co-optimized graph: the objective's
    per-bundle terms and relayout charges as ``sympy.srepr`` strings (lossless,
    ``parse_expr`` restores them), the solved symbol bindings, and every term
    evaluated under them. ``buffers`` are the solver's returned buffers;
    ``buffers`` names (the graph's stores) are what a reader joins on.

    ``objective_ns`` is ``cost_expr`` alone. ``off_expression_ns`` is what the
    engine adds outside it for this plan
    (:meth:`CoreDivisionLayoutSolver.off_expression_ns`), and ``score_ns`` the
    total the engine minimized (:meth:`CoreDivisionLayoutSolver.score_ns`),
    ``objective_ns`` for an engine that minimizes ``cost_expr`` itself.

    ``divisions`` carries each buffer's candidate core counts, the one chosen,
    its producers, its residency ``reason`` when one kept it out of LX, and the
    division pairs the residency gate admitted on each incoming edge -- the
    alternatives a decision was made over, which the objective alone cannot
    show. ``priced_relayouts`` adds the alternatives per edge, the copies that
    were available and not taken, which ``relayout_terms`` (the ones that fired)
    cannot show.

    ``core_tiebreak`` is the allocator's idle-core term, already part of
    ``cost_expr``: not a latency, so it is recorded apart from the bundles, and
    ``objective_ns`` exceeds the bundle and relayout terms by its value.
    ``tile_tiebreak`` is its two tiling terms (extra tiles, then the tiling
    first on the menu), recorded the same way.

    ``context`` is whatever the caller knows and this function cannot see -- the
    environment the plan was made in, and how the solve went -- so a reader gets
    one self-describing record per solve rather than a set of numbers whose
    meaning depends on flags nobody wrote down. Its keys may not collide with
    the record's own."""
    import dataclasses

    bindings = solved_bindings(buffers)
    copies = [b for b in buffers if isinstance(b, RelayoutCopyBuffer)]
    bundles = [
        {
            "ops": list(names),
            "expr": sympy.srepr(sympy.sympify(term)),
            "value_ns": _evaluate(term, bindings),
        }
        for names, term in bundle_terms
    ]
    relayout_terms = [
        {
            "copy": copy.name,
            "source": copy.relayout_parent,
            "expr": sympy.srepr(copy.cost_term()),
            "value_ns": _evaluate(copy.cost_term(), bindings),
            "resident": copy.address is not None,
        }
        for copy in copies
    ]
    # The relayouts that were PRICED, as opposed to the ones that fired. A
    # candidate the solver did not take is an alternative it declined, and
    # without them a reader cannot tell "relayout was never on the table" from
    # "relayout was available and lost". Keyed by consumer, like ``divisions``,
    # and already bounded by ``lx_solver_relayout_groups_per_edge``.
    priced_relayouts: dict = {}
    for b in buffers:
        if isinstance(b, RelayoutCopyBuffer):
            continue  # excluded as from ``divisions``: a copy is not a consumer
        by_parent = {
            parent: [
                {
                    "source_division": c.source_division,
                    "consumer_division": c.consumer_division,
                    "group": c.group,
                    "cost_ns": c.cost_ns,
                }
                for c in per_parent
            ]
            for parent, per_parent in (
                getattr(b, "cd_parent_relayouts", None) or {}
            ).items()
            if per_parent
        }
        if by_parent:
            priced_relayouts[b.name] = by_parent
    objective_ns = _evaluate(cost_expr, bindings)
    record = {
        "buffers": [b.name for b in buffers if not isinstance(b, RelayoutCopyBuffer)],
        # Buffer sizes in bytes: with the names, a key that tells kernels apart
        # even though every kernel numbers its buffers from buf0.
        "buffer_sizes": {
            b.name: b.size for b in buffers if not isinstance(b, RelayoutCopyBuffer)
        },
        "params": dataclasses.asdict(params)
        if params is not None
        and dataclasses.is_dataclass(params)
        and not isinstance(params, type)
        else {},
        "bundles": bundles,
        "relayout_terms": relayout_terms,
        "core_tiebreak": None
        if core_tiebreak is None
        else {
            "expr": sympy.srepr(sympy.sympify(core_tiebreak)),
            "value_ns": _evaluate(core_tiebreak, bindings),
        },
        "tile_tiebreak": None
        if tile_tiebreak is None
        else {
            "expr": sympy.srepr(sympy.sympify(tile_tiebreak)),
            "value_ns": _evaluate(tile_tiebreak, bindings),
        },
        "priced_relayouts": priced_relayouts,
        # Reading why a division was chosen needs the alternatives it was
        # chosen over: per buffer the core count and split shape of every
        # candidate, the index the solver took, and the ``(parent, consumer)``
        # index pairs the residency gate admitted on each incoming edge. Pairs
        # are stored as INDICES into the two buffers' ``cores`` lists, so a
        # reader can render them as core counts without the record repeating
        # the divisions. Keyed by the CONSUMER, which is where ``parents`` and
        # ``cd_parent_matches`` are populated. A parent with an EMPTY pair list
        # divides no way this buffer can read locally; a parent absent from
        # ``matches`` altogether was refused an edge outright, which is the
        # louder of the two signals (issue #4655 was of that kind). Relayout copies are excluded, as
        # they are from ``buffers``: a large graph has thousands of them and
        # each carries a single division.
        "divisions": {
            b.name: {
                "cores": [cd.cores_used for cd in b.core_divisions],
                "labels": [cd.label for cd in b.core_divisions],
                "chosen": b.chosen_division,
                "parents": list(b.parents),
                # Why this buffer never reached the solver, in the allocator's
                # own words ("op not allowed", "partial/offset read"). None
                # means it DID reach the solver, and ``bindings`` says what the
                # solve then decided -- three outcomes a reader must not
                # conflate: excluded, weighed and declined, or resident.
                "reason": b.residency_reason,
                "matches": {
                    parent: [list(pair) for pair in pairs]
                    for parent, pairs in (b.cd_parent_matches or {}).items()
                },
            }
            for b in buffers
            if isinstance(b, CoreDivisionBuffer)
            and not isinstance(b, RelayoutCopyBuffer)
            and b.core_divisions
        },
        "bindings": {str(k): v for k, v in bindings.items()},
        "objective_ns": objective_ns,
        "off_expression_ns": dict(off_expression_ns or {}),
        "score_ns": objective_ns if score_ns is None else score_ns,
    }
    # Additive only: context describes the record, it does not get to redefine
    # it. Without this a caller key named `bundles` would replace the terms.
    clashes = set(context or ()) & set(record)
    assert not clashes, f"context may not override record keys: {sorted(clashes)}"
    record.update(context or {})
    # A term that would not evaluate under the solved bindings reads in the JSON
    # exactly like one deliberately left unpriced. The difference matters: the
    # second is normal, the first means the objective and the bindings have
    # drifted apart -- a cost-model change introducing a symbol no engine binds,
    # say. Say so once, where the CP-SAT path already logs "cannot linearize".
    unpriced = sum(
        1 for entry in (*bundles, *relayout_terms) if entry["value_ns"] is None
    )
    if unpriced or objective_ns is None:
        logger.warning(
            "cost dump: %d of %d terms did not evaluate under the solved "
            "bindings%s; objective and bindings may have drifted",
            unpriced,
            len(bundles) + len(relayout_terms),
            "" if objective_ns is not None else " (whole objective too)",
        )
    return record


RELAYOUT_COPY_PREFIX = "__spyre_lx_relayout__:copy:"


def relayout_copy_name(parent: str, group: int) -> str:
    """Name of the copy buffer for relayout group ``group`` of ``parent``.

    Shares the ``__spyre_lx_relayout__:`` prefix of the materialized
    destination buffers so every synthetic-name gate in the allocator (nothing
    to push, nothing to commit) applies, and differs from them so a copy can
    never be mistaken for the buffer ``materialize_lx_relayouts`` creates."""
    return f"{RELAYOUT_COPY_PREFIX}{parent}:g{group}"


@dataclass
class RelayoutCopyBuffer(CoreDivisionBuffer):
    """The LX destination of one relayout group, as a buffer the solver places.

    A group is one (source buffer, destination per-core view) pair, however many
    consumers read it. Modelling its destination as an ordinary buffer is what
    keeps the relayout decision solver-agnostic:

    * **The decision is residency.** ``sym_is_lx`` of this buffer means "the
      shuffle fires", so any engine that decides residency can decide relayouts.
    * **Placement comes free.** The copy occupies real LX from the group's first
      consumer to its last inside whatever no-overlap or packing the engine
      already runs, so capacity vetoes it like any other buffer. One copy serves
      every consumer of the group: the model never re-shuffles a view it
      released, it spills the source instead.
    * **The price is a plain objective term.** :meth:`cost_term` charges the
      shuffle, priced by the SOURCE's chosen division, through the shared sympy
      objective, so every engine charges it the same way and none needs a
      private cost binding.

    What an engine must add itself is the coupling this buffer cannot express as
    data: a resident copy needs its source resident under a priced division, a
    consumer reads the copy only under a division pair its candidates list, and
    a resident copy must serve at least one consumer (``CpSatLayoutSolver``
    carries the CP-SAT encoding; ``SaCoOptimizingSolver`` keeps the division
    half as eligibility and the placement half after packing).

    ``size`` is the destination's per-core span (the candidates'
    ``destination_footprint_bytes``, the bound the committed path reserves for
    a relayout destination) times the DESTINATION's core count, and
    ``core_divisions`` holds one division sliced that many ways, so the
    per-core footprint every engine derives through :meth:`per_core_size` is
    exactly that span. For a broadcast the copy therefore lives on the
    consumer's cores while its source stays on fewer. ``parents`` is
    deliberately empty: the source edge is a relayout coupling, not a
    slicing-match edge, and listing it would make engines that gate residency on
    ``cd_parent_matches`` refuse the source outright.
    """

    relayout_parent: str = ""
    group: int = -1
    # Every priced (source division, consumer division) pair landing on this
    # group's destination view, across all its consumers.
    candidates: tuple["RelayoutCandidate", ...] = ()

    @property
    def num_cores(self) -> int:
        return self.core_divisions[0].output_partition

    @property
    def group_key(self) -> tuple[str, int]:
        return self.relayout_parent, self.group

    @property
    def per_core_footprint(self) -> int:
        """The destination span: what one core must hold for the copy to be
        resident (``size`` is that span times the destination core count)."""
        # A relayout group has one untiled destination division.
        return self.per_core_size(0)

    @property
    def consumers(self) -> tuple[str, ...]:
        return tuple(sorted({c.consumer for c in self.candidates}))

    def candidates_for(self, consumer: str) -> list["RelayoutCandidate"]:
        return [c for c in self.candidates if c.consumer == consumer]

    @property
    def cost_by_source_division(self) -> dict[int, float]:
        """Shuffle price per source division. The destination view is fixed by
        the group and the source view by the division, so every candidate with
        the same source division prices identically; a disagreement means the
        enumeration and the interning disagree, which is asserted, not
        averaged."""
        prices: dict[int, float] = {}
        for c in self.candidates:
            known = prices.setdefault(c.source_division, c.cost_ns)
            assert abs(known - c.cost_ns) <= 1e-6 * max(1.0, abs(c.cost_ns)), (
                f"relayout group {self.relayout_parent}/g{self.group}: candidates "
                f"disagree on the price for source division {c.source_division}: "
                f"{known} vs {c.cost_ns}"
            )
        return prices

    def cost_term(self) -> sympy.Expr:
        """The group's objective contribution: the fitted shuffle price of the
        source's chosen division, charged once, only while the copy is resident.

        ``RelayoutCharge(is_lx_copy, division_source, price_0, ..., price_n)``,
        the table of prices in nanoseconds (rounded to the objective's integer
        unit) indexed by the source's division, 0 where a division is unpriced.
        Every argument is a symbol an engine already binds (:attr:`sym_is_lx`,
        :attr:`sym_division`) or a constant, so it lowers wherever the rest of
        the objective does; see :class:`RelayoutCharge` for why it is one node
        rather than a sum of deltas.
        """
        prices = self.cost_by_source_division
        table = [
            sympy.Integer(round(prices.get(i, 0.0)))
            for i in range(max(prices, default=-1) + 1)
        ]
        return RelayoutCharge(
            self.sym_is_lx, division_symbol(self.relayout_parent), *table
        )


def build_relayout_copy(
    parent: CoreDivisionBuffer,
    group: int,
    candidates: Sequence["RelayoutCandidate"],
    consumer_ticks: dict[str, int],
) -> RelayoutCopyBuffer:
    """The copy buffer for one relayout group, live from the group's first
    consumer tick to its last. ``consumer_ticks`` maps each consumer to the
    schedule position at which it reads (its own ``start_time``); the shuffle
    that fills the copy is scheduled directly before the first of them."""
    ordered = tuple(
        sorted(
            candidates,
            key=lambda c: (c.consumer, c.source_division, c.consumer_division),
        )
    )
    assert ordered, f"relayout group {parent.name}/g{group} has no candidates"
    # The copy is the destination: its geometry is the destination view's span on
    # the destination's cores. Candidates on one destination view may come from
    # source divisions on DIFFERENT core counts (a producer's menu spans 1..32
    # cores; every one of them may broadcast to a 32-core matmul consumer), each
    # priced by its own source division, so only the destination count must agree.
    cores = {c.destination_num_cores for c in ordered}
    assert len(cores) == 1, (
        f"relayout group {parent.name}/g{group} mixes destination core counts "
        f"{sorted(cores)}"
    )
    assert all(c.parent == parent.name and c.group == group for c in ordered)
    # One destination view per group, hence one span; the candidates were
    # measured against the same layout, so a disagreement is an enumeration
    # error, not something to take the max of.
    spans = {c.destination_footprint_bytes for c in ordered}
    assert len(spans) == 1, (
        f"relayout group {parent.name}/g{group} mixes destination spans {sorted(spans)}"
    )
    num_cores = cores.pop()
    return RelayoutCopyBuffer(
        name=relayout_copy_name(parent.name, group),
        size=spans.pop() * num_cores,
        uses=sorted({consumer_ticks[c.consumer] for c in ordered}),
        # A copy has no reduction axis.
        core_divisions=[
            CoreDivisionAndTiling(
                splits={"relayout_copy": num_cores}, reduction_syms=frozenset()
            )
        ],
        relayout_parent=parent.name,
        group=group,
        candidates=ordered,
    )


def check_in_place_parent_is_read(
    parent: "LifetimeBoundBuffer", child_name: str
) -> None:
    """Reject an in-place parent whose storage is never read before handover.

    The child takes the parent's storage over at the parent's last use, so that
    use has to be a read. For a computed buffer the first use is the write, so a
    single use means the buffer is written and never read -- handing it to a
    child would overwrite data nothing ever consumed, and it would make parent
    and child come alive on the same tick while sharing storage. Graph inputs are
    exempt: all their uses are reads, so one use is enough.

    Split out of :func:`_check_in_place_relationships` because the
    permutation-based layout solvers call it directly, where they resolve
    declared pairs (``_compute_inplace_partners``), alongside their own copy of
    the abutment check -- their incremental machinery samples the contact
    profiles at the single tick the pair overlaps and so cannot re-derive a
    longer overlap. The size invariant is the one they do *not* take as a
    precondition: an oversized child is simply not placed in-place (see
    ``_can_inplace``), so checking it here would reject inputs they handle
    correctly.
    """
    # Tested as "a use strictly after the first" rather than via ``read_count``:
    # the two agree whenever ``uses`` is strictly increasing, but ``uses`` is
    # validated at construction and can be mutated afterwards, and this way a
    # repeated index cannot pass as a read.
    has_read_after_write = len(parent.uses) > 1 and parent.uses[-1] > parent.uses[0]
    if not (parent.first_use_is_read or has_read_after_write):
        raise ValueError(
            f"In-place parent {parent.name} is a computed buffer that is never "
            f"read (uses={parent.uses}), so it cannot hand its storage to child "
            f"{child_name}"
        )


def _check_in_place_relationships(
    buffers: Sequence["LifetimeBoundBuffer"],
) -> None:
    """Reject any declared in-place pair that violates a required invariant."""
    buf_by_name = {b.name: b for b in buffers}
    for child in buffers:
        for parent_name in child.in_place_parents:
            parent = buf_by_name.get(parent_name)
            if parent:
                if parent.end_time != child.start_time + 1:
                    raise ValueError(
                        f"In-place parent {parent_name}.end_time={parent.end_time} "
                        f"must equal child {child.name}.start_time+1="
                        f"{child.start_time + 1}"
                    )
                check_in_place_parent_is_read(parent, child.name)
                # With core_divisions ``size`` is the *total* footprint, so a static
                # size check doesn't apply; the per-core match is enforced against the
                # chosen division in ``CpSatLayoutSolver._add_inplace_relaxation``. Only
                # the division-fixed case (plain ``LifetimeBoundBuffer``, no
                # ``core_divisions``) keeps the static check.
                if not (
                    getattr(parent, "core_divisions", None)
                    or getattr(child, "core_divisions", None)
                ):
                    if child.size > parent.size:
                        raise ValueError(
                            f"In-place child {child.name}.size={child.size} "
                            f"must be <= parent {parent_name}.size={parent.size}"
                        )


class MemoryPlanSolver(ABC):
    """Solves *placement*: where, if anywhere, each buffer lives in scratchpad.

    Every solver implements this. Each buffer's core division is already fixed
    by the time a placement-only solver sees it, so the buffer's ``size`` is the
    footprint to pack. :class:`CoreDivisionLayoutSolver` extends the contract for
    solvers that can also choose the division.
    """

    # What a solver can do, asked of its class before any instance exists. Every
    # concrete solver answers each abstract one itself; __init_subclass__ fails
    # the class definition otherwise, or on a combination that makes no sense.

    @classmethod
    def chooses_core_divisions(cls) -> bool:
        """Chooses each buffer's core division jointly with its placement:
        exactly the :class:`CoreDivisionLayoutSolver` subclasses."""
        return False

    @classmethod
    @abstractmethod
    def supports_paired_buffers(cls) -> bool:
        """Places a committed LX relayout's source and destination as a pair
        (``LifetimeBoundBuffer.paired_with``). The allocator collects committed
        relayout plans only for such a solver."""

    @classmethod
    @abstractmethod
    def decides_lx_relayouts(cls) -> bool:
        """Places a :class:`RelayoutCopyBuffer` under the coupling its
        docstring lists and writes ``chosen_relayouts`` back on the consumers it
        serves. The allocator enumerates relayout candidates only for such a
        solver; the others never see a copy and their objective carries no
        relayout term."""

    @classmethod
    @abstractmethod
    def generates_divisions(cls) -> bool:
        """Generates each buffer's candidate divisions from its op's split
        space (``CoreDivisionBuffer.division_space``) rather than only choosing
        among the enumerated ``core_divisions``. The allocator builds a split
        space only for such a solver; with ``chooses_tilings`` too, the space
        carries the op's tilings, and the allocator applies the ones chosen."""

    @classmethod
    @abstractmethod
    def chooses_tilings(cls) -> bool:
        """Chooses each op's coarse tiling jointly with its core division."""

    @classmethod
    @abstractmethod
    def tilings_from_menu(cls) -> bool:
        """Takes each op's tiling candidates off the menu the allocator
        enumerates, rather than generating its own. The allocator enumerates
        tiled candidates only for such a solver."""

    @classmethod
    @abstractmethod
    def ranks_auto_tilings_by_cost(cls) -> bool:
        """Ranks the tilings of the ``auto_coarse_tiling`` search by the cost
        expression it is handed. A solver that chooses tilings and answers
        False ranks them by an objective of its own and sets the expression
        aside, so with ``auto_coarse_tiling`` on the allocator builds it none.
        With it off the allocator builds the expression for every joint
        solver, whatever this answers: the tilings of a span-overflow menu are
        priced by it."""

    _CAPABILITIES = (
        "supports_paired_buffers",
        "decides_lx_relayouts",
        "generates_divisions",
        "chooses_tilings",
        "tilings_from_menu",
        "ranks_auto_tilings_by_cost",
    )

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        abstract = {
            name
            for name in dir(cls)
            if getattr(getattr(cls, name, None), "__isabstractmethod__", False)
        }
        if abstract - set(MemoryPlanSolver._CAPABILITIES):
            return  # still abstract in its solve methods: not a concrete solver
        if abstract:
            raise TypeError(f"{cls.__name__} must answer {', '.join(sorted(abstract))}")
        chooses = cls.chooses_core_divisions()
        if chooses != issubclass(cls, CoreDivisionLayoutSolver):
            raise TypeError(
                f"{cls.__name__}.chooses_core_divisions() must be "
                f"{not chooses}: it is exactly the CoreDivisionLayoutSolver "
                "subclasses"
            )
        for implied, prerequisite in (
            ("decides_lx_relayouts", "chooses_core_divisions"),
            ("generates_divisions", "chooses_core_divisions"),
            ("chooses_tilings", "chooses_core_divisions"),
            ("tilings_from_menu", "chooses_tilings"),
            ("ranks_auto_tilings_by_cost", "chooses_tilings"),
        ):
            if getattr(cls, implied)() and not getattr(cls, prerequisite)():
                raise TypeError(f"{cls.__name__}.{implied}() requires {prerequisite}()")

    def __init__(
        self, buffers: Sequence["LifetimeBoundBuffer"], size: int, alignment: int = 128
    ):
        """Initialize the solver with its buffers, a fixed scratchpad capacity,
        and alignment.

        ``buffers`` is a :class:`Sequence` (not ``list``) because ``Sequence`` is
        covariant in its element type: that lets a caller hand over a
        ``list[CoreDivisionBuffer]`` -- a subtype of ``LifetimeBoundBuffer`` -- and
        still type-check.

        Args:
            buffers (Sequence[LifetimeBoundBuffer]): The set of candidate buffers
                for memory planning. A solver instance is single-use: construct a
                fresh one for each buffer set to plan.
            size (int): Total scratchpad size in bytes. Buffers whose aligned
                placement would exceed this limit are evicted (address=None).
            alignment (int): Byte alignment boundary. Every buffer is placed at
                the next address that is a multiple of this value. Defaults to
                128 (one Spyre stick), which is also what every concrete solver
                defaults to.
        """
        self.buffers: list["LifetimeBoundBuffer"] = list(buffers)
        assert self.supports_paired_buffers() or not any(
            buffer.paired_with for buffer in self.buffers
        ), f"{type(self).__name__} does not support paired-buffer placement"
        self.limit = size
        self.alignment = alignment

    def excluded(self, buffer: "LifetimeBoundBuffer") -> Optional[str]:
        """Why ``buffer`` may not reside in LX, or ``None`` if it may."""
        if buffer.residency_reason is not None:
            return buffer.residency_reason
        if buffer.untiled_bar is not None and not self.tilings_from_menu():
            # Only a solver choosing among the menu's tilings can lift it.
            return buffer.untiled_bar
        if buffer.min_footprint > self.limit:
            return (
                f"min footprint {buffer.min_footprint} B > LX capacity {self.limit} B"
            )
        return None

    def record_exclusions(self) -> dict[str, str]:
        """Compute and return the ``name -> reason`` map of every buffer in
        :attr:`buffers` barred from LX residency.

        This is the piece a solver that keeps barred buffers in its model (e.g.
        CP-SAT, which pins them non-resident rather than dropping them) needs on
        its own; :meth:`partition` layers the placeable/excluded split on top.
        Each reason is also written to its buffer's ``spill_reason``.
        """
        reasons: dict[str, str] = {}
        for buffer in self.buffers:
            buffer.spill_reason = self.excluded(buffer)
            if buffer.spill_reason is not None:
                reasons[buffer.name] = buffer.spill_reason
        return reasons

    def partition(
        self,
    ) -> tuple[list["LifetimeBoundBuffer"], list["LifetimeBoundBuffer"]]:
        """Split :attr:`buffers` into ``(placeable, excluded)``, recording every
        exclusion on its buffer via :meth:`record_exclusions`.
        """
        excluded_reasons = self.record_exclusions()
        placeable = [b for b in self.buffers if b.name not in excluded_reasons]
        excluded = [b for b in self.buffers if b.name in excluded_reasons]
        return placeable, excluded

    @abstractmethod
    def plan_layout(self, log_lx_usage: bool = False) -> list[LifetimeBoundBuffer]:
        """
        Utilizes an implementation defined algorithm to determine
        if and where :attr:`buffers` should be placed in scratchpad memory based
        on their attributes.

        Args:
            log_lx_usage (bool): If True, emit per-timestep scratchpad usage at DEBUG level.

        Returns:
            list[LifetimeBoundBuffer]: The set of buffers with their placements defined.
        """


class CoreDivisionLayoutSolver(MemoryPlanSolver):
    """A solver that chooses each buffer's *core division* jointly with its
    placement, rather than accepting a division fixed upstream.

    The two decisions are coupled: the division sets the per-core footprint the
    placement has to fit, and residency requires a producer and its consumers to
    slice the shared buffer the same way. Solving them together lets a buffer
    take the division that lets it reside.

    Such a solver still satisfies :meth:`plan_layout` -- placement-only is the
    special case where there is nothing to choose.
    """

    @classmethod
    def chooses_core_divisions(cls) -> bool:
        return True

    def off_expression_ns(self) -> dict[str, float]:
        """The terms this engine's objective adds outside ``cost_expr`` for the
        solved plan, by name, in ns as added; the cost dump reports them."""
        return {}

    def score_ns(self) -> Optional[float]:
        """The total this engine minimized for the solved plan, in ns, where
        that is not ``cost_expr`` alone; the cost dump reports it."""
        return None

    @abstractmethod
    def plan_layout_and_core_divisions(
        self, cost_expr: sympy.Expr | None = None
    ) -> list[CoreDivisionBuffer]:
        """Choose each buffer's core division and its LX placement together.

        On top of the :meth:`plan_layout` contract, implementations write the
        index of the chosen division back to ``chosen_division`` for the
        allocator to commit. Operates on :attr:`buffers`, each of which must
        carry its enumerated candidate core divisions.

        ``cost_expr`` carries every :class:`RelayoutCopyBuffer`'s price as one
        :class:`RelayoutCharge` node (:meth:`RelayoutCopyBuffer.cost_term`),
        which each engine lowers in its own vocabulary.

        Returns:
            The same buffers, with placements and chosen divisions defined.
        """
