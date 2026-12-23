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

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property

import sympy
from sympy import Expr, Integer, Symbol, sympify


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


# A core division has three forms, each its own type, because each is known
# at a different point and holds different invariants:
#
# * :class:`CoreDivision`: the division of one op, over that op's axes. Only
#   the split axes, in the op's axis order, each with its extent and role.
# * :class:`CandidateCoreDivision`: one division on a solver's menu. Its
#   entries are keyed by symbol alone, kept as given and in the order given,
#   because the solvers key their variables by them.
# * :class:`AssignedCoreDivision`: a division committed to cores. A split
#   count for every loop, 1 included, and the :class:`CoreAssignment` that
#   says which core takes which slice.
#
# The conversions are explicit. ``CoreDivision.over(axes, splits)`` reads the
# other two by symbol (``CandidateCoreDivision.by_symbol``,
# ``AssignedCoreDivision.work_slices``), and ``AssignedCoreDivision.assign``
# takes the split count of every loop, which the commit builds from a
# ``CoreDivision`` and the op's loops.


@dataclass(frozen=True)
class Axis:
    """One iteration variable of an op. ``extent`` is the op's logical (unpadded)
    extent; padding is derived from it, the core division and the tiling."""

    symbol: sympy.Symbol
    extent: sympy.Expr
    reduction: bool = False


@dataclass(frozen=True)
class CoreDivision:
    """How one op's work divides across cores (parallelism only): a factor per
    split axis of the op. :meth:`over` builds one from the op's axes
    (``work_division.op_axes``), in their order and with only the factors
    above 1."""

    factors: tuple[tuple[Axis, int], ...] = ()

    @classmethod
    def over(
        cls, axes: Iterable[Axis], factors: Mapping[sympy.Symbol, int]
    ) -> "CoreDivision":
        """The split that ``factors``, keyed by iteration symbol, makes of ``axes``.
        A symbol with no factor, or a factor of 1, stays whole. Raises
        ``ValueError`` if a symbol that is not one of ``axes`` has a factor above
        1, since that split would otherwise be lost."""
        axes = tuple(axes)
        symbols = {axis.symbol for axis in axes}
        unknown = [s for s, f in factors.items() if f > 1 and s not in symbols]
        if unknown:
            raise ValueError(
                f"core division over unknown axes: {sorted(map(str, unknown))}"
            )
        return cls(
            tuple(
                (axis, int(factors[axis.symbol]))
                for axis in axes
                if int(factors.get(axis.symbol, 1)) > 1
            )
        )

    def by_symbol(self) -> dict[sympy.Symbol, int]:
        """The factor of each split axis, keyed by its iteration symbol: the form
        the work-division transport and the ownership commit read."""
        return {axis.symbol: factor for axis, factor in self.factors}


@dataclass(frozen=True)
class CandidateCoreDivision:
    """One core division on a solver's menu, keyed by iteration symbol alone.

    ``factors`` has every entry the candidate was built from, as given and in
    the order given, a factor of 1 included: the solvers key their variables
    by these entries in this order. ``reductions`` names, in the same order,
    the entries that split a reduction axis rather than an output axis. No
    extent is known here; a candidate is built where there may be no op, as for
    a relayout copy."""

    factors: tuple[tuple[sympy.Symbol, int], ...] = ()
    reductions: tuple[sympy.Symbol, ...] = ()

    @classmethod
    def create(
        cls,
        splits: Mapping[sympy.Symbol, int],
        reduction_syms: Collection[sympy.Symbol] = frozenset(),
    ) -> CandidateCoreDivision:
        """The candidate division that symbol-keyed ``splits`` describe. Raises
        ``ValueError`` if a symbol of ``reduction_syms`` has no entry in
        ``splits``, since that role would otherwise be lost."""
        unsplit = [s for s in reduction_syms if s not in splits]
        if unsplit:
            raise ValueError(
                f"reduction axes with no split: {sorted(map(str, unsplit))}"
            )
        return cls(
            tuple(splits.items()),
            tuple(symbol for symbol in splits if symbol in reduction_syms),
        )

    def by_symbol(self) -> dict[sympy.Symbol, int]:
        """The factor of each entry, keyed by its iteration symbol."""
        return dict(self.factors)


class CoreAssignment(ABC):
    """How physical cores take the slices of a core division: the strategy an
    :class:`AssignedCoreDivision` derives its owner expressions with."""

    @abstractmethod
    def owners(
        self, work_slices: Mapping[Symbol, int], num_cores: int
    ) -> dict[Symbol, Expr]:
        """The slice of each loop of ``work_slices`` that core ``core_id`` owns,
        over ``num_cores`` physical cores."""


@dataclass(frozen=True)
class RadixAssignment(CoreAssignment):
    """Cores count through the slices of ``order``, its first loop fastest
    (``core_mapping.core_to_slice_mapping``). ``contiguous`` names one loop of
    ``order`` to count first instead, so that its slices land on adjacent
    cores."""

    order: tuple[Symbol, ...]
    contiguous: Symbol | None = None

    def owners(
        self, work_slices: Mapping[Symbol, int], num_cores: int
    ) -> dict[Symbol, Expr]:
        # core_mapping imports op_spec, which imports this module.
        from ..core_mapping import core_to_slice_mapping

        return core_to_slice_mapping(
            self.order,
            tuple(int(work_slices.get(symbol, 1)) for symbol in self.order),
            num_cores,
            contiguous_dim=(
                None if self.contiguous is None else self.order.index(self.contiguous)
            ),
        )


@dataclass(frozen=True)
class PartitionAssignment(CoreAssignment):
    """Each slice of the loops in ``order`` is owned by one contiguous group of
    ``num_cores // slices`` cores, the first loop of ``order`` varying fastest
    (``core_mapping.derive_partition_mapping``). A loop that is not in
    ``order`` has one slice, which every core owns."""

    order: tuple[Symbol, ...]

    def owners(
        self, work_slices: Mapping[Symbol, int], num_cores: int
    ) -> dict[Symbol, Expr]:
        # core_mapping imports op_spec, which imports this module.
        from ..core_mapping import derive_partition_mapping

        mapping = derive_partition_mapping(
            self.order,
            tuple(int(work_slices[symbol]) for symbol in self.order),
            num_cores,
        )
        return {symbol: mapping.get(symbol, Integer(0)) for symbol in work_slices}


@dataclass(frozen=True)
class ExplicitAssignment(CoreAssignment):
    """The owner expression of each loop, as given. For an ownership that no
    other assignment derives: one read back from a physical view, composed with
    another (a fused or realigned loop), or restricted to some of its loops."""

    slots: tuple[tuple[Symbol, Expr], ...]

    def owners(
        self, work_slices: Mapping[Symbol, int], num_cores: int
    ) -> dict[Symbol, Expr]:
        return dict(self.slots)


@dataclass(frozen=True)
class AssignedCoreDivision:
    """A core division committed to cores: a tensor's ownership, expressed in
    operation-loop symbols.

    ``counts`` gives every loop its split count, 1 included; ``work_slices``
    reads it by loop symbol. ``assignment`` is how the cores take those slices,
    and ``core_id_to_work_slice`` is what it derives: for each loop, the slice
    that core ``core_id`` owns. Both mappings have the same symbol keys.
    ``num_cores`` is the physical domain of that mapping; ``None`` means the
    product of the split counts, and it can exceed that product when several
    cores own the same slice."""

    counts: tuple[tuple[Symbol, int], ...]
    assignment: CoreAssignment
    num_cores: int | None = None

    @classmethod
    def create(
        cls,
        work_slices: Mapping[Symbol, int],
        core_id_to_work_slice: Mapping[Symbol, Expr],
        num_cores: int | None = None,
    ) -> AssignedCoreDivision:
        """The ownership that symbol-keyed split counts and owner expressions
        describe: :meth:`assign` with an :class:`ExplicitAssignment`."""
        return cls.assign(
            work_slices,
            ExplicitAssignment(tuple(core_id_to_work_slice.items())),
            num_cores,
        )

    @classmethod
    def assign(
        cls,
        work_slices: Mapping[Symbol, int],
        assignment: CoreAssignment,
        num_cores: int | None = None,
    ) -> AssignedCoreDivision:
        """The ownership that ``assignment`` makes of symbol-keyed ``work_slices``.
        Every entry is kept as given and in its order, a split of 1 included,
        because the assignment has an owner for each of them."""
        return cls(tuple(work_slices.items()), assignment, num_cores)

    @cached_property
    def work_slices(self) -> dict[Symbol, int]:
        """Each loop's split count, keyed by its symbol. Every read returns the
        same dict, so it must not be changed."""
        return dict(self.counts)

    @cached_property
    def core_id_to_work_slice(self) -> dict[Symbol, Expr]:
        """The slice of each loop that core ``core_id`` owns, as the assignment
        derives it, once. Every read returns the same dict, so it must not be
        changed."""
        return self.assignment.owners(self.work_slices, self.physical_core_count)

    @property
    def physical_core_count(self) -> int:
        """Physical core domain over which the owner expressions are defined."""

        return (
            self.num_cores
            if self.num_cores is not None
            else math.prod(int(split) for split in self.work_slices.values())
        )

    def same_ownership(self, other: object) -> bool:
        """Whether both values assign every physical core the same slice.

        Structural equality remains the dataclass value-syntax comparison.
        Ownership decisions use this evaluated comparison instead, so equivalent
        SymPy spellings compare equal. Unsplit dimensions do not describe
        ownership and are ignored.
        """

        if not isinstance(other, AssignedCoreDivision):
            return False
        key = self.ownership_key
        return key is not None and key == other.ownership_key

    @cached_property
    def ownership_key(self) -> tuple | None:
        """This division's :func:`~.core_mapping.ownership_key`, computed once."""
        # core_mapping imports op_spec, which imports this module.
        from ..core_mapping import ownership_key

        return ownership_key(
            self.work_slices, self.core_id_to_work_slice, self.physical_core_count
        )

    def remap_symbols(
        self, symbol_mapping: dict[Symbol, Symbol]
    ) -> AssignedCoreDivision:
        """Return this ownership expressed in remapped loop symbols."""

        return AssignedCoreDivision.create(
            {
                symbol_mapping.get(dim, dim): split
                for dim, split in self.work_slices.items()
            },
            {
                symbol_mapping.get(dim, dim): sympify(slot).xreplace(symbol_mapping)
                for dim, slot in self.core_id_to_work_slice.items()
            },
            num_cores=self.num_cores,
        )

    def to_core_slices(self, num_cores: int) -> dict[str, dict[str, int]]:
        """Expand symbolic ownership into DeepTools' per-core slice map."""

        if num_cores <= 0:
            raise ValueError(f"physical core count must be positive, got {num_cores}")
        core_id = Symbol("core_id")
        result = {}
        for core in range(num_cores):
            slots = {}
            for dim, expression in self.core_id_to_work_slice.items():
                value = sympify(expression).xreplace({core_id: Integer(core)})
                if value.free_symbols or value.is_integer is not True:
                    raise ValueError(
                        f"core {core} owns non-integral {dim} slot {value}"
                    )
                slot = int(value)
                split = self.work_slices[dim]
                if not 0 <= slot < split:
                    raise ValueError(
                        f"core {core} owns invalid {dim} slot {slot} for split {split}"
                    )
                slots[str(dim)] = slot
            result[str(core)] = slots
        return result


@dataclass(frozen=True)
class CoreDivisionAndTiling:
    """One permissible core division of a buffer's producing op, with a tiling.

    ``core_division`` is the split across cores. ``splits`` and
    ``reduction_syms`` read it by the producer's iteration symbols: ``splits``
    has one entry per split axis, and ``reduction_syms`` names the subset of
    those keys that split a reduction axis rather than an output axis.
    ``tiling`` pairs a coarse tiling onto this division as one candidate. The
    empty :class:`TileSpec` is untiled and inert.
    ``tile_splits`` is that tiling in the keys ``splits`` uses: one
    ``(iteration symbol, trip count)`` per level, outermost first. A tiling is
    a split in time the way a core division is a split in space, so a view can
    carry both and be matched the same way. Empty when untiled.
    """

    core_division: CandidateCoreDivision = field(default_factory=CandidateCoreDivision)
    tiling: TileSpec = field(default_factory=TileSpec)
    tile_splits: tuple[tuple[sympy.Symbol, int], ...] = ()

    @classmethod
    def create(
        cls,
        splits: Mapping[sympy.Symbol, int] | None = None,
        reduction_syms: Collection[sympy.Symbol] = frozenset(),
        tiling: TileSpec | None = None,
        tile_splits: tuple[tuple[sympy.Symbol, int], ...] = (),
    ) -> "CoreDivisionAndTiling":
        """The candidate that symbol-keyed ``splits`` describe.

        Every entry of ``splits`` becomes a factor of the core division, as given
        and in its order (:meth:`CandidateCoreDivision.create`)."""
        return cls(
            core_division=CandidateCoreDivision.create(
                {} if splits is None else splits, reduction_syms
            ),
            tiling=TileSpec() if tiling is None else tiling,
            tile_splits=tile_splits,
        )

    @cached_property
    def splits(self) -> dict[sympy.Symbol, int]:
        """The factor of each split axis, keyed by its iteration symbol. Every
        read returns the same dict, so it must not be changed."""
        return self.core_division.by_symbol()

    @cached_property
    def reduction_syms(self) -> frozenset[sympy.Symbol]:
        """The symbols of ``splits`` that split a reduction axis."""
        return frozenset(self.core_division.reductions)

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
