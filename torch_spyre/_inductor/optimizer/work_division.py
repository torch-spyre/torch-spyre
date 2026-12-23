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


@dataclass(frozen=True)
class Axis:
    """One iteration variable of an op. ``extent`` is the op's logical (unpadded)
    extent; padding is derived from it, the core division and the tiling. It is
    ``None`` on an axis known by its symbol alone, as
    :meth:`CoreDivisionAndTiling.create` builds one."""

    symbol: sympy.Symbol
    extent: sympy.Expr | None
    reduction: bool = False


class CoreAssignment(ABC):
    """Which slice of a :class:`CoreDivision` each physical core takes.

    A division says how many slices each axis has. Its assignment says which
    core owns which slice: an owner expression per axis, in the free symbol
    ``core_id``. :meth:`owners` gives those expressions for a division's split
    counts. ``num_cores`` is the physical domain the expressions are defined
    over; ``None`` means the product of the split counts, and it can exceed
    that product when several cores own the same slice."""

    num_cores: int | None

    @abstractmethod
    def owners(self, splits: Mapping[Symbol, int]) -> dict[Symbol, Expr]:
        """The owner expression of each axis of ``splits``."""


@dataclass(frozen=True)
class RadixAssignment(CoreAssignment):
    """Cores count through the slices of ``order``, its first axis fastest
    (``core_mapping.core_to_slice_mapping``). ``contiguous`` names one axis of
    ``order`` to count first instead, so that its slices land on adjacent
    cores."""

    order: tuple[Symbol, ...]
    contiguous: Symbol | None = None
    num_cores: int | None = None

    def owners(self, splits: Mapping[Symbol, int]) -> dict[Symbol, Expr]:
        # core_mapping imports op_spec, which imports this module.
        from ..core_mapping import core_to_slice_mapping

        counts = tuple(int(splits.get(symbol, 1)) for symbol in self.order)
        return core_to_slice_mapping(
            self.order,
            counts,
            math.prod(counts) if self.num_cores is None else self.num_cores,
            contiguous_dim=(
                None if self.contiguous is None else self.order.index(self.contiguous)
            ),
        )


@dataclass(frozen=True)
class PartitionAssignment(CoreAssignment):
    """Each slice of the axes in ``order`` is owned by one contiguous group of
    ``num_cores // slices`` cores, the first axis of ``order`` varying fastest
    (``core_mapping.derive_partition_mapping``). An axis of the division that
    is not in ``order`` has one slice, which every core owns."""

    order: tuple[Symbol, ...]
    num_cores: int | None = None

    def owners(self, splits: Mapping[Symbol, int]) -> dict[Symbol, Expr]:
        # core_mapping imports op_spec, which imports this module.
        from ..core_mapping import derive_partition_mapping

        counts = tuple(int(splits[symbol]) for symbol in self.order)
        mapping = derive_partition_mapping(
            self.order,
            counts,
            math.prod(counts) if self.num_cores is None else self.num_cores,
        )
        return {symbol: mapping.get(symbol, Integer(0)) for symbol in splits}


@dataclass(frozen=True)
class ExplicitAssignment(CoreAssignment):
    """The owner expression of each axis, as given. For an ownership that no
    other assignment derives: one read back from a physical view, composed with
    another (a fused or realigned loop), or restricted to some of its axes."""

    slots: tuple[tuple[Symbol, Expr], ...]
    num_cores: int | None = None

    def owners(self, splits: Mapping[Symbol, int]) -> dict[Symbol, Expr]:
        return dict(self.slots)


@dataclass(frozen=True)
class CoreDivision:
    """How an op's work divides across cores (parallelism only): a factor per
    split axis, and the assignment of cores to the slices those factors make.

    :meth:`over` builds one from an op's axes (``work_division.op_axes``), in
    their order and with only the factors above 1; it has no assignment yet.
    :meth:`create` builds one from symbol-keyed split counts and owner
    expressions. Tiling is a separate choice; :class:`CoreDivisionAndTiling`
    pairs the two as the solver's candidate.

    With an assignment this is also a tensor's ownership, expressed in
    operation-loop symbols: ``work_slices`` and ``core_id_to_work_slice`` have
    the same symbol keys, and the second maps the free symbol ``core_id`` to
    the slice of that loop the core owns."""

    factors: tuple[tuple[Axis, int], ...] = ()
    assignment: CoreAssignment | None = None

    @classmethod
    def create(
        cls,
        work_slices: Mapping[Symbol, int],
        core_id_to_work_slice: Mapping[Symbol, Expr],
        num_cores: int | None = None,
    ) -> CoreDivision:
        """The ownership that symbol-keyed ``work_slices`` and owner expressions
        describe. See :meth:`assigned`."""
        return cls.assigned(
            work_slices,
            ExplicitAssignment(tuple(core_id_to_work_slice.items()), num_cores),
        )

    @classmethod
    def assigned(
        cls, work_slices: Mapping[Symbol, int], assignment: CoreAssignment
    ) -> CoreDivision:
        """The ownership that ``assignment`` makes of symbol-keyed ``work_slices``.

        Every entry of ``work_slices`` becomes a factor, as given and in its
        order, a split of 1 included, because the assignment has an owner for
        each of them. The axes carry no extent and no role."""
        return cls(
            tuple((Axis(symbol, None), split) for symbol, split in work_slices.items()),
            assignment,
        )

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

    @cached_property
    def work_slices(self) -> dict[Symbol, int]:
        """:meth:`by_symbol`, built once. Every read returns the same dict, so it
        must not be changed."""
        return self.by_symbol()

    @cached_property
    def core_id_to_work_slice(self) -> dict[Symbol, Expr]:
        """The slice of each loop that core ``core_id`` owns, as the assignment
        gives it. Every read returns the same dict, so it must not be changed."""
        if self.assignment is None:
            raise ValueError("this core division has no core assignment")
        return self.assignment.owners(self.work_slices)

    @property
    def num_cores(self) -> int | None:
        """The assignment's physical core count, ``None`` when it is implicit."""
        return None if self.assignment is None else self.assignment.num_cores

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

        if not isinstance(other, CoreDivision):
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

    def remap_symbols(self, symbol_mapping: dict[Symbol, Symbol]) -> CoreDivision:
        """Return this ownership expressed in remapped loop symbols."""

        return CoreDivision.create(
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

    core_division: CoreDivision = field(default_factory=CoreDivision)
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
        and in its order, a factor of 1 included, because the solvers key their
        variables by these entries in this order. The axes carry no extent.
        Raises ``ValueError`` if a symbol of ``reduction_syms`` has no entry in
        ``splits``, since that role would otherwise be lost."""
        splits = {} if splits is None else splits
        unsplit = [s for s in reduction_syms if s not in splits]
        if unsplit:
            raise ValueError(
                f"reduction axes with no split: {sorted(map(str, unsplit))}"
            )
        return cls(
            core_division=CoreDivision(
                tuple(
                    (Axis(symbol, None, reduction=symbol in reduction_syms), factor)
                    for symbol, factor in splits.items()
                )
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
        return frozenset(
            axis.symbol for axis, _ in self.core_division.factors if axis.reduction
        )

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
