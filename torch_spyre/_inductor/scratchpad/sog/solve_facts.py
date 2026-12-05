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

"""Plain data the builder reads from the lowering for the solve, held on the graph.

Nothing here holds an IR object: names, integers, symbols, views and tilings only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import sympy

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.scratchpad.sog.tiling import TileSpec

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan


@dataclass(frozen=True)
class SolveReadOptions:
    """What the allocator knows before the read: the relayout plans it collected,
    and whether its solve decides relayouts itself."""

    lx_relayout_plans: Sequence[LXRelayoutPlan] = ()
    decides_lx_relayouts: bool = False


@dataclass(eq=False, kw_only=True)
class BufferFacts:
    """What the solve reads of one op's buffer, or of a graph input's.

    ``tick`` is the op's index in the program (``None`` for a graph input), ``uses``
    the ticks that access the buffer, ``size`` its device bytes in total (``-1``
    where it has none) and ``read_names`` what the op reads, in the order it reads
    them, repeats kept. ``size_per_core`` and ``lx_view`` are read under the committed
    work division, and are meaningful only when the graph was built with
    ``division_is_fixed``. ``start_override`` and ``end_override``
    widen the lifetime over a counted loop; ``drain_held`` holds it to the graph's
    exit. ``residency_reason`` is why the buffer may not reside in LX, and
    ``tiled_residency_reason`` the same when the solve may tile its op, which lifts
    ``untiled_bar``. ``in_place_parents`` are the reads whose slot it may take.
    ``in_place_input_clones`` are the graph inputs it reads pointwise, in the layout
    it writes, so it may take the slot of an input's clone.
    """

    tick: int | None = None
    uses: tuple[int, ...] = ()
    read_names: tuple[str, ...] = ()
    size: int = -1
    size_per_core: int = -1
    lx_view: PerCoreView | None = None
    start_override: int | None = None
    end_override: int | None = None
    drain_held: bool = False
    residency_reason: str | None = None
    tiled_residency_reason: str | None = None
    untiled_bar: str | None = None
    in_place_parents: tuple[str, ...] = ()
    in_place_input_clones: tuple[str, ...] = ()


PairTable = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class CarryWrite:
    """One op's write into the storage of a loop carry.

    ``tagged_update`` is the carry's recorded update, ``mutates_storage`` an op that
    writes it in place. ``pairs`` are the (storage, writer) divisions that own the
    storage alike, over the ops' full menus; ``None`` where no ownership edge exists.
    """

    storage_name: str
    tagged_update: bool
    mutates_storage: bool
    pairs: PairTable | None


@dataclass(frozen=True)
class CloneReadEntry:
    """One consumer division read through an input's clone: ``partition`` names the
    per-core slicing it reads the input by, ``splits`` is the clone division it opens."""

    partition: int
    splits: tuple[tuple[sympy.Symbol, int], ...]


@dataclass(frozen=True)
class CloneConsumerRead:
    """What one consumer's menu reads of a graph input: an entry per menu option,
    ``None`` for an option no clone serves; no entries where the consumer has no
    plain read of the input and write of its own."""

    consumer: str
    entries: tuple[CloneReadEntry | None, ...]


@dataclass(frozen=True)
class DrainFacts:
    """A carry's validated post-loop drain: its tagged update, and the post-loop
    accesses the drain takes over where a collective reads the carry."""

    update_name: str
    drained_accesses: frozenset[str] = frozenset()


@dataclass(eq=False)
class DivisionPairs:
    """The division pairs the solve may use, indexed over every op's full menu (a
    menu that may be pinned lists the pin last).

    ``producers`` is keyed by consumer, then by the producer it reads. ``carry_writes``
    is keyed by writer, in program order. ``carry_reads`` is keyed by consumer, then
    by the carry storage it reads through the writers. ``clone_reads`` is keyed by
    graph input, one entry per consumer in program order.
    """

    producers: dict[str, dict[str, PairTable]] = field(default_factory=dict)
    carry_writes: dict[str, CarryWrite] = field(default_factory=dict)
    carry_reads: dict[str, dict[str, PairTable]] = field(default_factory=dict)
    clone_reads: dict[str, tuple[CloneConsumerRead, ...]] = field(default_factory=dict)


@dataclass(eq=False)
class SolveFacts:
    """Every buffer's facts, the ops in program order and then the graph inputs,
    with the graph's output names and its operation count.

    ``drains`` is keyed by carry storage; ``pairs`` is filled once the graph holds the
    division menus."""

    buffers: dict[str, BufferFacts] = field(default_factory=dict)
    output_names: frozenset[str] = frozenset()
    operation_count: int = 0
    drains: dict[str, DrainFacts] = field(default_factory=dict)
    pairs: DivisionPairs = field(default_factory=DivisionPairs)


@dataclass(frozen=True)
class DivisionOption:
    """One entry of an op's division menu: its split factors above 1 in the order
    the menu lists them, which of them split a reduction, and the coarse tiling it
    is offered under with that tiling in the op's loop symbols."""

    splits: tuple[tuple[sympy.Symbol, int], ...] = ()
    reduction_symbols: frozenset[sympy.Symbol] = frozenset()
    tiling: TileSpec = TileSpec()
    tile_splits: tuple[tuple[sympy.Symbol, int], ...] = ()


@dataclass(frozen=True)
class DivisionMenu:
    """The divisions the solve may give one op, in the order it indexes them.

    ``pin_reason`` is why the menu is the op's committed division alone, ``None``
    for an enumerated menu. ``is_complete`` says the menu is the whole legal space.
    A restickify that reads a graph input directly may be pinned later, once the
    solve has priced its candidates: its ``options`` then end with the division it
    would be pinned to, at ``pin_index``, and ``pin_violation`` is the message of
    the ``Unsupported`` that pin raises when the division breaks a hard domain.
    """

    options: tuple[DivisionOption, ...]
    pin_reason: str | None = None
    is_complete: bool = False
    pin_index: int | None = None
    pin_violation: str | None = None

    @property
    def candidates(self) -> tuple[DivisionOption, ...]:
        """The options the solve chooses from while the pin is not taken."""
        return (
            self.options if self.pin_index is None else self.options[: self.pin_index]
        )
