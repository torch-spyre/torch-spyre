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

from torch_spyre._inductor.core_mapping import CompletedReduction, PerCoreView
from torch_spyre._inductor.optimizer.tiling import TileSpec

if TYPE_CHECKING:
    from torch_spyre._inductor.cost_model import CostParams
    from torch_spyre._inductor.loop_queries import LoopProgram
    from torch_spyre._inductor.scratchpad.boundary_clones import DrainPlan
    from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan


@dataclass(frozen=True)
class RelayoutPricing:
    """What the solve's relayout candidates are priced and bounded by: the per-core
    LX capacity a destination must fit and the cost model's parameters."""

    capacity_bytes: int
    cost_params: CostParams


@dataclass(frozen=True)
class SolveReadOptions:
    """What the allocator knows before the read: the loop program of the graph it
    reads, the relayout plans it collected, whether its solve decides relayouts
    itself, and how it prices them (``None`` where it reads no relayout candidates)."""

    program: LoopProgram
    lx_relayout_plans: Sequence[LXRelayoutPlan] = ()
    decides_lx_relayouts: bool = False
    relayout_pricing: RelayoutPricing | None = None


@dataclass(eq=False, kw_only=True)
class BufferFacts:
    """What the solve reads of one op's buffer, or of a graph input's.

    ``tick`` is the op's index in the program (``None`` for a graph input), ``uses``
    the ticks that access the buffer and ``lifetime`` its ``(start, exclusive end)``
    with loops included (``None`` where it has no use). ``size_per_core`` is its
    bytes per core under the committed work division (``-1`` where it has none) and
    ``lx_view`` its per-core view there. ``residency_reason`` is why the buffer may
    not reside in LX, and ``in_place_parents`` the reads whose slot it may take.

    A solve that chooses the work division reads the buffer before it knows the
    division: ``residency_reason`` is then the verdict for an op that stays untiled,
    ``tiled_residency_reason`` the verdict if its menu tiles it, and
    ``in_place_parents`` keeps only the candidates every division allows. ``size`` is
    the whole device footprint in bytes, which the solve divides by the division it
    picks (``-1`` where the buffer has none), ``read_names`` the buffers the op reads
    and ``untiled_bar`` what bars the buffer only while its op is untiled.
    ``in_place_input_clones`` are the graph inputs the op reads pointwise, in the
    layout it writes, so it may take the slot of an input's clone.
    """

    tick: int | None = None
    uses: tuple[int, ...] = ()
    lifetime: tuple[int, int] | None = None
    size_per_core: int = -1
    lx_view: PerCoreView | None = None
    residency_reason: str | None = None
    in_place_parents: tuple[str, ...] = ()
    tiled_residency_reason: str | None = None
    size: int = -1
    read_names: tuple[str, ...] = ()
    untiled_bar: str | None = None
    in_place_input_clones: tuple[str, ...] = ()


PairTable = tuple[tuple[int, int], ...]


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


@dataclass(eq=False)
class DivisionPairs:
    """The division pairs the solve may use, indexed over every op's full menu (a
    menu that may be pinned lists the pin last), so the solve keeps the pairs of the
    entries it keeps.

    ``producers`` is keyed by consumer, then by the producer it reads: the (producer,
    consumer) menu entries that slice the producer's buffer alike. A producer with no
    entry can host no residency for that consumer. ``carry_writes`` is keyed by
    writer, in program order. ``carry_reads`` is keyed by consumer, then by the carry
    storage it reads through the writers. ``clone_reads`` is keyed by graph input, one
    entry per consumer in program order.
    """

    producers: dict[str, dict[str, PairTable]] = field(default_factory=dict)
    carry_writes: dict[str, CarryWrite] = field(default_factory=dict)
    carry_reads: dict[str, dict[str, PairTable]] = field(default_factory=dict)
    clone_reads: dict[str, tuple[CloneConsumerRead, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class RelayoutOption:
    """One priced way for a producer to stay LX-resident for a consumer: the
    producer division ``source_division`` shuffled into the view the consumer's
    ``consumer_division`` reads. ``cost_ns`` is the pair cost times the producer's
    loop trips and the footprints are per-core spans. ``reduction`` is set where
    the source is a split reduction, whose copy reads only the finishing cores."""

    source_division: int
    consumer_division: int
    source_view: PerCoreView
    destination_view: PerCoreView
    cost_ns: float
    source_footprint_bytes: int
    destination_footprint_bytes: int
    reduction: CompletedReduction | None = None


@dataclass(frozen=True)
class RelayoutEdge:
    """The relayout options of one (consumer, producer) edge, in the order the solve
    enumerates them. ``parent_coarse_tiled`` is whether the producer sits in a coarse
    tiling loop. ``consumer_costs`` prices each consumer division the options use with
    the producer in LX, kept only where the edge has more destination views than the
    shortlist holds, and ``None`` where that price is unavailable."""

    options: tuple[RelayoutOption, ...]
    parent_coarse_tiled: bool
    consumer_costs: dict[int, float] | None = None


@dataclass(eq=False)
class SolveFacts:
    """Every buffer's facts, the ops in program order and then the graph inputs.

    ``drain_plans`` holds the post-loop drains the solve validated, by storage name.
    Only a solve that chooses the work division plans any. ``output_names`` holds the
    graph outputs. ``pairs`` and ``relayouts`` are filled once the graph holds the
    division menus; ``relayouts`` is keyed by consumer, then by the producer it reads,
    and is empty where the solve reads no relayout candidates."""

    buffers: dict[str, BufferFacts] = field(default_factory=dict)
    drain_plans: dict[str, DrainPlan] = field(default_factory=dict)
    output_names: frozenset[str] = frozenset()
    pairs: DivisionPairs = field(default_factory=DivisionPairs)
    relayouts: dict[str, dict[str, RelayoutEdge]] = field(default_factory=dict)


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
