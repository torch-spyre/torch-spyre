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

"""Steps: boxes that sit on a data edge instead of being an op of their own."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import sympy

from torch_spyre._inductor.optimizer.flags import Restriction
from torch_spyre._inductor.optimizer.graph import Box
from torch_spyre._inductor.optimizer.symbols import Sym

if TYPE_CHECKING:
    from torch._inductor.dependencies import MemoryDep
    from torch._inductor.ir import ComputedBuffer

    from torch_spyre._inductor.cost_model import OpFeatures
    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.optimizer.nodes import CoarseTileLocal
    from torch_spyre._inductor.optimizer.tiling import TileSpec
    from torch_spyre._inductor.scratchpad.lx_relayout import RelayoutCandidate


@dataclass
class Step(Box):
    """A box on the data edge from a producer to the consumers that read it.
    Never instantiated: every step is a concrete subclass."""

    #: The work-division rules of ``optimizer/rules.py`` the step is held to.
    RESTRICTIONS: ClassVar[Restriction] = Restriction(0)


@dataclass
class Restickify(Step):
    """A restickify the pre-pass inserted (``insert_restickify``). Its
    ``name`` is the op's, for the commit and the logs; as a box it is placed
    and divided like a node's. It is a kernel, so the rules every kernel is held
    to hold for it too."""

    RESTRICTIONS: ClassVar[Restriction] = (
        Restriction.PADDED_REDUCTION_UNSPLIT
        | Restriction.ALIGNED_OWNERSHIP
        | Restriction.QFP8WT_UNSPLIT
        | Restriction.RESTICKIFY_PADDING_UNSPLIT
        | Restriction.OVERLAPPING_WINDOW
        | Restriction.DIRECT_READ_SOURCE_STICKS
        | Restriction.COARSE_TILE_LOCAL_UNSPLIT
    )

    # The graph-input read the restickify may turn into, as on a
    # ``PointwiseNode``: insert_restickify can give a restickify a read-copy
    # record. None on a step made with no IR.
    direct_read: "tuple[MemoryDep, FixedTiledLayout] | None" = field(
        default=None, kw_only=True
    )
    # The dims its coarse-tile loops tile, as on a ``ComputeNode``.
    coarse_tile_local: "CoarseTileLocal | Exception | None" = field(
        default=None, kw_only=True
    )
    # Its span-overflow menu and priced features, as on a ``ComputeNode``.
    span_overflow_menu: "tuple[TileSpec, ...] | None" = field(
        default=None, kw_only=True
    )
    features: "OpFeatures | None" = field(default=None, kw_only=True)

    @classmethod
    def fields_from_ir(cls, op: "ComputedBuffer") -> dict[str, Any]:
        """The fields ``op``'s IR sets, for ``OpFactory.make``."""
        from torch_spyre._inductor.optimizer.nodes import (
            coarse_tile_local_of,
            derived,
            direct_read_of,
        )

        return {
            "direct_read": direct_read_of(op),
            "coarse_tile_local": derived(lambda: coarse_tile_local_of(op)),
        }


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


@dataclass
class Relayout(Step):
    """The LX destination of one relayout group, as a step on the source's
    data edge that the solver places.

    A group is one (source buffer, destination per-core view) pair, however many
    consumers read it. Modelling its destination as an ordinary buffer is what
    keeps the relayout decision solver-agnostic:

    * **The decision is residency.** ``Sym.is_lx`` of this buffer means "the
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
    consumer's cores while its source stays on fewer. It has no data edge
    (``parents()`` is empty): the source edge is a relayout coupling, not a
    slicing-match edge, and listing it would make engines that gate residency on
    ``division_pairs`` refuse the source outright.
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
        Every argument is a symbol an engine already binds (``Sym.is_lx``,
        ``Sym.division``) or a constant, so it lowers wherever the rest of
        the objective does; see :class:`RelayoutCharge` for why it is one node
        rather than a sum of deltas.
        """
        prices = self.cost_by_source_division
        table = [
            sympy.Integer(round(prices.get(i, 0.0)))
            for i in range(max(prices, default=-1) + 1)
        ]
        return RelayoutCharge(
            Sym.is_lx(self.name), Sym.division(self.relayout_parent), *table
        )
