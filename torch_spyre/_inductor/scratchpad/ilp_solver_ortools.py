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

"""Joint core-division + LX-placement solver built on OR-Tools CP-SAT
(``config.layout_solver == "cpsat"``).

Selects each buffer's core division and its LX scratchpad placement in one
constraint model over :class:`Box`es:

* **Joint core-division.** ``size`` is the *total* device footprint; a ``div``
  var indexes the buffer's candidate divisions (from
  ``enumerate_work_division_candidates``) and ``AddElement`` ties the chosen
  index to the per-core footprint (``eff_size = size / output_partition``) and
  total core usage (``cores = cores_used``, including any reduction-axis split).
* **Slicing-match residency gate.** A resident buffer's division must induce the
  same per-core slicing as *every* consumer's, using the precomputed
  ``division_pairs`` on the ``parents()`` (producer/consumer) edges; a
  buffer with no consumer, or a consumer with no compatible pair, can never
  reside (``_BoxVars.constrain_residency``).
* **Placement** is a global ``AddNoOverlap2D`` over optional rectangles
  (``[start_time, end_time) x [offset, offset + eff_size)``, present iff
  resident). In-place reuse (``in_place`` -> per-edge ``merge_vars``) is
  encoded by *shortening the child's lifetime* by the single handoff tick when
  the merge fires, so the parent and its in-place child abut in time and may
  legally share an offset; the single-tick-overlap invariant
  (``_check_in_place_relationships``) makes this exact. The parent keeps its
  full lifetime, so the footprint above a smaller child stays protected on the
  handoff tick (``_add_no_overlap_2d``).
* **Objective** (lexicographic, in ``solve``; each level locks the prior
  level's optimum as a constraint before optimizing the next). *Residency
  is the hard priority.* It first minimizes total **HBM transfer traffic** via
  ``spill_cost(b) * (1 - in_buffer)`` -- the *differential* traffic a spill adds
  over residency (resident buffers contribute 0) -- plus, when the solve chooses
  tilings, each cut's copy traffic (``_cut_traffic_terms``). An intermediate costs
  ``(num_consumers + 1) * size`` (the producer's HBM write, which residency turns
  into a free LX write, plus one re-read per consumer); a graph input drops the
  producer write it never had and the clone-in read residency cannot avoid
  (``(num_consumers - 1) * size``); a graph output drops its unavoidable
  write-out (``num_consumers * size``). This puts as much in LX as possible
  and chooses whatever division serves that (even no split, if that is what lets
  a buffer match its consumers and reside). It then *holds that residency
  optimum* and maximizes total core usage (``sum_b cores_b``) so every buffer --
  resident or spilled, the latter free of the slicing gate -- takes its most
  parallel division. Parallelism never costs a spill. It finally *holds the
  parallelism optimum* and breaks the remaining ties toward a **balanced**
  division by minimizing the summed squared split factors
  (``sum_b sum_axis split**2``): among divisions that use the same number of
  cores, one spreading the split across more axes with smaller factors scores
  lower than one that hammers a single axis (``2x2`` over ``4x1``). This only
  refines the division the allocator commits -- it can never spill a buffer or
  reduce its core count. Op shape is not yet visible to the solver, so this is a
  proxy for balance rather than a full cost model.
* **Cost objective.** Given a ``cost_expr`` (the co-optimizing default), the
  solve minimizes it instead (``_minimize_cost_expr``), lowered from tables
  (``cpsat_table_lowering.py``). An expression the tables refuse fails the
  compile with ``TableLoweringError``, unless
  ``config.cpsat_table_lowering_fallback`` is on: the ladder above then runs in
  its place. The cuts' copy traffic, which the expression cannot see, is added
  in ns. Ties between tilings go to the fewest tiles through a small term the
  allocator adds to the expression (``CostParams.extra_tile_tiebreak_ns``), and
  ties left after that to the tiling first on its menu (the planner's, unless
  the solve refused it) through another
  (``CostParams.planner_tiling_tiebreak_ns``).

After the solve, ``_justify`` slides each in-place-merged placement unit down to
the lowest free address, squeezing out float gaps the search leaves. It coarsens
a merged unit to one rectangle over the union of its members' lifetimes, which is
conservative enough that the squeeze can occasionally need more room than the
solver's own answer; when it would not fit, the solver's offsets are kept.

**LX relayouts** ride on the same machinery. The allocator hands the solver one
``Relayout`` per relayout group (a source and one destination per-core
view, however many consumers read it), live from the group's first consumer to
its last; the copy's residency IS the decision to shuffle, its rectangle sits in
the same 2D no-overlap as every other buffer, and its price is an ordinary term
of the shared objective (``cost.relayout_charge``: the fitted shuffle
cost of the source's chosen division, charged while the copy is resident). What
this module adds is only the coupling the data cannot carry
(``_constrain_relayout_copies`` and the relaxed gate in
``constrain_residency``): a resident copy needs its source resident under a
division it was priced for, a consumer reads the copy only under a division
pair its candidates list, and a resident copy serves at least one consumer. The
gate thus becomes "slicing match, or a resident copy serving this edge". Under
the fallback objective a shuffle is unpriced and would look free, so every copy
is pinned out there.

The same model also serves plain :class:`Box` objects via
``plan_layout``, the placement mode the planner runs when every division is
fixed. Those buffers carry no candidate divisions, so the division-dependent
pieces -- per-core sizing, the slicing-match gate, the merge division gate and
the parallelism and balance objectives -- simply drop out: the
footprint is the buffer's ``size`` and the solve reduces to minimising HBM
traffic under the 2D no-overlap with in-place reuse. Residency is then gated
only by capacity and by the allocator's own ``residency_reason`` bars (which
both paths honour, since that field lives on the base buffer). That
specialisation lives on each box's variable record (``_BoxVars``), which
branches on whether the box carries candidate divisions, so the solver methods
below are written once against it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import cache
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Optional,
    Union,
)
import sympy
import torch


if TYPE_CHECKING:
    from ortools.sat.python import cp_model

    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads

    _CP_MODEL_IMPORT_ERROR = ""
else:
    # Why ortools failed to import: often a missing dependency of it, not ortools itself.
    _CP_MODEL_IMPORT_ERROR = ""
    try:
        from ortools.sat.python import cp_model

    except ImportError as exc:  # pragma: no cover - only when ortools is absent
        cp_model = None
        _CP_MODEL_IMPORT_ERROR = str(exc)

from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
    COST_SCALE,
    TableLoweringError,
    lower_cost_with_tables,
)
from torch_spyre._inductor.scratchpad.lx_relayout import ChosenRelayout
from torch_spyre._inductor.optimizer.graph import (
    Box,
    BufferType,
    ceil_div,
    DataEdge,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.scratchpad.plan_solver import (
    SolveError,
    _check_in_place_relationships,
)
from torch_spyre._inductor.optimizer.steps import Relayout
from torch_spyre._inductor.optimizer.tiling import TileSpec
from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.pass_counters import (
    COUNTERS,
    CPSAT_CONSTRAINTS,
    CPSAT_DIVISION_CANDIDATES,
    CPSAT_SOLVES,
    CPSAT_TABLE_ENTRIES,
    CPSAT_VARIABLES,
)
from torch_spyre._inductor.optimizer.tiling import TileSpec
from torch_spyre._inductor.optimizer.symbols import Sym

__all__ = ["OrToolsFamily", "OrToolsModel"]

logger = logging.getLogger(__name__)

# Drop cause for a buffer the solver chose to spill (rather than one pinned out
# up front by _add_core_division): it fit but residency gave no benefit, or
# there was no room once higher-value buffers were placed. Shared so the DEBUG
# log and the reasons surfaced to the allocator agree.
_SOLVER_CHOSE_SPILL = "spilled by solver (no residency benefit / no room)"

# CP-SAT subsolvers the layout solve never runs (see where the solver
# parameters are set).
_CRASHING_SUBSOLVERS = (
    "variables_shaving",
    "variables_shaving_no_lp",
    "variables_shaving_max_lp",
)

# A lifetime bound: fixed by op order, or chosen by the solve.
_Bound = Union[int, "cp_model.IntVar"]


@dataclass
class _PlacementUnit:
    """A connected component of in-place-merged buffers placed as one block."""

    members: list[Box]
    footprint: int
    start_time: int
    end_time: int
    original_offset: int  # offset the solver chose, before bottom-justify
    justified_offset: int = 0  # final justified offset


@dataclass(frozen=True)
class _TilingGroups:
    """The loop nests the solve may form, as built by ``_add_tiling_groups``."""

    # Loop group id per tileable op. Two ops share a nest exactly when their
    # ids agree; ids are only comparable within one segment.
    group: dict[Box, "cp_model.IntVar"]
    # Segment index per tileable op: a maximal stretch of tileable ops at
    # consecutive positions. Ops in different segments never share a nest, and
    # an op with no entry can never be tiled.
    segment: dict[Box, int]
    # Each segment's ops in op order: the longest nest they could form.
    runs: list[list[Box]]
    # Per op except a run's first: true iff it shares its predecessor's nest.
    joined: dict[Box, "cp_model.IntVar"]


# A box's consumers in the residency gate: per parent, each child that reads it
# with the read's ``division_pairs``.
_Children = dict[Box, list[tuple[Box, list[tuple[int, int]]]]]


def _tilings(sb: "_BoxVars") -> dict[TileSpec, int]:
    """The distinct tilings of ``sb``'s divisions, each to its index in menu
    order."""
    distinct = dict.fromkeys(cd.tiling for cd in sb.box.core_divisions)
    return {tiling: i for i, tiling in enumerate(distinct)}


def _tiling_index(
    model: "cp_model.CpModel",
    sb: "_BoxVars",
    tilings: dict[TileSpec, int],
    cache: dict[Box, "cp_model.IntVar"],
) -> "cp_model.IntVar":
    """The index in ``tilings`` of the tiling ``sb``'s chosen division carries,
    made once per box and kept in ``cache``."""
    var = cache.get(sb.box)
    if var is None:
        var = model.new_int_var(0, len(tilings) - 1, f"tiling_{sb.name}")
        model.add_element(
            sb.division,
            [tilings[cd.tiling] for cd in sb.box.core_divisions],
            var,
        )
        cache[sb.box] = var
    return var


def _misread(
    model: "cp_model.CpModel",
    producer: "_BoxVars",
    consumer: "_BoxVars",
    reads: "TileReads",
    tiling_index: dict[Box, "cp_model.IntVar"],
) -> Optional[Union["cp_model.IntVar", Literal[True]]]:
    """Whether ``consumer`` reads ``producer`` out of step with its tiles under
    the tilings their divisions choose: ``None`` if never, ``True`` if always,
    else a literal tied to the pair.

    Only a pair of tilings on one nest is asked, since only such a pair can
    share a stretch; any other pair counts as in step.
    """
    p_tilings, c_tilings = _tilings(producer), _tilings(consumer)
    one_nest = [
        (a, b)
        for a in p_tilings
        for b in c_tilings
        if not a.is_untiled and not b.is_untiled and a.level_counts == b.level_counts
    ]
    bad = {(a, b) for a, b in one_nest if not reads.aligned(a, b)}
    if not bad:
        return None
    if len(bad) == len(one_nest):
        return True
    lit = model.new_bool_var(f"misread_tiles_{producer.name}_{consumer.name}")
    model.add_allowed_assignments(
        [
            _tiling_index(model, producer, p_tilings, tiling_index),
            _tiling_index(model, consumer, c_tilings, tiling_index),
            lit,
        ],
        [
            (i, j, int((a, b) in bad))
            for a, i in p_tilings.items()
            for b, j in c_tilings.items()
        ],
    )
    return lit


def _chose_a_tiling(buffer: Box) -> bool:
    return (
        buffer.chosen_division is not None
        and not buffer.core_divisions[buffer.chosen_division].tiling.is_untiled
    )


def _op_readers(
    children_of: _Children, box: Box
) -> list[tuple[Box, list[tuple[int, int]]]]:
    """``box``'s consumers that are operations. A relayout copy lists the
    buffer it would copy as its parent too, but it is an option the solve may
    leave unused, not a reader the buffer has to serve."""
    return [
        (child, pairs)
        for child, pairs in children_of.get(box, [])
        if not isinstance(child, Relayout)
    ]


# TODO: replace the synthetic copy slots with variable lifetime bounds, so a
# cut's copy op gets a position of its own instead of a slot reserved after
# every op.
class _Slots:
    """Time in the placement model: op ``t`` writes in slot ``2 * t`` and the
    copy op a cut inserts right after it runs in slot ``2 * t + 1``."""

    @staticmethod
    def write_slot(time: int) -> int:
        return 2 * time

    @staticmethod
    def end_slot(end_time: int) -> int:
        """The slot form of an exclusive end: the last use's own slot, plus one."""
        return 2 * end_time - 1

    @staticmethod
    def horizon(tensors: dict[Box, "_BoxVars"]) -> int:
        """A slot no lifetime reaches: past the last buffer's end and one copy."""
        return max(_Slots.end_slot(sb.end_time) for sb in tensors.values()) + 2


def _gate_divisions(model, compatible, src_div, dst_div, enforce_lit) -> None:
    """Enforce, when ``enforce_lit`` is true, that ``(src_div, dst_div)`` is
    one of the ``compatible`` (i, j) pairs. With no compatible pairs the
    relation is unsatisfiable, so ``enforce_lit`` is forced false."""
    if not compatible:
        model.Add(enforce_lit == 0)
        return
    # Let CP-SAT encode the relation as a table, instead of introducing a
    # Boolean and two implications for every compatible pair on every edge.
    model.add_allowed_assignments([src_div, dst_div], compatible).only_enforce_if(
        enforce_lit
    )


def _table_entries(model: "cp_model.CpModel") -> int:
    """The entries of the model's look-up constraints: each element constraint's
    list and each table constraint's rows (``CPSAT_TABLE_ENTRIES``)."""
    entries = 0
    for ct in model.proto.constraints:
        if ct.has_element():
            entries += len(ct.element.exprs)
        elif ct.has_table():
            # The rows one after another, one value per column.
            entries += len(ct.table.values) // max(len(ct.table.exprs), 1)
    return entries


class _BoxVars:
    """The CP-SAT variables the solve creates for one :class:`Box`, and the
    pieces of the model that depend on the box alone, so the solver methods
    take one record per box instead of a box shadowed by a ``name -> {var}``
    dict.

    The box spans ``[box.start_time, box.end_time)``; the variables encode
    where (``offset``) and whether (``in_buffer``) it resides in LX.
    ``merge_vars`` maps each in-place parent to the merge bool for that
    parent->this edge.

    A box with no candidate divisions is *placement-only*: its core division
    is fixed upstream, so its footprint is the constant size (which the 2D
    no-overlap and capacity constraints accept wherever a var would go) and
    there is no division to choose. Every division-aware piece below is then a
    no-op or a fixed-size answer. A box with candidate divisions also gets the
    variables for its chosen division (``division``), the per-core footprint
    that division implies (``eff_size``) and its total core usage (``cores`` =
    ``cores_used``, including any reduction-axis split), and with them the
    slicing-match residency gate, the division gate on an in-place merge and
    the edge-counted spill cost. Branching here is what lets ``solve`` and its
    helpers serve both entry points unchanged.

    The solve works in alignment-sized units, so every offset it picks is
    aligned: ``size_units`` is the box's size in them, and every size below is
    in them but the one :meth:`per_core_size` names.

    CP-SAT variables must be created against a model, so the record takes the
    model and the unit capacity ``M`` and creates only the variables, in one
    fixed order per box; the constraints tying them together are added by the
    solver methods."""

    def __init__(
        self,
        box: Box,
        model: "cp_model.CpModel",
        capacity_units: int,
        alignment: int,
    ) -> None:
        self.box = b = box
        self.model = m = model
        M = capacity_units
        self.name = b.name
        self.start_time = b.start_time
        self.end_time = b.end_time
        self.size_units = ceil_div(b.size, alignment)

        self.in_buffer = m.new_bool_var(f"in_buffer_{b.name}")
        # offset domain [0, M-1]; the resident => offset+eff_size<=M bound is
        # added in the in-place relaxation pass.
        self.offset = m.new_int_var(0, max(0, M - 1), f"off_{b.name}")
        # Fixed footprint -- no division to pick, so a constant stands in for
        # the joint solver's eff_size var.
        self.eff_size: object = self.size_units
        # Units a copy of the full buffer moves to HBM, a constant here; the
        # joint model makes it follow the division when an uneven tiling
        # pads the buffer (:meth:`padded_size`).
        self.copy_size: object = self.size_units
        # Nothing to parallelise without candidate divisions; ``solve`` skips
        # the parallelism step when no buffer offers a core-usage term.
        self.cores: Any = None
        self.merge_vars = {
            edge.parent: m.new_bool_var(f"merge_{edge.parent.name}_{b.name}")
            for edge in b.in_place
        }
        self.core_cost: Any = None
        # Relayout state (populated only by the joint model; kept here so
        # every solver method can iterate uniformly). Per parent this buffer
        # could read through a relayout copy: the (served literal, copy record)
        # pairs minted in constrain_residency. A served literal means "this
        # consumer reads the parent from that copy", which pins the division
        # pair and requires the copy resident.
        self.relayout_reads: dict[Box, list[tuple[Any, _BoxVars]]] = {}
        # For a relayout copy only: the record of the box it copies, when that
        # box is in this solve (``_relayout_copies``), and the served literals
        # of the consumer edges it can carry, filled by the sources'
        # constrain_residency and consumed by _constrain_relayout_copies ("a
        # resident copy serves someone").
        self.source: Optional[_BoxVars] = None
        self.serves: list[Any] = []
        # The (start, end) in slots the placement model gave this buffer's box,
        # set by ``_add_no_overlap_2d``.
        self.slot_span: Optional[tuple[_Bound, _Bound]] = None
        # Tiling variables. ``_add_tiling`` sets all but ``end`` on a buffer
        # with core divisions, and only when the menus offer a tiling; they
        # stay ``None``/empty otherwise.
        # Id of the loop nest the chosen division runs in, one id per distinct
        # ``tiling.level_counts``; 0 is the untiled nest.
        self.loop_id: Optional[cp_model.IntVar] = None
        # True iff ``loop_id != 0``: the op runs tile by tile.
        self.tiled: Optional[cp_model.IntVar] = None
        # True iff the op is tiled and some reader does not share its nest, so
        # a copy op writes each tile out to the full buffer in HBM. The
        # objective charges each cut.
        self.cut: Optional[cp_model.IntVar] = None
        # True iff the chosen division tiles a reduction (K) axis; ``None`` where
        # no division does. A K-tiled op is always cut: its readers read the
        # accumulator, which is complete only after the loop.
        self.k_tiled: Optional[cp_model.IntVar] = None
        # Slot at which this op's nest finishes: right after its own write
        # (plus one slot for the copy when cut), or the end of the next op's
        # nest when the two are joined in one nest. ``None`` marks an op that
        # cannot be tiled.
        self.nest_end: Optional[cp_model.IntVar] = None
        # Slot at which this op's nest begins: its own write, or the previous
        # op's ``nest_start`` when the two are joined. ``None`` as for
        # ``nest_end``.
        self.nest_start: Optional[cp_model.IntVar] = None
        # Per reader: true iff the reader takes the copied-out full buffer from
        # HBM instead of this buffer's tile. That waives the division match a
        # resident buffer owes the reader and lets it free LX before the read.
        self.via_full: dict[Box, cp_model.IntVar] = {}
        # Slot at which the buffer frees its LX space, set by
        # ``_add_lifetime_ends`` when a tiling can change its lifetime: a tiled
        # buffer can free early, and one read inside a nest stays to its end.
        self.end: Optional[cp_model.IntVar] = None
        # Slot at which an input clone starts holding its LX space, set by
        # ``_add_lifetime_ends`` when a tiled op reads it: a clone hoisted to
        # the nest entry is written before the nest's first op.
        self.start: Optional[cp_model.IntVar] = None
        if b.core_divisions:
            self._add_division_vars()

    def _add_division_vars(self) -> None:
        b = self.box
        m = self.model

        # Per-core LX footprint under each division: the output partition AND any
        # coarse tiling shrink it (a tiled op keeps only one tile resident at a
        # time), mirroring ``Box.min_footprint``. Pricing tiling
        # here is what lets the residency objective prefer a tiled candidate.
        per_core = [self.per_core_size(i) for i in range(len(b.core_divisions))]
        # Total cores the op runs on under each division -- includes any
        # reduction-axis split, so a reduction-parallel division counts its full
        # parallelism (``output_partition`` alone would score it as 1 core).
        cores_used = [cd.cores_used for cd in b.core_divisions]
        # Balance heuristic: the sum of squared per-axis split factors. For a
        # fixed core count (product of the factors, held at the parallelism
        # optimum) this is smallest when the split is spread across more axes
        # with smaller factors, so minimizing it favours a balanced division
        # over one that hammers a single axis (e.g. 2x2 over 4x1, both four
        # cores).
        core_cost = [
            sum(split**2 for split in cd.splits.values()) for cd in b.core_divisions
        ]
        self.cores_used = cores_used
        if len(b.core_divisions) == 1:
            # Nothing to choose: bind every division-derived quantity as a
            # constant instead of an element lookup on a fixed index. Every
            # relayout copy is such a buffer, and with hundreds of them the
            # free eff_size/cores/core_cost/split integers (domains up to a few
            # thousand) behind one-entry elements made CP-SAT's presolve scale
            # super-linearly in the copy count: 40 s at 160 copies, past the
            # 120 s limit at 312, on the 304-op spyre_attn decode graph.
            self.division = m.new_constant(0)
            self.eff_size = per_core[0]
            self.core_cost = core_cost[0]
            self.cores = cores_used[0]
            only = b.core_divisions[0]
            self.cp_core_divs = {
                key: only.splits.get(key, 1) for key in Sym.core_divs(b)
            }
            self.cp_core_divs_raw = {key: [v] for key, v in self.cp_core_divs.items()}
            self.cp_tile_counts = {
                key: only.tiling.count_for(key) for key in Sym.tile_counts(b)
            }
            self.cp_tile_counts_raw = {
                key: [v] for key, v in self.cp_tile_counts.items()
            }
            self.cp_paddings = {
                dim: b.padding(dim, only.tiling) for dim in Sym.paddings(b)
            }
            self.cp_paddings_raw = {dim: [v] for dim, v in self.cp_paddings.items()}
            self.copy_size = self.padded_size(only.tiling)
            true, false = m.new_constant(1), m.new_constant(0)
            self.division_is = lambda i: true if i == 0 else false
            return
        self.division = m.new_int_var(0, len(b.core_divisions) - 1, f"div_{b.name}")
        self.eff_size = m.new_int_var(0, max(per_core), f"eff_size_{b.name}")
        self.core_cost = m.new_int_var(0, max(core_cost), f"core_cost_{b.name}")
        self.cores = m.new_int_var(min(cores_used), max(cores_used), f"occ_{b.name}")

        cp_core_divs: dict = {}
        cp_core_divs_raw: dict = {}
        for key, symbol in Sym.core_divs(b).items():
            assert isinstance(symbol, sympy.Symbol)
            raw = [cd.splits.get(key, 1) for cd in b.core_divisions]
            cp_var = m.new_int_var(1, config.sencores, f"{symbol.name}")
            m.add_element(self.division, raw, cp_var)
            cp_core_divs[key] = cp_var
            cp_core_divs_raw[key] = raw

        self.cp_core_divs = cp_core_divs
        self.cp_core_divs_raw = cp_core_divs_raw

        # The coarse-tiling counts, tied to the division index the same way:
        # each candidate division carries its own tiling.
        cp_tile_counts: dict = {}
        cp_tile_counts_raw: dict = {}
        for key, symbol in Sym.tile_counts(b).items():
            raw = [cd.tiling.count_for(key) for cd in b.core_divisions]
            cp_var = m.new_int_var(min(raw), max(raw), symbol.name)
            m.add_element(self.division, raw, cp_var)
            cp_tile_counts[key] = cp_var
            cp_tile_counts_raw[key] = raw

        self.cp_tile_counts = cp_tile_counts
        self.cp_tile_counts_raw = cp_tile_counts_raw

        # How far an uneven tiling runs the op past the device extent, tied to
        # the division index the same way. The padding, not the padded extent:
        # it is what the cost model's term reads (``Box.padding``).
        cp_paddings: dict = {}
        cp_paddings_raw: dict = {}
        for dim, symbol in Sym.paddings(b).items():
            raw = [b.padding(dim, cd.tiling) for cd in b.core_divisions]
            cp_var = m.new_int_var(min(raw), max(raw), symbol.name)
            m.add_element(self.division, raw, cp_var)
            cp_paddings[dim] = cp_var
            cp_paddings_raw[dim] = raw

        self.cp_paddings = cp_paddings
        self.cp_paddings_raw = cp_paddings_raw

        # The full buffer's units under each division: an uneven tiling pads it,
        # and a copy of it out to HBM moves the padding too (_cut_traffic_terms).
        sizes = [self.padded_size(cd.tiling) for cd in b.core_divisions]
        if min(sizes) == max(sizes):
            self.copy_size = sizes[0]
        else:
            self.copy_size = m.new_int_var(
                min(sizes), max(sizes), f"copy_size_{b.name}"
            )
            m.add_element(self.division, sizes, self.copy_size)

        # tie per-core footprint (output split only) and total core usage to the
        # chosen division index
        m.add_element(self.division, per_core, self.eff_size)
        m.add_element(self.division, cores_used, self.cores)
        m.add_element(self.division, core_cost, self.core_cost)

        self.division_is = cache(self._division_is)

    def _division_is(self, i: int) -> Any:
        """The literal ``division == i`` (both directions enforced)."""
        lit = self.model.new_bool_var(f"div_{self.name}_is_{i}")
        self.model.add(self.division == i).only_enforce_if(lit)
        self.model.add(self.division != i).only_enforce_if(lit.Not())
        return lit

    # ------------------------------- sizes --------------------------------
    def per_core_size(self, division: int) -> int:
        """:meth:`Box.per_core_size` as this model has always computed it, which
        mixes units: ``size_units`` divided down on an evenly tiled division, but
        the box's ``tile_sizes`` entry, which is in bytes, on an unevenly tiled
        one. The model has priced an uneven tile's footprint in bytes since
        uneven tilings were added; it is kept so the solve, and so the plan, do
        not change while the model moves onto the graph."""
        cd = self.box.core_divisions[division]
        if cd.tiling in self.box.tile_sizes:
            return ceil_div(self.box.tile_sizes[cd.tiling], cd.output_partition)
        return ceil_div(
            self.size_units, cd.output_partition * cd.tiling.output_tile_count
        )

    def padded_size(self, tiling: TileSpec) -> int:
        """:meth:`Box.padded_size` in units: ``size_units`` grown along each dim
        ``tiling`` pads, rounded up."""
        size = self.size_units
        for dim, (_, device) in self.box.padded_extents.items():
            padded = self.box.padded_extent(dim, tiling)
            if padded != device:
                size = ceil_div(size * padded, device)
        return size

    # -- producer/consumer edges (none when the division is fixed) --
    @property
    def parents(self) -> list[DataEdge]:
        return self.box.parents() if self.box.core_divisions else []

    # ------------------------------ residency ------------------------------
    def spill_cost(self) -> int:
        """Differential HBM traffic a spill adds over residency: the reads
        residency would have served from LX plus the producer's write, which
        residency turns into a free LX write. A graph input has no producer write
        to save; a graph output's write-out is unavoidable either way, so it too
        cancels. Both cases are exactly ``boundary != Intermediate`` -- for a
        box with no candidate divisions, whose boundary the placement path
        does not track, ``first_use_is_read`` marks the same distinction for
        inputs.

        The reads residency serves are ``residency_reads``: each read once per
        time it is transferred over its loop nest, without an input's clone-in,
        which pinning cannot avoid."""
        b = self.box
        is_intermediate = (
            b.boundary == BufferType.Intermediate
            if b.core_divisions
            else not b.first_use_is_read
        )
        reads_served = b.residency_reads
        # TODO(#7242): a spilled K-tiled partial result is written once per
        # trip, ``T`` times, but this prices one write. So under the ladder a K
        # tiling looks ``T - 1`` writes cheaper than it is.
        return (reads_served + (1 if is_intermediate else 0)) * self.size_units

    def constrain_residency(self, model, kids, bufs, copies) -> None:
        """Slicing-consistency gate: a resident box's division must match
        *every* consumer's division under the edges' ``division_pairs``, or
        the consumer must read it through a resident relayout copy. A
        placement-only box may always reside, so it has no gate.

        ``via_full`` exempts a consumer that reads this box's copied-out
        full buffer: that buffer is in HBM, so the consumer puts no demand on
        how the tile is sliced.

        This is the part of residency that genuinely depends on the solver's
        free variables, so it stays here as a constraint. The precomputable
        parts -- having no LX reader at all, or a consumer with no compatible
        pair -- are decided by the allocator and arrive as ``read_count`` /
        ``residency_reason``. A consumer with no compatible pair still lands
        correctly if it slips through: ``_gate_divisions`` forces ``in_buffer``
        false when the pair list is empty.

        ``copies`` maps a relayout group key to the record of its
        ``Relayout``. For each consumer edge with priced candidates
        on a group that has a copy in this solve, a *served* literal says "the
        consumer reads this box from that copy": it pins the division pair
        to one the candidates list (``_gate_divisions`` over the group's
        pairs) and requires the copy resident. The gate then relaxes to
        "match or served". The served literals are recorded on the consumer
        (``relayout_reads``) for extraction and on the copy's tally for the
        "a resident copy serves someone" constraint."""
        if not self.box.core_divisions:
            return
        for child, compatible in kids:
            child_w = bufs[child]
            served: list = []
            by_group: dict[tuple[str, int], list] = {}
            read = child.read_of(self.name)
            for candidate in () if read is None else read.relayouts:
                if candidate.group_key in copies:
                    by_group.setdefault(candidate.group_key, []).append(candidate)
            for key, candidates in sorted(by_group.items()):
                copy_w = copies[key]
                lit = model.new_bool_var(f"served_{self.name}__{child.name}__g{key[1]}")
                _gate_divisions(
                    model,
                    [(c.source_division, c.consumer_division) for c in candidates],
                    self.division,
                    child_w.division,
                    lit,
                )
                model.add_implication(lit, copy_w.in_buffer)
                served.append(lit)
                child_w.relayout_reads.setdefault(self.box, []).append((lit, copy_w))
                copy_w.serves.append(lit)
            # A consumer outside this tiled box's nest reads the copied-out
            # full buffer in HBM, not the tile, so its edge puts no division
            # demand on the tile (``via_full``; None when it cannot be tiled).
            exempt = self.via_full.get(child)
            if not served and exempt is None:
                _gate_divisions(
                    model, compatible, self.division, child_w.division, self.in_buffer
                )
                continue
            match_lit = model.new_bool_var(f"match_{self.name}__{child.name}")
            _gate_divisions(
                model, compatible, self.division, child_w.division, match_lit
            )
            ways = [match_lit, *served]
            if exempt is not None:
                ways.append(exempt)
            model.add_bool_or(ways).only_enforce_if(self.in_buffer)

    def constrain_merge(self, model, parent: "_BoxVars", edge) -> None:
        """An active merge means the child reuses the parent's exact per-core
        storage, so their chosen divisions must have equal per-core footprints
        and must induce the same per-core slicing of that storage (the
        in-place edge's ``division_pairs``; no pairs => merge forbidden).
        Nothing extra when the division is fixed:
        ``_check_in_place_relationships`` already checks the child fits in the
        parent's slot."""
        if not self.box.core_divisions:
            return
        model.add(self.eff_size == parent.eff_size).OnlyEnforceIf(edge)
        read = next(e for e in self.box.in_place if e.parent is parent.box)
        _gate_divisions(
            model,
            read.division_pairs or (),
            parent.division,
            self.division,
            edge,
        )

    # ------------------------------- extract -------------------------------
    def footprint(self, solver: "cp_model.CpSolver") -> int:
        if not self.box.core_divisions:
            return self.size_units
        return self.per_core_size(solver.Value(self.division))

    def decision_variables(self) -> list:
        """The CP-SAT variables that define this box's plan. The LX offset is
        left out: no objective prices an address, so every legal shift of a
        resident box would read as a tie."""
        served = [lit for reads in self.relayout_reads.values() for lit, _ in reads]
        division = [self.division] if self.box.core_divisions else []
        return [self.in_buffer, *self.merge_vars.values(), *served, *division]


@dataclass
class OrToolsModel:
    """One graph's CP-SAT model (:meth:`OrToolsFamily.encode`): the model and
    each box's variable record, in ``graph.boxes`` order, which is the order
    the records create their variables in, with what the solve stages read."""

    cp: "cp_model.CpModel"
    vars: dict[Box, _BoxVars]
    # The boxes barred from LX before the solve, with why: pinned non-resident.
    forced: dict[Box, str]
    children: _Children
    # Group key -> the record of that group's relayout copy.
    copies: dict[tuple[str, int], _BoxVars]
    # Tile counts, so the last stage can prefer the coarsest tiling.
    tile_terms: list
    # The card's cost of the graph, for a joint solve; None to rank by HBM
    # traffic (the ladder).
    cost: sympy.Expr | None
    # The solver holding the plan, set by :meth:`OrToolsFamily.solve`.
    solution: Optional["cp_model.CpSolver"] = None


class OrToolsFamily:
    """Joint core-division + LX placement via an OR-Tools CP-SAT search
    (``config.layout_solver == "cpsat"``). See the module docstring for the
    model (joint division, slicing-match residency gate, 2D no-overlap with
    in-place lifetime shortening) and the lexicographic objective
    (residency, then parallelism, then division balance).

    A plan is three steps over the family's graph: :meth:`encode` builds the
    model, :meth:`solve` runs its stages, and :meth:`read_back` writes the
    plan onto the boxes. Single-use: construct a fresh one for each graph.
    """

    #: The objective the last joint solve minimized (``Hardware.cost`` of its
    #: graph), for the cost-expression dump; None when it had none.
    cost_expr: sympy.Expr | None = None

    @classmethod
    def decides_lx_relayouts(cls) -> bool:
        return True

    @classmethod
    def generates_divisions(cls) -> bool:
        return False

    @classmethod
    def chooses_tilings(cls) -> bool:
        return True

    @classmethod
    def tilings_from_menu(cls) -> bool:
        return True

    @classmethod
    def ranks_auto_tilings_by_cost(cls) -> bool:
        return False

    def __init__(
        self,
        graph: SpyreOptimizationGraph,
        time_limit_seconds: Optional[float] = None,
        bottom_justify: bool = True,
    ) -> None:
        if cp_model is None:
            raise ImportError(
                "The 'cpsat' layout solver requires the 'ortools' package, which "
                f"could not be imported ({_CP_MODEL_IMPORT_ERROR or 'not installed'}). "
                "Install it with 'pip install ortools' "
                "or select a different layout_solver (e.g. 'firstfit')."
            )
        self.graph = graph
        self.buffers: list[Box] = list(graph.boxes)
        self.limit = graph.capacity
        self.alignment = graph.hardware.alignment
        # What the last solve cost and returned, for the cost-expression dump.
        # Here rather than on the base class: this is the only solver that
        # reports it, and the allocator reads it with a default, so the base
        # contract does not change. Empty until a solve, so a reader can tell
        # "not recorded" from "no solve".
        self.last_solve_stats: dict = {}
        # What the last cost solve added to ``cost_expr``, in ns (see
        # ``off_expression_ns``).
        self._off_expression: dict[str, float] = {}
        # The solver works in alignment-sized units so every offset it picks is
        # automatically aligned; plan_layout scales sizes/offsets in and out.
        self._capacity_units = self.limit // self.alignment
        self._time_limit_seconds = (
            config.cpsat_time_limit_seconds
            if time_limit_seconds is None
            else time_limit_seconds
        )
        self._bottom_justify = bottom_justify

    def off_expression_ns(self) -> dict[str, float]:
        """The cut copies' HBM traffic, in ns, that the last cost solve added to
        ``cost_expr`` for the plan it chose. Empty when it added none."""
        return dict(self._off_expression)

    def score_ns(self) -> Optional[float]:
        """None: this engine minimizes ``cost_expr`` itself."""
        return None

    def plan_layout(self) -> list[Box]:
        """Place buffers on their already-fixed core divisions (placement-only).

        Same model as :meth:`plan_layout_and_core_divisions` minus the joint
        division choice: each buffer's footprint is its ``size``, so there is no
        slicing gate on residency and no parallelism step -- the solve reduces
        to minimising HBM traffic under the 2D no-overlap with in-place reuse.
        Dispatch is per buffer and keys on whether it carries candidate
        divisions, so a box with an empty candidate list is placed here rather
        than divided."""
        return self._plan(None)

    def plan_layout_and_core_divisions(self) -> list[Box]:
        """Jointly choose each buffer's core division and its LX placement.

        The full model described in the module docstring. Every buffer must
        carry enumerated candidate divisions; the chosen index is written back
        to ``chosen_division`` for the allocator to commit."""
        cost_expr = self.cost_expr = self.graph.hardware.cost(self.graph)
        buffers = self.buffers
        assert all(len(b.core_divisions) != 0 for b in buffers), (
            "All buffers must have at least 1 valid core division"
        )
        if COUNTERS.enabled:
            COUNTERS.bump(
                CPSAT_DIVISION_CANDIDATES, sum(len(b.core_divisions) for b in buffers)
            )
        return self._plan(cost_expr)

    def _plan(self, cost_expr: sympy.Expr | None) -> list[Box]:
        if not self.buffers:
            return []
        model = self.encode(cost_expr)
        self.solve(model)
        self.read_back(model)
        return list(self.buffers)

    def encode(self, cost_expr: sympy.Expr | None = None) -> OrToolsModel:
        """Build the CP-SAT model of the graph's boxes, ranked by ``cost_expr``
        when one is given and by HBM traffic otherwise."""
        buffers = self.buffers
        assert all(b.address is None for b in buffers), (
            "Buffers cannot be previously or partially planned"
        )

        _check_in_place_relationships(buffers)

        # Declarative exclusion, shared with every other solver: whatever the
        # allocator barred (each buffer's ``residency_reason``), plus the
        # no-LX-reader and capacity checks. Unlike the gap solvers -- which
        # ``partition`` these out -- we still hand the barred buffers to the
        # model (they must stay available for slicing matching and in-place
        # chains) but pin them non-resident below, so we only need the reasons.
        self.graph.record_exclusions(lift_untiled_bar=self.tilings_from_menu())
        forced = {b: b.spill_reason for b in buffers if b.spill_reason is not None}

        model = cp_model.CpModel()
        tensors = {
            b: _BoxVars(b, model, self._capacity_units, self.alignment) for b in buffers
        }
        children_of = self._get_children(tensors)
        # Relayout copies are ordinary buffers to the placement model (the
        # in-place relaxation and its 2D no-overlap need nothing special); the
        # residency gate and the coupling below reference them by group.
        copies = self._relayout_copies(tensors)
        self._add_tiling(model, tensors, children_of)
        self._add_lifetime_ends(model, tensors, children_of)
        self._add_inplace_relaxation(model, tensors)
        self._add_core_division(model, tensors, children_of, forced, copies)
        self._constrain_relayout_copies(model, copies)
        tile_terms = self._tile_count_terms(model, tensors)
        return OrToolsModel(
            model, tensors, forced, children_of, copies, tile_terms, cost_expr
        )

    def read_back(self, model: OrToolsModel) -> None:
        """Write the plan :meth:`solve` found onto the boxes: each decision
        still ``None`` (``_extract``), and every box's ``spill_reason``."""
        assert model.solution is not None, "read_back before solve"
        self._extract(model.solution, model.vars)

        # Surface a drop cause for every spilled buffer: the pre-solve forced
        # reason when we have one, the untiled bar when the op stayed untiled,
        # otherwise the solver chose to spill it.
        for b in model.vars:
            reason = model.forced.get(b)
            if reason is None and not _chose_a_tiling(b):
                reason = b.untiled_bar
            b.spill_reason = (
                (reason or _SOLVER_CHOSE_SPILL) if b.address is None else None
            )

    # ------------------------------------------------------------------
    # Model build + solve
    # ------------------------------------------------------------------
    def _is_unique_solution(
        self,
        model: "cp_model.CpModel",
        solver: "cp_model.CpSolver",
        tensors: dict[Box, _BoxVars],
    ) -> bool:
        """Whether the optimum ``solver`` holds is the only one over the plan's
        decision variables (residency, merges, served relayouts and division,
        not placement). False when a different plan costs the same to within one
        unit of the objective, or when the probe ends without proving either
        way. The objective is in ``COST_SCALE`` units, so one unit is 1/1024 ns.
        """
        decision = [v for sb in tensors.values() for v in sb.decision_variables()]
        probe = model.clone()
        differs = []
        for var in decision:
            lit = probe.new_bool_var(f"differs_{var.name}")
            probe.add(var != solver.Value(var)).only_enforce_if(lit)
            differs.append(lit)
        probe.add_bool_or(differs)

        probe_solver = cp_model.CpSolver()
        probe_solver.parameters.copy_from(solver.parameters)

        # Only a probe run to completion proves anything, so it has no time
        # limit: OPTIMAL gives the runner-up's cost, INFEASIBLE means no other plan.
        probe_solver.parameters.max_time_in_seconds = float("inf")
        status = probe_solver.Solve(probe)
        if status == cp_model.INFEASIBLE:
            return True  # no other plan exists at all
        if status != cp_model.OPTIMAL:
            return False  # probe ran out of time we cannot prove uniqueness
        best, runner_up = solver.ObjectiveValue(), probe_solver.ObjectiveValue()
        if round(runner_up) <= round(best):
            # A different plan costs the same to within 1 unit, 1/COST_SCALE ns.
            return False
        return True  # another plan was found that is worse than the best one

    def _minimize_cost_expr(
        self,
        model: "cp_model.CpModel",
        solver: "cp_model.CpSolver",
        tensors: dict[Box, _BoxVars],
        cost_expr: sympy.Expr,
        extra_ns: Optional["cp_model.LinearExprT"] = None,
    ) -> Optional["cp_model.CpSolverStatus"]:
        """Minimize ``cost_expr``, lowered onto the model from tables, plus
        ``extra_ns`` (a term already built on the model). An expression the
        tables refuse raises ``TableLoweringError``; with
        ``config.cpsat_table_lowering_fallback`` on it returns ``None`` instead,
        and the caller solves by the ladder."""
        sym_map = {}
        buffer_map = {}
        for t in tensors.values():
            sym_map[Sym.is_lx(t.name).name] = t.in_buffer
            if not t.box.core_divisions:
                continue
            # The division index itself, and the record behind it for the
            # KroneckerDelta lowering (a table over candidates, e.g. the
            # relayout price, selects by identity rather than by split shape).
            sym_map[Sym.division(t.name).name] = t.division
            sym_map[f"_division_of_{Sym.division(t.name).name}"] = t

            product = []
            for key, symbol in Sym.core_divs(t.box).items():
                assert isinstance(symbol, sympy.Symbol)
                sym_map[symbol.name] = t.cp_core_divs[key]
                buffer_map[symbol.name] = (t, t.cp_core_divs_raw[key])
                product.append(symbol.name)
            product.sort()
            symbol = sympy.Symbol("_product_" + "_".join(product))
            sym_map[symbol.name] = t.cores
            buffer_map[symbol.name] = (t, t.cores_used)

            for key, symbol in Sym.tile_counts(t.box).items():
                sym_map[symbol.name] = t.cp_tile_counts[key]
                buffer_map[symbol.name] = (t, t.cp_tile_counts_raw[key])
            for dim, symbol in Sym.paddings(t.box).items():
                sym_map[symbol.name] = t.cp_paddings[dim]
                buffer_map[symbol.name] = (t, t.cp_paddings_raw[dim])

        try:
            cp_cost = lower_cost_with_tables(
                model, sym_map, buffer_map, cost_expr, cap=config.cpsat_table_cap
            )
            if extra_ns is not None:
                # The tables count COST_SCALE units per ns.
                cp_cost = cp_cost + COST_SCALE * extra_ns
            if not isinstance(cp_cost, (int, float)):
                # if the cost is non-constant, we minimize it
                # if the cost is constant, we use any solution
                model.minimize(cp_cost)
            status = self._solve_and_record(solver, model, objective=True)
            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                raise SolveError(
                    f"CP-SAT returned {solver.StatusName(status)} without a plan "
                    f"after {solver.WallTime():.2f}s"
                )
            if (
                config.enable_uniqueness_check
                and status == cp_model.OPTIMAL
                and not self._is_unique_solution(model, solver, tensors)
            ):
                logger.warning(
                    "[CP-SAT layout solver] CP-SAT cannot prove uniqueness of the "
                    "optimal solution"
                )
            return status
        except TableLoweringError as exc:
            # The tables refused the expression: a table past
            # ``config.cpsat_table_cap``, or a node with no lowering. By default
            # that fails the compile. With
            # ``config.cpsat_table_lowering_fallback`` on, the caller solves by
            # the ladder instead: ``lower_cost_with_tables`` left the model as
            # it was.
            if not config.cpsat_table_lowering_fallback:
                raise
            node = "none named" if exc.node is None else str(exc.node)
            if len(node) > 500:
                node = node[:500] + "..."
            logger.warning(
                "[CP-SAT layout solver] the table lowering refused the cost "
                "objective: %s (node: %s). config.cpsat_table_lowering_fallback "
                "(CPSAT_TABLE_LOWERING_FALLBACK=1) is on, so this solve falls "
                "back to the ladder objective, which prices no relayout",
                exc.reason,
                node,
            )
            self.last_solve_stats = {
                "status": "TABLE_LOWERING_REFUSED",
                "error": str(exc),
                "objective_used": False,
            }
            return None
        except (RuntimeError, TypeError, ValueError) as exc:
            logger.warning(
                "[CP-SAT layout solver] cannot linearize the sympy expr: %s", exc
            )
            if not config._cpsat_warn_on_cost_expr:
                raise
            # The objective could not be lowered. A fallback solve follows and
            # records over this with ``objective_used`` False; this entry stands
            # only if no fallback runs, and says why.
            self.last_solve_stats = {
                "status": "NOT_LINEARIZABLE",
                "error": str(exc),
                "objective_used": False,
            }
            return None

    def _add_tiling(
        self,
        model: "cp_model.CpModel",
        tensors: dict[Box, _BoxVars],
        children_of: _Children,
    ) -> None:
        """The loop nests the chosen tilings form, as solver variables on the
        buffers (``loop_id``, ``tiled``, ``cut``, ``via_full``, ``nest_end``).

        One bool per buffer is true when that buffer is a coarse-tiling *cut*.

        A cut is a tiled op whose value has to be published into a full-sized
        buffer because some consumer sits outside its loop nest -- the
        ``kind="copy_out"`` classification the lowering makes
        later, expressed over the solver's own division variables so it can be
        ranked *while* the tiling is being chosen rather than discovered after.

        Each candidate's loop nest (:attr:`TileSpec.level_counts`) is interned
        to a small integer id (the untiled nest is always 0, so ``loop_id !=
        0`` means "tiled"), and ``add_element`` ties a buffer's id to its
        chosen division exactly as ``eff_size`` and ``cores`` are already tied.
        Which ops share a nest is decided over op order, not the edge alone:
        see :meth:`_add_tiling_groups`. A consumer that shares its producer's
        nest reads it one tile at a time, so their chosen divisions must be a
        ``division_pairs`` pair, whose views are owned per (tile, core); a
        pair that is not must be split by a cut. A tiled graph output, or a
        tiled buffer with no modelled consumer (one read only by an extern
        kernel), is a cut unconditionally, since its value must reach HBM
        either way.

        The copy op a cut inserts runs right after the tiled op and drains each
        tile into a full-sized HBM buffer, which is what a consumer outside the
        nest then reads (``via_full``). The tile itself stays an ordinary LX
        candidate, read by that copy. The copy walks the op's output and has
        no reduction axis, so a cut tile resides only under a division that
        splits the output alone.

        Adds nothing when no buffer carries a non-empty spec, which is every
        path except the joint solve with ``auto_coarse_tiling`` on, or with
        span-overflow menus (``coarse_tiling.span_overflow_tilings``); the
        tiling variables then stay ``None`` and every method that reads them is
        a no-op.
        """
        UNTILED_ID = 0
        divided = {box: sb for box, sb in tensors.items() if box.core_divisions}
        # Tiled nests take ids from 1; 0 is the untiled nest.
        nest_ids: dict[tuple[int, ...], int] = {}
        for sb in divided.values():
            for cd in sb.box.core_divisions:
                if not cd.tiling.is_untiled:
                    nest_ids.setdefault(cd.tiling.level_counts, len(nest_ids) + 1)
        if not nest_ids:
            return

        max_id = len(nest_ids)
        tiled: dict[Box, cp_model.IntVar] = {}
        for box, sb in divided.items():
            # Map each candidate in the buffer's division menu to its global
            # nest id, so ``loop_id`` follows the division the solve picks.
            ids = [
                UNTILED_ID if cd.tiling.is_untiled else nest_ids[cd.tiling.level_counts]
                for cd in box.core_divisions
            ]
            sb.loop_id = model.new_int_var(0, max_id, f"loop_id_{sb.name}")
            model.add_element(sb.division, ids, sb.loop_id)
            is_tiled = model.new_bool_var(f"tiled_{sb.name}")
            model.add(sb.loop_id != UNTILED_ID).only_enforce_if(is_tiled)
            model.add(sb.loop_id == UNTILED_ID).only_enforce_if(is_tiled.negated())
            sb.tiled = tiled[box] = is_tiled

        groups = self._add_tiling_groups(model, divided, tiled)

        cuts: dict[Box, cp_model.IntVar] = {}
        for box, is_tiled in tiled.items():
            sb = divided[box]
            sb.k_tiled = self._k_tiled_literal(model, sb)
            diffs: list["cp_model.IntVar"] = []
            # A graph output is copied out whatever its consumers do.
            unshareable = box.boundary == BufferType.Output
            seg = groups.segment.get(box)
            for child, pairs in _op_readers(children_of, box):
                # A consumer with no divisions of its own (placement-only), or
                # one an untileable op separates from this buffer, can never
                # share its nest, so reading it is always a cut.
                if seg is None or groups.segment.get(child) != seg:
                    unshareable = True
                    if seg is not None:
                        sb.via_full[child] = is_tiled
                    continue
                d = model.new_bool_var(f"apart_{sb.name}_{child.name}")
                model.add(groups.group[box] != groups.group[child]).only_enforce_if(d)
                model.add(groups.group[box] == groups.group[child]).only_enforce_if(
                    d.negated()
                )
                _gate_divisions(
                    model, pairs, sb.division, divided[child].division, d.negated()
                )
                if sb.k_tiled is not None:
                    model.add_implication(sb.k_tiled, d)
                diffs.append(d)
                # An untiled producer's group id also differs from its
                # consumer's, but there is no full buffer then: the consumer
                # reads the producer itself.
                full = model.new_bool_var(f"via_full_{sb.name}_{child.name}")
                model.add_bool_and([is_tiled, d]).only_enforce_if(full)
                model.add_bool_or([is_tiled.negated(), d.negated()]).only_enforce_if(
                    full.negated()
                )
                sb.via_full[child] = full

            cut = model.new_bool_var(f"cut_{sb.name}")
            if unshareable or not diffs:
                # No modelled consumer that could share the nest: tiled => cut.
                model.add(cut == is_tiled)
            else:
                any_diff = model.new_bool_var(f"anydiff_{sb.name}")
                model.add_max_equality(any_diff, diffs)
                model.add_bool_and([is_tiled, any_diff]).only_enforce_if(cut)
                model.add_bool_or(
                    [is_tiled.negated(), any_diff.negated()]
                ).only_enforce_if(cut.negated())
            sb.cut = cuts[box] = cut
            self._add_partial_reduction_cut_guard(model, sb)

        self._add_nest_ends(model, divided, groups, cuts)
        self._add_nest_starts(model, divided, groups)

    @staticmethod
    def _k_tiled_literal(
        model: "cp_model.CpModel", sb: _BoxVars
    ) -> Optional["cp_model.IntVar"]:
        """The literal "the chosen division tiles a reduction (K) axis", or
        ``None`` when no division on the menu does."""
        flags = [int(not cd.tiling.is_clean) for cd in sb.box.core_divisions]
        if not any(flags):
            return None
        k_tiled = model.new_bool_var(f"k_tiled_{sb.name}")
        model.add_element(sb.division, flags, k_tiled)
        return k_tiled

    @staticmethod
    def _add_partial_reduction_cut_guard(
        model: "cp_model.CpModel", sb: _BoxVars
    ) -> None:
        """A cut tile resides only under a division with no reduction split.

        A split reduction is not realized through HBM: its partial sums are
        combined core to core and the finished slice stays in LX on one core of
        each reduction group. The copy is a pointwise op that reads the tile
        core for core, so no division of its can read that layout.
        """
        menu = sb.box.core_divisions
        if not any(cd.reduction_splits for cd in menu):
            return
        assert sb.cut is not None, "a tileable op has a cut literal"
        copy_reads_it = model.new_bool_var(f"copy_reads_{sb.name}")
        model.add_element(
            sb.division,
            [int(not cd.reduction_splits) for cd in menu],
            copy_reads_it,
        )
        model.add_bool_or([sb.cut.negated(), sb.in_buffer.negated(), copy_reads_it])

    @staticmethod
    def _add_nest_ends(
        model: "cp_model.CpModel",
        divided: dict[Box, _BoxVars],
        groups: _TilingGroups,
        cuts: dict[Box, "cp_model.IntVar"],
    ) -> None:
        """Set ``nest_end`` on every tileable op: the slot its nest ends, after
        the last op joined to it and after that op's copy when it is cut.

        Each run is walked backwards so an op takes its successor's end exactly
        when the two are joined.
        """
        for run in groups.runs:
            last_time = run[-1].uses[0]
            horizon = _Slots.write_slot(last_time) + 2
            following: Optional[_BoxVars] = None
            for box in reversed(run):
                sb = divided[box]
                own = _Slots.write_slot(box.uses[0]) + 1
                end = model.new_int_var(own, horizon, f"nest_end_{sb.name}")
                if following is None:
                    model.add(end == own + cuts[box])
                else:
                    model.add(end == following.nest_end).only_enforce_if(
                        groups.joined[following.box]
                    )
                    model.add(end == own + cuts[box]).only_enforce_if(
                        groups.joined[following.box].negated()
                    )
                sb.nest_end = end
                following = sb

    @staticmethod
    def _add_nest_starts(
        model: "cp_model.CpModel",
        divided: dict[Box, _BoxVars],
        groups: _TilingGroups,
    ) -> None:
        """Set ``nest_start`` on every tileable op: the write slot of the first
        op in its nest. Each run is walked forwards so an op takes its
        predecessor's start exactly when the two are joined."""
        for run in groups.runs:
            first = _Slots.write_slot(run[0].uses[0])
            previous: Optional[_BoxVars] = None
            for box in run:
                sb = divided[box]
                own = _Slots.write_slot(box.uses[0])
                start = model.new_int_var(first, own, f"nest_start_{sb.name}")
                if previous is None:
                    model.add(start == own)
                else:
                    model.add(start == previous.nest_start).only_enforce_if(
                        groups.joined[box]
                    )
                    model.add(start == own).only_enforce_if(
                        groups.joined[box].negated()
                    )
                sb.nest_start = start
                previous = sb

    @staticmethod
    def _add_tiling_groups(
        model: "cp_model.CpModel",
        divided: dict[Box, _BoxVars],
        tiled: dict[Box, "cp_model.IntVar"],
    ) -> _TilingGroups:
        """The loop group each tileable op lands in, as solver variables.

        ``derive_tiling_groups`` fuses only *consecutive* ops that run the same
        non-empty loop nest, so any op between a producer and its consumer that
        does not run it splits them into two nests, whether or not it touches
        their edge. Op order is the solver's own time axis -- an op output's
        ``uses[0]`` is its producing write -- so each pair of adjacent ops gets
        a ``joined`` literal (both run the same non-empty nest) and a running
        group id that steps wherever it fails. Two ops share a nest exactly when
        their group ids agree.

        An op that can never be tiled -- one with only untiled candidates, or
        no op-output buffer in the solve at all -- always breaks the run, so it
        starts a new *segment* instead of a literal.

        ``derive_tiling_groups`` also starts a group at an op that does not read
        some producer of its *stretch* tile by tile (``TileReads``), where the
        stretch is every op since the nest last changed. ``joined`` is false
        there too, although the nest is the same (see :meth:`_misread_breaks`).
        Without that break, a consumer whose only tilings share its producer's
        nest but not its tiles has no plan at all.
        """
        position = {
            box: box.uses[0]
            for box in divided
            if box.uses
            and not box.first_use_is_read
            and not isinstance(box, Relayout)
            and any(not cd.tiling.is_untiled for cd in box.core_divisions)
        }
        group: dict[Box, "cp_model.IntVar"] = {}
        segment: dict[Box, int] = {}
        runs: list[list[Box]] = []
        joined_to_prev: dict[Box, "cp_model.IntVar"] = {}
        # Per op except a run's first: true iff it runs its predecessor's nest,
        # tiled or not.
        same_as_prev: dict[Box, "cp_model.IntVar"] = {}
        tiling_index: dict[Box, "cp_model.IntVar"] = {}
        segments = 0
        prev: Optional[Box] = None
        for box, pos in sorted(position.items(), key=lambda item: item[1]):
            if prev is None or pos != position[prev] + 1:
                group[box] = model.new_constant(0)
                segment[box] = segments
                segments += 1
                runs.append([box])
            else:
                same = model.new_bool_var(f"samenest_{prev.name}_{box.name}")
                loop_id, prev_loop_id = divided[box].loop_id, divided[prev].loop_id
                is_tiled = tiled[box]
                model.add(prev_loop_id == loop_id).only_enforce_if(same)
                model.add(prev_loop_id != loop_id).only_enforce_if(same.negated())
                same_as_prev[box] = same
                breaks = OrToolsFamily._misread_breaks(
                    model, divided, runs[-1], box, same_as_prev, tiling_index
                )
                joined = model.new_bool_var(f"joined_{prev.name}_{box.name}")
                lits = [same, is_tiled, *(brk.negated() for brk in breaks)]
                model.add_bool_and(lits).only_enforce_if(joined)
                model.add_bool_or([lit.negated() for lit in lits]).only_enforce_if(
                    joined.negated()
                )
                var = model.new_int_var(0, len(position), f"tile_group_{box.name}")
                model.add(var == group[prev] + 1 - joined)
                group[box] = var
                segment[box] = segment[prev]
                runs[-1].append(box)
                joined_to_prev[box] = joined
            prev = box
        return _TilingGroups(group, segment, runs, joined_to_prev)

    @staticmethod
    def _misread_breaks(
        model: "cp_model.CpModel",
        divided: dict[Box, _BoxVars],
        run: list[Box],
        box: Box,
        same_as_prev: dict[Box, "cp_model.IntVar"],
        tiling_index: dict[Box, "cp_model.IntVar"],
    ) -> list["cp_model.IntVar"]:
        """One literal per producer in ``run`` (the ops of ``box``'s segment
        before it) that ``box`` may read out of step with its tiles. It is true
        exactly when the producer is in ``box``'s stretch -- every op from the
        producer through ``box`` runs one nest -- and the pair of tilings their
        divisions choose is not read tile by tile (``TileReads``):
        ``derive_tiling_groups`` starts a group at ``box`` then."""
        breaks = []
        # Every read of one parent carries the same ``TileReads``.
        tile_reads = {
            edge.parent: edge.tile_reads
            for edge in box.reads()
            if edge.tile_reads is not None
        }
        for producer, reads in tile_reads.items():
            if producer not in run:
                continue
            misread = _misread(
                model, divided[producer], divided[box], reads, tiling_index
            )
            if misread is None:
                continue
            stretch = [same_as_prev[op] for op in run[run.index(producer) + 1 :]]
            lits = [*stretch, same_as_prev[box]]
            if misread is not True:
                lits.append(misread)
            brk = model.new_bool_var(f"misread_{producer.name}_{box.name}")
            model.add_bool_and(lits).only_enforce_if(brk)
            model.add_bool_or([lit.negated() for lit in lits]).only_enforce_if(
                brk.negated()
            )
            breaks.append(brk)
        return breaks

    def _tile_count_terms(
        self,
        model: "cp_model.CpModel",
        tensors: dict[Box, _BoxVars],
    ) -> list["cp_model.IntVar"]:
        """One int per buffer: the tile count of its chosen division's tiling.

        ``TileSpec.tile_count`` is 1 for the untiled spec, and ``add_element``
        ties it to the buffer's division the way :meth:`_tiling_model` ties
        ``loop_id``. A buffer whose candidates all tile alike (every one
        untiled, or a single division) is left out: its count is a constant
        and cannot move the sum.

        Returns an empty list when nothing carries a choice of tiling, which is
        every path except the joint solve with ``auto_coarse_tiling`` on, or a
        span-overflow menu of several tilings, so the tile-count stage below
        vanishes there.
        """
        terms = []
        for sb in tensors.values():
            divisions = sb.box.core_divisions
            if not divisions:
                continue
            counts = [cd.tiling.tile_count for cd in divisions]
            if min(counts) == max(counts):
                continue
            var = model.new_int_var(min(counts), max(counts), f"tile_count_{sb.name}")
            model.add_element(sb.division, counts, var)
            terms.append(var)
        return terms

    @staticmethod
    def _add_lifetime_ends(
        model: "cp_model.CpModel",
        tensors: dict[Box, _BoxVars],
        children_of: _Children,
    ) -> None:
        """Set ``end``, the slot a buffer stops holding its LX space, on every
        buffer whose lifetime depends on the tiling chosen.

        The untiled graph gives a buffer one lifetime: from its write to its
        last read. Tiling changes that in two ways.

        - A tiled buffer holds one tile. A consumer outside its nest reads the
          copied-out full buffer instead, so only the consumers in the nest keep
          the tile alive, along with the copy op when the buffer is cut.
        - An untiled buffer read by a tiled op is read again on every iteration
          of that op's nest, so it stays alive until the nest ends
          (``buffer_lifetimes`` of the applied graph's program). An input
          clone read by a tiled op may also be hoisted to the nest's entry, so
          its ``start`` reaches back to that op's ``nest_start``.

        Each end is bounded from below only, and each start from above only. A
        longer lifetime can only cost space, so the solve has no reason to pick
        one, and an in-place merge pins its parent's end exactly (see
        :meth:`_add_inplace_relaxation`).
        """
        horizon = _Slots.horizon(tensors)
        for box, sb in tensors.items():
            kids = [tensors[child] for child, _ in _op_readers(children_of, box)]
            read_by_a_nest = [kid for kid in kids if kid.nest_end is not None]
            if sb.nest_end is None and not read_by_a_nest:
                # Neither this buffer nor any reader can be tiled, so no tiling
                # choice can move its end (or start): it keeps its untiled
                # lifetime and ``end`` stays None.
                continue
            untiled_end = _Slots.end_slot(sb.end_time)
            if sb.nest_end is None:
                sb.end = model.new_int_var(untiled_end, horizon, f"end_{sb.name}")
                for kid in read_by_a_nest:
                    # It is read again on every pass of the kid's nest.
                    model.add(sb.end >= kid.nest_end).only_enforce_if(kid.tiled)
                if box.first_use_is_read:
                    # An input clone may be hoisted to the entry of the nest
                    # that reads it, so its slot is held from the nest's start.
                    # Defense in depth: today a resident clone forces its readers
                    # untiled (``_views_for_divs``), so this never binds.
                    untiled_start = _Slots.write_slot(sb.start_time)
                    sb.start = model.new_int_var(0, untiled_start, f"start_{sb.name}")
                    for kid in read_by_a_nest:
                        model.add(sb.start <= kid.nest_start).only_enforce_if(kid.tiled)
                continue
            assert sb.tiled is not None, "a tileable op has a tiled literal"
            untiled = sb.tiled.negated()
            written = _Slots.write_slot(box.uses[0])
            sb.end = model.new_int_var(written + 1, horizon, f"end_{sb.name}")
            model.add(sb.end >= untiled_end).only_enforce_if(untiled)
            # The copy op runs in the slot right after the write.
            model.add(sb.end >= written + 2).only_enforce_if(sb.cut)
            for kid in kids:
                if not kid.box.uses or kid.box.first_use_is_read:
                    continue
                read = _Slots.write_slot(kid.box.uses[0]) + 1
                model.add(sb.end >= read).only_enforce_if(
                    sb.via_full[kid.box].negated()
                )
            for kid in read_by_a_nest:
                model.add(sb.end >= kid.nest_end).only_enforce_if([kid.tiled, untiled])

    @staticmethod
    def _cut_traffic_terms(
        model: "cp_model.CpModel",
        tensors: dict[Box, _BoxVars],
        children_of: _Children,
    ) -> list[cp_model.LinearExprT]:
        """HBM traffic a cut adds on top of each buffer's own spill cost.

        ``spill_cost`` prices a buffer as resident (free) or spilled (its write
        and every read). A cut buffer is neither. Its copy op writes the full
        buffer to HBM and every consumer outside the nest reads it from there,
        whether or not the tile resides; and a spilled tile is also written to
        HBM and read back by the copy. Without these terms a resident cut tile
        would look free and the residency stage would cut everywhere.

        An uneven tiling pads the full buffer (#741), so the tile's write and
        the copy op's read and write move ``copy_size``, the buffer's padded
        size under the chosen division (``Box.padded_size``).
        ``spill_cost`` charges the copy's write of a spilled cut at ``size``,
        and drops a graph output's write-out, so the padding on that write is
        added here. A graph output's write-out is the copy's write, so this
        matches SA, whose objective charges that write at the padded size
        through the extractor's ``out_pad``. A consumer outside the nest reads
        only its own extent of the padded buffer: ``size``.

        The cost objective adds the same terms, in ns: ``cost_expr`` is built
        from the untiled graph and cannot see them. They match the annealer's
        ``SAModel._companion_charges``.
        """

        def bytes_if(size: Any, lit: Any, name: str) -> Any:
            """``size`` bytes when ``lit`` holds, else none: the product of a
            division-dependent size and a literal, which CP-SAT cannot write
            as a linear term."""
            if isinstance(size, int):
                return size * lit
            moved = model.new_int_var(0, max(size.proto.domain), name)
            model.add(moved == size).only_enforce_if(lit)
            model.add(moved == 0).only_enforce_if(lit.negated())
            return moved

        terms: list[cp_model.LinearExprT] = []
        for box, sb in tensors.items():
            cut = sb.cut
            if cut is None or sb.nest_end is None:
                continue  # never tiled, so never cut
            name, size = sb.name, sb.size_units
            kids = [child for child, _ in _op_readers(children_of, box)]
            is_intermediate = box.boundary == BufferType.Intermediate
            unmodelled = max(0, box.read_count - len(kids))
            if sb.k_tiled is not None:
                # The copy-out terms below are for a cut whose tile a copy op
                # drains. A K-tiled cut has a combine op instead, priced here.
                terms += OrToolsFamily._k_tile_traffic_terms(model, sb, unmodelled)
                cut = model.new_bool_var(f"copy_cut_{name}")
                model.add(cut == sb.cut - sb.k_tiled)  # k_tiled implies cut
            resident_cut = model.new_bool_var(f"resident_cut_{name}")
            model.add_bool_and([cut, sb.in_buffer]).only_enforce_if(resident_cut)
            model.add_bool_or([cut.negated(), sb.in_buffer.negated()]).only_enforce_if(
                resident_cut.negated()
            )
            # Spilled: the tile's own write and the copy's read of it. The
            # copy's write is in ``spill_cost`` already, as the buffer's write.
            copied = sb.copy_size
            resident_cut_bytes = bytes_if(
                copied, resident_cut, f"resident_cut_bytes_{name}"
            )
            cut_bytes = bytes_if(copied, cut, f"cut_bytes_{name}")
            spilled_cut_bytes = cut_bytes - resident_cut_bytes
            terms.append(2 * spilled_cut_bytes)
            if not (isinstance(copied, int) and copied == size):
                # The padding on the copy's write that spill_cost leaves out:
                # for a spilled intermediate, whose write it charges at
                # ``size``; and for a graph output, resident or not, whose
                # write-out it drops as unavoidable, which only the unpadded
                # part is.
                if is_intermediate:
                    terms.append(spilled_cut_bytes - size * (cut - resident_cut))
                else:
                    terms.append(cut_bytes - size * cut)
            # Resident: the copy's write, unless it is the graph output's own
            # write-out, and the reads of every consumer the model does not
            # carry (an extern kernel, say), which can only be outside the nest.
            if is_intermediate:
                terms.append(resident_cut_bytes)
            if unmodelled:
                terms.append(unmodelled * size * resident_cut)
            for kid in kids:
                outside = model.new_bool_var(f"reads_full_{name}_{kid.name}")
                via_full = sb.via_full[kid]
                model.add_bool_and([via_full, sb.in_buffer]).only_enforce_if(outside)
                model.add_bool_or(
                    [via_full.negated(), sb.in_buffer.negated()]
                ).only_enforce_if(outside.negated())
                terms.append(size * outside)
        return terms

    @staticmethod
    def _k_tile_traffic_terms(
        model: "cp_model.CpModel", sb: _BoxVars, unmodelled: int
    ) -> list[cp_model.LinearExprT]:
        """HBM traffic of a K tiling, for each division on the menu that has one.

        The accumulator is in HBM and the size of the output. A fill op writes it
        once, and on each of the ``T`` trips a combine op reads and writes it:
        ``2 * T + 1`` transfers. A spilled partial result is also written and
        read back on each trip. ``cost_expr`` prices those ``T`` writes, so this
        adds the ``T`` reads. (The ladder's ``spill_cost`` prices one write, not
        ``T``: #7242.) The ``unmodelled`` readers read the accumulator; ``spill_cost``
        prices them while the partial result is spilled, and this while it
        resides.
        """
        size = sb.size_units
        terms: list[cp_model.LinearExprT] = []
        for i, cd in enumerate(sb.box.core_divisions):
            if cd.tiling.is_clean:
                continue
            trips, chosen = cd.tiling.tile_count, sb.division_is(i)
            spilled = model.new_bool_var(f"k_spilled_{sb.name}_{i}")
            model.add_multiplication_equality(spilled, [chosen, 1 - sb.in_buffer])
            terms.append((2 * trips + 1) * size * chosen)
            terms.append(trips * size * spilled)
            terms.append(unmodelled * size * (chosen - spilled))
        return terms

    def _ns_per_unit(self) -> float:
        """HBM time, in ns, of one alignment unit (the unit of buffer sizes here),
        at the cost model's bandwidth."""
        from torch_spyre._inductor.scratchpad import utils

        return self.alignment * 1000.0 / utils.hbm_bytes_per_us()

    def _solve_and_record(
        self,
        solver: "cp_model.CpSolver",
        model: "cp_model.CpModel",
        *,
        objective: bool = False,
        stage: str = "cost objective",
    ) -> int:
        """Solve, and stash what it cost and returned for the cost-expression
        dump. The one way this class solves.

        A solve that stops at the time limit with an incumbent returns
        FEASIBLE: a plan, but not a proven optimum. That is logged, because
        each stage gets the whole budget and a slow compile would otherwise
        give no hint that raising ``CPSAT_TIME_LIMIT_SECONDS`` may help.

        Recording is bound to solving rather than left to each call site:
        ``solve`` solves in its own occupancy passes when
        ``_minimize_cost_expr`` returns no status, and a site that solved
        without recording would leave its plan described by an earlier call's
        numbers -- silently wrong data rather than an error. The two paths are
        exclusive (the fallbacks sit under ``if status is None``), so the last
        record always describes the solve that produced this plan.

        Nothing else in the pipeline records this, so "why was that compile
        slow" currently has no artifact behind it.
        """
        # The solver's own wall time, separated from the Python that built the
        # model. Without this split a slow solve and a slow model build are the
        # same number, and they need opposite fixes: a search bound (a time or
        # stall limit) helps only the first.
        with timing_recorder.stage(
            "stage:Scratchpad:cpsat_solve",
            # The input size beside the model size. Without it a bigger model and
            # more variables per buffer read the same, and the fallback ladder
            # sums both over the same solves, so variables/buffers holds however
            # many stages ran.
            buffers=len(self.buffers),
            variables=len(model.proto.variables),
            constraints=len(model.proto.constraints),
            objective=objective,
        ) as event:
            status = solver.Solve(model)
        event.meta["status"] = solver.StatusName(status)
        event.meta["solver_wall_s"] = round(solver.WallTime(), 3)
        # With the limit disabled, solve leaves max_time_in_seconds at CP-SAT's
        # default, inf: only a finite, positive value is a limit.
        limit_s = solver.parameters.max_time_in_seconds
        limited = math.isfinite(limit_s) and limit_s > 0
        # FEASIBLE can only mean the time limit stopped the search: no
        # solution, conflict or deterministic limit is set, nor
        # stop_after_first_solution, and nothing calls StopSearch. Adding one
        # of those would make this message wrong.
        if status == cp_model.FEASIBLE and limited:
            logger.warning(
                "[CP-SAT layout solver] the %s solve hit the %gs time limit "
                "(%.2fs) and returned a feasible plan not proven optimal; raise "
                "CPSAT_TIME_LIMIT_SECONDS (0 disables it) for a better plan at "
                "the cost of compile time",
                stage,
                limit_s,
                solver.WallTime(),
            )
        self.last_solve_stats = {
            "status": solver.StatusName(status),
            "solve_s": round(solver.WallTime(), 3),
            "variables": len(model.proto.variables),
            "constraints": len(model.proto.constraints),
            "limit_s": limit_s if limited else None,
            "objective_used": objective,
        }
        # The model's size, for test_solver_size_bounds.py and the timing record.
        # Every solve that plans comes through here. The uniqueness probe, a debug
        # check (``enable_uniqueness_check``), solves on its own: not counted.
        COUNTERS.bump(CPSAT_SOLVES)
        COUNTERS.bump(CPSAT_VARIABLES, len(model.proto.variables))
        COUNTERS.bump(CPSAT_CONSTRAINTS, len(model.proto.constraints))
        if COUNTERS.enabled:  # a walk over every constraint
            COUNTERS.bump(CPSAT_TABLE_ENTRIES, _table_entries(model))
        return status

    def solve(self, encoded: OrToolsModel) -> None:
        """Solve ``encoded`` in its stages and keep the solver holding the plan
        as its ``solution``. Raises :class:`SolveError` when a stage finds no
        plan."""
        model, tensors, copies = encoded.cp, encoded.vars, encoded.copies
        children_of, cost_expr = encoded.children, encoded.cost
        solver = cp_model.CpSolver()
        if self._time_limit_seconds:
            solver.parameters.max_time_in_seconds = float(self._time_limit_seconds)
        # Presolve runs on every model, priced or not: a lin_max operand behind a
        # variable of its own (ExtremeRealization in cpsat_table_lowering) removed the
        # subset-sum domain work that let it consume the budget, and without it
        # the LNS workers on a priced model can run out of memory. The copy-count
        # threshold remains as an opt-in escape hatch (off by default).
        free_copies = sum(
            copy_w.source is not None and bool(copy_w.source.box.core_divisions)
            for copy_w in copies.values()
        )
        max_copies = config.lx_solver_relayout_presolve_max_copies
        if max_copies > 0 and free_copies > max_copies:
            solver.parameters.cp_model_presolve = False
            logger.info(
                "[CP-SAT layout solver] %d relayout copies exceed the presolve "
                "threshold of %d; solving without presolve",
                free_copies,
                max_copies,
            )
        solver.parameters.num_search_workers = (
            1
            if torch.are_deterministic_algorithms_enabled()
            else config.get_cpu_count()
        )
        # Fixed seed so a given worker configuration is reproducible run-to-run.
        solver.parameters.random_seed = 0
        # OR-tools 9.15's variable-shaving workers can segfault on a model with
        # a NoOverlap2D, which every LX layout model has: when copying the
        # sub-model around one variable finds it infeasible, they still index
        # the interval mapping the failed copy left empty. The crash is rarer
        # than one in several hundred solves on an idle host and far more
        # frequent under CPU contention. They only tighten domains for the
        # other workers, so leaving them out costs no plan quality we measured.
        # TODO: drop this workaround once the pinned OR-tools has the fix for
        # google/or-tools#5532 (tracked in torch-spyre#5727).
        solver.parameters.ignore_subsolvers.extend(_CRASHING_SUBSOLVERS)

        # Loop-group boundaries the tiling implies. Empty unless the joint
        # solve is actually choosing tilings, which makes the cut stage inert.
        cut_terms = [sb.cut for sb in tensors.values() if sb.cut is not None]
        if cut_terms:
            logger.debug(
                "[CP-SAT layout solver] cut tiebreak over %d candidate cut(s)",
                len(cut_terms),
            )
        # Tile counts, so the last stage can prefer the coarsest tiling. Empty
        # unless the joint solve is choosing tilings, like ``cut_terms``.
        tile_terms = encoded.tile_terms

        status = None
        core_terms = None
        occupancy: Optional[int] = None
        # The cuts' copy traffic, built once for whichever objective runs.
        cut_traffic: Optional[list] = None
        self._off_expression = {}

        def _solve_stage(stage: str) -> int:
            result = self._solve_and_record(solver, model, stage=stage)
            if result not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                raise SolveError(
                    f"CP-SAT returned {solver.StatusName(result)} without a plan "
                    f"after {solver.WallTime():.2f}s ({stage})"
                )
            return result

        if cost_expr is not None and config.auto_coarse_tiling:
            # Under auto coarse tiling this solver ranks tilings by the ladder
            # below (``ranks_auto_tilings_by_cost`` is False, so the allocator
            # builds it no cost). One handed in all the same is set aside: a
            # cost solve that succeeds skips the ladder. The cost model does
            # price a tiling (the underfill of a smaller tile, the re-reads of
            # an operand the loop does not advance), but it ranks tilings unlike
            # the ladder, and no device measurement yet says which is right.
            # Given the cost, this solve left the MLP and SwiGLU of
            # test_solver_auto_coarse_tiling untiled and spilled buffers the
            # ladder keeps resident.
            logger.debug(
                "[CP-SAT layout solver] cost objective set aside: under "
                "auto_coarse_tiling the ladder ranks tilings"
            )
            cost_expr = None
        if cost_expr is not None:
            # A successful cost solve returns here and the ladder is skipped.
            #
            # Tilings reach this objective only on the span-overflow menus. The
            # expression cannot see the copy a cut adds, nor the outside readers'
            # reads of the full buffer, so that traffic is added in ns. With no
            # tiling on any menu there is no cut, and nothing changes.
            cut_traffic = self._cut_traffic_terms(model, tensors, children_of)
            cut_ns = self._ns_per_unit() * sum(cut_traffic) if cut_traffic else None
            status = self._minimize_cost_expr(
                model, solver, tensors, cost_expr, extra_ns=cut_ns
            )
            if status is not None and cut_traffic:
                self._off_expression = {
                    "cut copies": self._ns_per_unit() * solver.Value(sum(cut_traffic))
                }

        if status is None:
            # Fallback discipline: the traffic objective below knows no relayout
            # price, and an unpriced shuffle looks free - the exact degeneracy
            # the cost term exists to remove. No relayout decision may be made
            # under this objective, so every copy is pinned out.
            for copy_w in copies.values():
                model.add(copy_w.in_buffer == 0)

            # -- 1. LX residency ------------------------------------------------
            hbm_terms = [
                sb.spill_cost() * (1 - sb.in_buffer) for sb in tensors.values()
            ]
            if cut_traffic is None:
                cut_traffic = self._cut_traffic_terms(model, tensors, children_of)
            hbm_terms += cut_traffic
            status = cp_model.INFEASIBLE
            if hbm_terms:
                model.minimize(sum(hbm_terms))
                status = _solve_stage("residency")
                # Lock in the residency optimum (the traffic value, not just the
                # count) so no later stage can trade a spill for its own metric.
                # Rounding avoids loss of precision as the objective is a
                # sum/product of ints.
                if cut_terms or any(sb.cores is not None for sb in tensors.values()):
                    model.add(sum(hbm_terms) <= round(solver.ObjectiveValue()))

            # -- 2. cut count ---------------------------------------------------
            if cut_terms:
                model.minimize(sum(cut_terms))
                status = _solve_stage("cut tiebreak")
                cuts = round(solver.ObjectiveValue())
                logger.debug(
                    "[CP-SAT layout solver] cut tiebreak: %d cut(s) at the "
                    "residency optimum",
                    cuts,
                )

            # -- 3. parallelism, then 4. division shape -------------------------
            # Placement-only buffers have no division to choose and so contribute
            # no term; with none at all there is nothing to rank, so we skip the
            # re-solve and the extract below reads the assignment the last solve
            # still holds.
            core_terms = [sb.cores for sb in tensors.values() if sb.cores is not None]
            # A core_cost term exists for exactly the same buffers as a core term
            # (both are set only on division-carrying buffers), so stage 4 runs
            # whenever stage 3 does.
            core_cost_terms = [
                sb.core_cost for sb in tensors.values() if sb.core_cost is not None
            ]
            if core_terms:
                if cut_terms:
                    model.add(sum(cut_terms) <= cuts)
                model.maximize(sum(core_terms))
                _solve_stage("parallelism")  # status comes from the stage below
                occupancy = round(solver.ObjectiveValue())

                # Shape balance: holding the parallelism optimum (the objective is
                # integer, so the round is exact), break the remaining ties toward a
                # balanced division by minimizing the summed squared split factors.
                # The parallelism solution still satisfies this lock, so this only
                # refines the choice among equally parallel divisions and can never
                # spill a buffer or lower its core count.
                model.add(sum(core_terms) >= occupancy)
                model.minimize(sum(core_cost_terms))
                status = _solve_stage("division shape")

                # -- 5. tile count ----------------------------------------------
                # Nothing above ranks how finely an op is tiled, so tilings that
                # differ only in count tie on every stage and the multi-worker
                # portfolio picks one arbitrarily (the same graph drew 4, 8 and
                # 64 run to run). Holding the division-shape optimum (integer,
                # so the round is exact), take the fewest tiles. Tilings exist
                # only on division-carrying buffers, so this runs only here.
                if tile_terms:
                    model.add(sum(core_cost_terms) <= round(solver.ObjectiveValue()))
                    model.minimize(sum(tile_terms))
                    status = _solve_stage("tile count")

        encoded.solution = solver

        if logger.isEnabledFor(logging.DEBUG):
            if status is None:
                status = cp_model.INFEASIBLE
            spilled = [
                box
                for box, sb in tensors.items()
                if not solver.BooleanValue(sb.in_buffer)
            ]
            # The final solve minimized the tile count when there were tilings
            # to choose, else the balance cost when there were divisions to
            # choose (with occupancy held at ``occupancy``); otherwise only the
            # residency solve ran and the objective is HBM traffic.
            if core_terms and tile_terms:
                final_objective = "tile_count"
            elif core_terms:
                final_objective = "balance"
            else:
                final_objective = "hbm_traffic"
            logger.debug(
                "[CP-SAT layout solver] tensors=%d resident=%d %s=%d "
                "occupancy=%s status=%s walltime=%.2f ms",
                len(tensors),
                len(tensors) - len(spilled),
                final_objective,
                round(solver.ObjectiveValue()),
                occupancy if occupancy is not None else "n/a",
                solver.StatusName(status),
                solver.WallTime() * 1e3,
            )
            # Per-buffer drop cause: a pre-solve forced reason when we have one,
            # otherwise the solver chose to spill it (residency gave no benefit,
            # or there was no room once higher-value buffers were placed).
            for box in sorted(spilled, key=lambda box: box.name):
                logger.debug(
                    "[CP-SAT layout solver]   %s -> HBM: %s",
                    box.name,
                    encoded.forced.get(box, _SOLVER_CHOSE_SPILL),
                )

    @staticmethod
    def _relayout_copies(
        bufs: dict[Box, _BoxVars],
    ) -> dict[tuple[str, int], _BoxVars]:
        """group key -> record of the group's ``Relayout`` (whose
        ``serves`` tally the residency gate fills with the served literals of
        the consumer edges it can carry).

        Each copy's ``source`` is the record of the box it copies: the parent
        of a read whose candidates land on the copy's group, when that parent
        is in this solve."""
        copies: dict[tuple[str, int], _BoxVars] = {}
        for box, w in bufs.items():
            if isinstance(box, Relayout):
                assert box.core_divisions
                copies[box.group_key] = w
        for box in bufs:
            for read in box.reads():
                for candidate in read.relayouts:
                    copy_w = copies.get(candidate.group_key)
                    if copy_w is not None:
                        copy_w.source = bufs.get(read.parent)
        return copies

    @staticmethod
    def _constrain_relayout_copies(
        model: "cp_model.CpModel",
        copies: dict[tuple[str, int], _BoxVars],
    ) -> None:
        """The coupling a ``Relayout`` cannot carry as data: a resident
        copy needs its source resident under one of the divisions it was priced
        for (its ``relayout_charge`` is a table over exactly those), and must serve at
        least one consumer (a copy nobody reads is a shuffle for nothing; the
        price already discourages it, this makes it infeasible). The consumer
        side -- reading the copy pins the division pair and requires the copy
        resident -- lives in ``constrain_residency``. A copy whose source is not
        in this solve, or has no division to choose, can never fire."""
        for copy_w in copies.values():
            source = copy_w.source
            if source is None or not source.box.core_divisions:
                model.add(copy_w.in_buffer == 0)
                continue
            model.add_implication(copy_w.in_buffer, source.in_buffer)
            priced = [
                source.division_is(i)
                for i in sorted(copy_w.box.cost_by_source_division)
            ]
            model.add_bool_or(priced).only_enforce_if(copy_w.in_buffer)
            if copy_w.serves:
                model.add_bool_or(copy_w.serves).only_enforce_if(copy_w.in_buffer)
            else:
                model.add(copy_w.in_buffer == 0)

    def _add_inplace_relaxation(
        self,
        model: "cp_model.CpModel",
        bufs: dict[Box, _BoxVars],
    ) -> None:
        """In-place reuse as a relaxation of the no-overlap constraint: each
        parent->child edge gets a merge bool that, when active, pins the pair to
        one shared base. Rather than lifting a pairwise no-overlap, an active
        merge *shortens the child's lifetime by the single handoff tick* it
        shares with the parent (``_check_in_place_relationships`` guarantees the
        overlap is exactly that one tick): the two then become time-adjacent
        rectangles that may legally sit at the same offset under the global 2D
        no-overlap (see ``_add_no_overlap_2d``). Chains are induced transitively
        by the shared-offset equalities -- no merge groups, no path enumeration.
        The per-buffer ``merge_vars`` bools are read back in ``_extract`` to
        reconstruct placement units.

        Under a tiling a merge also needs the handoff to exist in the tiled
        graph: the child reads the parent itself, not its copied-out full
        buffer, and nothing keeps the parent alive past the child's write."""
        M = self._capacity_units

        # A storage slot is handed off linearly, so a buffer reuses at most one
        # parent and is reused by at most one child. ``incoming`` also drives the
        # lifetime shortening in ``_add_no_overlap_2d``.
        incoming: dict[Box, list] = {}
        outgoing: dict[Box, list] = {}
        for dst, dst_v in bufs.items():
            for src, edge in dst_v.merge_vars.items():
                src_v = bufs[src]
                # active merge => shared base and both endpoints resident
                model.add(src_v.offset == dst_v.offset).OnlyEnforceIf(edge)
                model.add_implication(edge, src_v.in_buffer)
                model.add_implication(edge, dst_v.in_buffer)
                # active merge => the child must be able to take over the
                # parent's exact storage (joint model: equal per-core footprints
                # under slicing-compatible divisions; nothing extra when the
                # division is fixed).
                dst_v.constrain_merge(model, src_v, edge)
                if dst in src_v.via_full:
                    model.add_implication(edge, src_v.via_full[dst].negated())
                if src_v.end is not None:
                    model.add(
                        src_v.end == _Slots.write_slot(dst_v.start_time) + 1
                    ).only_enforce_if(edge)
                outgoing.setdefault(src, []).append(edge)
                incoming.setdefault(dst, []).append(edge)

        for ms in (*incoming.values(), *outgoing.values()):
            if len(ms) > 1:
                model.add_at_most_one(ms)

        for sb in bufs.values():
            # if a buffer is resident its top must be below the peak usage.
            model.add(sb.offset + sb.eff_size <= M).OnlyEnforceIf(sb.in_buffer)

        self._add_no_overlap_2d(model, bufs, incoming)

    def _add_no_overlap_2d(
        self,
        model: "cp_model.CpModel",
        bufs: dict[Box, _BoxVars],
        incoming: dict[Box, list],
    ) -> None:
        """Global 2D no-overlap: each resident buffer is an optional rectangle
        ``[start_time, end_time) x [offset, offset + eff_size)`` and no two may
        intersect (touching edges are allowed). Residency is the interval
        presence (``in_buffer``), so spilled buffers drop out for free.

        In-place reuse is handled *inside* this constraint rather than by
        relaxing it: an active incoming merge shortens the child's time interval
        by the single handoff tick it shares with the parent
        (``start -> start + 1``). The parent and child then abut in time at the
        same offset (pinned equal by the merge), which the 2D constraint accepts
        as non-overlapping -- so the child legally reuses the parent's slot. With
        no active merge the child keeps its full lifetime and the shared-offset
        placement is correctly forbidden, exactly as the pairwise encoding did.

        It is the *child* that gives up the tick, never the parent: the parent's
        rectangle has to keep covering the handoff tick at full footprint. The
        child may be smaller than its parent (the placement-only model only
        requires ``child.size <= parent.size``), and the bytes above the child
        are still holding parent data that is read on that tick, so they are not
        free for a third buffer. Shortening the parent instead would expose them
        -- and a parent whose whole lifetime is that one tick would drop out of
        the propagator entirely, exposing its full slot.

        ``AddAtMostOne`` on the incoming edges bounds the shortening at one tick.
        A child whose entire lifetime is the handoff tick degenerates to a
        zero-width box the 2D propagator ignores, which is safe here: the tick is
        covered by the parent's box, whose footprint contains the child's at the
        shared offset.

        The time axis is in :class:`_Slots`, which leave room after every op
        for the copy a cut inserts there; the mapping is monotone, so it
        changes no overlap between untiled lifetimes. A buffer with an ``end``
        stops at that variable instead of its untiled end."""
        x_intervals = []
        y_intervals = []
        for box, sb in bufs.items():
            ins = incoming.get(box, [])
            assert sb.start is None or not ins, "an input clone has no parent"
            start_time = _Slots.write_slot(sb.start_time)
            end_time: _Bound = (
                sb.end if sb.end is not None else _Slots.end_slot(sb.end_time)
            )
            if ins:
                # at most one incoming merge is active (AddAtMostOne), so the
                # sum is 0 or 1: shorten the child by the handoff tick exactly
                # when it takes over a parent's slot.
                start_var = model.new_int_var(
                    start_time, start_time + 1, f"start_{sb.name}"
                )
                model.add(start_var == start_time + sum(ins))
                x_start: _Bound = start_var
            else:
                x_start = sb.start if sb.start is not None else start_time
            if sb.end is not None or sb.start is not None:
                # Each interval bound has to be affine in one variable, so a
                # length between two variables gets a variable of its own.
                x_size: object = model.new_int_var(
                    0, _Slots.horizon(bufs), f"length_{sb.name}"
                )
                model.add(x_size == end_time - x_start)
            else:
                x_size = end_time - x_start
            sb.slot_span = (x_start, end_time)
            x_intervals.append(
                model.new_optional_interval_var(
                    x_start, x_size, end_time, sb.in_buffer, f"x_{sb.name}"
                )
            )
            # An interval's ``end`` must be affine (a single var), so the top
            # of a division-dependent footprint needs its own var, tied to
            # ``offset + eff_size`` unconditionally. Its range covers every
            # offset/footprint pair, so a spilled buffer loses no assignment.

            # the top bound must be larger than capacity to account for buffers
            # which are larger than LX itself
            y_end = model.new_int_var(
                0,
                max(0, self._capacity_units - 1) + sb.size_units,
                f"top_{sb.name}",
            )
            model.add(y_end == sb.offset + sb.eff_size)
            y_intervals.append(
                model.new_optional_interval_var(
                    sb.offset,
                    sb.eff_size,
                    y_end,
                    sb.in_buffer,
                    f"y_{sb.name}",
                )
            )
        model.add_no_overlap_2d(x_intervals, y_intervals)

    def _get_children(self, bufs: dict[Box, _BoxVars]) -> _Children:
        """parent -> list of (child, match_pairs), where ``match_pairs`` is the
        edge's ``division_pairs`` (empty when the edge has no compatible
        division). The child's ``parents`` define the edges; a placement-only
        box declares none, so the map is empty there."""
        children_of: _Children = {}
        for box, sb in bufs.items():
            for edge in sb.parents:
                children_of.setdefault(edge.parent, []).append(
                    (box, list(edge.division_pairs or ()))
                )
        return children_of

    def _add_core_division(
        self,
        model: "cp_model.CpModel",
        bufs: dict[Box, _BoxVars],
        children_of: _Children,
        forced: dict[Box, str],
        copies: dict[tuple[str, int], _BoxVars],
    ) -> None:
        """Pin out every buffer ``forced`` non-resident (decided declaratively by
        ``SpyreOptimizationGraph.record_exclusions``) and install the per-buffer residency
        gate. In the joint model that gate is the slicing match, driven entirely
        by the precomputed ``division_pairs``; placement-only buffers
        have no gate.

        A buffer with an ``untiled_bar`` resides only tiled; one the model
        cannot tile (no ``nest_end``) stays out."""
        for box in forced:
            model.add(bufs[box].in_buffer == 0)
        for box, sb in bufs.items():
            if box.untiled_bar is None:
                continue
            if sb.nest_end is None:
                model.add(sb.in_buffer == 0)
            else:
                assert sb.tiled is not None, "a tileable op has a tiled literal"
                model.add_implication(sb.in_buffer, sb.tiled)
        for box, sb in bufs.items():
            sb.constrain_residency(model, children_of.get(box, []), bufs, copies)

    # ------------------------------------------------------------------
    # Extract
    # ------------------------------------------------------------------
    def _extract(
        self,
        solver: "cp_model.CpSolver",
        bufs: dict[Box, _BoxVars],
    ) -> None:
        """Read the solution back onto each box.

        A box with core divisions gets its ``chosen_division`` (a box without
        has its division fixed upstream) and, when resident, its LX
        ``address`` in bytes (the solve works in alignment units). A spilled
        box gets ``address = None``. When bottom_justify is set, each
        in-place-merged placement unit is slid down to the lowest free address
        (preserving merges); if that squeeze cannot keep every unit inside
        capacity the solver's own offsets are kept, since those are always
        legal."""
        spilled = {
            box for box, sb in bufs.items() if not solver.BooleanValue(sb.in_buffer)
        }
        footprint = {box: sb.footprint(solver) for box, sb in bufs.items()}

        offsets: Optional[dict[Box, int]] = None
        # Relayout copies are resident buffers like any other here, so the
        # justify pass slides them with everything else and can never move a
        # buffer into a copy's space.
        if self._bottom_justify:
            # A placement unit is a connected component of active merge edges: its
            # members share one base (the merge equalities), so the component
            # slides as a single block and in-place reuse is preserved.
            resident = [box for box in bufs if box not in spilled]
            parent = {box: box for box in resident}

            def find(x: Box) -> Box:
                while parent[x] is not x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for dst, c in bufs.items():
                for src, edge in c.merge_vars.items():
                    if solver.BooleanValue(edge):
                        parent[find(src)] = find(dst)

            components: dict[Box, list[Box]] = {}
            for box in resident:
                components.setdefault(find(box), []).append(box)

            def lifetime(box: Box) -> tuple[int, int]:
                # The slide keeps clear of the lifetime the model placed, which
                # a tiling can change (``_add_no_overlap_2d``).
                span = bufs[box].slot_span
                assert span is not None, "_add_no_overlap_2d sets every span"
                start, end = (
                    bound if isinstance(bound, int) else solver.Value(bound)
                    for bound in span
                )
                return start, end

            lifetimes = {box: lifetime(box) for box in resident}
            units = [
                _PlacementUnit(
                    members=members,
                    footprint=max(footprint[box] for box in members),
                    start_time=min(lifetimes[box][0] for box in members),
                    end_time=max(lifetimes[box][1] for box in members),
                    original_offset=solver.Value(bufs[members[0]].offset),
                )
                for members in components.values()
            ]
            offsets = self._justify(units, self._capacity_units)

        if offsets is None:
            offsets = {
                box: solver.Value(sb.offset)
                for box, sb in bufs.items()
                if box not in spilled
            }

        for box, sb in bufs.items():
            if box.core_divisions:
                box.chosen_division = solver.Value(sb.division)
            box.address = None if box in spilled else offsets[box] * self.alignment

        # Read back the relayouts: a consumer whose served literal is set reads
        # its parent from that copy, under the division pair the literal
        # pinned. Recorded on the consumer's read of the parent with the copy's
        # FINAL address (after the justify slide), in bytes, for the commit
        # path. A box with core divisions drops what an earlier solve recorded.
        chosen: list[tuple[DataEdge, ChosenRelayout]] = []
        for box, sb in bufs.items():
            for source, reads in sb.relayout_reads.items():
                fired = [copy_w for lit, copy_w in reads if solver.BooleanValue(lit)]
                if not fired:
                    continue
                assert len(fired) == 1, (
                    f"{box.name} reads {source.name} through {len(fired)} copies "
                    "at once"
                )
                (copy_w,) = fired
                assert copy_w.box not in spilled, (
                    f"{box.name} reads {source.name} from a spilled copy {copy_w.name}"
                )
                i = solver.Value(bufs[source].division)
                j = solver.Value(sb.division)
                (candidate,) = [
                    c
                    for c in copy_w.box.candidates_for(box.name)
                    if c.source_division == i and c.consumer_division == j
                ]
                read = box.read_of(source.name)
                assert read is not None, f"{box.name} does not read {source.name}"
                chosen.append(
                    (
                        read,
                        ChosenRelayout(candidate, offsets[copy_w.box]).scaled(
                            self.alignment
                        ),
                    )
                )
        for box in bufs:
            if box.core_divisions:
                for read in box.reads():
                    read.chosen_relayout = None
        for read, relayout in chosen:
            read.chosen_relayout = relayout

    @staticmethod
    def _justify(
        units: list[_PlacementUnit], capacity: int
    ) -> Optional[dict[Box, int]]:
        """Slide each placement unit down to the lowest free address. Processing
        in current-base order and giving each the lowest non-conflicting slot
        preserves the relative stacking, so it mostly squeezes out the float gaps
        the search leaves. Returns a box -> address map, or ``None`` if the
        result would not fit in ``capacity``.

        A merged unit is coarsened to one rectangle spanning the union of its
        members' lifetimes at their largest footprint, which is conservative: it
        can make two units conflict here that did not conflict in the model, and
        the bump that resolves that conflict can push a unit's top past capacity.
        The caller then keeps the solver's own offsets, which the model
        constrained to fit. Returning ``None`` rather than clamping keeps this a
        pure optimisation -- it never decides residency, and never hands back an
        address outside the scratchpad."""
        placed: list[_PlacementUnit] = []
        offsets: dict[Box, int] = {}
        for u in sorted(units, key=lambda u: (u.original_offset, u.start_time)):
            # lowest base whose [base, base+footprint) clears every already-placed
            # unit that overlaps this one in time. We don't need to worry about
            # tied offsets because blocks cannot have the same offset and also
            # overlap in time.
            obstacles = sorted(
                (p.justified_offset, p.justified_offset + p.footprint)
                for p in placed
                if u.start_time < p.end_time and p.start_time < u.end_time
            )
            base = 0
            for lo, hi in obstacles:
                if base + u.footprint <= lo:
                    break  # fits in the gap below this obstacle
                if base < hi:
                    base = hi  # otherwise bump above it
            if base + u.footprint > capacity:
                return None
            u.justified_offset = base
            placed.append(u)
            for box in u.members:
                offsets[box] = base
        return offsets
