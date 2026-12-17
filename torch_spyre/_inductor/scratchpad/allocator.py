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

import logging
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional

from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    op_short_name,
)
from torch_spyre._inductor.work_division import (
    has_work_div_hint,
)
from torch_spyre._inductor.loop_facts import JOINT_TILING_AND_DIVISION_ATTR
from torch_spyre._inductor.scratchpad.plan_solver import (
    cost_expr_record,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
    InfeasiblePlan,
    SolveError,
    relayout_copy_name,
)
from torch_spyre._inductor.optimizer.builder import Builder
from torch_spyre._inductor.optimizer.solve_facts import (
    RelayoutPricing,
    SolveReadOptions,
)
from torch_spyre._inductor.optimizer.cd_buffers import prepare_buffers
from torch_spyre._inductor.optimizer.solver_inputs import (
    CarryOwnership,
    solve_facts,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
)
from torch_spyre._inductor.optimizer.apply_plan import apply_plan
from torch_spyre._inductor.optimizer.division_menus import (
    DivisionMenus,
)
from torch_spyre._inductor.optimizer.cost import core_tiebreak, tile_tiebreak
from torch_spyre._inductor.optimizer.cost_inputs import (
    CostInputs,
)
from torch_spyre._inductor.optimizer.family import family_for
from torch_spyre._inductor.optimizer.family_buffers import BufferedFamily
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import HARDWARE, Hardware
from torch_spyre._inductor.optimizer.read_back_allocation import (
    read_back_allocation,
)
from torch_spyre._inductor.optimizer.tiling import TileSpec
from torch_spyre._inductor.optimizer.sa_family import SAFamily
from torch_spyre._inductor.scratchpad.utils import (
    round_up_to_alignment,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    SpanOverflowTilings,
    apply_planner_tilings,
    span_overflow_tilings,
)
from torch_spyre._inductor.constants import (
    SPYRE_LX_ALLOCATION_GRANULARITY_BYTES,
    SPYRE_LX_BYTES,
)

from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.logging_utils import get_inductor_logger, warn_once
from torch_spyre._inductor.loop_facts import enclosing_loops
from torch_spyre._inductor.loop_node import all_ops, flat_view
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.scratchpad.lx_relayout import (
    FiredRelayoutGroup,
    LXRelayoutPlan,
)
from torch_spyre._inductor.cost_model import CostParams

_COST_PARAMS = CostParams(
    # we need a expression of both compute, mem_t
    # whereas the default gives max(compute, mem_t)
    # which optimizes compute only when there's a matmul
    overlap_gamma=0.46,
    use_bundled_cost_model=False,
    # The coarse underfill and LX-spill derates: zero exponents drop the tile height
    # from both (``rpc**0 == 1``) and the 1.0 cap pins the underfill there, so each
    # derate is exactly 1. The annealer can price their fractional powers of a
    # symbolic tile height, and so can CP-SAT now that its objective is lowered from
    # tables, but the derates mislead: the underfill derate divides a whole bundle's
    # memory term by the efficiency of its smallest tile, which over-prices a tile
    # several times over on real decoder blocks.
    coarse_underfill_exp=0.0,
    coarse_underfill_col_exp=0.0,
    coarse_underfill_cap=1.0,
    lx_spill_exp=0.0,
    mm_spill_ws_exp=0.0,
    # The loop-invariant re-read: ``read_bytes`` already charges a tiled matmul's
    # invariant operand once per iteration through its ``loop_factor``, and
    # ``_loop_reread_bytes`` charges the repeats again.
    loop_reread_scale=0.0,
)

if TYPE_CHECKING:
    pass

logger = get_inductor_logger("scratchpad.allocator")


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
_LX_PHYSICAL_CAPACITY_BYTES = SPYRE_LX_BYTES
_LX_PROGRAM_DEBUG_RESERVATION_BYTES = 64 << 10
_LX_TRACKER_CAPACITY_BYTES = (
    _LX_PHYSICAL_CAPACITY_BYTES - _LX_PROGRAM_DEBUG_RESERVATION_BYTES
)
_LX_ALLOCATION_GRANULARITY_BYTES = SPYRE_LX_ALLOCATION_GRANULARITY_BYTES


def _lx_span(buffer: Any) -> Optional[int]:
    """Bytes ``buffer`` holds at its LX address: its chosen division's per-core
    footprint for a :class:`CoreDivisionBuffer` (whose ``size`` is the total),
    else ``size``; ``None`` when no division was chosen."""

    if isinstance(buffer, CoreDivisionBuffer):
        if buffer.chosen_division is None:
            return None
        return buffer.per_core_size(buffer.chosen_division)
    return buffer.size


def _in_place_handoff_children(
    buffers: Iterable[Any], parents: Collection[str]
) -> dict[str, str]:
    """Map each parent in ``parents`` to the solved buffer that took its LX
    address in place.

    No solver records the in-place merges it made, but every solver shows one
    the same way: the child gets exactly the parent's address.  A declared
    parent and child overlap in time at the handoff tick, so without a merge
    every solver keeps them in disjoint bytes.  A child here therefore has an
    address, lists the parent in ``in_place_parents`` (a buffer without that
    attribute lists none), and has the same address as that parent.

    The input-clone hoist is only as safe as that premise, so it is checked
    here rather than trusted: a declared child at another address whose bytes
    overlap its parent's raises ``RuntimeError``, as do two children at one
    input's address (an input has at most one declared child, the op of its
    last read).  A new or changed solver that broke the premise would
    otherwise make a hoisted clone read overwritten bytes on trip 2.

    The caller passes the graph inputs as ``parents``: only an input clone can be
    hoisted.  ``buffers`` are the objects the solve placed, so the names match
    the graph's and the addresses are the solve's.  Between the solve and the
    apply an address only becomes ``None`` (never an input's, whose child then
    writes HBM); nothing renames a buffer or edits ``in_place_parents`` after
    ``_prepare_buffers``.
    """
    by_name = {b.name: b for b in buffers if b.address is not None}
    children: dict[str, str] = {}
    for child in buffers:
        if child.address is None:
            continue
        for parent_name in getattr(child, "in_place_parents", ()):
            parent = by_name.get(parent_name)
            if parent_name not in parents or parent is None:
                continue
            if parent.address != child.address:
                parent_span, child_span = _lx_span(parent), _lx_span(child)
                if (
                    parent_span is not None
                    and child_span is not None
                    and child.address < parent.address + parent_span
                    and parent.address < child.address + child_span
                ):
                    raise RuntimeError(
                        f"in-place child {child.name} at "
                        f"[{child.address:#x}, +{child_span:#x}) partly overlaps "
                        f"its parent {parent_name} at "
                        f"[{parent.address:#x}, +{parent_span:#x}): a solve "
                        "either merges a declared pair at one address or keeps "
                        "it in disjoint bytes"
                    )
                continue
            if parent_name in children:
                raise RuntimeError(
                    f"in-place parent {parent_name} has two children at its "
                    f"address: {children[parent_name]} and {child.name}"
                )
            children[parent_name] = child.name
    return children


class ScratchpadOptimizationPass(ABC):
    """
    Abstract class for optimization passes which are implemented to improve
    a graph's overall scratchpad memory utilization and/or memory latency.
    """

    @abstractmethod
    def apply_pass(self, graph: GraphLowering):
        """
        Accepts a candidate graph to be optimized and evaluated for scratchpad memory allocation.
        `graph` will be mutated according in an implementation defined way. The order and
        number of nodes in the graph may change as a result of an optimization pass.

        Args:
            graph (GraphLowering): The graph to be optimized for scratchpad memory allocation
        """
        pass


def report_unmatched_ops(unmatched: Sequence[tuple[str, str]]) -> None:
    """Warn for each op no node class matched; the plan keeps its output in HBM.
    Production does not fail on it; the test suites replace this to fail the
    test."""
    for name, kind in unmatched:
        logger.warning("LX planning: no node class matches %s (%s)", name, kind)


def _lx_planning_size() -> int:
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
    return round_up_to_alignment(frontend_reservation, _LX_ALLOCATION_GRANULARITY_BYTES)


def _assert_drain_division_pairs(
    carry: CarryOwnership,
    storage_buffer: LifetimeBoundBuffer,
    buffers_by_name: Mapping[str, LifetimeBoundBuffer],
    plan: DrainPlan,
) -> None:
    """A planned drain the solver committed to LX has an admitted carry pair.

    The admitted ``(storage, update)`` division pairs are the ones
    ``constrain_residency`` gated on, so a resident storage whose update does not
    actually match its slicing can never emit a drain. A failure is an internal
    error: all refusal happens before the solve, in :func:`validated_drain_plans`.
    """
    update_buffer = buffers_by_name.get(plan.update_name)
    if not isinstance(storage_buffer, CoreDivisionBuffer) or not isinstance(
        update_buffer, CoreDivisionBuffer
    ):
        raise AssertionError(
            f"drain plan for {plan.storage_name}: storage or update is not a "
            "core-division solver buffer"
        )
    if storage_buffer.chosen_division is None or update_buffer.chosen_division is None:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: solver left the storage or "
            "update division unchosen"
        )
    _, admitted = carry.writer_pairs.get(plan.update_name, ("", []))
    chosen = (storage_buffer.chosen_division, update_buffer.chosen_division)
    if chosen not in admitted:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: committed divisions "
            f"{chosen} are not an admitted carry pair"
        )


def log_solver_decisions(graph: GraphLowering, allocation: Sequence[Any]) -> None:
    """Dump what the joint solve actually decided, per buffer.

    The solve's own output is otherwise invisible: the spill log reports
    residency but not the chosen division or tiling, and nothing reports
    whether that choice survived ``apply_plan``. Pairing this against the
    emitted ``OpSpec`` work slices is how a decided-but-discarded division
    shows up.
    """
    if not logger.isEnabledFor(logging.DEBUG):
        return
    op_by_name = {op.name: op for op in all_ops(graph.operations)}
    for buf in allocation:
        divisions = getattr(buf, "core_divisions", None) or []
        chosen = getattr(buf, "chosen_division", None)
        cd = divisions[chosen] if chosen is not None and divisions else None
        op = op_by_name.get(buf.name)
        loops = enclosing_loops(op) if op is not None else ()
        group = loops[-1].group_path if loops else None
        logger.debug(
            "solver_out: %s group=%s loop=%s div=%s tiling=%s lx=%s "
            "size=%s committed=%s",
            buf.name,
            group if group is not None else "-",
            [level.trip_count for level in loops] if loops else "-",
            cd.label if cd is not None else "-",
            cd.tiling.label if cd is not None else "-",
            buf.address,
            buf.size,
            "yes"
            if getattr(op, "iteration_space_ownership", None) is not None
            else "NO(skipped)",
        )


def solve_allocation(
    solver: BufferedFamily,
    graph: GraphLowering,
    optimization_graph: SpyreOptimizationGraph | None,
    hardware: Hardware | None,
    *,
    program: LoopProgram,
    settings: "AllocatorSettings",
    span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
) -> Sequence[Any]:
    """Build the cost expression the solve minimizes, and run it. ``settings`` only
    labels the cost-expression dump."""
    if (
        config.auto_coarse_tiling
        and solver.chooses_tilings()
        and not solver.ranks_auto_tilings_by_cost()
    ):
        # The solver ranks the tilings of this search by an objective of its
        # own and would set a cost expression aside (CP-SAT, by its ladder),
        # so none is built. Building it extracts features and prices bundles
        # over every tiled candidate, and a candidate that raises would log
        # "cost objective unavailable" for an objective nothing uses.
        logger.debug(
            "cost objective not built: under auto_coarse_tiling %s ranks "
            "tilings by its own objective",
            type(solver).__name__,
        )
        return solver.plan(None)
    assert hardware is not None and optimization_graph is not None
    # Feature extraction and the bundle prices are built in one try: a candidate
    # tiling can raise Unsupported (an axis with no resolvable loop variable) or
    # ValueError (candidates on an already coarse-tiled op), and either costs the
    # objective, not the compile.
    # TypeError is in the set because a cost-model branch over an undecided
    # `is_lx`/`output_split` raises "cannot determine truth value of Relational"
    # rather than anything the model raises itself (issue #4233); every tiling
    # surface that did so now skips a symbolic tile height in `cost_model`, so this
    # only has to keep a FUTURE symbolic-hostile branch from killing a compile.
    # Losing the expression costs the objective, not correctness -- but it costs it
    # in BOTH engines now that #4164 has the annealer consume cost_expr: CP-SAT falls
    # back to its lexicographic solve and `_build_score_fn` returns None, dropping
    # the annealer to the memory-only objective. Nothing downstream reports that, so
    # log it here -- with the traceback, since the message alone ("cannot determine
    # truth value of Relational") names no op, bundle or term -- and honour
    # `_cpsat_warn_on_cost_expr` as `ortools_family._lower_cost_expr` does.
    # Without that escape hatch a TypeError from ordinary drift, say a signature
    # change or a None in a term, is a silent objective loss no test can fail on.
    inputs: CostInputs | None = None
    try:
        inputs = CostInputs.from_lowering(
            graph,
            optimization_graph,
            solver.buffers,
            _COST_PARAMS,
            program=program,
            span_overflow_menus=span_overflow_menus,
        )
    except (ValueError, RuntimeError, TypeError) as e:
        logger.warning(
            "cost objective unavailable (%s: %s); the solver falls back to its "
            "own objective",
            type(e).__name__,
            e,
            exc_info=True,
        )
        if not config._cpsat_warn_on_cost_expr:
            raise
    # The relayout charges and the tie-breaks are skipped when the pricing
    # failed: the solver then runs its fallback objective, under which every
    # copy is pinned out.
    cost_expr = (
        None if inputs is None else hardware.cost_model(optimization_graph, inputs)
    )
    result = solver.plan(cost_expr)
    if config.dump_cost_expr_file and cost_expr is not None:
        assert inputs is not None
        operations = flat_view(graph.operations)
        # The objective as solved: its terms, the chosen symbol values and
        # the evaluated prices, for the summarize-sdsc skill.
        from torch_spyre._inductor.dump_common import (
            emit_json_line,
            origin_op_name,
        )

        # No graph identity: the kernel name and directory hash are
        # assigned at codegen, and `get_output_names()` is empty here. A
        # reader pairs records to kernels by position -- they are appended
        # in solve order -- so a counter would add only process-global state.
        #
        # Ops are named twice because the numeric cost dump names them
        # twice: `op_names` matches its block heading and is what a human
        # reads, `op_ids` matches its `output opN` line and is unique, so it
        # is the key that joins the two dumps.
        op_names, op_ids = {}, {}
        for op in operations or ():
            # All three names or none: a half-written pair would leave the
            # two maps disagreeing about which ops exist.
            try:
                named = (op.get_name(), origin_op_name(op), op.get_operation_name())
            except Exception:  # pragma: no cover - naming is best-effort
                continue
            op_names[named[0]], op_ids[named[0]] = named[1], named[2]
        context = {
            "op_names": op_names,
            "op_ids": op_ids,
            "env": {
                # Per SOLVE, not per run: the head-major attention path
                # caps it for its own compile and leaves the rest at 32.
                "sencores": config.sencores,
                "lx_capacity": settings.size,
                "solver": settings.layout_planning.__name__,
                "allocator": "plan_allocation",
            },
            "solve": dict(solver.solution.stats) if solver.solution else {},
        }
        emit_json_line(
            config.dump_cost_expr_file,
            cost_expr_record(
                cost_expr,
                inputs.bundle_terms,
                result,
                _COST_PARAMS,
                solver.off_expression_ns(),
                solver.score_ns(),
                context=context,
                core_tiebreak=core_tiebreak(inputs),
                tile_tiebreak=tile_tiebreak(inputs),
            ),
        )
    return result


def finalize_lx_relayouts(
    allocation: Sequence[LifetimeBoundBuffer],
) -> list[LXRelayoutPlan]:
    """Turn the solver's fired relayouts into materializable plans.

    The solver already guaranteed everything the placement path checks
    after the fact: the copy's residency IS the decision, the served
    consumers' division pairs are pinned by the literals that require
    the copy resident, and the 2D no-overlap kept source and copy
    disjoint. The fired ``ChosenRelayout`` records carry the views the
    enumeration
    priced, so nothing is re-derived here: the fired edges regroup by
    (source, destination view), the committed divisions and the copy's
    address are checked against them, and ``materialize_lx_relayouts``
    gets one plan per fired group.
    """
    by_name = {b.name: b for b in allocation}
    fired = FiredRelayoutGroup.from_chosen(
        chosen
        for consumer in allocation
        for chosen in getattr(consumer, "chosen_relayouts", {}).values()
    )
    plans: list[LXRelayoutPlan] = []
    for group in fired:
        source = by_name[group.parent]
        copy = by_name[relayout_copy_name(group.parent, group.group)]
        assert source.chosen_division == group.source_division, (
            f"relayout group {group.parent}/g{group.group} chose source "
            f"division {group.source_division} but {source.chosen_division} "
            "was committed"
        )
        assert source.address is not None, (
            f"relayout source {group.parent} has no LX address"
        )
        assert copy.address == group.destination_address, (
            f"relayout group {group.parent}/g{group.group}: consumers read the "
            f"copy at {group.destination_address} but it was placed at "
            f"{copy.address}"
        )
        for member in group.members:
            consumer = by_name[member.candidate.consumer]
            assert consumer.chosen_division == member.candidate.consumer_division, (
                f"relayout pair ({group.source_division}, "
                f"{member.candidate.consumer_division}) disagrees with committed "
                f"division {consumer.chosen_division} on {group.parent} -> "
                f"{consumer.name}"
            )
        plans.append(group.plan(source.address))
    return plans


def post_solve(
    graph: GraphLowering,
    allocation: Sequence[Any],
    accepted_lx_relayouts: Sequence[LXRelayoutPlan],
    drain_plans: Mapping[str, DrainPlan],
    carry: CarryOwnership,
) -> None:
    """Check each drain the solve committed to LX against the carry's
    division pairs, before anything is written. ``graph`` and the accepted
    relayouts are not read here: they are what the allocation-map capture
    (``tools/lx_planning/allocation_maps``) records at this seam."""
    by_name = {b.name: b for b in allocation}
    for name, plan in drain_plans.items():
        storage = by_name.get(name)
        if storage is not None and storage.address is not None:
            _assert_drain_division_pairs(carry, storage, by_name, plan)


def warn_spilled_carries(allocation: Sequence[Any], carry: CarryOwnership) -> None:
    """Warn for each carry whose extra writers all had an ownership edge
    but which the solve still left in HBM."""
    for buffer in allocation:
        writers = carry.writers.get(buffer.name)
        if writers and buffer.address is None:
            logger.warning(
                "loop carry %s with writers %s spilled to HBM: %s",
                buffer.name,
                ", ".join(writers),
                buffer.spill_reason or "not chosen by the solve",
            )


def spill_reasons(
    graph: GraphLowering, allocation: Sequence[LifetimeBoundBuffer]
) -> dict:
    # Surface the solver's per-buffer spill causes so the LX-pinning debug
    # log reports why each buffer landed in HBM, on par with the other
    # allocators.
    reasons = {b.name: b.spill_reason for b in allocation if b.spill_reason is not None}
    if any(
        getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False)
        for op in all_ops(graph.operations)
    ):
        # The ops a tiling added to the graph were never in the solve, and
        # the log reads an op with no reason as resident.
        planned = {buffer.name for buffer in allocation}
        for op in all_ops(graph.operations):
            if op.name in planned or not getattr(
                op, JOINT_TILING_AND_DIVISION_ATTR, False
            ):
                continue
            layout = getattr(op, "layout", None)
            if "lx" not in getattr(layout, "allocation", {}):
                reasons.setdefault(op.name, "added by coarse tiling")
    return reasons


@dataclass(frozen=True)
class AllocatorSettings:
    """What one LX plan is made with: the solver family, the LX size, the passes
    around the plan, and whether the divisions are pinned.

    ``layout_planning`` is the class of a core-division-aware solver family: the
    OR-Tools ``OrToolsFamily`` (ILP) or ``SAFamily``. The ortools-missing fallback
    to ``SAFamily`` lives in :func:`select_allocator`. A solve is single-use, so
    :func:`build_solver` builds a fresh one per plan rather than holding a live
    instance. ``pin_divisions`` keeps every op's division as work division
    committed it, so the solve plans placement, relayouts and tilings only.
    """

    layout_planning: Any
    size: int
    pre_optimization_passes: Sequence[ScratchpadOptimizationPass] = ()
    post_optimization_passes: Sequence[ScratchpadOptimizationPass] = ()
    pin_divisions: bool = False

    def __post_init__(self) -> None:
        if config.lx_planner_relayout and not self.decides_lx_relayouts:
            logger.debug(
                "%s does not decide LX relayouts; continuing without relayout",
                self.layout_planning.__name__,
            )

    @property
    def decides_lx_relayouts(self) -> bool:
        return self.layout_planning.decides_lx_relayouts()

    @property
    def tilings_from_menu(self) -> bool:
        return self.layout_planning.tilings_from_menu()

    @property
    def takes_span_overflow_tilings(self) -> bool:
        """Takes span-overflow menus (``plan_graph``'s
        ``span_overflow_menus``): it takes tilings off its menus."""
        return self.tilings_from_menu


def build_solver(
    settings: AllocatorSettings, hardware: Hardware, buffers: Sequence[Any]
) -> BufferedFamily:
    """Bind a fresh solve to ``buffers``: the family ``settings`` name."""
    assert settings.layout_planning is not None
    return BufferedFamily(
        family_for(settings.layout_planning.SOLVER, hardware), list(buffers)
    )


def plan_graph(
    graph: GraphLowering,
    settings: AllocatorSettings,
    *,
    span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
):
    """Run pre-passes, assign LX addresses to eligible buffers, then run post-passes.

    The skeleton: pre-passes -> read the optimization graph -> build the buffers
    -> solve -> finalize relayouts -> check drains -> apply (the only step that
    writes the plan into ``graph``) -> record reasons -> log -> post-passes.

    Args:
        graph: Lowered graph whose buffers will be assigned LX scratchpad
            addresses where viable.
        settings: What the plan is made with.
        span_overflow_menus: Name of each op whose span-overflow tiling is
            left to the solve -> the tilings the solve picks from. Only
            settings that take them are given any
            (:func:`allocator_plans_span_overflow`).
    """
    with timing_recorder.stage("stage:Scratchpad:run_passes"):
        run_passes(settings.pre_optimization_passes, graph)
    # The state the solve prices: built once, after the pre-passes, and passed
    # down as an argument. Nothing edits the graph
    # between here and the solve (measured over 419 plan_graph runs for
    # loop queries A1). While the loop checks are on, ``check_current``
    # detects a change to the op list (an op's identity or order) or to the
    # loops each op runs in (an op re-wrapped in a new node, or moved into or
    # out of a body). A rewrite that reconstructs an op
    # (``redirect_computed_buffer_reads``) is a new op and is caught; a change
    # made in place to the same op object is not.
    # An op the program does not hold raises ``KeyError``.
    program = LoopProgram(graph)
    optimization_graph, hardware = build_optimization_graph(
        graph,
        settings,
        program=program,
        span_overflow_menus=span_overflow_menus,
    )
    with timing_recorder.stage("stage:Scratchpad:prepare_buffers"):
        # The post-loop drain plans were validated exactly once, by the read of
        # the solve: the residency gate, the lifetime extension and the push
        # all consume this same object.
        buffers, carry = prepare_buffers(
            optimization_graph,
            graph,
            program=program,
            size=settings.size,
            layout_planning=settings.layout_planning,
            cost_params=_COST_PARAMS,
        )
    with timing_recorder.stage("stage:Scratchpad:build_solver"):
        solver = build_solver(settings, hardware, buffers)
    with timing_recorder.stage("stage:Scratchpad:solve"):
        allocation = solve_allocation(
            solver,
            graph,
            optimization_graph,
            hardware,
            program=program,
            settings=settings,
            span_overflow_menus=span_overflow_menus,
        )
    with timing_recorder.stage("stage:Scratchpad:finalize_relayout"):
        accepted_lx_relayouts = finalize_lx_relayouts(allocation)
    with timing_recorder.stage("stage:Scratchpad:post_solve"):
        post_solve(
            graph,
            allocation,
            accepted_lx_relayouts,
            solve_facts(optimization_graph).drain_plans,
            carry,
        )
    with timing_recorder.stage("stage:Scratchpad:push_allocation"):
        apply_allocation(
            graph, optimization_graph, hardware, allocation, accepted_lx_relayouts
        )
    with timing_recorder.stage("stage:Scratchpad:spill_reasons"):
        reasons = spill_reasons(graph, allocation)
    log_solver_decisions(graph, allocation)
    warn_spilled_carries(allocation, carry)
    with timing_recorder.stage("stage:Scratchpad:log_pinning"):
        log_lx_pinning(graph, reasons)
    with timing_recorder.stage("stage:Scratchpad:run_passes"):
        run_passes(settings.post_optimization_passes, graph)


def run_passes(
    passes: Sequence[ScratchpadOptimizationPass], graph: GraphLowering
) -> None:
    for p in passes:
        p.apply_pass(graph)


def build_optimization_graph(
    graph: GraphLowering,
    settings: AllocatorSettings,
    *,
    program: LoopProgram,
    span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
) -> tuple[SpyreOptimizationGraph, Hardware]:
    """Read the lowering into the optimization graph the solve is built from, and
    the card it is for.

    ``program`` is ``graph``'s, built by ``plan_graph``. What the solve
    reads of each buffer, and the divisions it chooses from, are read with the
    graph."""
    hardware = replace(
        HARDWARE[config.hardware], cores=config.sencores, lx_bytes=settings.size
    )
    solve = SolveReadOptions(
        program,
        (),
        settings.decides_lx_relayouts,
        relayout_pricing(settings),
    )
    with timing_recorder.stage("stage:Scratchpad:build_graph"):
        builder = Builder(hardware)
        optimization_graph = builder.build(
            graph,
            # Every op's work division is not committed before the solve.
            division_is_fixed=False,
            solve=solve,
            menus=division_menus(settings),
            span_overflow_menus=span_overflow_menus,
        )
        report_unmatched_ops(builder.unmatched)
    return optimization_graph, hardware


def relayout_pricing(settings: AllocatorSettings) -> RelayoutPricing | None:
    """What the relayout candidates are priced and bounded by, or ``None`` where
    the solve reads none: it does not decide relayouts, or they are off."""
    if (
        not settings.decides_lx_relayouts
        or not config.lx_planner_relayout
        or not config.lx_solver_relayout
        or config.ktir_emitter
    ):
        return None
    return RelayoutPricing(settings.size, _COST_PARAMS)


def division_menus(settings: AllocatorSettings) -> DivisionMenus:
    """How the divisions the solve chooses from are read, as this solver asks
    for them."""
    return DivisionMenus(
        tilings_from_menu=settings.tilings_from_menu, pin_all=settings.pin_divisions
    )


def apply_allocation(
    graph: GraphLowering,
    optimization_graph: SpyreOptimizationGraph,
    hardware: Hardware,
    allocation: Sequence[LifetimeBoundBuffer],
    accepted_lx_relayouts: Sequence[LXRelayoutPlan],
) -> None:
    """Read the solver's plan onto the optimization graph and apply it to
    ``graph``. ``apply_plan`` checks every decision and raises
    ``RuleViolation`` on a plan that breaks a rule."""
    read_back_allocation(
        optimization_graph,
        hardware,
        graph,
        allocation,
        accepted_lx_relayouts,
        handoffs=_in_place_handoff_children(allocation, set(graph.graph_input_names)),
    )
    apply_plan(optimization_graph, graph, hardware)
    # The logs read residency off the solver's buffers, so record on them what
    # collective output staging placed.
    staged = {n.name: n for n in optimization_graph.nodes if n.drain_readers}
    for buffer in allocation:
        node = staged.get(buffer.name)
        if node is not None:
            buffer.address, buffer.lx_view = node.offset, node.view
            buffer.spill_reason = None


def log_lx_pinning(graph: GraphLowering, reasons: dict) -> None:
    """Log the final LX pinning decision for every op in the graph."""
    # Skip the per-op getattr walk unless DEBUG is on.
    if not logger.isEnabledFor(logging.DEBUG):
        return
    for op in all_ops(graph.operations):
        reason = reasons.get(op.name, "lx")
        logger.debug("lx_pinning: %s (%s) → %s", op.name, op_short_name(op), reason)


_LAYOUT_SOLVERS = ("cpsat", "simulated_annealing")


def _cpsat_solver_class() -> Any:
    """``OrToolsFamily``, or ``SAFamily`` when ortools is unavailable.

    Resolved to a class once, when the allocator is selected, so the
    capabilities the allocator asks of it are the chosen solver's.
    ``ortools_family`` imports without ortools and leaves ``cp_model``
    ``None``; it is imported lazily so every non-cpsat path skips it.
    """
    from torch_spyre._inductor.optimizer import ortools_family

    if ortools_family.cp_model is not None:
        return ortools_family.OrToolsFamily
    # Once per process: this runs for every compile.
    warn_once(
        logger,
        "cpsat_unavailable",
        "cpsat layout solver unavailable (%s); falling back to the "
        "simulated_annealing family.",
        ortools_family._CP_MODEL_IMPORT_ERROR or "ortools is not installed",
    )
    return SAFamily


def _solver_family_class() -> Any:
    """The solver family ``config.layout_solver`` names."""
    if config.layout_solver not in _LAYOUT_SOLVERS:
        raise ValueError(
            f"Invalid layout_solver config option '{config.layout_solver}': "
            "expected 'cpsat' or 'simulated_annealing'."
        )
    if config.layout_solver == "simulated_annealing":
        return SAFamily
    return _cpsat_solver_class()


def select_allocator() -> AllocatorSettings:
    """Build the scratchpad allocator and inject its layout solver from config.

    This is the single place that maps config to an (allocator, solver) pair, so
    the allocators themselves take an explicit solver factory and never inspect
    config. The solver is the family ``layout_solver`` names: ``"cpsat"`` is
    :class:`OrToolsFamily` (:class:`SAFamily` when ortools is unavailable) and
    ``"simulated_annealing"`` is :class:`SAFamily`.

    The settings are :class:`AllocatorSettings` either way. Without
    ``co_optimizing_lx_planning`` it keeps every op's division as work division
    committed (``pin_divisions``): the same model, solved for placement, relayouts
    and tilings with a menu of one division per op.
    """
    size = _lx_planning_size()
    solver_cls = _solver_family_class()

    # LxContextSwitchingPass replaces PR3683's blanket "never pin a buffer to
    # LX across an extern kernel" guard with a real fix (bracket the risky
    # call with per-buffer dump/restore instead). Both are gated by the same
    # flag -- see the matching comments on _extern_kernel_in_live_range's two
    # call sites -- so this list is empty exactly when that guard is active.
    # Imported locally: lx_context_switching imports ScratchpadOptimizationPass
    # from this module, so a top-level import here would be circular.
    from torch_spyre._inductor.scratchpad.lx_context_switching import (
        LxContextSwitchingPass,
    )

    post_optimization_passes: list[ScratchpadOptimizationPass] = (
        [LxContextSwitchingPass()] if config.enable_lx_context_switching else []
    )

    if config.co_optimizing_lx_planning and solver_cls is SAFamily:
        return AllocatorSettings(layout_planning=SAFamily, size=size)
    return AllocatorSettings(
        layout_planning=solver_cls,
        size=size,
        post_optimization_passes=post_optimization_passes,
        pin_divisions=not config.co_optimizing_lx_planning,
    )


def solve_decides_work_division() -> bool:
    """Whether the LX planning solve chooses the split of every op it can
    enumerate, so work division can be left to it (``defer_work_division``).

    True exactly when :func:`select_allocator` builds a
    :class:`AllocatorSettings` that do not pin the divisions: with
    ``co_optimizing_lx_planning`` on and a known ``layout_solver``. An allocator
    that pins them keeps the committed split as it is.
    """
    return (
        config.lx_planning
        and config.co_optimizing_lx_planning
        and config.layout_solver in _LAYOUT_SOLVERS
    )


def allocator_plans_span_overflow(
    allocator: AllocatorSettings, graph: GraphLowering
) -> bool:
    """Whether LX planning with ``allocator`` runs the span-overflow planner on
    ``graph``, in place of the span-overflow pass, so that the solve picks the
    tilings (:func:`_plan_span_overflow`).

    This is the one switch for who runs the planner. LX planning asks it about
    the allocator it runs, and the pass about the configured allocator
    (:func:`solve_decides_span_overflow_tiling`), so a patch here switches both.

    Span-overflow tiling must be on, and the allocator must take span-overflow
    menus. That is CP-SAT with ortools. The annealer and the placement-only
    allocators keep the pass. Work division must
    be left to the solve as well (:func:`solve_decides_work_division`), because
    the planner's tilings are then applied after work division.

    A graph with sharded placements is planned here too, so the answer does not
    depend on ``graph``; callers and tests still pass it.
    """
    del graph
    if config.ignore_span_overflow_hints or not solve_decides_work_division():
        return False
    return allocator.takes_span_overflow_tilings


def solve_decides_span_overflow_tiling(graph: GraphLowering) -> bool:
    """Whether LX planning with the allocator :func:`select_allocator` builds
    runs the span-overflow planner on ``graph``, in place of the pass
    (:func:`allocator_plans_span_overflow`). The span-overflow pass asks this.
    """
    # The cheap checks first, so no allocator is built when the answer is no.
    if config.ignore_span_overflow_hints or not solve_decides_work_division():
        return False
    try:
        allocator = select_allocator()
    except ValueError:
        # A solver config select_allocator refuses; plan_allocation raises it.
        return False
    return allocator_plans_span_overflow(allocator, graph)


def _plan_span_overflow(
    allocator: AllocatorSettings, graph: GraphLowering
) -> SpanOverflowTilings:
    """Run the span-overflow planner here, in place of its pass, when
    ``allocator``'s solve picks the tilings. Otherwise return no tilings.

    :func:`allocator_plans_span_overflow` decides whether it does. The pass
    calls the same function with the configured allocator, so exactly one of
    the two runs the planner.

    A group the solve cannot take is tiled at once, with the planner's
    tilings, before the allocator reads the graph. The caller passes the menus
    of the other groups' ops to ``plan_graph``, and tiles those groups
    (``left``) itself if the solve fails.
    """
    if not allocator_plans_span_overflow(allocator, graph):
        return SpanOverflowTilings({}, [], [], [])
    with timing_recorder.stage("stage:Scratchpad:span_overflow_tilings") as event:
        tilings = span_overflow_tilings(graph)
    event.meta["menu_ops"] = len(tilings.menus)
    event.meta["left_groups"] = len(tilings.left)
    event.meta["kept_groups"] = len(tilings.kept)
    apply_planner_tilings(graph, tilings.kept, tilings.dim_hint_assignments)
    return tilings


def plan_allocation(
    lowering: GraphLowering,
    allocator: Optional[AllocatorSettings] = None,
) -> None:
    """The LX planning pass: assign LX scratchpad addresses to eligible buffers
    in a lowered graph. It does nothing unless ``config.lx_planning`` is set.

    Called after stickification and core-division are complete. Graph operations
    are expected to be in topological order as guaranteed by GraphLowering.

    Args:
        lowering: Lowered graph to plan scratchpad memory for.
        allocator: Settings to plan with. Defaults to the config-selected ones
            (see :func:`select_allocator`).
    """
    if not config.lx_planning:
        return
    graph = lowering
    if allocator is None:
        allocator = select_allocator()
    span_overflow = _plan_span_overflow(allocator, graph)
    try:
        plan_graph(graph, allocator, span_overflow_menus=span_overflow.menus)
    except InfeasiblePlan as error:
        raise InfeasiblePlan(_infeasible_message(error, graph)) from error
    except SolveError as error:
        # The solve ended with no plan and no proof that none exists, in time or
        # for a reason of its own. Strong exception guarantee: SolveError comes
        # from the solve, or from the span-overflow menu check before it
        # (``DivisionMenus.build``), before the allocator commits divisions,
        # relayouts or addresses, and select_allocator configures no pre-passes.
        # The one change to the graph before it is _plan_span_overflow's: the
        # span-overflow groups the solve cannot take, tiled with the planner's
        # tilings, which the fallback keeps. So a second allocator can plan the
        # graph from the start.
        # A second solve with the SA family differs from a first one only when
        # the failed solve was not SA's, or when the groups left to it are tiled
        # now: SAFamily raises no SolveError of its own, so the only one it can
        # meet is the menu check above, which fires after those groups were tiled.
        if allocator.layout_planning is SAFamily and not span_overflow.left:
            raise
        # Keep the failed allocator's post-allocation passes: select_allocator
        # adds LxContextSwitchingPass under the same flag that lets residency skip
        # the extern-kernel liveness guard, so dropping it would leave LX buffers
        # unprotected across FallbackKernel calls.
        logger.warning(
            "LX layout solve failed with layout_solver=%s (%s); planning with the "
            "simulated annealing solver instead",
            config.layout_solver,
            error,
        )
        # Tile what was left to the failed solve, as the pass would have.
        apply_planner_tilings(
            graph, span_overflow.left, span_overflow.dim_hint_assignments
        )
        plan_graph(graph, _annealing_allocator(allocator))


def work_div_hinted_op_names(graph: GraphLowering) -> list[str]:
    """Names of the ops that carry a user ``spyre_hint(work_div=...)``, in
    program order."""
    return [
        op.get_name()
        for op in all_ops(graph.operations)
        if has_work_div_hint(op)  # type: ignore[arg-type]
    ]


def _infeasible_message(error: InfeasiblePlan, graph: GraphLowering) -> str:
    """The message of a compile that fails because no plan can meet the
    constraints: the reason, and the ops whose user hints may be what made it so."""
    hinted = work_div_hinted_op_names(graph)
    if hinted:
        cause = (
            "Ops with user work_div hints, which the card may not be able to meet "
            f"together: {', '.join(hinted)}."
        )
    else:
        cause = (
            "No op has a user work_div hint, so a decision a compiler pass pinned "
            "breaks a rule; this is a compiler bug."
        )
    return f"LX planning proved that no plan meets the constraints. {cause} {error}"


def _annealing_allocator(failed: AllocatorSettings) -> AllocatorSettings:
    """The settings that plan a graph after ``failed``'s solve found no plan: the
    SA family, with everything else as it was."""
    return replace(failed, layout_planning=SAFamily)
