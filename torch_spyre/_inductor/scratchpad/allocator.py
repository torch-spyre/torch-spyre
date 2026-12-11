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

import functools
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

from torch._inductor.ir import (
    ComputedBuffer,
    Operation,
)
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    op_short_name,
)
from torch_spyre._inductor.work_division import (
    OpSplitSpace,
    build_op_split_space,
    divide_deferred_ops,
    has_work_div_hint,
)
from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.loop_facts import JOINT_TILING_AND_DIVISION_ATTR
from torch_spyre._inductor.wsr.coarse_tile import _uneven_output_dim
from torch_spyre._inductor.wsr.loop_tiling_common import is_uneven_tiling
from torch_spyre._inductor.wsr.tile_prediction import predict_frame
from torch_spyre._inductor.scratchpad.plan_solver import (
    cost_expr_record,
    CoreDivision,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
    SolveError,
    BufferType,
    RelayoutCopyBuffer,
    build_relayout_copy,
    relayout_copy_name,
)
from torch_spyre._inductor.scratchpad.sog.apply_plan import apply_plan
from torch_spyre._inductor.scratchpad.sog.buffer_reader import (
    handoff_child_start,
    handoff_parent_end,
)
from torch_spyre._inductor.scratchpad.sog.keep_pre_solve import (
    keep_pre_solve_decisions,
)
from torch_spyre._inductor.scratchpad.sog.builder import Builder
from torch_spyre._inductor.scratchpad.sog.division_inputs import (
    core_division,
    division_lists,
    menu_indices,
    pending_pin_menus,
)
from torch_spyre._inductor.scratchpad.sog.division_pairs import (
    parent_residency_edges,
)
from torch_spyre._inductor.scratchpad.sog.division_menus import DivisionMenus
from torch_spyre._inductor.scratchpad.sog.family import Family, family_for
from torch_spyre._inductor.scratchpad.sog.cost import (
    bundle_cost_terms,
    extra_tile_tiebreak,
    idle_core_tiebreak,
)
from torch_spyre._inductor.scratchpad.sog.cost_inputs import CostInputs, stood_in_for
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.hardware import HARDWARE, Hardware
from torch_spyre._inductor.scratchpad.sog.ortools_inputs import (
    BufferedFamily,
    plan_buffers,
)
from torch_spyre._inductor.scratchpad.sog.relayout_edges import intern_view_group
from torch_spyre._inductor.scratchpad.sog.solve_facts import (
    RelayoutPricing,
    SolveReadOptions,
)
from torch_spyre._inductor.scratchpad.sog.solver_inputs import (
    CarryOwnership,
    carry_ownership,
    carry_read_pairs,
    drained_accesses,
    input_clone_divisions,
    in_place_candidates,
    op_buffer_names,
    producer_division_pairs,
    relayout_edge_over_kept_divisions,
    residency_by_buffer,
    solve_facts,
    uses_by_name,
    widened_end_overrides,
    widened_start_overrides,
    with_widening,
)
from torch_spyre._inductor.scratchpad.sog.tiling import TileSpec
from torch_spyre._inductor.scratchpad.sa_cooptimizer import SAFamily
from torch_spyre._inductor.scratchpad.utils import (
    round_up_to_alignment,
    clone_at_graph_boundaries,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    MAX_SEARCH_TILE_DEPTH,
    SpanOverflowTilings,
    apply_planner_tilings,
    span_overflow_tilings,
)
from torch_spyre._inductor.constants import (
    SPYRE_LX_ALLOCATION_GRANULARITY_BYTES,
    SPYRE_LX_BYTES,
)

from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_facts import (
    enclosing_loops,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.scratchpad.lx_relayout import (
    FiredRelayoutGroup,
    RelayoutCandidate,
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
    # derate is exactly 1. CP-SAT cannot lower their fractional powers of a symbolic
    # tile height at all (the whole cost objective would fall back to the
    # lexicographic one). The annealer can, but is misled by them: the underfill
    # derate divides a whole bundle's memory term by the efficiency of its smallest
    # tile, which over-prices a tile several times over on real decoder blocks.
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
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads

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


def _sibling_pinned_divisions(
    parent: str,
    parent_coarse_tiled: bool,
    cd_parent_matches: Optional[dict[str, list[tuple[int, int]]]],
) -> frozenset[int]:
    """Consumer divisions another parent already matches for free, which
    ``_cap_relayout_groups`` keeps past the cap.

    Only for a coarse-tiled parent, the edges solver_relayout_edge_context's
    same-tile-group exception admits. Elsewhere a sibling usually matches most
    consumer divisions, and pinning them all would leave the edge uncapped.
    """
    if not parent_coarse_tiled:
        return frozenset()
    return frozenset(
        j
        for other_parent, pairs in (cd_parent_matches or {}).items()
        if other_parent != parent
        for _, j in pairs
    )


def _assert_drain_division_pairs(
    graph: SpyreOptimizationGraph,
    carry: CarryOwnership,
    buffers_by_name: Mapping[str, LifetimeBoundBuffer],
) -> None:
    """Fail-fast check that each planned drain the solver committed to LX has its
    storage and update on divisions the carry edge admits.

    The admitted ``(storage, update)`` division pairs are the ones
    ``constrain_residency`` gated on, so a resident storage whose update does not
    match its slicing never emits a drain. A failure is an internal error, not a
    decline.
    """
    for storage_name, drain in solve_facts(graph).drains.items():
        storage_buffer = buffers_by_name.get(storage_name)
        if storage_buffer is None or storage_buffer.address is None:
            continue
        update_buffer = buffers_by_name.get(drain.update_name)
        if not isinstance(storage_buffer, CoreDivisionBuffer) or not isinstance(
            update_buffer, CoreDivisionBuffer
        ):
            raise AssertionError(
                f"drain plan for {storage_name}: storage or update is not a "
                "core-division solver buffer"
            )
        if (
            storage_buffer.chosen_division is None
            or update_buffer.chosen_division is None
        ):
            raise AssertionError(
                f"drain plan for {storage_name}: solver left the storage or "
                "update division unchosen"
            )
        _, admitted = carry.writer_pairs.get(drain.update_name, ("", []))
        chosen = (storage_buffer.chosen_division, update_buffer.chosen_division)
        if chosen not in admitted:
            raise AssertionError(
                f"drain plan for {storage_name}: committed divisions {chosen} "
                "are not an admitted carry pair"
            )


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


def _timed(suffix: str) -> Callable[[Callable], Callable]:
    """Time the function as the region ``stage:Scratchpad:<suffix>``.

    The per-pass timer sees the whole of LX planning as one region, which is a
    significant fraction of frontend compile and says nothing of which part.
    ``timing_recorder.stage`` is inert unless ``TORCH_SPYRE_TIMING=1``, so this costs
    one Python frame per call on a production compile. A suffix is spelled out
    rather than derived from the function name so a rename keeps the metric the
    sweeps already hold; ``tests/test_scratchpad_substage_timers.py`` lists them.
    """
    region = f"stage:Scratchpad:{suffix}"

    def decorate(function: Callable) -> Callable:
        @functools.wraps(function)
        def timed(*args, **kwargs):
            with timing_recorder.stage(region):
                return function(*args, **kwargs)

        timed._stage = region  # type: ignore[attr-defined]
        return timed

    return decorate


def plan_allocation(lowering: GraphLowering) -> None:
    """Plan the LX scratchpad of a lowered graph: tile what the solve leaves to the
    span-overflow planner, solve, check and apply the plan, and run the post passes.

    A solve with no plan leaves every buffer in HBM (:func:`plan_nothing`). Runs
    after stickification, with the ops in topological order.
    """
    hardware = _planning_hardware()
    family = family_for(config.layout_solver, hardware)
    span_overflow = _plan_span_overflow(family, lowering)
    try:
        _solve_and_apply_plan(
            lowering, family, hardware, span_overflow_menus=span_overflow.menus
        )
    except SolveError as error:
        # Strong exception guarantee: SolveError comes from the solve, or from the
        # span-overflow menu check before it (``_division_map``), before anything
        # commits divisions, relayouts or addresses, and no pass runs before it.
        # The one change to the graph before it is _plan_span_overflow's: the
        # span-overflow groups the solve cannot take, tiled with the planner's
        # tilings. The groups left to the failed solve take the planner's tilings
        # too, before the deferred ops are divided.
        apply_planner_tilings(
            lowering, span_overflow.left, span_overflow.dim_hint_assignments
        )
        plan_nothing(lowering, f"layout_solver={config.layout_solver}: {error}")


def _planning_hardware() -> Hardware:
    """The card for this plan, with the cores and LX capacity the pass runs at."""
    return replace(
        HARDWARE[config.hardware],
        cores=config.sencores,
        lx_bytes=_lx_planning_size(),
    )


def _post_optimization_passes(family: Family) -> list[ScratchpadOptimizationPass]:
    """The passes that run after the plan is applied.

    LxContextSwitchingPass replaces PR3683's blanket "never pin a buffer to LX
    across an extern kernel" guard with a real fix (bracket the risky call with
    per-buffer dump/restore instead). Both are gated by the same flag -- see the
    matching comments on _extern_kernel_in_live_range's two call sites -- so this
    list is empty exactly when that guard is active.
    """
    if config.co_optimizing_lx_planning and isinstance(family, SAFamily):
        return []
    # Imported locally: lx_context_switching imports ScratchpadOptimizationPass
    # from this module, so a top-level import here would be circular.
    from torch_spyre._inductor.scratchpad.lx_context_switching import (
        LxContextSwitchingPass,
    )

    return [LxContextSwitchingPass()] if config.enable_lx_context_switching else []


def _solve_and_apply_plan(
    lowering: GraphLowering,
    family: Family,
    hardware: Hardware,
    *,
    span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
) -> None:
    """Build the optimization graph, solve it with ``family``, write the plan into
    ``lowering`` and run the post passes.

    Args:
        span_overflow_menus: Name of each op whose span-overflow tiling is left to
            the solve -> the tilings the solve picks from. Only a family that takes
            tilings off the menu is given any (:func:`family_plans_span_overflow`).
    """
    post_passes = _post_optimization_passes(family)
    graph = _build_optimization_graph(
        lowering, hardware, family, span_overflow_menus=span_overflow_menus
    )
    # The state the solve prices: built once, and passed down as an argument.
    # Nothing edits the graph between here and the solve (measured over 419
    # plan_allocation runs for loop queries A1). While the loop checks are on,
    # ``check_current`` detects a change to the op list (an op's identity or
    # order) or to the loops each op runs in (an op re-wrapped in a new node, or
    # moved into or out of a body). A rewrite that reconstructs an op
    # (``redirect_computed_buffer_reads``) is a new op and is caught; a change made
    # in place to the same op object is not. An op the program does not hold raises
    # ``KeyError``.
    program = LoopProgram(lowering)
    buffers, carry = _prepare_buffers(
        lowering, graph, family, hardware.lx_bytes, program=program
    )
    solver = BufferedFamily(family=family, graph=graph, buffers=list(buffers))
    allocation = _solve(
        solver,
        lowering,
        hardware,
        program=program,
        span_overflow_menus=span_overflow_menus,
    )
    _finalize_lx_relayout_allocation(allocation)
    _post_solve(allocation, carry)
    _push_allocation(lowering, solver, hardware, carry)
    log_solver_decisions(lowering, allocation)
    _log_lx_pinning(lowering, _get_spill_reasons(lowering, allocation))
    _run_passes(post_passes, lowering)


@_timed("run_passes")
def _run_passes(
    passes: Sequence[ScratchpadOptimizationPass], lowering: GraphLowering
) -> None:
    for p in passes:
        p.apply_pass(lowering)


def _build_optimization_graph(
    lowering: GraphLowering,
    hardware: Hardware,
    family: Family,
    span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
) -> SpyreOptimizationGraph:
    """Read the lowering into the optimization graph the solve is built from."""
    with timing_recorder.stage("stage:Scratchpad:build_graph"):
        return Builder(hardware).build(
            lowering,
            solve=SolveReadOptions(RelayoutPricing(hardware.lx_bytes, _COST_PARAMS)),
            menus=_division_menus(family),
            span_overflow_menus=span_overflow_menus,
            solve_sticks=config.lx_solve_sticks,
        )


def _division_menus(family: Family) -> DivisionMenus:
    """The division menus the optimization graph is built with. Without
    ``co_optimizing_lx_planning`` every op keeps the division work division
    committed, so the solve places buffers and decides relayouts only."""
    return DivisionMenus(
        tilings_from_menu=family.tilings_from_menu(),
        pin_all=not config.co_optimizing_lx_planning,
    )


@_timed("log_pinning")
def _log_lx_pinning(lowering: GraphLowering, reasons: dict) -> None:
    """Log the final LX pinning decision for every op in the graph."""
    # Skip the per-op getattr walk unless DEBUG is on.
    if not logger.isEnabledFor(logging.DEBUG):
        return
    for op in lowering.operations:
        reason = reasons.get(op.name, "lx")
        logger.debug("lx_pinning: %s (%s) → %s", op.name, op_short_name(op), reason)


@_timed("push_allocation")
def _push_allocation(
    lowering: GraphLowering,
    solver: BufferedFamily,
    hardware: Hardware,
    carry: CarryOwnership,
) -> None:
    """Decode the plan onto the optimization graph, then write it into the
    lowering."""
    assert solver.solution is not None
    buffers_by_name = {buffer.name: buffer for buffer in solver.buffers}
    _assert_drain_division_pairs(solver.graph, carry, buffers_by_name)
    if config.lx_solve_sticks:
        keep_pre_solve_decisions(solver.graph)
    solver.family.read_back(solver.solution, solver.graph, lowering)
    apply_plan(solver.graph, lowering, hardware)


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
    op_by_name = {op.name: op for op in graph.operations}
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


class _DivisionMap(NamedTuple):
    """Every op's core-division candidates, and which of those lists are the
    whole legal space.

    A generated division has to be one the enumeration would have carried, so a
    solver may only generate for an op in ``enumerated``. An op pinned to its
    committed division (an offset-mutation component) or one whose candidates
    came from the pruning heuristic is deliberately narrower than its legal
    space, and is absent. ``menu_indices`` gives the entry of each op's full menu
    that each of its divisions came from, ``None`` where the lists are the menus.
    """

    divisions: dict[str, list[CoreDivision]]
    enumerated: set[str]
    menu_indices: dict[str, list[int]] | None = None


@_timed("prepare_buffers")
def _prepare_buffers(
    lowering: GraphLowering,
    graph: SpyreOptimizationGraph,
    family: Family,
    lx_bytes: int,
    *,
    program: LoopProgram,
) -> tuple[list[CoreDivisionBuffer], CarryOwnership]:
    """The buffers to hand the solver, and the loop carries the solve ties to
    their writers. ``program`` is ``lowering``'s, built by the caller."""
    in_place = in_place_candidates(graph)
    division_map = _division_map(graph)
    divisions = division_map.divisions
    pending = pending_pin_menus(graph)
    lowering_ops = {op.get_name(): op for op in lowering.operations}
    while True:
        buffers, carry = _build_cd_bound_buffers(
            lowering, graph, family, in_place, division_map, lx_bytes
        )
        if not pending:
            return buffers, carry
        pricing = {op.get_name(): op for op in _pricing_operations(lowering, buffers)}
        rejected = [
            name
            for name in pending
            if pricing.get(name) is None
            or pricing.get(name) is lowering_ops[name]
            # The priced op is the projection's stand-in for ``op``, which is
            # the one the program holds.
            or not _direct_read_candidates_priced(
                pricing[name],
                divisions[name],
                buffers,
                program=program,
                stands_in_for=stood_in_for(pricing[name], lowering_ops),
            )
        ]
        if not rejected:
            return buffers, carry
        for name in rejected:
            menu = pending.pop(name)
            assert menu.pin_index is not None
            fixed = core_division(menu.options[menu.pin_index])
            assert fixed.cores_used <= config.sencores, (
                f"{name}: fixed direct-read division over the "
                f"{config.sencores}-core budget"
            )
            if menu.pin_violation is not None:
                raise Unsupported(menu.pin_violation)
            logger.debug(
                "keep upstream division for %s: %s",
                name,
                "unproved or unpriced direct read",
            )
            divisions[name] = [fixed]
            assert division_map.menu_indices is not None
            division_map.menu_indices[name] = [menu.pin_index]
            division_map.enumerated.discard(name)
        # Menus affect input clones and relayouts. Rebuild their actual
        # allocation context and recheck the remaining expanded reads.
        # Rejection is monotonic, so this terminates after at most one pin
        # per deferred read, without changing the graph or the late proof.


def _direct_read_candidates_priced(
    op,
    divisions,
    buffers,
    *,
    program: LoopProgram,
    stands_in_for: Operation | None,
) -> bool:
    """Whether every candidate division of ``op``, the projected direct read
    standing in for ``stands_in_for`` (the graph's op), has a transport
    price. The trip is asked of ``stands_in_for``: ``program`` does not hold
    ``op``."""
    from torch_spyre._inductor.cost_model import transport_dma_cost_available
    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices

    if op is None or not any(buf.name == op.get_name() for buf in buffers):
        return False
    is_lx = {buf.name: buf.sym_is_lx for buf in buffers}
    return all(
        transport_dma_cost_available(
            extract_op_features(
                op,
                _work_slices(op, division),
                program=program,
                stands_in_for=stands_in_for,
                is_lx=is_lx,
            ),
            _COST_PARAMS,
        )
        for division in divisions
    )


def _pricing_operations(lowering, buffers):
    from torch_spyre._inductor.read_copy_elision import (
        project_transport_read_copies,
    )

    return project_transport_read_copies(
        lowering,
        {buf.name: [cd.splits for cd in buf.core_divisions] for buf in buffers},
        relayout_sources={
            buf.relayout_parent
            for buf in buffers
            if isinstance(buf, RelayoutCopyBuffer)
        },
    )


@_timed("solve")
def _solve(
    solver: BufferedFamily,
    lowering: GraphLowering,
    hardware: Hardware,
    *,
    program: LoopProgram,
    span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
) -> Sequence[Any]:
    """Assign LX addresses and divisions."""
    pricing_ops = _pricing_operations(lowering, solver.buffers)

    if config.auto_coarse_tiling and solver.family.linear_cost_only():
        # The cost model is flat in both axes the tiling search moves along:
        # it has no term for tile size and none for cut count, so every
        # candidate tiling scores identically and the choice falls to
        # whichever optimum the multi-worker portfolio reaches first (the
        # same graph drew 1, 2, 3 or 4 cuts run to run at one identical
        # objective value). Worse, it is not merely uninformative there --
        # #3810 makes it raise on symbolic args once an op is output-tiled.
        # Hand the solver no cost expression at all and let its
        # lexicographic ladder rank residency, cuts, parallelism and
        # division shape instead. Off this path the expression is unchanged
        # and still the objective.
        logger.debug(
            "cost objective skipped: auto_coarse_tiling makes tile size and "
            "cut count decision axes the cost model cannot score"
        )
        result = _plan_jointly(solver, None)
        assert not any(buffer.lx_relayout_plans for buffer in result), (
            "LX planning does not support fixed LX relayout plans"
        )
        return result

    # Feature extraction runs inside the same fallback: a candidate tiling
    # can raise Unsupported (an axis with no resolvable loop variable) or
    # ValueError (candidates on an already coarse-tiled op), and either
    # costs the objective, not the compile.
    # TypeError is in the set because a cost-model branch over an undecided
    # `is_lx`/`output_split` raises "cannot determine truth value of Relational"
    # rather than anything the model raises itself (issue #4233); every tiling
    # surface that did so now skips a symbolic tile height in `cost_model`, so this
    # only has to keep a FUTURE symbolic-hostile branch from killing a compile.
    # Losing the expression costs the objective, not correctness -- but it costs it
    # in BOTH engines now that #4164 has the annealer consume cost_expr: CP-SAT falls
    # back to its lexicographic solve and `_compile_score` returns None, dropping
    # the annealer to the memory-only objective. Nothing downstream reports that, so
    # log it here -- with the traceback, since the message alone ("cannot determine
    # truth value of Relational") names no op, bundle or term -- and honour
    # `_cpsat_warn_on_cost_expr` as `OrToolsFamily._lower_cost_expr` does.
    # Without that escape hatch a TypeError from ordinary drift, say a signature
    # change or a None in a term, is a silent objective loss no test can fail on.
    inputs: CostInputs | None = None
    try:
        inputs = CostInputs.from_lowering(
            lowering,
            solver.graph,
            solver.buffers,
            pricing_ops,
            _COST_PARAMS,
            program=program,
            span_overflow_menus=span_overflow_menus,
        )
        cost_expr = hardware.cost_model(solver.graph, inputs)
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
        cost_expr = None

    result = _plan_jointly(solver, cost_expr)
    if any(buffer.lx_relayout_plans for buffer in result):
        raise AssertionError("LX planning does not support fixed LX relayout plans")
    if config.dump_cost_expr_file and cost_expr is not None:
        assert inputs is not None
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
        for op in lowering.operations or ():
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
                "lx_capacity": hardware.lx_bytes,
                "solver": type(solver.family).__name__,
            },
            "solve": _solve_stats(solver),
        }
        emit_json_line(
            config.dump_cost_expr_file,
            cost_expr_record(
                cost_expr,
                bundle_cost_terms(inputs),
                result,
                _COST_PARAMS,
                _solve_stats(solver).get("off_expression_ns", {}),
                _solve_stats(solver).get("score_ns"),
                context=context,
                core_tiebreak=idle_core_tiebreak(inputs.priced_buffers(), _COST_PARAMS),
                tile_tiebreak=extra_tile_tiebreak(
                    inputs.span_overflow_buffers(), _COST_PARAMS
                ),
            ),
        )
    return result


def _plan_jointly(solver: BufferedFamily, cost_expr: Any) -> Sequence[Any]:
    """Choose each buffer's division and LX placement together."""
    solver.solution = plan_buffers(
        solver.family, solver.graph, solver.buffers, cost_expr
    )
    return solver.buffers


def _solve_stats(solver: BufferedFamily) -> dict:
    """What the solve cost and returned, for the cost-expression dump."""
    return dict(solver.solution.stats) if solver.solution else {}


@_timed("finalize_relayout")
def _finalize_lx_relayout_allocation(
    allocation: Sequence[LifetimeBoundBuffer],
) -> None:
    """Check each fired relayout group against the plan: the source keeps the
    division the group was priced for and has an LX address, the copy sits where
    its consumers read it, and each consumer keeps its priced division.

    The fired ``ChosenRelayout`` records carry the views the enumeration priced,
    so nothing is re-derived here; the native read-back makes the plans.
    """
    by_name = {b.name: b for b in allocation}
    fired = FiredRelayoutGroup.from_chosen(
        chosen
        for consumer in allocation
        for chosen in getattr(consumer, "chosen_relayouts", {}).values()
    )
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


@_timed("post_solve")
def _post_solve(allocation: Sequence[Any], carry: CarryOwnership) -> None:
    _warn_spilled_carries(allocation, carry)


def _warn_spilled_carries(allocation: Sequence[Any], carry: CarryOwnership) -> None:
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


@_timed("spill_reasons")
def _get_spill_reasons(
    lowering: GraphLowering,
    allocation: Sequence[LifetimeBoundBuffer],
) -> dict:
    """The spill reason of every buffer that did not land in LX, so the
    LX-pinning debug log says why each landed in HBM."""
    reasons = {b.name: b.spill_reason for b in allocation if b.spill_reason is not None}
    if any(
        getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False) for op in lowering.operations
    ):
        # The ops a tiling added to the graph were never in the solve, and
        # the log reads an op with no reason as resident.
        planned = {buffer.name for buffer in allocation}
        for op in lowering.operations:
            if op.name not in planned:
                reasons.setdefault(op.name, "added by coarse tiling")
    return reasons


def _division_map(graph: SpyreOptimizationGraph) -> "_DivisionMap":
    """Per-op core-division candidates for the joint-division solve, read from
    the optimization graph, which the builder filled with the menus."""
    divisions, enumerated = division_lists(graph)
    return _DivisionMap(divisions, enumerated, menu_indices(graph))


def _build_cd_bound_buffers(
    lowering: GraphLowering,
    graph: SpyreOptimizationGraph,
    family: Family,
    in_place: Optional[dict[str, list[str]]],
    division_map: "_DivisionMap",
    lx_bytes: int,
) -> tuple[list[CoreDivisionBuffer], CarryOwnership]:
    """Build the ``CoreDivisionBuffer``s handed to the solver.

    Every buffer carries its candidate divisions and is sized by its
    *total* device footprint plus its producer edges (``parent_proj``); the
    solver picks a division and divides by its ``output_partition``.
    Counted-loop lifetimes still filter unsafe in-place handoffs before the
    solver compares those total footprints.

    Each buffer also carries the same two relations *per candidate*, for a
    solver that generates divisions rather than indexing the list: the
    residency edge to each divided producer, and -- where
    :class:`_DivisionMap` allows one and the solver is one that generates
    (``family.generates_divisions()``) -- its op's split space.
    """
    divisions = division_map.divisions
    indices = (
        {name: list(range(len(divs))) for name, divs in divisions.items()}
        if division_map.menu_indices is None
        else division_map.menu_indices
    )
    # Per-plan interning of relayout destination views, per parent (see
    # _cd_parent_relayouts): group ids are only meaningful within one plan.
    relayout_view_groups: dict[str, dict[object, int]] = {}
    facts = solve_facts(graph)
    lifetimes = uses_by_name(graph)
    lifetime_start_overrides = widened_start_overrides(graph)
    # A planned drain is a new post-solve op that reads the carry storage
    # after the loop, so a graph-output storage must stay live to the graph
    # exit.  This is inside the solve, so the extension only removes reuse
    # and stays priced -- it adds no cost term and no capacity.
    lifetime_end_overrides = widened_end_overrides(graph, with_drains=True)
    # A collective has no division pair with any resident buffer, so its
    # edge to a carry would force the carry into HBM.  A planned drain is
    # what that collective (and every later access) reads instead, so those
    # edges do not exist.
    drained = drained_accesses(graph)
    in_place = {} if in_place is None else in_place
    op_by_name = {op.name: op for op in lowering.operations}
    graph_output_names = set(facts.output_names)
    readers_by_name: dict[str, list[ComputedBuffer]] = {}
    if family_chooses_tilings(family):
        for reader in lowering.operations:
            if isinstance(reader, ComputedBuffer):
                for name in {read.name for read in reader.get_read_writes().reads}:
                    readers_by_name.setdefault(name, []).append(reader)

    prep_cache: dict = {}
    buffers: list[CoreDivisionBuffer] = []
    # Ops whose menu offers a tiling: the solve decides their untiled-only
    # bars (``untiled_bar``) instead of the allocator.
    tileable = {
        name
        for name, divs in divisions.items()
        if any(not cd.tiling.is_untiled for cd in divs)
    }
    residency_by_buf = residency_by_buffer(graph, tileable)

    # Resolve every compiler-tagged carry before constructing any buffer.
    # If its aliased update cannot be represented as a physical-ownership
    # edge, fail closed by leaving the storage in HBM.  The storage usually
    # precedes its update in graph order, so doing this up front avoids
    # discovering the malformed contract after its solver record is built.
    carry = carry_ownership(graph, indices, residency_by_buf)

    input_clone_matches: dict[str, dict[str, list[tuple[int, int]]]] = {}
    # Consumer op name -> input clones for which it is the last reader, and so
    # may reuse the clone's LX slot in place (reverse-parent, #3212). Stays
    # empty unless cloning is on, making the reverse-parent block in the output
    # loop a no-op otherwise.
    last_consumer_clones: dict[str, list[str]] = {}
    op_name_by_tick = {
        buffer.tick: name
        for name, buffer in facts.buffers.items()
        if buffer.tick is not None
    }
    if clone_at_graph_boundaries():
        for input_name in _eligible_clone_inputs(graph):
            divs, matches = input_clone_divisions(graph, input_name, indices)
            # No division matched any consumer -> the clone has no valid core
            # division and could never reside, so don't hand an unplaceable
            # buffer to the solver (it would trip the >=1-division invariant).
            # The input simply stays in HBM, as it would uncloned.
            if not divs:
                continue
            input_clone_matches[input_name] = matches
            residency_by_buf[input_name] = None
            # Only the op at the clone's last-use tick both reads the clone and
            # writes its own output, so only it satisfies the single handoff
            # tick for reusing the clone's slot in place.
            last_use = lifetimes[input_name][-1]
            last_consumer_clones.setdefault(op_name_by_tick[last_use], []).append(
                input_name
            )
            buffers.append(
                CoreDivisionBuffer(
                    input_name,
                    facts.buffers[input_name].size,
                    lifetimes[input_name],
                    first_use_is_read=True,
                    in_place_parents=[],
                    core_divisions=divs,
                    parents=[],
                    cd_parent_matches={},
                    residency_reason=None,
                    lifetime=with_widening(
                        lifetimes[input_name],
                        lifetime_start_overrides.get(input_name),
                        lifetime_end_overrides.get(input_name),
                    ),
                    boundary=BufferType.Input,
                )
            )

    for output_name in op_buffer_names(graph):
        info = facts.buffers[output_name]
        uses = lifetimes[output_name]

        op = op_by_name.get(output_name)
        residency_reason = residency_by_buf[output_name]

        buf_divisions = divisions[output_name]
        # Drain plans can extend a parent's lifetime after the in-place
        # candidates were computed. Recheck adjacency with the same final
        # bounds handed to the solver so stale handoffs cannot reach it.
        parents = [
            parent
            for parent in in_place.get(output_name, [])
            if handoff_parent_end(parent, lifetimes, lifetime_end_overrides)
            == handoff_child_start(output_name, lifetimes, lifetime_start_overrides)
        ]
        size = info.size  # total footprint; solver divides per chosen cd
        parent_proj = [
            parent
            for parent in info.read_names
            if output_name not in drained.get(parent, ())
        ]
        # The SA-only inputs (residency_edges, division_space, tile_reads) hold
        # IR, so they are built from the lowering here, not read from the graph.
        residency_edges = (
            parent_residency_edges(
                op,
                parent_proj,
                op_by_name,
                prep_cache,
                residency_by_buf,
                graph=lowering,
            )
            if family.generates_divisions()
            else {}
        )
        cd_parent_matches = producer_division_pairs(
            graph,
            output_name,
            parent_proj,
            indices,
            residency_by_buf,
        )

        # A for_each_tile update writes through a MutationLayout whose
        # dependency is named after the update op, even though the bytes
        # belong to the persistent carry storage.  Model that write as a
        # producer -> consumer edge so a resident carry is legal only when
        # the solver chooses identical physical ownership for the initial
        # storage and every update.  A relayout cannot satisfy an in-place
        # write, so this edge deliberately has match pairs only.
        #
        # Folded into cd_parent_matches BEFORE _cd_parent_relayouts runs
        # (not after, as a prior version of this did): a sibling parent's
        # own relayout candidates get capped against cd_parent_matches
        # inside that call, and a cap that ran before the carry's matches
        # existed could prune away the one candidate that would have let
        # that sibling land on a division the carry already occupies for
        # free (cyang49's PR #5057 review). original_parent_proj (the
        # pre-carry snapshot) is what every "already a direct read"
        # membership check below is against, so a storage this same op
        # also reads directly keeps getting the intersected (update AND
        # read) match pairs either block alone would have produced,
        # independent of which block runs first -- and is what
        # _cd_parent_relayouts is called with: no carry-touched storage
        # name is ever added to parent_proj before that call, so it is
        # never offered as a relayout candidate at all (a relayout copy
        # taken before the update would be stale, whether or not the
        # storage happens to also be an ordinary read). Carry-touched
        # names are appended to the real parent_proj only afterward.
        original_parent_proj = list(parent_proj)
        carry_storage_names: list[str] = []
        carry_edge = carry.writer_pairs.get(output_name)
        if carry_edge is not None:
            storage_name, update_matches = carry_edge
            update_matches = list(update_matches)
            if storage_name in original_parent_proj:
                # If the update also reads the carry directly, both that
                # read and the aliased write must agree with its storage.
                read_matches = cd_parent_matches.get(storage_name)
                if read_matches is None:
                    update_matches = []
                else:
                    update_set = set(update_matches)
                    update_matches = [p for p in read_matches if p in update_set]
            carry_storage_names.append(storage_name)
            cd_parent_matches[storage_name] = update_matches

        # A read of a carry update reads the storage's bytes, so it must
        # agree with the storage's ownership too; otherwise a resident
        # carry reaches a reader that slices it differently, and kernel
        # preparation demotes it (#4990). A relayout copy taken before the
        # update would be stale, so this edge also has match pairs only.
        for storage_name, read_matches in carry_read_pairs(
            graph, carry, output_name, indices
        ).items():
            # Also checks carry_storage_names, not just original_parent_proj:
            # a storage that is THIS op's own carry-update target (recorded
            # above) but not a direct read never enters original_parent_proj,
            # so without this a self-overlap -- two sequential mutations of
            # one carry, where this op both updates storage S and reads
            # another update that also writes S -- would overwrite the
            # update-edge's match_pairs with the unfiltered read-edge ones
            # instead of intersecting them, same loss of constraint the
            # direct-read branch above exists to prevent.
            if storage_name in original_parent_proj or storage_name in (
                carry_storage_names
            ):
                known = set(cd_parent_matches.get(storage_name, []))
                read_matches = [p for p in read_matches if p in known]
            if storage_name not in carry_storage_names:
                carry_storage_names.append(storage_name)
            cd_parent_matches[storage_name] = read_matches

        relayout_parent_names = [
            parent for parent in parent_proj if parent not in carry_storage_names
        ]
        # Merge clone-supplied free divisions BEFORE the call: the
        # cap-and-rank step inside _cd_parent_relayouts pins the candidate
        # group that would let a parent join a division another parent
        # already occupies for free, and an input clone's reusable slot
        # (#3212) is one such free division -- merged only after the call,
        # a positive lx_solver_relayout_groups_per_edge cap could prune the
        # one group matching it and silently drop a residency option
        # (cyang49's PR #5057 review). The carry branch above has already
        # run, so the intersection it applies to a carry storage's
        # match_pairs is unaffected by this merge; the re-merge after
        # the call below stays for carry storages that only join
        # parent_proj between the two points.
        for input_name in parent_proj:
            if input_name in input_clone_matches:
                cd_parent_matches[input_name] = input_clone_matches[input_name][
                    output_name
                ]
        cd_parent_relayouts = _cd_parent_relayouts(
            graph,
            output_name,
            buf_divisions,
            relayout_parent_names,
            indices,
            residency_by_buf,
            cd_parent_matches,
            carry_writers=carry.writers,
            view_groups=relayout_view_groups,
        )
        for storage_name in carry_storage_names:
            if storage_name not in parent_proj:
                parent_proj.append(storage_name)

        for input_name in parent_proj:
            if input_name in input_clone_matches:
                cd_parent_matches[input_name] = input_clone_matches[input_name][
                    output_name
                ]

        # Reverse-parent edge (#3212): when this op is an input clone's last
        # reader, let it reuse the clone's LX slot in place. Division-invariant
        # gate (pointwise child reading the clone + matching device layout;
        # single tick guaranteed by "last reader"); per-core size and core
        # division are deferred to the solver, which also gates the merge on the
        # cd_parent_matches entry set just above. Multi-output ops carry a
        # MultiOutputLayout with no single device_layout and cannot alias one
        # clone, so they are skipped.
        for clone_name in last_consumer_clones.get(output_name, []):
            if clone_name in parents:
                continue
            if clone_name in info.in_place_input_clones and handoff_parent_end(
                clone_name, lifetimes, lifetime_end_overrides
            ) == handoff_child_start(output_name, lifetimes, lifetime_start_overrides):
                parents.append(clone_name)

        buffer = CoreDivisionBuffer(
            output_name,
            size,
            uses,
            # An op output is a computed buffer: ``uses[0]`` is the
            # producing write, as on the placement path above. (Only the
            # input-clone loop above sets this True.)
            first_use_is_read=False,
            in_place_parents=parents,
            core_divisions=buf_divisions,
            parents=parent_proj,
            cd_parent_matches=cd_parent_matches,
            cd_parent_relayouts=cd_parent_relayouts,
            residency_edges=residency_edges,
            residency_reason=residency_reason,
            untiled_bar=info.untiled_bar if output_name in tileable else None,
            lifetime=with_widening(
                uses,
                lifetime_start_overrides.get(output_name),
                lifetime_end_overrides.get(output_name),
            ),
            op_position=info.tick,
            boundary=BufferType.Output
            if output_name in graph_output_names
            else BufferType.Intermediate,
        )
        if (
            op is not None
            and output_name in division_map.enumerated
            and family.generates_divisions()
        ):
            buffer.division_space = _division_space(
                op, family, readers_by_name.get(output_name, ())
            )
        if isinstance(op, ComputedBuffer):
            buffer.tile_sizes = _uneven_tile_sizes(op, buffer)
            buffer.padded_extents = _uneven_padded_extents(op, buffer)
        if family_chooses_tilings(family) and isinstance(op, ComputedBuffer):
            buffer.tile_reads = _tile_reads(lowering, op, op_by_name)
        buffers.append(buffer)
    buffers.extend(_relayout_copy_buffers(buffers, lx_bytes))
    return buffers, carry


def _uneven_tile_sizes(
    op: ComputedBuffer, buffer: CoreDivisionBuffer
) -> dict[TileSpec, int]:
    """``CoreDivisionBuffer.tile_sizes`` for ``op``'s output: the device bytes
    of one tile under each tiling the solve may choose -- one on the menu, or
    one the SA co-optimizer may generate from the division space -- whose count
    does not divide the output range it tiles (#741 stage 2). Each tile is
    ``ceil(extent / count)`` long, which ``size / count`` would understate;
    the bytes are read off the tile layout ``predict_frame`` predicts, the one
    the apply builds.
    """
    sizes: dict[TileSpec, int] = {}
    for tiling in _solvable_tilings(buffer):
        if not any(
            not axis.is_reduction
            and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
            for axis in tiling.axes
        ):
            continue
        frame = predict_frame(op, tiling)
        if frame is not None:
            sizes[tiling] = get_device_size_in_bytes(frame.layout.device_layout)
    return sizes


def _solvable_tilings(buffer: CoreDivisionBuffer) -> list[TileSpec]:
    """Every tiling the solve may choose for ``buffer``: one on its menu, or
    one the SA co-optimizer may generate from its division space (every spec
    the space admits, nested ones included)."""
    tilings = dict.fromkeys(cd.tiling for cd in buffer.core_divisions)
    space = buffer.division_space
    if space is not None and space.tiling is not None:
        tilings.update(dict.fromkeys(space.tiling.enumerate()))
    return list(tilings)


def _uneven_padded_extents(
    op: ComputedBuffer, buffer: CoreDivisionBuffer
) -> dict[int, tuple[int, int]]:
    """``CoreDivisionBuffer.padded_extents`` for ``op``'s output: for each
    output range a tiling the solve may choose divides unevenly (#741 stage 2),
    the range's extent and the device extent of the dim it tiles. That dim is
    the one ``padded_full_device_layout`` grows (``_uneven_output_dim``); a
    range with none cannot be tiled unevenly, so it is left out."""
    dims = dict.fromkeys(
        axis.host_dim
        for tiling in _solvable_tilings(buffer)
        for axis in tiling.axes
        if not axis.is_reduction
        and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
    )
    layout = op.get_layout()
    device_layout = getattr(layout, "device_layout", None)
    if device_layout is None:
        return {}
    extents: dict[int, tuple[int, int]] = {}
    for dim in dims:
        device_dim, _ = _uneven_output_dim(op, dim, device_layout)
        if device_dim is None:
            continue
        extents[dim] = (
            int(op.data.ranges[dim]),
            int(device_layout.device_size[device_dim]),
        )
    return extents


def _tile_reads(
    graph: GraphLowering, op: ComputedBuffer, op_by_name: dict[str, Operation]
) -> dict[str, "TileReads"]:
    """``CoreDivisionBuffer.tile_reads`` for ``op``: one per computed
    buffer it reads."""
    # Local import: ``coarse_tiling`` imports this module.
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads

    return {
        name: TileReads(graph, producer, op)
        for name in sorted({read.name for read in op.get_read_writes().reads})
        if isinstance(producer := op_by_name.get(name), ComputedBuffer)
    }


def _relayout_copy_buffers(
    buffers: Sequence[CoreDivisionBuffer],
    capacity: int | None = None,
) -> list[RelayoutCopyBuffer]:
    """One :class:`RelayoutCopyBuffer` per relayout group enumerated across
    ``buffers``: the destination the solver places, live from the group's
    first consumer to its last, carrying every priced candidate that lands
    on it. A group whose source is not among the buffers has nothing to
    shuffle from and gets no copy; the solver then ignores its candidates.

    ``capacity`` is the planner's per-core LX budget. A group whose
    destination span alone exceeds it can never be resident, so building a
    copy for it only adds a buffer the solver must place and prove out; such
    groups get no copy either (the residency gate ignores candidates whose
    group has none). On the 304-op decode attention graph these copies are a
    measurable share of a model whose presolve alone outlived the time limit.
    """
    by_name = {b.name: b for b in buffers}
    groups: dict[tuple[str, int], list[RelayoutCandidate]] = {}
    for consumer in buffers:
        for candidates in consumer.cd_parent_relayouts.values():
            for candidate in candidates:
                groups.setdefault(candidate.group_key, []).append(candidate)
    ticks = {b.name: b.start_time for b in buffers}
    copies: list[RelayoutCopyBuffer] = []
    oversized = 0
    for (parent, group), candidates in sorted(groups.items()):
        source = by_name.get(parent)
        if source is None:
            logger.debug(
                "[lx solver relayout] %s/g%d: source is not in the solve; "
                "no copy built",
                parent,
                group,
            )
            continue
        copy = build_relayout_copy(source, group, candidates, ticks)
        if capacity is not None and copy.per_core_footprint > capacity:
            oversized += 1
            continue
        copies.append(copy)
    if oversized:
        logger.debug(
            "[lx solver relayout] %d relayout group(s) skipped: destination "
            "span exceeds the %d-byte LX budget",
            oversized,
            capacity,
        )
    return copies


def family_chooses_tilings(family: Family) -> bool:
    """Whether ``family`` picks coarse tilings that ``apply_plan`` applies: off the
    split space of a family that generates its divisions. CP-SAT takes its tilings
    off the menu instead (``tilings_from_menu()``).
    """
    return config.auto_coarse_tiling and family.generates_divisions()


def _division_space(
    op: Operation, family: Family, readers: Sequence[ComputedBuffer] = ()
) -> Optional[OpSplitSpace]:
    """The op's split space; ``readers`` are the ops reading its output.

    The tiling half is attached only for a family that can use it (see
    :func:`family_chooses_tilings`): deriving it costs a stick-alignment
    analysis per output dim, so an engine that would ignore the answer does
    not pay for it. A restickify gets none, as on the menu
    (:meth:`_tiling_candidates`): the graph holds it as a step, which has no
    tiling.
    """
    # Local: enumerate_tilings imports scratchpad.coarse_tiling, which
    # imports this module.
    from torch_spyre._inductor.wsr.enumerate_tilings import build_tiling_space

    tiling = (
        build_tiling_space(op, max_dims=MAX_SEARCH_TILE_DEPTH, readers=readers)
        if family_chooses_tilings(family) and op_short_name(op) != "restickify"
        else None
    )
    return build_op_split_space(op, config.sencores, tiling=tiling)


def _eligible_clone_inputs(graph: SpyreOptimizationGraph) -> list[str]:
    """Graph inputs eligible to be cloned into LX.

    The core division is deferred to the solver, since a clone can take any
    division for which some valid choice satisfies all its children. That constraint is enforced by requiring
    each child to match the parent, not by pre-rejecting here.
    """
    facts = solve_facts(graph)
    return [
        name
        for name, buffer in facts.buffers.items()
        if buffer.tick is None and buffer.residency_reason is None
    ]


def _cap_relayout_groups(
    parent: str,
    consumer: str,
    candidates: list[RelayoutCandidate],
    consumer_divs: list[CoreDivision],
    consumer_costs: dict[int, float] | None = None,
    pinned_consumer_divisions: frozenset[int] = frozenset(),
) -> list[RelayoutCandidate]:
    """Keep the candidates of the ``config.lx_solver_relayout_groups_per_edge``
    cheapest destination views of one (source, consumer) edge, retaining
    coverage of a fully replicated operand when one is available.

    Each distinct consumer read partition is its own
    relayout group, and every group becomes a copy buffer the solver must
    place, though the consumer will read through at most one of them. A
    group is ranked by copy plus consumer execution cost, not copy cost
    alone: a cheap copy can feed an expensive matmul division. This is a
    shortlist estimate, not the whole-graph objective. A full replica
    serves consumer divisions that do not split this operand at all.
    Partial views can crowd it out under this isolated-op estimate even
    when the whole graph chooses such a division to preserve its other
    LX handoffs. Reserve one of the existing slots for the cheapest full
    replica if a slot remains after sibling-pinned groups; never add an
    unpriced pair or increase the cap for a replica. Ties favor more
    consumer cores, the solver's existing preference. Dropping a group only
    removes an option:
    a consumer division without a copy is treated exactly like an unpriced
    pair (match for free or spill), and every fired relayout is still
    certified at materialization.

    ``pinned_consumer_divisions`` (divisions another parent already
    matches for free, per ``read_division_pairs``) are kept regardless of
    cost rank: cost alone can't see that reaching one of them lets every
    parent land on the same division, so the cap must not drop it.
    """
    cap = config.lx_solver_relayout_groups_per_edge
    if cap <= 0 or not candidates:
        return candidates
    by_group: dict[int, list[RelayoutCandidate]] = {}
    for candidate in candidates:
        by_group.setdefault(candidate.group, []).append(candidate)
    if len(by_group) <= cap:
        return candidates

    pinned_groups = {
        group
        for group, members in by_group.items()
        if any(c.consumer_division in pinned_consumer_divisions for c in members)
    }

    def rank(item: tuple[int, list[RelayoutCandidate]]) -> tuple:
        group, members = item
        best = min(
            c.cost_ns
            + (
                consumer_costs[c.consumer_division]
                if consumer_costs is not None
                else 0.0
            )
            for c in members
        )
        cores = max(consumer_divs[c.consumer_division].cores_used for c in members)
        return (best, -cores, group)

    ranked = sorted(by_group.items(), key=rank)
    remaining = max(cap - len(pinned_groups), 0)
    unpinned = [group for group, _ in ranked if group not in pinned_groups]
    cost_kept = set(unpinned[:remaining])
    kept = pinned_groups | cost_kept
    full_replica = next(
        (
            group
            for group, members in ranked
            if members[0].destination_view.split_product == 1
            and members[0].destination_num_cores > 1
        ),
        None,
    )
    if (
        config.lx_extended_ownership
        and full_replica is not None
        and full_replica not in kept
        and cost_kept
    ):
        kept.remove(unpinned[remaining - 1])
        kept.add(full_replica)
    logger.debug(
        "[lx solver relayout] %s -> %s: keeping %d of %d destination views"
        " (%d pinned by a sibling parent match)",
        parent,
        consumer,
        len(kept),
        len(by_group),
        len(pinned_groups),
    )
    return [c for c in candidates if c.group in kept]


def _cd_parent_relayouts(
    graph: SpyreOptimizationGraph,
    consumer: str,
    consumer_divs: list[CoreDivision],
    parent_names: list[str],
    indices: Mapping[str, Sequence[int]],
    residency_by_buf: dict[str, Optional[str]],
    cd_parent_matches: Optional[dict[str, list[tuple[int, int]]]] = None,
    *,
    carry_writers: Mapping[str, Sequence[str]],
    view_groups: dict[str, dict[object, int]],
) -> dict[str, list[RelayoutCandidate]]:
    """Priced relayout candidates for each divided producer ``consumer`` reads,
    from the options the graph holds, kept to the divisions the solve chooses
    from, with their view groups interned per producer in the order the
    consumers are visited and shortlisted per edge.

    A producer is no source where it may not reside in LX, or where another op
    writes it after its loop: that copy would have readers before and after the
    write, and ``carry_writers`` is what ``carry_ownership`` returns.
    ``cd_parent_matches`` gives a coarse-tiled producer's shortlist the other
    producers' divisions that already match for free.

    ``view_groups`` is the plan's interning table of destination views,
    per parent, shared by every consumer's call in one plan so that two
    consumers reading the same view of a parent share one group. The caller
    owns it; it is a required argument so a call cannot silently start a
    fresh table and split a group.
    """
    relayouts: dict[str, list[RelayoutCandidate]] = {}
    for parent in parent_names:
        # The source must be residency-eligible: a relayout keeps it in LX.
        if residency_by_buf.get(parent, "not in graph") is not None:
            continue
        # One copy serves every reader of its view. A carry that another op
        # writes after the loop (the copy-back of an in-place collective)
        # has readers before and after that write, so it is no source.
        if parent in carry_writers:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "relayout source %s declined for %s: written after its loop by %s",
                    parent,
                    consumer,
                    ", ".join(carry_writers[parent]),
                )
            continue
        edge = relayout_edge_over_kept_divisions(graph, consumer, parent, indices)
        if edge is None:
            continue
        # Destination views are interned per parent across every consumer
        # of this solve: two consumers whose candidates land on the same
        # physical view of the same parent share one group, hence one
        # shuffle (interned by ownership, so spelling cannot split a group).
        parent_groups = view_groups.setdefault(parent, {})
        candidates = [
            RelayoutCandidate(
                parent=parent,
                consumer=consumer,
                source_division=option.source_division,
                consumer_division=option.consumer_division,
                group=intern_view_group(parent_groups, option.destination_view),
                source_view=option.source_view,
                destination_view=option.destination_view,
                cost_ns=option.cost_ns,
                source_footprint_bytes=option.source_footprint_bytes,
                destination_footprint_bytes=option.destination_footprint_bytes,
            )
            for option in edge.options
        ]
        candidates = _cap_relayout_groups(
            parent,
            consumer,
            candidates,
            consumer_divs,
            edge.consumer_costs,
            _sibling_pinned_divisions(
                parent, edge.parent_coarse_tiled, cd_parent_matches
            ),
        )
        if candidates:
            relayouts[parent] = candidates
            logger.debug(
                "[lx solver relayout] %s -> %s: %d priced candidate pair(s), "
                "cheapest %.1f ns",
                parent,
                consumer,
                len(candidates),
                min(c.cost_ns for c in candidates),
            )
    return relayouts


def solve_decides_work_division() -> bool:
    """Whether the LX planning solve chooses the split of every op it can
    enumerate, so work division can be left to it (``defer_work_division``).

    True exactly when ``config.co_optimizing_lx_planning`` is on and the solver is
    simulated annealing, or CP-SAT, which falls back to simulated annealing without
    ortools. Otherwise every op keeps the committed split as it is.
    """
    if not (config.lx_planning and config.co_optimizing_lx_planning):
        return False
    if config.layout_solver == "simulated_annealing":
        return True
    return config.layout_solver == "cpsat"


def work_div_hinted_op_names(graph: GraphLowering) -> list[str]:
    """Names of the ops that carry a user ``spyre_hint(work_div=...)``, in
    program order."""
    return [
        op.get_name()
        for op in graph.operations
        if has_work_div_hint(op)  # type: ignore[arg-type]
    ]


def no_lx_plan_message(reason: str, graph: GraphLowering) -> str:
    """The warning for a solve that gave no plan: the reason, and the ops whose
    user hints the solve had to honour."""
    message = f"LX planning found no plan ({reason}); every buffer stays in HBM."
    hinted = work_div_hinted_op_names(graph)
    if hinted:
        message += (
            " Ops with user work_div hints, which may be what made the model "
            f"infeasible: {', '.join(hinted)}."
        )
    return message


def plan_nothing(graph: GraphLowering, reason: str) -> None:
    """Warn that LX planning has no plan, then leave every buffer in HBM, the plan
    that is always correct, and divide the ops whose division was left to the
    solve."""
    logger.warning(no_lx_plan_message(reason, graph))
    divide_deferred_ops(graph)


def family_plans_span_overflow(family: Family, graph: GraphLowering) -> bool:
    """Whether LX planning with ``family`` runs the span-overflow planner on
    ``graph``, in place of the span-overflow pass, so that the solve picks the
    tilings (:func:`_plan_span_overflow`).

    This is the one switch for who runs the planner. LX planning asks it about
    the family it runs, and the pass about the configured family
    (:func:`solve_decides_span_overflow_tiling`), so a patch here switches both.

    Span-overflow tiling must be on, and the family must take span-overflow
    menus. That is CP-SAT with ortools. The annealer keeps the pass, and so does
    every plan that pins its divisions. Work division must
    be left to the solve as well (:func:`solve_decides_work_division`), because
    the planner's tilings are then applied after work division. A graph with
    sharded placements keeps the pass: the shard plan, which runs after the
    pass, must see every op that reads a sharded buffer, and tiling adds such
    ops.
    """
    from torch_spyre._inductor.sharded_hbm import graph_placements

    if config.ignore_span_overflow_hints or not solve_decides_work_division():
        return False
    if not family.tilings_from_menu():
        return False
    return not graph_placements(graph)


def solve_decides_span_overflow_tiling(graph: GraphLowering) -> bool:
    """Whether LX planning with the family ``config.layout_solver`` names runs the
    span-overflow planner on ``graph``, in place of the pass
    (:func:`family_plans_span_overflow`). The span-overflow pass asks this.
    """
    # The cheap checks first, so no family is built when the answer is no.
    if config.ignore_span_overflow_hints or not solve_decides_work_division():
        return False
    try:
        family = family_for(config.layout_solver, _planning_hardware())
    except ValueError:
        # A solver config family_for refuses; plan_allocation raises it.
        return False
    return family_plans_span_overflow(family, graph)


def _plan_span_overflow(family: Family, graph: GraphLowering) -> SpanOverflowTilings:
    """Run the span-overflow planner here, in place of its pass, when
    ``family``'s solve picks the tilings. Otherwise return no tilings.

    :func:`family_plans_span_overflow` decides whether it does. The pass
    calls the same function with the configured family, so exactly one of
    the two runs the planner.

    A group the solve cannot take is tiled at once, with the planner's
    tilings, before the optimization graph is built. The caller passes the menus
    of the other groups' ops to the solve, and tiles those groups
    (``left``) itself if the solve fails.
    """
    if not family_plans_span_overflow(family, graph):
        return SpanOverflowTilings({}, [], [], [])
    with timing_recorder.stage("stage:Scratchpad:span_overflow_tilings") as event:
        tilings = span_overflow_tilings(graph)
    event.meta["menu_ops"] = len(tilings.menus)
    event.meta["left_groups"] = len(tilings.left)
    event.meta["kept_groups"] = len(tilings.kept)
    apply_planner_tilings(graph, tilings.kept, tilings.dim_hint_assignments)
    return tilings
