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
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Optional,
    TypeAlias,
)

import sympy
from torch._inductor.ir import (
    ComputedBuffer,
    Operation,
    Pointwise,
    Reduction,
    Scan,
)
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    op_read_writes,
    op_short_name,
)
from torch_spyre._inductor.work_division import (
    OpSplitSpace,
    build_op_split_space,
    build_residency_edge,
    enumerate_work_division_candidates,
    _core_division,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.optimizer.graph import (
    Box,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.builder import (
    Builder,
)
from torch_spyre._inductor.optimizer.apply_plan import apply_plan
from torch_spyre._inductor.optimizer.hardware import (
    Hardware,
    target_hardware,
)
from torch_spyre._inductor.optimizer.divisions import (
    DivisionMap,
    legal_fixed_division,
    split_option_is_legal,
    _DivisionPins,
    _drop_read_distance_violations,
    _fp8_matmul_consumer_seeds,
    _upstream_core_division,
)
from torch_spyre._inductor.optimizer.pins import (
    decide_left_divisions,
)
from torch_spyre._inductor.optimizer.pricing import COST_PARAMS
from torch_spyre._inductor.optimizer.solver.plan_solver import (
    cost_expr_record,
    SolveError,
)
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
    TileSpec,
)
from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
    best_fit,
    first_fit,
    note_no_room,
)
from torch_spyre._inductor.optimizer.solver.sa_cooptimizer import SAFamily
from torch_spyre._inductor.scratchpad.utils import (
    round_up_to_alignment,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    validated_drain_plans,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    MAX_SEARCH_TILE_DEPTH,
    SpanOverflowTilings,
    apply_pinned_tilings,
    span_overflow_tilings,
)
from torch_spyre._inductor.constants import (
    SPYRE_LX_ALLOCATION_GRANULARITY_BYTES,
    SPYRE_LX_BYTES,
)

from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.logging_utils import get_inductor_logger, warn_once
from torch_spyre._inductor.loop_facts import (
    is_looped,
)
from torch_spyre._inductor.loop_node import (
    flat_view,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.read_copy_elision import (
    elide_proven_read_copies,
)
from torch_spyre._inductor.scratchpad.lx_relayout import (
    anchor_lx_relayout_ownership,
    core_domain_rejection,
)

if TYPE_CHECKING:
    from torch_spyre._inductor.optimizer.solver.ilp_solver_ortools import OrToolsFamily

#: A solver family: the engine that solves what the pins leave open.
Family: TypeAlias = "type[OrToolsFamily] | type[SAFamily]"
#: A placement routine that pins every address it can on the graph.
Pin = Callable[[SpyreOptimizationGraph], list[Box]]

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


def _handoff_child_start(name: str, live_ranges: Mapping[str, tuple[int, int]]) -> int:
    """The tick ``name`` is born at as an in-place child: the first tick of its
    lifetime ``live_ranges[name]``, a loop's start when a loop widens it."""
    return live_ranges[name][0]


def _handoff_parent_end(name: str, live_ranges: Mapping[str, tuple[int, int]]) -> int:
    """The tick ``name`` dies at as an in-place parent: the inclusive last tick of
    its lifetime ``live_ranges[name]`` (whose end is exclusive), a loop's end when
    a loop widens it."""
    return live_ranges[name][1] - 1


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


#: ``ScratchpadAllocator.plan``'s hooks, timed as one region each. The per-pass
#: timer sees the whole pass as a single region, and that region is a significant
#: fraction of frontend compile -- with nothing to say which part. These are the
#: finest attribution available without guessing at internals. The measured share
#: belongs in the pull request, not here, where it would go stale.
#:
#: Named rather than wrapped at the call sites, for two reasons: an override is a
#: different function object and gets timed without touching its call site, and
#: main reshapes ``plan``'s skeleton often enough that a block of
#: ``with`` statements would conflict where this table does not.
#:
#: Hook name -> region suffix. The suffix is spelled out rather than derived from
#: the method name so a rename upstream can keep the metric the sweeps already
#: hold. ``tests/test_scratchpad_substage_timers.py`` fails if an entry here times
#: nothing, so a rename is caught by the change that makes it.
_TIMED_HOOKS = {
    "_run_passes": "run_passes",
    "_prepare_buffers": "prepare_buffers",
    "_build_solver": "build_solver",
    "_solve": "solve",
}


def _time_hooks(cls: type) -> type:
    """Wrap each of ``_TIMED_HOOKS`` the class defines in a timing region.

    Applied to the subclass as well as the base: an override is a different
    function object, and timing the base's method would miss it entirely.
    ``timing_recorder.stage`` is inert unless ``TORCH_SPYRE_TIMING=1``, or
    ``TORCH_SPYRE_TIMING_TRACE=1`` with a profiler recording, so this costs one
    Python frame per hook on a production compile.
    """
    for name, suffix in _TIMED_HOOKS.items():
        attr = cls.__dict__.get(name)
        if attr is None:
            continue
        # A hook may be a staticmethod -- _run_passes is -- and wrapping the
        # function it holds without putting it back in the same descriptor adds
        # a self argument the original does not take.
        kind = type(attr) if isinstance(attr, (staticmethod, classmethod)) else None
        function = attr.__func__ if kind else attr
        if getattr(function, "_ts_timed", False):
            continue
        region = f"stage:Scratchpad:{suffix}"

        @functools.wraps(function)
        def timed(*args, _f=function, _r=region, **kwargs):
            with timing_recorder.stage(_r):
                return _f(*args, **kwargs)

        timed._ts_timed = True  # type: ignore[attr-defined]
        setattr(cls, name, kind(timed) if kind else timed)
    return cls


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


@_time_hooks
class ScratchpadAllocator:
    """Plans LX scratchpad residency: placement with every work division fixed,
    or (``joint``) placement and the work division together."""

    joint: bool = False
    _tilings_from_menu: bool = False

    def __init__(
        self,
        layout_planning: Optional[Family],
        size: int,
        pre_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
        post_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
        *,
        pin: Optional[Pin] = None,
        joint: bool = False,
    ):
        """Configure the allocator with a solver family, a pin and graph passes.

        Args:
            layout_planning: The family that solves whatever the pin leaves
                open, asked for its capabilities before any solve; None when the
                pin decides everything. A family instance is single-use, so the
                allocator builds a fresh one per solve (see
                :meth:`_build_solver`) rather than holding a live instance.
            size: LX size
            pre_optimization_passes: Graph passes applied before layout planning.
                Defaults to no passes.
            post_optimization_passes: Graph passes applied after layout planning.
                Defaults to no passes.
            pin: Placement routine (:func:`first_fit`, :func:`best_fit`) that
                pins every address it can before any solve.
            joint: Plan the work division with the placement: the family's
                joint entry point, ``plan_layout_and_core_divisions``, over the
                co-optimization graph (:class:`Builder`). Needs a family.
        """
        self.pre_optimization_passes = pre_optimization_passes or []
        self.post_optimization_passes = post_optimization_passes or []
        self.layout_planning = layout_planning
        self.pin = pin
        self.size = size
        self.joint = joint
        if joint:
            assert layout_planning is not None, "a joint plan needs a family"
            self._tilings_from_menu = layout_planning.tilings_from_menu()
        # Validated post-loop materialization plans, computed once per solve by
        # the joint allocator's _prepare_buffers and retained through the
        # residency gate, the lifetime extension and the builder, which hands
        # each to its storage's box (``Box.drain``) for the push.  The
        # placement path leaves this empty, which is its pre-change behavior.
        self._validated_drain_plans: dict[str, DrainPlan] = {}

    def _build_solver(self, graph: SpyreOptimizationGraph) -> Any:
        """Build a fresh solver over ``graph`` from :attr:`layout_planning`."""
        assert self.layout_planning is not None
        return self.layout_planning(graph)

    def plan(
        self,
        lowering: GraphLowering,
        graph: SpyreOptimizationGraph,
        *,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ):
        """Run pre-passes, assign LX addresses to eligible buffers, then run post-passes.

        The skeleton is pre-passes -> build the boxes -> pin -> solve what is
        left open -> :func:`apply_plan` -> post-passes. ``_prepare_buffers`` and
        ``_solve`` give the graph the boxes of a placement or of a joint solve
        and call the family's matching entry point. :func:`apply_plan` writes
        whatever the solve decided -- tilings, divisions, relayouts, LX views
        and addresses -- into the lowering.

        Args:
            lowering: Lowered graph whose buffers will be assigned LX scratchpad
                addresses where viable.
            graph: Its optimization graph.
            span_overflow_menus: Name of each op whose span-overflow tiling is
                left to the solve -> the tilings the solve picks from. Only an
                allocator that takes them is given any
                (:func:`allocator_plans_span_overflow`).
        """
        self._run_passes(self.pre_optimization_passes, lowering)
        # The state the solve prices: built once, after the pre-passes, and passed
        # down as an argument (never kept on ``self``). Nothing edits the graph
        # between here and the solve (measured over 419 allocator runs for
        # loop queries A1). While the loop checks are on, ``check_current``
        # detects a change to the op list (an op's identity or order) or to the
        # loops each op runs in (an op re-wrapped in a new node, or moved into or
        # out of a body). A rewrite that reconstructs an op
        # (``redirect_computed_buffer_reads``) is a new op and is caught; a change
        # made in place to the same op object is not.
        # An op the program does not hold raises ``KeyError``.
        program = LoopProgram(lowering)
        self._prepare_buffers(
            lowering,
            graph,
            program=program,
            span_overflow_menus=span_overflow_menus,
        )
        if self.pin is not None:
            self.pin(graph)
        # A joint solve also runs when the pin left nothing open, if the cost
        # is being dumped: the dump has one record per joint solve, an empty
        # graph's included, and its reader pairs records to kernels by position.
        if graph.under_constrained or (self.joint and config.dump_cost_expr_file):
            self._solve(self._build_solver(graph), lowering)
        apply_plan(lowering, graph)
        self._run_passes(self.post_optimization_passes, lowering)

    @staticmethod
    def _run_passes(
        passes: Sequence[ScratchpadOptimizationPass], lowering: GraphLowering
    ) -> None:
        for p in passes:
            p.apply_pass(lowering)

    def _prepare_buffers(
        self,
        lowering: GraphLowering,
        graph: SpyreOptimizationGraph,
        *,
        program: LoopProgram,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> None:
        """Give ``graph`` the boxes to hand the solver (:class:`Builder`): the
        co-optimization's when ``joint``, else per-core boxes with every
        division committed. ``program`` is ``lowering``'s, built by
        :meth:`plan`.
        """
        if self.joint:
            # Validate the post-loop drain plans exactly once, here, before the
            # solver runs: the residency gate, the lifetime extension and the
            # push must all consume this same object.  Re-deriving it after the
            # solve could disagree with what residency actually admitted.
            self._validated_drain_plans = validated_drain_plans(
                lowering, division_is_fixed=False, program=program
            )
        elif config.lx_planner_relayout:
            logger.debug(
                "LX relayout is not supported by %s; continuing without relayout",
                _planner_name(self),
            )
        Builder(target_hardware()).build(
            graph,
            lowering,
            program=program,
            planner=self,
            menus=span_overflow_menus,
        )

    def _solve(self, solver: Any, lowering: GraphLowering) -> Sequence[Any]:
        """Run the family: its placement mode (``plan_layout``, every division
        fixed; see :func:`note_no_room`), or its joint entry point."""
        if not self.joint:
            allocation = solver.plan_layout()
            note_no_room(allocation)
            return allocation
        result = solver.plan_layout_and_core_divisions()
        cost_expr = solver.cost_expr
        if config.dump_cost_expr_file and cost_expr is not None:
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
            from torch_spyre._inductor.optimizer import cost

            op_names, op_ids = {}, {}
            for op in flat_view(lowering.operations):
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
                    "lx_capacity": self.size,
                    "solver": type(solver).__name__,
                    # The joint flow, named as the dump always named it.
                    "allocator": "CoOptimizingAllocator",
                },
                "solve": dict(getattr(solver, "last_solve_stats", {}) or {}),
            }
            emit_json_line(
                config.dump_cost_expr_file,
                cost_expr_record(
                    cost_expr,
                    cost.bundle_terms(solver.graph),
                    result,
                    COST_PARAMS,
                    solver.off_expression_ns(),
                    solver.score_ns(),
                    context=context,
                    core_tiebreak=cost.core_tiebreak(solver.graph),
                    tile_tiebreak=cost.tile_tiebreak(solver.graph),
                ),
            )
        return result

    @staticmethod
    def _inplace_edge_ok(
        *,
        child_pointwise_inputs: list[str],
        parent_name: str,
        child_device_layout: Any,
        parent_device_layout: Any,
        child_start: int,
        parent_end: int,
        child_size_per_core: Optional[int] = None,
        parent_size_per_core: Optional[int] = None,
        child_core_div_mismatch: bool = False,
        division_invariant: bool = False,
    ) -> bool:
        """Whether ``parent_name`` may be reused in place by the child buffer.

        The child (which writes at ``child_start``) reuses the parent's storage,
        so the parent must die exactly as the child is born. The conditions:

        - the parent is a pointwise-eligible read input of the child;
        - matching device layout (so the storage can alias);
        - single handoff tick (``parent_end == child_start``: the same op that reads
          the parent as its last use writes the child), the invariant the solvers'
          in-place relaxation relies on (see ``_check_in_place_relationships``).
          Callers pass the ticks of each buffer's lifetime, loops included
          (``_handoff_child_start`` / ``_handoff_parent_end`` over
          :func:`buffer_lifetimes`), so a buffer kept live across a loop never
          qualifies;
        - matching per-core footprint and no core-division mismatch on the child.

        With ``division_invariant`` the last condition (per-core size + core-div) is
        skipped: those depend on a core division the joint solver has not chosen
        yet, so it enforces them itself (``eff_size`` equality + the
        ``division_pairs`` gate). Only the first three (division-invariant)
        preconditions are checked.

        This is the sole definition of a legal in-place edge, for both paths of
        :class:`BuildPass` (``_in_place_candidates`` and the input clone's
        reverse-parent edge), so they cannot drift.
        """
        base_ok = (
            parent_name in child_pointwise_inputs
            and child_device_layout == parent_device_layout
            and parent_end == child_start
        )
        if division_invariant:
            return base_ok
        return (
            base_ok
            and child_size_per_core == parent_size_per_core
            and not child_core_div_mismatch
        )

    @property
    def takes_span_overflow_tilings(self) -> bool:
        """Takes span-overflow menus (``plan``'s
        ``span_overflow_menus``): it takes tilings off its menus."""
        return self._tilings_from_menu

    def _division_map(
        self,
        lowering: GraphLowering,
        *,
        program: LoopProgram,
        graph: SpyreOptimizationGraph | None = None,
        allow_deferred_read_candidates: bool = False,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> "DivisionMap":
        """Per-op core-division candidates for the joint-division solve.

        Every op gets at least one ``CoreDivisionAndTiling`` so the slicing-match
        gate can constrain it. Pointwise / Reduction ops get the enumerated candidates;
        every other op falls back to its committed symbol-keyed division. No
        op-kind pre-filter -- residency is
        gated per buffer (``BuildPass._set_residency``) and by the solver, so ineligible
        ops still participate as producers/consumers in the match.

        Constant-offset writes, their storage aliases and their forward
        dependency closure keep their committed division. This protects offset
        address arithmetic even in HBM, where residency edges do not constrain
        division choices. Upstream producers remain free to optimize. See
        ``utils.ops_in_offset_mutation_component``. As with every fixed pin,
        an illegal committed division raises ``Unsupported`` rather than
        bypassing hard work-division constraints.

        An op in ``span_overflow_menus`` gets divisions of its menu's tilings
        only; any other candidate for it raises ``SolveError``.

        ``program`` is ``lowering``'s; the for_each_tile regions are read from it.
        ``graph`` is its optimization graph: an op pinned here whose division
        was left to the solve is divided on it first
        (:func:`_upstream_core_division`).

        Whatever the path, every candidate returned is within the ``sencores`` budget
        -- asserted here because nothing downstream re-checks it (issue #4387).
        """
        max_cores = config.sencores
        menus = span_overflow_menus or {}
        operations = flat_view(lowering.operations)
        # Tilings are offered per op (``_tiling_candidates``), but whether an op
        # sits inside a for_each_tile region, and who reads its output, are
        # graph-level facts.
        self._prescribed_ops: frozenset[str] = frozenset()
        self._readers_by_name: dict[str, list[Operation]] = {}
        if config.auto_coarse_tiling and self._tilings_from_menu:
            from torch_spyre._inductor.scratchpad.coarse_tiling import (
                prescribed_regions,
            )

            program.check_current(lowering, where="division_map")
            self._prescribed_ops = frozenset(
                name for region in prescribed_regions(program) for name in region.names
            )
            for reader in operations:
                for name in {dep.name for dep in reader.get_read_writes().reads}:
                    self._readers_by_name.setdefault(name, []).append(reader)

        pins = _DivisionPins(
            lowering, allow_deferred_read_candidates=allow_deferred_read_candidates
        )
        fp8_consumer_seeds = _fp8_matmul_consumer_seeds(lowering)
        prep_cache: dict = {}
        result = {}
        enumerated = set()
        for op in operations:
            reason = pins.reason(op)
            menu = menus.get(op.name)

            aligned: Optional[CoreDivisionAndTiling] = None
            if reason == _DivisionPins.FP8_GROUP and op.name in fp8_consumer_seeds:
                aligned = self._seed_aligned_division(
                    op,
                    fp8_consumer_seeds[op.name],
                    max_cores,
                    prep_cache,
                    graph,
                    menu,
                )
            if aligned is not None:
                divs = [aligned]
            elif reason is not None:
                divs = legal_fixed_division(
                    op, [_upstream_core_division(graph, op)], reason
                )
            else:
                divs, is_enumeration = self._enumerate_core_divisions(
                    op, max_cores, graph, menu
                )
                if is_enumeration:
                    enumerated.add(op.name)
            if not divs:
                raise Unsupported(f"{op.name}: no legal core-division candidates.")
            if menu is not None and any(d.tiling not in menu for d in divs):
                # The menu filter gives a pinned op no menu, so only a
                # disagreement gets here: the graph changed after the filter ran
                # (the groups the solve cannot take were tiled in between). Left
                # untiled, the op would keep a span the hardware cannot address,
                # so fail the solve. Its fallback tiles every group left to the
                # solve with the planner's tilings.
                logger.warning(
                    "%s: core-division candidates off its span-overflow menu; "
                    "falling back to the planner's tilings and first-fit "
                    "placement",
                    op.name,
                )
                raise SolveError(f"{op.name}: candidates off its span-overflow menu")
            # The core budget is an invariant of the MENU, not of its consumers: both
            # engines pin an op's split symbols to one enumerated candidate, so nothing
            # downstream re-checks the product -- and `_matmul_split_cost`'s own budget
            # guard no-ops on symbolic splits, scoring an over-budget division NEGATIVE.
            # A minimizing solve then finds it maximally attractive rather than
            # rejecting it (issue #4387). Check the menu itself, unconditionally: it is
            # one product per candidate.
            over = [d for d in divs if d.cores_used > max_cores]
            assert not over, (
                f"{op.name}: enumerated core divisions over the {max_cores}-core "
                f"budget: "
                + ", ".join(f"{d.label} ({d.cores_used} cores)" for d in over)
            )
            result[op.name] = divs

        return DivisionMap(result, enumerated)

    def _seed_aligned_division(
        self,
        op: Operation,
        seeds: list[Operation],
        max_cores: int,
        prep_cache: dict,
        graph: SpyreOptimizationGraph | None = None,
        tiling_menu: Sequence[TileSpec] | None = None,
    ) -> Optional[CoreDivisionAndTiling]:
        """A division for an fp8 matmul consumer that slices the matmul output
        the way the matmul does, or ``None`` to keep the consumer's fixed one.

        Work division sizes the matmul on its FP8 sticks and the consumer on its
        fp16 sticks, so the two fixed divisions can differ (M=1, N=14336: 28 vs
        32 cores). The fp8 layout group pins both, and when no relayout can
        bridge the two core domains the matmul output can never be LX-resident.
        In that case only, the consumer takes the most-cores candidate of its
        ordinary menu whose view of the output matches the matmul's.

        With ``graph``, both fixed divisions are the ones work division commits,
        dividing either op first if its work division was deferred
        (:func:`_upstream_core_division`). ``tiling_menu`` is the consumer's
        span-overflow menu, if it has one.
        """
        if len(seeds) != 1:
            return None
        seed = seeds[0]
        edge = build_residency_edge(
            seed.name, seed, op, op_read_writes(op).reads, None, prep_cache
        )
        if edge is None:
            return None
        seed_div = _upstream_core_division(graph, seed)
        fixed = _upstream_core_division(graph, op)
        if edge.match_pairs([seed_div], [fixed]):
            return None
        src, dst = seed_div.cores_used, fixed.cores_used
        if core_domain_rejection(src, dst) is None and dst % src == 0:
            return None
        menu, _ = self._enumerate_core_divisions(op, max_cores, graph, tiling_menu)
        menu = [
            d
            for d in menu
            if d.cores_used <= max_cores and split_option_is_legal(op, d.splits)
        ]
        pairs = edge.match_pairs([seed_div], menu)
        matched = sorted({j for _, j in pairs})
        if not matched:
            return None
        aligned = max((menu[j] for j in matched), key=lambda d: d.cores_used)
        logger.debug(
            "align %s to fp8 matmul %s: %s -> %s",
            op.name,
            seed.name,
            fixed.label,
            aligned.label,
        )
        return aligned

    def _enumerate_core_divisions(
        self,
        op: Operation,
        max_cores: int,
        graph: SpyreOptimizationGraph | None = None,
        tiling_menu: Sequence[TileSpec] | None = None,
    ) -> tuple[list[CoreDivisionAndTiling], bool]:
        """Enumerate and deduplicate symbol-keyed candidates for one operation,
        with whether they are the *whole* legal cross product.

        Operations without an enumerable concrete iteration space retain their
        committed division, and say so (see :class:`DivisionMap`); with
        ``graph``, one whose work division was deferred is divided first (see
        :func:`_upstream_core_division`). Deduplication uses local symbol names
        only within this operation; cross-operation compatibility is derived
        from ``PerCoreView`` instead.

        An op with a span-overflow menu (``tiling_menu``) is offered the menu's
        tilings, whatever ``auto_coarse_tiling`` says. Every other op is offered
        :meth:`_tiling_candidates`.
        """

        def fixed() -> list[CoreDivisionAndTiling]:
            # Only a pin reads the committed division, so a deferred op is
            # divided here, never for a menu the solve chooses from.
            return [_upstream_core_division(graph, op)]

        if not isinstance(op, ComputedBuffer) or not isinstance(
            op.data, (Pointwise, Scan, Reduction)
        ):
            return fixed(), False
        tilings: Sequence[TileSpec]
        if tiling_menu is not None:
            # A span-overflow menu holds no untiled option, so the op's untiled
            # frame (whose span floors may be illegal) is never enumerated.
            tilings = tiling_menu
            candidates = []
        else:
            try:
                candidates = enumerate_work_division_candidates(op, max_cores)
            except Unsupported as exc:
                return legal_fixed_division(op, fixed(), str(exc)), False
            tilings = self._tiling_candidates(op, max_cores)
        cds: list[CoreDivisionAndTiling] = []
        seen: set[tuple] = set()
        # Each tiling option gets its own division enumeration: the legal split
        # set is tiling-relative -- a tiled dim has fewer/other divisors and a
        # smaller per-core span. The untiled option reuses the already-enumerated
        # `candidates`; a non-empty option re-enumerates on the tiled frame.
        # Divisions are symbol-keyed and a tiling rescales indices without
        # renaming loop symbols, so both frames' keys are directly comparable.
        for tiling in tilings:
            tile_splits: tuple[tuple[sympy.Symbol, int], ...] = ()
            if tiling.is_untiled:
                tiled_candidates = candidates
            else:
                from torch_spyre._inductor.scratchpad.coarse_tiling import (
                    try_resolve_tile_axis_loop_vars,
                )

                loop_vars, reason = try_resolve_tile_axis_loop_vars(op, tiling)
                if loop_vars is None:
                    logger.debug(
                        "skip tiling %s for %s: %s", tiling.label, op.name, reason
                    )
                    continue
                tile_splits = tuple(
                    (sym, axis.count) for sym, axis in zip(loop_vars, tiling.axes)
                )
                try:
                    tiled_candidates = enumerate_work_division_candidates(
                        op, max_cores, tiling=tiling
                    )
                except Unsupported as exc:
                    logger.debug(
                        "skip tiled division for %s under %s: %s",
                        op.name,
                        tiling.label,
                        exc,
                    )
                    continue
            for candidate in tiled_candidates:
                division = _core_division(op, candidate, tiling, tile_splits)
                key = (
                    tuple(
                        sorted(
                            division.splits.items(),
                            key=lambda item: str(item[0]),
                        )
                    ),
                    division.reduction_syms,
                    tiling,
                )
                if key not in seen:
                    seen.add(key)
                    cds.append(division)
        if cds:
            return cds, True
        return legal_fixed_division(op, fixed(), "no enumerable candidate"), False

    def _tiling_candidates(self, op: Operation, max_cores: int) -> list[TileSpec]:
        """Coarse-tiling options to pair with ``op``'s divisions.

        Unless ``auto_coarse_tiling`` is on and the solver takes its tilings off
        this menu (``tilings_from_menu()``) the only option is the untiled
        ``TileSpec``, so enumeration and every downstream plan stay
        bit-identical to today. When it does, the op is offered the
        output-axis tilings it could take, minus any whose per-core read span
        would still exceed the read-distance limit (``span_limit``); the
        untiled option is dropped too when the op's own full-size read
        overflows, and an op with no fitting tiling raises ``Unsupported`` (see
        :func:`_drop_read_distance_violations`).

        Filtered by op kind:

        - **Restickify** offers nothing: no tiling form is correct
          post-stickification.
        - **Everything else** -- pointwise, reduction, *and matmul* -- offers only
          output-axis tilings (``is_clean``). That single filter, plus the
          enumerator's refusal to emit the stick (innermost) dim, already drops
          the numerically fragile forms for every op kind, so matmul needs no
          guard of its own: a matmul's K/reduction axis is not an output axis and
          is excluded (reduction tiling routes through the accumulator/combine
          path, ~2 orders off CPU -- see ``_mlp_case``), and its N/stick dim is
          never emitted. What remains for a matmul is row/M-axis output tiling,
          which is correct and backend-accepted (see
          ``test_hint_matmul_row_tiling``), so a discovered tiling on that axis
          is honored the same as for any other op.

        (The ``_resize_device_layout`` gap #3218 that rejects a tile-sized read
        copy is confined to the span-overflow path, where a matmul feeds a
        differently-shaped consumer -- a separate mechanism, still xfailed, not
        reached by the ordinary M-axis output tiling offered here.)

        An op already tiled (``is_looped`` -- by the ``spyre_hint`` pass
        pre-stickification, a ``for_each_tile`` loop, or a prior apply) is left
        untouched, so the solve never re-tiles or un-tiles it, and so is every
        other op inside a ``for_each_tile`` region (``_prescribed_ops``): the
        user's loop covers it even where no level stamped it. The solve reads no
        hints of its own.
        """
        untiled = [TileSpec()]
        if not (config.auto_coarse_tiling and self._tilings_from_menu):
            return untiled
        if is_looped(op):
            return untiled
        if op.get_operation_name() in getattr(self, "_prescribed_ops", ()):
            return untiled
        if op_short_name(op) == "restickify":
            return untiled
        from torch_spyre._inductor.wsr.enumerate_tilings import enumerate_tile_options

        try:
            # enumerate_tile_options returns untiled first; the is_clean filter
            # keeps it and the output-only specs, preserving that order.
            readers = getattr(self, "_readers_by_name", {}).get(op.get_name(), ())
            options = [
                t
                for t in enumerate_tile_options(
                    op, max_dims=MAX_SEARCH_TILE_DEPTH, readers=readers
                )
                if t.is_clean
            ]
        except Unsupported:
            options = list(untiled)

        # Discovery offers the op tilings the solve is free to pick, but
        # the CP-SAT cost model carries no span term, so a discovered TileSpec is
        # never otherwise checked against the hardware read-distance limit
        # (span_limit) the span-overflow planner enforces. Drop any candidate
        # whose per-core read span would still overflow that limit -- including
        # the untiled option when the op's own full-size read overflows -- so the
        # solve can never choose a tiling that reintroduces the very span
        # violation coarse tiling exists to prevent, and abort when none fit.
        return _drop_read_distance_violations(op, options, max_cores)

    @property
    def _solver_generates_divisions(self) -> bool:
        """Whether the solver this allocator feeds generates divisions at all
        (``generates_divisions()``).

        The others read ``core_divisions`` and ``division_pairs`` exactly as
        before and would never look at a space. Building one is not free -- a
        ``WorkDivisionContext`` and a factor domain per axis, per buffer -- so an
        engine that would ignore the answer does not pay for it.
        """
        assert self.layout_planning is not None
        return self.layout_planning.generates_divisions()

    @property
    def _solver_chooses_tilings(self) -> bool:
        """Whether the solver this allocator feeds picks coarse tilings that
        this allocator applies: off the split space of a solver that generates
        its divisions. CP-SAT takes its tilings off the menu instead
        (``tilings_from_menu()``); ``apply_chosen_tilings`` applies either.
        """
        assert self.layout_planning is not None
        return config.auto_coarse_tiling and self.layout_planning.generates_divisions()

    def _division_space(
        self, op: Operation, readers: Sequence[ComputedBuffer] = ()
    ) -> Optional[OpSplitSpace]:
        """The op's split space; ``readers`` are the ops reading its output.

        The tiling half is attached only for the solver that can use it (see
        :attr:`_solver_chooses_tilings`): deriving it costs a stick-alignment
        analysis per output dim, so an engine that would ignore the answer does
        not pay for it.
        """
        # Local: enumerate_tilings imports scratchpad.coarse_tiling, which
        # imports this module.
        from torch_spyre._inductor.wsr.enumerate_tilings import build_tiling_space

        tiling = (
            build_tiling_space(op, max_dims=MAX_SEARCH_TILE_DEPTH, readers=readers)
            if self._solver_chooses_tilings
            else None
        )
        return build_op_split_space(op, config.sencores, tiling=tiling)


#: The placement routines, by ``config.layout_solver`` name: they decide every
#: address themselves and leave nothing to a family.
_PINS: dict[str, Pin] = {"bestfit": best_fit, "firstfit": first_fit}


def _planner_name(allocator: "ScratchpadAllocator") -> str:
    """The family's class name, or the pin's function name."""
    if allocator.layout_planning is not None:
        return allocator.layout_planning.__name__
    assert allocator.pin is not None
    return allocator.pin.__name__


def family_for(solver: str, hardware: Hardware) -> Optional[Family]:
    """The family that solves for ``solver`` (a ``config.layout_solver`` name)
    on ``hardware``, or None when a placement routine (:data:`_PINS`) decides
    every address. Every family plans for any card today.

    ``"cpsat"`` is :class:`OrToolsFamily`, or None (first-fit placement) when
    ortools is unavailable; ``"simulated_annealing"`` is :class:`SAFamily`.
    ``ilp_solver_ortools`` imports without ortools and leaves ``cp_model``
    ``None``; it is imported lazily so every non-cpsat path skips it.
    """
    if solver == "simulated_annealing":
        return SAFamily
    if solver != "cpsat":
        if solver in _PINS:
            return None
        raise ValueError(
            f"Invalid layout_solver config option '{solver}'. "
            "Valid options are: "
            f"{', '.join(['cpsat', *_PINS, 'simulated_annealing'])}."
        )
    from torch_spyre._inductor.optimizer.solver import ilp_solver_ortools

    if ilp_solver_ortools.cp_model is not None:
        return ilp_solver_ortools.OrToolsFamily
    # Once per process: this runs for every compile.
    warn_once(
        logger,
        "cpsat_unavailable",
        "cpsat layout solver unavailable (%s); falling back to first-fit placement.",
        ilp_solver_ortools._CP_MODEL_IMPORT_ERROR or "ortools is not installed",
    )
    return None


def allocator_for(family: Optional[Family]) -> ScratchpadAllocator:
    """The allocator settings config asks for, over ``family``
    (:func:`family_for`'s answer). The allocator itself never inspects config:

    * Without ``co_optimizing_lx_planning`` it plans LX placement only: the
      configured placement routine pins every address, or else the family
      solves in placement mode.
    * With ``co_optimizing_lx_planning`` it plans jointly over ``family``
      (:class:`SAFamily`, or :class:`OrToolsFamily` when ortools is available);
      a placement routine cannot co-optimize, so asking it to raises
      ``ValueError``.
    """
    size = _lx_planning_size()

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

    if config.co_optimizing_lx_planning:
        if family is None:
            raise ValueError(
                f"co_optimizing_lx_planning=True with layout_solver="
                f"'{config.layout_solver}' has no core-division-capable "
                "solver to co-optimize with (this requires layout_solver="
                "'cpsat' with ortools installed, or "
                "layout_solver='simulated_annealing'). Set "
                "co_optimizing_lx_planning=False (or "
                "CO_OPTIMIZING_LX_PLANNING=0) to use placement-only solving."
            )
        return ScratchpadAllocator(
            layout_planning=family,
            size=size,
            # As on main, the annealer's joint solve runs no post passes.
            post_optimization_passes=(
                [] if family is SAFamily else post_optimization_passes
            ),
            joint=True,
        )

    return ScratchpadAllocator(
        layout_planning=family,
        size=size,
        post_optimization_passes=post_optimization_passes,
        pin=(_PINS.get(config.layout_solver, first_fit) if family is None else None),
    )


def solve_decides_work_division() -> bool:
    """Whether the LX planning solve chooses the split of every op it can
    enumerate, so work division can be left to it (``divide_later``).

    True exactly when :func:`allocator_for` plans jointly, which needs a family:
    simulated annealing, or CP-SAT with ortools. Keep the two in step. Every
    placement-only allocator keeps the committed split as it is.
    """
    if not (config.lx_planning and config.co_optimizing_lx_planning):
        return False
    try:
        return family_for(config.layout_solver, target_hardware()) is not None
    except ValueError:
        # An unknown solver is plan_allocation's error to raise, not this one's.
        return False


def allocator_plans_span_overflow(
    allocator: ScratchpadAllocator, graph: GraphLowering
) -> bool:
    """Whether LX planning with ``allocator`` runs the span-overflow planner on
    ``graph``, in place of the graph generation, so that the solve picks the
    tilings (:func:`_plan_span_overflow`).

    This is the one switch for who runs the planner. LX planning asks it about
    the allocator it runs, and the generation about the configured allocator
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
    return allocator.joint and allocator.takes_span_overflow_tilings


def solve_decides_span_overflow_tiling(graph: GraphLowering) -> bool:
    """Whether LX planning with the configured allocator (:func:`allocator_for`)
    runs the span-overflow planner on ``graph``
    (:func:`allocator_plans_span_overflow`). The graph generation
    (``optimizer.optimizer.generate``) asks this, and pins no tiling if so.
    """
    # The cheap checks first, so no allocator is built when the answer is no.
    if config.ignore_span_overflow_hints or not solve_decides_work_division():
        return False
    try:
        allocator = allocator_for(family_for(config.layout_solver, target_hardware()))
    except ValueError:
        # A solver config allocator_for refuses; plan_allocation raises it.
        return False
    return allocator_plans_span_overflow(allocator, graph)


def _plan_span_overflow(
    lowering: GraphLowering,
    graph: SpyreOptimizationGraph,
    allocator: ScratchpadAllocator,
) -> SpanOverflowTilings:
    """Run the span-overflow planner here, in place of the graph generation,
    when ``allocator``'s solve picks the tilings. Otherwise return no tilings.

    :func:`allocator_plans_span_overflow` decides whether it does. The
    generation calls the same function with the configured allocator, so exactly
    one of the two runs the planner.

    A group the solve cannot take is tiled at once, with the planner's
    tilings, before the allocator reads the graph. The caller passes the menus
    of the other groups' ops to :meth:`ScratchpadAllocator.plan`, and tiles those groups
    (``left``) itself if the solve fails.
    """
    if not allocator_plans_span_overflow(allocator, lowering):
        return SpanOverflowTilings({}, [], [])
    with timing_recorder.stage(
        "stage:CoOptimizingAllocator:span_overflow_tilings"
    ) as event:
        tilings = span_overflow_tilings(graph, lowering)
    event.meta["menu_ops"] = len(tilings.menus)
    event.meta["left_groups"] = len(tilings.left)
    event.meta["kept_groups"] = len(tilings.kept)
    apply_pinned_tilings(graph, lowering)
    return tilings


def plan_allocation(lowering: GraphLowering, graph: SpyreOptimizationGraph) -> None:
    """LX planning (``config.lx_planning``), a step of the optimizer pass
    (``optimizer.optimizer``): assign LX scratchpad addresses to eligible buffers
    in ``lowering``, over ``graph``, its optimization graph.

    Runs after stickification and core division. Fixes the canonical owner
    order of LX-relayout sources, then plans with the allocator config asks
    for, over :func:`family_for`'s family. Graph operations are expected to be
    in topological order as guaranteed by GraphLowering.
    """
    if not config.lx_planning:
        # No plan to apply, and so no apply_plan to remove the read copies.
        elide_proven_read_copies(lowering)
        return
    anchor_lx_relayout_ownership(lowering)
    family = family_for(config.layout_solver, target_hardware())
    _plan_with(lowering, graph, allocator_for(family))


def _plan_with(
    lowering: GraphLowering,
    graph: SpyreOptimizationGraph,
    allocator: ScratchpadAllocator,
) -> None:
    """Plan ``lowering`` with ``allocator``; on a :class:`SolveError`, re-plan it
    with first-fit placement."""
    span_overflow = _plan_span_overflow(lowering, graph, allocator)
    try:
        allocator.plan(lowering, graph, span_overflow_menus=span_overflow.menus)
    except SolveError as error:
        # Strong exception guarantee: SolveError comes from the solve, or from the
        # span-overflow menu check before it (``_division_map``), before the
        # allocator commits divisions, relayouts or addresses, and allocator_for
        # configures no pre-passes. The one change to the graph before it is
        # _plan_span_overflow's: the span-overflow groups the solve cannot take,
        # tiled with the planner's tilings, which the fallback keeps. So the
        # first-fit fallback replans the graph with the work divisions already
        # committed and plans no LX relayouts: the placement-only flow
        # decides none.
        # Keep the failed allocator's post-allocation passes: allocator_for
        # adds LxContextSwitchingPass under the same flag that lets residency skip
        # the extern-kernel liveness guard, so dropping it would leave LX buffers
        # unprotected across FallbackKernel calls.
        logger.info(
            "LX layout solve failed with layout_solver=%s (%s); falling back to "
            "first-fit LX placement with the committed work divisions, without "
            "LX relayouts",
            config.layout_solver,
            error,
        )
        # Tile and divide what was left to the failed solve, in that order, so
        # first-fit placement plans the graph the passes would have built.
        apply_pinned_tilings(graph, lowering, solve_failed=True)
        decide_left_divisions(graph)
        ScratchpadAllocator(
            None,
            size=_lx_planning_size(),
            post_optimization_passes=allocator.post_optimization_passes,
            pin=first_fit,
        ).plan(lowering, graph)
