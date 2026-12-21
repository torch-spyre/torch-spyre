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
import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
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
    PerCoreView,
    op_read_writes,
    op_short_name,
)
from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor.work_division import (
    OpSplitSpace,
    build_op_split_space,
    build_residency_edge,
    divide_deferred_ops,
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
    connect_reads,
    set_in_place,
)
from torch_spyre._inductor.optimizer.apply_plan import apply_plan
from torch_spyre._inductor.optimizer.carries import mutation_target_names
from torch_spyre._inductor.optimizer.divisions import (
    DivisionMap,
    legal_fixed_division,
    split_option_is_legal,
    _DivisionPins,
    _drop_read_distance_violations,
    _fp8_matmul_consumer_seeds,
    _upstream_core_division,
)
from torch_spyre._inductor.optimizer.hardware import (
    Hardware,
    OpFactory,
    target_hardware,
)
from torch_spyre._inductor.optimizer.nodes import InputNode
from torch_spyre._inductor.optimizer.pricing import COST_PARAMS
from torch_spyre._inductor.optimizer.residency import (
    input_residency_reason,
    op_inputs_good_for_lx_inplace,
    residency_reasons,
)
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
    mem_usage_by_buf,
    liveness,
    served_reads_by_buffer,
    get_buffer_users,
    partial_lx_read_names,
    get_ncores_for_buffers,
    buffer_lifetimes,
)
from torch_spyre._inductor.scratchpad.graph_editor import (
    input_clone_view_failure,
    preview_input_clone,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    validated_drain_plans,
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
from torch_spyre._inductor.logging_utils import get_inductor_logger, warn_once
from torch_spyre._inductor.loop_facts import (
    is_looped,
)
from torch_spyre._inductor.loop_node import (
    all_ops,
    flat_view,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.scratchpad.lx_relayout import (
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


#: ``plan_allocation``'s template hooks, timed as one region each. The per-pass
#: timer sees the whole pass as a single region, and that region is a significant
#: fraction of frontend compile -- with nothing to say which part. These are the
#: finest attribution available without guessing at internals. The measured share
#: belongs in the pull request, not here, where it would go stale.
#:
#: Named rather than wrapped at the call sites, for two reasons: an override is a
#: different function object and gets timed without touching its call site, and
#: main reshapes ``plan_allocation``'s skeleton often enough that a block of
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


@_time_hooks
class ScratchpadAllocator:
    """
    Class for allocating on scratchpad
    """

    def __init__(
        self,
        layout_planning: Optional[Family],
        size: int,
        pre_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
        post_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
        *,
        pin: Optional[Pin] = None,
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
        """
        if pre_optimization_passes is None:
            pre_optimization_passes = []
        if post_optimization_passes is None:
            post_optimization_passes = []

        self.pre_optimization_passes = pre_optimization_passes
        self.post_optimization_passes = post_optimization_passes
        self.layout_planning = layout_planning
        self.pin = pin
        self.size = size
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

    def plan_allocation(
        self,
        graph: GraphLowering,
        *,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ):
        """Run pre-passes, assign LX addresses to eligible buffers, then run post-passes.

        This is a template method: the skeleton (pre-passes -> generate
        buffers -> pin -> solve what is left open -> :func:`apply_plan` ->
        post-passes) is
        fixed, while subclasses override the ``_prepare_buffers`` / ``_solve``
        hooks to swap in their buffer type and solver call. The base hooks
        implement the fixed-division, placement-only flow. :func:`apply_plan`
        writes whatever the solve decided -- tilings, divisions, relayouts, LX
        views and addresses -- into the graph, for every allocator alike.

        Subclasses override hooks, never this body: a copy silently misses
        every later change to the shared steps (it already did, on
        ``_solve``'s arity).

        Args:
            graph: Lowered graph whose buffers will be assigned LX scratchpad
                addresses where viable.
            span_overflow_menus: Name of each op whose span-overflow tiling is
                left to the solve -> the tilings the solve picks from. Only an
                allocator that takes them is given any
                (:func:`allocator_plans_span_overflow`).
        """
        self._run_passes(self.pre_optimization_passes, graph)
        # The state the solve prices: built once, after the pre-passes, and passed
        # down as an argument (never kept on ``self``). Nothing edits the graph
        # between here and the solve (measured over 419 plan_allocation runs for
        # loop queries A1). While the loop checks are on, ``check_current``
        # detects a change to the op list (an op's identity or order) or to the
        # loops each op runs in (an op re-wrapped in a new node, or moved into or
        # out of a body). A rewrite that reconstructs an op
        # (``redirect_computed_buffer_reads``) is a new op and is caught; a change
        # made in place to the same op object is not.
        # An op the program does not hold raises ``KeyError``.
        program = LoopProgram(graph)
        buffers = self._prepare_buffers(
            graph,
            program=program,
            span_overflow_menus=span_overflow_menus,
        )
        if self.pin is not None:
            self.pin(buffers)
        if buffers.under_constrained:
            self._solve(self._build_solver(buffers), graph)
        apply_plan(buffers, graph)
        self._run_passes(self.post_optimization_passes, graph)

    @staticmethod
    def _run_passes(
        passes: Sequence[ScratchpadOptimizationPass], graph: GraphLowering
    ) -> None:
        for p in passes:
            p.apply_pass(graph)

    def _prepare_buffers(
        self,
        graph: GraphLowering,
        *,
        program: LoopProgram,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> SpyreOptimizationGraph:
        """The graph to hand the solver. Base: fixed-division boxes.

        ``program`` is ``graph``'s, built by ``plan_allocation``; the base prices
        nothing and passes it to :meth:`_generate_buffers` for the buffers'
        uses and lifetimes."""
        if config.lx_planner_relayout:
            logger.debug(
                "LX relayout is not supported by %s; continuing without relayout",
                _planner_name(self),
            )
        return SpyreOptimizationGraph(
            self._generate_buffers(graph, program=program), self.size, target_hardware()
        )

    def _solve(self, solver: Any, graph: GraphLowering) -> Sequence[Any]:
        """Assign LX addresses. Base: the family's placement mode
        (``plan_layout``), every division fixed; see :func:`note_no_room`."""
        allocation = solver.plan_layout()
        note_no_room(allocation)
        return allocation

    def _get_op_name(self, op: Any) -> str:
        return op_short_name(op)

    def _build_bound_buffers(
        self,
        graph: GraphLowering,
        in_place: dict[str, list[str]],
        mem_usage: dict,
        reasons: dict[str, Optional[str]],
        *,
        uses_by_buffer: dict[str, list[int]],
        served_reads: Mapping[str, int],
        program: LoopProgram,
        ncores: dict[str, int],
        ncores_reasons: dict[str, str],
        lx_views: dict[str, PerCoreView],
        live_ranges: Mapping[str, tuple[int, int]],
    ) -> list[Box]:
        """Build one box per buffer, barred or not; OpFactory picks an output's class.

        Nothing is dropped for eligibility: an ineligible buffer is handed over
        carrying its ``residency_reason`` and the solver declines to place it
        (see :meth:`SpyreOptimizationGraph.excluded`). Only buffers with no lifetime at
        all are skipped -- an unused graph input has no ``uses[0]``, so there is
        no interval to reason about.

        Graph inputs are pinned by cloning them into LX rather than placed
        directly, so their verdict comes from
        :func:`input_residency_reason` and their footprint is computed
        here rather than read off ``mem_usage`` (which covers ops only).

        ``live_ranges`` (:func:`buffer_lifetimes`) gives each built buffer its
        ``lifetime`` and the reverse-parent edge its handoff ticks.
        """
        factory = OpFactory(target_hardware())
        buffers: list[Box] = []
        for output_name, info in mem_usage.items():
            uses = uses_by_buffer.get(output_name, [])
            if not uses:
                continue
            buffers.append(
                factory.box_class(graph.get_buffer(output_name))(
                    output_name,
                    # An unsized (-1) or core-div-mismatched (negative) entry is
                    # always barred, so its footprint is never used; clamp it so
                    # a nonsense size can never look placeable.
                    max(0, info["size_per_core"]),
                    uses,
                    first_use_is_read=False,
                    residency_reason=reasons.get(output_name),
                    lifetime=live_ranges[output_name],
                    lx_view=lx_views.get(output_name),
                    served_reads=served_reads.get(output_name, 0),
                )
            )

        # Consumer buffers already built above (intermediates + graph outputs),
        # indexed for the reverse-parent edge below. A graph-input clone can only
        # ever be an in-place *parent* -- it is pinned to LX and dies at its last
        # read, and its source stays in HBM (not an LX candidate), so it has no
        # parent of its own. The value is letting the consumer that performs that
        # last read reuse the clone's slot for its own output.
        built_by_name = {b.name: b for b in buffers}
        # Copy: the reverse-parent block below appends to a consumer's list,
        # which would otherwise mutate the shared ``in_place`` dict.
        in_place_names = {name: list(in_place.get(name, [])) for name in built_by_name}
        mutated_buffers = mutation_target_names(graph)
        partial_lx_reads = partial_lx_read_names(graph)
        buffer_users: Optional[dict[str, list[Operation]]] = None
        operations = flat_view(graph.operations)
        for input_name in graph.graph_input_names:
            uses = uses_by_buffer.get(input_name, [])
            if not uses:
                continue
            reason = input_residency_reason(
                graph,
                input_name,
                uses,
                served_reads=served_reads.get(input_name, 0),
                partial_lx_reads=partial_lx_reads,
                span=program.live_interval(input_name),
                mutated_buffers=mutated_buffers,
                ncores=ncores,
                ncores_reasons=ncores_reasons,
                division_is_fixed=True,
            )
            if reason is None:
                # The readers accepted this view through their own loops; the
                # clone writes it through a loop over the input's own shape.
                if buffer_users is None:
                    buffer_users = get_buffer_users(graph)
                failure = input_clone_view_failure(
                    preview_input_clone(
                        graph, graph.get_buffer(input_name), buffer_users[input_name]
                    ),
                    lx_views[input_name],
                )
                if failure is not None:
                    reason = f"clone ownership: {failure}"
            clone_size = self._input_footprint(graph, input_name, ncores)
            buffers.append(
                InputNode(
                    input_name,
                    clone_size,
                    uses,
                    first_use_is_read=True,
                    residency_reason=reason,
                    lifetime=live_ranges[input_name],
                    lx_view=lx_views.get(input_name),
                    served_reads=served_reads.get(input_name, 0),
                )
            )

            # Reverse-parent edge (issue #3212): let the input clone's last consumer
            # reuse the clone's LX slot in place. The op at the clone's last-use tick
            # both reads the clone and writes its own output, so the
            # single-handoff-tick invariant holds for that consumer alone (enforced
            # by ``_inplace_edge_ok``'s ``parent_end == child_start`` check). Only
            # when the clone can actually reside (``reason is None``) and the
            # consumer is a built candidate with matching per-core size, device
            # layout, a pointwise producer, and no core-division mismatch is there
            # anything safe to merge.
            if reason is not None:
                continue
            consumer_op = operations[uses[-1]]
            consumer = built_by_name.get(consumer_op.name)
            if consumer is None or input_name in in_place_names[consumer.name]:
                continue
            # A multi-output op (e.g. max/aminmax) carries a MultiOutputLayout with
            # no single ``device_layout``, so it cannot alias one input clone in
            # place; skip it (matches the guard in
            # ``_determine_in_place_division_invariant``).
            consumer_layout = graph.get_buffer(consumer_op.name).get_layout()
            input_layout = graph.get_buffer(input_name).layout
            if not hasattr(consumer_layout, "device_layout") or not hasattr(
                input_layout, "device_layout"
            ):
                continue
            if self._inplace_edge_ok(
                child_pointwise_inputs=op_inputs_good_for_lx_inplace(consumer_op),
                parent_name=input_name,
                child_size_per_core=consumer.size,
                parent_size_per_core=clone_size,
                child_device_layout=consumer_layout.device_layout,
                parent_device_layout=input_layout.device_layout,
                child_start=_handoff_child_start(consumer_op.name, live_ranges),
                parent_end=_handoff_parent_end(input_name, live_ranges),
                child_core_div_mismatch=mem_usage[consumer_op.name][
                    "core_div_mismatch"
                ],
            ):
                in_place_names[consumer.name].append(input_name)

        nodes = {b.name: b for b in buffers}
        for output_name in built_by_name:
            box = nodes[output_name]
            connect_reads(box, mem_usage[output_name]["op_inputs"], nodes)
            set_in_place(box, in_place_names[output_name])
        return buffers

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

        This is the sole definition of a legal in-place edge, shared by
        ``_determine_in_place`` / ``_build_bound_buffers`` (placement path) and
        ``_determine_in_place_division_invariant`` / ``Builder.build``
        (co-optimizing path), so they cannot drift.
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

    @staticmethod
    def _input_footprint(
        graph: GraphLowering, name: str, ncores: dict[str, int]
    ) -> int:
        """Per-core LX footprint of a cloned graph input, or 0 when it has no
        computable one (in which case ``input_residency_reason`` has already
        barred it, so the value is never used)."""
        layout = getattr(graph.get_buffer(name), "layout", None)
        dev_layout = getattr(layout, "device_layout", None)
        num_cores = ncores.get(name, -1)
        if dev_layout is None or num_cores < 1:
            return 0
        return get_device_size_in_bytes(dev_layout) // num_cores

    def _determine_in_place(
        self,
        graph: GraphLowering,
        mem_usage: dict,
        uses_by_buffer: dict[str, list[int]],
        reasons: dict[str, Optional[str]],
        live_ranges: Mapping[str, tuple[int, int]],
    ) -> dict[str, list[str]]:
        """In-place reuse candidates: ``buf -> [inputs whose slot it may take]``.

        Only buffers that may actually reside are considered on either side of
        the pair. A barred buffer has no LX slot to hand over or inherit, so
        pairing with one is meaningless -- and it would let two unsized (-1)
        sentinels match each other on size.
        """
        allow_inplace: dict[str, list[str]] = {}
        in_place_allowed = {
            op.name: op_inputs_good_for_lx_inplace(op)
            for op in all_ops(graph.operations)
        }
        for buf_name, info in mem_usage.items():
            allow_inplace[buf_name] = []
            if not in_place_allowed.get(buf_name):
                continue
            if reasons.get(buf_name) is not None or not uses_by_buffer.get(buf_name):
                continue
            out_start = _handoff_child_start(buf_name, live_ranges)
            out_ten_layout = graph.get_buffer(buf_name).get_layout().device_layout
            out_size = info["size_per_core"]
            for input_buf in info["op_inputs"]:
                if input_buf not in mem_usage or not uses_by_buffer[input_buf]:
                    continue
                if reasons.get(input_buf) is not None:
                    continue
                in_ten_layout = graph.get_buffer(input_buf).get_layout().device_layout
                if self._inplace_edge_ok(
                    child_pointwise_inputs=in_place_allowed[buf_name],
                    parent_name=input_buf,
                    child_size_per_core=out_size,
                    parent_size_per_core=mem_usage[input_buf]["size_per_core"],
                    child_device_layout=out_ten_layout,
                    parent_device_layout=in_ten_layout,
                    child_start=out_start,
                    parent_end=_handoff_parent_end(input_buf, live_ranges),
                    child_core_div_mismatch=info["core_div_mismatch"],
                ):
                    allow_inplace[buf_name].append(input_buf)
        return allow_inplace

    def _generate_buffers(
        self,
        graph: GraphLowering,
        cache: Optional[dict] = None,
        timings: Optional[dict[str, float]] = None,
        *,
        program: LoopProgram,
    ) -> list[Box]:
        # Compute the graph-wide residency facts + mem_usage once and share; the
        # helpers below treat them read-only. `ncores` is the placement path's
        # split-dependent core-div check; get_read_writes() is memoized per op
        # by `op_read_writes`, so it doesn't re-trace across leaves.
        t0 = time.perf_counter()
        program.check_current(graph, where="_generate_buffers")
        uses_by_buffer = liveness(program)
        served_reads = served_reads_by_buffer(program)
        live_ranges = buffer_lifetimes(program)
        ncores, ncores_reasons, lx_views = get_ncores_for_buffers(graph)
        t1 = time.perf_counter()
        mem_usage = mem_usage_by_buf(graph, cache)
        t2 = time.perf_counter()
        if timings is not None:
            timings["residency"] += t1 - t0
            timings["mem_usage"] += t2 - t1

        # Divisions are already committed on this path, so a core-division
        # mismatch between a buffer's users is fatal and is checked here.
        reasons = residency_reasons(
            graph,
            list(mem_usage),
            division_is_fixed=True,
            uses_by_buffer=uses_by_buffer,
            served_reads=served_reads,
            program=program,
            ncores=ncores,
            ncores_reasons=ncores_reasons,
        )
        in_place = self._determine_in_place(
            graph,
            mem_usage,
            uses_by_buffer,
            reasons,
            live_ranges,
        )
        buffers = self._build_bound_buffers(
            graph,
            in_place,
            mem_usage,
            reasons,
            uses_by_buffer=uses_by_buffer,
            served_reads=served_reads,
            program=program,
            ncores=ncores,
            ncores_reasons=ncores_reasons,
            lx_views=lx_views,
            live_ranges=live_ranges,
        )
        return buffers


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
class CoOptimizingAllocator(ScratchpadAllocator):
    def __init__(
        self,
        layout_planning: Family,
        size: int,
        pre_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
        post_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
    ):
        """Joint core-division + LX-placement allocator.

        Args:
            layout_planning: Class of a core-division-aware solver -- the
                OR-Tools ``OrToolsFamily`` (ILP) or
                ``SAFamily``. This allocator drives the *joint*
                entry point, ``plan_layout_and_core_divisions``. The
                ortools-missing fallback to first-fit placement lives in
                :func:`select_allocator`, which never constructs this
                allocator without a valid factory.
            pre_optimization_passes: Graph passes applied before layout planning.
            post_optimization_passes: Graph passes applied after layout planning.
        """
        super().__init__(
            layout_planning=layout_planning,
            size=size,
            pre_optimization_passes=pre_optimization_passes,
            post_optimization_passes=post_optimization_passes,
        )
        self._tilings_from_menu = layout_planning.tilings_from_menu()

    def _prepare_buffers(
        self,
        graph: GraphLowering,
        *,
        program: LoopProgram,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> SpyreOptimizationGraph:
        # Validate the post-loop drain plans exactly once, here, before the
        # solver runs: the residency gate, the lifetime extension and the push
        # must all consume this same object.  Re-deriving it after the solve
        # could disagree with what residency actually admitted.
        self._validated_drain_plans = validated_drain_plans(
            graph, division_is_fixed=False, program=program
        )
        return Builder(target_hardware()).build(
            graph, program=program, planner=self, menus=span_overflow_menus
        )

    @property
    def takes_span_overflow_tilings(self) -> bool:
        """Takes span-overflow menus (``plan_allocation``'s
        ``span_overflow_menus``): it takes tilings off its menus."""
        return self._tilings_from_menu

    def _solve(self, solver: Any, graph: GraphLowering) -> Sequence[Any]:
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
            for op in flat_view(graph.operations):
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
                    "allocator": type(self).__name__,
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

    def _division_map(
        self,
        graph: GraphLowering,
        *,
        program: LoopProgram,
        allow_deferred_read_candidates: bool = False,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> "DivisionMap":
        """Per-op core-division candidates for the joint-division solve.

        Every op gets at least one ``CoreDivisionAndTiling`` so the slicing-match
        gate can constrain it. Pointwise / Reduction ops get the enumerated candidates;
        every other op falls back to its committed symbol-keyed division. No
        op-kind pre-filter -- residency is
        gated per buffer (``_residency_by_buf``) and by the solver, so ineligible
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

        ``program`` is ``graph``'s; the for_each_tile regions are read from it.

        Whatever the path, every candidate returned is within the ``sencores`` budget
        -- asserted here because nothing downstream re-checks it (issue #4387).
        """
        max_cores = config.sencores
        menus = span_overflow_menus or {}
        operations = flat_view(graph.operations)
        # Tilings are offered per op (``_tiling_candidates``), but whether an op
        # sits inside a for_each_tile region, and who reads its output, are
        # graph-level facts.
        self._prescribed_ops: frozenset[str] = frozenset()
        self._readers_by_name: dict[str, list[Operation]] = {}
        if config.auto_coarse_tiling and self._tilings_from_menu:
            from torch_spyre._inductor.scratchpad.coarse_tiling import (
                prescribed_regions,
            )

            program.check_current(graph, where="_division_map")
            self._prescribed_ops = frozenset(
                name for region in prescribed_regions(program) for name in region.names
            )
            for reader in operations:
                for name in {dep.name for dep in reader.get_read_writes().reads}:
                    self._readers_by_name.setdefault(name, []).append(reader)

        pins = _DivisionPins(
            graph, allow_deferred_read_candidates=allow_deferred_read_candidates
        )
        fp8_consumer_seeds = _fp8_matmul_consumer_seeds(graph)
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
        graph: GraphLowering | None = None,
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
        graph: GraphLowering | None = None,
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
        if self._get_op_name(op) == "restickify":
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

    def _determine_in_place_division_invariant(
        self, graph: GraphLowering, *, program: LoopProgram
    ) -> dict[str, list[str]]:
        """Co-opt in-place candidates: keep only the *division-invariant*
        preconditions here and defer the division-dependent ones to the solver.

        The per-core size match and core-division compatibility depend on the
        division the ILP has not yet chosen, so they are enforced in the solver
        (``eff_size`` equality + the ``division_pairs`` gate). What stays as a
        pre-filter is division-invariant: lifetime adjacency
        (``in_end == out_start``, the single-tick-handoff invariant the solver's
        no-overlap relaxation relies on but cannot re-derive) and identical device
        layouts (required for the storage to alias).
        """
        allow_inplace: dict[str, list[str]] = {}
        mem_usage = mem_usage_by_buf(graph)
        in_place_allowed = {
            op.name: op_inputs_good_for_lx_inplace(op)
            for op in all_ops(graph.operations)
        }
        program.check_current(graph, where="_determine_in_place_division_invariant")
        uses_by_buffer = liveness(program)
        live_ranges = buffer_lifetimes(program)
        for buf_name, info in mem_usage.items():
            allow_inplace[buf_name] = []
            if not in_place_allowed[buf_name]:
                continue
            # Unplaceable producers (e.g. a ``MultiOutputLayout`` tuple op like
            # max-with-indices) carry no ``device_layout``: their storage cannot
            # alias an input, so skip rather than raise ``AttributeError``.
            out_layout = graph.get_buffer(buf_name).layout
            if not hasattr(out_layout, "device_layout"):
                continue
            out_start = _handoff_child_start(buf_name, live_ranges)
            out_ten_layout = out_layout.device_layout
            for input_buf in info["op_inputs"]:
                # Graph inputs / constants now appear in ``op_inputs`` but are not
                # solver buffers, so they can't be in-place aliasing parents (the
                # solver's ``_check_in_place_relationships`` would fail to resolve
                # them). Skip them, matching the base allocator's guard.
                if input_buf not in mem_usage or not uses_by_buffer[input_buf]:
                    continue
                in_layout = graph.get_buffer(input_buf).layout
                if not hasattr(in_layout, "device_layout"):
                    continue
                in_ten_layout = in_layout.device_layout
                # The division-invariant edge gate (layout match + single handoff
                # tick; per-core size and core-division deferred to the solver). The
                # ``division_invariant`` mode also applies the per-input
                # pointwise-eligibility test (``input_buf in in_place_allowed``): for
                # pointwise-tagged ops that is every read (a no-op), but for a
                # non-tagged Pointwise op it drops an input read at a different index
                # than the output write -- which must not be aliased over the output.
                if self._inplace_edge_ok(
                    child_pointwise_inputs=in_place_allowed[buf_name],
                    parent_name=input_buf,
                    child_device_layout=out_ten_layout,
                    parent_device_layout=in_ten_layout,
                    child_start=out_start,
                    parent_end=_handoff_parent_end(input_buf, live_ranges),
                    division_invariant=True,
                ):
                    allow_inplace[buf_name].append(input_buf)
        return allow_inplace

    def _residency_by_buf(
        self,
        graph: GraphLowering,
        mem_usage: dict,
        uses_by_buffer: dict[str, list[int]],
        drain_plans: Collection[str] = (),
        tileable: Collection[str] = (),
        *,
        served_reads: Mapping[str, int],
        program: LoopProgram,
    ) -> dict[str, Optional[str]]:
        """Per-buffer residency verdict: ``None`` if the buffer may be pinned in
        LX, else the reason it may not.

        Every buffer is handed to the solver so it participates in the slicing
        match, but participation is not residency. The predicate is the shared
        one in :func:`_output_residency_reason` -- the same list the placement
        path uses -- with ``division_is_fixed=False``: this allocator *chooses*
        each op's core division, so pre-rejecting a buffer whose users disagree
        under the upstream-committed division would be premature. The solver's
        ``division_pairs`` slicing gate decides that instead. ``ncores`` is
        therefore not needed here.
        """
        return residency_reasons(
            graph,
            list(mem_usage),
            division_is_fixed=False,
            uses_by_buffer=uses_by_buffer,
            served_reads=served_reads,
            program=program,
            drain_plans=drain_plans,
            tileable=tileable,
        )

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

    def _eligible_clone_inputs(
        self,
        graph: GraphLowering,
        uses_by_buffer: dict[str, list[int]],
        *,
        served_reads: Mapping[str, int],
        program: LoopProgram,
    ) -> list[str]:
        """Graph inputs eligible to be cloned into LX.

        The same shared predicate the placement path's input loop uses, with
        ``division_is_fixed=False``: the core division is deferred to the solver,
        since a clone can take any division for which some valid choice
        satisfies all its children. That constraint is enforced by requiring
        each child to match the parent, not by pre-rejecting here.
        """
        mutated_buffers = mutation_target_names(graph)
        partial_lx_reads = partial_lx_read_names(graph)
        return [
            name
            for name in graph.graph_input_names
            if input_residency_reason(
                graph,
                name,
                uses_by_buffer.get(name, []),
                served_reads=served_reads.get(name, 0),
                partial_lx_reads=partial_lx_reads,
                span=program.live_interval(name),
                mutated_buffers=mutated_buffers,
                division_is_fixed=False,
            )
            is None
        ]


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


def select_allocator() -> ScratchpadAllocator:
    """Build the scratchpad allocator and inject its family from config.

    This is the single place that maps config to an allocator, so the
    allocators themselves take an explicit family and never inspect config:

    * Without ``co_optimizing_lx_planning``, returns a :class:`ScratchpadAllocator`
      that plans LX placement only: the configured placement routine pins every
      address, or else the family solves in placement mode.
    * With ``co_optimizing_lx_planning``, returns a :class:`CoOptimizingAllocator`
      over the family :func:`family_for` resolves (:class:`SAFamily`, or
      :class:`OrToolsFamily` when ortools is available); a placement routine
      cannot co-optimize, so asking it to raises ``ValueError``.
    """
    size = _lx_planning_size()
    family = family_for(config.layout_solver, target_hardware())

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
        return CoOptimizingAllocator(
            layout_planning=family,
            size=size,
            # As on main, the annealer's joint solve runs no post passes.
            post_optimization_passes=(
                [] if family is SAFamily else post_optimization_passes
            ),
        )

    return ScratchpadAllocator(
        layout_planning=family,
        size=size,
        post_optimization_passes=post_optimization_passes,
        pin=(_PINS.get(config.layout_solver, first_fit) if family is None else None),
    )


def solve_decides_work_division() -> bool:
    """Whether the LX planning solve chooses the split of every op it can
    enumerate, so work division can be left to it (``defer_work_division``).

    True exactly when :func:`select_allocator` builds a
    :class:`CoOptimizingAllocator`, which needs a family: simulated annealing,
    or CP-SAT with ortools. Keep the two in step. Every placement-only
    allocator keeps the committed split as it is.
    """
    if not (config.lx_planning and config.co_optimizing_lx_planning):
        return False
    try:
        return family_for(config.layout_solver, target_hardware()) is not None
    except ValueError:
        # An unknown solver is select_allocator's error to raise, not this one's.
        return False


def allocator_plans_span_overflow(
    allocator: ScratchpadAllocator, graph: GraphLowering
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
    return (
        isinstance(allocator, CoOptimizingAllocator)
        and allocator.takes_span_overflow_tilings
    )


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
        # A solver config select_allocator refuses; scratchpad_planning raises it.
        return False
    return allocator_plans_span_overflow(allocator, graph)


def _plan_span_overflow(
    allocator: ScratchpadAllocator, graph: GraphLowering
) -> SpanOverflowTilings:
    """Run the span-overflow planner here, in place of its pass, when
    ``allocator``'s solve picks the tilings. Otherwise return no tilings.

    :func:`allocator_plans_span_overflow` decides whether it does. The pass
    calls the same function with the configured allocator, so exactly one of
    the two runs the planner.

    A group the solve cannot take is tiled at once, with the planner's
    tilings, before the allocator reads the graph. The caller passes the menus
    of the other groups' ops to ``plan_allocation``, and tiles those groups
    (``left``) itself if the solve fails.
    """
    if not allocator_plans_span_overflow(allocator, graph):
        return SpanOverflowTilings({}, [], [], [])
    with timing_recorder.stage(
        "stage:CoOptimizingAllocator:span_overflow_tilings"
    ) as event:
        tilings = span_overflow_tilings(graph)
    event.meta["menu_ops"] = len(tilings.menus)
    event.meta["left_groups"] = len(tilings.left)
    event.meta["kept_groups"] = len(tilings.kept)
    apply_planner_tilings(graph, tilings.kept, tilings.dim_hint_assignments)
    return tilings


def scratchpad_planning(
    graph: GraphLowering,
    allocator: Optional[ScratchpadAllocator] = None,
) -> None:
    """Assign LX scratchpad addresses to eligible buffers in a lowered graph.

    Called after stickification and core-division are complete. Graph operations
    are expected to be in topological order as guaranteed by GraphLowering.

    Args:
        graph: Lowered graph to plan scratchpad memory for.
        allocator: Allocator strategy to use. Defaults to the config-selected
            allocator (see :func:`select_allocator`).
    """
    if allocator is None:
        allocator = select_allocator()
    span_overflow = _plan_span_overflow(allocator, graph)
    try:
        allocator.plan_allocation(graph, span_overflow_menus=span_overflow.menus)
    except SolveError as error:
        # Strong exception guarantee: SolveError comes from the solve, or from the
        # span-overflow menu check before it (``_division_map``), before the
        # allocator commits divisions, relayouts or addresses, and select_allocator
        # configures no pre-passes. The one change to the graph before it is
        # _plan_span_overflow's: the span-overflow groups the solve cannot take,
        # tiled with the planner's tilings, which the fallback keeps. So the
        # first-fit fallback replans the graph with the work divisions already
        # committed and plans no LX relayouts: the placement-only flow
        # decides none.
        # Keep the failed allocator's post-allocation passes: select_allocator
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
        apply_planner_tilings(
            graph, span_overflow.left, span_overflow.dim_hint_assignments
        )
        divide_deferred_ops(graph)
        ScratchpadAllocator(
            None,
            size=_lx_planning_size(),
            post_optimization_passes=allocator.post_optimization_passes,
            pin=first_fit,
        ).plan_allocation(graph)
