# Copyright 2025 The Torch-Spyre Authors.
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

import contextlib
import inspect
import logging
import time
from collections.abc import Iterator, Iterable
from typing import Optional, Any, Callable

import torch
import torch.fx.graph
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

try:
    # valid for torch 2.13
    from torch._inductor.custom_graph_pass import CustomSchedulerPass
except ImportError:
    # torch < 2.13 has no dedicated scheduler-pass base. Fall back to
    # CustomGraphPass
    CustomSchedulerPass = CustomGraphPass


from torch._inductor.graph import GraphLowering
from torch._inductor import ir
from torch._inductor.ir import MultiOutput, Operation
from torch._inductor.scheduler import BaseSchedulerNode

from . import timing_recorder

# Re-exported for its historical import site (tests, callers import it from
# passes). Defined in errors.py so graph_validation can subclass it without an
# import cycle (passes imports graph_validation).
from .errors import InvalidGraphError
from .graph_validation import validate_graph
from .logging_utils import get_inductor_logger
from .parallel_precompile import report_output_layouts
from . import pass_counters
from .pass_counters import COUNTERS
from .provenance import SpyreGraphTransformObserver, reset_provenance_warnings

from .padding import (
    insert_bmm_padding,
    insert_restickify_padding,
    insert_staggered_ea_padding,
)
from .reserved_dims_contract import apply_reserved_dims_contract
from .temp_passes import (
    bmm_unflatten_pass,
    decompose_addmm,
    mm_to_bmm_pass,
    strided_stick_slice_to_index_select,
)
from .wsr.coarse_tile import validate_coarse_tile_groups
from .wsr.coarse_tile_span_overflow import span_overflow_groups
from .wsr.for_each_tile_lowering import (
    clear_marker_maps,
    splice_while_loops,
    split_multi_ops_in_while_loop_bodies,
)
from . import config
from .propagate_hints import (
    collect_spyre_hints,
)
from .wsr.propagate_named_dims import (
    propagate_named_dims,
    validate_named_dims,
    assign_dim_hints,
)
from .propagate_layouts import (
    propagate_mutation_layouts,
    propagate_spyre_tensor_layouts,
)
from .nonstick_dim_order import reorder_nonstick_dims, reorder_nonstick_dims_mutation
from .optimize_restickify import optimize_restickify_locations
from .insert_restickify import (
    finalize_layouts,
    insert_post_mutation_restickify,
    insert_restickify,
    validate_no_restickify_on_mutation_targets,
)
from .enforce_indirect_access_layout import enforce_indirect_access_layout
from .fold_shared_indirect_dims import fold_shared_indirect_dims
from .hbm_pool_planning import hbm_pool_planning
from .sharded_hbm import plan_sharded_hbm
from .work_division import (
    work_distribution,
    cost_model_matmul_division,
    defer_work_division,
)
from .pass_utils import format_operations, finalize_work_division_for_scheduler
from .scratchpad.allocator import (
    scratchpad_planning,
    solve_decides_span_overflow_tiling,
    solve_decides_work_division,
)
from .scratchpad.coarse_tiling import apply_planner_tilings
from .scratchpad.lx_relayout import anchor_lx_relayout_ownership
from .fusion import sink_collective_waits, spyre_fuse_nodes
from .scheduler import (
    prepare_spyre_kernels,
)
from .constants import DEVICE_NAME
from .deadcode_elimination import deadcode_elimination
from .loop_carries import apply_loop_carries
from .loop_checker import check_loops
from .loop_node import (
    OpsView,
    all_ops,
    build_pending_loop_nodes,
    expand,
    has_loop_nodes,
    known_loop_free,
)
from . import loop_scheduler
from .dedup_constants import dedup_and_promote_constants
from .read_copy_elision import elide_proven_read_copies
from .materialize_hinted_views import materialize_hinted_views
from .wsr.loop_tiling_lowering import tile_groups
from .precision_cast_barriers import drop_precision_cast_barriers
from .dump_cost_model import dump_cost_model

# The module as well as the names: ``LAST_REPORT`` is per-thread storage resolved
# through a module ``__getattr__``, so it has to be read as an attribute at call time.
# ``from .cost_model_pass import LAST_REPORT`` would bind one thread's value forever.
from . import cost_model_pass as cost_model_pass_module
from .cost_model_pass import CostReport, cost_model_pass
from .package_key import torch_spyre_key
from .split_multi_ops import split_multi_ops
from .element_arrangement import (
    insert_ea_shuffle,
    validate_ops,
)


logger = get_inductor_logger("passes")


def _get_pass_name(pass_fn: Callable) -> str:
    """Get a human-readable name for a pass function."""
    # A PatternMatcherPass is registered as its bound `apply`, so every one of
    # them would otherwise report the same name.
    pattern_name = getattr(getattr(pass_fn, "__self__", None), "pass_name", None)
    if isinstance(pattern_name, str) and pattern_name:
        return pattern_name
    if hasattr(pass_fn, "__name__"):
        return pass_fn.__name__
    if hasattr(pass_fn, "__func__"):
        return pass_fn.__func__.__name__
    return type(pass_fn).__name__


def _should_log_pass(pass_name: str) -> bool:
    """Check if per-pass logging is enabled for the given pass name."""
    log_passes_cfg = config.log_passes
    if not log_passes_cfg:
        return False
    if log_passes_cfg in ("all", "1"):
        return True
    selected = {s.strip() for s in log_passes_cfg.split(",")}
    return pass_name in selected


def _graph_has_spyre_device(graph: torch.fx.graph.Graph) -> bool:
    return any(
        isinstance(node, torch.fx.Node)
        and isinstance(node.meta.get("val"), torch.Tensor)
        and node.meta["val"].device.type == DEVICE_NAME
        for node in graph.nodes
    )


def _nodes_have_spyre_device(nodes: list[BaseSchedulerNode]) -> bool:
    return any(
        node.get_device() is not None and node.get_device().type == DEVICE_NAME
        for node in nodes
    )


def _operations_have_spyre_device(operations: list[Operation]) -> bool:
    return any(
        op.get_device() is not None and op.get_device().type == DEVICE_NAME
        for op in operations
    )


def _count_ops(operations: Iterable[Any]) -> int:
    """How many ops ``operations`` yields (pass ``all_ops`` for the leaf count)."""
    return sum(1 for _ in operations)


def _uuid(passes: list[Callable]) -> Optional[Any]:
    # The key covers the whole installed torch_spyre package
    # (torch_spyre_key, #5149), so an edit to a lowering, the codegen, or _C
    # invalidates the Inductor caches, not just an edit to a pass.
    #
    # A pass is still hashed by its own source file on top of that, unless it
    # is a wrapper that declares the real passes it runs via @_runs — then we
    # hash those. The package hash already covers every in-package file; the
    # per-pass hash remains for a @_runs entry that lives outside the package.
    files = [
        inspect.getfile(fn) for p in passes for fn in getattr(p, "_pass_sources", (p,))
    ]
    # Use dict.fromkeys instead of set for deterministic order.
    pass_files = get_hash_for_files(tuple(dict.fromkeys(files + [__file__])))
    return f"{torch_spyre_key()}:{pass_files}"


class _SpyreGraphPassPipeline(CustomGraphPass):
    """Pipeline over a post-grad FX graph, guarded by Spyre-device presence."""

    def __init__(self, passes: list[Callable]):
        self.passes = passes

    def _has_spyre_device(self, target: torch.fx.graph.Graph) -> bool:
        return _graph_has_spyre_device(target)

    def __call__(self, graph: torch.fx.graph.Graph) -> None:
        if not self._has_spyre_device(graph):
            return
        pipeline = type(self).__name__
        # len(graph.nodes) walks the node list, so only count when recording, and
        # count outside the region being described so the walk is not attributed
        # to it. A profiler trace takes what a region starts with (pass names and
        # input_nodes become span args); what it ends with is kept only by the
        # JSON record, so the output counts are only taken for that.
        recording = timing_recorder.is_enabled()
        counting = recording or timing_recorder.is_trace_enabled()
        # FX-graph passes are already observed by upstream Inductor's
        # GraphTransformObserver (populates node.meta["from_node"]); no Spyre
        # observer is wrapped here.
        #
        # Counter deltas are attached like the node counts are, and nest the way
        # inclusive_ns does: a pipeline's counts include its passes'.
        pipeline_counts = COUNTERS.snapshot()
        with timing_recorder.stage(
            f"pipeline:{pipeline}",
            passes=len(self.passes),
            input_nodes=len(graph.nodes) if counting else 0,
        ) as pipeline_event:
            for p in self.passes:
                name = _get_pass_name(p) if counting else ""
                pass_counts = COUNTERS.snapshot()
                with timing_recorder.stage(
                    f"pass:{pipeline}:{name}",
                    input_nodes=len(graph.nodes) if counting else 0,
                ) as event:
                    p(graph)
                if recording:
                    event.meta["output_nodes"] = len(graph.nodes)
                    event.meta.update(COUNTERS.since(pass_counts))
        if recording:
            pipeline_event.meta["output_nodes"] = len(graph.nodes)
            pipeline_event.meta.update(COUNTERS.since(pipeline_counts))

    def uuid(self) -> Any | None:
        return _uuid(self.passes)


class _SpyreNodePassPipeline(CustomSchedulerPass):
    """Pipeline over a list of scheduler nodes; each pass returns the new list."""

    def __init__(self, passes: list[Callable]):
        self.passes = passes

    def _has_spyre_device(self, target: list[BaseSchedulerNode]) -> bool:
        return _nodes_have_spyre_device(target)

    def __call__(self, target: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        if not self._has_spyre_device(target):
            return target
        # This pipeline is a per-compile entry point for the observed passes,
        # so clear the dedup here so each compile warns afresh.
        reset_provenance_warnings()
        pipeline = type(self).__name__
        pipeline_counts = COUNTERS.snapshot()
        with timing_recorder.stage(
            f"pipeline:{pipeline}", passes=len(self.passes), input_nodes=len(target)
        ) as pipeline_event:
            for pass_fn in self.passes:
                name = _get_pass_name(pass_fn)
                observer = SpyreGraphTransformObserver(target, name, kind="node")
                with observer:
                    pass_counts = COUNTERS.snapshot()
                    with timing_recorder.stage(
                        f"pass:{pipeline}:{name}", input_nodes=len(target)
                    ) as event:
                        target = pass_fn(target)
                    event.meta["output_nodes"] = len(target)
                    event.meta.update(COUNTERS.since(pass_counts))
                    # Reconcile the returned list while recursively inspecting
                    # the underlying buffers through scheduler get_nodes().
                    observer.target = target
        pipeline_event.meta["output_nodes"] = len(target)
        pipeline_event.meta.update(COUNTERS.since(pipeline_counts))
        return target

    def uuid(self) -> Any | None:
        return _uuid(self.passes)


class CustomPreGradPasses(_SpyreGraphPassPipeline):
    """
    This inductor extension point enables Spyre-specific passes to run on the
    pre-grad FX graph.
    """

    def __init__(self):
        super().__init__([])


class CustomPrePasses(_SpyreGraphPassPipeline):
    """
    This inductor extension point enables Spyre-specific passes to run on the
    post-grad FX graph early in the sequence defined in `post_grad.post_grad_passes`.
    """

    def __init__(self):
        super().__init__([materialize_hinted_views, collect_spyre_hints])


class CustomPostPasses(_SpyreGraphPassPipeline):
    """
    This inductor extension point enables Spyre-specific passes to run on the
    post-grad FX graph late in the sequence defined in `post_grad.post_grad_passes`.
    """

    def __init__(self):
        super().__init__(
            [
                # Undo the post-grad re-fusion of add(input, mm(a, b)) back into
                # aten.addmm, so the resulting mul.Scalar alpha/beta nodes (whose
                # constants are materialized later by the LoopLevel IR multi-ops
                # pass) and the mm flow through the Spyre lowerings instead of
                # falling back to extern_kernels.addmm.
                decompose_addmm,
                # x[..., k::s] on the stick dim has no device coordinate; gather it.
                strided_stick_slice_to_index_select,
                mm_to_bmm_pass.apply,
                bmm_unflatten_pass.apply,
                # Last, so it also clears marks that an earlier post-grad pass
                # copied onto a node it created.
                drop_precision_cast_barriers,
            ]
        )


class CustomPreFusionPasses(_SpyreNodePassPipeline):
    """
    This inductor extension point enables Spyre-specific passes to run over
    the graph of LoopLevelIR nodes immediately before Inductor's fusion pass runs.

    The list of nodes is guarenteed by the caller to be in topological order.
    The returned list of nodes must also be in topological order.
    """

    # A counted loop reaches the scheduler already as one LoopSchedulerNode (a
    # CountedLoopSchedulerNode), which SuperDSCScheduling.can_fuse_vertical/horizontal
    # refuse to fuse, so loops survive Inductor's fusion intact.
    def __init__(self):
        super().__init__([propagate_mutation_layouts])


class CustomPostFusionPasses(_SpyreNodePassPipeline):
    """
    This inductor extension point enables Spyre-specific passes to run over
    the graph of LoopLevelIR nodes immediately after Inductor's fusion pass runs.

    The list of nodes is guarenteed by the caller to be in topological order.
    The returned list of nodes must also be in topological order.
    """

    def __init__(self):
        # Fusion fixes the final loop coordinates. Every bundle's kernel is
        # then prepared once, with the real finalization, while HBM fallback
        # is still available. HBM planning claims anything preparation demotes;
        # emission binds only what pooling decided.
        super().__init__(
            [
                sink_collective_waits,
                spyre_fuse_nodes,
                prepare_spyre_kernels,
                hbm_pool_planning,
            ]
        )


# Several pre-scheduling steps are config-gated or need arguments beyond the
# graph (coarse-tile groups, k-fast ops, a scratchpad allocator). They are
# wrapped below as uniform Callable[[GraphLowering], None] so the pipeline can
# run every step with a single ``pass_(graph)`` call. Each wrapper is tagged
# with @_runs(...) so uuid() still keys the Inductor cache on the source files
# of the real passes it invokes, not just this module.


def _runs(*passes: Callable) -> Callable[[Callable], Callable]:
    """Tag a wrapper with the underlying passes it invokes (for uuid keying)."""

    def annotate(wrapper: Callable) -> Callable:
        setattr(wrapper, "_pass_sources", passes)
        return wrapper

    return annotate


@_runs(
    span_overflow_groups,
    validate_coarse_tile_groups,
    tile_groups,
    apply_planner_tilings,
)
def _maybe_coarse_tile_span_overflow(graph: GraphLowering) -> None:
    """Span-overflow coarse tiling only.  Runs POST-stickification.

    Requires FixedTiledLayout (device_layout) on all ops.
    Loops built from for_each_tile (splice_while_loops) are intentionally
    absent: they have already run pre-stickification.

    Uses tile_groups: layout propagation has already
    committed every op's device layout by this point, so a read-copy here
    would only produce an HBM-to-HBM copy with no layout-reconciliation
    benefit.

    With span-overflow hints off (the default) only ops taking part in an
    indirect access are planned; see ``span_overflow_groups``.  That is why the
    hints flag is not checked here: ``solve_decides_span_overflow_tiling``
    already returns False while it is set, so this pass keeps those ops.

    Under CP-SAT (``solve_decides_span_overflow_tiling``) the pass does nothing:
    ``scratchpad_planning`` runs the planner instead, before the solve, so that
    the solve picks the tilings.
    """
    if solve_decides_span_overflow_tiling(graph):
        return
    groups, dim_hint_assignments = span_overflow_groups(graph)
    apply_planner_tilings(graph, groups, dim_hint_assignments)


@_runs(cost_model_matmul_division, work_distribution)
def _distribute_work(graph: GraphLowering) -> None:
    if solve_decides_work_division():
        # The co-optimizing LX solve re-chooses every split it can enumerate, so
        # a split committed here would be overwritten. The allocator divides the
        # ops it pins, and whatever the solve leaves, on demand.
        defer_work_division(graph)
        return
    # cost_model_matmul_division claims a subset of ops; work_distribution skips
    # those so every op is divided by exactly one of the two passes.
    preassigned_ops = cost_model_matmul_division(graph)
    work_distribution(graph, preassigned_ops)


@_runs(anchor_lx_relayout_ownership, scratchpad_planning)
def _maybe_scratchpad_planning(graph: GraphLowering) -> None:
    if not config.lx_planning:
        return
    # The allocator (and its layout solver) is selected from config by
    # scratchpad_planning -> select_allocator; no allocator wiring here.
    plans = anchor_lx_relayout_ownership(graph)
    scratchpad_planning(graph, lx_relayout_plans=plans)


def _log_after_pass(graph: GraphLowering, pass_name: str) -> None:
    """The per-pass IR dump (``SPYRE_LOG_PASSES``), of the real nested list.

    Called once the pass has returned and ``graph.operations`` is the real list
    again, so a ``LoopNode`` prints its body indented under it.
    """
    if logger.isEnabledFor(logging.DEBUG) and _should_log_pass(pass_name):
        logger.debug("AFTER %s\n%s", pass_name, format_operations(graph.operations))


def _buffer_count_snapshot(graph: GraphLowering) -> int | None:
    """Snapshot for INV-2 (buffer-list immutability), or None to skip it.

    None when the invariant check is off or the graph is not a GraphLowering
    (unit tests drive the pass loop with synthetic graphs); validate_graph
    treats None as "do not check INV-2" and guards non-GraphLowering itself.
    """
    if config.validate_graph_invariants and isinstance(graph, GraphLowering):
        return len(graph.buffers)
    return None


@contextlib.contextmanager
def _flat_operations(graph: GraphLowering, pass_name: str) -> Iterator[None]:
    """For one pre-scheduling pass: if the graph holds LoopNodes, show the pass
    (and the observer, timing and logging around it) a flat view of them.

    While the pass runs, ``graph.operations`` is a ``loop_node.OpsView`` over
    the real nested list: it iterates the leaf ops in program order and refuses
    edits (a pass edits with the ``loop_node`` helpers, which find the owning
    list). The real list is put back afterwards. A pass that rebinds ``graph.operations``
    to a new list would silently drop the nodes, so that raises.
    """
    real = graph.operations
    if not has_loop_nodes(real):
        # No view to install; mark the list so flat_view need not rescan it.
        with known_loop_free(real):
            yield
        return
    view = OpsView(real)
    graph.operations = view
    try:
        yield
    finally:
        rebound = graph.operations
        graph.operations = real
    if rebound is not view:
        raise RuntimeError(
            f"pre-scheduling pass {pass_name} rebound graph.operations while "
            "LoopNodes were present; edit it in place"
        )


def _hand_off_loop_nodes(graph: GraphLowering) -> None:
    """Decide what the readers after the pass loop and the Scheduler see.

    On a release the scheduler patch supports (``loop_scheduler.py``), the
    real nested list: each ``LoopNode`` reaches ``Scheduler.__init__`` and
    becomes ONE ``LoopSchedulerNode``. The readers in between (the cost
    model, the dump, the work-division finalizer, the INFO logging) descend
    into the nodes.

    On any other release a graph that holds a ``LoopNode`` is refused here,
    with ``Unsupported`` naming the release: flattening it would compile the
    loop without saying that the release is unsupported (decided policy: fail
    loudly outside the supported set). A graph with no loop is unaffected on
    every release.
    """
    if not has_loop_nodes(graph.operations):
        return
    if not loop_scheduler.loop_scheduler_supported():
        expand(graph)
        raise loop_scheduler.refuse_release()


class CustomPreSchedulingPasses:
    """
    Spyre-specific passes that run on the GraphLowering immediately before the
    Scheduler is constructed (via the _update_scheduler monkey-patch).

    Operations (``graph.operations``) are in topological order (guaranteed by
    GraphLowering). Each pass takes the GraphLowering so it can read and mutate
    ``graph.operations`` directly.

    :meth:`get_passes` is the single ordered pipeline: plain passes appear
    directly, while config-gated or parameterized steps are wrapped (see the
    ``_maybe_*`` / ``_distribute_work`` helpers above) so every entry is a
    uniform ``Callable[[GraphLowering], None]``. :meth:`__call__` just runs them
    in order, and the inherited :meth:`uuid` keys the cache on their sources.
    """

    @property
    def last_cost_report(self) -> CostReport | None:
        """Predicted runtime for the graph THIS THREAD most recently compiled.

        None when the cost model is disabled, which is the default. A property
        rather than an attribute because Inductor reuses one pipeline instance
        across compiles: storing the report on ``self`` would let a concurrent
        compile overwrite another's. The read goes to per-thread storage in
        ``cost_model_pass`` instead. Being on the class also means it resolves on
        an instance built without ``__init__`` -- test_log_passes.py does that.
        """
        return cost_model_pass_module.LAST_REPORT

    def __init__(self):
        self.passes = [
            #
            # Read each graph input's reserved_dims (min, max, granularity)
            # into this compile's ShapeEnv. Runs first so that every pass that
            # reads size bounds sees the declared range.
            apply_reserved_dims_contract,
            #
            # Split any fused multi-op body (e.g. lower_trunc's floor(abs(x)))
            # inside each for_each_tile WhileLoop's own body_subgraph.graph
            # while that body's FX graph is still intact. Must run before
            # splice_while_loops, below -- see that function's own docstring.
            split_multi_ops_in_while_loop_bodies,
            #
            # Convert for_each_tile WhileLoops bodies into inlined IR with loop_infos
            splice_while_loops,
            deadcode_elimination,
            #
            # Fold a loop dim that both reads a gather index and addresses the
            # gathered tensor into the index (#4840). Runs before named dims and
            # stickification so its new arange/add ops are handled like any
            # user-written op.
            fold_shared_indirect_dims,
            #
            # Named-dimension propagation (pre-stickification)
            # Resolves spyre_hint(work_div=...) names onto loop variables from
            # the host-side FixedLayout (size/stride) and loop variable ranges.
            # Coarse tiling itself (splice_while_loops, above) also runs before
            # stickification, so _divide_ranges does not call
            # _resize_device_layout: stickification computes the correct
            # SpyreTensorLayout from the already-divided ranges.  This also
            # dissolves the insert_restickify→tiling cross-phase contract
            # (issue #3135).
            propagate_named_dims,
            validate_named_dims,
            assign_dim_hints,
            #
            # Matmul K padding (pre-stickification)
            # Pads y's K to a stick boundary while every buffer still has a
            # plain host FixedLayout.  The padded buffer then flows through
            # stickification like a user-written F.pad: propagate_spyre_tensor_layouts
            # picks its layout and finalize_layouts plans any restickify it needs
            # (e.g. a transposed nn.Linear weight, issue #4208).  Running after
            # insert_restickify would have to pad a restickify output, whose
            # device layout and index expressions cannot be reconciled with a
            # grown host extent.
            insert_bmm_padding,
            #
            # Tensor Layout (Stickification)
            split_multi_ops,
            # Loop carries: splice_while_loops declares each accumulator carry
            # (a LoopCarryRecord) and leaves its update pure; this makes the
            # update an in-place write of the carry's storage. It runs here,
            # just before propagation, because every pass that treats a
            # mutation carry differently runs from propagation on (layout
            # choice, restickify, work division, LX/HBM planning), and they
            # then see exactly the in-place form the splice used to make.
            # Moving it later costs LX footprint: propagation would choose the
            # update's layout freely instead of tying it to the storage.
            #
            # The passes that run between the splice and this one see a carry
            # update with a plain FixedLayout and no mutation form. Audited by
            # reading each for a branch on the layout class or the carry
            # record: deadcode_elimination (reads the record and keeps a
            # declared update live), the three contraction gates in
            # for_each_tile_lowering (guarded, see _is_declared_carry_update),
            # propagate_named_dims / validate_named_dims / assign_dim_hints
            # (no reference to either), insert_bmm_padding (padding.py: only
            # its own fill/copy ops), and split_multi_ops (accepts FixedLayout
            # and MutationLayoutSHOULDREMOVE alike). Not audited by a test
            # that exercises every one with a carry: add a pass here only
            # after checking it the same way.
            apply_loop_carries,
            propagate_spyre_tensor_layouts,
            validate_ops,
            optimize_restickify_locations,
            reorder_nonstick_dims,
            finalize_layouts,
            # insert_restickify's advance-transfer logic (see its own
            # docstring) branches on whether old_name is already in a loop
            # (`is_looped`), to decide whether the per-trip advance belongs
            # on the restickify stage or stays on the consumer.
            # splice_while_loops runs first in this list and the pass loop
            # builds its loops' nodes once it returns, so by the time
            # insert_restickify runs, every tiled stage is in its loop. If
            # this pass ever moved ahead of splice_while_loops, that check
            # would silently take the "not yet tiled" branch and leave a
            # stage that is actually tiled out of its loop -- a wrong
            # answer, not a crash.
            insert_restickify,
            # Insert shuffle nodes to apply or restore element arrangement.
            insert_ea_shuffle,
            validate_no_restickify_on_mutation_targets,
            enforce_indirect_access_layout,
            reorder_nonstick_dims_mutation,
            insert_post_mutation_restickify,
            insert_restickify_padding,
            insert_staggered_ea_padding,
            #
            dedup_and_promote_constants,
            #
            # Working Set Reduction (device-layout-aware, post-stickification)
            # These passes require FixedTiledLayout.device_layout (device_size,
            # stride_map, elems_per_stick) for physical span arithmetic. Under
            # CP-SAT the planner runs in LX planning instead (see the pass).
            _maybe_coarse_tile_span_overflow,
            #
            # Core Division
            # The shard plan pins the split of ops on sharded operands first.
            # Invariant: this must run before any pass that could insert a
            # consumer of a sharded buffer (its rejection loops only see the
            # graph as of this point); compute_ops' all-sharded check is the
            # second net. LX planning tiles only span-overflow groups that touch
            # no sharded storage (span_overflow_tilings), so it adds no such
            # consumer. Every division computes the op's span floors itself.
            plan_sharded_hbm,
            _distribute_work,
            #
            # The graph outputs' layouts are final here. A forked precompile child
            # reports them to its parent before the planning below (parallel_precompile).
            report_output_layouts,
            # LX Planning
            _maybe_scratchpad_planning,
            # Preserve copies through physical planning, then remove only
            # those whose direct-read form is proven equivalent.
            elide_proven_read_copies,
        ]

    def __call__(self, graph: GraphLowering) -> None:
        if not _operations_have_spyre_device(graph.operations):
            return

        # This pipeline is a per-compile entry point for the observed passes,
        # so clear the dedup here so each compile warns afresh.
        reset_provenance_warnings()
        # Same "each compile starts from a clean slate" reason:
        # splice_while_loops (this pipeline's first pass, below) populates
        # for_each_tile_lowering._MARKER_MAPS, keyed by id(graph.operations).
        # CPython can reuse a freed list's id across compiles, so a stale
        # entry left behind by an earlier compile risks colliding with (and
        # being silently mistaken for) this compile's own -- see
        # clear_marker_maps()'s own docstring.
        clear_marker_maps()

        pipeline = type(self).__name__
        pipeline_counts = COUNTERS.snapshot()
        with timing_recorder.stage(
            f"pipeline:{pipeline}",
            passes=len(self.passes),
            input_operations=len(graph.operations),
        ) as pipeline_event:
            # Formatting the whole IR is not free on a real graph, so it gets its
            # own region rather than disappearing into the pipeline's self time.
            if logger.isEnabledFor(logging.INFO):
                with timing_recorder.stage(f"stage:{pipeline}:log_before"):
                    logger.info(
                        "BEFORE PRE-SCHEDULING\n%s", format_operations(graph.operations)
                    )

            with timing_recorder.stage(f"stage:{pipeline}:pass_loop"):
                try:
                    self._run_pass_loop(graph)
                except BaseException:
                    # An error in a pass must not leave nodes behind for an
                    # error handler (or a fallback) to trip over.
                    expand(graph)
                    raise
                _hand_off_loop_nodes(graph)

            # Always on, once: a pass that breaks the order is caught here even
            # with the per-pass check (config.validate_every_pass) off. Its own
            # region, so the pass loop's time is the passes' alone. all_ops
            # descends into any LoopNode the hand-off kept.
            with timing_recorder.stage(f"stage:{pipeline}:validate"):
                try:
                    check_final_operation_order(all_ops(graph.operations), pipeline)
                except BaseException:
                    expand(graph)
                    raise

            # The invariant validator's one deep run. The structural checks ran
            # after every pass in the loop; the read-set checks (INV-5/8) run
            # only here, once, unless config.validate_every_pass opts them in
            # per pass. Same shape as the order check above: its own region,
            # and a violation that names no pass says how to find one.
            if config.validate_graph_invariants:
                with timing_recorder.stage(f"stage:{pipeline}:validate_graph"):
                    try:
                        validate_graph(
                            graph,
                            pass_name=pipeline,
                            deep=True,
                            hint=(
                                "A pass left the GraphLowering inconsistent. To "
                                "find which, rerun with SPYRE_VALIDATE_EVERY_PASS=1 "
                                "(or torch_spyre._inductor.config.validate_every_pass "
                                "= True), which validates deeply after every pass "
                                "and names the one that broke it."
                            ),
                        )
                    except BaseException:
                        expand(graph)
                        raise

            if logger.isEnabledFor(logging.INFO):
                with timing_recorder.stage(f"stage:{pipeline}:log_after"):
                    logger.info(
                        "AFTER PRE-SCHEDULING\n%s", format_operations(graph.operations)
                    )

            # Predicted runtime for this graph, or None when config.cost_model is off.
            # Kept OUTSIDE self.passes on purpose: it only reads the IR, so it is not a
            # graph transform and does not belong in the pass list. Its file is in the
            # cache key anyway -- _uuid hashes the whole torch_spyre package
            # (torch_spyre_key), and over-invalidating after an edit is the accepted
            # trade-off, the one upstream's torch_key() makes too. The pass stores the
            # report per-thread, readable as `last_cost_report`, so another pass or an
            # external tool can compare two plans by total_us without compiling or
            # running it.
            #
            # BEFORE the per-op dump on purpose: the report is the answer -- one number
            # and a per-kernel breakdown -- while the dump is the evidence behind it,
            # hundreds of lines on a real graph. Printing the evidence first buries the
            # answer.
            with timing_recorder.stage(f"stage:{pipeline}:cost_model"):
                cost_model_pass(graph)
            with timing_recorder.stage(f"stage:{pipeline}:cost_dump"):
                dump_cost_model(graph.operations)
            # Keep rich symbol-keyed ownership through every pre-Scheduler reader;
            # legacy coefficient transport exists only for Scheduler/codegen.
            with timing_recorder.stage(f"stage:{pipeline}:finalize_work_division"):
                finalize_work_division_for_scheduler(graph)

        # Leaf ops, as the per-pass counts are: the list may now hold LoopNodes.
        pipeline_event.meta["output_operations"] = _count_ops(all_ops(graph.operations))
        pipeline_event.meta.update(COUNTERS.since(pipeline_counts))

    def _run_pass_loop(self, graph: GraphLowering) -> None:
        """Run the pass list. Split out so it gets its own timed region."""
        pipeline = type(self).__name__
        prev_buf_count = _buffer_count_snapshot(graph)
        for pass_fn in self.passes:
            pass_name = _get_pass_name(pass_fn)
            with _flat_operations(graph, pass_name):
                self._run_one_pass(graph, pipeline, pass_fn, pass_name)
            # Loops a pass lowered (span-overflow tiling) become nodes here, once
            # the view is back and the pass has stopped iterating the list.
            build_pending_loop_nodes(graph)
            # The nested list, so a loop's body prints indented under its node.
            # Before the checker, so a violation still comes with the dump.
            _log_after_pass(graph, pass_name)
            # After the view is put back: the checker reads the real tree, and a
            # violation then names the pass that left it.
            check_loops(graph, where=pass_name)

            # Structural checks only, by default: the read-set checks (INV-5/8)
            # re-extract every operation's dependencies, so per pass they run
            # only under the same opt-in as check_operation_order below. In
            # their own region, so the pass's time is the pass's alone.
            if config.validate_graph_invariants:
                with timing_recorder.stage(f"validate_graph:{pipeline}:{pass_name}"):
                    validate_graph(
                        graph,
                        pass_name=pass_name,
                        prev_buffer_count=prev_buf_count,
                        deep=config.validate_every_pass,
                    )
            prev_buf_count = _buffer_count_snapshot(graph)

    def _run_one_pass(
        self,
        graph: GraphLowering,
        pipeline: str,
        pass_fn: Callable,
        pass_name: str,
    ) -> None:
        # `graph` is the same object throughout -- passes mutate
        # `graph.operations` in place -- so before/after reconciliation
        # is exact here.
        with SpyreGraphTransformObserver(graph, pass_name, kind="graphlowering"):
            pass_counts = COUNTERS.snapshot()
            with timing_recorder.stage(
                f"pass:{pipeline}:{pass_name}",
                input_operations=len(graph.operations),
            ) as event:
                t0 = time.perf_counter()
                pass_fn(graph)
                elapsed_ms = (time.perf_counter() - t0) * 1000
            # Counted after the region closes, so counting is never charged
            # to the work it describes.
            event.meta["output_operations"] = _count_ops(all_ops(graph.operations))
            event.meta.update(COUNTERS.since(pass_counts))

        # Opt-in, to name the pass that broke the order once the check after the
        # last pass has said that one did, or that left an op holding a buffer
        # it replaced. Outside the pass's region and its
        # counter deltas, so neither is charged for the check.
        if config.validate_every_pass:
            with timing_recorder.stage(f"validate:{pipeline}:{pass_name}"):
                check_operation_order(all_ops(graph.operations), pass_name)
                check_buffer_references(graph, pass_name)

        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "elapsed %5dms  %s",
                elapsed_ms,
                pass_name,
            )

    def uuid(self) -> Any | None:
        return _uuid(self.passes)


def _output_names(op: Operation) -> list[str]:
    names = [op.get_name()]
    try:
        names.extend(buf.get_name() for buf in op.get_outputs())
    except NotImplementedError:
        pass
    return names


def _read_names(op: Operation) -> set[str]:
    """Names of the buffers ``op`` reads.

    Uses ``get_read_writes()``, which the Scheduler builds its dependencies
    from and which nothing caches on the node. ``get_read_names()`` caches the
    traced body (``inner_fn_opcount``), which could leave a stale answer for a
    later reader once a pass rewrites the body, and ``get_reads()`` raises
    ``NotImplementedError`` on a ``Reduction`` body.

    An operation whose ``get_read_writes()`` raises ``NotImplementedError``
    (some extern kernels) falls back to ``get_read_names()``, the cached path
    above, so for those operations a pass that changes their inputs could
    leave a stale answer. Only extern kernels that do not describe their reads
    take this path.
    """
    try:
        names = {dep.name for dep in op.get_read_writes().reads}
    except NotImplementedError:
        # An operation that does not describe its reads (some extern kernels).
        names = set(op.get_read_names())
    # A MultiOutput reads its parent; say so even if get_read_writes() stops
    # reporting it, since the order of the two is what codegen relies on.
    if isinstance(op, MultiOutput):
        names.update(inp.get_name() for inp in op.inputs if hasattr(inp, "get_name"))
    return names


def _order_violation(operations: Iterable[Operation]) -> Optional[str]:
    """Describe the first read of a buffer produced later, or None if none.

    Each operation must come after the producer of every buffer it reads. A name
    that no operation in the list produces (a graph input, a constant, a buffer
    of an enclosing graph) is outside the check. A read of an operation's own
    output is allowed: a mutation reads the buffer it updates in place.

    The read sets are extracted afresh (see :func:`_read_names`), which is not
    the work the pass counters describe, so counting is paused meanwhile:
    otherwise the check would be charged to the enclosing pass or pipeline and
    move the bounds in ``test_frontend_work_bounds.py``.
    """
    with pass_counters.paused():
        ops = list(operations)
        producer: dict[str, int] = {}
        for i, op in enumerate(ops):
            for name in _output_names(op):
                producer.setdefault(name, i)

        for i, op in enumerate(ops):
            for name in sorted(_read_names(op)):
                j = producer.get(name)
                if j is not None and j > i:
                    return (
                        f"operation {op.get_name()} ({type(op).__name__}) at "
                        f"position {i} reads {name}, which {ops[j].get_name()} "
                        f"({type(ops[j]).__name__}) produces later, at position {j}"
                    )
    return None


def check_operation_order(operations: Iterable[Operation], pass_name: str) -> None:
    """Raise :class:`InvalidGraphError` unless ``operations`` is topologically
    ordered after the pass ``pass_name``.

    Runs after every pre-scheduling pass when ``config.validate_every_pass`` is
    on. See :func:`_order_violation` for what is checked.

    Args:
        operations: The flat list of leaf operations, in program order.
        pass_name: The pass that just ran, named in the error.
    """
    violation = _order_violation(operations)
    if violation is not None:
        raise InvalidGraphError(f"after pre-scheduling pass {pass_name}: {violation}")


def check_final_operation_order(operations: Iterable[Operation], pipeline: str) -> None:
    """Raise :class:`InvalidGraphError` unless ``operations`` is topologically
    ordered at the end of the pipeline ``pipeline``.

    Always runs, once per compile. It cannot say which pass broke the order, so
    the error tells the developer how to find out.

    Args:
        operations: The flat list of leaf operations, in program order.
        pipeline: The pipeline that just ran, named in the error.
    """
    violation = _order_violation(operations)
    if violation is not None:
        raise InvalidGraphError(
            f"after the {pipeline} pre-scheduling passes: {violation}. A pass "
            "left graph.operations out of topological order. To find which, "
            "rerun with SPYRE_VALIDATE_EVERY_PASS=1 (or "
            "torch_spyre._inductor.config.validate_every_pass = True), which "
            "checks the order after every pass and names the one that broke it."
        )


def _buffer_under(node: object) -> ir.Buffer | None:
    """The buffer under ``node``'s ``TensorBox``/``StorageBox``/view wrappers."""
    while isinstance(node, ir.IRNode) and not isinstance(node, ir.Buffer):
        node = getattr(node, "data", None)
    return node if isinstance(node, ir.Buffer) else None


def stale_buffer_references(graph: GraphLowering) -> list[str]:
    """One line per extern kernel input, mutation target or ``WhileLoop``
    carry that is a buffer the graph has since replaced under the same name:
    the references ``pass_utils._repoint_direct_references`` repoints.

    A pass that rebuilds a buffer as a new object must repoint every op that
    holds the old one; an op it misses keeps the old object, whose layout no
    later pass updates (spyre-inference#1942). Graph inputs and constants are
    not in ``name_to_buffer`` and are not checked.
    """
    current = graph.name_to_buffer
    problems: list[str] = []

    def label(op: Operation) -> str:
        for get in ("get_name", "get_operation_name"):
            try:
                return f"{getattr(op, get)()} ({type(op).__name__})"
            except Exception:  # noqa: BLE001 - an unnamed op is still reported
                continue
        return type(op).__name__

    def check(op: Operation, role: str, node: object, seen: set[int]) -> None:
        buf = _buffer_under(node)
        if buf is None or id(buf) in seen:
            return
        name = buf.get_name()
        if name in current and current[name] is not buf:
            seen.add(id(buf))
            problems.append(f"{label(op)} {role} is an old copy of {name}")

    for op in all_ops(graph.operations):
        # Each stale object once per op: a WhileLoop's ``inputs`` repeats its
        # carries, so the carries go first and name the role.
        seen: set[int] = set()
        if isinstance(op, ir.WhileLoop):
            for attr in ("carried_inputs", "additional_inputs"):
                for inp in getattr(op, attr, None) or ():
                    check(op, attr, inp, seen)
        if isinstance(op, ir.InputsKernel):
            for inp in op.inputs or ():
                # An entry may itself be a list of inputs.
                for item in inp if isinstance(inp, (list, tuple)) else (inp,):
                    check(op, "input", item, seen)
        layout = getattr(op, "layout", None)
        if isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            check(op, "mutation target", layout.target, seen)
    return problems


def check_buffer_references(graph: GraphLowering, pass_name: str) -> None:
    """Raise :class:`InvalidGraphError` if an op holds a buffer the graph has
    replaced after the pass ``pass_name``.

    Runs after every pre-scheduling pass when ``config.validate_every_pass`` is
    on, next to :func:`check_operation_order`.
    """
    problems = stale_buffer_references(graph)
    if problems:
        raise InvalidGraphError(
            f"after pre-scheduling pass {pass_name}: an op holds a buffer the "
            "graph has replaced:\n  " + "\n  ".join(problems)
        )
