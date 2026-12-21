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
import math
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Callable, cast, NamedTuple, Optional

import sympy
from torch._inductor.ir import (
    TensorBox,
    Buffer,
    ComputedBuffer,
    ExternKernel,
    FallbackKernel,
    MutationLayoutSHOULDREMOVE,
    Operation,
    Pointwise,
    Reduction,
    ReinterpretView,
    Scan,
    Scatter,
    _CollectiveKernel,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    PerCoreView,
    commit_iteration_space_ownership,
    concretize_expr,
    indirect_info_from_op,
    iteration_space_from_op,
    op_read_writes,
    origin_in_graph,
    _per_core_view_on_buf,
    _is_matmul_op,
    is_topk,
    op_short_name,
)
from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor.views import stick_dims_from_size
from torch_spyre._inductor.core_mapping import CompletedReduction
from torch_spyre._inductor.work_division import (
    OpSplitSpace,
    ResidencyEdge,
    build_op_split_space,
    build_residency_edge,
    deferred_work_division,
    divide_deferred_op,
    divide_deferred_ops,
    enumerate_work_division_candidates,
    has_resolved_work_div_hint,
    span_floors,
    work_division_context_for_op,
    work_division_splits_are_legal,
    _core_division,
    _completed_reduction_for_div,
    _reduction_syms,
    _view_for_div,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.work_division_constraints import (
    JOINT_TILING_AND_DIVISION_ATTR,
)
from torch_spyre._inductor.scratchpad.plan_solver import (
    ceil_div,
    cost_expr_record,
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
    CoreDivisionLayoutSolver,
    LifetimeBoundBuffer,
    MemoryPlanSolver,
    SolveError,
    TileSpec,
    BufferType,
    RelayoutCopyBuffer,
    TileAxis,
    build_relayout_copy,
    relayout_copy_name,
)
from torch_spyre._inductor.scratchpad.residency_rules import buffer_residency_reason
from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
    BestFitLayoutSolver,
    FirstFitLayoutSolver,
)
from torch_spyre._inductor.scratchpad.simulated_annealing import (
    SimulatedAnnealingLayoutSolver,
)
from torch_spyre._inductor.scratchpad.sa_cooptimizer import SaCoOptimizingSolver
from torch_spyre._inductor.scratchpad.utils import (
    storage_has_single_writer,
    round_up_to_alignment,
    clone_at_graph_boundaries,
    mem_usage_by_buf,
    liveness,
    served_reads_by_buffer,
    get_buffer_users,
    ops_in_offset_mutation_component,
    dep_has_constant_offset,
    get_op_pointwise_inputs,
    buffer_not_read_in_full,
    flat_served_reads,
    partial_lx_read_names,
    is_empty_tiled_layout,
    get_ncores_for_buffers,
    _is_tiled_advancing,
    _is_read_advancing_anywhere,
    _get_buffer_user_deps,
    _would_produce_lx_back_gap,
    OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE,
    loop_entry,
    buffer_lifetimes,
)
from torch_spyre._inductor.scratchpad.graph_editor import (
    GraphEditor,
    input_clone_view_failure,
    preview_input_clone,
    unwrapped_buffer_name,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    MAX_SEARCH_TILE_DEPTH,
    SpanOverflowTilings,
    apply_chosen_tilings,
    apply_planner_tilings,
    planned_splits,
    span_overflow_tilings,
)
from torch_spyre._inductor.ir import FixedTiledLayout, SpyreEmptyFallback
from torch_spyre._inductor.constants import (
    BATCH_MATMUL_FP8_OP,
    DEVICE_NAME,
    KEEP_BY_INDEX_OP,
    MASK_BY_INDEX_OP,
    POOL_OPS,
)

from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.logging_utils import get_inductor_logger, warn_once
from torch_spyre._inductor.loop_facts import (
    enclosing_loops,
    is_looped,
)
from torch_spyre._inductor.loop_node import (
    LoopCarryRecord,
    all_ops,
    flat_view,
    is_loop_carry_storage as _is_loop_carry_storage,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord
from torch_spyre._inductor.padding import is_restickify_op
from torch_spyre._inductor.scratchpad.lx_relayout import (
    _unsupported_relayout_transition_reason,
    collect_lx_relayout_plans,
    materialized_lx_relayouts,
    check_completed_reduction_plans,
    FiredRelayoutGroup,
    core_domain_rejection,
    completed_reduction_pair_price,
    grouped_gather_rejection,
    LXRelayoutPlan,
    materialize_lx_relayouts,
    partition_footprint,
    RelayoutCandidate,
    RelayoutPrice,
    solver_relayout_edge_context,
    solver_relayout_pair_price,
    prefix_lx_contraction_axis,
    prefix_lx_gather_source,
    local_lx_subrange_source,
    local_lx_read_geometry,
    local_lx_subrange_geometry,
    local_lx_subrange_certificate,
    work_division_from_view,
)
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.op_spec import TensorWorkDivision
from torch_spyre._inductor.wsr.coarse_tile import _uneven_output_dim
from torch_spyre._inductor.wsr.loop_tiling_common import is_uneven_tiling
from torch_spyre._inductor.wsr.tile_prediction import predict_frame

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
    # The loop-invariant re-read: ``read_bytes`` charges a tiled matmul's invariant
    # operand once per iteration through its ``loop_factor``. With the separate
    # re-read term off, ``predict_ops`` keeps those repeats in the base read ``R``
    # at the peak rate (see ``cost_model._loop_reread_base_bytes``) instead of
    # pricing them with the fitted ``loop_reread_scale`` term.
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
_LX_PHYSICAL_CAPACITY_BYTES = 2 << 20
_LX_PROGRAM_DEBUG_RESERVATION_BYTES = 64 << 10
_LX_TRACKER_CAPACITY_BYTES = (
    _LX_PHYSICAL_CAPACITY_BYTES - _LX_PROGRAM_DEBUG_RESERVATION_BYTES
)
_LX_ALLOCATION_GRANULARITY_BYTES = 128


def _with_widening(
    uses: Sequence[int], start: Optional[int], end: Optional[int]
) -> tuple[int, int]:
    """The lifetime ``(start, exclusive end)`` of a buffer with ``uses``, widened
    to ``start`` and ``end`` where they lie outside the uses' span; ``None`` is
    no widening.  ``uses`` must be non-empty: a buffer without uses has no span
    to widen.  The inverse of :func:`_widening`."""
    assert uses, "a lifetime needs at least one use"
    lo, hi = uses[0], uses[-1] + 1
    return (
        lo if start is None else min(lo, start),
        hi if end is None else max(hi, end),
    )


def _widening(buffer: LifetimeBoundBuffer) -> tuple[Optional[int], Optional[int]]:
    """How far ``buffer.lifetime`` reaches past its uses: the start when it is
    below ``uses[0]`` and the end when it is above ``uses[-1] + 1``, each
    ``None`` otherwise.  ``buffer.uses`` must be non-empty.  The inverse of
    :func:`_with_widening`."""
    assert buffer.uses, f"buffer {buffer.name} has no uses to widen past"
    if buffer.lifetime is None:
        return None, None
    start, end = buffer.lifetime
    return (
        start if start < buffer.uses[0] else None,
        end if end > buffer.uses[-1] + 1 else None,
    )


def _handoff_child_start(name: str, live_ranges: Mapping[str, tuple[int, int]]) -> int:
    """The tick ``name`` is born at as an in-place child: the first tick of its
    lifetime ``live_ranges[name]``, a loop's start when a loop widens it."""
    return live_ranges[name][0]


def _handoff_parent_end(name: str, live_ranges: Mapping[str, tuple[int, int]]) -> int:
    """The tick ``name`` dies at as an in-place parent: the inclusive last tick of
    its lifetime ``live_ranges[name]`` (whose end is exclusive), a loop's end when
    a loop widens it."""
    return live_ranges[name][1] - 1


def _lx_span(buffer: Any) -> Optional[int]:
    """Bytes ``buffer`` holds at its LX address: its chosen division's per-core
    footprint for a :class:`CoreDivisionBuffer` (whose ``size`` is the total),
    else ``size``; ``None`` when no division was chosen.  The span
    ``_stage_collective_outputs`` reserves for a placed buffer."""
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

    Push passes the graph inputs as ``parents``: only an input clone can be
    hoisted.  ``buffers`` are the objects the solve placed, so the names match
    the graph's and the addresses are the solve's.  Between the solve and push
    an address only becomes ``None`` (a rejected relayout group,
    ``_clear_lx_relayout_groups``; never an input, whose child then writes
    HBM) or is newly assigned in bytes disjoint from every placed buffer
    (``_stage_collective_outputs``); nothing renames a buffer or edits
    ``in_place_parents`` after ``_prepare_buffers``.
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


def _mutation_target_names(graph: GraphLowering) -> set[str]:
    return {
        op.layout.target.get_name()
        for op in all_ops(graph.operations)
        if isinstance(op.layout, MutationLayoutSHOULDREMOVE)
    }


def _extern_kernel_in_live_range(
    graph: GraphLowering,
    span: tuple[int, int] | None,
    *,
    excluded_op: Operation | None = None,
) -> bool:
    """True if an opaque extern kernel runs at any point while the buffer is live.

    ``span`` is the inclusive slot range the buffer is live over, ``None`` when
    it is unused. Slots are program slots: the flat positions of
    ``graph.operations``, which is what this scans. For a residency check it is the program's
    :meth:`LoopProgram.live_interval`, which covers the next trip of every loop
    the buffer crosses; a caller that needs a narrower stretch passes it.

    The LX scratchpad is a fixed per-core resource shared by *every* compiled
    Spyre program, and it is not threaded through the generated wrapper as a
    tensor -- a resident buffer is handed from one kernel launch to the next by
    its LX offset alone. An extern kernel is opaque: its body can launch other
    compiled programs (a nested ``torch.compile``, or any eager op, which
    torch-spyre compiles standalone via ``compile_once``), and those programs
    allocate the same LX offsets. A buffer left resident across such a call is
    therefore silently overwritten, and its consumer reads the other program's
    data.

    Being *accessed by* the extern kernel is the narrow case (already fatal,
    since the value must be a real HBM tensor to be passed to it); merely being
    live *across* one is equally fatal and is not visible from the
    buffer's accesses alone.
    """
    if span is None:
        return False
    operations = flat_view(graph.operations)
    return any(
        isinstance(operations[i], ExternKernel)
        and not isinstance(operations[i], SpyreEmptyFallback)
        and operations[i] is not excluded_op
        for i in range(span[0], span[1] + 1)
    )


def _multi_output_extern_kernel_in_live_range(
    graph: GraphLowering, span: tuple[int, int] | None
) -> bool:
    """True if a genuinely multi-output FallbackKernel runs while the buffer is live.

    ``span`` is as for :func:`_extern_kernel_in_live_range`: the inclusive
    slots the buffer is live over (the program's interval, covering the next
    trip of every loop it crosses), or ``None`` when it is unused.

    ``LxContextSwitchingPass`` (lx_context_switching.py's ``_select_bracket_targets``)
    does not bracket multi-output FallbackKernels -- WeakDep target resolution in
    ``_order_around_bracket`` is only confirmed correct for single-output kernels --
    so a buffer whose only risky crossing is one of those gets no dump/restore
    protection from the pass. Unlike the single-output case, this check runs
    unconditionally (not gated on config.enable_lx_context_switching): the flag
    only chooses between the old guard and the new pass for cases the new pass
    actually handles, and this is not one of them.
    """
    if span is None:
        return False
    operations = flat_view(graph.operations)
    for i in range(span[0], span[1] + 1):
        op = operations[i]
        if not isinstance(op, FallbackKernel):
            continue
        outputs = getattr(op, "outputs", None)
        if outputs is not None and len(outputs) > 1:
            return True
    return False


def _collective_accesses_buffer(graph: GraphLowering, uses: list[int]) -> bool:
    """True if a collective or a wait reads or reduces the buffer in place.

    Collectives run in spyre-comms on the buffer's HBM storage. With
    config.enable_lx_context_switching on, the extern guard is off and
    ``LxContextSwitchingPass`` skips collectives, so nothing else keeps such a
    buffer out of LX: the wrapper then names a buffer it never allocated
    (torch-spyre#6563). A validated drain plan, which repoints the collective at
    an HBM copy, is the one exception (see the residency rule).

    Only the ops that access the buffer matter, not its whole live range as in
    :func:`_extern_kernel_in_live_range`: a collective never uses LX, so one that
    runs while the buffer is resident cannot overwrite it.
    """
    operations = flat_view(graph.operations)
    return any(isinstance(operations[i], _CollectiveKernel) for i in uses)


def _loop_carry_mutation_target(
    op: Operation, op_by_name: Mapping[str, Operation]
) -> Optional[str]:
    """The loop-carry storage ``op`` writes in place, if any."""
    layout = getattr(op, "layout", None)
    if not isinstance(op, ComputedBuffer) or not isinstance(
        layout, MutationLayoutSHOULDREMOVE
    ):
        return None
    name = layout.get_buffer().get_name()
    record = getattr(op_by_name.get(name), "_loop_carry_record", None)
    if not isinstance(record, LoopCarryRecord) or name not in (
        record.storage_name,
        record.update_name,
    ):
        return None
    return record.storage_name


def _collective_stage_storage_is_private(
    graph: GraphLowering,
    producer: Operation,
    moved: Operation | Sequence[Operation],
) -> bool:
    """Prove a drain will observe the sole producer's final value.

    Liveness dependencies alone do not find every writer: a ComputedBuffer
    mutation can name its own write while its layout targets another buffer.
    ``moved`` (the collective, and the accesses that follow it) is repointed
    onto the drain with its mutations and aliases; any other mutation, alias or
    extra writer makes this transformation unsafe.
    """
    if not isinstance(moved, Sequence):
        moved = (moved,)
    return storage_has_single_writer(graph, producer, transferred_mutations=moved)


def _is_coarse_tiled(op: Any) -> bool:
    return is_looped(op)


def _sibling_pinned_divisions(
    parent: str,
    parent_op: Any,
    cd_parent_matches: Optional[dict[str, list[tuple[int, int]]]],
) -> frozenset[int]:
    """Consumer divisions another parent already matches for free, which
    ``_cap_relayout_groups`` keeps past the cap.

    Only for a coarse-tiled parent, the edges solver_relayout_edge_context's
    same-tile-group exception admits. Elsewhere a sibling usually matches most
    consumer divisions, and pinning them all would leave the edge uncapped.
    """
    if not _is_coarse_tiled(parent_op):
        return frozenset()
    return frozenset(
        j
        for other_parent, pairs in (cd_parent_matches or {}).items()
        if other_parent != parent
        for _, j in pairs
    )


def _stood_in_for(op: Any, graph_op_by_name: Mapping[str, Any]) -> Any:
    """The graph's op that pricing-view op ``op`` stands in for (a projected direct
    read from ``project_transport_read_copies`` keeps its consumer's name), or
    ``None`` when ``op`` is the graph's own. A stand-in runs where that op runs;
    the program holds only the graph's op."""
    original = graph_op_by_name.get(op.get_name())
    return None if original is None or original is op else original


@dataclass(frozen=True)
class DrainPlan:
    """Validated post-loop materialization plan for one resident loop carry.

    A ``for_each_tile`` accumulator returned from the graph is both a carry
    storage and a graph output.  The ordinary output clone runs after the
    storage's pre-loop initializer, so it would copy the initial value; the
    plan instead anchors one output clone after the whole counted loop.
    Computed once, pre-solve, by :func:`validated_drain_plans` and consumed by
    the residency gate, the lifetime extension and the post-solve push -- never
    re-derived from graph state that later passes mutate.

    The same drain serves a carry consumed after the loop by a collective (e.g.
    the TP all_reduce of a traced MoE's expert sum).  A collective needs a
    materialized HBM operand, so without the drain the carry -- and with it
    every in-loop update -- stays in HBM.  With ``collective`` set, the
    drain is an ordinary HBM buffer and every post-loop access is rewired to
    it: the in-place collective's result lives in its operand, so its wait and
    later readers must follow it.

    Attributes
    ----------
    storage_name:
        The carry's initial storage; for a graph-output carry also its single
        graph-output entry.
    update_name:
        Its one tagged in-loop mutator (``_loop_carry_record.update_name``).
    anchor_op:
        The last operation of the update's loop span in the program, as an
        ``Operation`` object (identity survives other clones; a saved index
        would not). The drain is inserted after the top-level entry that holds
        it.
    loop_origin:
        The exact FX ``while_loop`` HOP node retained by the splice; the drain
        clone's FX node is inserted after it.
    collective:
        ``None`` for a carry drained only for its graph output.  Otherwise the
        first post-loop collective reading the storage.
    post_loop_accesses:
        With ``collective`` set, every post-loop access of the storage in graph
        order (the collective, its waits, later readers), all of which the push
        repoints at the drain.  Empty otherwise.
    """

    storage_name: str
    update_name: str
    anchor_op: Operation
    loop_origin: Any
    collective: Optional[Operation] = None
    post_loop_accesses: tuple[Operation, ...] = ()


def _is_reinterpret_output_entry(entry: Any) -> bool:
    """Whether a ReinterpretView sits anywhere between the entry and its buffer.

    ``GraphEditor.change_graph_output`` keeps such a view and repoints its
    ``.data`` in place.  The splice may have handed that same view object to the
    carry update as its mutation target (an init that is a view, e.g.
    ``zeros_like`` of a transposed tensor, reaches the output as
    ``TensorBox(StorageBox(view))``), so repointing it would make the in-loop
    update write the drain clone instead of the carry.
    """

    node = entry
    while not isinstance(node, Buffer):
        if isinstance(node, ReinterpretView):
            return True
        node = getattr(node, "data", None)
        if node is None:
            return False
    return False


def validated_drain_plans(
    graph: GraphLowering, *, division_is_fixed: bool, program: LoopProgram
) -> dict[str, DrainPlan]:
    """The validated post-loop materialization plan for every eligible carry.

    Returns ``{}`` unless boundary cloning is on and the joint path (which can
    choose the update's division) is running; the placement path keeps today's
    refusal.  A storage is planned only if every predicate holds, and any
    failure means that storage is simply absent from the plan -- every consumer
    then keeps today's behavior (the carry stays in HBM and no clone is ever
    created):

    P1  boundary cloning is enabled;
    P2a (graph output) exactly one ``graph.graph_outputs`` entry names the
        storage, and no ReinterpretView sits anywhere on its wrapper chain
        (``change_graph_output`` replaces the first match, so an aliased entry
        declines, and it repoints a view in place); or
    P2b (collective) at most one entry names the storage (and, if one does, no
        ReinterpretView sits on it), every access outside the loop runs after
        it and is repointable, and at least one is a collective whose operand
        :meth:`GraphEditor.collective_operand_name` resolves to it
        (:func:`_post_loop_collective_accesses`);
    P3  the storage op carries a ``LoopCarryRecord`` whose ``storage_name`` is
        its own name and whose ``update_name`` resolves to exactly one op;
    P3b that update is not a ``Scatter``: after
        ``loop_carries.elide_loop_carry_self_copies`` the declared update can
        be a scatter that writes only the selected rows, and an LX-resident
        carry with an indirect partial-write update is untested;
    P4  that update is the only op mutating the storage, apart from P2b's
        post-loop accesses (an in-place collective and its waits mutate their
        operand through ``MutationOutput``s), which the push repoints;
    P5  the update runs in exactly one loop of ``program``, every in-loop
        access of the storage is that update, and the storage itself (the
        initializer) runs in no loop;
    P6  the retained FX ``while_loop`` origin lives in this graph;
    P7  the anchor is the last op of the update's loop span in ``program``
        (it exists: the update is in that span);
    P8  the storage has an FX origin in this graph: the drain's FX clone reads
        that node.  The pre-loop ownership copy of a caller's init is built
        without origins by design (``while_loop_bridge._make_copying_buffer``),
        so such a carry declines.

    Intentional false negatives (safe declines, not bugs): a carry whose
    initializer is a view (the mutation target names the view, not the backing
    buffer), a carry with any second in-loop access, a carry whose update is a
    scatter, and a loop whose group is nested in another.  Every one of them keeps today's HBM behavior.

    The plan is data, not a decision: the existing solver still chooses
    residency and ownership, and an HBM selection emits no copy at all.
    """

    if division_is_fixed or not clone_at_graph_boundaries():
        return {}
    fx_graph = getattr(graph, "graph", None)
    if fx_graph is None:
        return {}
    op_by_name: dict[str, Operation] = {op.name: op for op in all_ops(graph.operations)}
    mutators: dict[str, list[Operation]] = defaultdict(list)
    for op in all_ops(graph.operations):
        layout = getattr(op, "layout", None)
        if isinstance(layout, MutationLayoutSHOULDREMOVE):
            mutators[layout.target.get_name()].append(op)
        # In-place collectives and waits (create_inplace / create_wait) mutate
        # their operand through MutationOutput buffers, not their layout.
        for mutation in getattr(op, "mutation_outputs", None) or ():
            for target in mutation.get_mutation_names():
                mutators[target].append(op)

    plans: dict[str, DrainPlan] = {}
    for name, storage_op in op_by_name.items():
        record = getattr(storage_op, "_loop_carry_record", None)
        if not isinstance(record, LoopCarryRecord):
            continue
        if record.storage_name != name:
            continue
        loop_origin = record.loop_origin
        if loop_origin is None or getattr(loop_origin, "graph", None) is not fx_graph:
            continue
        if origin_in_graph(getattr(storage_op, "origins", ()), fx_graph) is None:
            continue
        update_op = op_by_name.get(record.update_name)
        if update_op is None:
            continue
        if isinstance(update_op, ComputedBuffer) and isinstance(
            update_op.data, Scatter
        ):
            continue
        update_loops = program.loops_of(update_op)
        if len(update_loops) != 1:
            continue
        if program.loops_of(storage_op):
            continue
        storage_mutators = mutators.get(name, [])
        if [op for op in storage_mutators if op is update_op] != [update_op]:
            continue
        post_loop_mutators = [op for op in storage_mutators if op is not update_op]
        # Every access but the initializer's and the update's.
        accessors = [
            op
            for op in all_ops(graph.operations)
            if op is not storage_op
            and op is not update_op
            and any(
                dep.name == name
                for dep in op_read_writes(op).reads | op_read_writes(op).writes
            )
        ]
        if any(program.loops_of(op) for op in accessors):
            continue
        anchor_span = program.span(update_loops[0])
        assert anchor_span is not None  # the update is in its own loop's span
        anchor_op = program.ops()[anchor_span[1]]
        output_entries = [
            index
            for index, entry in enumerate(graph.graph_outputs)
            if unwrapped_buffer_name(entry) == name
        ]
        if len(output_entries) > 1:
            continue
        if output_entries and _is_reinterpret_output_entry(
            graph.graph_outputs[output_entries[0]]
        ):
            continue
        post_loop_accesses = _post_loop_collective_accesses(
            graph, name, accessors, anchor_op
        )
        if post_loop_accesses:
            collective = next(
                op
                for op in post_loop_accesses
                if GraphEditor.collective_operand_name(op) == name
            )
        elif output_entries and not post_loop_mutators:
            # A plain graph-output carry: the drain is the output clone.
            collective = None
        else:
            continue
        if any(op not in post_loop_accesses for op in post_loop_mutators):
            continue
        plans[name] = DrainPlan(
            storage_name=name,
            update_name=record.update_name,
            anchor_op=anchor_op,
            loop_origin=loop_origin,
            collective=collective,
            post_loop_accesses=post_loop_accesses,
        )
    return plans


def _post_loop_collective_accesses(
    graph: GraphLowering,
    name: str,
    accessors: Sequence[Operation],
    anchor_op: Operation,
) -> tuple[Operation, ...]:
    """Every access of ``name`` outside its loop, if a drain can take them all.

    ``accessors`` are the ops, other than the storage's initializer and its
    tagged update, that read or write the storage.  The plan applies only when
    every one runs after the whole loop, :class:`GraphEditor` can repoint each
    at the drain, and at least one is a rewritable collective (the access that
    needs an HBM operand).  An in-place all_reduce's result lives in its
    operand, so its wait and every later reader must move to the drain with it:
    any access left behind would read the unreduced carry.  Returns them in
    graph order, or ``()`` when the plan does not apply.
    """

    if not accessors:
        return ()
    operations = flat_view(graph.operations)
    anchor_index = operations.index(anchor_op)
    if any(operations.index(op) <= anchor_index for op in accessors):
        return ()
    if not any(GraphEditor.collective_operand_name(op) == name for op in accessors):
        return ()
    if not all(GraphEditor.is_repointable_access(op, name) for op in accessors):
        return ()
    return tuple(sorted(accessors, key=operations.index))


def _extend_drained_lifetimes(
    live_ranges: dict[str, tuple[int, int]],
    drain_plans: Mapping[str, DrainPlan],
    graph_end: int,
) -> None:
    """Extend each graph-output drain storage's lifetime to the graph exit, in place.

    All solver intervals are pre-insertion indices and ``graph_end =
    len(graph.operations)`` is the exclusive end every pre-insertion op lies
    before.  Extending a storage's end to ``graph_end`` means no solver buffer
    can share its address after its birth (a sharer would have to be dead
    strictly before the fill), which is what makes the post-solve drain read
    safe regardless of where the scheduler eventually places it.  This only
    removes reuse; it adds no unpriced occupancy and no cost term.

    A collective drain is not extended: the collective reads the storage, so
    the storage already lives until the collective, which must run after the
    drain it reads.  Extending it would hold every layer's carry in LX to the
    graph exit.
    """

    for planned_name, plan in drain_plans.items():
        if plan.collective is not None or planned_name not in live_ranges:
            continue
        start, end = live_ranges[planned_name]
        live_ranges[planned_name] = (start, max(end, graph_end))


def _drained_accesses(
    drain_plans: Mapping[str, DrainPlan],
) -> dict[str, frozenset[str]]:
    """Storage name -> the post-loop accesses its drain plan repoints at the drain."""

    return {
        name: frozenset(op.get_name() for op in plan.post_loop_accesses)
        for name, plan in drain_plans.items()
        if plan.collective is not None
    }


def _clear_loop_membership_metadata(op: Operation) -> None:
    """Drop loop/carry metadata from a clone placed outside its counted loop.

    ``copy_op_metadata`` copies the storage's (drain) or the first consumer's
    (input clone) attributes onto the clone, but a post-loop drain and a
    hoisted pre-loop input clone are neither loop members nor carries: a
    surviving loop membership would keep the clone in the counted loop at
    scheduling time and give it another op's per-read tile
    advance in codegen (``_index_tile_advance``), and the records would
    misclassify it in ``_build_cd_bound_buffers``.  Only the two drain branches
    and the hoisted-input branch of ``_push_allocation`` call this; every other
    clone keeps today's metadata-copy behavior.
    """

    for attr in ("loop_member", "_loop_carry_record", "_member_like"):
        if hasattr(op, attr):
            delattr(op, attr)


def _read_after_mutation(graph: GraphLowering, name: str, uses: list[int]) -> bool:
    """Whether an op reads graph input ``name`` after another op mutates it.

    An input clone is made once, before the first consumer, and every consumer is
    pointed at it. A read that follows an in-place write to the input would then
    see the value from before that write.
    """
    mutators = []
    operations = flat_view(graph.operations)
    for i, op in enumerate(operations):
        try:
            if name in op.get_mutation_names():
                mutators.append(i)
        except (AttributeError, NotImplementedError):
            continue
    return bool(mutators) and any(u > mutators[0] and u not in mutators for u in uses)


def _hoisted_input_clone_entry(
    graph: GraphLowering,
    name: str,
    users: Sequence[Operation],
    *,
    program: LoopProgram,
    handoff_child: Optional[str] = None,
) -> Optional[Operation]:
    """Where an LX clone of graph input ``name`` may run once, before its loop.

    An input clone copies the whole input (``clone_lowering`` over the input's
    full ranges), never a per-trip window: each consumer keeps its own index,
    tile advance included, and only the buffer it names changes.  So when the
    first consumer runs inside a counted loop, re-running the clone on every
    trip rewrites the same LX bytes with the same values; it can run once
    before the loop.  The input's lifetime (:func:`buffer_lifetimes`, from
    ``live_interval``) already reserves its LX address from that loop's entry
    to its end, so the move changes no address, no lifetime and no capacity --
    only how often the HBM read happens.

    ``program`` is the loop program of ``graph`` as it is now (built after the
    last push edit); where the clone goes (the loop, its entry and end) is its
    answer.  A stale ``program`` raises ``RuntimeError`` while the loop checks
    are on.

    ``handoff_child`` is the solved buffer that took the input's LX address in
    place (:func:`_in_place_handoff_children`), or ``None``.  The input's
    lifetime covers its loop, so only such a child can reuse its bytes while
    the loop runs.  A merged child that runs in a loop overwrites them on trip
    1: a per-trip clone re-copies the input after it, a once-only clone would
    leave trip 2 reading the child's bytes.  This is a question about the
    solve's answer, so it is asked of the allocation, not re-derived from the
    graph: the co-optimizing ``_post_solve`` inserts ops after the solve, so
    the graph push sees is not the one the solve priced (#7053).

    Returns the loop's entry operation (:func:`loop_entry`), or ``None`` (clone
    stays where it is today) when the first consumer runs in no loop, when any
    operation mutates the input (a per-trip clone would then observe the
    writes), or when an opaque extern kernel runs between the loop entry and
    the first consumer (the clone's LX bytes would be live across it, which
    the residency gate only checked from the first use on), or when
    ``handoff_child`` runs in any loop of ``program``, or is not in it (a
    post-solve edit replaced its op, so where it runs is unknown).  Any loop,
    conservatively: a merged child in a later loop than the clone's would not
    make the hoist itself unsafe, since no clone re-copies the input in that
    loop whether or not it is hoisted; the check does not tell the loops
    apart.
    A multi-output fallback anywhere in the outer loop's span also prevents
    hoisting: it can run before the loop and overwrite the clone's LX bytes,
    and context switching does not bracket it.
    """
    program.check_current(graph, where="_hoisted_input_clone_entry")
    if not users:
        return None
    outer = program.outermost(users[0])
    if outer is None:
        return None
    entry = loop_entry(program, users[0])
    assert entry is not None  # users[0] runs in ``outer``
    for op in program.ops():
        try:
            if name in op.get_mutation_names():
                return None
        except NotImplementedError:
            return None
    span = program.span(outer)
    assert span is not None  # users[0] runs in ``outer``
    start, end = span
    first_use = program.slot(users[0])
    # A deliberate sub-range, loop entry to first consumer, in slots of the
    # program built after the last push edit: the clone is live from the entry,
    # and the residency gate checked only from the first use on.
    if _extern_kernel_in_live_range(graph, (start, first_use)):
        return None
    # A deliberate sub-range, loop entry to the outer loop's last op, in slots
    # of the program built after the last push edit (as above).
    if _multi_output_extern_kernel_in_live_range(graph, (start, end)):
        return None
    if handoff_child is not None:
        child_op = next(
            (op for op in program.ops() if op.get_name() == handoff_child), None
        )
        if child_op is None or program.outermost(child_op) is not None:
            return None
    return entry


def _assert_drain_plan_committed(
    graph: GraphLowering,
    storage_buffer: LifetimeBoundBuffer,
    buffers_by_name: Mapping[str, LifetimeBoundBuffer],
    op_by_name: dict[str, Operation],
    plan: DrainPlan,
) -> None:
    """Fail-fast checks for a planned drain the solver committed to LX.

    Reaching this function means the pre-solve plan was accepted and the
    solver chose the storage resident, so every fact below must hold; a
    failure is an internal error, not a decline (all refusal happens before
    the solve, in :func:`validated_drain_plans`, and the HBM fallback simply
    never gets here).  The ownership check recomputes the carry edge's
    admitted ``(storage, update)`` division pairs from the chosen divisions --
    the same geometry ``constrain_residency`` gated on -- so a resident
    storage whose update does not actually match its slicing can never emit a
    drain.
    """

    if plan.anchor_op not in graph.operations:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: lowered anchor "
            f"{plan.anchor_op.get_name()} is no longer in graph.operations; "
            "the plan was validated pre-solve, so this is an internal error"
        )
    if getattr(plan.loop_origin, "graph", None) is not graph.graph:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: retained FX loop origin "
            f"{plan.loop_origin} is not in the current lowering graph"
        )
    storage_op = graph.get_buffer(plan.storage_name)
    update_op = op_by_name.get(plan.update_name)
    if update_op is None:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: tagged update "
            f"{plan.update_name} is missing from graph.operations"
        )
    if (
        getattr(storage_op, "iteration_space_ownership", None) is None
        or getattr(update_op, "iteration_space_ownership", None) is None
    ):
        raise AssertionError(
            f"drain plan for {plan.storage_name}: committed physical "
            "ownership is missing on the storage or its update"
        )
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
    edge = CoOptimizingAllocator._loop_carry_update_edge(
        update_op, op_by_name, {}, graph=graph
    )
    pairs = (
        edge.match_pairs(
            storage_buffer.core_divisions,
            update_buffer.core_divisions,
        )
        if edge is not None
        else []
    )
    if (storage_buffer.chosen_division, update_buffer.chosen_division) not in pairs:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: committed divisions "
            f"({storage_buffer.chosen_division}, "
            f"{update_buffer.chosen_division}) are not an admitted carry pair"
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


@dataclass
class _BufferResidencyChecks:
    """Facts for one synchronous residency check, before any graph edit.

    Cached facts belong to this call only. Later solver passes create a new
    adapter; they must not reuse it after changing graph or layout metadata.
    """

    allocator: "ScratchpadAllocator"
    graph: GraphLowering
    name: str
    uses: list[int]
    # The program's live interval: what the extern checks span.
    span: tuple[int, int] | None
    op: Optional[Operation]
    mutated_buffers: set[str]
    graph_output_names: set[str]
    reinterpret_output_names: set[str]
    ncores: dict[str, int]
    ncores_reasons: dict[str, str]
    division_is_fixed: bool
    buf_user_deps: dict[str, list[tuple[Operation, MemoryDep]]]
    planned_lx_buffers: frozenset[str]
    lx_relayout_plans: Sequence[LXRelayoutPlan]
    drain_plans: Collection[str]
    tileable: bool
    # The reads residency would serve (``served_reads_by_buffer``).
    served_reads: int
    _loop_carry: bool = False

    def op_allowed(self) -> Optional[str]:
        if self.op is None or not self.allocator._op_output_good_for_lx_reuse(
            self.op, self.planned_lx_buffers
        ):
            return "op not allowed"
        return None

    def sized(self) -> Optional[str]:
        if not hasattr(getattr(self.op, "layout", None), "device_layout"):
            return "unsized (no device layout)"
        return None

    def empty(self) -> Optional[str]:
        if is_empty_tiled_layout(cast(ComputedBuffer, self.op).layout):
            return "empty tensor"
        return None

    def mutation(self) -> Optional[str]:
        self._loop_carry = not self.division_is_fixed and _is_loop_carry_storage(
            self.op
        )
        return "mutation target" if self.name in self.mutated_buffers else None

    def loop_carry(self) -> bool:
        return self._loop_carry

    def advancing(self) -> Optional[str]:
        if _is_tiled_advancing(self.op) or _is_read_advancing_anywhere(
            self.name, self.buf_user_deps
        ):
            return "tiled (advancing)"
        return None

    def restickify(self) -> Optional[str]:
        if self.division_is_fixed:
            return self.allocator._restickify_barrier(
                self.graph,
                self.name,
                self.uses,
                lx_relayout_plans=self.lx_relayout_plans,
            )
        return None

    def extern(self) -> Optional[str]:
        if not config.enable_lx_context_switching and _extern_kernel_in_live_range(
            self.graph, self.span
        ):
            return "extern kernel user or live across extern kernel"
        return None

    def multi_output_extern(self) -> Optional[str]:
        if (
            config.enable_lx_context_switching
            and _multi_output_extern_kernel_in_live_range(self.graph, self.span)
        ):
            return "live across multi-output extern kernel"
        return None

    def collective(self) -> Optional[str]:
        if config.enable_lx_context_switching and _collective_accesses_buffer(
            self.graph, self.uses
        ):
            return "read by a collective"
        return None

    def indirect(self) -> Optional[str]:
        if self.allocator._is_index_or_indirectly_accessed(
            self.graph, self.name, self.uses, self.op
        ):
            return "index tensor or indirectly accessed"
        return None

    @cached_property
    def _cloned_output(self) -> bool:
        return self.name in self.graph_output_names and clone_at_graph_boundaries()

    def reinterpret_output(self) -> Optional[str]:
        if self._cloned_output and self.name in self.reinterpret_output_names:
            return "graph output is a ReinterpretView"
        return None

    def mutated_output(self) -> Optional[str]:
        if self._cloned_output and self.name in self.mutated_buffers:
            return "graph output mutated after production"
        return None

    def drain(self) -> bool:
        return self.name in self.drain_plans

    @cached_property
    def _prefix_gather(self) -> bool:
        return (
            config.lx_planner_relayout
            and not config.ktir_emitter
            and prefix_lx_gather_source(self.graph, self.name, self.uses)
            and (
                (
                    not self.division_is_fixed
                    and self.allocator._decides_lx_relayouts
                    and config.lx_solver_relayout
                )
                or (
                    self.division_is_fixed
                    and any(
                        plan.source_name == self.name for plan in self.lx_relayout_plans
                    )
                )
            )
        )

    def partial_read(self) -> Optional[str]:
        # Keep the original evaluation point, even when the read is complete.
        _ = self._prefix_gather
        return (
            "partial/offset read"
            if buffer_not_read_in_full(self.graph, self.name)
            else None
        )

    def prefix_gather(self) -> bool:
        return self._prefix_gather

    def local_subrange(self) -> bool:
        return local_lx_subrange_source(self.graph, self.name, self.uses)

    def core_division(self) -> Optional[str]:
        if self.division_is_fixed and self.ncores.get(self.name, -1) < 0:
            reason = self.ncores_reasons.get(self.name, "core div mismatch")
            return f"core div mismatch: {reason}"
        return None

    def untiled(self) -> Optional[str]:
        if not self.tileable:
            return self.allocator._untiled_residency_bar(
                self.name,
                served_reads=self.served_reads,
                graph_output_names=self.graph_output_names,
            )
        return None

    def back_gap(self) -> Optional[str]:
        if _would_produce_lx_back_gap(self.graph, self.name, self.uses):
            return "lx back gap"
        return None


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
    "_finalize_lx_relayout_allocation": "finalize_relayout",
    "_post_solve": "post_solve",
    "_get_spill_reasons": "spill_reasons",
    "_push_allocation": "push_allocation",
    "_log_lx_pinning": "log_pinning",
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


_TOPK_LX_SCAN_LIMIT = 1024


def _is_long_topk(op: Any) -> bool:
    """True for a topk scanning at least ``_TOPK_LX_SCAN_LIMIT`` elements."""
    if not is_topk(op):
        return False
    scanned = concretize_expr(sympy.Mul(*op.data.get_reduction_size()))
    return scanned >= _TOPK_LX_SCAN_LIMIT


@_time_hooks
class ScratchpadAllocator:
    """
    Class for allocating on scratchpad
    """

    _decides_lx_relayouts: bool = False

    def __init__(
        self,
        layout_planning: type[MemoryPlanSolver],
        size: int,
        pre_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
        post_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
    ):
        """Configure the allocator with a solver class and graph passes.

        Args:
            layout_planning: Class of the solver that assigns LX addresses to
                lifetime-bound buffers, asked for its capabilities before any
                solve. A solver is single-use -- buffers are required at its
                construction -- so the allocator builds a fresh one per solve
                (see :meth:`_build_solver`) rather than holding a live instance.
            size: LX size
            pre_optimization_passes: Graph passes applied before layout planning.
                Defaults to no passes.
            post_optimization_passes: Graph passes applied after layout planning.
                Defaults to no passes.
        """
        if pre_optimization_passes is None:
            pre_optimization_passes = []
        if post_optimization_passes is None:
            post_optimization_passes = []

        # Populated during plan_allocation: maps buffer/op name → reason string.
        # Stamped by _record_spill_reasons from the solver's own spill_reasons
        # (the declared residency verdict, or its capacity check)
        # (for the solver decision). Reset at the start of each plan_allocation.
        self.pre_optimization_passes = pre_optimization_passes
        self.post_optimization_passes = post_optimization_passes
        self.layout_planning: Optional[type[MemoryPlanSolver]] = layout_planning
        self.size = size
        # Validated post-loop materialization plans, computed once per solve by
        # the joint allocator's _prepare_buffers and retained through the
        # residency gate, the lifetime extension and the post-solve push.  The
        # placement path leaves this empty, which is its pre-change behavior.
        self._validated_drain_plans: dict[str, DrainPlan] = {}
        # Staged matmul result -> its collective (first) and every later access.
        self._collective_output_stages: dict[str, tuple[Operation, ...]] = {}

    @staticmethod
    def _planned_lx_buffer_names(
        plans: Sequence[LXRelayoutPlan],
    ) -> frozenset[str]:
        return frozenset(
            name for plan in plans for name in (plan.source_name, plan.destination_name)
        )

    def _build_solver(self, buffers: Sequence[Any]) -> MemoryPlanSolver:
        """Build a fresh solver over ``buffers`` from :attr:`layout_planning`."""
        assert self.layout_planning is not None
        return self.layout_planning(buffers, self.size)

    def plan_allocation(
        self,
        graph: GraphLowering,
        *,
        lx_relayout_plans: list[LXRelayoutPlan] | None = None,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ):
        """Run pre-passes, assign LX addresses to eligible buffers, then run post-passes.

        This is a template method: the skeleton (pre-passes ->
        generate buffers -> solve -> commit -> record reasons ->
        push -> log -> post-passes) is fixed, while subclasses override the
        ``_prepare_buffers`` / ``_solve`` / ``_post_solve`` /
        ``_record_spill_reasons`` hooks to swap in their buffer type, solver
        call, and post-solve commit. The base hooks implement the
        fixed-division, placement-only flow.

        Subclasses override hooks, never this body. A solve that must act on its
        own result -- coarse tiling applies the tilings it selected -- does so
        in ``_post_solve`` rather than by copying the skeleton: a copy silently
        misses every later change to the shared steps (it already did, on
        ``_solve``'s arity).

        Args:
            graph: Lowered graph whose buffers will be assigned LX scratchpad
                addresses where viable.
            span_overflow_menus: Name of each op whose span-overflow tiling is
                left to the solve -> the tilings the solve picks from. Only an
                allocator that takes them is given any
                (:func:`allocator_plans_span_overflow`).
        """
        if self.pre_optimization_passes:
            # A pre-pass may change layouts or ownership: reuse no earlier proof.
            if lx_relayout_plans is not None:
                logger.debug("Recollect LX relayout plans after allocator pre-passes")
            lx_relayout_plans = None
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
            lx_relayout_plans=lx_relayout_plans,
            span_overflow_menus=span_overflow_menus,
        )
        solver = self._build_solver(buffers)
        allocation = self._solve(
            solver, graph, program=program, span_overflow_menus=span_overflow_menus
        )
        accepted_lx_relayouts = self._finalize_lx_relayout_allocation(allocation, graph)
        self._post_solve(graph, allocation, accepted_lx_relayouts)
        reasons = self._get_spill_reasons(graph, allocation)
        self._push_allocation(graph, allocation, accepted_lx_relayouts)
        self._log_lx_pinning(graph, reasons)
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
        lx_relayout_plans: list[LXRelayoutPlan] | None = None,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> Sequence[Any]:
        """Buffers to hand the solver. Base: fixed-division LifetimeBoundBuffers.

        ``program`` is ``graph``'s, built by ``plan_allocation``; the base prices
        nothing and passes it to :meth:`_generate_buffers` for the buffers'
        uses and lifetimes."""
        assert self.layout_planning is not None
        # TODO(#7152): no solver supports paired buffers since the greedy
        # solver's removal (#6951), so the placement-path relayout machinery
        # this gate guards (collect_lx_relayout_plans, the paired-group
        # handling, _append_lx_relayout_destinations) has no route in and is
        # pending removal. The unit tests exercise it through a test-local
        # _PairedBufferSolver stub.
        if not self.layout_planning.supports_paired_buffers():
            if config.lx_planner_relayout:
                logger.debug(
                    "LX relayout is not supported by %s; continuing without relayout",
                    self.layout_planning.__name__,
                )
            return self._generate_buffers(graph, program=program)
        if lx_relayout_plans is None:
            plans = collect_lx_relayout_plans(graph)
        elif not config.lx_planner_relayout or config.ktir_emitter:
            plans = []
        else:
            if materialized_lx_relayouts(graph):
                raise RuntimeError(
                    "LX relayout planning requires an unmaterialized graph"
                )
            plans = lx_relayout_plans
        buffers = self._generate_buffers(
            graph, lx_relayout_plans=plans, program=program
        )
        self._append_lx_relayout_destinations(graph, buffers)
        return buffers

    def _solve(
        self,
        solver: MemoryPlanSolver,
        graph: GraphLowering,
        *,
        program: LoopProgram,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> Sequence[Any]:
        """Assign LX addresses. Base: placement-only ``plan_layout``; ``program``
        (``graph``'s) is unused."""
        return solver.plan_layout(log_lx_usage=True)

    def _finalize_lx_relayout_allocation(
        self,
        allocation: Sequence[LifetimeBoundBuffer],
        graph: GraphLowering,
    ) -> list[LXRelayoutPlan]:
        plans = [plan for buffer in allocation for plan in buffer.lx_relayout_plans]
        if not plans:
            return []
        complete = self._allocated_lx_relayout_sources(allocation)
        rejected = {plan.source_name for plan in plans} - complete
        if rejected:
            by_name = {buffer.name: buffer for buffer in allocation}
            for source_name in sorted(rejected):
                destinations = sorted(
                    plan.destination_name
                    for plan in plans
                    if plan.source_name == source_name
                )
                allocations = {
                    name: (by_name[name].address, by_name[name].size)
                    for name in (source_name, *destinations)
                }
                logger.debug(
                    "rejected LX relayout group source=%s allocations=%s; "
                    "every member must be allocated and destinations must not "
                    "overlap the source",
                    source_name,
                    allocations,
                )
            self._clear_lx_relayout_groups(allocation, rejected)
        return self._accepted_plans(allocation)

    def _post_solve(
        self,
        graph: GraphLowering,
        allocation: Sequence[Any],
        accepted_lx_relayouts: Sequence[LXRelayoutPlan],
    ) -> None:
        """Hook run after the solve and the relayout finalization, before
        reasons/push. Base: nothing to commit."""

    def _get_spill_reasons(
        self,
        graph: GraphLowering,
        allocation: Sequence[LifetimeBoundBuffer],
    ) -> dict:
        """Get spill reasons for every buffer that did not land in LX.

        The ``spill_reason`` the solver left on a buffer is authoritative -- it
        carries the declared verdict (``residency_reason``) or its capacity
        check. Anything spilled without one simply did not fit once the
        higher-value buffers were placed.
        """
        reasons: dict[str, str] = {}
        for b in allocation:
            if b.address is None:
                reasons[b.name] = b.spill_reason or (
                    f"no room on scratchpad (t={b.start_time}-{b.end_time},"
                    f" size={b.size // 1024} KB)"
                )
        return reasons

    def _get_op_name(self, op: Any) -> str:
        return op_short_name(op)

    def _op_output_good_for_lx_reuse(
        self, op: Any, planned_lx_buffers: frozenset[str] = frozenset()
    ) -> bool:
        if not isinstance(op, ComputedBuffer):
            return False
        if isinstance(op.layout, MutationLayoutSHOULDREMOVE):
            return False
        # A CPU-resident ComputedBuffer has a plain FixedLayout
        # with no device_layout and can never be LX-pinned.
        if not isinstance(op.layout, FixedTiledLayout):
            return False
        if _is_long_topk(op):
            # TODO(#6652): a topk output kept in LX can be wrong once the topk
            # scans 1024 or more elements; drop this guard when that is fixed.
            return False
        # A planned source intentionally bypasses the profitability denylist:
        # the relayout planner has already applied its stricter structural gates.
        return (
            _is_loop_carry_storage(op)
            or config.allow_all_ops_in_lx_planning
            or self._get_op_name(op) not in OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE
            or op.get_name() in planned_lx_buffers
        )

    @staticmethod
    def _is_index_or_indirectly_accessed(
        graph: GraphLowering,
        name: str,
        uses: list[int],
        op: Optional[Operation],
    ) -> bool:
        """True if ``name`` is an index tensor, or is itself accessed
        indirectly (a gather/scatter value tensor), on either side of its
        lifetime: as ``op``'s own indirect write (a Scatter target), or as a
        read/index operand of any consumer in ``uses``.

        Both the index tensor and the tensor it indexes into must stay off
        the scratchpad and resolve from HBM instead.
        """
        if isinstance(op, ComputedBuffer):
            writes = op_read_writes(op).writes
            if any(isinstance(dep, MemoryDep) and dep.is_indirect() for dep in writes):
                return True
        operations = flat_view(graph.operations)
        for u in uses:
            consumer = operations[u]
            if not isinstance(consumer, ComputedBuffer):
                continue
            index_names = indirect_info_from_op(consumer).names
            if name in index_names:
                return True
            reads = op_read_writes(consumer).reads
            if any(
                dep.name == name and isinstance(dep, MemoryDep) and dep.is_indirect()
                for dep in reads
            ):
                return True
        return False

    def _buffer_residency_reason(
        self,
        graph: GraphLowering,
        name: str,
        uses: list[int],
        op: Optional[Operation],
        *,
        span: tuple[int, int] | None,
        mutated_buffers: set[str],
        graph_output_names: set[str],
        reinterpret_output_names: set[str],
        ncores: dict[str, int],
        ncores_reasons: dict[str, str],
        division_is_fixed: bool,
        buf_user_deps: dict[str, list[tuple[Operation, MemoryDep]]],
        planned_lx_buffers: frozenset[str] = frozenset(),
        lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
        drain_plans: Collection[str] = (),
        tileable: bool = False,
        served_reads: int,
    ) -> Optional[str]:
        """The first check ``name`` fails, or ``None`` if it clears them all.

        Order matters. The unsized and op-kind guards come first because
        everything below assumes a placeable ``ComputedBuffer``; the back-gap
        probe comes last because it touches ``device_layout`` and is the most
        expensive. The graph-wide facts (``mutated_buffers``,
        ``graph_output_names``, ``ncores`` ...) are computed once per solve by
        :meth:`_residency_reasons` and passed in, so this stays O(1) in the graph.

        Args:
            graph: The lowered graph.
            name: Buffer name (an op name -- graph inputs go through
                :meth:`_input_residency_reason`).
            uses: ``name``'s liveness (the op indices where it is accessed).
            op: ``name``'s producing op, or ``None`` if it has none.
            span: ``name``'s :meth:`LoopProgram.live_interval`, which the
                extern-kernel checks span.
            division_is_fixed: True on the placement path, where each op's core
                division was committed upstream and a mismatch between a buffer's
                users is fatal. False on the joint path, where the solver chooses
                the division and its slicing gate decides instead.
            buf_user_deps: every buffer's ``(op, dep)`` users, from
                :func:`_get_buffer_user_deps`, for the read-side advancing check.
            tileable: the solve may tile ``name``'s op, which skips the
                :meth:`_untiled_residency_bar` checks; the solver applies them.
            served_reads: the reads residency would serve ``name``
                (:func:`served_reads_by_buffer`).
        """
        return buffer_residency_reason(
            _BufferResidencyChecks(
                self,
                graph,
                name,
                uses,
                span,
                op,
                mutated_buffers,
                graph_output_names,
                reinterpret_output_names,
                ncores,
                ncores_reasons,
                division_is_fixed,
                buf_user_deps,
                planned_lx_buffers,
                lx_relayout_plans,
                drain_plans,
                tileable,
                served_reads,
            )
        )

    def _untiled_residency_bar(
        self, name: str, *, served_reads: int, graph_output_names: set[str]
    ) -> Optional[str]:
        """Why ``name`` cannot reside while its op is untiled, among the reasons
        a tiling removes: a tiled op is always read from LX (by a consumer in
        its nest, or by the copy that drains each tile into the full buffer),
        and a tiled graph output hands the boundary to that full buffer."""
        if name in graph_output_names and not clone_at_graph_boundaries():
            # The value must land back in HBM.
            return "graph output (no clone)"
        if served_reads == 0:
            # Only the producer's write touches it, so residency saves nothing.
            return "no consumer reads it from LX"
        return None

    def _input_residency_reason(
        self,
        graph: GraphLowering,
        name: str,
        uses: list[int],
        *,
        served_reads: int,
        partial_lx_reads: AbstractSet[str],
        span: tuple[int, int] | None,
        mutated_buffers: Collection[str],
        ncores: Optional[dict[str, int]] = None,
        ncores_reasons: Optional[dict[str, str]] = None,
        division_is_fixed: bool,
    ) -> Optional[str]:
        """The residency verdict for a *graph input*, which is pinned by cloning
        it into LX rather than by placing it directly.

        An input has no producing op, so the op-kind checks do not apply; what
        does apply is that the clone must be substitutable at every use, and that
        residency has to beat the clone-in transfer it costs. An input read only
        once is already in HBM and would need one transfer to clone, so pinning
        it saves nothing -- which ``served_reads`` (:func:`served_reads_by_buffer`,
        clone-in excluded) states directly. A read inside a loop that re-reads
        the same data every trip is served on every trip.

        An input the graph writes in place is refused: the write lands in HBM, so
        the clone would be stale for every later read.

        ``ncores``/``ncores_reasons`` are consulted only on the placement path
        (``division_is_fixed``); the joint path defers the core division to the
        solver and passes neither.  ``span`` is the input's
        :meth:`LoopProgram.live_interval`, which the extern-kernel check spans.
        """
        if not clone_at_graph_boundaries():
            return "graph input (no clone)"
        if name in mutated_buffers:
            return "mutation target"
        if is_empty_tiled_layout(getattr(graph.try_get_buffer(name), "layout", None)):
            return "empty tensor"
        if served_reads == 0:
            return "no consumer reads it from LX"
        if self._is_index_or_indirectly_accessed(graph, name, uses, None):
            return "index tensor or indirectly accessed"
        # See the matching comment in _buffer_residency_reason: kept behind
        # config.enable_lx_context_switching rather than deleted, so the
        # PR3683 guard and LxContextSwitchingPass's dump/restore can be
        # compared during rollout.
        if not config.enable_lx_context_switching and _extern_kernel_in_live_range(
            graph, span
        ):
            return "extern kernel user or live across extern kernel"
        if not GraphEditor.all_uses_are_rewritable(graph, uses):
            return "use is not rewritable to the clone"
        if buffer_not_read_in_full(graph, name):
            return "partial/offset read"
        # TODO(#7370): one full-read rule for the gate and the post-solve judge.
        # Until then the judge's rule (``partial_lx_reads``) also refuses an
        # input that only the served count admits; an input the flat count
        # admits is judged as before, so the co-optimizing path, which counts
        # flat (#7373), is unchanged.
        # The flat count serves no read (one use) here, so only the served
        # count, which passed above, admits this input.
        if name in partial_lx_reads and len(uses) <= 1:
            return "partial/offset read"
        if _read_after_mutation(graph, name, uses):
            return "read after in-place mutation"
        if division_is_fixed:
            # See the matching comment in _buffer_residency_reason: on the
            # joint path this is redundant with (and less accurate than) the
            # solver's own per-candidate residency gate.
            restickify = self._restickify_barrier(graph, name, uses)
            if restickify is not None:
                return restickify
        if division_is_fixed and (ncores or {}).get(name, -1) < 0:
            reason = (ncores_reasons or {}).get(name, "core div mismatch")
            return f"core div mismatch: {reason}"
        if _would_produce_lx_back_gap(graph, name, uses):
            return "lx back gap"
        return None

    def _residency_reasons(
        self,
        graph: GraphLowering,
        names: "list[str] | set[str]",
        *,
        division_is_fixed: bool,
        uses_by_buffer: dict[str, list[int]],
        served_reads: Mapping[str, int],
        program: LoopProgram,
        ncores: Optional[dict[str, int]] = None,
        ncores_reasons: Optional[dict[str, str]] = None,
        planned_lx_buffers: frozenset[str] = frozenset(),
        lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
        drain_plans: Collection[str] = (),
        tileable: Collection[str] = (),
    ) -> dict[str, Optional[str]]:
        """:meth:`_buffer_residency_reason` over ``names``, as ``name -> reason``.

        Computes the graph-wide facts the per-buffer check needs once, here, and
        passes them down -- there is no shared context object.
        ``uses_by_buffer`` is the caller's (both callers have it) and ``ncores``
        is accepted so a caller that already has it skips recomputing; ``ncores``
        is built only on the placement path, since the joint path's slicing gate
        decides core division and ``_buffer_residency_reason`` skips that check
        when ``division_is_fixed`` is False.  The flat uses (``uses_by_buffer``)
        feed the indirect-access and back-gap checks, ``served_reads``
        (:func:`served_reads_by_buffer` of the same program) the read count; each
        buffer's span for the extern-kernel checks is
        ``program.live_interval(name)``.
        """
        op_by_name = {op.name: op for op in all_ops(graph.operations)}
        mutated_buffers = _mutation_target_names(graph)
        graph_output_names = set(graph.get_output_names())
        reinterpret_output_names = {
            go.get_name()
            for go in graph.graph_outputs
            if isinstance(go, ReinterpretView)
            or isinstance(getattr(go, "data", None), ReinterpretView)
        }
        if division_is_fixed and ncores is None:
            ncores, ncores_reasons, _ = get_ncores_for_buffers(graph)
        ncores = ncores or {}
        ncores_reasons = ncores_reasons or {}
        buf_user_deps = _get_buffer_user_deps(graph)
        return {
            name: self._buffer_residency_reason(
                graph,
                name,
                uses_by_buffer.get(name, []),
                op_by_name.get(name),
                span=program.live_interval(name),
                mutated_buffers=mutated_buffers,
                graph_output_names=graph_output_names,
                reinterpret_output_names=reinterpret_output_names,
                ncores=ncores,
                ncores_reasons=ncores_reasons,
                division_is_fixed=division_is_fixed,
                buf_user_deps=buf_user_deps,
                planned_lx_buffers=planned_lx_buffers,
                lx_relayout_plans=lx_relayout_plans,
                drain_plans=drain_plans,
                tileable=name in tileable,
                served_reads=served_reads.get(name, 0),
            )
            for name in names
        }

    def _op_inputs_good_for_lx_inplace(self, op: Any) -> list[str]:
        # An op with no FX origin target (one a pass built) is never reused in
        # place. The index check below is what proves a reuse safe; this guard
        # only keeps such ops out until their reuse is tested.
        if getattr(getattr(op, "origin_node", None), "target", None) is None:
            return []
        # A pointwise ATen target can consume a transposed/broadcast view after
        # lowering. Its tag does not prove element-for-element storage reuse.
        return get_op_pointwise_inputs(op)

    def _restickify_barrier(
        self,
        graph: GraphLowering,
        name: str,
        uses: Sequence[int],
        *,
        lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
    ) -> Optional[str]:
        """The ``residency_reason`` for a buffer a restickify *reads*, else ``None``.

        Restickify moves the stick dimension: its per-core read frame and write
        frame are transposes, so a per-core (LX) slice of the OUTPUT can need
        bytes from another core's slice of the INPUT. The hazard is one-sided --
        it only bites when the input is core-sliced in LX -- so only a buffer a
        restickify reads is barred. The restickify's own output (the use whose op
        *is* this buffer's producer) is a normal core-local write and takes the
        ordinary residency path. ``is_restickify_op`` shares the coordinate
        predicate used by codegen, so residency never depends on an operation's
        display name.

        Only the placement path (``division_is_fixed=True``) calls this: it
        has one committed division per op and no other mechanism to catch a
        cross-core restickify read. The joint path skips it -- the solver's
        own per-candidate residency gate (``_cd_parent_matches`` /
        ``constrain_residency``) subsumes it there, correctly, over every
        division the solver could actually choose (see the call sites for
        why testing it here, against whatever division the op happens to
        carry pre-solve, is not just redundant but wrong; issue #4655).
        """
        operations = flat_view(graph.operations)
        readers = [
            operations[u]
            for u in uses
            if operations[u].name != name and is_restickify_op(operations[u], graph)
        ]
        if not readers:
            return None
        if not config.lx_planner_relayout:
            return "read by restickify (cross-frame barrier)"
        if all(
            self._restickify_read_is_core_local(
                graph,
                name,
                reader,
                lx_relayout_plans=lx_relayout_plans,
            )
            for reader in readers
        ):
            return None
        return "read by restickify (local-read proof failed)"

    def _restickify_read_is_core_local(
        self,
        graph: GraphLowering,
        name: str,
        reader: Operation,
        *,
        lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
    ) -> bool:
        """Whether ``reader`` consumes exactly ``name``'s same-core slice.

        The proof compares complete physical owner maps. A relayout destination
        is synthetic until allocation commits, so in that case the plan's
        certified destination view is the ownership the private copy provides.
        """

        reads = [
            dep
            for dep in op_read_writes(reader).reads
            if isinstance(dep, MemoryDep) and dep.name == name
        ]
        if len(reads) != 1 or reads[0].is_indirect():
            return False
        read_view, partial, representable = _per_core_view_on_buf(
            reader, reads[0], name
        )
        if partial or not representable:
            return False

        planned_views = [
            plan.destination_view
            for plan in lx_relayout_plans
            if plan.source_name == name and reader.get_name() in plan.consumer_names
        ]
        if planned_views:
            return all(
                read_view.same_partition(planned_view) for planned_view in planned_views
            )

        producer = next(
            (op for op in all_ops(graph.operations) if op.get_name() == name), None
        )
        if not isinstance(producer, ComputedBuffer):
            return False
        writes = [
            dep
            for dep in op_read_writes(producer).writes
            if isinstance(dep, MemoryDep) and dep.name == name
        ]
        if len(writes) != 1 or writes[0].is_indirect():
            return False
        write_view, write_partial, write_representable = _per_core_view_on_buf(
            producer, writes[0], name
        )
        return (
            not write_partial
            and write_representable
            and write_view.same_partition(read_view)
        )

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
    ) -> list[LifetimeBoundBuffer]:
        """Build one :class:`LifetimeBoundBuffer` per buffer, barred or not.

        Nothing is dropped for eligibility: an ineligible buffer is handed over
        carrying its ``residency_reason`` and the solver declines to place it
        (see :meth:`MemoryPlanSolver.excluded`). Only buffers with no lifetime at
        all are skipped -- an unused graph input has no ``uses[0]``, so there is
        no interval to reason about.

        Graph inputs are pinned by cloning them into LX rather than placed
        directly, so their verdict comes from
        :meth:`_input_residency_reason` and their footprint is computed
        here rather than read off ``mem_usage`` (which covers ops only).

        ``live_ranges`` (:func:`buffer_lifetimes`) gives each built buffer its
        ``lifetime`` and the reverse-parent edge its handoff ticks.
        """
        buffers: list[LifetimeBoundBuffer] = []
        for output_name, info in mem_usage.items():
            uses = uses_by_buffer.get(output_name, [])
            if not uses:
                continue
            buffers.append(
                LifetimeBoundBuffer(
                    output_name,
                    # An unsized (-1) or core-div-mismatched (negative) entry is
                    # always barred, so its footprint is never used; clamp it so
                    # a nonsense size can never look placeable.
                    max(0, info["size_per_core"]),
                    uses,
                    first_use_is_read=False,
                    # Copy: the reverse-parent block in the input loop below appends
                    # to a consumer's in_place_parents, which would otherwise mutate
                    # this list inside the shared ``in_place`` dict (matches the copy
                    # in ``_build_cd_bound_buffers``).
                    in_place_parents=list(in_place.get(output_name, [])),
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
        mutated_buffers = _mutation_target_names(graph)
        partial_lx_reads = partial_lx_read_names(graph)
        buffer_users: Optional[dict[str, list[Operation]]] = None
        operations = flat_view(graph.operations)
        for input_name in graph.graph_input_names:
            uses = uses_by_buffer.get(input_name, [])
            if not uses:
                continue
            reason = self._input_residency_reason(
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
                LifetimeBoundBuffer(
                    input_name,
                    clone_size,
                    uses,
                    first_use_is_read=True,
                    in_place_parents=[],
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
            if consumer is None or input_name in consumer.in_place_parents:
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
                child_pointwise_inputs=self._op_inputs_good_for_lx_inplace(consumer_op),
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
                consumer.in_place_parents.append(input_name)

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
        ``cd_parent_matches`` gate). Only the first three (division-invariant)
        preconditions are checked.

        This is the sole definition of a legal in-place edge, shared by
        ``_determine_in_place`` / ``_build_bound_buffers`` (placement path) and
        ``_determine_in_place_division_invariant`` / ``_build_cd_bound_buffers``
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
            op.name: self._op_inputs_good_for_lx_inplace(op)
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
        lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
        *,
        program: LoopProgram,
    ) -> list[LifetimeBoundBuffer]:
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
        for plan in lx_relayout_plans:
            name = plan.source_name
            if name not in mem_usage:
                continue
            ncores[name] = plan.source_view.num_cores or plan.num_cores
            ncores_reasons.pop(name, None)
            lx_views[name] = plan.source_view
            # Only sources exist in the graph here. Each private destination
            # receives its own view and bound in _append_lx_relayout_destinations.
            # Shared sources keep the largest packed footprint; ordinary buffers
            # keep mem_usage_by_buf's equal-share size unchanged.
            mem_usage[name]["size_per_core"] = max(
                mem_usage[name]["size_per_core"], plan.source_footprint_bytes
            )
            mem_usage[name]["core_div_mismatch"] = False
        t2 = time.perf_counter()
        if timings is not None:
            timings["residency"] += t1 - t0
            timings["mem_usage"] += t2 - t1

        # Divisions are already committed on this path, so a core-division
        # mismatch between a buffer's users is fatal and is checked here.
        planned_lx_buffers = self._planned_lx_buffer_names(lx_relayout_plans)
        reasons = self._residency_reasons(
            graph,
            list(mem_usage),
            division_is_fixed=True,
            uses_by_buffer=uses_by_buffer,
            served_reads=served_reads,
            program=program,
            ncores=ncores,
            ncores_reasons=ncores_reasons,
            planned_lx_buffers=planned_lx_buffers,
            lx_relayout_plans=lx_relayout_plans,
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
        if lx_relayout_plans:
            by_name = {buffer.name: buffer for buffer in buffers}
            for plan in lx_relayout_plans:
                by_name[plan.source_name].lx_relayout_plans.append(plan)
        return buffers

    def _append_lx_relayout_destinations(
        self, graph: GraphLowering, buffers: list[LifetimeBoundBuffer]
    ) -> None:
        operations = flat_view(graph.operations)
        op_index = {op.get_name(): i for i, op in enumerate(operations)}
        entries = []
        invalid = set()
        for source in buffers:
            for plan in source.lx_relayout_plans:
                consumer_ticks = [op_index[name] for name in plan.consumer_names]
                assert all(tick in source.uses for tick in consumer_ticks)
                if source.residency_reason is not None:
                    invalid.add(plan.source_name)
                else:
                    entries.append((source, plan, consumer_ticks))
        if invalid:
            entries = [entry for entry in entries if entry[0].name not in invalid]
            self._clear_lx_relayout_groups(buffers, invalid)
        planned_sources = {source.name for source, _, _ in entries}
        for buffer in buffers:
            buffer.in_place_parents = [
                parent
                for parent in buffer.in_place_parents
                if parent not in planned_sources
            ]
        if not entries:
            return
        # A use ``u`` becomes ``2u + 1`` and a widened bound ``b`` becomes ``2b``;
        # an unwidened bound follows the doubled uses, so take the widening
        # before doubling and rebuild the lifetime from the doubled uses.
        widenings: dict[str, tuple[Optional[int], Optional[int]]] = {}
        for buffer in buffers:
            start, end = _widening(buffer)
            start = None if start is None else 2 * start
            end = None if end is None else 2 * end
            widenings[buffer.name] = (start, end)
            buffer.uses = [2 * use + 1 for use in buffer.uses]
            buffer.lifetime = _with_widening(buffer.uses, start, end)

        # Adjacent half-ticks rely on DSCs within a bundle executing serially;
        # otherwise the allocator's lifetime reuse is unsound beyond relayout too.
        entries_by_source: dict[
            str, list[tuple[LifetimeBoundBuffer, LXRelayoutPlan, list[int]]]
        ] = defaultdict(list)
        for entry in entries:
            entries_by_source[entry[0].name].append(entry)

        for source_entries in entries_by_source.values():
            source = source_entries[0][0]
            original_start, original_end = widenings[source.name]
            transfer_ticks = []
            for _, plan, original_ticks in source_entries:
                consumer_ticks = [2 * tick + 1 for tick in original_ticks]
                transfer_tick = consumer_ticks[0] - 1
                transfer_ticks.append(transfer_tick)
                # TODO(#7152): the source keeps its served_reads after its
                # consumer reads move to the destinations, and the destination
                # prices them flat. This path is unreachable until #7152.
                source.uses = sorted(
                    {use for use in source.uses if use not in consumer_ticks}
                    | {transfer_tick}
                )
                nominal_destination_end = consumer_ticks[-1] + 1
                destination_end = (
                    original_end
                    if original_end is not None
                    and original_end > nominal_destination_end
                    else None
                )
                destination = LifetimeBoundBuffer(
                    plan.destination_name,
                    round_up_to_alignment(
                        plan.destination_footprint_bytes or source.size,
                        _LX_ALLOCATION_GRANULARITY_BYTES,
                    ),
                    [transfer_tick, *consumer_ticks],
                    lifetime=_with_widening(
                        [transfer_tick, *consumer_ticks],
                        original_start,
                        destination_end,
                    ),
                    lx_view=plan.destination_view,
                )
                buffers.insert(buffers.index(source), destination)
                source.paired_with.append(destination)

            # Once relayout owns every later read, the extended lifetime moves
            # from the source to its destinations. A same-view reader after the
            # last transfer still needs the original source through the loop.
            remaining_reads = source.uses[0 if source.first_use_is_read else 1 :]
            if not any(use > max(transfer_ticks) for use in remaining_reads):
                source.lifetime = None
            else:
                # The uses changed (consumer reads moved to the destinations, a
                # transfer read added), so rebuild the lifetime from them.
                source.lifetime = _with_widening(
                    source.uses, original_start, original_end
                )

    def _allocated_lx_relayout_sources(
        self, allocation: Sequence[LifetimeBoundBuffer]
    ) -> set[str]:
        by_name = {buffer.name: buffer for buffer in allocation}
        complete = set()
        for source in allocation:
            if not source.lx_relayout_plans:
                continue
            source_name = source.name
            plans = source.lx_relayout_plans
            destinations = [by_name[plan.destination_name] for plan in plans]
            allocated = [
                buffer.address is not None for buffer in (source, *destinations)
            ]
            assert all(allocated) or not any(allocated), (
                f"paired-buffer group for {source_name} was only partially allocated"
            )
            if not allocated[0]:
                continue
            assert source.address is not None
            assert all(
                destination.address is not None
                and not (
                    source.address < destination.address + destination.size
                    and destination.address < source.address + source.size
                )
                for destination in destinations
            ), f"paired-buffer group for {source_name} has overlapping placements"
            complete.add(source_name)
        return complete

    def _clear_lx_relayout_groups(
        self,
        allocation: Sequence[LifetimeBoundBuffer],
        sources: set[str],
    ) -> None:
        by_name = {buffer.name: buffer for buffer in allocation}
        names = set(sources)
        for source_name in sources:
            source = by_name[source_name]
            names.update(plan.destination_name for plan in source.lx_relayout_plans)
            source.lx_relayout_plans = []
        for buffer in allocation:
            if buffer.name in names:
                buffer.address = None

    def _accepted_plans(
        self, allocation: Sequence[LifetimeBoundBuffer]
    ) -> list[LXRelayoutPlan]:
        by_name = {buffer.name: buffer for buffer in allocation}
        return [
            replace(
                plan,
                source_address=by_name[plan.source_name].address,
                destination_address=by_name[plan.destination_name].address,
            )
            for buffer in allocation
            for plan in buffer.lx_relayout_plans
        ]

    def _log_lx_pinning(self, graph: GraphLowering, reasons: dict) -> None:
        """Log the final LX pinning decision for every op in the graph."""
        # Skip the per-op getattr walk unless DEBUG is on.
        if not logger.isEnabledFor(logging.DEBUG):
            return
        for op in all_ops(graph.operations):
            reason = reasons.get(op.name, "lx")
            logger.debug(
                "lx_pinning: %s (%s) → %s",
                op.name,
                self._get_op_name(op),
                reason,
            )

    def _push_allocation(
        self,
        graph: GraphLowering,
        buffers: Sequence[LifetimeBoundBuffer],
        accepted_lx_relayouts: list[LXRelayoutPlan],
    ):
        """Push the allocation into the code generation. This includes cloning graph inputs and
        graph outputs:

        - A graph input B that is allocated into LX means that it is cloned; call the clone C. The
        downstream users of B are now made to use C. The LX allocation is effectuated by assigning
        it to C.

        - A graph output B that is allocated into LX means that it is cloned; call the clone C.
        Nothing changes for the downstream users. The LX allocation is effectuated by assigning it
        to B itself. The graph is made to have C as its output.

        - A buffer that is neither a graph input nor a graph output gets the LX allocation assigned
        to itself.  If it is a loop carry whose drain plan names a collective, a post-loop clone C
        is also inserted and the collective is made to read C."""
        outputs = set(graph.get_output_names())
        inputs = set(graph.graph_input_names)

        buffer_users = get_buffer_users(graph)
        graph_editor = GraphEditor(graph)
        drain_plans = self._validated_drain_plans
        op_by_name = (
            {op.name: op for op in all_ops(graph.operations)} if drain_plans else {}
        )
        buffers_by_name = {buf.name: buf for buf in buffers} if drain_plans else {}
        # Whether any input clone may be hoisted. Push inserts clones and rewires
        # their readers; it never adds a loop, so a graph with no loop here has
        # none later and no clone can be hoisted.
        graph_has_loops = False
        if any(
            b.address is not None and b.name in inputs and buffer_users[b.name]
            for b in buffers
        ):
            first = LoopProgram(graph)
            graph_has_loops = any(first.loops_of(op) for op in first.ops())
        # The solved buffer that took each input's LX address in place: the
        # hoist asks the allocation, not the graph (#7053).
        handoff = _in_place_handoff_children(buffers, inputs)

        for b in buffers:
            if b.address is None or b.name.startswith("__spyre_lx_relayout__:"):
                continue

            buf = graph.get_buffer(b.name)
            if b.name in inputs:
                # A loop-invariant input clone runs once, before the counted
                # loop its consumers run in, instead of on every trip.
                # A fresh program per clone: the previous clone's push edited
                # the graph.
                hoist_before = None
                users = buffer_users[b.name]
                if users and graph_has_loops:
                    hoist_before = _hoisted_input_clone_entry(
                        graph,
                        b.name,
                        users,
                        program=LoopProgram(graph),
                        handoff_child=handoff.get(b.name),
                    )
                new_buffer = graph_editor.push_allocation_with_clone(
                    buf,
                    buffer_users[b.name],
                    input=True,
                    lx_view=b.lx_view,
                    lower_before=hoist_before,
                )
                if hoist_before is not None:
                    _clear_loop_membership_metadata(new_buffer)
                self._set_one_allocation(new_buffer, b.address, b.lx_view)

            elif b.name in outputs:
                drain_plan = drain_plans.get(b.name)
                if drain_plan is not None:
                    # Post-loop materialization of a resident carry that is
                    # also the graph output.  The plan was validated before the
                    # solve and the solver committed this buffer to LX, so
                    # every fact it relies on must still hold here: a missing
                    # anchor or ownership is an internal error, never a late
                    # fallback that would return the pre-loop value.
                    _assert_drain_plan_committed(
                        graph, b, buffers_by_name, op_by_name, drain_plan
                    )
                    new_buffer = graph_editor.push_allocation_with_clone(
                        buf,
                        [],
                        input=False,
                        private=True,
                        after_fx=drain_plan.loop_origin,
                        lower_anchor=drain_plan.anchor_op,
                    )
                    # Drain-only metadata hygiene: the clone copied the
                    # storage's attributes, but it is neither a loop member nor
                    # a carry.  That the drain's scheduler node is in no loop is
                    # asserted by the captured-order test; here the op-level
                    # absence is exact.
                    _clear_loop_membership_metadata(new_buffer)
                    if drain_plan.collective is not None:
                        # An in-place collective's result is the output: it and
                        # every later access move onto the drain with it.
                        graph_editor.replace_post_loop_accesses(
                            drain_plan.post_loop_accesses, b.name, new_buffer
                        )
                else:
                    new_buffer = graph_editor.push_allocation_with_clone(
                        buf, buffer_users[b.name], input=False
                    )
                self._set_one_allocation(buf, b.address, b.lx_view)
                graph_editor.change_graph_output(buf, new_buffer)

            else:
                accesses = self._collective_output_stages.get(b.name)
                if accesses is not None:
                    # The result has private, disjoint frontend storage. Keep
                    # the collective's required HBM operand and its mutation
                    # on a separate ordinary clone with identical addressing.
                    # The in-place result lives in that operand, so the wait
                    # and every later reader move onto the clone too.
                    drained = graph_editor.push_allocation_with_clone(
                        buf,
                        list(accesses),
                        input=False,
                        private=True,
                        lower_anchor=buf,
                    )
                    graph_editor.replace_post_loop_accesses(accesses, b.name, drained)
                drain_plan = drain_plans.get(b.name)
                if drain_plan is not None and drain_plan.collective is not None:
                    # The collective needs an HBM operand: give it a post-loop
                    # copy of the resident carry, exactly like the graph-output
                    # drain above, and leave the carry itself in LX.
                    _assert_drain_plan_committed(
                        graph, b, buffers_by_name, op_by_name, drain_plan
                    )
                    drained = graph_editor.push_allocation_with_clone(
                        buf,
                        [],
                        input=False,
                        private=True,
                        after_fx=drain_plan.loop_origin,
                        lower_anchor=drain_plan.anchor_op,
                    )
                    _clear_loop_membership_metadata(drained)
                    graph_editor.replace_post_loop_accesses(
                        drain_plan.post_loop_accesses, b.name, drained
                    )
                self._set_one_allocation(buf, b.address, b.lx_view)

        # Keep graph mutation last and in pre-scheduling: solver retries require
        # the original graph, and post-grad no-op elimination has already run.
        materialize_lx_relayouts(graph, accepted_lx_relayouts)

    def _set_one_allocation(
        self,
        buf: TensorBox | ComputedBuffer,
        address: int,
        lx_view: PerCoreView | None,
    ) -> None:
        if lx_view is None:
            raise RuntimeError(
                f"LX placement for {buf.get_name()} has no accepted physical ownership"
            )
        layout = buf.get_layout()
        layout.allocation["lx"] = address
        layout.lx_view = lx_view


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


def _is_cpu_host_buffer(op: Operation) -> bool:
    """True for a ComputedBuffer that is not on the Spyre device.

    CPU/host buffers participate in the joint division map (as producers or
    consumers in the slicing-match) but never reside in LX and are never
    re-sliced, so they keep their committed division.
    """
    if not isinstance(op, ComputedBuffer):
        return False
    layout = op.maybe_get_layout()
    return layout is None or layout.device.type != DEVICE_NAME


def _is_windowed_pool(op: Operation) -> bool:
    """True for a windowed pool (avgpoolfwd) reduction op.

    Its output spatial split cannot be re-chosen by the joint solver without
    risking a mis-addressed per-core input; see the pin in ``_division_map``.
    """
    return (
        isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type in POOL_OPS
    )


def _is_indirect_access_op(op: Operation) -> bool:
    """True for a gather (``index``) or scatter (``index_put``) op.

    An indirect op accesses one operand through a runtime index
    (``IndirectAccess``): a gather reads ``src[idx]``, a scatter writes
    ``dest[idx]``. The work-division pass parallelizes these on the index-entry
    dim and never on the shared table/destination data dim (splitting the shared
    base is silently wrong). The joint solver does not preserve that split: a
    scatter's entry dim reaches ``_core_division`` as a reduction split (write
    coeff 0 through IndirectAccess) which the solver then avoids, and a gather's
    entry split is a plain tie the memory-only objective breaks toward a single
    core -- both drop the multicore entry-dim parallelism. Pin every indirect op
    to its fixed (work-division) division so co-optimization keeps the entry
    split, mirroring the keep_by_index pin. Correctness is unchanged either way
    (the shared data dim is never split); this restores the expected parallelism.
    """
    return isinstance(op, ComputedBuffer) and bool(indirect_info_from_op(op).markers)


def _reads_offset_slice(op: Operation) -> bool:
    """True for an op that reads an input at a constant (slice) offset.

    A sliced read -- ``exp(x[:, :, 32:96])`` reads its operand at index
    ``... + 32`` -- carries a non-zero constant term in the read index.
    Splitting the sliced dim across cores mis-addresses the per-core slice: the
    sliced dim is a non-stick device coordinate offset into a wider operand dim
    (``d2 + 32`` into a 128-wide dim in the restickified operand), so a per-core
    sub-range lands at a span the DSM read address cannot express -- silent ~44%
    error on ``exp(x[:, :, 32:96])`` over 128x192x256. The work-division pass
    picks a safe division for these ops (it never split the offset dim); the
    joint solver does, so pin the op to that fixed division, mirroring the
    keep_by_index pin. Correctness is unchanged (the fixed division is what the
    non-co-optimized path uses); only the offending split is removed. Blocking
    the offset dim alone is not enough -- it forces the solver onto a different
    unsafe split for a sliced reduction -- so the whole op is pinned. Indirect
    (data-dependent) offsets are handled by ``_is_indirect_access_op``.

    Shares ``dep_has_constant_offset`` with ``_writes_at_constant_offset``, the
    write-side detector behind ``ops_in_offset_mutation_component``: both ask the
    same question of a dep, so they must answer it the same way (in particular,
    per-core/coarse-tile shifts are symbolic and are not offsets).
    """
    if not isinstance(op, ComputedBuffer):
        return False
    return any(dep_has_constant_offset(dep) for dep in op_read_writes(op).reads)


def _fused_layout_group_ops(
    graph: GraphLowering, seed_reasons: dict[str, str]
) -> dict[str, str]:
    """Map each op in a fused layout group to the pin reason of its seed.

    ``seed_reasons`` maps a seed reduction type to the reason string reported
    when its group is pinned; every op in that seed's group inherits it.

    A group is one seed reduction plus the input producers it reads (one hop
    back) and the consumers of its output (one hop forward): the tightly coupled
    neighbours the work-division pass slices into a single mutually compatible
    per-core division. The joint solver, free to divide each op independently,
    can hand the group's members incompatible divisions and corrupt the shared
    per-core addressing/scheduling, so the caller pins the whole group to its
    fixed (work-division) division (except an fp8 consumer that
    :meth:`CoOptimizingAllocator._seed_aligned_division` aligns to its matmul).
    Two op kinds need this identical treatment:

    * ``keepbyindex`` / ``maskbyindex`` reproduce a fragile multi-stick search
      layout that its
      input restickifies and output clones carry too; an output clone splitting
      the search axis while the reduction keeps it whole drops the second search
      stick's kept values (silently wrong, ~2-3% of a 6x17x4x128 dim-3
      keep_by_index). Its own unsafe splits are separately blocked by
      ``keep_by_index_search_adjacent_blocked_vars``.
    * ``batchmatmulfp8`` fuses the fp8 quantize of its operands and the
      dequant/bias of its output into one SDSC bundle; leaving the matmul
      single-core-in-LX (``{}``) while its operands split aborts DeepTools L3
      scheduling (``distributeElemArrToTemporalLoops: Not enough elements to
      distribute``, a 4x128 @ 128x1024 fp8 scaled_mm). Only the fused neighbours
      need it -- the quantize chain feeding the operand producers is a separate
      bundle -- and a plain fp16 batchmatmul (no fused quantize) is not seeded.

    Both seeds are scanned in one pass, so adding a seed costs no extra graph
    walk.
    """
    seeds = [
        op
        for op in all_ops(graph.operations)
        if isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type in seed_reasons
    ]
    if not seeds:
        return {}
    # Reason per seed name, so producers and consumers inherit it below.
    reason_of_seed = {op.name: seed_reasons[op.data.reduction_type] for op in seeds}
    group: dict[str, str] = dict(reason_of_seed)
    # Producers of each seed's input buffers (restickifies / fp8 quantize).
    for seed in seeds:
        for dep in op_read_writes(seed).reads:
            if isinstance(dep, MemoryDep):
                group.setdefault(dep.name, reason_of_seed[seed.name])
    # Consumers of any seed output (output clones / dequant / bias-add).
    for op in all_ops(graph.operations):
        if not isinstance(op, ComputedBuffer):
            continue
        for dep in op_read_writes(op).reads:
            if isinstance(dep, MemoryDep) and dep.name in reason_of_seed:
                group.setdefault(op.name, reason_of_seed[dep.name])
                break
    return group


def _fp8_matmul_consumer_seeds(graph: GraphLowering) -> dict[str, list[Operation]]:
    """Map each op that reads a ``batchmatmulfp8`` output to the seeds it reads.

    These are the one-hop consumers of :func:`_fused_layout_group_ops`'s fp8
    groups, minus any op whose own output an fp8 seed reads: that op is also an
    operand producer of that seed, and operand producers keep their pin.
    """
    seeds = {
        op.get_name(): op
        for op in all_ops(graph.operations)
        if isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type == BATCH_MATMUL_FP8_OP
    }
    if not seeds:
        return {}
    seed_inputs = {
        dep.name
        for seed in seeds.values()
        for dep in op_read_writes(seed).reads
        if isinstance(dep, MemoryDep)
    }
    result: dict[str, list[Operation]] = {}
    for op in all_ops(graph.operations):
        if (
            not isinstance(op, ComputedBuffer)
            or op.get_name() in seeds
            or op.get_name() in seed_inputs
        ):
            continue
        read: dict[str, Operation] = {}
        for dep in op_read_writes(op).reads:
            if isinstance(dep, MemoryDep) and dep.name in seeds:
                read.setdefault(dep.name, seeds[dep.name])
        if read:
            result[op.get_name()] = list(read.values())
    return result


class _DivisionPins:
    """Which ops the joint solve must keep at their fixed core division, and why.

    The joint solve normally picks each op's core split itself. For some ops any
    split other than the one work division gives them is wrong code or a
    scheduling hazard, so the solve keeps that one: the op is pinned.
    ``reason(op)`` says why an op is pinned, or returns ``None`` when the solve
    may pick its split. ``_division_map`` gives a pinned op its fixed division as
    its only candidate, and the span-overflow menu filter
    (``coarse_tiling._op_refusal``) gives a pinned op no tiling, since the solve
    cannot tile an op it must keep at the fixed division of the untiled op.

    Each guard detects a distinct wrong-code or scheduling hazard the joint
    solver would hit by re-slicing the op, and all share the one remedy: keep
    the fixed division. A resolved user work_div hint takes the same remedy,
    last so a hazard guard's reason is the one logged: work division already
    committed the hint, and the pin is whole-op, so unhinted dims keep their
    committed split of 1. When work division was left to the solve, a pin
    divides the op first (``_upstream_core_division``).
    """

    FP8_GROUP = "fp8 matmul layout group"

    def __init__(
        self, graph: GraphLowering, *, allow_deferred_read_candidates: bool
    ) -> None:
        self._graph = graph
        self._allow_deferred_read_candidates = allow_deferred_read_candidates
        self._offset_mutation_ops = ops_in_offset_mutation_component(graph)
        self._layout_group_reason = _fused_layout_group_ops(
            graph,
            {
                KEEP_BY_INDEX_OP: "keep_by_index layout group",
                MASK_BY_INDEX_OP: "mask_by_index layout group",
                BATCH_MATMUL_FP8_OP: self.FP8_GROUP,
            },
        )

    def reason(self, op: Operation) -> Optional[str]:
        if _is_cpu_host_buffer(op):
            return "cpu/host buffer"
        if op.name in self._offset_mutation_ops:
            return "offset mutation forward closure"
        if _is_windowed_pool(op):
            return "windowed pool"
        if op.name in self._layout_group_reason:
            return self._layout_group_reason[op.name]
        if _is_indirect_access_op(op):
            return "indirect access entry split"
        if _reads_offset_slice(op):
            return "offset slice read"
        if (
            is_restickify_op(op, self._graph)
            and hasattr(op, "_read_copy_elision_record")
            and not (
                self._allow_deferred_read_candidates
                and config.read_copy_elision
                and isinstance(op._read_copy_elision_record, ReadCopyElisionRecord)
            )
        ):
            # The preparation path may provisionally enumerate ordinary
            # legal candidates, but retains them only after proving and
            # pricing the direct read in the actual allocation context.
            # Other callers and unrecognized records keep the fixed pin.
            return "deferred direct graph-input read"
        if isinstance(op, ComputedBuffer) and getattr(op, "shard_pinned_splits", None):
            return "shard plan"
        if (
            not config.ignore_work_division_hints
            and isinstance(op, ComputedBuffer)
            and has_resolved_work_div_hint(op)
        ):
            return "user work_div hint"
        return None


def _fixed_core_division(op: Operation) -> CoreDivisionAndTiling:
    """The op's committed symbol-keyed division, or a one-core division."""
    ownership = getattr(op, "iteration_space_ownership", None)
    return _core_division(op, ownership.work_slices if ownership is not None else {})


def _upstream_core_division(
    graph: GraphLowering | None, op: Operation
) -> CoreDivisionAndTiling:
    """:func:`_fixed_core_division`, for a pin.

    When work division was left to the joint solve (``defer_work_division``),
    ``op`` has no split from it yet, so divide it first: a pinned op keeps the
    split work division would have committed. Without ``graph``, nothing is
    divided.
    """
    if graph is not None:
        divide_deferred_op(graph, op)
    return _fixed_core_division(op)


def _legal_fixed_division(
    op: Operation, fixed: list[CoreDivisionAndTiling], reason: str
) -> list[CoreDivisionAndTiling]:
    """Return upstream division when it satisfies hard constraints."""
    division = fixed[0]
    if not isinstance(op, ComputedBuffer) or _split_option_is_legal(
        op, division.splits
    ):
        logger.debug("keep upstream division for %s: %s", op.name, reason)
        return fixed
    raise Unsupported(_hard_domain_violation(op, division.splits, division, "fixed"))


def _split_option_is_legal(op: Operation, splits: dict[sympy.Symbol, int]) -> bool:
    """Return whether symbol-keyed splits satisfy hard domains."""
    return not isinstance(op, ComputedBuffer) or work_division_splits_are_legal(
        op, splits
    )


def _hard_domain_violation(
    op: Operation,
    splits: dict[sympy.Symbol, int],
    division: Optional[CoreDivisionAndTiling],
    split_kind: str = "chosen",
) -> str:
    """The ``Unsupported`` message for ``splits`` failing ``op``'s hard domains."""
    assert isinstance(op, ComputedBuffer), "only a ComputedBuffer has hard domains"
    ctx = work_division_context_for_op(op)
    assert ctx is not None, "an op with no context passes every hard domain"
    failed = []
    if not ctx.obeys_op_constraints(splits):
        failed.append("op constraints")
    if not ctx.meets_span_floors(splits):
        failed.append(f"span floors {ctx.span_min_splits}")
    if not ctx.representable_by_index_coeff(splits):
        failed.append("scheduler coefficient-keyed transport")
    chosen = (
        f"division {division.label}, tiling {division.tiling.label}, "
        if division is not None
        else ""
    )
    return (
        f"{op.name}: {split_kind} split {splits} violates hard domain "
        f"(fails {' and '.join(failed)}; {chosen}"
        f"ranges {[str(r) for r in op.data.ranges]})"
    )


def _legal_split_options(
    op: Operation, options: Iterable[dict[sympy.Symbol, int]]
) -> list[dict[sympy.Symbol, int]]:
    """Return stick-valid candidates satisfying hard work-division domains."""
    return [
        option
        for option in options
        if _split_fits_sticks(op, option) and _split_option_is_legal(op, option)
    ]


DEFAULT_VARIANT_CAP = 6
# Try larger batch factors first. Keeping more of the batch axis whole offers
# the same reconciliation benefit with fewer co-optimization candidates.
_FACTORED_B_FACTORS: tuple[int, ...] = (8, 4, 2)


def _seed_splits(op: Operation) -> dict[sympy.Symbol, int]:
    ownership = getattr(op, "iteration_space_ownership", None)
    seed = ownership.work_slices if ownership is not None else span_floors(op)
    return {sym: int(seed.get(sym, 1)) for sym in iteration_space_from_op(op)}


def _output_stride_to_device_size(op: Operation) -> dict[int, int]:
    """Map each output host stride to the device size of the device dim it lands on.

    A stickified host dim decomposes into an outer-stick dim (size = stick count)
    at stride ``stick_host_stride * elems_per_stick`` and a within-stick dim at
    stride ``stick_host_stride``; sticks are atomic, so a split on that host dim
    uses the outer-stick dim. Keying by stride lets a caller look up the true
    splittable size for an output dim by its coefficient in the write index.
    (Mirrors _per_core_view_on_buf's stride→device-dim placement.)
    """
    layout = op.layout
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        # In-place mutations keep the mutation wrapper at pre-scheduler time;
        # the committed device layout lives on the mutation target.
        layout = layout.real_layout()
    dev_layout = layout.device_layout
    device_size = dev_layout.device_size
    stride_map = dev_layout.stride_map
    elems_per_stick = dev_layout.device_dtype.elems_per_stick()
    stride_to_size: dict[int, int] = {}
    for i, s in enumerate(stride_map):
        if s <= 0:  # sentinel for collapsed / broadcast dims
            continue
        if s not in stride_to_size or device_size[i] != 1:
            stride_to_size[s] = device_size[i]
    # A single-dim stick is bound by its outer-stick count. A multi-dim stick
    # keeps each stick dim's own device size instead.
    single_dim_stick = len(stick_dims_from_size(device_size, elems_per_stick)) <= 1
    if stride_map[-1] > 0 and single_dim_stick:
        stride_to_size[stride_map[-1]] = stride_to_size.get(
            stride_map[-1] * elems_per_stick, 1
        )
    return stride_to_size


def _split_fits_sticks(op: Operation, splits: dict[sympy.Symbol, int]) -> bool:
    """True if every output split divides its physical device dimension.

    A split factor must divide the device dimension it lands on. For the
    stickified host dimension that is the outer-stick count, not the element
    extent: an extent of 128 with 64 elements per stick has only two splittable
    sticks. Reduction-only symbols are absent from the write index and are not
    constrained here; work-division bounds those separately.

    A positive-coefficient output symbol with no device-stride entry is
    unplaceable (for example, a collapsed or broadcast dimension), so reject it
    rather than relying on modulo arithmetic with a missing size.
    """
    layout = op.layout
    if isinstance(layout, MutationLayoutSHOULDREMOVE):
        layout = layout.real_layout()
    # CPU ComputedBuffers participate in the joint division map but never in LX
    # placement. They have no device geometry to validate against.
    if not isinstance(layout, FixedTiledLayout):
        return True
    write = next(iter(op_read_writes(op).writes), None)
    if write is None:
        return False
    sizes = _output_stride_to_device_size(op)
    for sym, factor in splits.items():
        stride = concretize_expr(write.index.coeff(sym))
        size = sizes.get(stride, 0)
        if factor > 1 and stride and (not size or size % factor):
            return False
    return True


def _output_axis_symbols(
    write: sympy.Expr, iter_syms: dict[sympy.Symbol, sympy.Expr]
) -> dict[int, sympy.Symbol]:
    """Map each output stride in ``write`` to the iteration symbol it scales.

    Only iteration symbols are axes. Under dynamic shapes the index also carries
    size symbols (``d0*s20 + d1``), whose coefficients are loop variables rather
    than strides, so ``write.free_symbols`` cannot be used directly.
    """
    return {
        concretize_expr(write.coeff(sym)): sym
        for sym in iter_syms
        if sym in write.free_symbols
    }


def _matmul_axis_parse(op: Operation) -> dict[str, tuple[sympy.Symbol, int, int]]:
    """Parse a matmul into ``{B|M|N|K: (symbol, extent, seed_factor)}``.

    Output symbols sorted by ascending write-index stride are N, M, B (with B
    absent for 2D matmuls); the symbol added by a read index is K. Output
    extents come from stick-aware device geometry, so generated split factors
    divide stick counts rather than element extents. The returned symbols and
    factors remain local and symbol-keyed.
    """
    rw = op_read_writes(op)
    write = next(iter(rw.writes)).index
    read = next((dep.index for dep in rw.reads), write)
    iter_syms = iteration_space_from_op(op)
    out_syms = _output_axis_symbols(write, iter_syms)
    k_syms = {sym for sym in iter_syms if sym in read.free_symbols}
    k_syms -= write.free_symbols
    if not k_syms:
        raise ValueError(f"matmul {op.get_name()} has no reduction axis")
    sizes = _output_stride_to_device_size(op)
    seed = _seed_splits(op)
    roles: dict[str, tuple[sympy.Symbol, int, int]] = {}
    for role, stride in zip(("N", "M", "B"), sorted(out_syms)):
        sym = out_syms[stride]
        roles[role] = (sym, sizes[stride], seed[sym])
    k_sym = min(k_syms, key=str)
    roles["K"] = (
        k_sym,
        concretize_expr(iter_syms[k_sym]),
        seed[k_sym],
    )
    return roles


def _bm_axes_from_roles(
    roles: dict[str, tuple[sympy.Symbol, int, int]],
) -> tuple[tuple[sympy.Symbol, int], tuple[sympy.Symbol, int]] | None:
    """Return B/M ``(symbol, extent)`` pairs, or ``None`` when either is absent."""
    b, m = roles.get("B"), roles.get("M")
    return ((b[0], b[1]), (m[0], m[1])) if b is not None and m is not None else None


def _reduction_bm_axes(
    op: Operation,
) -> tuple[tuple[sympy.Symbol, int], tuple[sympy.Symbol, int]] | None:
    """Return stick-aware B/M output axes for a non-matmul reduction.

    A reduction over N keeps B and M in its write. As in
    :func:`_matmul_axis_parse`, the largest output stride is B and the next is
    M. Reductions with fewer than two output axes cannot use this factorization.
    """
    write = next(iter(op_read_writes(op).writes)).index
    out_syms = _output_axis_symbols(write, iteration_space_from_op(op))
    if len(out_syms) < 2:
        return None
    m_stride, b_stride = sorted(out_syms)[-2:]
    sizes = _output_stride_to_device_size(op)
    return (out_syms[b_stride], sizes[b_stride]), (out_syms[m_stride], sizes[m_stride])


def _factored_bm_splits(
    bm_axes: tuple[tuple[sympy.Symbol, int], tuple[sympy.Symbol, int]] | None,
) -> list[dict[sympy.Symbol, int]]:
    """Offer at most one largest-B full-core B/M factorization.

    Smaller B factors do not add a useful reconciliation option but multiply the
    co-optimization search space. An empty result means B/M is absent or no
    factorization divides both stick-aware extents.
    """
    if bm_axes is None:
        return []
    (b_sym, b_size), (m_sym, m_size) = bm_axes
    for b_factor in _FACTORED_B_FACTORS:
        m_factor = config.sencores // b_factor
        if (
            b_factor * m_factor == config.sencores
            and b_size % b_factor == 0
            and m_size % m_factor == 0
        ):
            return [{b_sym: b_factor, m_sym: m_factor}]
    return []


def _candidate_key(splits: dict[sympy.Symbol, int]) -> tuple[tuple[str, int], ...]:
    """Return a stable, symbol-orderable deduplication key for one candidate."""
    return tuple(sorted(((str(sym), factor) for sym, factor in splits.items())))


def _output_profile(op: Operation, splits: dict[sympy.Symbol, int]) -> dict[int, int]:
    """Project output splits onto physical strides for cross-operation transfer.

    This is temporary candidate-generation metadata only; callers immediately
    reconstruct a symbol-keyed candidate for the target operation.
    """
    write = next(iter(op_read_writes(op).writes)).index
    return {
        concretize_expr(write.coeff(sym)): factor
        for sym, factor in splits.items()
        if factor > 1 and write.coeff(sym) != 0
    }


def _from_output_profile(
    op: Operation, profile: dict[int, int]
) -> dict[sympy.Symbol, int]:
    """Apply a transient physical output profile as a symbol-keyed candidate."""
    write = next(iter(op_read_writes(op).writes)).index
    return {
        sym: profile.get(concretize_expr(write.coeff(sym)), 1)
        if write.coeff(sym) != 0
        else 1
        for sym in iteration_space_from_op(op)
    }


def _find_distinct_matmul_splits(
    ops: list[Operation],
) -> tuple[tuple[dict[int, int], ...], tuple[dict[str, int], ...]]:
    """Collect distinct physical profiles and B/M/N/K factors from matmul seeds.

    Profiles let intervening pointwise operations offer a matching output
    division. Role factors let another matmul transfer a split despite using
    different local iteration symbols. Both are transient inputs to candidate
    generation; committed divisions remain symbol-keyed.
    """
    profiles: list[dict[int, int]] = []
    roles: list[dict[str, int]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for op in ops:
        if not _is_matmul_op(op):
            continue
        parsed = _matmul_axis_parse(op)
        candidates = [_output_profile(op, _seed_splits(op))]
        candidates += [
            _output_profile(op, candidate)
            for candidate in _factored_bm_splits(_bm_axes_from_roles(parsed))
        ]
        for profile in candidates:
            key = tuple(sorted(profile.items()))
            if profile and key not in seen:
                seen.add(key)
                profiles.append(profile)
        if candidates[0]:
            roles.append(
                {role: factor for role, (_sym, _size, factor) in parsed.items()}
            )
    return tuple(profiles), tuple(roles)


def _check_and_add_matmul_options(
    op: Operation,
    seed: dict[sympy.Symbol, int],
    matmul_roles: tuple[dict[str, int], ...],
) -> list[dict[sympy.Symbol, int]]:
    """Offer seed, cross-matmul, and factored B/M candidates for ``op``.

    Work distribution may choose incompatible splits for two matmuls joined by
    pointwise/reduction operations. Transferring each source's B/M/N/K factors
    gives the co-optimizer a chance to choose a compatible assignment. Missing
    roles or non-divisible extents default to one; view matching later rejects
    candidates that cannot share a physical buffer view.
    """
    parsed = _matmul_axis_parse(op)
    options = {_candidate_key(seed): seed}
    for source in matmul_roles:
        candidate = dict.fromkeys(iteration_space_from_op(op), 1)
        for role, (sym, extent, _factor) in parsed.items():
            factor = source.get(role, 1)
            candidate[sym] = factor if factor > 1 and extent % factor == 0 else 1
        options.setdefault(_candidate_key(candidate), candidate)
    for candidate in _factored_bm_splits(_bm_axes_from_roles(parsed)):
        full_candidate = {sym: 1 for sym in iteration_space_from_op(op)}
        full_candidate.update(candidate)
        options.setdefault(_candidate_key(full_candidate), full_candidate)
    return _legal_split_options(op, options.values())


def _enum_split_options(
    op: Operation,
    extra_profiles: tuple[dict[int, int], ...] = (),
    matmul_roles: tuple[dict[str, int], ...] = (),
) -> list[dict[sympy.Symbol, int]]:
    """Enumerate symbol-keyed candidates for the pruned co-optimization path.

    Matmuls use role transfer plus B/M factorizations. Other reductions offer
    B/M factorizations only because their reduction axis is fixed. Pointwise
    ops can move a single output split to another divisible output axis and can
    adopt a matmul's transient physical output profile. The seed is always kept;
    non-seed candidates must fit physical stick geometry.
    """
    seed = _seed_splits(op)
    is_computed = isinstance(op, ComputedBuffer)
    is_reduction = is_computed and isinstance(op.data, Reduction)
    is_matmul = is_reduction and _is_matmul_op(op)
    seed_profile = _output_profile(op, seed)
    if is_matmul and matmul_roles:
        return _check_and_add_matmul_options(op, seed, matmul_roles)
    if is_reduction:
        if not seed_profile:
            return [seed]
        options = {_candidate_key(seed): seed}
        for candidate in _factored_bm_splits(_reduction_bm_axes(op)):
            full_candidate = dict.fromkeys(iteration_space_from_op(op), 1)
            full_candidate.update(candidate)
            options.setdefault(_candidate_key(full_candidate), full_candidate)
        return _legal_split_options(op, options.values())
    if not is_computed or not seed_profile:
        return [seed]

    write = next(iter(op_read_writes(op).writes)).index
    sliced = [
        sym for sym, factor in seed.items() if factor > 1 and write.coeff(sym) != 0
    ]
    options = {_candidate_key(seed): seed}
    if len(sliced) == 1:
        source = sliced[0]
        factor = seed[source]
        # TODO(#741): host extents. An axis whose padded extent divides by
        # ``factor`` but whose host extent does not is never offered.
        for sym, extent in iteration_space_from_op(op).items():
            if (
                sym is not source
                and write.coeff(sym) != 0
                and (size := concretize_expr(extent)) > 1
                and size % factor == 0
            ):
                candidate = dict(seed)
                candidate[source], candidate[sym] = 1, factor
                options.setdefault(_candidate_key(candidate), candidate)
                if len(options) >= DEFAULT_VARIANT_CAP:
                    break
    for profile in extra_profiles:
        candidate = _from_output_profile(op, profile)
        options.setdefault(_candidate_key(candidate), candidate)
    return _legal_split_options(op, options.values())


def _op_read_span_is_evaluable(op: Operation) -> bool:
    """True when the read-distance filter can compute concrete post-tile spans.

    The span math needs a ``ComputedBuffer`` with a ``FixedTiledLayout`` whose
    ``device_layout`` is fully static (integer sizes, strides, stride map, stick
    size). For anything else -- a symbolic shape, a layout without
    ``device_layout`` -- the filter cannot prove a violation, so it leaves the
    option set untouched (fail open) rather than dropping candidates it cannot
    evaluate.
    """
    from torch_spyre._inductor.wsr.span_overflow_hint_analysis import (
        _layout_has_static_span_metadata,
    )

    if not isinstance(op, ComputedBuffer):
        return False
    try:
        layout = op.get_layout()
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False
    if getattr(layout, "device_layout", None) is None:
        return False
    try:
        return _layout_has_static_span_metadata(layout)
    except (AttributeError, TypeError, ValueError):
        return False


def _spec_within_read_distance(
    op: ComputedBuffer, spec: TileSpec, max_cores: int
) -> bool:
    """True when tiling ``op`` by ``spec`` keeps every per-core read span within
    ``MAX_SPAN_BYTES`` (the MVLOC read-distance limit).

    Reuses ``_remaining_span_candidates_after_tile`` -- the post-tile span
    validator the span-overflow planner uses -- so a candidate is admitted only
    when it leaves no overflowing span, exactly as ``_search_min_cost_tile_plan``
    requires. The untiled ``spec`` (no axes) validates the op's own full-size
    read, so an op whose untiled read already overflows fails here.

    ``max_cores`` matches the planner's ``config.sencores`` gate, so the two
    agree on what "fits". Fails open: any evaluation error (e.g. a post-tile
    layout that cannot be reconstructed for this candidate) keeps the spec
    rather than dropping a possibly-valid tiling.

    The validator divides exactly, so a spec whose count does not divide an
    output range (#741 stage 2) is judged by the untiled op instead. That is
    sound: each tile runs the op's indices over an extent of ``ceil(N /
    count)``, at most the untiled op's ``N``, through the same strides, so
    none of its reads spans further than the untiled op's (a tile's offset,
    the last one's into padding included, moves where a read starts, not how
    far it reaches), and it writes a smaller buffer of its own, so no span
    grows. An uneven count is therefore never offered to relieve a span, only
    to shrink a working set.
    """
    from torch_spyre._inductor.wsr.span_overflow_hint_analysis import (
        _remaining_span_candidates_after_tile,
    )

    if any(
        not axis.is_reduction
        and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
        for axis in spec.axes
    ):
        return _spec_within_read_distance(op, TileSpec(), max_cores)

    split_by_host_dim = {
        axis.host_dim: axis.count for axis in spec.axes if not axis.is_reduction
    }
    k_split = next((axis.count for axis in spec.axes if axis.is_reduction), None)
    try:
        remaining = _remaining_span_candidates_after_tile(
            op, max_cores, split_by_host_dim, k_split=k_split
        )
    except (
        Unsupported,
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
    ):
        return True
    return not remaining


def _drop_read_distance_violations(
    op: Operation, options: list[TileSpec], max_cores: int
) -> list[TileSpec]:
    """Drop every discovered tiling whose per-core span exceeds the read-distance
    limit, raising ``Unsupported`` when none fit.

    The CP-SAT discovery path (``auto_coarse_tiling``) enumerates tilings with no
    span term in its cost model, so a chosen ``TileSpec`` is never otherwise
    checked against ``MAX_SPAN_BYTES``. This applies the span-overflow planner's
    own gate to the discovered option set: a coarse tiling only shrinks a
    per-core span, so an op under no pressure loses nothing, but the untiled
    option (and any tiling that fails to bring an overflowing read back under the
    limit) is removed for an op whose full-size read overflows -- the solve is
    then forced to pick a tiling that fits. When *no* candidate satisfies the
    limit it raises rather than returning an empty set, matching
    ``_search_min_cost_tile_plan``: an op that cannot be tiled to fit must abort,
    not fall through to an over-span plan.

    Ops whose span is not statically evaluable are returned unchanged (fail
    open): the filter only drops what it can prove violates the limit.
    """
    if not _op_read_span_is_evaluable(op):
        return options
    surviving = [
        spec for spec in options if _spec_within_read_distance(op, spec, max_cores)
    ]
    if not surviving:
        from torch_spyre._inductor.work_division import MAX_SPAN_BYTES

        raise Unsupported(
            f"Cannot tile {op.get_name()}: no discovered coarse tiling keeps the "
            "per-core read span within the read-distance limit of "
            f"{MAX_SPAN_BYTES / (1024**2):.3f} MB; the untiled read and every "
            "candidate tiling overflow it."
        )
    return surviving


def _intern_view_group(groups: dict[object, int], view: PerCoreView) -> int:
    """Group index of ``view`` among ``groups``, keyed by physical ownership.

    A dict keyed on ``PerCoreView`` interns by structural equality, so two slot
    spellings of one partition (``core_id`` and ``core_id % 4`` over four cores)
    would become two groups and the solver would price two shuffles where one
    copy serves both consumers. ``groups`` is keyed by the view's
    :attr:`~PerCoreView.partition_key` instead, which every spelling of one
    partition shares, so the lookup agrees with ``same_partition``.
    """
    key: object = view.partition_key
    if key is None:
        # Matches no view, not even an identical one: a group of its own.
        key = object()
    index = groups.get(key)
    if index is None:
        index = len(groups)
        groups[key] = index
    return index


def commit_divisions(
    graph: GraphLowering,
    allocation: Sequence[CoreDivisionBuffer],
) -> None:
    """Commit the solver's chosen symbol-keyed division onto every op.

    The solver optimizes a core division for all buffers, not just resident
    ones: a resident producer and its consumers are pinned by
    ``_CoreDivisionBufferWithCpVars.constrain_residency`` to one shared
    slicing (so those commits are mutually consistent), while a spilled
    buffer is free of that gate -- its accesses round-trip through HBM,
    which re-slices on load -- so it takes its most parallel candidate.
    Committing the spilled buffers' divisions too lets the joint solve
    optimize work division across the whole graph, not only the LX-resident
    region.

    Runs on the tiled graph, where ``planned_splits`` restates each
    division. One it cannot restate raises ``Unsupported``, not
    ``SolveError``: the tilings are already applied, so the placement
    fallback in ``scratchpad_planning`` would replan a graph it did not
    see.

    An op whose work division was left to this solve (``defer_work_division``)
    counts as divided by the work-division pass: committing here decides it.
    """
    splits, violations = planned_splits(graph, allocation)
    if violations:
        raise Unsupported("; ".join(violations))
    chosen = {
        buf.name: buf.core_divisions[buf.chosen_division]
        for buf in allocation
        if buf.chosen_division is not None
    }
    deferred = deferred_work_division(graph)
    commits: list[tuple[Operation, dict[sympy.Symbol, int]]] = []
    for op in all_ops(graph.operations):
        op_splits = splits.get(op.name)
        if op_splits is None:
            continue
        if not hasattr(op, "iteration_space_ownership") and op.name not in deferred:
            # The guard (#4062) means "only refine a division the
            # work-division pass established", and its real subjects are the
            # fallback ops (SpyreConstantFallback / SpyreEmptyFallback):
            # they carry no iteration space to own, and the solver leaves
            # their splits empty, so both tests below skip them.
            #
            # An op ``apply_tilings`` synthesises is a different case. It
            # is created *after* the work-division pass, so it was never
            # offered ownership -- not deliberately denied it. A cut's copy
            # has to read the tile as its producer slices it, so mint
            # ownership for it and let the division land.
            if not isinstance(op, ComputedBuffer) or not op_splits:
                continue
        # The solve judged a tiled op's division with
        # WorkDivisionContext.is_legal before choosing it: hard domains and
        # span floors in the per-tile frame it predicted for the tiling, and
        # the scheduler transport on the op's full frame. Do not re-check it
        # on the resized ranges of the op the apply built.
        if not getattr(
            op, JOINT_TILING_AND_DIVISION_ATTR, False
        ) and not _split_option_is_legal(op, op_splits):
            raise Unsupported(
                _hard_domain_violation(op, op_splits, chosen.get(op.name))
            )
        commits.append((op, op_splits))
    for op, op_splits in commits:
        commit_iteration_space_ownership(op, op_splits)
        deferred.discard(op.name)


def _uneven_tile_sizes(
    op: ComputedBuffer, buffer: CoreDivisionBuffer
) -> dict[TileSpec, int]:
    """``CoreDivisionBuffer.tile_sizes`` for ``op``'s output: the device bytes
    of one tile under each tiling the solve may choose -- one on the menu, or
    one the SA co-optimizer may generate from the division space -- whose count
    does not divide the output range it tiles (#741 stage 2). Each tile is
    ``ceil(extent / count)`` long, which ``size / count`` would understate;
    the bytes are read off the tile layout ``predict_frame`` predicts, the one
    the apply builds, so ``check_priced_footprints`` agrees with them.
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


def check_priced_footprints(
    graph: GraphLowering, allocation: Sequence[CoreDivisionBuffer]
) -> None:
    """Every tiled buffer's applied per-core footprint fits the one it was
    placed at, or this raises.

    The solve divides the buffer's *total* size by
    ``output_partition * output_tile_count`` -- or, for an uneven tiling, the
    predicted tile by ``output_partition`` (``tile_sizes``); the apply divides
    the op's ranges per dim and rebuilds the device layout through
    ``_resize_device_layout``. Those agree only if resizing divides the
    device byte size exactly. That is plausible: ``build_tiling_space`` never
    tiles the stick dim, and the one stick-dim tiling a span-overflow menu
    holds is the planner's, which ``_post_tile_stick_alignment_error`` keeps to
    whole sticks. But per-dim device padding could re-round. An
    applied footprint *larger* than the priced one would overlap whatever
    was packed above this buffer's LX interval; a smaller one only leaves
    part of the interval unused, so it is logged rather than refused.
    """
    for buffer in allocation:
        if buffer.chosen_division is None:
            continue
        division = buffer.core_divisions[buffer.chosen_division]
        tiling = division.tiling
        if tiling.is_untiled:
            continue
        layout = graph.get_buffer(buffer.name).layout
        device_layout = getattr(layout, "device_layout", None)
        if device_layout is None:
            raise Unsupported(
                f"{buffer.name}: tiled as {tiling.label} but carries no device "
                "layout to check the applied footprint against"
            )
        partition = division.output_partition
        applied = ceil_div(get_device_size_in_bytes(device_layout), partition)
        priced = buffer.per_core_size(buffer.chosen_division)
        if applied < priced:
            logger.debug(
                "%s: applied per-core footprint %d bytes under tiling %s is "
                "below the %d it was placed at",
                buffer.name,
                applied,
                tiling.label,
                priced,
            )
        elif applied > priced:
            if tiling in buffer.tile_sizes:
                how = (
                    f"a predicted tile of {buffer.tile_sizes[tiling]} bytes "
                    f"over {partition} cores"
                )
            else:
                how = (
                    f"{buffer.size} bytes over {partition} cores x "
                    f"{tiling.output_tile_count} tiles"
                )
            raise Unsupported(
                f"{buffer.name}: placed at a per-core footprint of {priced} "
                f"bytes under tiling {tiling.label} ({how}), but the applied "
                f"graph gives {applied}; its LX address is spaced for a "
                "footprint the graph does not have"
            )


def commit_lx_views(
    graph: GraphLowering,
    allocation: Sequence[LifetimeBoundBuffer],
    accepted_lx_relayouts: Sequence[LXRelayoutPlan],
    drained_readers: Optional[Mapping[str, Collection[str]]] = None,
) -> None:
    """Set ``lx_view``, the per-core view LX holds it under, on every resident
    buffer of ``allocation``."""
    # A solver-fired relayout source stays resident under ITS committed view
    # while the consumer it feeds will read the shuffled copy under another.
    # The judge runs on the pre-materialization graph, where that consumer
    # still reads the source directly, so it reports the pair as a
    # mismatch and withholds a view. The plan carries the source view the
    # enumeration priced and the solver committed, so it is authoritative
    # here - the same precedence the fixed-division allocator gives
    # ``plan.source_view`` when it builds its buffers.
    source_views = {
        plan.source_name: plan.source_view for plan in accepted_lx_relayouts
    }
    # Likewise a drained carry's post-loop accesses still read the carry here;
    # the push repoints them at the drain, so they do not constrain the carry.
    _, reasons, views = get_ncores_for_buffers(graph, drained_readers=drained_readers)
    for buffer in allocation:
        # A relayout copy is not a graph buffer: materialize_lx_relayouts
        # creates its destination, carrying the plan's view.
        if buffer.address is None or isinstance(buffer, RelayoutCopyBuffer):
            continue
        view = source_views.get(buffer.name) or views.get(buffer.name)
        if view is None:
            reason = reasons.get(buffer.name, "physical ownership was not accepted")
            raise Unsupported(f"{buffer.name}: {reason}")
        buffer.lx_view = view


def log_solver_decisions(graph: GraphLowering, allocation: Sequence[Any]) -> None:
    """Dump what the joint solve actually decided, per buffer.

    The solve's own output is otherwise invisible: the spill log reports
    residency but not the chosen division or tiling, and nothing reports
    whether that choice survived ``commit_divisions``. Pairing this against the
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


class _DivisionMap(NamedTuple):
    """Every op's core-division candidates, and which of those lists are the
    whole legal space.

    A generated division has to be one the enumeration would have carried, so a
    solver may only generate for an op in ``enumerated``. An op pinned to its
    committed division (an offset-mutation component) or one whose candidates
    came from the pruning heuristic is deliberately narrower than its legal
    space, and is absent.
    """

    divisions: dict[str, list[CoreDivisionAndTiling]]
    enumerated: set[str]


@_time_hooks
class CoOptimizingAllocator(ScratchpadAllocator):
    def __init__(
        self,
        layout_planning: type[CoreDivisionLayoutSolver],
        size: int,
        pre_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
        post_optimization_passes: list[ScratchpadOptimizationPass] | None = None,
        prune: bool = False,
    ):
        """Joint core-division + LX-placement allocator.

        Args:
            layout_planning: Class of a core-division-aware solver -- the
                OR-Tools ``CpSatLayoutSolver`` (ILP) or
                ``SaCoOptimizingSolver``. This allocator drives the *joint*
                entry point, so it needs the ``CoreDivisionLayoutSolver``
                interface rather than a plain ``MemoryPlanSolver``. The
                ortools-missing fallback to first-fit placement lives in
                :func:`select_allocator`, which never constructs this
                allocator without a valid factory.
            pre_optimization_passes: Graph passes applied before layout planning.
            post_optimization_passes: Graph passes applied after layout planning.
            prune: Enable heuristic pruning of the core-division search space.
        """
        super().__init__(
            layout_planning=layout_planning,
            size=size,
            pre_optimization_passes=pre_optimization_passes,
            post_optimization_passes=post_optimization_passes,
        )
        # Narrow the base's ``type[MemoryPlanSolver]`` annotation: the joint
        # entry point requires the core-division interface.
        self.layout_planning: Optional[type[CoreDivisionLayoutSolver]] = layout_planning
        self.prune = prune
        self._decides_lx_relayouts = layout_planning.decides_lx_relayouts()
        self._tilings_from_menu = layout_planning.tilings_from_menu()
        if config.lx_planner_relayout and not self._decides_lx_relayouts:
            logger.debug(
                "%s does not decide LX relayouts; continuing without relayout",
                layout_planning.__name__,
            )

    def _prepare_buffers(
        self,
        graph: GraphLowering,
        *,
        program: LoopProgram,
        lx_relayout_plans: list[LXRelayoutPlan] | None = None,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> Sequence[Any]:
        # Joint selection derives its own divisions; fixed-division plans do not apply.
        # Validate the post-loop drain plans exactly once, here, before the
        # solver runs: the residency gate, the lifetime extension and the push
        # must all consume this same object.  Re-deriving it after the solve
        # could disagree with what residency actually admitted.
        self._validated_drain_plans = validated_drain_plans(
            graph, division_is_fixed=False, program=program
        )
        in_place = self._determine_in_place_division_invariant(graph, program=program)
        division_map = self._division_map(
            graph,
            program=program,
            allow_deferred_read_candidates=True,
            span_overflow_menus=span_overflow_menus,
        )
        divisions = division_map.divisions
        pending = {
            op.name: op
            for op in all_ops(graph.operations)
            if hasattr(op, "_read_copy_elision_record")
            and is_restickify_op(op, graph)
            and divisions[op.name] != [_upstream_core_division(graph, op)]
        }
        graph_op_by_name = {op.get_name(): op for op in all_ops(graph.operations)}
        while True:
            buffers = self._build_cd_bound_buffers(
                graph, in_place, division_map, program=program
            )
            if not pending:
                return buffers
            pricing = {
                op.get_name(): op for op in self._pricing_operations(graph, buffers)
            }
            rejected = [
                name
                for name, op in pending.items()
                if pricing.get(name) is None
                or pricing.get(name) is op
                # The priced op is the projection's stand-in for ``op``, which is
                # the one the program holds.
                or not self._direct_read_candidates_priced(
                    pricing[name],
                    divisions[name],
                    buffers,
                    program=program,
                    stands_in_for=_stood_in_for(pricing[name], graph_op_by_name),
                )
            ]
            if not rejected:
                return buffers
            for name in rejected:
                op = pending.pop(name)
                fixed = _upstream_core_division(graph, op)
                assert fixed.cores_used <= config.sencores, (
                    f"{name}: fixed direct-read division over the "
                    f"{config.sencores}-core budget"
                )
                divisions[name] = _legal_fixed_division(
                    op, [fixed], "unproved or unpriced direct read"
                )
                division_map.enumerated.discard(name)
            # Menus affect input clones and relayouts. Rebuild their actual
            # allocation context and recheck the remaining expanded reads.
            # Rejection is monotonic, so this terminates after at most one pin
            # per deferred read, without changing the graph or the late proof.

    @property
    def takes_span_overflow_tilings(self) -> bool:
        """Takes span-overflow menus (``plan_allocation``'s
        ``span_overflow_menus``): it takes tilings off its menus, which are not
        pruned around the committed split."""
        return self._tilings_from_menu and not self.prune

    @staticmethod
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

    @staticmethod
    def _pricing_operations(graph, buffers):
        from torch_spyre._inductor.read_copy_elision import (
            project_transport_read_copies,
        )

        return project_transport_read_copies(
            graph,
            {buf.name: [cd.splits for cd in buf.core_divisions] for buf in buffers},
            relayout_sources={
                buf.relayout_parent
                for buf in buffers
                if isinstance(buf, RelayoutCopyBuffer)
            },
        )

    def _solve(
        self,
        solver: MemoryPlanSolver,
        graph: GraphLowering,
        *,
        program: LoopProgram,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> Sequence[Any]:
        assert isinstance(solver, CoreDivisionLayoutSolver)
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
            result = solver.plan_layout_and_core_divisions(None)
            if any(buffer.lx_relayout_plans for buffer in result):
                raise AssertionError(
                    "CoOptimizingAllocator does not support LX relayout"
                )
            return result
        menus = span_overflow_menus or {}
        bufmap = {buf.name: buf for buf in solver.buffers}
        # Built once here, not per op inside the loop below: every op's residency
        # lookup is against this same whole-graph map, and rebuilding it per op
        # turns an O(buffers) cost into O(ops * buffers) on the full graph.
        default_is_lx = {name: buf.sym_is_lx for name, buf in bufmap.items()}
        pricing_ops = self._pricing_operations(graph, solver.buffers)
        pricing_by_name = {op.get_name(): op for op in pricing_ops}
        # The pricing view swaps a projected direct read in for its consumer
        # (``project_transport_read_copies``). The program holds the graph's op,
        # so a stand-in's trip is asked of the op of the same name here.
        operations = flat_view(graph.operations)
        graph_op_by_name = {op.get_name(): op for op in operations}

        # Keyed by buffer name, which is what ``predict_by_bundle`` needs to match
        # features to the ops in each estimated bundle. ``mem_usage_by_buf`` keys
        # on ``op.name`` over ``graph.operations``, so every feature here belongs
        # to an op the grouping will see -- a feature whose buffer is absent from
        # ``graph.operations`` would silently drop out of the objective.
        mem_usage = mem_usage_by_buf(graph)
        feature_names = [
            output_name
            for output_name in mem_usage
            if isinstance(graph.get_buffer(output_name), ComputedBuffer)
            and output_name in bufmap
            and output_name in pricing_by_name
        ]

        from torch_spyre._inductor.cost_model import predict_bundles

        # Logged, not asserted: dropping a buffer from the objective changes what
        # the solver optimizes without failing anything, so it has to be visible,
        # but it is not worth killing a plan over. Empty today.
        unscored = set(feature_names) - {getattr(op, "name", None) for op in operations}
        if unscored:
            logger.debug(
                "cost objective omits %d buffer(s) absent from graph.operations: %s",
                len(unscored),
                sorted(unscored),
            )

        # Scored one estimated bundle at a time, not as a single whole-graph
        # kernel: bundle membership decides input dedup, the arity derate and the
        # underfill derate, so a graph that fuses into several kernels is
        # mispriced when scored flat.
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
        # `_cpsat_warn_on_cost_expr` as `ilp_solver_ortools._minimize_cost_expr` does.
        # Without that escape hatch a TypeError from ordinary drift, say a signature
        # change or a None in a term, is a silent objective loss no test can fail on.
        bundle_terms: list = []
        # Feature extraction runs inside the same fallback: a candidate tiling
        # can raise Unsupported (an axis with no resolvable loop variable) or
        # ValueError (candidates on an already coarse-tiled op), and either
        # costs the objective, not the compile.
        try:
            op_features = {
                output_name: self._extract_op_features(
                    graph,
                    output_name,
                    bufmap,
                    default_is_lx,
                    program=program,
                    op=pricing_by_name[output_name],
                    stands_in_for=_stood_in_for(
                        pricing_by_name[output_name], graph_op_by_name
                    ),
                    menu=menus.get(output_name),
                )
                for output_name in feature_names
            }
            bundle_terms = predict_bundles(
                pricing_ops, op_features, params=_COST_PARAMS
            )
            cost_expr = sympy.sympify(sum(term for _, term in bundle_terms))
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
            # Both the terms and the objective are the failed build's output, so
            # neither is dumpable. ``cost_expr = None`` already skips the dump;
            # clearing the terms too keeps that a local invariant rather than
            # something a reader has to chase to the dump call below.
            bundle_terms = []
            cost_expr = None

        # One price term per relayout copy (a source and one destination view,
        # however many consumers share it): the fitted shuffle cost of the
        # source's chosen division, charged while the copy is resident. One
        # RelayoutCharge node per copy, over symbols every engine binds (is_lx,
        # division), so the objective stays self-describing and the rewrite
        # passes never expand it. Skipped when the bundle scoring failed: the
        # solver then runs its fallback objective, under which every copy is
        # pinned out.
        if cost_expr is not None:
            for copy in sorted(
                (b for b in solver.buffers if isinstance(b, RelayoutCopyBuffer)),
                key=lambda b: b.name,
            ):
                cost_expr = cost_expr + copy.cost_term()
            # Last, the tie-break: plans the terms above price equally are
            # ranked by how many cores their ops use.
            core_tiebreak = self._idle_core_tiebreak(
                [bufmap[name] for name in feature_names]
            )
            # Then the tilings of the span-overflow menus: among plans priced
            # equally, an op takes the fewest tiles, then the tiling first on
            # its menu (the planner's, when the solve did not refuse it).
            menu_buffers = [bufmap[name] for name in sorted(menus) if name in bufmap]
            tile_tiebreak = self._extra_tile_tiebreak(
                menu_buffers
            ) + self._planner_tiling_tiebreak(menu_buffers, menus)
            cost_expr = cost_expr + core_tiebreak + tile_tiebreak
        result = solver.plan_layout_and_core_divisions(cost_expr)
        if any(buffer.lx_relayout_plans for buffer in result):
            raise AssertionError("CoOptimizingAllocator does not support LX relayout")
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
                    bundle_terms,
                    result,
                    _COST_PARAMS,
                    solver.off_expression_ns(),
                    solver.score_ns(),
                    context=context,
                    core_tiebreak=core_tiebreak,
                    tile_tiebreak=tile_tiebreak,
                ),
            )
        return result

    @staticmethod
    def _idle_core_tiebreak(buffers: Sequence[LifetimeBoundBuffer]):
        """``CostParams.idle_core_tiebreak_ns`` for every core each of ``buffers``'
        ops leaves idle, over the same split symbols the cost model prices.

        The cost model has no core-count term for most ops, so plans that differ
        only in an op's cores tie and the solver could return any of them. This
        term is too small to outweigh a difference the model does price, so it
        only orders those ties, toward more cores. An op whose division is
        already decided contributes a constant, and a buffer with no division
        to choose contributes nothing."""
        per_core = _COST_PARAMS.idle_core_tiebreak_ns
        if per_core <= 0:
            return sympy.Integer(0)
        return sympy.sympify(
            sum(
                per_core * (config.sencores - buf.sym_cores)
                for buf in buffers
                if isinstance(buf, CoreDivisionBuffer)
            )
        )

    @staticmethod
    def _extra_tile_tiebreak(buffers: Sequence[LifetimeBoundBuffer]):
        """``CostParams.extra_tile_tiebreak_ns`` for every trip past the first of
        each tiled axis of ``buffers``' ops, over the tile-count symbols the cost
        model prices.

        The cost model is flat in the tile count where every input follows the
        tiled dim, so tilings that differ only in their count tie, and the
        solver could return any of them. This term is too small to outweigh a
        difference the model does price, or the idle-core term, so it only orders
        those ties, toward fewer tiles. It is for the span-overflow menus, which
        never offer untiled: under ``auto_coarse_tiling`` it would also favour
        leaving an op untiled. A buffer with no tiling to choose contributes a
        constant, or nothing."""
        per_trip = _COST_PARAMS.extra_tile_tiebreak_ns
        if per_trip <= 0:
            return sympy.Integer(0)
        return sympy.sympify(
            sum(
                per_trip * (count - 1)
                for buf in buffers
                if isinstance(buf, CoreDivisionBuffer)
                for count in buf.sym_tile_counts.values()
            )
        )

    @staticmethod
    def _planner_tiling_tiebreak(
        buffers: Sequence[LifetimeBoundBuffer],
        menus: Mapping[str, tuple[TileSpec, ...]],
    ):
        """``CostParams.planner_tiling_tiebreak_ns`` for each of ``buffers``' ops
        that takes a tiling other than the first on its span-overflow menu. It
        orders the ties the extra-tile term leaves, such as the same count on
        two dims, which the solver would otherwise break by whichever search
        worker finishes first.

        The first on the menu is the planner's tiling, unless
        ``_tiling_refusal`` refused it (an axis that lowers to no loop, or no
        legal core split per tile). Then it is the first of the other tilings,
        and the plan is still deterministic."""
        rate = _COST_PARAMS.planner_tiling_tiebreak_ns
        return sympy.sympify(
            sum(
                rate
                * (
                    1
                    - sum(
                        sympy.KroneckerDelta(buf.sym_division, i)
                        for i, division in enumerate(buf.core_divisions)
                        if division.tiling == menus[buf.name][0]
                    )
                )
                for buf in buffers
                if isinstance(buf, CoreDivisionBuffer) and len(menus[buf.name]) > 1
            )
        )

    def _extract_op_features(
        self,
        graph,
        output_name,
        buffers,
        is_lx,
        *,
        program: LoopProgram,
        op=None,
        stands_in_for=None,
        menu=None,
    ):
        """Build symbolic OpFeatures for one ComputedBuffer op (best-effort).

        Same extraction as dump_cost_model.extract_op_features, but keyed off
        each buffer's *symbolic* core-division vars (sym_core_divs) instead of
        concrete values, so the resulting OpFeatures can be fed to
        predict_ops() to build a cost expression over the solver's own
        decision variables. The extractor reads each arg's symbolic residency
        from ``is_lx`` (built once by the caller over all of ``buffers``, not
        per op); ``buffers`` itself supplies this op's own candidate divisions.

        Candidate coarse tilings enter the same way: each tiled axis's
        symbolic count (``sym_tile_counts``) is keyed on the op's own loop
        variable for that axis. With no tiled candidate there are none, and the
        extractor reads the op's committed tiling (its enclosing loops) as before.
        An op with a span-overflow ``menu`` is priced tiled whatever
        ``auto_coarse_tiling`` says: with its concrete tile counts when the menu
        holds one tiling, so the expression keeps no tile-count symbol, and by
        the same symbolic counts when it holds several. An output axis a
        candidate may tile unevenly also carries its padded extent over the
        device extent, ``1 + padding / device`` over the padding symbol
        (``sym_paddings``): the extra output the last tile computes and
        writes (#741 stage 2).

        ``program`` is the graph's; ``stands_in_for`` is the graph's op when
        ``op`` is a pricing view's stand-in for it (see ``extract_op_features``).
        """
        from torch_spyre._inductor.cost_features import extract_op_features
        from torch_spyre._inductor.scratchpad.coarse_tiling import (
            try_resolve_tile_axis_loop_vars,
        )
        from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices

        op = graph.get_buffer(output_name) if op is None else op
        buffer = buffers[output_name]
        division = CoreDivisionAndTiling(
            splits=buffer.sym_core_divs,
            reduction_syms=_reduction_syms(op, buffer.sym_core_divs),
        )
        ws = _work_slices(op, division)
        sym_tiling: dict = {}
        sym_padding: dict = {}
        if menu is not None and len(menu) == 1:
            (only,) = menu
            loop_vars, reason = try_resolve_tile_axis_loop_vars(op, only)
            if loop_vars is None:
                raise Unsupported(reason)
            for var, axis in zip(loop_vars, only.axes):
                sym_tiling[var] = sym_tiling.get(var, 1) * axis.count
                if not axis.is_reduction and axis.host_dim in buffer.padded_extents:
                    _, device = buffer.padded_extents[axis.host_dim]
                    padded = buffer.padded_extent(axis.host_dim, only)
                    sym_padding[var] = sympy.Rational(padded, device)
        elif menu is not None or config.auto_coarse_tiling:
            for (host_dim, is_reduction), symbol in buffer.sym_tile_counts.items():
                spec = TileSpec((TileAxis(host_dim, 1, is_reduction),))
                loop_vars, reason = try_resolve_tile_axis_loop_vars(op, spec)
                if loop_vars is None:
                    raise Unsupported(reason)
                (var,) = loop_vars
                sym_tiling[var] = sym_tiling.get(var, 1) * symbol
                padding = buffer.sym_paddings.get(host_dim)
                if not is_reduction and padding is not None:
                    _, device = buffer.padded_extents[host_dim]
                    sym_padding[var] = 1 + padding / device
        return extract_op_features(
            op,
            ws,
            program=program,
            stands_in_for=stands_in_for,
            is_lx=is_lx,
            sym_tiling=sym_tiling or None,
            sym_padding=sym_padding or None,
            candidate_work_slices=[
                _work_slices(op, candidate) for candidate in buffer.core_divisions
            ],
        )

    def _finalize_lx_relayout_allocation(
        self,
        allocation: Sequence[LifetimeBoundBuffer],
        graph: GraphLowering,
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

    def _post_solve(
        self,
        graph: GraphLowering,
        allocation: Sequence[Any],
        accepted_lx_relayouts: Sequence[LXRelayoutPlan],
    ) -> None:
        """Put what the joint solve chose onto the graph: tilings, then core
        divisions, then LX views.
        """
        apply_chosen_tilings(graph, allocation)
        check_priced_footprints(graph, allocation)
        commit_divisions(graph, allocation)
        # Work division left to this solve (``defer_work_division``): an op the
        # solve committed no division to keeps the split the pass would have
        # given it, exactly as when the pass ran up front.
        divide_deferred_ops(graph)
        check_completed_reduction_plans(graph, accepted_lx_relayouts)
        commit_lx_views(
            graph,
            allocation,
            accepted_lx_relayouts,
            drained_readers=_drained_accesses(self._validated_drain_plans),
        )
        self._stage_collective_outputs(graph, allocation, accepted_lx_relayouts)
        log_solver_decisions(graph, allocation)
        self._warn_spilled_carries(allocation)

    def _warn_spilled_carries(self, allocation: Sequence[Any]) -> None:
        """Warn for each carry whose extra writers all had an ownership edge
        but which the solve still left in HBM."""
        carry_writers = getattr(self, "_carry_writers", {})
        for buffer in allocation:
            writers = carry_writers.get(buffer.name)
            if writers and buffer.address is None:
                logger.warning(
                    "loop carry %s with writers %s spilled to HBM: %s",
                    buffer.name,
                    ", ".join(writers),
                    buffer.spill_reason or "not chosen by the solve",
                )

    def _stage_collective_outputs(
        self,
        graph: GraphLowering,
        allocation: Sequence[LifetimeBoundBuffer],
        relayouts: Sequence[LXRelayoutPlan],
    ) -> None:
        """Use otherwise unused frontend LX for a matmul's collective drain.

        A matmul with an LX operand can still need backend scratch for its HBM
        result. Producing that result in a separate frontend allocation and
        draining it once gives the backend more room for its streaming inputs,
        without changing either reservation or the collective's HBM traffic.

        This conservative completion runs after the solve. It moves no chosen
        allocation and uses only gaps unused for the *entire graph*, including
        all relayout copies. Stages also have distinct addresses from each
        other. Thus it needs no lifetime relaxation, in-place alias, synthetic
        spill saving, or backend reservation hint. No free gap means no change.
        Only a fresh, untiled matmul result whose first consumer is a bare
        in-place collective qualifies.  The collective's result lives in its
        operand, so its wait and every later reader move onto the drain with it
        (see :func:`_post_loop_collective_accesses`); a reader before the
        collective, an unrepointable access, an alias or a graph output retains
        HBM.
        """
        self._collective_output_stages = {}
        if not config.lx_collective_output_staging or not clone_at_graph_boundaries():
            return
        # Chosen tilings can insert operations after the solve. Read current
        # graph positions without changing the solver's lifetime records.
        # Not the solve's program: the graph has been edited since it was built.
        program = LoopProgram(graph)
        current_uses = liveness(program)
        by_name = {b.name: b for b in allocation}
        gaps = FirstFitLayoutSolver([], self.size)
        placed: list[LifetimeBoundBuffer] = []
        for b in allocation:
            if b.address is None:
                continue
            if isinstance(b, CoreDivisionBuffer):
                if b.chosen_division is None:
                    logger.debug(
                        "collective output staging stopped: %s has no chosen division",
                        b.name,
                    )
                    return
                # Use the span actually reserved by the solver, including
                # integer/index buffers and pending relayout copies. The
                # relayout-specific size helper only accepts standard sticks.
                span = b.per_core_size(b.chosen_division)
            else:
                span = b.size
            span = round_up_to_alignment(span, gaps.alignment)
            placed.append(LifetimeBoundBuffer(b.name, span, [0], address=b.address))

        outputs = set(graph.get_output_names())
        candidates: dict[str, tuple[Operation, ...]] = {}
        copy_readers = {n for plan in relayouts for n in plan.consumer_names}
        operations = flat_view(graph.operations)
        for b in allocation:
            uses = current_uses.get(b.name, [])
            if b.address is not None or b.name in outputs or len(uses) < 2:
                continue
            op, consumer = (operations[i] for i in uses[:2])
            accesses = _post_loop_collective_accesses(
                graph, b.name, [operations[i] for i in uses[1:]], op
            )
            if (
                not accesses
                # The collective must be the first access after the producer:
                # an earlier reader would need the un-drained value in LX.
                or accesses[0] is not consumer
                or not isinstance(op, ComputedBuffer)
                or op.get_name() != b.name
                or not _is_matmul_op(op)
                or not isinstance(op.layout, FixedTiledLayout)
            ):
                continue
            if (
                program.loops_of(op)
                or program.loops_of(consumer)
                or _is_tiled_advancing(op)
                or GraphEditor.collective_operand_name(consumer) != b.name
                or origin_in_graph(op.origins, graph.graph) is None
                or origin_in_graph(consumer.origins, graph.graph) is None
            ):
                continue
            # The collective and every later access read the HBM drain, so the
            # LX value lives only from the producer to the collective.
            lx_uses = uses[:2]
            # A deliberate position-derived sub-range, not the live interval: the
            # producer-to-collective stretch, both outside every loop.
            if _extern_kernel_in_live_range(
                graph, (lx_uses[0], lx_uses[-1]), excluded_op=consumer
            ):
                continue
            if not _collective_stage_storage_is_private(graph, op, accesses):
                continue
            if buffer_not_read_in_full(graph, b.name) or _would_produce_lx_back_gap(
                graph, b.name, lx_uses
            ):
                continue
            if b.name not in copy_readers and not any(
                by_name.get(dep.name) is not None
                and by_name[dep.name].address is not None
                for dep in op_read_writes(op).reads
            ):
                continue
            candidates[b.name] = accesses
        if not candidates:
            return
        _, _, views = get_ncores_for_buffers(
            graph,
            drained_readers={
                name: {op.get_name() for op in accesses}
                for name, accesses in candidates.items()
            },
        )
        for name, accesses in candidates.items():
            collective = accesses[0]
            view = views.get(name)
            if view is None:
                # The ownership judge also rejects K-split writers: only the
                # last reduction cores hold the complete result.
                logger.debug(
                    "collective output staging skipped: %s has no accepted ownership",
                    name,
                )
                continue
            try:
                span = partition_footprint(graph.get_buffer(name).layout, view)
            except (ValueError, TypeError):
                continue
            scratch = LifetimeBoundBuffer(name, span, [0])
            gap = gaps._pick_gap(gaps._build_gaps(scratch, placed), span)
            if gap is None:
                continue
            scratch.address = round_up_to_alignment(gap.start, gaps.alignment)
            placed.append(scratch)
            b = by_name[name]
            b.address, b.lx_view, b.spill_reason = scratch.address, view, None
            self._collective_output_stages[name] = accesses
            logger.debug(
                "collective output stage: %s LX [%d, %d), HBM drain before %s",
                name,
                b.address,
                b.address + span,
                collective.get_name(),
            )

    def _get_spill_reasons(
        self,
        graph: GraphLowering,
        allocation: Sequence[LifetimeBoundBuffer],
    ) -> dict:
        # Surface the solver's per-buffer spill causes so the LX-pinning debug
        # log reports why each buffer landed in HBM, on par with the other
        # allocators.
        reasons = {
            b.name: b.spill_reason for b in allocation if b.spill_reason is not None
        }
        if any(
            getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False)
            for op in all_ops(graph.operations)
        ):
            # The ops a tiling added to the graph were never in the solve, and
            # the log reads an op with no reason as resident.
            planned = {buffer.name for buffer in allocation}
            for op in all_ops(graph.operations):
                if op.name not in planned:
                    reasons.setdefault(op.name, "added by coarse tiling")
        return reasons

    def _division_map(
        self,
        graph: GraphLowering,
        *,
        program: LoopProgram,
        allow_deferred_read_candidates: bool = False,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> "_DivisionMap":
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
        profiles, matmul_roles = _find_distinct_matmul_splits(operations)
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
                    profiles,
                    matmul_roles,
                    max_cores,
                    prep_cache,
                    graph,
                    menu,
                )
            if aligned is not None:
                divs = [aligned]
            elif reason is not None:
                divs = _legal_fixed_division(
                    op, [_upstream_core_division(graph, op)], reason
                )
            elif isinstance(op, ComputedBuffer) and op.is_no_op():
                # A zero-element op emits no kernel, so it has no work to divide
                # and its empty layout has no stick dims to enumerate (#4929).
                divs = [_fixed_core_division(op)]
            elif self.prune and isinstance(op, ComputedBuffer):
                divs = [
                    _core_division(op, splits)
                    for splits in _legal_split_options(
                        op, _enum_split_options(op, profiles, matmul_roles)
                    )
                ]
                if not divs:
                    divs = _legal_fixed_division(
                        op, [_fixed_core_division(op)], "empty pruned candidate set"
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
            # rejecting it (issue #4387). Only two of the three paths above take
            # `max_cores` -- `_legal_split_options` asks nothing about a core budget --
            # so check the menu itself, unconditionally: it is one product per candidate.
            over = [d for d in divs if d.cores_used > max_cores]
            assert not over, (
                f"{op.name}: enumerated core divisions over the {max_cores}-core "
                f"budget: "
                + ", ".join(f"{d.label} ({d.cores_used} cores)" for d in over)
            )
            result[op.name] = divs

        return _DivisionMap(result, enumerated)

    def _seed_aligned_division(
        self,
        op: Operation,
        seeds: list[Operation],
        profiles: tuple[dict[int, int], ...],
        matmul_roles: tuple[dict[str, int], ...],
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
        if self.prune:
            menu = [
                _core_division(op, splits)
                for splits in _legal_split_options(
                    op, _enum_split_options(op, profiles, matmul_roles)
                )
            ]
        else:
            menu, _ = self._enumerate_core_divisions(op, max_cores, graph, tiling_menu)
        menu = [
            d
            for d in menu
            if d.cores_used <= max_cores and _split_option_is_legal(op, d.splits)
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
        committed division, and say so (see :class:`_DivisionMap`); with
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
                return _legal_fixed_division(op, fixed(), str(exc)), False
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
        return _legal_fixed_division(op, fixed(), "no enumerable candidate"), False

    def _tiling_candidates(self, op: Operation, max_cores: int) -> list[TileSpec]:
        """Coarse-tiling options to pair with ``op``'s divisions.

        Unless ``auto_coarse_tiling`` is on and the solver takes its tilings off
        this menu (``tilings_from_menu()``) the only option is the untiled
        ``TileSpec``, so enumeration and every downstream plan stay
        bit-identical to today. When it does, the op is offered the
        output-axis tilings it could take, minus any whose per-core read span
        would still exceed the read-distance limit (``MAX_SPAN_BYTES``); the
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
        # (MAX_SPAN_BYTES) the span-overflow planner enforces. Drop any candidate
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
        (``eff_size`` equality + the ``cd_parent_matches`` gate). What stays as a
        pre-filter is division-invariant: lifetime adjacency
        (``in_end == out_start``, the single-tick-handoff invariant the solver's
        no-overlap relaxation relies on but cannot re-derive) and identical device
        layouts (required for the storage to alias).
        """
        allow_inplace: dict[str, list[str]] = {}
        mem_usage = mem_usage_by_buf(graph)
        in_place_allowed = {
            op.name: self._op_inputs_good_for_lx_inplace(op)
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
        one in :meth:`_buffer_residency_reason` -- the same list the placement
        path uses -- with ``division_is_fixed=False``: this allocator *chooses*
        each op's core division, so pre-rejecting a buffer whose users disagree
        under the upstream-committed division would be premature. The solver's
        ``cd_parent_matches`` slicing gate decides that instead. ``ncores`` is
        therefore not needed here.
        """
        return self._residency_reasons(
            graph,
            list(mem_usage),
            division_is_fixed=False,
            uses_by_buffer=uses_by_buffer,
            served_reads=served_reads,
            program=program,
            drain_plans=drain_plans,
            tileable=tileable,
        )

    def _build_cd_bound_buffers(
        self,
        graph: GraphLowering,
        in_place: Optional[dict[str, list[str]]],
        division_map: "_DivisionMap",
        *,
        program: LoopProgram,
    ) -> list[CoreDivisionBuffer]:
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
        (see :attr:`_solver_generates_divisions`) -- its op's split space.
        """
        divisions = division_map.divisions
        # Per-plan interning of relayout destination views, per parent (see
        # _cd_parent_relayouts): group ids are only meaningful within one plan.
        relayout_view_groups: dict[str, dict[object, int]] = {}
        # Relayout prices by geometry, shared by every consumer of this plan
        # (see _cd_parent_relayouts).
        relayout_pair_costs: dict[tuple, Optional[RelayoutPrice]] = {}
        program.check_current(graph, where="_build_cd_bound_buffers")
        uses_by_buffer = liveness(program)
        # The flat count, not served_reads_by_buffer: this planner trades core
        # divisions for residency, and prices that trade wrong for a read
        # repeated across a loop's trips (#7373).
        served_reads = flat_served_reads(uses_by_buffer)
        live_ranges = buffer_lifetimes(program)
        # A planned drain is a new post-solve op that reads the carry storage
        # after the loop, so a graph-output storage must stay live to the graph
        # exit.  This is inside the solve, so the extension only removes reuse
        # and stays priced -- it adds no cost term and no capacity.
        drain_plans = self._validated_drain_plans
        if drain_plans:
            _extend_drained_lifetimes(live_ranges, drain_plans, len(graph.operations))
        # A collective has no division pair with any resident buffer, so its
        # edge to a carry would force the carry into HBM.  A planned drain is
        # what that collective (and every later access) reads instead, so those
        # edges do not exist.
        drained_accesses = _drained_accesses(drain_plans)
        mem_usage = mem_usage_by_buf(graph)
        in_place = {} if in_place is None else in_place
        operations = flat_view(graph.operations)
        op_by_name = {op.name: op for op in operations}
        position_by_name = {op.name: index for index, op in enumerate(operations)}
        graph_output_names = set(graph.get_output_names())
        readers_by_name: dict[str, list[ComputedBuffer]] = {}
        if self._solver_chooses_tilings:
            for reader in operations:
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
        residency_by_buf = self._residency_by_buf(
            graph,
            mem_usage,
            uses_by_buffer,
            drain_plans,
            tileable,
            served_reads=served_reads,
            program=program,
        )

        # Resolve every compiler-tagged carry before constructing any buffer.
        # If its aliased update cannot be represented as a physical-ownership
        # edge, fail closed by leaving the storage in HBM.  The storage usually
        # precedes its update in graph order, so doing this up front avoids
        # discovering the malformed contract after its solver record is built.
        carry_update_edges: dict[str, ResidencyEdge] = {}
        for update_op in operations:
            record = getattr(update_op, "_loop_carry_record", None)
            if not isinstance(record, LoopCarryRecord):
                continue
            if record.update_name != update_op.get_name():
                continue
            edge = self._loop_carry_update_edge(
                update_op, op_by_name, prep_cache, graph=graph
            )
            if edge is None:
                if residency_by_buf.get(record.storage_name) is None:
                    residency_by_buf[record.storage_name] = (
                        "loop carry update ownership unavailable"
                    )
                continue
            if residency_by_buf.get(record.storage_name) is None:
                carry_update_edges[record.update_name] = edge
        carry_writers = self._add_carry_writer_edges(
            graph, op_by_name, prep_cache, residency_by_buf, carry_update_edges
        )

        input_clone_matches: dict[str, dict[str, list[tuple[int, int]]]] = {}
        # Consumer op name -> input clones for which it is the last reader, and so
        # may reuse the clone's LX slot in place (reverse-parent, #3212). Stays
        # empty unless cloning is on, making the reverse-parent block in the output
        # loop a no-op otherwise.
        last_consumer_clones: dict[str, list[str]] = {}
        if clone_at_graph_boundaries():
            buffer_users = get_buffer_users(graph)
            for input_name in self._eligible_clone_inputs(
                graph, uses_by_buffer, served_reads=served_reads, program=program
            ):
                consumers = [op for op in buffer_users.get(input_name, [])]
                # The preview takes its loop metadata from the first consumer,
                # as the push will after the solve. ``apply_chosen_tilings``
                # runs in between and restamps the ops it tiles, but
                # ``_views_for_divs`` reports a tiled division unrepresentable,
                # so an input with a tiled consumer is never placed and the
                # push sees the consumer this preview saw.
                clone = preview_input_clone(
                    graph, graph.get_buffer(input_name), consumers
                )
                divs, matches = self._clone_divisions_and_matches(
                    input_name,
                    consumers,
                    divisions,
                    prep_cache,
                    clone_view_failure=functools.partial(
                        input_clone_view_failure, clone
                    ),
                )
                # No division matched any consumer, or the clone can own none of
                # the views they accept -> the clone has no valid core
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
                last_use = uses_by_buffer[input_name][-1]
                last_consumer_clones.setdefault(operations[last_use].name, []).append(
                    input_name
                )
                dev_layout = graph.get_buffer(input_name).layout.device_layout
                size = get_device_size_in_bytes(dev_layout)
                buffers.append(
                    CoreDivisionBuffer(
                        input_name,
                        size,
                        uses_by_buffer[input_name],
                        first_use_is_read=True,
                        in_place_parents=[],
                        core_divisions=divs,
                        parents=[],
                        cd_parent_matches={},
                        residency_reason=None,
                        lifetime=live_ranges[input_name],
                        boundary=BufferType.Input,
                        served_reads=served_reads.get(input_name, 0),
                    )
                )

        for output_name, info in mem_usage.items():
            uses = uses_by_buffer[output_name]

            op = op_by_name.get(output_name)
            residency_reason = residency_by_buf[output_name]

            buf_divisions = divisions[output_name]
            # Drain plans can extend a parent's lifetime after the in-place
            # candidates were computed. Recheck adjacency with the same final
            # bounds handed to the solver so stale handoffs cannot reach it.
            parents = [
                parent
                for parent in in_place.get(output_name, [])
                if _handoff_parent_end(parent, live_ranges)
                == _handoff_child_start(output_name, live_ranges)
            ]
            size = info["size"]  # total footprint; solver divides per chosen cd
            parent_proj = [
                parent
                for parent in info["op_inputs"]
                if output_name not in drained_accesses.get(parent, ())
            ]
            residency_edges = self._parent_residency_edges(
                op, parent_proj, op_by_name, prep_cache, residency_by_buf, graph=graph
            )
            cd_parent_matches = self._cd_parent_matches(
                residency_edges, buf_divisions, divisions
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
            carry_edge = carry_update_edges.get(output_name)
            if carry_edge is not None:
                storage_name = carry_edge.buf_name
                update_matches = carry_edge.match_pairs(
                    divisions[storage_name],
                    buf_divisions,
                )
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
            for storage_name, read_edge in self._loop_carry_read_edges(
                op, carry_update_edges, prep_cache, graph=graph
            ).items():
                read_matches = read_edge.match_pairs(
                    divisions[storage_name],
                    buf_divisions,
                )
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
            cd_parent_relayouts = self._cd_parent_relayouts(
                graph,
                op,
                buf_divisions,
                relayout_parent_names,
                divisions,
                op_by_name,
                prep_cache,
                residency_by_buf,
                cd_parent_matches,
                carry_writers=carry_writers,
                pair_costs=relayout_pair_costs,
                view_groups=relayout_view_groups,
                program=program,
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
            out_layout = graph.get_buffer(output_name).layout
            for clone_name in last_consumer_clones.get(output_name, []):
                if clone_name in parents:
                    continue
                clone_layout = graph.get_buffer(clone_name).layout
                if (
                    op is None
                    or not hasattr(out_layout, "device_layout")
                    or not hasattr(clone_layout, "device_layout")
                ):
                    continue
                if self._inplace_edge_ok(
                    child_pointwise_inputs=self._op_inputs_good_for_lx_inplace(op),
                    parent_name=clone_name,
                    child_device_layout=out_layout.device_layout,
                    parent_device_layout=clone_layout.device_layout,
                    child_start=_handoff_child_start(output_name, live_ranges),
                    parent_end=_handoff_parent_end(clone_name, live_ranges),
                    division_invariant=True,
                ):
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
                untiled_bar=self._untiled_residency_bar(
                    output_name,
                    served_reads=served_reads.get(output_name, 0),
                    graph_output_names=graph_output_names,
                )
                if output_name in tileable
                else None,
                lifetime=live_ranges[output_name],
                op_position=position_by_name.get(output_name),
                served_reads=served_reads.get(output_name, 0),
                boundary=BufferType.Output
                if output_name in graph_output_names
                else BufferType.Intermediate,
            )
            if (
                op is not None
                and output_name in division_map.enumerated
                and self._solver_generates_divisions
            ):
                buffer.division_space = self._division_space(
                    op, readers_by_name.get(output_name, ())
                )
            if isinstance(op, ComputedBuffer):
                buffer.tile_sizes = _uneven_tile_sizes(op, buffer)
                buffer.padded_extents = _uneven_padded_extents(op, buffer)
            if isinstance(op, ComputedBuffer) and (
                self._solver_chooses_tilings or self._tilings_from_menu
            ):
                # Where a run of one nest breaks, for a solver that picks
                # tilings off its split space or off the menu.
                buffer.tile_reads = self._tile_reads(graph, op, op_by_name)
            buffers.append(buffer)
        buffers.extend(self._relayout_copy_buffers(buffers, self.size))
        return buffers

    @staticmethod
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

    @staticmethod
    def _loop_carry_update_edge(
        update_op: Optional[Operation],
        op_by_name: dict[str, Operation],
        prep_cache: dict,
        *,
        graph: GraphLowering | None = None,
    ) -> Optional[ResidencyEdge]:
        """Return the physical-ownership edge for an aliased carry update.

        Inductor names the mutation write after ``update_op`` rather than the
        storage it aliases.  Renaming that dependency lets the ordinary
        :class:`ResidencyEdge` machinery interpret its index against the carry
        storage's device layout.
        """
        if update_op is None:
            return None
        record = getattr(update_op, "_loop_carry_record", None)
        if not isinstance(record, LoopCarryRecord):
            return None
        if record.update_name != update_op.get_name():
            return None
        return CoOptimizingAllocator._carry_writer_edge(
            update_op, record.storage_name, op_by_name, prep_cache, graph=graph
        )

    def _add_carry_writer_edges(
        self,
        graph: GraphLowering,
        op_by_name: dict[str, Operation],
        prep_cache: dict,
        residency_by_buf: dict[str, Optional[str]],
        carry_update_edges: dict[str, ResidencyEdge],
    ) -> dict[str, list[str]]:
        """Give each other writer of a carry, e.g. the copy-back of an
        all_reduce_ into the loop result, the storage's ownership edge.

        A writer without one leaves the storage in HBM and drops every edge
        on it. Records the writers of each storage in ``_carry_writers`` and
        returns them.
        """
        self._carry_writers: dict[str, list[str]] = {}
        for writer in all_ops(graph.operations):
            storage_name = _loop_carry_mutation_target(writer, op_by_name)
            if storage_name is None or writer.get_name() in carry_update_edges:
                continue
            if residency_by_buf.get(storage_name) is not None:
                continue
            edge = self._carry_writer_edge(
                writer, storage_name, op_by_name, prep_cache, graph=graph
            )
            if edge is not None:
                carry_update_edges[writer.get_name()] = edge
                self._carry_writers.setdefault(storage_name, []).append(
                    writer.get_name()
                )
                continue
            logger.warning(
                "loop carry %s stays in HBM: its writer %s has no ownership edge",
                storage_name,
                writer.get_name(),
            )
            # Warned here, so _warn_spilled_carries must not warn again.
            self._carry_writers.pop(storage_name, None)
            residency_by_buf[storage_name] = "loop carry writer ownership unavailable"
            for name in [
                name
                for name, edge in carry_update_edges.items()
                if edge.buf_name == storage_name
            ]:
                del carry_update_edges[name]
        return self._carry_writers

    @staticmethod
    def _carry_writer_edge(
        writer: Operation,
        storage_name: str,
        op_by_name: dict[str, Operation],
        prep_cache: dict,
        *,
        graph: GraphLowering | None = None,
    ) -> Optional[ResidencyEdge]:
        """The ownership edge for ``writer``'s write through carry ``storage_name``."""
        storage_op = op_by_name.get(storage_name)
        if storage_op is None:
            return None
        storage_write = next(
            (
                dep
                for dep in op_read_writes(storage_op).writes
                if dep.name == storage_name and isinstance(dep, MemoryDep)
            ),
            None,
        )
        write = next(
            (
                dep
                for dep in op_read_writes(writer).writes
                if dep.name == writer.get_name() and isinstance(dep, MemoryDep)
            ),
            None,
        )
        if storage_write is None or write is None:
            return None
        return ResidencyEdge(
            buf_name=storage_name,
            parent_op=storage_op,
            consumer_op=writer,
            write_dep=storage_write,
            read_deps=(write.rename({writer.get_name(): storage_name}),),
            prep_cache=prep_cache,
            local_read_geometry=local_lx_read_geometry(graph, storage_op, writer)
            if graph is not None
            else None,
        )

    @staticmethod
    def _loop_carry_read_edges(
        consumer_op: Optional[Operation],
        carry_update_edges: dict[str, ResidencyEdge],
        prep_cache: dict,
        *,
        graph: GraphLowering | None = None,
    ) -> dict[str, ResidencyEdge]:
        """Storage-ownership edges for ``consumer_op``'s reads of carry updates.

        A carry update writes through the carry's storage, so a later read of the
        update's name reads the storage's bytes. The update itself is never an LX
        buffer, so its ordinary producer -> consumer edge is excluded, and without
        this edge nothing ties a resident storage's ownership to that reader. Each
        returned edge, keyed by storage name, compares the storage's write with the
        reader's accesses renamed onto the storage, as
        :meth:`_loop_carry_update_edge` does for the update's own write. A
        reader that reaches one storage through several reads gets one edge
        holding them all.
        """
        if consumer_op is None:
            return {}
        edges: dict[str, ResidencyEdge] = {}
        for dep in op_read_writes(consumer_op).reads:
            carry_edge = carry_update_edges.get(dep.name)
            if carry_edge is None or not isinstance(dep, MemoryDep):
                continue
            storage_name = carry_edge.buf_name
            read = dep.rename({dep.name: storage_name})
            edge = edges.get(storage_name)
            if edge is not None:
                edge.read_deps += (read,)
                continue
            edges[storage_name] = ResidencyEdge(
                buf_name=storage_name,
                parent_op=carry_edge.parent_op,
                consumer_op=consumer_op,
                write_dep=carry_edge.write_dep,
                read_deps=(read,),
                prep_cache=prep_cache,
                local_read_geometry=local_lx_read_geometry(
                    graph, carry_edge.parent_op, consumer_op
                )
                if graph is not None
                else None,
            )
        return edges

    @staticmethod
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

    @property
    def _solver_generates_divisions(self) -> bool:
        """Whether the solver this allocator feeds generates divisions at all
        (``generates_divisions()``).

        The others read ``core_divisions`` and ``cd_parent_matches`` exactly as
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
        return (
            config.auto_coarse_tiling
            and self.layout_planning.chooses_tilings()
            and self.layout_planning.generates_divisions()
        )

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
        mutated_buffers = _mutation_target_names(graph)
        partial_lx_reads = partial_lx_read_names(graph)
        return [
            name
            for name in graph.graph_input_names
            if self._input_residency_reason(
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

    def _clone_divisions_and_matches(
        self,
        input_name: str,
        consumers: list[Operation],
        divisions: dict[str, list[CoreDivisionAndTiling]],
        prep_cache: dict,
        *,
        clone_view_failure: Callable[[PerCoreView], Optional[str]] | None = None,
    ) -> tuple[list[CoreDivisionAndTiling], dict[str, list[tuple[int, int]]]]:
        """Determine the core divisions which are applicable to the clone
        node based on the read per core views of the clone's consumers.

        A consumer's view is how that consumer slices the input through its own
        loop. The clone writes the same slices through a loop over the input's
        own shape, and ``clone_view_failure`` says why it cannot for a given
        view (``None`` when it can). A view the clone cannot own is offered to
        no consumer: the push would otherwise fail on it after the solve, when
        the LX address is already assigned (issue #7013).

        A consumer that *broadcast-reads* the input -- its view covers fewer
        cores than its division runs, because it splits an axis the input does
        not have -- is skipped. There is no single-base LX broadcast, so the
        cores without a local copy would read stale scratchpad; the same
        predicate rejects the buffer in ``get_ncores_for_buffers``, and by then
        the division is committed and ``_post_solve`` can only raise. This is
        the whole broadcast defense on this edge: unlike a producer-consumer
        edge, a clone has no write-view of its own for
        ``ResidencyEdge.match_pairs`` to compare against, since the clone's
        view *is* the consumer's.

        The applicable core divisions are found and returned as a list of
        ``CoreDivisionAndTiling`` objects. The mapping such that the clone output
        per core view matches a given op's read per core view is returned
        where the mapping exists for each consumer. When solved the parent
        output per core view must match that of all consumers to be placed.
        This forces correctness at solve time rather than pre-pruning by
        finding the intersection of core divisions.
        """
        clone_divs: list[CoreDivisionAndTiling] = []
        clone_views: list[PerCoreView] = []
        unowned_views: list[PerCoreView] = []
        matches: dict[str, list[tuple[int, int]]] = {}
        for consumer in consumers:
            cname = consumer.get_name()
            consumer_divs = divisions[cname]
            rw = op_read_writes(consumer)
            read_dep = next(
                (
                    r
                    for r in rw.reads
                    if r.name == input_name and isinstance(r, MemoryDep)
                ),
                None,
            )
            write = next((w for w in rw.writes if isinstance(w, MemoryDep)), None)
            if read_dep is None or write is None:
                matches[cname] = []
                continue
            views = self._views_for_divs(
                consumer, read_dep, input_name, consumer_divs, prep_cache
            )
            pairs: list[tuple[int, int]] = []
            for j, (view, _, repr_ok) in enumerate(views):
                if not repr_ok:
                    continue
                # ``num_cores`` is the division's core count; the split product
                # is what the view covers. They differ exactly on a broadcast
                # read (see the docstring).
                if math.prod(f for _, f in view.work_slice_dims) != view.num_cores:
                    continue
                k = next(
                    (
                        idx
                        for idx, candidate in enumerate(clone_views)
                        if candidate.same_partition(view)
                    ),
                    None,
                )
                if k is None:
                    if any(v.same_partition(view) for v in unowned_views):
                        continue
                    failure = clone_view_failure(view) if clone_view_failure else None
                    if failure is not None:
                        logger.debug(
                            "[lx input clone] %s: clone cannot own view %s read "
                            "by %s: %s",
                            input_name,
                            dict(view.work_slice_dims),
                            cname,
                            failure,
                        )
                        unowned_views.append(view)
                        continue
                    cd = consumer_divs[j]
                    per_sym = cd.splits
                    # Project onto the input: a consumer split on an axis the
                    # input lacks (e.g. a matmul's free dim) does not slice the
                    # input, so it must not count toward the clone's cores.
                    # Otherwise the cores_used check below cannot reject a
                    # broadcast read.
                    read_syms = read_dep.index.free_symbols
                    k = len(clone_divs)
                    clone_divs.append(
                        CoreDivisionAndTiling(
                            splits={
                                sym: split
                                for sym, split in per_sym.items()
                                if split > 1 and sym in read_syms
                            },
                            # A clone op cannot have a reduction split.
                            reduction_syms=frozenset(),
                        )
                    )
                    clone_views.append(view)
                # No core-count check here: ``same_partition`` already demands
                # equal core counts, and the guard above ties each view's count
                # to its division's.
                pairs.append((k, j))
            matches[cname] = pairs
        # An empty ``clone_divs`` means no consumer matched the clone under any
        # division, so it has no valid core division. Return it empty rather than
        # fabricating a whole-buffer fallback that no consumer matches: the caller
        # drops such a clone (it can never reside), keeping it out of the solver's
        # >=1-division invariant.
        return clone_divs, matches

    @staticmethod
    def _parent_residency_edges(
        consumer_op: Optional[Operation],
        parent_names: list[str],
        op_by_name: dict[str, Operation],
        prep_cache: dict,
        residency_by_buf: dict[str, Optional[str]],
        *,
        graph: GraphLowering | None = None,
    ) -> dict[str, ResidencyEdge]:
        """One :class:`ResidencyEdge` per divided producer this op reads, which
        decides both which candidate pairs are compatible and which producers
        are excluded from matching altogether. A producer with no entry can host
        no residency for this consumer at all."""
        if consumer_op is None:
            return {}
        consumer_reads = op_read_writes(consumer_op).reads
        edges: dict[str, ResidencyEdge] = {}
        for parent in parent_names:
            if parent not in op_by_name:
                continue
            # A padded contraction is legal only through the separately
            # certified physical-width copy, never a direct slicing match.
            if prefix_lx_contraction_axis(op_by_name[parent], consumer_op) is not None:
                continue
            edge = build_residency_edge(
                parent,
                op_by_name[parent],
                consumer_op,
                consumer_reads,
                residency_by_buf.get(parent, "not in graph"),
                prep_cache,
                local_read_geometry=local_lx_read_geometry(
                    graph, op_by_name[parent], consumer_op
                )
                if graph is not None
                else None,
            )
            if edge is not None:
                edges[parent] = edge
        return edges

    def _cd_parent_matches(
        self,
        edges: dict[str, ResidencyEdge],
        consumer_divs: list[CoreDivisionAndTiling],
        divisions: dict[str, list[CoreDivisionAndTiling]],
    ) -> dict[str, list[tuple[int, int]]]:
        """Physical slicing-match pairs for each divided producer this op reads:
        the pair-table materialization of :meth:`_parent_residency_edges`.

        The pairing is the per-core-view comparison ``get_ncores_for_buffers``
        uses -- correct across reductions/reshapes, where a coeff-keyed
        signature would conflate axes.
        """
        return {
            parent: edge.match_pairs(
                divisions[parent],
                consumer_divs,
            )
            for parent, edge in edges.items()
        }

    @staticmethod
    def _cap_relayout_groups(
        parent: str,
        consumer: str,
        candidates: list[RelayoutCandidate],
        consumer_divs: list[CoreDivisionAndTiling],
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
        matches for free, per ``_cd_parent_matches``) are kept regardless of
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

    @staticmethod
    def _relayout_consumer_costs(
        consumer_op, consumer_divs, parent, candidates, *, program: LoopProgram
    ):
        """Reuse the execution model to shortlist copies feeding this consumer.

        Price this input in LX and the remaining arguments in HBM. The solver
        still decides their actual placement and prices complete bundles.
        Extract once per consumer division, not once per source/destination pair.
        """
        from torch_spyre._inductor.cost_model import predict_ops
        from torch_spyre._inductor.cost_features import extract_op_features
        from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices

        is_lx = {dep.name: False for dep in op_read_writes(consumer_op).reads}
        is_lx[consumer_op.get_name()] = False
        is_lx[parent] = True
        candidate_work_slices = [
            _work_slices(consumer_op, division) for division in consumer_divs
        ]
        # The same op under every division: what its reads alone decide (their
        # device coordinates and contiguous axes) is memoized by the feature
        # extractor, so only the division-dependent part is recomputed.
        return {
            j: float(
                predict_ops(
                    [
                        extract_op_features(
                            consumer_op,
                            _work_slices(consumer_op, consumer_divs[j]),
                            program=program,
                            is_lx=is_lx,
                            candidate_work_slices=candidate_work_slices,
                        )
                    ],
                    params=_COST_PARAMS,
                )
            )
            for j in sorted({c.consumer_division for c in candidates})
        }

    def _cd_parent_relayouts(
        self,
        graph: GraphLowering,
        consumer_op: Optional[Operation],
        consumer_divs: list[CoreDivisionAndTiling],
        parent_names: list[str],
        divisions: dict[str, list[CoreDivisionAndTiling]],
        op_by_name: dict[str, Operation],
        prep_cache: dict,
        residency_by_buf: dict[str, Optional[str]],
        cd_parent_matches: Optional[dict[str, list[tuple[int, int]]]] = None,
        *,
        carry_writers: Mapping[str, Sequence[str]],
        pair_costs: dict[tuple, Optional[RelayoutPrice]],
        view_groups: dict[str, dict[object, int]],
        program: LoopProgram,
    ) -> dict[str, list[RelayoutCandidate]]:
        """Priced relayout candidates for each divided producer this op reads.

        Sibling of :meth:`_cd_parent_matches`: where that method records the
        division pairs whose per-core views are EQUAL (residency is free), this
        one records the pairs whose views DIFFER but are relayout-compatible -
        the producer could stay LX-resident by paying a shuffle - as
        :class:`RelayoutCandidate` records priced by the fitted relayout law. The division-independent edge gates (single non-indirect
        write, activation source, pointwise-or-matmul consumer, ...) mirror
        ``collect_lx_relayout_plans``, with one addition that only this path
        has: the sum after a counted loop may read a copy of the loop's carry
        (``solver_relayout_edge_context``). A carry that another op writes
        after the loop is no source. ``carry_writers`` is what
        ``_add_carry_writer_edges`` returns; it is a required argument, so the
        writers are recorded before any candidate is built. The per-pair gates
        (permutation compatibility, projectable ownership on both frames, the
        law's fitted split range) live in ``solver_relayout_pair_price``. Gated
        on the solver's ``decides_lx_relayouts``, ``config.lx_planner_relayout``
        and ``config.lx_solver_relayout``.

        ``cd_parent_matches`` (the caller's own ``_cd_parent_matches`` result)
        gives a coarse-tiled parent's cap-and-rank step the other parents'
        already-free divisions, so it won't drop the one group that would let
        this parent join them.

        ``pair_costs`` caches ``solver_relayout_pair_price`` by geometry for the
        whole plan; the caller owns it.

        ``view_groups`` is the plan's interning table of destination views,
        per parent, shared by every consumer's call in one plan so that two
        consumers reading the same view of a parent share one group. The caller
        owns it; it is a required argument so a call cannot silently start a
        fresh table and split a group.

        ``program`` is the graph's; it scales a candidate's copy cost by how
        often the parent runs.
        """
        if (
            not self._decides_lx_relayouts
            or not config.lx_planner_relayout
            or not config.lx_solver_relayout
            or config.ktir_emitter
        ):
            return {}
        if consumer_op is None:
            return {}
        relayouts: dict[str, list[RelayoutCandidate]] = {}
        for parent in parent_names:
            if parent not in op_by_name:
                continue
            # The source must be residency-eligible: a relayout keeps it in LX.
            if residency_by_buf.get(parent, "not in graph") is not None:
                continue
            # One copy serves every reader of its view. A carry that another op
            # writes after the loop (the copy-back of an in-place collective)
            # has readers before and after that write, so it is no source.
            if parent in carry_writers:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "relayout source %s declined for %s: written after its "
                        "loop by %s",
                        parent,
                        consumer_op.get_name(),
                        ", ".join(carry_writers[parent]),
                    )
                continue
            parent_op = op_by_name[parent]
            padded_axis = prefix_lx_contraction_axis(parent_op, consumer_op)
            context = solver_relayout_edge_context(
                graph, parent_op, consumer_op, parent, op_by_name, program=program
            )
            if context is None:
                continue
            write_dep, read_dep, prod_coords, cons_coords, prod_space, cons_space = (
                context
            )
            local_subrange = (
                local_lx_subrange_geometry(graph, parent_op, consumer_op) is not None
            )
            parent_divs = divisions[parent]
            # Same per-candidate view screens as _cd_parent_matches: the source
            # gets LX-pinned exactly like a matched producer, so the same
            # coherence bars apply (unrepresentable slicing). A partial-reduction
            # write is the exception: a matmul's finished value is offered only
            # as the source of a completed-reduction copy. Movement is checked
            # on the complete per-core views.
            prod_views: list[Optional[PerCoreView]] = []
            prod_reductions: list[Optional[CompletedReduction]] = []
            for cd, (view, partial, repr_ok) in zip(
                parent_divs,
                self._views_for_divs(
                    parent_op, write_dep, parent, parent_divs, prep_cache
                ),
            ):
                reduction = None
                if repr_ok and partial:
                    # A split reduction leaves its finished value on one core of
                    # each reduction group. The copy reads only those cores, so
                    # the source stays pinned for it. No consumer reads the
                    # buffer directly. A local subrange of the result is not
                    # certified after a completed-reduction copy.
                    if not local_subrange and config.lx_completed_reduction_relayout:
                        reduction = _completed_reduction_for_div(
                            parent_op, write_dep, parent, cd, prep_cache
                        )
                prod_views.append(
                    view if repr_ok and (not partial or reduction is not None) else None
                )
                prod_reductions.append(reduction)
            cons_views: list[Optional[PerCoreView]] = [
                view if repr_ok else None
                for view, _partial, repr_ok in self._views_for_divs(
                    consumer_op, read_dep, parent, consumer_divs, prep_cache
                )
            ]
            device_dims = list(parent_op.layout.device_layout.device_size)
            out_elems = math.prod(device_dims)
            dtype_bytes = parent_op.get_dtype().itemsize

            # Ownership must project into loop symbols on both frames (the
            # committed path's work_division_from_view gates), cached per view:
            # several candidates often induce the same view. The projected
            # division is kept (not just a bool) because the transition gate
            # below compares source and destination divisions for equality.
            projected: dict[tuple, Optional[TensorWorkDivision]] = {}

            def _projected(view, coords, space, frame) -> Optional[TensorWorkDivision]:
                key = (view, frame)
                if key not in projected:
                    try:
                        projected[key] = work_division_from_view(
                            view, device_dims, coords, space
                        )
                    except ValueError:
                        projected[key] = None
                return projected[key]

            # A coarse-tiled CANDIDATE can never host a relayout, for the same
            # reasons a coarse-tiled op cannot in general (a tiled candidate's
            # buffer is per-tile scratch). The loop-membership edge gate covers
            # hint-materialized tiling decided before the solve; once the
            # unified-tiling work (#3923) makes tiling a per-candidate solver
            # choice, cd.tiling is the only marker. Written via getattr so it
            # is inert until that lands.
            def _candidate_tiled(cd) -> bool:
                tiling = getattr(cd, "tiling", None)
                return tiling is not None and not getattr(tiling, "is_untiled", True)

            # solver_relayout_edge_context's same-tile-group exception admits a
            # coarse-tiled parent/consumer pair: that candidate's copy runs
            # once per loop trip, not once total, so its price must scale by
            # how often the parent runs or the solver sees an under-priced
            # option that could out-rank a correctly-priced alternative whose
            # real total cost is actually lower (cyang49's PR #5057 review).
            # The program answers for a parent placed in a body, member or not.
            loop_trip_count = program.executions_estimate(parent_op)

            # The per-core LX span of a view (#3440's reservation for a relayout
            # member). Unavailable (non-standard arrangement, an unsplittable
            # stick axis) is a decline, as on the committed path: without a
            # size the copy cannot be placed, so the pair is never offered.
            spans: dict[PerCoreView, Optional[int]] = {}

            def _span(view: PerCoreView) -> Optional[int]:
                if view not in spans:
                    try:
                        spans[view] = partition_footprint(parent_op.layout, view)
                    except (TypeError, ValueError) as exc:
                        logger.debug(
                            "[lx solver relayout] %s: span unavailable for view %s: %s",
                            parent,
                            dict(view.work_slice_dims),
                            exc,
                        )
                        spans[view] = None
                return spans[view]

            candidates: list[RelayoutCandidate] = []
            # Destination views are interned per parent across every consumer
            # of this solve: two consumers whose candidates land on the same
            # physical view of the same parent share one group, hence one
            # shuffle (interned by ownership, so spelling cannot split a group).
            parent_groups = view_groups.setdefault(parent, {})
            for i, pv in enumerate(prod_views):
                if pv is None or _candidate_tiled(parent_divs[i]):
                    continue
                reduction = prod_reductions[i]
                for j, cv in enumerate(cons_views):
                    # Physical ownership, not structural equality: two slot
                    # spellings of one partition are a match, never a shuffle.
                    if cv is None or (reduction is None and pv.same_partition(cv)):
                        continue
                    if (
                        padded_axis is not None
                        and dict(cv.work_slice_dims).get(padded_axis, 1) != 1
                    ):
                        # Uniform tail gaps apply only to a full K row. A K
                        # split would require ragged ownership/offset support.
                        continue
                    if (
                        local_subrange
                        and local_lx_subrange_certificate(
                            graph, parent_op, consumer_op, cv, cv
                        )
                        is None
                    ):
                        continue
                    if _candidate_tiled(consumer_divs[j]):
                        continue
                    ncores = parent_divs[i].cores_used
                    dst_cores = consumer_divs[j].cores_used
                    # The committed collector's consumer rules (#3440): the core
                    # domains, then the gather rule on the destination view; the
                    # geometric half is movement_supported's, inside the pair cost.
                    # A split-reduction source takes the completed-reduction
                    # route rules in its pair cost instead.
                    if reduction is None:
                        if core_domain_rejection(ncores, dst_cores):
                            continue
                        if grouped_gather_rejection(consumer_op, ncores, cv):
                            continue
                    if _projected(pv, prod_coords, prod_space, "prod") is None:
                        continue
                    # The relayout copy iterates the producer's shape, so the
                    # destination view must also project on the producer frame
                    # (materialize_lx_relayouts commits it there and raises).
                    if _projected(cv, prod_coords, prod_space, "prod") is None:
                        continue
                    # The shuffle iterates the physical producer domain. Its
                    # source 832-column partitions cannot project into the
                    # later logical-K=3200 frame (800 columns per quarter).
                    # Certify both copy operands on the domain they execute;
                    # the unsplit-K reader's view was checked independently.
                    copy_coords, copy_space, copy_frame = (
                        (prod_coords, prod_space, "prod")
                        if padded_axis is not None or local_subrange
                        else (cons_coords, cons_space, "cons")
                    )
                    src_division = _projected(pv, copy_coords, copy_space, copy_frame)
                    dst_division = _projected(cv, copy_coords, copy_space, copy_frame)
                    if src_division is None or dst_division is None:
                        continue
                    # Distinct per-core views that collapse to one logical work
                    # division would codegen as a plain identity copy with the
                    # cross-core movement silently omitted (#3926); the solver
                    # must never be offered such a pair. A completed reduction
                    # is exempt: its source cores are named explicitly.
                    if (
                        reduction is None
                        and _unsupported_relayout_transition_reason(
                            src_division, dst_division
                        )
                        is not None
                    ):
                        continue
                    source_span, destination_span = _span(pv), _span(cv)
                    if (
                        source_span is None
                        or destination_span is None
                        or destination_span > self.size
                    ):
                        continue
                    # The same (source view, destination view, cores, tensor
                    # geometry) recurs across structurally identical ops (the
                    # unrolled KV blocks of attention).
                    key = (
                        pv,
                        cv,
                        reduction,
                        ncores,
                        dst_cores,
                        tuple(device_dims),
                        out_elems,
                        dtype_bytes,
                    )
                    if key not in pair_costs:
                        if reduction is None:
                            pair_costs[key] = solver_relayout_pair_price(
                                pv,
                                cv,
                                ncores,
                                device_dims,
                                out_elems,
                                dtype_bytes,
                                destination_num_cores=dst_cores,
                            )
                        else:
                            pair_costs[key] = completed_reduction_pair_price(
                                pv,
                                cv,
                                reduction,
                                ncores,
                                device_dims,
                                out_elems,
                                dtype_bytes,
                                destination_num_cores=dst_cores,
                            )
                    price = pair_costs[key]
                    if price is None:
                        continue
                    # An ordinary relayout is offered only at a price the law was
                    # fitted for: a gather into a matmul's replicated operand
                    # measured well above it outside that range. A copy of a
                    # finished split reduction has no fitted price; it is offered
                    # at the law's estimate, which measured within 2% of the HBM
                    # path it replaces on the replicated matmul-operand geometry
                    # (see the PR description).
                    if reduction is None and not price.fitted:
                        continue
                    # pair_costs is a plan-wide cache keyed on geometry alone
                    # (shared across parents), so the trip multiplier is
                    # applied to this candidate's own cost, never written
                    # back into the cached value.
                    cost = price.ns * loop_trip_count
                    candidates.append(
                        RelayoutCandidate(
                            parent=parent,
                            consumer=consumer_op.get_name(),
                            source_division=i,
                            consumer_division=j,
                            group=_intern_view_group(parent_groups, cv),
                            source_view=pv,
                            destination_view=cv,
                            cost_ns=cost,
                            source_footprint_bytes=source_span,
                            destination_footprint_bytes=destination_span,
                            reduction=reduction,
                        )
                    )
            consumer_costs = None
            cap = config.lx_solver_relayout_groups_per_edge
            if cap > 0 and len({c.group for c in candidates}) > cap:
                try:
                    consumer_costs = self._relayout_consumer_costs(
                        consumer_op,
                        consumer_divs,
                        parent,
                        candidates,
                        program=program,
                    )
                except (ValueError, RuntimeError, TypeError) as exc:
                    logger.warning(
                        "relayout shortlist consumer cost unavailable for %s: %s; "
                        "using copy cost only",
                        consumer_op.get_name(),
                        exc,
                    )
            sibling_pinned = _sibling_pinned_divisions(
                parent, parent_op, cd_parent_matches
            )
            candidates = self._cap_relayout_groups(
                parent,
                consumer_op.get_name(),
                candidates,
                consumer_divs,
                consumer_costs,
                sibling_pinned,
            )
            if candidates:
                relayouts[parent] = candidates
                logger.debug(
                    "[lx solver relayout] %s -> %s: %d priced candidate pair(s), "
                    "cheapest %.1f ns",
                    parent,
                    consumer_op.get_name(),
                    len(candidates),
                    min(c.cost_ns for c in candidates),
                )
        return relayouts

    @staticmethod
    def _views_for_divs(
        op, dep, buf_name, divs: list[CoreDivisionAndTiling], prep_cache: dict
    ):
        """Per-core views of ``buf_name`` for each candidate division of ``op``.

        The candidate-invariant prep is computed once and shared through
        ``prep_cache``, so cost scales with the op rather than its candidate
        count. A tiled division is reported unrepresentable: these views pair
        clones and relayout copies on core ownership alone, and a tiled
        candidate would also have to agree tile by tile.
        """
        return [
            _view_for_div(op, dep, buf_name, cd, prep_cache)
            if not cd.tile_splits
            else (PerCoreView((), (), num_cores=cd.cores_used), False, False)
            for cd in divs
        ]


def _cpsat_solver_class() -> type[MemoryPlanSolver]:
    """``CpSatLayoutSolver``, or ``FirstFitLayoutSolver`` when ortools is
    unavailable.

    Resolved to a class once, when the allocator is selected, so the
    capabilities the allocator asks of it are the chosen solver's.
    ``ilp_solver_ortools`` imports without ortools and leaves ``cp_model``
    ``None``; it is imported lazily so every non-cpsat path skips it.
    """
    from torch_spyre._inductor.scratchpad import ilp_solver_ortools

    if ilp_solver_ortools.cp_model is not None:
        return ilp_solver_ortools.CpSatLayoutSolver
    # Once per process: this runs for every compile.
    warn_once(
        logger,
        "cpsat_unavailable",
        "cpsat layout solver unavailable (%s); falling back to first-fit placement.",
        ilp_solver_ortools._CP_MODEL_IMPORT_ERROR or "ortools is not installed",
    )
    return FirstFitLayoutSolver


_PLACEMENT_SOLVERS: dict[str, type[MemoryPlanSolver]] = {
    "bestfit": BestFitLayoutSolver,
    "firstfit": FirstFitLayoutSolver,
    "simulated_annealing": SimulatedAnnealingLayoutSolver,
}


def select_allocator() -> ScratchpadAllocator:
    """Build the scratchpad allocator and inject its layout solver from config.

    This is the single place that maps config to an (allocator, solver) pair, so
    the allocators themselves take an explicit solver factory and never inspect
    config:

    * Without ``co_optimizing_lx_planning``, returns a :class:`ScratchpadAllocator`
      instance that solves for LX placement only.
    * With ``co_optimizing_lx_planning``, returns a :class:`CoOptimizingAllocator`
      instance. ``"simulated_annealing"`` is served by
      :class:`SaCoOptimizingSolver`, the joint work-division + LX engine.
      Otherwise a core-division-capable factory (currently only ``"cpsat"``, and
      only when ortools is available) is used directly; every other factory is
      placement-only, so co-optimization with it raises ``ValueError``.

    The annealer is deliberately its own engine rather than one class in two
    modes (unlike the cpsat pair, where the same solver simply does less work):
    the layout-only annealer stays a usable :class:`MemoryPlanSolver`, while the
    joint engine composes the same packer and adds the division moves. Do not
    merge them.
    """
    size = _lx_planning_size()

    if config.layout_solver == "cpsat":
        solver_cls = _cpsat_solver_class()
    else:
        try:
            solver_cls = _PLACEMENT_SOLVERS[config.layout_solver]
        except KeyError:
            raise ValueError(
                f"Invalid layout_solver config option '{config.layout_solver}'. "
                f"Valid options are: {', '.join(['cpsat', *_PLACEMENT_SOLVERS])}."
            )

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
        if config.layout_solver == "simulated_annealing":
            return CoOptimizingAllocator(
                layout_planning=SaCoOptimizingSolver, size=size
            )
        if not solver_cls.chooses_core_divisions():
            raise ValueError(
                f"co_optimizing_lx_planning=True with layout_solver="
                f"'{config.layout_solver}' has no core-division-capable "
                "solver to co-optimize with (this requires layout_solver="
                "'cpsat' with ortools installed, or "
                "layout_solver='simulated_annealing'). Set "
                "co_optimizing_lx_planning=False (or "
                "CO_OPTIMIZING_LX_PLANNING=0) to use placement-only solving."
            )
        # chooses_core_divisions() holds exactly for CoreDivisionLayoutSolver
        # subclasses (MemoryPlanSolver.__init_subclass__ checks it).
        return CoOptimizingAllocator(
            layout_planning=cast(type[CoreDivisionLayoutSolver], solver_cls),
            size=size,
            post_optimization_passes=post_optimization_passes,
        )

    return ScratchpadAllocator(
        layout_planning=solver_cls,
        size=size,
        post_optimization_passes=post_optimization_passes,
    )


def solve_decides_work_division() -> bool:
    """Whether the LX planning solve chooses the split of every op it can
    enumerate, so work division can be left to it (``defer_work_division``).

    True exactly when :func:`select_allocator` builds a
    :class:`CoOptimizingAllocator` with a native core-division engine: simulated
    annealing, or CP-SAT with ortools. Keep the two in step. Every
    placement-only allocator keeps the committed split as it is.
    """
    if not (config.lx_planning and config.co_optimizing_lx_planning):
        return False
    if config.layout_solver == "simulated_annealing":
        return True
    if config.layout_solver == "cpsat":
        return _cpsat_solver_class().chooses_core_divisions()
    solver_cls = _PLACEMENT_SOLVERS.get(config.layout_solver)
    # An unknown solver is select_allocator's error to raise, not this one's.
    return solver_cls is not None and solver_cls.chooses_core_divisions()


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
    *,
    lx_relayout_plans: list[LXRelayoutPlan] | None = None,
) -> None:
    """Assign LX scratchpad addresses to eligible buffers in a lowered graph.

    Called after stickification and core-division are complete. Graph operations
    are expected to be in topological order as guaranteed by GraphLowering.

    Args:
        graph: Lowered graph to plan scratchpad memory for.
        allocator: Allocator strategy to use. Defaults to the config-selected
            allocator (see :func:`select_allocator`).
        lx_relayout_plans: Plans from immediately preceding ownership anchoring.
            None requests collection; an empty list is a completed empty result.
            The caller must not mutate the graph between collection and this call.
    """
    if allocator is None:
        allocator = select_allocator()
    span_overflow = _plan_span_overflow(allocator, graph)
    try:
        allocator.plan_allocation(
            graph,
            lx_relayout_plans=lx_relayout_plans,
            span_overflow_menus=span_overflow.menus,
        )
    except SolveError as error:
        # Strong exception guarantee: SolveError comes from the solve, or from the
        # span-overflow menu check before it (``_division_map``), before the
        # allocator commits divisions, relayouts or addresses, and select_allocator
        # configures no pre-passes. The one change to the graph before it is
        # _plan_span_overflow's: the span-overflow groups the solve cannot take,
        # tiled with the planner's tilings, which the fallback keeps. So the
        # first-fit fallback replans the graph with the work divisions already
        # committed and plans no LX relayouts: no placement-only solver
        # supports paired buffers.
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
            FirstFitLayoutSolver,
            size=_lx_planning_size(),
            post_optimization_passes=allocator.post_optimization_passes,
        ).plan_allocation(graph)
