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

"""Apply a solved plan to the lowering (:func:`apply_plan`).

The solve leaves its decisions on the graph's nodes and edges: an LX
``address`` for each resident node and a ``spill_reason`` for the others, the
``chosen_division`` of a node with candidate divisions, the ``chosen_relayout``
of a read served from a relayout copy, and on a loop carry its planned
``drain``. :func:`apply_plan` reads them off ``graph.planned`` and their edges
and writes them into the lowering: the chosen tilings, the core divisions and
the LX views, then input and output clones, post-loop drains, each buffer's LX
allocation, and the relayouts the solve committed. Where work division was
left to the solve (``divides_later``) it may also stage a spilled matmul result
for its collective in LX the solve left unused, and it logs the decisions and
the loop carries left in HBM. Last, it removes the read copies whose consumer
is proven to read the source directly under the plan.
"""

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Optional

import sympy
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, Operation, TensorBox

from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_facts import (
    JOINT_TILING_AND_DIVISION_ATTR,
    enclosing_loops,
)
from torch_spyre._inductor.loop_node import all_ops, flat_view
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.optimizer.builder import relayout_copy_name
from torch_spyre._inductor.optimizer.carries import loop_carry_update_edge
from torch_spyre._inductor.optimizer.divisions import (
    hard_domain_violation,
    split_option_is_legal,
)
from torch_spyre._inductor.optimizer.graph import (
    GraphNode,
    CoreDivisionAndTiling,
    SpyreOptimizationGraph,
    ceil_div,
)
from torch_spyre._inductor.optimizer.memory_block import MemoryBlock
from torch_spyre._inductor.optimizer.steps import Relayout
from torch_spyre._inductor.pass_utils import (
    PerCoreView,
    _is_matmul_op,
    op_read_writes,
    op_short_name,
    origin_in_graph,
)
from torch_spyre._inductor.read_copy_elision import elide_proven_read_copies
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    _clear_loop_membership_metadata,
    _collective_stage_storage_is_private,
    _drained_accesses,
    _extern_kernel_in_live_range,
    _hoisted_input_clone_entry,
    _post_loop_collective_accesses,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    apply_chosen_tilings,
    planned_splits,
)
from torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver import (
    first_gap,
    free_gaps,
)
from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
from torch_spyre._inductor.scratchpad.lx_relayout import (
    FiredRelayoutGroup,
    LXRelayoutPlan,
    check_completed_reduction_plans,
    materialize_lx_relayouts,
    partition_footprint,
)
from torch_spyre._inductor.scratchpad.utils import (
    _is_tiled_advancing,
    _would_produce_lx_back_gap,
    buffer_not_read_in_full,
    clone_at_graph_boundaries,
    get_buffer_users,
    get_ncores_for_buffers,
    liveness,
    round_up_to_alignment,
)
from torch_spyre._inductor.optimizer.pins import (
    decide_left_divisions,
    pin_division,
)

# The allocator's logger: the logs keep the name they are filtered by.
logger = get_inductor_logger("scratchpad.allocator")


def apply_plan(lowering: GraphLowering, graph: SpyreOptimizationGraph) -> None:
    """Write the solved ``graph`` into ``lowering``: the relayouts the solve
    committed, then the tilings, divisions and LX views it chose, then the
    spill reasons, the allocation (:func:`_push_allocation`) and the pinning
    log, and last the removal of the read copies the plan made unnecessary.

    Each step reads only what was decided. Divisions are committed only where
    work division was left to the solve (``divides_later``); elsewhere every
    division was committed before planning. Where it was left to the solve,
    once the views are committed, spilled matmul results may be staged for
    their collectives (:func:`_stage_collective_outputs`), and the decisions
    and the loop carries left in HBM are logged.
    """
    with timing_recorder.stage("stage:Scratchpad:finalize_relayout"):
        accepted_lx_relayouts = fired_relayout_plans(graph)
    with timing_recorder.stage("stage:Scratchpad:post_solve"):
        apply_chosen_tilings(graph, lowering)
        check_priced_footprints(graph, lowering)
        if _chose_divisions(graph):
            commit_divisions(graph, lowering)
        # Work division left to this solve (``divide_later``): an op the
        # solve committed no division to keeps the split the pass would have
        # given it, exactly as when the pass ran up front.
        decide_left_divisions(graph)
        check_completed_reduction_plans(lowering, accepted_lx_relayouts)
        commit_lx_views(graph, lowering, accepted_lx_relayouts)
        if _chose_divisions(graph):
            _stage_collective_outputs(graph, lowering)
            log_solver_decisions(graph, lowering)
            _warn_spilled_carries(graph)
    with timing_recorder.stage("stage:Scratchpad:spill_reasons"):
        reasons = _spill_reasons(graph, lowering)
    with timing_recorder.stage("stage:Scratchpad:push_allocation"):
        _push_allocation(graph, lowering, accepted_lx_relayouts)
    with timing_recorder.stage("stage:Scratchpad:log_pinning"):
        _log_lx_pinning(lowering, reasons)
    # Last: whether a consumer may read its source directly depends on the
    # division and the layouts written above.
    with timing_recorder.stage("stage:Scratchpad:elide_read_copies"):
        elide_proven_read_copies(lowering)


def _chose_divisions(graph: SpyreOptimizationGraph) -> bool:
    """Whether the solve chose the divisions: work division was left to it
    (``divides_later``). Otherwise every division was committed before
    planning."""
    return graph.divides_later


def fired_relayout_plans(graph: SpyreOptimizationGraph) -> list[LXRelayoutPlan]:
    """Turn the solver's fired relayouts into materializable plans.

    The solver already guaranteed what the group needs to be sound: the
    copy's residency IS the decision, the served consumers' division pairs are
    pinned by the literals that require the copy resident, and the 2D
    no-overlap kept source and copy disjoint. The ``chosen_relayout`` of each
    fired read carries the views the enumeration priced, so nothing is
    re-derived here: the fired reads regroup by (source, destination view),
    the committed divisions and the copy's address are checked against them,
    and ``materialize_lx_relayouts`` gets one plan per fired group.
    """
    fired = [
        read
        for consumer in graph.planned
        for read in consumer.parents()
        if read.chosen_relayout is not None
    ]
    plans: list[LXRelayoutPlan] = []
    for group in FiredRelayoutGroup.from_chosen(
        read.chosen_relayout for read in fired if read.chosen_relayout is not None
    ):
        # In the order of ``group.members``: by consumer.
        reads = sorted(
            (
                read
                for read in fired
                if read.chosen_relayout is not None
                and read.chosen_relayout.candidate.group_key
                == (group.parent, group.group)
            ),
            key=lambda read: read.child.name,
        )
        source = reads[0].parent
        copy_name = relayout_copy_name(group.parent, group.group)
        copy = next(node for node in graph.planned if node.name == copy_name)
        assert source.chosen_division == group.source_division, (
            f"relayout group {group.parent}/g{group.group} chose source "
            f"division {group.source_division} but {source.chosen_division} "
            "was committed"
        )
        assert source.memory_block.address is not None, (
            f"relayout source {group.parent} has no LX address"
        )
        assert copy.memory_block.address == group.destination_address, (
            f"relayout group {group.parent}/g{group.group}: consumers read the "
            f"copy at {group.destination_address} but it was placed at "
            f"{copy.memory_block.address}"
        )
        for read in reads:
            consumer = read.child
            assert read.chosen_relayout is not None
            candidate = read.chosen_relayout.candidate
            assert consumer.chosen_division == candidate.consumer_division, (
                f"relayout pair ({group.source_division}, "
                f"{candidate.consumer_division}) disagrees with committed "
                f"division {consumer.chosen_division} on {group.parent} -> "
                f"{consumer.name}"
            )
        plans.append(group.plan(source.memory_block.address))
    return plans


def check_priced_footprints(
    graph: SpyreOptimizationGraph, lowering: GraphLowering
) -> None:
    """Every tiled node's applied per-core footprint fits the one it was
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
    for buffer in graph.planned:
        if buffer.chosen_division is None:
            continue
        division = buffer.core_divisions[buffer.chosen_division]
        tiling = division.tiling
        if tiling.is_untiled:
            continue
        layout = lowering.get_buffer(buffer.name).layout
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
                    f"{buffer.memory_block.size} bytes over {partition} cores x "
                    f"{tiling.output_tile_count} tiles"
                )
            raise Unsupported(
                f"{buffer.name}: placed at a per-core footprint of {priced} "
                f"bytes under tiling {tiling.label} ({how}), but the applied "
                f"graph gives {applied}; its LX address is spaced for a "
                "footprint the graph does not have"
            )


def commit_divisions(graph: SpyreOptimizationGraph, lowering: GraphLowering) -> None:
    """Commit the solver's chosen symbol-keyed division onto every op.

    The solver optimizes a core division for all buffers, not just resident
    ones: a resident producer and its consumers are pinned by
    ``_NodeVars.constrain_residency`` to one shared slicing (so those
    commits are mutually consistent), while a spilled
    buffer is free of that gate -- its accesses round-trip through HBM,
    which re-slices on load -- so it takes its most parallel candidate.
    Committing the spilled buffers' divisions too lets the joint solve
    optimize work division across the whole graph, not only the LX-resident
    region.

    Runs on the tiled graph, where ``planned_splits`` restates each
    division. One it cannot restate raises ``Unsupported``, not
    ``SolveError``: the tilings are already applied, so the annealer
    that plans again after a failed solve (``optimizer.replan``) would plan a
    graph it did not see.

    An op whose work division was left to this solve (``divide_later``)
    counts as divided by the work-division pass: committing here decides it,
    and pins the division on its node.
    """
    splits, violations = planned_splits(lowering, graph.planned)
    if violations:
        raise Unsupported("; ".join(violations))
    commits: list[tuple[GraphNode, dict[sympy.Symbol, int]]] = []
    for node in graph.nodes:
        op = node.op
        op_splits = splits.get(op.name)
        if op_splits is None:
            continue
        if not hasattr(op, "iteration_space_ownership") and not (
            node.pins.divide_later
        ):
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
        ) and not split_option_is_legal(op, op_splits):
            raise Unsupported(
                hard_domain_violation(op, op_splits, _chosen_division(graph, op.name))
            )
        commits.append((node, op_splits))
    for node, op_splits in commits:
        pin_division(node, op_splits)


def _chosen_division(
    graph: SpyreOptimizationGraph, name: str
) -> Optional[CoreDivisionAndTiling]:
    """The division the solve chose for the node named ``name``, if any."""
    return next(
        (
            node.core_divisions[node.chosen_division]
            for node in graph.planned
            if node.name == name and node.chosen_division is not None
        ),
        None,
    )


def commit_lx_views(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    accepted_lx_relayouts: Sequence[LXRelayoutPlan],
) -> None:
    """Set ``lx_view``, the per-core view LX holds it under, on every resident
    node the solve left without one.

    Every placed node gets its view here: the one its committed division
    gives it, where every division was committed before planning.
    """
    # A relayout copy is not a graph buffer: materialize_lx_relayouts creates
    # its destination, carrying the plan's view.
    pending = [
        buffer
        for buffer in graph.planned
        if buffer.memory_block.address is not None
        and buffer.memory_block.lx_view is None
        and not isinstance(buffer, Relayout)
    ]
    if not pending:
        return
    # A solver-fired relayout source stays resident under ITS committed view
    # while the consumer it feeds will read the shuffled copy under another.
    # The judge runs on the pre-materialization graph, where that consumer
    # still reads the source directly, so it reports the pair as a
    # mismatch and withholds a view. The plan carries the source view the
    # enumeration priced and the solver committed, so it is authoritative
    # here - the same precedence a plan with fixed divisions gives
    # ``plan.source_view`` when it builds its buffers.
    source_views = {
        plan.source_name: plan.source_view for plan in accepted_lx_relayouts
    }
    # Likewise a drained carry's post-loop accesses still read the carry here;
    # the push repoints them at the drain, so they do not constrain the carry.
    drained_readers = _drained_accesses(
        {node.name: node.drain for node in graph.planned if node.drain is not None}
    )
    _, reasons, views = get_ncores_for_buffers(
        lowering, drained_readers=drained_readers
    )
    for buffer in pending:
        view = source_views.get(buffer.name) or views.get(buffer.name)
        if view is None:
            reason = reasons.get(buffer.name, "physical ownership was not accepted")
            raise Unsupported(f"{buffer.name}: {reason}")
        buffer.memory_block.lx_view = view


def _stage_collective_outputs(
    graph: SpyreOptimizationGraph, lowering: GraphLowering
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

    A staged node gets an address, a view and no spill reason, and its
    ``collective_stage`` names the accesses the push moves onto the drain.
    """
    if not config.lx_collective_output_staging or not clone_at_graph_boundaries():
        return
    # Chosen tilings can insert operations after the solve. Read current
    # graph positions without changing the solver's lifetime records.
    # Not the solve's program: the graph has been edited since it was built.
    program = LoopProgram(lowering)
    current_uses = liveness(program)
    alignment = graph.hardware.alignment
    placed: list[GraphNode] = []
    for b in graph.planned:
        if b.memory_block.address is None:
            continue
        # Use the span actually reserved by the solver, including
        # integer/index buffers and pending relayout copies. The
        # relayout-specific size helper only accepts standard sticks.
        span = _lx_span(b)
        if span is None:
            logger.debug(
                "collective output staging stopped: %s has no chosen division",
                b.name,
            )
            return
        span = round_up_to_alignment(span, alignment)
        placed.append(
            GraphNode(MemoryBlock(b.name, span, [0], address=b.memory_block.address))
        )

    outputs = set(lowering.get_output_names())
    candidates: list[tuple[GraphNode, tuple[Operation, ...]]] = []
    operations = flat_view(lowering.operations)
    for b in graph.planned:
        uses = current_uses.get(b.name, [])
        if b.memory_block.address is not None or b.name in outputs or len(uses) < 2:
            continue
        op, consumer = (operations[i] for i in uses[:2])
        accesses = _post_loop_collective_accesses(
            lowering, b.name, [operations[i] for i in uses[1:]], op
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
            or origin_in_graph(op.origins, lowering.graph) is None
            or origin_in_graph(consumer.origins, lowering.graph) is None
        ):
            continue
        # The collective and every later access read the HBM drain, so the
        # LX value lives only from the producer to the collective.
        lx_uses = uses[:2]
        # A deliberate position-derived sub-range, not the live interval: the
        # producer-to-collective stretch, both outside every loop.
        if _extern_kernel_in_live_range(
            lowering, (lx_uses[0], lx_uses[-1]), excluded_op=consumer
        ):
            continue
        if not _collective_stage_storage_is_private(lowering, op, accesses):
            continue
        if buffer_not_read_in_full(lowering, b.name) or _would_produce_lx_back_gap(
            lowering, b.name, lx_uses
        ):
            continue
        # It must read a relayout copy or a resident node: an LX operand.
        reads = {dep.name for dep in op_read_writes(op).reads}
        if not any(
            read.chosen_relayout is not None
            or (
                read.parent.memory_block.address is not None
                and read.parent.name in reads
            )
            for read in b.reads()
        ):
            continue
        candidates.append((b, accesses))
    if not candidates:
        return
    _, _, views = get_ncores_for_buffers(
        lowering,
        drained_readers={
            b.name: {op.get_name() for op in accesses} for b, accesses in candidates
        },
    )
    for b, accesses in candidates:
        collective = accesses[0]
        view = views.get(b.name)
        if view is None:
            # The ownership judge also rejects K-split writers: only the
            # last reduction cores hold the complete result.
            logger.debug(
                "collective output staging skipped: %s has no accepted ownership",
                b.name,
            )
            continue
        try:
            span = partition_footprint(lowering.get_buffer(b.name).layout, view)
        except (ValueError, TypeError):
            continue
        scratch = GraphNode(MemoryBlock(b.name, span, [0]))
        gap = first_gap(free_gaps(scratch, placed, graph.capacity), span, alignment)
        if gap is None:
            continue
        scratch.memory_block.address = round_up_to_alignment(gap.start, alignment)
        placed.append(scratch)
        b.memory_block.address, b.memory_block.lx_view, b.memory_block.spill_reason = (
            scratch.memory_block.address,
            view,
            None,
        )
        b.collective_stage = accesses
        logger.debug(
            "collective output stage: %s LX [%d, %d), HBM drain before %s",
            b.name,
            b.memory_block.address,
            b.memory_block.address + span,
            collective.get_name(),
        )


def log_solver_decisions(
    graph: SpyreOptimizationGraph, lowering: GraphLowering
) -> None:
    """Dump what the joint solve actually decided, per node.

    The solve's own output is otherwise invisible: the spill log reports
    residency but not the chosen division or tiling, and nothing reports
    whether that choice survived ``commit_divisions``. Pairing this against the
    emitted ``OpSpec`` work slices is how a decided-but-discarded division
    shows up.
    """
    if not logger.isEnabledFor(logging.DEBUG):
        return
    op_by_name = {op.name: op for op in all_ops(lowering.operations)}
    for b in graph.planned:
        cd = (
            b.core_divisions[b.chosen_division]
            if b.chosen_division is not None and b.core_divisions
            else None
        )
        op = op_by_name.get(b.name)
        loops = enclosing_loops(op) if op is not None else ()
        group = loops[-1].group_path if loops else None
        logger.debug(
            "solver_out: %s group=%s loop=%s div=%s tiling=%s lx=%s "
            "size=%s committed=%s",
            b.name,
            group if group is not None else "-",
            [level.trip_count for level in loops] if loops else "-",
            cd.label if cd is not None else "-",
            cd.tiling.label if cd is not None else "-",
            b.memory_block.address,
            b.memory_block.size,
            "yes"
            if getattr(op, "iteration_space_ownership", None) is not None
            else "NO(skipped)",
        )


def _warn_spilled_carries(graph: SpyreOptimizationGraph) -> None:
    """Warn for each carry whose extra writers all had an ownership edge
    but which the solve still left in HBM."""
    for b in graph.planned:
        if b.carry_writers and b.memory_block.address is None:
            logger.warning(
                "loop carry %s with writers %s spilled to HBM: %s",
                b.name,
                ", ".join(b.carry_writers),
                b.memory_block.spill_reason or "not chosen by the solve",
            )


def _spill_reasons(
    graph: SpyreOptimizationGraph, lowering: GraphLowering
) -> dict[str, str]:
    """Why each buffer is not in LX, for the pinning log.

    The ``spill_reason`` the solve left on a node is authoritative. An op a
    coarse tiling added to the lowering was never in the solve, and the log
    reads an op with no reason as resident, so each one gets a reason here.
    Only a solve that chooses divisions can have tiled the graph after its
    build. Where every division was committed before planning, the graph was
    tiled before it, and an op without a node is one with no buffer to place.
    """
    reasons = {
        b.name: b.memory_block.spill_reason
        for b in graph.planned
        if b.memory_block.spill_reason is not None
    }
    if _chose_divisions(graph) and any(
        getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False)
        for op in all_ops(lowering.operations)
    ):
        planned = {b.name for b in graph.planned}
        for op in all_ops(lowering.operations):
            if op.name not in planned:
                reasons.setdefault(op.name, "added by coarse tiling")
    return reasons


def _log_lx_pinning(lowering: GraphLowering, reasons: Mapping[str, str]) -> None:
    """Log the final LX pinning decision for every op in the graph."""
    # Skip the per-op getattr walk unless DEBUG is on.
    if not logger.isEnabledFor(logging.DEBUG):
        return
    for op in all_ops(lowering.operations):
        reason = reasons.get(op.name, "lx")
        logger.debug(
            "lx_pinning: %s (%s) → %s",
            op.name,
            op_short_name(op),
            reason,
        )


def _push_allocation(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    accepted_lx_relayouts: list[LXRelayoutPlan],
) -> None:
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
    outputs = set(lowering.get_output_names())
    inputs = set(lowering.graph_input_names)

    buffer_users = get_buffer_users(lowering)
    graph_editor = GraphEditor(lowering)
    # Whether any input clone may be hoisted. Push inserts clones and rewires
    # their readers; it never adds a loop, so a graph with no loop here has
    # none later and no clone can be hoisted.
    graph_has_loops = False
    if any(
        b.memory_block.address is not None and b.name in inputs and buffer_users[b.name]
        for b in graph.planned
    ):
        first = LoopProgram(lowering)
        graph_has_loops = any(first.loops_of(op) for op in first.ops())
    # The solved buffer that took each input's LX address in place: the
    # hoist asks the allocation, not the graph (#7053).
    handoff = _in_place_handoff_children(graph.planned, inputs)

    for b in graph.planned:
        if b.memory_block.address is None or b.name.startswith(
            "__spyre_lx_relayout__:"
        ):
            continue

        buf = lowering.get_buffer(b.name)
        if b.name in inputs:
            # A loop-invariant input clone runs once, before the counted
            # loop its consumers run in, instead of on every trip.
            # A fresh program per clone: the previous clone's push edited
            # the graph.
            hoist_before = None
            users = buffer_users[b.name]
            if users and graph_has_loops:
                hoist_before = _hoisted_input_clone_entry(
                    lowering,
                    b.name,
                    users,
                    program=LoopProgram(lowering),
                    handoff_child=handoff.get(b.name),
                )
            new_buffer = graph_editor.push_allocation_with_clone(
                buf,
                buffer_users[b.name],
                input=True,
                lx_view=b.memory_block.lx_view,
                lower_before=hoist_before,
            )
            if hoist_before is not None:
                _clear_loop_membership_metadata(new_buffer)
            _set_one_allocation(
                new_buffer, b.memory_block.address, b.memory_block.lx_view
            )

        elif b.name in outputs:
            if b.drain is not None:
                # Post-loop materialization of a resident carry that is
                # also the graph output.  The plan was validated before the
                # solve and the solver committed this buffer to LX, so
                # every fact it relies on must still hold here: a missing
                # anchor or ownership is an internal error, never a late
                # fallback that would return the pre-loop value.
                _assert_drain_plan_committed(lowering, b, b.drain)
                new_buffer = graph_editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=b.drain.loop_origin,
                    lower_anchor=b.drain.anchor_op,
                )
                # Drain-only metadata hygiene: the clone copied the
                # storage's attributes, but it is neither a loop member nor
                # a carry.  That the drain's scheduler node is in no loop is
                # asserted by the captured-order test; here the op-level
                # absence is exact.
                _clear_loop_membership_metadata(new_buffer)
                if b.drain.collective is not None:
                    # An in-place collective's result is the output: it and
                    # every later access move onto the drain with it.
                    graph_editor.replace_post_loop_accesses(
                        b.drain.post_loop_accesses, b.name, new_buffer
                    )
            else:
                new_buffer = graph_editor.push_allocation_with_clone(
                    buf, buffer_users[b.name], input=False
                )
            _set_one_allocation(buf, b.memory_block.address, b.memory_block.lx_view)
            graph_editor.change_graph_output(buf, new_buffer)

        else:
            accesses = b.collective_stage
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
            if b.drain is not None and b.drain.collective is not None:
                # The collective needs an HBM operand: give it a post-loop
                # copy of the resident carry, exactly like the graph-output
                # drain above, and leave the carry itself in LX.
                _assert_drain_plan_committed(lowering, b, b.drain)
                drained = graph_editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=b.drain.loop_origin,
                    lower_anchor=b.drain.anchor_op,
                )
                _clear_loop_membership_metadata(drained)
                graph_editor.replace_post_loop_accesses(
                    b.drain.post_loop_accesses, b.name, drained
                )
            _set_one_allocation(buf, b.memory_block.address, b.memory_block.lx_view)

    # Keep graph mutation last and in pre-scheduling: solver retries require
    # the original graph, and post-grad no-op elimination has already run.
    materialize_lx_relayouts(lowering, accepted_lx_relayouts)


def _set_one_allocation(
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


def _lx_span(buffer: Any) -> Optional[int]:
    """Bytes ``buffer`` holds at its LX address: its chosen division's per-core
    footprint for a buffer with candidate divisions (whose ``size`` is the
    total), else ``size``; ``None`` when no division was chosen.  The span
    ``_stage_collective_outputs`` reserves for a placed buffer."""
    if getattr(buffer, "core_divisions", None):
        if buffer.chosen_division is None:
            return None
        return buffer.per_core_size(buffer.chosen_division)
    return buffer.memory_block.size


def _in_place_handoff_children(
    nodes: Iterable[GraphNode], parents: Collection[str]
) -> dict[str, str]:
    """Map each parent in ``parents`` to the solved node that took its LX
    address in place.

    No solver records the in-place merges it made, but every solver shows one
    the same way: the child gets exactly the parent's address.  A declared
    parent and child overlap in time at the handoff tick, so without a merge
    every solver keeps them in disjoint bytes.  A child here therefore has an
    address, lists the parent's edge in ``in_place``, and has the same address
    as that parent.

    The input-clone hoist is only as safe as that premise, so it is checked
    here rather than trusted: a declared child at another address whose bytes
    overlap its parent's raises ``RuntimeError``, as do two children at one
    input's address (an input has at most one declared child, the op of its
    last read).  A new or changed solver that broke the premise would
    otherwise make a hoisted clone read overwritten bytes on trip 2.

    Push passes the graph inputs as ``parents``: only an input clone can be
    hoisted.  ``planned`` are the ones the solve placed, so the names match the
    graph's and the addresses are the solve's.  Between the solve and push an
    address is only newly assigned, in bytes disjoint from every placed buffer
    (``_stage_collective_outputs``); nothing renames a node or edits
    ``in_place`` after the build.
    """
    children: dict[str, str] = {}
    for child in nodes:
        if child.memory_block.address is None:
            continue
        for edge in child.in_place:
            parent = edge.parent
            if parent.name not in parents or parent.memory_block.address is None:
                continue
            if parent.memory_block.address != child.memory_block.address:
                parent_span, child_span = _lx_span(parent), _lx_span(child)
                if (
                    parent_span is not None
                    and child_span is not None
                    and child.memory_block.address
                    < parent.memory_block.address + parent_span
                    and parent.memory_block.address
                    < child.memory_block.address + child_span
                ):
                    raise RuntimeError(
                        f"in-place child {child.name} at "
                        f"[{child.memory_block.address:#x}, +{child_span:#x}) partly overlaps "
                        f"its parent {parent.name} at "
                        f"[{parent.memory_block.address:#x}, +{parent_span:#x}): a solve "
                        "either merges a declared pair at one address or keeps "
                        "it in disjoint bytes"
                    )
                continue
            if parent.name in children:
                raise RuntimeError(
                    f"in-place parent {parent.name} has two children at its "
                    f"address: {children[parent.name]} and {child.name}"
                )
            children[parent.name] = child.name
    return children


def _assert_drain_plan_committed(
    lowering: GraphLowering, storage: GraphNode, plan: DrainPlan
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
    if plan.anchor_op not in lowering.operations:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: lowered anchor "
            f"{plan.anchor_op.get_name()} is no longer in graph.operations; "
            "the plan was validated pre-solve, so this is an internal error"
        )
    if getattr(plan.loop_origin, "graph", None) is not lowering.graph:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: retained FX loop origin "
            f"{plan.loop_origin} is not in the current lowering graph"
        )
    storage_op = lowering.get_buffer(plan.storage_name)
    update_op = lowering.try_get_buffer(plan.update_name)
    if update_op is None or update_op not in lowering.operations:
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
    update = next(
        (e.child for e in storage.out.edges if e.child.name == plan.update_name),
        None,
    )
    if update is None or not storage.core_divisions or not update.core_divisions:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: storage or update is not a "
            "core-division solver buffer"
        )
    if storage.chosen_division is None or update.chosen_division is None:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: solver left the storage or "
            "update division unchosen"
        )
    edge = loop_carry_update_edge(
        update_op, lowering.try_get_buffer, {}, graph=lowering
    )
    pairs = (
        edge.match_pairs(storage.core_divisions, update.core_divisions)
        if edge is not None
        else []
    )
    if (storage.chosen_division, update.chosen_division) not in pairs:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: committed divisions "
            f"({storage.chosen_division}, "
            f"{update.chosen_division}) are not an admitted carry pair"
        )
