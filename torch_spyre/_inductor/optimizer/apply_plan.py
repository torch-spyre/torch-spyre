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

"""Writes a solved optimization graph into the ``GraphLowering``: the work
divisions, the LX views, the offsets, the clones that carry them, and the relayout copies. It keeps no map from the builder:
it finds each op by the node's name."""

from collections.abc import Mapping

import sympy
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, Operation

from torch_spyre._inductor import config, timing_recorder
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_node import all_ops, flat_view
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import (
    _is_matmul_op,
    _per_core_view_on_buf,
    op_read_writes,
    origin_in_graph,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    _clear_loop_membership_metadata,
    _collective_stage_storage_is_private,
    _drained_accesses,
    _extern_kernel_in_live_range,
    _hoisted_input_clone_entry,
    _post_loop_collective_accesses,
    assert_drain_plan_applicable,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    JOINT_TILING_AND_DIVISION_ATTR,
    splits_on_tile,
)
from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
    FirstFitLayoutSolver,
)
from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
from torch_spyre._inductor.scratchpad.lx_relayout import (
    check_completed_reduction_plans,
    materialize_lx_relayouts,
    partition_footprint,
)
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    LifetimeBoundBuffer,
)
from torch_spyre._inductor.optimizer.check import RuleViolation, check_decisions
from torch_spyre._inductor.optimizer.graph import InPort, SpyreOptimizationGraph
from torch_spyre._inductor.work_division import CoreDivision
from torch_spyre._inductor.optimizer.hardware import Hardware
from torch_spyre._inductor.optimizer.nodes import (
    ComputeNode,
    OpaqueNode,
    OpNode,
)
from torch_spyre._inductor.optimizer.steps import Restickify, Step
from torch_spyre._inductor.optimizer.tiling import TileSpec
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
from torch_spyre._inductor.work_division import (
    deferred_work_division,
    hard_domain_violation,
    work_division_splits_are_legal,
)
from torch_spyre._inductor.wsr.loop_tiling_lowering import CUT_COPY_OF_ATTR

logger = get_inductor_logger("scratchpad.apply_plan")


def apply_plan(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    hardware: Hardware,
    drain_plans: Mapping[str, DrainPlan],
) -> None:
    """Write the plan ``graph`` holds into ``lowering``, in place.

    It writes the work divisions first, because the views LX holds each value
    under follow from them. It then puts those views on the graph, checks every
    decision, and only then writes the offsets, the clones that carry them, and
    the relayout copies. A plan the check rejects raises ``RuleViolation``,
    which fails the compile.
    """
    with timing_recorder.stage("stage:Scratchpad:apply_plan"):
        editor = GraphEditor(lowering)
        # A group the planner tiled before the solve has copies the graph planned.
        planned = {entry.name for entry in graph.order}
        copy_sources = {
            op.get_name(): getattr(op, CUT_COPY_OF_ATTR)
            for op in all_ops(lowering.operations)
            if hasattr(op, CUT_COPY_OF_ATTR) and op.get_name() not in planned
        }
        _commit_divisions(graph, lowering, editor, copy_sources)
        relayout_plans = [s.plan for s in graph.relayouts if s.plan is not None]
        check_completed_reduction_plans(lowering, relayout_plans)
        if not graph.division_is_fixed:
            # A fixed division's views were read back with the plan.
            _write_views(graph, lowering, drain_plans)
            _stage_collective_outputs(graph, lowering, hardware)
        _write_read_views(graph, lowering)
        with timing_recorder.stage("stage:Scratchpad:check_plan"):
            violations = check_decisions(graph, hardware)
        if violations:
            raise RuleViolation(violations)
        _write_offsets_and_clones(graph, lowering, editor, drain_plans)
        materialize_lx_relayouts(lowering, relayout_plans)


def _ops_by_name(lowering: GraphLowering) -> dict[str, Operation]:
    return {op.get_name(): op for op in all_ops(lowering.operations)}


def _label(core_division: CoreDivision) -> str:
    """The division as ``CoreDivisionAndTiling.label`` writes it."""
    return CoreDivisionAndTiling(
        splits=core_division.by_symbol(),
        reduction_syms=frozenset(
            axis.symbol for axis, _ in core_division.factors if axis.reduction
        ),
    ).label


def _division_commits(
    graph: SpyreOptimizationGraph,
    ops: Mapping[str, Operation],
    deferred: set[str],
    copy_sources: Mapping[str, str],
) -> list[tuple[Operation, dict[sympy.Symbol, int], str]]:
    """The divisions to write, each with a description of the choice it restates,
    for an error.

    Each op the solve divided takes its division, unless the allocator keeps the
    committed one. A cut's copy op, which the solve never saw, walks the output of
    the one op it drains: it takes that op's division over its output, so each
    core copies the slice it wrote. A K tiling's combine op takes it the same way.
    """
    entries = {
        entry.name: entry
        for entry in graph.order
        if isinstance(entry, (ComputeNode, Restickify))
        and entry.core_division is not None
    }
    # An op the graph does not model keeps its division by symbol only.
    unmodelled = {
        node.name: node.division
        for node in graph.nodes
        if isinstance(node, OpaqueNode) and node.division is not None
    }
    commits = []
    violations = []
    for name, op in ops.items():
        source, described = op, ""
        if name in copy_sources:
            entry = entries.get(copy_sources[name])
            if entry is None or entry.core_division is None:
                continue
            source = ops[copy_sources[name]]
            wanted = {
                axis.symbol: factor
                for axis, factor in entry.core_division.factors
                if not axis.reduction
            }
            label = f"division {_label(entry.core_division)}"
        elif graph.division_is_fixed:
            continue
        elif name in entries:
            entry = entries[name]
            assert entry.core_division is not None
            wanted = entry.core_division.by_symbol()
            label = f"division {_label(entry.core_division)}"
            tiling = getattr(entry, "tiling", None) or TileSpec()
            described = f"{label}, tiling {tiling.label}, "
        elif name in unmodelled:
            wanted, label = unmodelled[name], f"split {unmodelled[name]}"
        else:
            continue
        op_splits = splits_on_tile(source, wanted)
        if op_splits is None:
            violations.append(
                f"{name}: the {label} the solve chose splits a dim its tile no "
                "longer iterates"
            )
            continue
        if not hasattr(op, "iteration_space_ownership") and name not in deferred:
            # A fallback op has no iteration space to own; a cut copy was never
            # offered ownership, so it takes one when its source is split.
            if not isinstance(op, ComputedBuffer) or not op_splits:
                continue
        commits.append((op, op_splits, described))
    if violations:
        raise Unsupported("; ".join(violations))
    return commits


def _commit_divisions(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    editor: GraphEditor,
    copy_sources: Mapping[str, str],
) -> None:
    """Commit each division the solve decided, in the default core order, then
    divide what the solve left to the work-division passes."""
    deferred = deferred_work_division(lowering)
    commits = _division_commits(graph, _ops_by_name(lowering), deferred, copy_sources)
    for op, op_splits, described in commits:
        # The solve judged a tiled op's division in the per-tile frame it predicted
        # for the tiling, so the applied ranges are not judged again.
        if (
            isinstance(op, ComputedBuffer)
            and not getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False)
            and not work_division_splits_are_legal(op, op_splits)
        ):
            raise Unsupported(hard_domain_violation(op, op_splits, described))
    for op, op_splits, _ in commits:
        editor.commit_division(op, op_splits)
        deferred.discard(op.get_name())
    editor.divide_deferred_ops()


def _write_views(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    drain_plans: Mapping[str, DrainPlan],
) -> None:
    """Give each resident node and step the view LX holds it under, where the
    plan has none yet."""
    open_entries = [
        entry for entry in graph.order if entry.resident and entry.view is None
    ]
    if not open_entries:
        return
    # A solver-fired relayout source stays resident under its committed view while
    # the consumer it feeds will read the shuffled copy under another. The judge
    # runs before the copy exists, where that consumer still reads the source, so
    # it reports the pair as a mismatch. The plan carries the source view the solve
    # committed, so it is authoritative here.
    source_views = {
        step.plan.source_name: step.plan.source_view
        for step in graph.relayouts
        if step.plan is not None
    }
    # Likewise a drained carry's post-loop accesses still read the carry here; the
    # clones below repoint them at the drain, so they do not constrain the carry.
    _, reasons, views = get_ncores_for_buffers(
        lowering, drained_readers=_drained_accesses(drain_plans)
    )
    for entry in open_entries:
        assert entry.name is not None
        view = source_views.get(entry.name) or views.get(entry.name)
        if view is None:
            reason = reasons.get(entry.name, "physical ownership was not accepted")
            raise Unsupported(f"{entry.name}: {reason}")
        entry.view = view


def _read_dependency(op: ComputedBuffer, port: InPort) -> MemoryDep | None:
    """The op's read of the port's buffer: the one at the port's index, else the
    only one (tiling rewrites the index)."""
    reads = [
        dep
        for dep in op_read_writes(op).reads
        if isinstance(dep, MemoryDep) and dep.name == port.source
    ]
    exact = [dep for dep in reads if dep.index == port.index]
    return exact[0] if exact else reads[0] if len(reads) == 1 else None


def _write_read_views(graph: SpyreOptimizationGraph, lowering: GraphLowering) -> None:
    """Give each restickify step and each consumer port the view it reads its
    source under, in the division the lowering has now."""
    ops = _ops_by_name(lowering)
    cache: dict = {}
    for step in graph.order:
        if not isinstance(step, Restickify) or step.name is None:
            continue
        op = ops.get(step.name)
        if not isinstance(op, ComputedBuffer) or step.read_view is not None:
            continue
        reads = [dep for dep in op_read_writes(op).reads if isinstance(dep, MemoryDep)]
        if len(reads) != 1 or reads[0].is_indirect():
            continue
        view, partial, representable = _per_core_view_on_buf(
            op, reads[0], reads[0].name, cache
        )
        if representable and not partial:
            step.read_view = view
    for node in graph.nodes:
        op = ops.get(node.name)
        if not isinstance(op, ComputedBuffer):
            continue
        for port in node.in_ports():
            if port.view is not None or port.edge is None:
                continue
            dep = _read_dependency(op, port)
            if dep is None:
                continue
            view, _, representable = _per_core_view_on_buf(op, dep, dep.name, cache)
            if representable:
                port.view = view


def _stage_collective_outputs(
    graph: SpyreOptimizationGraph, lowering: GraphLowering, hardware: Hardware
) -> None:
    """Use otherwise unused frontend LX for a matmul's collective drain.

    A matmul with an LX operand can still need backend scratch for its HBM
    result. Producing that result in a separate frontend allocation and
    draining it once gives the backend more room for its streaming inputs,
    without changing either reservation or the collective's HBM traffic.

    This conservative completion moves no chosen allocation and uses only gaps
    unused for the *entire graph*, including all relayout copies. Stages also
    have distinct addresses from each other. Thus it needs no lifetime
    relaxation, in-place alias, synthetic spill saving, or backend reservation
    hint. No free gap means no change. Only a fresh, untiled matmul result
    whose first consumer is a bare in-place collective qualifies.  The
    collective's result lives in its operand, so its wait and every later
    reader move onto the drain with it (see
    :func:`_post_loop_collective_accesses`); a reader before the collective, an
    unrepointable access, an alias or a graph output retains HBM.
    """
    if not config.lx_collective_output_staging or not clone_at_graph_boundaries():
        return
    # Chosen tilings can insert operations after the solve. Read current graph
    # positions: not the solve's program, the graph has been edited since it was
    # built.
    program = LoopProgram(lowering)
    current_uses = liveness(program)
    gaps = FirstFitLayoutSolver([], hardware.lx_bytes)
    held: list[OpNode | Step] = [*graph.order, *graph.relayouts]
    placed: list[LifetimeBoundBuffer] = []
    for index, entry in enumerate(held):
        if not entry.resident:
            continue
        if entry.footprint is None:
            logger.debug(
                "collective output staging stopped: %s has no chosen division",
                getattr(entry, "name", None),
            )
            return
        placed.append(
            LifetimeBoundBuffer(str(index), entry.footprint, [0], address=entry.offset)
        )

    outputs = set(lowering.get_output_names())
    candidates: dict[str, tuple[Operation, ...]] = {}
    nodes = {node.name: node for node in graph.nodes}
    copy_readers = {
        name
        for step in graph.relayouts
        if step.plan is not None
        for name in step.plan.consumer_names
    }
    resident_names = {entry.name for entry in graph.order if entry.resident}
    operations = flat_view(lowering.operations)
    for name, node in nodes.items():
        uses = current_uses.get(name, [])
        if node.resident is not False or name in outputs or len(uses) < 2:
            continue
        op, consumer = (operations[i] for i in uses[:2])
        accesses = _post_loop_collective_accesses(
            lowering, name, [operations[i] for i in uses[1:]], op
        )
        if (
            not accesses
            # The collective must be the first access after the producer:
            # an earlier reader would need the un-drained value in LX.
            or accesses[0] is not consumer
            or not isinstance(op, ComputedBuffer)
            or op.get_name() != name
            or not _is_matmul_op(op)
            or not isinstance(op.layout, FixedTiledLayout)
        ):
            continue
        if (
            program.loops_of(op)
            or program.loops_of(consumer)
            or _is_tiled_advancing(op)
            or GraphEditor.collective_operand_name(consumer) != name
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
        if buffer_not_read_in_full(lowering, name) or _would_produce_lx_back_gap(
            lowering, name, lx_uses
        ):
            continue
        if name not in copy_readers and not any(
            dep.name in resident_names for dep in op_read_writes(op).reads
        ):
            continue
        candidates[name] = accesses
    if not candidates:
        return
    _, _, views = get_ncores_for_buffers(
        lowering,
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
            span = partition_footprint(lowering.get_buffer(name).layout, view)
        except (ValueError, TypeError):
            continue
        scratch = LifetimeBoundBuffer(name, span, [0])
        gap = gaps._pick_gap(gaps._build_gaps(scratch, placed), span)
        if gap is None:
            continue
        scratch.address = round_up_to_alignment(gap.start, gaps.alignment)
        placed.append(scratch)
        node = nodes[name]
        node.resident, node.offset, node.view = True, scratch.address, view
        node.footprint = round_up_to_alignment(span, hardware.alignment)
        node.drain_readers = tuple(op.get_name() for op in accesses)
        logger.debug(
            "collective output stage: %s LX [%d, %d), HBM drain before %s",
            name,
            scratch.address,
            scratch.address + span,
            collective.get_name(),
        )


def _write_offsets_and_clones(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    editor: GraphEditor,
    drain_plans: Mapping[str, DrainPlan],
) -> None:
    """Write each resident node's and step's offset and view into its buffer's
    layout, cloning at the graph's boundaries:

    - A graph input B in LX is cloned; call the clone C. The downstream users of B
      are now made to use C. The LX allocation is effectuated by assigning it to C.
    - A graph output B in LX is cloned; call the clone C. Nothing changes for the
      downstream users. The LX allocation is effectuated by assigning it to B
      itself. The graph is made to have C as its output.
    - Any other buffer gets the LX allocation assigned to itself. If it is a loop
      carry whose drain plan names a collective, or a staged collective operand, a
      clone C in HBM is inserted after the loop (or before the collective) and the
      collective and the accesses after it read C.
    """
    outputs = set(lowering.get_output_names())
    inputs = set(lowering.graph_input_names)
    buffer_users = get_buffer_users(lowering)
    ops = _ops_by_name(lowering)
    nodes = {node.name: node for node in graph.nodes}
    resident = [entry for entry in graph.order if entry.resident]
    # Whether any input clone may be hoisted. The writes below insert clones and
    # rewire their readers; they never add a loop, so a graph with no loop here has
    # none later and no clone can be hoisted.
    graph_has_loops = False
    if any(e.name in inputs and buffer_users.get(e.name or "") for e in resident):
        first = LoopProgram(lowering)
        graph_has_loops = any(first.loops_of(op) for op in first.ops())

    for entry in resident:
        name = entry.name
        assert name is not None and entry.offset is not None
        buf = lowering.get_buffer(name)
        if name in inputs:
            # A loop-invariant input clone runs once, before the counted loop its
            # consumers run in, instead of on every trip. A fresh program per
            # clone: the previous clone's insert edited the graph.
            hoist_before = None
            users = buffer_users[name]
            if users and graph_has_loops:
                hoist_before = _hoisted_input_clone_entry(
                    lowering,
                    name,
                    users,
                    program=LoopProgram(lowering),
                    handoff_child=nodes[name].handoff_child,
                )
            new_buffer = editor.push_allocation_with_clone(
                buf,
                users,
                input=True,
                lx_view=entry.view,
                lower_before=hoist_before,
            )
            if hoist_before is not None:
                _clear_loop_membership_metadata(new_buffer)
            editor.set_allocation(new_buffer, entry.offset, entry.view)

        elif name in outputs:
            drain_plan = drain_plans.get(name)
            if drain_plan is not None:
                # Post-loop materialization of a resident carry that is also the
                # graph output. The plan was validated before the solve and the
                # solver committed this buffer to LX, so every fact it relies on
                # must still hold here: a missing anchor or ownership is an
                # internal error, never a late fallback that would return the
                # pre-loop value.
                assert_drain_plan_applicable(lowering, drain_plan)
                new_buffer = editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=drain_plan.loop_origin,
                    lower_anchor=drain_plan.anchor_op,
                )
                # Drain-only metadata hygiene: the clone copied the storage's
                # attributes, but it is neither a loop member nor a carry.
                _clear_loop_membership_metadata(new_buffer)
                if drain_plan.collective is not None:
                    # An in-place collective's result is the output: it and every
                    # later access move onto the drain with it.
                    editor.replace_post_loop_accesses(
                        drain_plan.post_loop_accesses, name, new_buffer
                    )
            else:
                new_buffer = editor.push_allocation_with_clone(
                    buf, buffer_users[name], input=False
                )
            editor.set_allocation(buf, entry.offset, entry.view)
            editor.change_graph_output(buf, new_buffer)

        else:
            node = nodes.get(name)
            if node is not None and node.drain_readers:
                # The result has private, disjoint frontend storage. Keep the
                # collective's required HBM operand and its mutation on a separate
                # ordinary clone with identical addressing. The in-place result
                # lives in that operand, so the wait and every later reader move
                # onto the clone too.
                accesses = tuple(ops[reader] for reader in node.drain_readers)
                drained = editor.push_allocation_with_clone(
                    buf,
                    list(accesses),
                    input=False,
                    private=True,
                    lower_anchor=buf,
                )
                editor.replace_post_loop_accesses(accesses, name, drained)
            drain_plan = drain_plans.get(name)
            if drain_plan is not None and drain_plan.collective is not None:
                # The collective needs an HBM operand: give it a post-loop copy of
                # the resident carry, exactly like the graph-output drain above,
                # and leave the carry itself in LX.
                assert_drain_plan_applicable(lowering, drain_plan)
                drained = editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=drain_plan.loop_origin,
                    lower_anchor=drain_plan.anchor_op,
                )
                _clear_loop_membership_metadata(drained)
                editor.replace_post_loop_accesses(
                    drain_plan.post_loop_accesses, name, drained
                )
            editor.set_allocation(buf, entry.offset, entry.view)
