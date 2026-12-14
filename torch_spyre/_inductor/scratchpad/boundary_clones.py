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

"""The drain-plan and clone helpers LX planning and the optimization graph share:
which loop carries are drained after their loop, where an LX clone of a graph input
may be hoisted, whether an extern kernel runs while a buffer is live, and whether a
collective accesses one."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    _CollectiveKernel,
    Buffer,
    ComputedBuffer,
    ExternKernel,
    FallbackKernel,
    MutationLayoutSHOULDREMOVE,
    Operation,
    ReinterpretView,
    Scatter,
)

from torch_spyre._inductor.ir import SpyreEmptyFallback
from torch_spyre._inductor.loop_node import LoopCarryRecord, all_ops, flat_view
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import op_read_writes, origin_in_graph
from torch_spyre._inductor.scratchpad.graph_editor import (
    GraphEditor,
    unwrapped_buffer_name,
)
from torch_spyre._inductor.scratchpad.utils import (
    clone_at_graph_boundaries,
    loop_entry,
    storage_has_single_writer,
)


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


def _drained_accesses(
    drain_plans: Mapping[str, DrainPlan],
) -> dict[str, frozenset[str]]:
    """Storage name -> the post-loop accesses its drain plan repoints at the drain."""

    return {
        name: frozenset(op.get_name() for op in plan.post_loop_accesses)
        for name, plan in drain_plans.items()
        if plan.collective is not None
    }


def assert_drain_plan_applicable(graph: GraphLowering, plan: DrainPlan) -> None:
    """Fail-fast checks for a planned drain the solver committed to LX.

    Reaching this function means the pre-solve plan was accepted and the solver
    chose the storage resident, so every fact below must hold; a failure is an
    internal error, not a decline (all refusal happens before the solve, in
    :func:`validated_drain_plans`, and the HBM fallback simply never gets here).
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
    update_op = next(
        (op for op in all_ops(graph.operations) if op.name == plan.update_name), None
    )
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
