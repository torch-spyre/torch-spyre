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

"""The drain-plan helpers LX planning and the optimization graph's builder share:
which loop carries are drained after their loop, and which accesses a drain takes."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    Buffer,
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Operation,
    ReinterpretView,
    Scatter,
)

from torch_spyre._inductor.loop_node import LoopCarryRecord, all_ops, flat_view
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import op_read_writes, origin_in_graph
from torch_spyre._inductor.scratchpad.graph_editor import (
    GraphEditor,
    unwrapped_buffer_name,
)
from torch_spyre._inductor.scratchpad.utils import clone_at_graph_boundaries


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
