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

from collections.abc import Sequence

from torch._inductor.ir import (
    ComputedBuffer,
    ExternKernel,
    FallbackKernel,
    MutationLayoutSHOULDREMOVE,
    Operation,
)
from torch._inductor.dependencies import ReadWrites
from torch._inductor.graph import GraphLowering

from .loop_node import LoopCarryRecord
from .loop_node import LoopNode, OpsView, all_ops, flat_view, remove_op, top_level
from .loop_node import _nodes_in as loop_nodes_in


def _judged(graph: GraphLowering) -> Sequence[Operation]:
    """The entries the pass judges, in program order.

    In the pipeline (``graph.operations`` is a ``GuardedOperations``, or a
    pass's ``OpsView``) the leaf ops: a dead op inside a loop body is removed
    from that body. Both production callers are there: the pipeline's pass
    list and ``splice_while_loops`` (which runs before any node is built). On
    a plain list, which only direct calls in tests hand it, its top-level
    entries: a ``LoopNode`` is judged by its body's summary, and a dead one
    goes whole.
    """
    if isinstance(graph.operations, OpsView):
        return flat_view(graph.operations)
    return top_level(graph.operations)


def live_operations(graph: GraphLowering) -> frozenset[str]:
    """Return the names of the operations whose effect the caller can observe.

    A buffer is live if it is a graph output, a graph input or a constant, or
    if a live operation reads it.  A mutation is live only while its target is,
    and keeps that target live in turn.  Liveness propagates backwards over
    ``graph.operations``, which is in topological order.
    """
    judged = _judged(graph)
    # A graph input or a constant counts as observable: an ``out=`` destination
    # or a frozen parameter is read again after the call while appearing in no
    # output list. ``mutated_buffers`` is deliberately not consulted -- it
    # records every mutation target, internal ones included, so seeding from it
    # would keep every mutation alive.
    live_bufs: set[str] = set(graph.get_output_names())
    live_bufs |= set(graph.graph_inputs)
    live_bufs |= set(graph.constants)
    # A loop's read of its device-read trip count is in no op's reads: keep
    # each count buffer.
    for node in loop_nodes_in(top_level(graph.operations)):
        source = getattr(node, "count_source", None)
        if source is not None:
            live_bufs.add(source.buffer)
    live_ops: set[str] = set()
    # Nothing edits an op while liveness is computed, so trace each op once
    # rather than once per fixed-point iteration.
    read_writes = [(op, op.get_read_writes()) for op in reversed(judged)]

    # A mutation is judged by whether its target is live, and in a spliced
    # while-loop body list order is not execution order: a read at the top of
    # the body sees the write at its bottom on the next trip. So a reader that
    # precedes the mutation can be what makes its target live, and a single
    # reverse pass would drop that accumulator write. (In straight-line code
    # such a reader cannot see the write, and keeping it is merely
    # conservative.) Iterate to a fixed point; the sets only grow, so this
    # terminates.
    for _ in range(len(judged) + 1):
        before = (len(live_bufs), len(live_ops))
        _walk_once(read_writes, live_bufs, live_ops)
        if (len(live_bufs), len(live_ops)) == before:
            break

    return frozenset(live_ops)


def _walk_once(
    read_writes: list[tuple[Operation, ReadWrites]],
    live_bufs: set[str],
    live_ops: set[str],
) -> None:
    """One reverse liveness pass, accumulating into ``live_bufs``/``live_ops``.

    ``read_writes`` pairs each operation with its read/writes, in reverse
    topological order.
    """
    for op, rw in read_writes:
        # A side-effecting op is live whenever its write can still be observed.
        # A mutation into a dead target cannot be observed, so it is judged on
        # its own reachability like any pure op.
        observable = _has_side_effects(op) and _mutation_target_is_live(op, live_bufs)
        if not observable and not ({dep.name for dep in rw.writes} & live_bufs):
            continue
        live_ops.add(op.get_operation_name())
        # Its reads feed the write. A mutation's write also lands in its
        # target's storage, so the target has to survive with it.
        for dep in rw.reads:
            live_bufs.add(dep.name)
        # An output that shares an input's storage (a dtype alias, which reads
        # nothing) keeps that input's writer.
        alias_inputs = getattr(op, "get_inputs_that_alias_output", None)
        if alias_inputs is not None:
            live_bufs.update(alias_inputs())
        for target in _mutation_targets(op):
            live_bufs.add(target)


def _mutation_target(op: Operation) -> str | None:
    """The buffer ``op`` writes into in place, else None.

    That is a ``MutationLayoutSHOULDREMOVE`` op's target, or the declared
    storage of a loop-carry update still in its pure form: between the splice
    and ``loop_carries.apply_loop_carries`` the update writes its own buffer,
    but its ``LoopCarryRecord`` says it will write the storage, and its value
    reaches the next trip only through that write. Judging it as the mutation
    it is about to become keeps a carry whose result nobody reads after the
    loop, exactly as when the splice made the write in place itself.
    """
    if not isinstance(op, ComputedBuffer):
        return None
    if isinstance(op.layout, MutationLayoutSHOULDREMOVE):
        return op.layout.get_buffer().get_name()
    record = getattr(op, "_loop_carry_record", None)
    if isinstance(record, LoopCarryRecord) and record.update_name == op.get_name():
        return record.storage_name
    return None


def _mutation_targets(op: Operation) -> list[str]:
    """Every buffer ``op`` writes in place: its own target, or for a
    ``LoopNode`` the targets of its body's mutations."""
    if isinstance(op, LoopNode):
        return op.mutation_targets()
    target = _mutation_target(op)
    if target is not None:
        return [target]
    if isinstance(op, ExternKernel) and not isinstance(op, FallbackKernel):
        # An ExternKernel names the buffers it writes in place.  A fallback is
        # left out: its names do not cover all it does, so has_side_effects
        # stays the decider.
        return list(op.get_mutation_names())
    return []


def _mutation_target_is_live(op: Operation, live_bufs: set[str]) -> bool:
    """Whether a side-effecting op's write can still be observed.

    An op that names no target (an impure ``FallbackKernel``) is assumed
    observable.  A ``LoopNode`` is observable when any side-effecting op of
    its body is: one whose mutation target is live, or an impure fallback.
    """
    if isinstance(op, LoopNode):
        return any(
            _has_side_effects(leaf) and _mutation_target_is_live(leaf, live_bufs)
            for leaf in all_ops(op.body)
        )
    targets = _mutation_targets(op)
    return not targets or bool(set(targets) & live_bufs)


def _has_side_effects(op: Operation) -> bool:
    """Return True if op must not be eliminated regardless of whether its
    outputs are used.

    An op that writes a buffer it does not own has side effects; whether that
    write is still observable is ``_mutation_target_is_live``'s call.  A
    ``FallbackKernel`` delegates to is_impure on its op overload.  A
    ``LoopNode`` has side effects when any op of its body has.
    """
    if isinstance(op, LoopNode):
        return op.has_side_effects()
    # An active_count marker is nobody's input until the splice records it on
    # its loop (and removes it); keep it until then.
    if getattr(op, "active_count_max", None) is not None:
        return True
    if _mutation_targets(op):
        return True
    if isinstance(op, FallbackKernel):
        return op.has_side_effects()
    return False


def deadcode_elimination(graph: GraphLowering) -> None:
    """Remove dead operations from the list in-place, mirroring the
    scheduler's dead_node_elimination but running at pre-scheduler time.

    An operation is dead if none of its output buffers is transitively needed
    by the graph's outputs, inputs or constants, and it has no side effect that
    can still be observed (a mutation into a dead target has none).  Dead output
    buffer names are added to graph.removed_buffers so that downstream
    codegen skips them.

    Operations are expected to be in topological order.  The list is
    modified in-place; the relative order of surviving operations is
    preserved.
    """
    live_ops = live_operations(graph)

    dead: list[Operation] = []
    for op in _judged(graph):
        if op.get_operation_name() in live_ops:
            continue
        dead.append(op)

    deleted: set[str] = set()
    for op in dead:
        # A dead LoopNode takes its whole body with it; record each leaf's own
        # writes, as removing those leaves one by one would (the node's
        # summary also names its mutation targets, which it does not own).
        for leaf in all_ops([op]):
            rw = leaf.get_read_writes()
            for dep in rw.writes:
                graph.removed_buffers.add(dep.name)
                deleted.add(dep.name)
        remove_op(graph.operations, op)

    _prune_dangling_ordering_deps(graph, deleted)


def _prune_dangling_ordering_deps(graph: GraphLowering, deleted: set[str]) -> None:
    """Forget ordering rules that point at buffers this pass deleted.

    An op can be told to run after every output of an earlier op, unused ones
    included (eg., an SDPA's logsumexp and philox seeds). Once those unused
    buffers are deleted, the scheduler can't find them and fails (issue #6418).

    Upstream does the similar cleanup after its own dead-code pass.
    This ``BaseSchedulerNode.prune_weak_deps`` drops an ordering dep whose producer
    was deleted. It can only do that because upstream keeps deleted buffers in
    ``name_to_buf``, ours never get there, so we clean the source table ourself.
    Like upstream, only names/deps on what this pass deleted are dropped.
    ``additional_star_deps`` is left untouched.
    """
    for deps in graph.additional_buffer_deps.values():
        for name in [name for name in deps if name in deleted]:
            deps.discard(name)
