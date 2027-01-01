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

"""``LoopNode``: a counted loop held as one operation in ``graph.operations``.

``splice_while_loops`` flattens each ``for_each_tile`` loop into ordinary ops
carrying a build-time record, ``loop_member`` (:class:`LoopMember`).  Its final
step, :func:`collapse`, wraps each loop's ops into a ``LoopNode`` (nested for a
nested loop), so a loop is a structural unit from the first pass after the splice,
and records the loop's facts in the node (group id, trip count, induction variable,
carries, each member's tiled dims, ``strict_loop_vars``) and the chain of nodes
around each leaf op (``_loop_chain``).  The record is then deleted from every op a
node holds, and from each Spyre extern kernel of the loop, which runs outside it
(below): after the build the nodes are the only owner of the facts, and a pass
that adds an op to a loop says what it tiles with :func:`record_member`.

A node's body is the span from the loop's first member to its last.  An op that
sits in that span but is not a member is kept there, in place, with one exception:
a Spyre extern kernel (:func:`runs_once_outside_loops`) cannot run inside
a counted loop, so node build moves it immediately before the outermost node of its
loop, keeping the program order of the ops it moves.  Where an op is placed then
says how it runs.  One that reads a buffer the loop writes cannot go before the
loop, and node build refuses it (``Unsupported``); so does one that writes a
buffer the loop reads or writes.

Passes that read the graph flat run against :class:`OpsView`, which iterates
the leaf ops in program order and refuses edits: a pass that changes the graph
names the position with the helpers below (``insert_before``, ``move_after``,
``remove_op``, ...), each of which finds the list that owns the anchor.
After the pass loop the nodes stay: each reaches Inductor's scheduler as one
``LoopSchedulerNode`` (``loop_scheduler.py``), and the readers in between
descend into them.  :func:`expand` flattens them only on a pass error and once the
scheduler has built its own nodes.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    MutableSequence,
    Sequence,
)
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

import sympy
from torch._inductor import dependencies, ir
from torch.utils._ordered_set import OrderedSet

from .errors import Unsupported
from .loop_facts import counted_loop_path, runs_once_outside_loops

if TYPE_CHECKING:
    import torch.fx


@dataclass(frozen=True)
class LoopCarryRecord:
    """Identity contract for one accumulator carried through a counted loop.

    ``for_each_tile`` lowering declares the carry with this record;
    ``loop_carries.apply_loop_carries`` then rewrites the update as an
    in-place write into the carry's initial storage.  Recording both ends
    lets scratchpad planning distinguish that closed, compiler-created
    mutation from an arbitrary user mutation, which must remain in HBM.

    ``loop_origin`` is the exact FX ``while_loop`` HOP node the carry belonged
    to, captured and validated at the splice site (see
    ``wsr/while_loop_bridge._validated_loop_origin``) before the WhileLoop IR
    node is deleted.  It is optional internal compiler metadata: ``None``
    whenever the origin could not be proven (nested loops, loops inside an
    ``invoke_subgraph``, or a chained carry whose origins gather an earlier
    loop's node), in which case the post-loop materialization plan declines
    and the carry keeps today's HBM behavior.  No other consumer of this
    record reads the field.

    ``storage_view`` is the view the update writes through when the carry's
    initial value is a view of the storage (a transposed init), else None.
    ``loop_carries.apply_loop_carries`` uses it as the mutation target, as the
    splice did when it made the write in place itself.

    The update need not rewrite the whole storage.  After
    ``loop_carries.elide_loop_carry_self_copies`` removes a functional
    scatter's identity clone, the declared update is that ``Scatter``, which
    writes only the selected rows; the rest of the storage keeps its value
    from the previous trip.  A consumer must not assume the update covers
    every element.
    """

    storage_name: str
    update_name: str
    loop_origin: "torch.fx.Node | None" = None
    storage_view: Any = field(default=None, compare=False, repr=False)


def is_loop_carry_storage(op: Any) -> bool:
    """True only for storage explicitly created as a counted-loop carry."""

    record = getattr(op, "_loop_carry_record", None)
    return isinstance(record, LoopCarryRecord) and record.storage_name == op.get_name()


@dataclass(frozen=True)
class LoopCountSource:
    """Where a loop whose trip count is read on the device finds that count.

    Set by ``splice_while_loops`` from ``for_each_tile(active_count=...)``. The
    count is the FP32 value at element ``index`` of ``buffer``; ``index`` is over
    the enclosing loops' induction variables, so a nested loop can read a
    different count on each outer trip. ``max_value`` is the static trip count,
    the most trips the loop can take. Kernel codegen turns it into the loop's
    ``CountSource`` once pooling has placed ``buffer``.
    """

    buffer: str
    index: sympy.Expr
    max_value: int


@dataclass
class LoopMember:
    """What a loop lowering says about an op it puts in a loop: ``op.loop_member``.

    The lowerings (``for_each_tile`` and the loop-tiling lowering) write it as they
    build a loop; ``collapse`` / ``build_pending_loop_nodes`` read it to build the
    ``LoopNode``s and record the facts in them, then delete it from every op a node
    holds: from then on the nodes own the facts. (A member is an op whose nodes hold
    a tiling entry for it; this record is what the lowerings write BEFORE that.) It
    holds the loop's own facts only. An access's per-trip advance is the loop
    variable's coefficient in the access's index (``loop_facts.read_advance``).

    Attributes
    ----------
    loop_group_id:
        Tuple encoding the nesting path, e.g. ``(0,)`` for an outermost
        group, ``(0, 0)`` for a nested group inside group 0.
    loop_count:
        List of trip counts, one per nesting level from outermost to
        innermost.  ``len(loop_count) == len(loop_group_id)`` always holds.
    loop_tiled_dims:
        List of lists, one sub-list per nesting level.  Each sub-list
        contains the ``data.ranges`` positional indices that are tiled at
        that level.  An empty sub-list means the op is loop-invariant at
        that level.
    loop_tiled_reduction_dims:
        List of lists, one sub-list per nesting level.  Each sub-list
        contains the ``data.reduction_ranges`` positional indices that are
        tiled at that level.  An empty sub-list means no reduction dim is
        tiled at that level.  Parallel to ``loop_tiled_dims``.
    strict_loop_vars:
        True on an op the loop-tiling lowering made: its ``dim_hints`` list the
        loop variable of EVERY level, so an op that lists none is a compiler bug
        and not a loop-invariant op. False on a ``for_each_tile`` op, where an op
        that lists no loop variable (the loop's fill, say) simply does not move
        with the loop. Read by ``loop_facts`` and the kernel's advance lookup.
    """

    loop_group_id: tuple[int, ...]
    loop_count: list[sympy.Expr]
    loop_tiled_dims: list[list[int]]
    loop_tiled_reduction_dims: list[list[int]] = field(default_factory=list)
    strict_loop_vars: bool = False


class LoopNode(ir.Operation):
    """A counted loop: its body ops in execution order, plus per-loop facts.

    ``body`` holds ordinary operations and nested ``LoopNode``s.  Body ops keep
    their own names and stay in the graph's one buffer namespace; the node is
    not registered in ``graph.name_to_op``.

    ``origin_node``, ``origins``, ``stream_idx`` and ``mempool`` exist from
    construction because ``ir.Operation.get_origin_node`` / ``get_origins`` /
    ``get_stream_idx`` assert the attribute exists, and the scheduler asks.
    """

    def __init__(
        self,
        name: str,
        body: Iterable[ir.Operation],
        *,
        induction: sympy.Symbol | None,
        trip_count: Any,
        carries: Iterable[Any] = (),
        group_id: int | None = None,
        origin_node: Any = None,
        origins: OrderedSet[Any] | None = None,
    ) -> None:
        # ir.Operation is a dataclass; its __post_init__ is not run by a
        # subclass's own __init__, so set what it would set.
        self._config_patches: dict[str, Any] = {}
        self.operation_name = name
        self.body: list[ir.Operation] = list(body)
        self.induction = induction
        self.trip_count = trip_count
        self.carries: tuple[Any, ...] = tuple(carries)
        # This loop's index among its siblings (its entry in a member's
        # ``loop_group_id``), and for each leaf op of the body, by name, what that
        # op tiles at this level: ``(tiled_dims, tiled_reduction_dims)``. A tiled dim
        # is not recoverable from the op's own index (the range is already divided
        # and an access need not move with the loop), so the lowering that divided
        # it records it here.
        # INVARIANT (stage 9.3a): ``tiling`` is written only by ``_fill_tiling`` /
        # ``record_member`` / ``_wrap`` (from the op's ``loop_member``), and each leaf op's
        # ``_loop_chain`` only by ``_set_chain``, which the node builder (``_wrap``),
        # the edit helpers below and ``expand`` call. A new edit site calls one of
        # those helpers; it never assigns either directly.
        self.group_id = group_id
        # True on a loop the loop-tiling lowering made: every member's dim_hints list
        # the loop variable of every level, so a member that lists none is a compiler
        # bug and not a loop-invariant op (a for_each_tile loop's fill, say).
        self.strict_loop_vars = False
        # False on a node built by hand (unit tests), whose facts nothing recorded.
        self.facts_recorded = False
        self.tiling: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        self.origin_node = origin_node
        self.origins: OrderedSet[Any] = (
            OrderedSet(origins) if origins is not None else OrderedSet()
        )
        self.stream_idx: int | None = None
        self.mempool: Any = None
        # Set when the trip count is read on the device (``for_each_tile``'s
        # ``active_count``); None for a loop that always runs ``trip_count`` trips.
        self.count_source: LoopCountSource | None = None

    # ir.Operation's dataclass __eq__ compares (empty) field tuples, so any two
    # LoopNodes would compare equal and ``list.remove`` could take the wrong
    # one.  A node is identified by identity.
    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)

    def get_name(self) -> str:
        assert self.operation_name is not None
        return self.operation_name

    def get_operation_name(self) -> str:
        assert self.operation_name is not None
        return self.operation_name

    @property
    def name(self) -> str:
        return self.get_name()

    def get_device(self):
        for op in all_ops(self.body):
            return op.get_device()
        return None

    def get_outputs(self) -> list[ir.Buffer]:
        outputs: list[ir.Buffer] = []
        for op in self.body:
            outputs.extend(op.get_outputs())
        return outputs

    def is_extern(self) -> bool:
        return False

    def get_origins(self) -> OrderedSet[Any]:
        return self.origins

    def mutation_targets(self) -> list[str]:
        """Names of the buffers the body's ``MutationLayoutSHOULDREMOVE`` ops write."""
        from .deadcode_elimination import _mutation_target

        targets: list[str] = []
        for op in all_ops(self.body):
            target = _mutation_target(op)
            if target is not None and target not in targets:
                targets.append(target)
        return targets

    def get_read_writes(self) -> dependencies.ReadWrites:
        """The plain union of the body's reads and writes, plus one ``StarDep``
        write per body mutation target, so a pass that judges liveness by
        writes sees that the loop writes into storage it does not own, and a
        ``StarDep`` read of the count buffer when ``count_source`` is set."""
        reads: OrderedSet[dependencies.Dep] = OrderedSet()
        writes: OrderedSet[dependencies.Dep] = OrderedSet()
        for op in self.body:
            rw = op.get_read_writes()
            reads |= OrderedSet(rw.reads)
            writes |= OrderedSet(rw.writes)
        for target in self.mutation_targets():
            writes.add(dependencies.StarDep(target))
        if self.count_source is not None:
            # The loop reads its count before every trip, so the count's
            # producer stays live and runs first.
            reads.add(dependencies.StarDep(self.count_source.buffer))
        return dependencies.ReadWrites(reads, writes, OrderedSet())

    def has_side_effects(self) -> bool:
        """True when any leaf op of the body has a side effect (a mutation or
        an impure fallback), by ``deadcode_elimination``'s own predicate."""
        from .deadcode_elimination import _has_side_effects

        return any(_has_side_effects(op) for op in all_ops(self.body))

    def __repr__(self) -> str:
        return (
            f"LoopNode({self.operation_name}, trip_count={self.trip_count}, "
            f"induction={self.induction}, {len(self.body)} body entries)"
        )


def all_ops(operations: Iterable[ir.Operation]) -> Iterator[ir.Operation]:
    """Every leaf (non-node) op in program order, descending into ``LoopNode``s."""
    if isinstance(operations, OpsView):
        operations = operations.real
    for op in operations:
        if isinstance(op, LoopNode):
            yield from all_ops(op.body)
        else:
            yield op


# flat_view hands back what it is given (the view, or a plain list), so a caller
# keeps the type it passed in.
_Ops = TypeVar("_Ops", bound="list[ir.Operation] | OpsView")


def flat_view(operations: _Ops) -> _Ops:
    """Every leaf op, in program order, for a pass that does not care which
    loops an op runs in.

    Naming the flat iteration is the point: a pass that writes
    ``for op in flat_view(graph.operations)`` says it is loop-blind. During the
    pipeline ``graph.operations`` is a :class:`GuardedOperations`, and its one
    live ``OpsView`` comes back, so an op a helper inserts while the pass
    iterates is seen. An ``OpsView`` comes back as itself, and a plain list
    without a ``LoopNode`` as itself too. A plain list that holds a ``LoopNode``
    raises ``ValueError``: iterate it with ``walk_ops`` or ``all_ops``. Edit
    through the ``loop_node`` helpers, never the view.

    Flat order is program order, not execution count or time: ask
    ``loop_queries.LoopProgram`` how often an op runs, which loops two ops
    share, or when a buffer is live.
    """
    if isinstance(operations, GuardedOperations):
        return operations._view  # type: ignore[return-value]
    if isinstance(operations, OpsView):
        return operations
    if has_loop_nodes(operations):
        raise ValueError(
            "flat_view of a list that holds LoopNodes would yield the nodes, not "
            "their ops: iterate it with walk_ops or all_ops"
        )
    return operations


def walk_ops(
    operations: "list[ir.Operation] | OpsView",
    enclosing: tuple["LoopNode", ...] = (),
) -> Iterator[tuple[ir.Operation, tuple["LoopNode", ...]]]:
    """Each leaf op with the ``LoopNode``s that enclose it, outermost first,
    in program order: for a pass that needs to know which loops an op is in.

    A generator over the real nested lists: take ``list(walk_ops(...))``
    before editing them. Program order is not execution count or time; ask
    ``loop_queries.LoopProgram`` for those.
    """
    if isinstance(operations, OpsView):
        operations = operations.real
    for op in operations:
        if isinstance(op, LoopNode):
            yield from walk_ops(op.body, (*enclosing, op))
        else:
            yield op, enclosing


def has_loop_nodes(operations: Iterable[ir.Operation]) -> bool:
    if isinstance(operations, OpsView):
        operations = operations.real
    return any(isinstance(op, LoopNode) for op in operations)


def top_level(
    operations: "list[ir.Operation] | OpsView",
) -> tuple[ir.Operation, ...]:
    """The real top-level entries, ``LoopNode``s included, in program order.

    For code that reads the nesting on purpose (the IR dump, the cost dump,
    dead-code elimination, which removes a dead loop whole). A tuple, so it
    cannot be used to edit the list: edit through the ``loop_node`` helpers.
    """
    if isinstance(operations, OpsView):
        operations = operations.real
    return tuple(operations)


def known_loop_free(operations: "list[ir.Operation] | OpsView") -> bool:
    """Whether ``operations`` is the pipeline's container marked loop-free.

    The mark is set when the container is installed on a graph with no
    ``LoopNode``, cleared by the builders and set again by :func:`expand`;
    while it is set the container's flat view reads the real list itself. A
    bare ``OpsView`` or a plain list is never marked. ``loop_checker`` checks
    that a marked list holds no node.
    """
    return isinstance(operations, GuardedOperations) and operations._view._loop_free


def _mark_loop_free(operations: Any, loop_free: bool) -> None:
    if isinstance(operations, GuardedOperations):
        operations._view._loop_free = loop_free
        operations._view._changed()


def storage_id(operations: "list[ir.Operation] | OpsView") -> int:
    """The identity of the real top-level list, through any view or container.

    For a registry keyed by the graph's list (``for_each_tile_lowering``'s
    marker maps): a writer handed a pass's view and a reader handed
    ``graph.operations`` get the same key.
    """
    if isinstance(operations, OpsView):
        operations = operations.real
    return id(operations)


def owning_list(
    operations: "list[ir.Operation] | OpsView", op: ir.Operation
) -> tuple[list[ir.Operation], int] | None:
    """``(list, index)`` of the list that directly holds ``op`` (by identity),
    searching nested nodes; ``None`` if ``op`` is nowhere in ``operations``."""
    if isinstance(operations, OpsView):
        operations = operations.real
    for i, entry in enumerate(operations):
        if entry is op:
            return operations, i
        if isinstance(entry, LoopNode):
            found = owning_list(entry.body, op)
            if found is not None:
                return found
    return None


class OpsView(MutableSequence):
    """A flat READ-ONLY view over a nested op list.

    What a pass gets from ``flat_view(graph.operations)``: ``graph.operations``
    itself is a :class:`GuardedOperations` during the pipeline, which refuses a
    read that does not name how it reads. Iteration, ``len``, indexing and
    ``index`` see the leaf ops in program order, exactly the list a pass saw
    before nodes existed.  ``append`` (what
    ``GraphLowering.register_operation`` does with a newly lowered op) goes to
    the top level and ``hoist_to_front`` moves ops to the head of the graph.
    ``insert``, ``remove``, item assignment and ``del`` raise ``TypeError``: a
    pass that edits the graph says where an op goes with ``insert_before`` /
    ``insert_after`` / ``move_before`` / ``move_after`` / ``remove_op`` /
    ``replace_op``.

    The order is program order, not execution count or time: an op's position
    says nothing about how often it runs. Ask ``loop_queries.LoopProgram`` for
    that, for shared loops, a loop's span and a buffer's uses and lifetime (build it
    from the graph, or pass ``input_names=`` when building from this view); ask
    ``loop_facts`` for what a loop tiles and how an access advances.
    """

    def __init__(self, real: list[ir.Operation]) -> None:
        self.real = real
        self._cache: list[ir.Operation] | None = None
        # Set only by the pipeline's GuardedOperations, while its list holds no
        # LoopNode (see known_loop_free): the flat order is then the real list.
        self._loop_free = False

    def _flat(self) -> list[ir.Operation]:
        # A loop-free list is its own flat order: read it live, with no copy
        # to rebuild after an edit.
        if self._loop_free:
            return self.real
        # Otherwise cached between edits: passes index the list in loops. Every
        # edit goes through the loop_node helpers or this view's own methods,
        # and each drops the cache.
        if self._cache is None:
            self._cache = list(all_ops(self.real))
        return self._cache

    def _changed(self) -> None:
        self._cache = None

    def _locate(self, op: ir.Operation) -> tuple[list[ir.Operation], int]:
        found = owning_list(self.real, op)
        if found is None:
            raise ValueError(f"{op!r} is not in the operations list")
        return found

    def __iter__(self) -> Iterator[ir.Operation]:
        # By position, re-reading the length each step, as a list iterator
        # does: a pass that edits the list while iterating it sees exactly
        # what it saw on a flat list.
        i = 0
        while i < len(self):
            yield self._flat()[i]
            i += 1

    def __reversed__(self) -> Iterator[ir.Operation]:
        i = len(self) - 1
        while 0 <= i < len(self):
            yield self._flat()[i]
            i -= 1

    def __len__(self) -> int:
        return len(self._flat())

    def __contains__(self, op: object) -> bool:
        return op in self._flat()

    def __getitem__(self, i):
        return self._flat()[i]

    def index(self, op, *args) -> int:
        return self._flat().index(op, *args)

    def append(self, op: ir.Operation) -> None:
        # GraphLowering.register_operation appends newly lowered ops at the
        # end; the pass that lowered them then relocates them.
        self._changed()
        self.real.append(op)

    # The view is read-only apart from ``append`` and ``hoist_to_front``. "Next to
    # this flat neighbour" does not say whether an op belongs inside a loop body or
    # beside the node, so a pass that edits the graph names where the op goes with
    # ``insert_before`` / ``insert_after`` / ``move_before`` / ``move_after`` /
    # ``remove_op`` / ``replace_op`` (below). The four list mutators exist only
    # because ``MutableSequence`` requires them; they fail loudly.
    def _refuse(self, what: str) -> TypeError:
        return TypeError(
            f"OpsView is a read-only view: {what} would place the op by its flat "
            "neighbour. Use insert_before / insert_after / move_before / move_after "
            "/ remove_op / replace_op from torch_spyre._inductor.loop_node."
        )

    def insert(self, i: int, op: ir.Operation) -> None:
        raise self._refuse("insert")

    def remove(self, op: ir.Operation) -> None:
        raise self._refuse("remove")

    def __setitem__(self, i, op) -> None:
        raise self._refuse("item assignment")

    def __delitem__(self, i) -> None:
        raise self._refuse("del")

    def hoist_to_front(self, ops: Iterable[ir.Operation]) -> None:
        """Move ``ops``, in the order given, to the head of the TOP-LEVEL list,
        taking each out of whichever list holds it (a loop body included).

        This is the one edit that crosses a node boundary on purpose, which
        ``view[:] = ...`` cannot express: it only permutes ops within the list
        that holds them. ``dedup_and_promote_constants`` uses it to take
        loop-invariant constants out of their loops. Drops the flat cache.

        One pass over the nesting, not a search per op. Raises ``ValueError``,
        moving nothing, if an op is not in the list.
        """
        ops = list(ops)
        wanted = {id(op) for op in ops}
        found: set[int] = set()

        def find(lst: list[ir.Operation]) -> None:
            for entry in lst:
                if id(entry) in wanted:
                    found.add(id(entry))
                elif isinstance(entry, LoopNode):
                    find(entry.body)

        def drop(lst: list[ir.Operation]) -> None:
            lst[:] = [entry for entry in lst if id(entry) not in wanted]
            for entry in lst:
                if isinstance(entry, LoopNode):
                    drop(entry.body)

        find(self.real)
        for op in ops:
            if id(op) not in found:
                raise ValueError(f"{op!r} is not in the operations list")
        drop(self.real)
        self.real[:0] = ops
        for op in ops:
            _set_chain(op, ())
        self._changed()


class GuardedOperations(OpsView):
    """``graph.operations`` for the length of the pre-scheduling pipeline.

    It holds the real nested list (``real``) and cannot be iterated or indexed
    without naming how: a pass reads it with :func:`flat_view` (the leaf ops in
    program order, live under edits), :func:`walk_ops` (each op with its loops),
    :func:`all_ops` (a generator over the leaves) or :func:`top_level` (the real
    top-level entries, for code that reads the nesting). Plain iteration,
    ``reversed``, integer indexing, ``index`` and any slice but one from a
    ``len()`` mark raise ``TypeError``. Edits are refused as ``OpsView`` refuses
    them.

    What Inductor relies on keeps working: ``len`` is the leaf count (a newly
    lowered op is named ``op{len(graph.operations)}``), ``append`` goes to the
    top level, ``in`` asks leaf membership, and ``ops[mark:]`` is a list of the
    leaf ops appended since ``mark = len(ops)``.

    It caches nothing itself: ``len``, ``in``, the mark slice and
    :func:`flat_view` all use one ``OpsView`` it owns. While the list holds no
    ``LoopNode`` (nearly every graph), that view reads the real list itself, so
    an edit costs what it costs on a list; once a node is built it caches the
    flat order, and every edit through the helpers drops the cache. Only
    :func:`build_pending_loop_nodes` and :func:`collapse` build nodes, and they
    clear the mark; :func:`expand` sets it again (:func:`known_loop_free`).
    """

    def __init__(self, real: list[ir.Operation]) -> None:
        self.real = real
        self._view = OpsView(real)
        self._view._loop_free = not has_loop_nodes(real)

    def _flat(self) -> list[ir.Operation]:
        return self._view._flat()

    def _changed(self) -> None:
        self._view._changed()

    def _unnamed(self, what: str) -> TypeError:
        return TypeError(
            f"graph.operations cannot be {what} during pre-scheduling: name the "
            "read with flat_view (leaf ops in program order), walk_ops (each op "
            "with its loops), all_ops (a generator over the leaves) or top_level "
            "(the top-level entries) from torch_spyre._inductor.loop_node."
        )

    def __iter__(self) -> Iterator[ir.Operation]:
        raise self._unnamed("iterated")

    def __reversed__(self) -> Iterator[ir.Operation]:
        raise self._unnamed("iterated")

    def __getitem__(self, i):
        if (
            isinstance(i, slice)
            and i.start is not None
            and i.stop is None
            and i.step is None
        ):
            return list(self._view[i])
        raise self._unnamed("indexed")

    def index(self, op, *args) -> int:
        raise self._unnamed("asked for an index")


_BUILDING_LOOP: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "torch_spyre_building_loop", default=False
)


@contextlib.contextmanager
def building_loop() -> Iterator[None]:
    """Mark code that builds or takes apart loops.

    The graph is legitimately inconsistent while a loop is half built, so the
    insertion API (and later the loop checker) relax their checks while this
    is set.  One flag per context (thread); nesting is allowed.
    """
    token = _BUILDING_LOOP.set(True)
    try:
        yield
    finally:
        _BUILDING_LOOP.reset(token)


def in_building_loop() -> bool:
    return _BUILDING_LOOP.get()


# ---------------------------------------------------------------------------
# Insertion points
# ---------------------------------------------------------------------------
#
# A pass that adds an op to a loop says WHERE, in terms of the node, and the op
# becomes a member (or not) because of where it is. The functions below act on
# the REAL nested list, not on OpsView: OpsView.insert places an op beside the
# op at a flat index, so "just before the loop" lands inside the body.
#
# The plan names six points; they are these four calls. Before and after "the
# loop" and before and after "a given node" are the same call on a
# :class:`LoopNode` anchor; "start of each iteration" and "the back edge" are
# ``insert_at_start`` and ``insert_on_back_edge``. An op that carries its own
# index expression is the caller's: it may use the variable of any enclosing
# loop, and ``loop_checker`` rule 2 verifies that between passes.
#
# A pass hands these ``graph.operations`` (the guarded container) or a flat
# :class:`OpsView`, and they accept either (and drop its cached order): that is
# how a pass says WHERE an op belongs without going through ``view.insert``,
# which puts the op beside whatever op sits at a flat position. The placement rule is the anchor's:
#
#   * ``insert_before(view, node, op)`` / ``insert_after(view, node, op)``: the op
#     is outside the loop, in the list that holds the node, and runs once;
#   * ``insert_before(view, body_op, op)`` / ``insert_after(view, body_op, op)``:
#     the op is in that body and runs every trip;
#   * ``move_before`` / ``move_after`` take an op that is already in the graph (a
#     freshly lowered op was appended at the top level by
#     ``GraphLowering.register_operation``) out of its list and apply the same rule;
#   * ``remove_op`` removes an op from whichever list holds it, and
#     ``remove_ops`` every op a predicate selects;
#   * ``replace_op`` puts one op where another is, and ``replace_with_ops``
#     several.
#
# ``OpsView.append`` stays for the one caller that cannot choose, op registration.


def _pipeline_list(operations: "list[ir.Operation] | OpsView") -> list[ir.Operation]:
    """The real list ``collapse`` / ``expand`` / ``build_pending_loop_nodes``
    rewrite: ``graph.operations`` itself, or the list a ``GuardedOperations``
    holds (whose cached flat order is dropped). A bare ``OpsView`` is refused:
    these rewrite the whole graph, which no pass's view stands for."""
    assert not isinstance(operations, OpsView) or isinstance(
        operations, GuardedOperations
    ), "needs graph.operations, not a view"
    return _real_list(operations)


def _real_list(operations: "list[ir.Operation] | OpsView") -> list[ir.Operation]:
    """The nested list behind ``operations``, with a view's cached order dropped
    (the caller is about to edit the lists it holds)."""
    if isinstance(operations, OpsView):
        operations._changed()
        return operations.real
    return operations


def _enclosing_chain(
    operations: list[ir.Operation], target: ir.Operation
) -> list[LoopNode] | None:
    """Nodes holding ``target``, outermost first; ``None`` if it is not there."""
    for entry in operations:
        if entry is target:
            return []
        if isinstance(entry, LoopNode):
            inner = _enclosing_chain(entry.body, target)
            if inner is not None:
                return [entry, *inner]
    return None


def _holder(
    operations: list[ir.Operation], anchor: ir.Operation
) -> tuple[list[ir.Operation], int]:
    found = owning_list(operations, anchor)
    if found is None:
        raise ValueError(f"{anchor!r} is not in the operations list")
    return found


def _set_chain(entry: ir.Operation, chain: tuple["LoopNode", ...]) -> None:
    """Point every leaf op under ``entry`` at its enclosing nodes, outermost first
    (``chain`` is what encloses ``entry`` itself)."""
    if isinstance(entry, LoopNode):
        inner = (*chain, entry)
        for child in entry.body:
            _set_chain(child, inner)
    else:
        entry._loop_chain = chain  # type: ignore[attr-defined]


def record_member(
    op: ir.Operation,
    tiling: Iterable[tuple[Iterable[int], Iterable[int]]],
) -> None:
    """``op``, already placed in built nodes, is a member of their loops, and tiles
    ``tiling[level] = (tiled_dims, tiled_reduction_dims)`` at each level, outermost
    first. This is how a pass that puts a new op into a loop says what the op is
    to the loop; nothing is stamped on the op. Raises ``ValueError`` if the op is in
    no node or ``tiling`` does not have one entry per node around it.
    """
    chain = getattr(op, "_loop_chain", ())
    tiling = [(tuple(dims), tuple(reduction)) for dims, reduction in tiling]
    if not chain or len(chain) != len(tiling):
        raise ValueError(
            f"{op.get_name()} is in {len(chain)} loop node(s), not {len(tiling)}"
        )
    for node, entry in zip(chain, tiling):
        node.tiling[op.get_name()] = entry


def inherit_loop_membership(source: ir.Operation, target: ir.Operation) -> None:
    """``target`` stands in for ``source`` (a rebuilt or a probe copy of it, same
    name): it is a member of the same loops. The nodes' tiling is keyed by name, so
    only the pointer to the nodes needs copying."""
    target._loop_chain = tuple(getattr(source, "_loop_chain", ()))  # type: ignore[attr-defined]
    if hasattr(target, "_member_like"):  # a copy made by copy_op_metadata
        del target._member_like  # type: ignore[attr-defined]


def _drop_spent_records(entry: ir.Operation) -> None:
    """Remove a lowering's ``loop_member`` from the leaf ops under ``entry`` that sit
    in built nodes: the nodes hold the facts, so the record would be read by nothing."""
    for leaf in all_ops([entry]):
        chain = getattr(leaf, "_loop_chain", ())
        if (
            chain
            and all(node.facts_recorded for node in chain)
            and hasattr(leaf, "loop_member")
        ):
            del leaf.loop_member  # type: ignore[attr-defined]


def _fill_tiling(entry: ir.Operation, overwrite: bool = False) -> None:
    """Give each node enclosing a leaf op of ``entry`` the op's tiled dims at that
    level, read from the op's ``loop_member``, unless the node already has them
    (``overwrite`` replaces them)."""
    for leaf in all_ops([entry]):
        info = getattr(leaf, "loop_member", None)
        if info is None:
            continue
        name = leaf.get_name()
        for level, node in enumerate(getattr(leaf, "_loop_chain", ())):
            if overwrite or name not in node.tiling:
                node.tiling[name] = (
                    _level_dims(getattr(info, "loop_tiled_dims", None) or (), level),
                    _level_dims(
                        getattr(info, "loop_tiled_reduction_dims", None) or (), level
                    ),
                )


def _level_dims(lists: Any, level: int) -> tuple[int, ...]:
    return tuple(lists[level]) if level < len(lists) else ()


def _adopt(operations: list[ir.Operation], entry: ir.Operation) -> None:
    """``entry`` was just put in ``operations``: record which nodes enclose it."""
    chain = _enclosing_chain(operations, entry)
    assert chain is not None
    _set_chain(entry, tuple(chain))
    _fill_tiling(entry)
    _drop_spent_records(entry)
    _take_donor_tiling(entry)


def _take_donor_tiling(entry: ir.Operation) -> None:
    """An op built by ``copy_op_metadata`` from a member (``_member_like``) that is now
    in the same nodes tiles what the member tiles."""
    for leaf in all_ops([entry]):
        donor = getattr(leaf, "_member_like", None)
        if donor is None:
            continue
        del leaf._member_like  # type: ignore[attr-defined]
        for node in getattr(leaf, "_loop_chain", ()):
            if donor.get_name() in node.tiling and leaf.get_name() not in node.tiling:
                node.tiling[leaf.get_name()] = node.tiling[donor.get_name()]


def _extern_entry(
    real: list[ir.Operation], anchor: ir.Operation, op: ir.Operation
) -> ir.Operation | None:
    """The top-level entry ``op`` must go before, when ``op`` runs once and
    ``anchor`` sits in a loop body; ``None`` when ``op`` goes next to ``anchor``.
    Raises ``Unsupported`` if ``op`` reads what that loop writes."""
    if not runs_once_outside_loops(op):
        return None
    entry = top_level_entry(real, anchor)
    if entry is anchor:
        return None
    assert isinstance(entry, LoopNode)
    _refuse_before_loop(entry, [op])
    return entry


def _refuse_extern_in_body(op: ir.Operation) -> None:
    if runs_once_outside_loops(op):
        raise ValueError(
            f"{type(op).__name__} {op.get_name()} is an extern kernel; an extern "
            "kernel cannot run in a loop body"
        )


def insert_before(
    operations: "list[ir.Operation] | OpsView",
    anchor: ir.Operation,
    op: ir.Operation,
) -> None:
    """Insert ``op`` immediately before ``anchor``, in the list that holds it.

    ``anchor`` may be an ordinary op or a :class:`LoopNode`. Before a node, the
    op runs once, outside the loop; before a body op, it runs every trip.

    ``operations`` may be ``graph.operations`` or a pass's flat view. Unlike
    ``view.insert(view.index(x), op)``, naming a node puts the op outside it even
    when the node's first member is the next flat op.

    An extern kernel (:func:`runs_once_outside_loops`) never goes in a body: next
    to a body op it goes before the anchor's outermost loop, or ``Unsupported``
    is raised if it reads what that loop writes. That refusal comes from the
    graph's content (an extern that needs data from inside the loop, which Spyre
    cannot run there), a limit and not an API misuse; a misuse, such as naming a
    body position, raises ``ValueError``.
    """
    real = _real_list(operations)
    _insert_before(real, anchor, op, _extern_entry(real, anchor, op))


def _insert_before(
    real: list[ir.Operation],
    anchor: ir.Operation,
    op: ir.Operation,
    entry: ir.Operation | None,
) -> None:
    """:func:`insert_before` with ``entry`` (:func:`_extern_entry`) already computed."""
    lst, i = _holder(real, anchor if entry is None else entry)
    lst.insert(i, op)
    _adopt(real, op)


def insert_after(
    operations: "list[ir.Operation] | OpsView",
    anchor: ir.Operation,
    op: ir.Operation,
) -> None:
    """Insert ``op`` immediately after ``anchor``, in the list that holds it.

    After a :class:`LoopNode` the op runs once, after the last trip (the
    allocator's post-loop drain). After a body op it runs every trip.

    ``operations`` may be ``graph.operations`` or a pass's flat view: the op then
    goes next to its anchor in the nested list. ``view.insert`` cannot say that, and
    puts an op inserted past the last flat position at the top level, outside the
    loop it was meant for.

    An extern kernel never goes in a body: next to a body op it goes before the
    anchor's outermost loop (see :func:`insert_before`), not after the anchor.
    The redirect is sound because it succeeds only when the extern reads nothing
    the loop writes, and the anchor's output is among those: so before the loop is
    equivalent to after the anchor. A pass (padding's fill constant, via
    ``move_before``) relies on it.
    """
    real = _real_list(operations)
    _insert_after(real, anchor, op, _extern_entry(real, anchor, op))


def _insert_after(
    real: list[ir.Operation],
    anchor: ir.Operation,
    op: ir.Operation,
    entry: ir.Operation | None,
) -> None:
    """:func:`insert_after` with ``entry`` (:func:`_extern_entry`) already computed."""
    if entry is not None:
        _insert_before(real, anchor, op, entry)
        return
    lst, i = _holder(real, anchor)
    lst.insert(i + 1, op)
    _adopt(real, op)


def remove_op(operations: "list[ir.Operation] | OpsView", op: ir.Operation) -> None:
    """Remove ``op`` (by identity) from whichever list holds it.

    ``op`` may be a :class:`LoopNode`. Removing a body's last member leaves the
    node, empty: nothing here decides what an empty node means. Raises
    ``ValueError`` if ``op`` is not in ``operations``.
    """
    _detach(operations, op)
    for leaf in all_ops([op]):
        for node in getattr(leaf, "_loop_chain", ()):
            node.tiling.pop(leaf.get_name(), None)
        leaf._loop_chain = ()  # type: ignore[attr-defined]


def _detach(operations: "list[ir.Operation] | OpsView", op: ir.Operation) -> None:
    """Take ``op`` out of the list that holds it, keeping its recorded facts (a
    move puts it back)."""
    lst, i = _holder(_real_list(operations), op)
    del lst[i]


def replace_op(
    operations: "list[ir.Operation] | OpsView", old: ir.Operation, new: ir.Operation
) -> None:
    """Put ``new`` where ``old`` is, in whichever list holds ``old``:
    ``replace_with_ops`` with one new op.

    When ``new`` has another name and ``old`` sits in a node, ``old`` is
    forgotten (its nodes' tiling entry and its chain go); a ``new`` of the same
    name takes the entry over. Raises ``ValueError`` if ``old`` is not in
    ``operations``, or if ``new`` is an extern kernel and ``old`` is in a loop
    body (an extern cannot run there).
    """
    replace_with_ops(operations, old, [new])


def replace_with_ops(
    operations: "list[ir.Operation] | OpsView",
    old: ir.Operation,
    new_ops: Sequence[ir.Operation],
) -> None:
    """Put ``new_ops``, in order, where ``old`` is, in whichever list holds
    ``old``. The new ops join the nodes that enclose ``old`` (each new op's
    ``loop_member``, if any, gives its tiling there).

    ``old`` may be a :class:`LoopNode`; replacing a nested node by its body
    moves those ops into the enclosing loop, keeping their entries there. Every
    leaf op of ``old`` that is not among the new ops is forgotten as
    ``remove_op`` forgets it (its nodes' tiling entries and its chain), unless a
    new op takes its name, which takes the entries over. An empty ``new_ops``
    removes ``old``. Raises ``ValueError`` if ``old`` is not in ``operations``,
    or if any new op is an extern kernel and ``old`` is in a loop body; nothing
    is changed then.
    """
    new_ops = list(new_ops)
    if not new_ops:
        remove_op(operations, old)
        return
    real = _real_list(operations)
    lst, i = _holder(real, old)
    if lst is not real:
        for new in new_ops:
            _refuse_extern_in_body(new)
    # Where ``old`` sits, not ``old._loop_chain``: a node has no chain of its own.
    chain = tuple(_enclosing_chain(real, old) or ())
    lst[i : i + 1] = new_ops
    kept = {id(leaf) for leaf in all_ops(new_ops)}
    # A new op can take over only entries that outlive ``old``: those in the
    # nodes enclosing it. Outside every node there are none.
    taken = {leaf.get_name() for leaf in all_ops(new_ops) if chain}
    for leaf in all_ops([old]):
        leaf_chain = getattr(leaf, "_loop_chain", ())
        # Only an op in a node has an entry to forget.
        if id(leaf) in kept or not leaf_chain or leaf.get_name() in taken:
            continue
        for node in leaf_chain:
            node.tiling.pop(leaf.get_name(), None)
        leaf._loop_chain = ()  # type: ignore[attr-defined]
    for new in new_ops:
        _set_chain(new, chain)
        _fill_tiling(new, overwrite=True)
        _drop_spent_records(new)
        _take_donor_tiling(new)


def remove_ops(
    operations: "list[ir.Operation] | OpsView",
    select: Callable[[ir.Operation], bool],
) -> list[ir.Operation]:
    """Remove every leaf op for which ``select`` is true, from whichever list
    holds it, and return them in program order.

    ``select`` is asked about each leaf op (never a ``LoopNode``) before any is
    removed. A ``LoopNode`` whose body this empties stays; removing it is the
    caller's decision.
    """
    chosen = [op for op in all_ops(_real_list(operations)) if select(op)]
    for op in chosen:
        remove_op(operations, op)
    return chosen


# The two tables, by attribute name, so both are resolved uniformly.
_DEP_TABLES = ("additional_buffer_deps", "additional_star_deps")

# Per-graph records written by ``remove_buffer_op`` and consumed once by
# ``resolve_ordering_deps`` at scheduler entry.
_REMOVED_BUFFER_READS_ATTR = "_removed_buffer_reads"
_REMOVED_OP_TAKEOVER_ATTR = "_removed_op_takeover"


def _read_dep_names(rw: Any) -> tuple[str, ...]:
    """Buffer names read by ``rw``, in order, skipping ordering-only weak deps."""
    return tuple(
        dict.fromkeys(
            dep.name for dep in rw.reads if not isinstance(dep, dependencies.WeakDep)
        )
    )


def _write_dep_names(op: ir.Operation, rw: Any) -> OrderedSet[str]:
    """Buffer names written by a leaf ``op`` (falling back to ``op.get_name()``
    when a stub or op reports no explicit write deps)."""
    writes = OrderedSet(dep.name for dep in rw.writes if dep.name is not None)
    if not writes:
        name = op.get_name()
        if name is not None:
            writes.add(name)
    return writes


def _iter_loop_nodes(
    operations: "list[ir.Operation] | OpsView",
) -> Iterator[LoopNode]:
    """Every :class:`LoopNode` reachable from ``operations``, depth first."""
    for entry in top_level(operations):
        if isinstance(entry, LoopNode):
            yield entry
            yield from _iter_loop_nodes(entry.body)


def remove_buffer_op(
    graph: Any,
    op: ir.Operation,
    *,
    taken_over_by: ir.Operation | Sequence[ir.Operation] | None = None,
    pop_name_to_buffer: bool = False,
    pop_name_to_op: bool = False,
) -> None:
    """Remove a pre-scheduling op and record what ``resolve_ordering_deps`` needs.

    This is the single removal entry point for pre-scheduling passes (issues
    #6418, #6967). Rather than editing ``additional_buffer_deps`` and
    ``additional_star_deps`` inline at every removal site, passes call this
    helper to record:

    * each removed buffer's read names (for value-role resolution), and
    * ``taken_over_by`` (the op or ops that now do ``op``'s work, or ``None``
      if nothing does, for key-role transfer).

    ``op`` may be a :class:`LoopNode`: each leaf's own writes and reads are
    recorded (never the node's ``mutation_targets()``, which it does not own),
    and the node's own operation name records ``taken_over_by``.

    ``resolve_ordering_deps(graph)`` consumes these records once at scheduler
    entry, making removal resolution order-independent across passes.
    """
    if taken_over_by is None:
        takeover_names: tuple[str, ...] = ()
    elif isinstance(taken_over_by, Sequence):
        takeover_names = tuple(
            dict.fromkeys(target.get_operation_name() for target in taken_over_by)
        )
    else:
        takeover_names = (taken_over_by.get_operation_name(),)
    removed_reads: dict[str, tuple[str, ...]] | None = getattr(
        graph, _REMOVED_BUFFER_READS_ATTR, None
    )
    if removed_reads is None:
        removed_reads = {}
        setattr(graph, _REMOVED_BUFFER_READS_ATTR, removed_reads)
    removed_takeover: dict[str, tuple[str, ...]] | None = getattr(
        graph, _REMOVED_OP_TAKEOVER_ATTR, None
    )
    if removed_takeover is None:
        removed_takeover = {}
        setattr(graph, _REMOVED_OP_TAKEOVER_ATTR, removed_takeover)

    name_to_buffer = getattr(graph, "name_to_buffer", None)
    name_to_op = getattr(graph, "name_to_op", None)

    for leaf in all_ops([op]):
        rw = leaf.get_read_writes()
        reads = _read_dep_names(rw)
        for buf_name in _write_dep_names(leaf, rw):
            graph.removed_buffers.add(buf_name)
            removed_reads[buf_name] = reads
            if pop_name_to_buffer and name_to_buffer is not None:
                name_to_buffer.pop(buf_name, None)
        leaf_op_name = leaf.get_operation_name()
        removed_takeover[leaf_op_name] = takeover_names
        if pop_name_to_op and name_to_op is not None:
            name_to_op.pop(leaf_op_name, None)

    if isinstance(op, LoopNode):
        removed_takeover[op.get_operation_name()] = takeover_names

    remove_op(graph.operations, op)


def resolve_ordering_deps(graph: Any) -> None:
    """Resolve ``additional_buffer_deps`` and ``additional_star_deps`` once.

    Runs at scheduler entry, before ``Scheduler.compute_dependencies`` and
    ``loop_scheduler._forward_additional_deps``. Uses the records written by
    :func:`remove_buffer_op`:

    * **Value role (dep name):** a dep on a removed buffer is replaced
      transitively by the buffers that removed op read (in order, deduplicated).
      Cycles in removed reads are ignored; a removed op with no reads drops the
      dep. Any name that is neither a live buffer nor recorded by
      ``remove_buffer_op`` raises ``RuntimeError`` naming it.
    * **Key role (entry owner):** an entry keyed on a removed op moves to its
      ``taken_over_by`` op (following takeover chains), merging in order into
      any existing entry there; with no takeover it is dropped. An unknown key
      raises ``RuntimeError``.
    * **Self-deps & empty entries:** a dep naming its target op or one of its
      own output buffers (including body buffers of a ``LoopNode``) is dropped,
      and an entry left empty leaves the table.
    * **Reader-cycle check:** when an entry moves from a removed op to a
      different op (for example an upstream takeover), making the takeover
      depend on one of its own readers raises ``RuntimeError`` instead of
      leaving a cycle for the scheduler.
    """
    tables = [
        table
        for name in _DEP_TABLES
        if (table := getattr(graph, name, None)) is not None and table
    ]
    if not tables:
        return

    removed_reads: Mapping[str, tuple[str, ...]] = (
        getattr(graph, _REMOVED_BUFFER_READS_ATTR, None) or {}
    )
    removed_takeover: Mapping[str, tuple[str, ...]] = (
        getattr(graph, _REMOVED_OP_TAKEOVER_ATTR, None) or {}
    )
    removed_buffers = getattr(graph, "removed_buffers", ())

    live_ops: set[str] = set()
    live_buffers: set[str] = set()
    buf_to_op: dict[str, ir.Operation] = {}
    op_own_buffers: dict[str, set[str]] = {}
    op_read_names: dict[int, set[str]] = {}

    for leaf in all_ops(graph.operations):
        op_name = leaf.get_operation_name()
        buf_name = leaf.get_name()
        live_ops.add(op_name)
        rw = leaf.get_read_writes()
        writes = _write_dep_names(leaf, rw)
        own = op_own_buffers.setdefault(op_name, set())
        own.update(writes)
        op_read_names[id(leaf)] = set(_read_dep_names(rw))
        if buf_name is not None:
            live_ops.add(buf_name)
            own.add(buf_name)
            live_buffers.add(buf_name)
            buf_to_op[buf_name] = leaf
        for w in writes:
            live_buffers.add(w)
            buf_to_op[w] = leaf

    for node in _iter_loop_nodes(graph.operations):
        node_name = node.get_operation_name()
        live_ops.add(node_name)
        own = op_own_buffers.setdefault(node_name, set())
        own.add(node_name)
        for leaf in all_ops(node.body):
            leaf_buf = leaf.get_name()
            if leaf_buf is not None:
                own.add(leaf_buf)
            own.update(_write_dep_names(leaf, leaf.get_read_writes()))

    live_buffers.update(getattr(graph, "graph_input_names", ()) or ())
    graph_inputs = getattr(graph, "graph_inputs", None)
    if graph_inputs:
        live_buffers.update(graph_inputs.keys())
    constants = getattr(graph, "constants", None)
    if constants:
        live_buffers.update(constants.keys())
    name_to_buffer = getattr(graph, "name_to_buffer", None)
    if name_to_buffer:
        # InputBuffer and MutationOutput are live non-Operation buffers; exclude
        # anything explicitly marked removed so unrecorded removals still error.
        non_op_live = (ir.InputBuffer, getattr(ir, "MutationOutput", ir.InputBuffer))
        for name, buf in name_to_buffer.items():
            if name not in removed_buffers and isinstance(buf, non_op_live):
                live_buffers.add(name)

    value_cache: dict[str, tuple[str, ...]] = {}

    def resolve_value(name: str, visiting: set[str]) -> tuple[tuple[str, ...], bool]:
        if name in visiting:
            return (), True
        cached = value_cache.get(name)
        if cached is not None:
            return cached, False
        if name in removed_reads:
            next_visiting = visiting | {name}
            out: list[str] = []
            hit_cycle = False
            for read_name in removed_reads[name]:
                resolved_names, child_hit = resolve_value(read_name, next_visiting)
                if child_hit:
                    hit_cycle = True
                for resolved in resolved_names:
                    if resolved not in out:
                        out.append(resolved)
            result = tuple(out)
            if not hit_cycle:
                value_cache[name] = result
            return result, hit_cycle
        if name in live_buffers:
            return (name,), False
        if name in removed_buffers:
            raise RuntimeError(
                f"ordering dependency names {name!r}, which was removed without "
                "remove_buffer_op; remove it with remove_buffer_op(graph, op, ...) "
                "in the pass that removed it so its reads are recorded for "
                "resolve_ordering_deps"
            )
        raise RuntimeError(
            f"ordering dependency names {name!r}, which is not a live buffer "
            "and was not removed via remove_buffer_op"
        )

    def resolve_keys(key: str) -> list[str]:
        def walk(current: str, visiting: set[str]) -> list[str]:
            if current not in removed_takeover:
                if current in live_ops:
                    return [current]
                raise RuntimeError(
                    f"ordering dependency is keyed on {key!r}, which is not a live "
                    "operation and was not removed via remove_buffer_op"
                )
            if current in visiting:
                raise RuntimeError(
                    f"resolve_ordering_deps: cycle in taken_over_by chain "
                    f"involving {current!r}"
                )
            next_visiting = visiting | {current}
            targets: list[str] = []
            for next_name in removed_takeover[current]:
                for target in walk(next_name, next_visiting):
                    if target not in targets:
                        targets.append(target)
            return targets

        return walk(key, set())

    def check_no_reader_cycle(orig_key: str, target_key: str, dep_name: str) -> None:
        target_writes = op_own_buffers.get(target_key, set())
        start_op = buf_to_op.get(dep_name)
        if start_op is None:
            return
        start_name = start_op.get_operation_name()
        if start_name == target_key:
            return
        # Check direct and transitive readers so moving a dep onto an upstream
        # takeover cannot hide a cycle behind an intermediate consumer.
        worklist: list[ir.Operation] = [start_op]
        visited: set[int] = set()
        while worklist:
            cur = worklist.pop()
            cur_id = id(cur)
            if cur_id in visited:
                continue
            visited.add(cur_id)
            cur_name = cur.get_operation_name()
            if cur_name == target_key:
                continue
            reads = op_read_names.get(cur_id, set())
            if reads & target_writes:
                if cur is start_op:
                    raise RuntimeError(
                        f"resolve_ordering_deps: moving ordering dep on {dep_name!r} "
                        f"from removed op {orig_key!r} to {target_key!r} would make "
                        f"{target_key!r} depend on its own reader {cur_name!r}"
                    )
                raise RuntimeError(
                    f"resolve_ordering_deps: moving ordering dep on {dep_name!r} "
                    f"from removed op {orig_key!r} to {target_key!r} would make "
                    f"{target_key!r} depend on {dep_name!r}, which transitively "
                    f"reads {target_key!r} through {cur_name!r}"
                )
            for read_name in reads:
                upstream = buf_to_op.get(read_name)
                if upstream is not None and id(upstream) not in visited:
                    worklist.append(upstream)

    for table in tables:
        rebuilt: dict[str, OrderedSet[str]] = {}
        for key, deps in list(table.items()):
            target_keys = resolve_keys(key)
            if not target_keys:
                continue
            all_resolved = list(
                dict.fromkeys(
                    resolved
                    for dep_name in deps
                    for resolved in resolve_value(dep_name, set())[0]
                )
            )
            for target_key in target_keys:
                moved = target_key != key
                target_own = op_own_buffers.get(target_key, set())
                resolved_deps = [
                    resolved
                    for resolved in all_resolved
                    if resolved != target_key and resolved not in target_own
                ]
                if moved:
                    for resolved in resolved_deps:
                        check_no_reader_cycle(key, target_key, resolved)
                if resolved_deps:
                    rebuilt.setdefault(target_key, OrderedSet()).update(resolved_deps)
        table.clear()
        table.update(rebuilt)


def hoist_to_front(
    operations: "list[ir.Operation] | OpsView", ops: Iterable[ir.Operation]
) -> None:
    """Move ``ops``, in the order given, to the head of the top-level list, taking
    each out of whichever list holds it (a loop body included).

    The free form of :meth:`OpsView.hoist_to_front`, so a plain list (a graph
    with no loop) and the view take the same call.
    """
    view = operations if isinstance(operations, OpsView) else OpsView(operations)
    view.hoist_to_front(ops)


def top_level_entry(
    operations: "list[ir.Operation] | OpsView", op: ir.Operation
) -> ir.Operation:
    """The entry of the top-level list that holds ``op``: ``op`` itself when it is
    there, otherwise the outermost :class:`LoopNode` it sits in (at any depth).

    An op that must run once, outside every loop of an anchor (a clone hoisted
    before a loop, a drain after one), is placed beside this entry, not beside the
    anchor, which may be the loop's first or last member. Raises ``ValueError`` if
    ``op`` is not in ``operations``.
    """
    real = operations.real if isinstance(operations, OpsView) else operations
    for entry in real:
        if entry is op or (
            isinstance(entry, LoopNode) and owning_list(entry.body, op) is not None
        ):
            return entry
    raise ValueError(f"{op!r} is not in the operations list")


def _move(
    operations: "list[ir.Operation] | OpsView",
    anchor: ir.Operation,
    op: ir.Operation,
    after: bool,
) -> None:
    if op is anchor:
        raise ValueError(f"cannot move {op!r} relative to itself")
    real = _real_list(operations)
    # Find both before touching either list, so a missing one changes nothing.
    _holder(real, op)
    _holder(real, anchor)
    entry = _extern_entry(real, anchor, op)  # refuse before anything is detached
    if isinstance(op, LoopNode) and owning_list(op.body, anchor) is not None:
        # Taking the node out would take the anchor with it.
        raise ValueError(f"cannot move {op!r} relative to {anchor!r}, which it holds")
    _detach(real, op)
    (_insert_after if after else _insert_before)(real, anchor, op, entry)


def move_before(
    operations: "list[ir.Operation] | OpsView",
    anchor: ir.Operation,
    op: ir.Operation,
) -> None:
    """Move ``op``, already in the graph, to immediately before ``anchor``.

    The usual case is a freshly lowered op (``GraphLowering.register_operation``
    appended it at the top level) that a pass relocates next to its consumer. The
    placement rule is :func:`insert_before`'s: before a node the op is outside the
    loop, before a body op it is in that body. ``op`` may come from any list, and
    may be a :class:`LoopNode` (it moves with its body) as long as ``anchor`` is not
    inside it. An extern kernel goes before the anchor's outermost loop, or is
    refused (:func:`insert_before`).
    """
    _move(operations, anchor, op, after=False)


def move_after(
    operations: "list[ir.Operation] | OpsView",
    anchor: ir.Operation,
    op: ir.Operation,
) -> None:
    """Move ``op``, already in the graph, to immediately after ``anchor``
    (:func:`insert_after`'s placement rule: an extern kernel goes before the
    anchor's outermost loop, or is refused). The redirect is sound because it
    succeeds only when the extern reads nothing the loop writes, and the anchor's
    output is among those, so before the loop is equivalent to after the anchor.
    The refusal is ``Unsupported`` (the graph needs data from inside the loop, a
    limit and not an API misuse)."""
    _move(operations, anchor, op, after=True)


def insert_at_start(node: LoopNode, op: ir.Operation) -> None:
    """Insert ``op`` as the first entry of ``node``'s body: it runs every trip,
    before the rest of the body. An extern kernel cannot run there: ``ValueError``."""
    _refuse_extern_in_body(op)
    node.body.insert(0, op)
    _set_chain(op, _chain_of(node))
    _fill_tiling(op)
    _drop_spent_records(op)
    _take_donor_tiling(op)


def insert_on_back_edge(node: LoopNode, op: ir.Operation) -> None:
    """Insert ``op`` at the end of ``node``'s body: the point every trip ends at.

    The end of the body is after every read of the old value, which is the
    property a carry copy needs: placed right after its update, the copy
    overwrote the value before its last reader in a prototype (relative error
    0.785). The position is the guarantee, so there is nothing to search for
    and nothing to check; a caller that wants an op NEAR an update, not at the
    end, wants :func:`insert_after` and owns that choice.

    An extern kernel cannot run in a body: ``ValueError``.
    """
    _refuse_extern_in_body(op)
    node.body.append(op)
    _set_chain(op, _chain_of(node))
    _fill_tiling(op)
    _drop_spent_records(op)
    _take_donor_tiling(op)


def _chain_of(node: LoopNode) -> tuple[LoopNode, ...]:
    """The nodes enclosing the body of ``node``, outermost first, ``node`` last.
    Read from a leaf of ``node`` that is already placed; ``(node,)`` if it has none."""
    for leaf in all_ops(node.body):
        chain = getattr(leaf, "_loop_chain", None)
        if chain and node in chain:
            return chain[: chain.index(node) + 1]
    return (node,)


def _group_path(op: ir.Operation) -> tuple[int, ...]:
    # A Spyre extern kernel runs once, outside every loop, so it is not a member of
    # one (``counted_loop_path``); an extern on another device is.
    return counted_loop_path(op)


def _refuse_before_loop(node: LoopNode, ops: list[ir.Operation]) -> None:
    """Raise ``Unsupported`` if an op of ``ops`` cannot run once, before ``node``:
    it reads a buffer a leaf of ``node`` writes (its output, or the storage it
    mutates), which before the loop would read a value the loop has not produced
    yet; or it writes a buffer the loop reads or writes (a mutation), which before
    the loop would change what the body reads, or be overwritten by it. An op's
    own output is not counted: no body op touches it before the op runs.

    The refusal comes from the graph's content, an extern kernel that needs data
    from inside the loop, which Spyre cannot run there. It is a limit of the
    hardware, not a misuse of the API, so it is ``Unsupported``; naming a body
    position for an extern kernel is a misuse and raises ``ValueError``."""
    if not ops:
        return
    rw = node.get_read_writes()
    written = {d.name for d in rw.writes}
    written |= {buf.get_name() for buf in node.get_outputs()}
    touched = written | {d.name for d in rw.reads}
    for op in ops:
        produced = {d.name for d in op.get_read_writes().reads} & written
        if produced:
            raise Unsupported(
                f"{type(op).__name__} {op.get_name()} in counted loop "
                f"{node.get_name()} reads {sorted(produced)}, which the loop "
                "writes, so it cannot be placed before the loop"
            )
        mutated = {d.name for d in op.get_read_writes().writes}
        get_mutation_names = getattr(op, "get_mutation_names", None)
        if callable(get_mutation_names):
            mutated |= set(get_mutation_names())
        mutated.discard(op.get_name())
        clobbered = mutated & touched
        if clobbered:
            raise Unsupported(
                f"{type(op).__name__} {op.get_name()} in counted loop "
                f"{node.get_name()} writes {sorted(clobbered)}, which the loop "
                "reads or writes, so it cannot be placed before the loop"
            )


def _place_before_loop(
    out: list[ir.Operation], node: LoopNode, ops: list[ir.Operation]
) -> None:
    """Append ``ops``, in order, to ``out`` ahead of ``node``: they run once, before
    the loop. Raises ``Unsupported`` as :func:`_refuse_before_loop` does."""
    _refuse_before_loop(node, ops)
    out.extend(ops)


def _carries_of(body: list[ir.Operation]) -> tuple[Any, ...]:
    """``_loop_carry_record``s on the ops directly in ``body``, deduplicated."""
    records: list[Any] = []
    for op in body:
        record = getattr(op, "_loop_carry_record", None)
        if record is not None and not any(r is record for r in records):
            records.append(record)
    return tuple(records)


def _wrap(
    ops: list[ir.Operation],
    depth: int,
    prefix: tuple[int, ...],
    inductions: Mapping[int, sympy.Symbol],
    counter: list[int],
    only: frozenset[int] | None = None,
) -> list[ir.Operation]:
    """Wrap runs of ``ops`` sharing a ``loop_group_id`` prefix of length
    ``depth + 1`` (and extending ``prefix``) into ``LoopNode``s, recursively.

    A node's body is the span from its first member to its last member.  An
    op that sits between two members but is not one (no ``loop_member``, an
    op of another loop) is kept in that span, where it is.  Inside the node it
    is an ordinary body entry; it is wrapped further only if its own path
    extends the node's.

    An op with a ``loop_member`` that sits just before the first member or after
    the last is in no span (``_group_path`` gives ``()`` for it, or it is outside
    the run), so it stays where it is.

    The exception is an op that :func:`runs_once_outside_loops` (an extern
    kernel that does work): it is taken out of the span and placed immediately
    before the OUTERMOST node, the ops moved out of one loop in their program
    order (:func:`_place_before_loop`, which refuses one that reads a buffer the
    loop writes).  A depth-0 span holds its nested loops' ops too, so only the
    depth-0 call filters; a deeper call never sees such an op.
    :func:`expand` does not restore a moved op's original position: the moved
    order is the program.
    """
    out: list[ir.Operation] = []
    i = 0
    while i < len(ops):
        path = _group_path(ops[i])
        if (
            len(path) <= depth
            or path[:depth] != prefix
            or (only is not None and depth == 0 and path[0] not in only)
        ):
            out.append(ops[i])
            i += 1
            continue
        key = path[: depth + 1]
        last = max(
            k for k in range(i, len(ops)) if _group_path(ops[k])[: depth + 1] == key
        )
        span = ops[i : last + 1]
        if depth == 0:
            # The depth-0 span holds the nested loops' ops too, so this takes out
            # every runs-once op; a deeper call never sees one.
            run = [op for op in span if not runs_once_outside_loops(op)]
            hoisted = [op for op in span if runs_once_outside_loops(op)]
        else:
            run, hoisted = span, []
        group_idx = key[-1]
        node = LoopNode(
            f"loopnode{counter[0]}",
            (),
            group_id=group_idx,
            induction=inductions.get(group_idx),
            trip_count=ops[i].loop_member.loop_count[depth],  # type: ignore[attr-defined]
        )
        counter[0] += 1
        node.body = _wrap(run, depth + 1, key, inductions, counter, only)
        node.carries = _carries_of(node.body)
        if depth == 0:
            _place_before_loop(out, node, hoisted)
        out.append(node)
        i = last + 1
    return out


_PENDING_ATTR = "pending_loop_inductions"


def request_loop_nodes(graph: Any, inductions: Mapping[int, sympy.Symbol]) -> None:
    """Ask for the loops whose group index is in ``inductions`` to become nodes.

    A lowering that builds a loop in the middle of the pass pipeline records it
    here instead of wrapping it: the pass that called it may still be iterating
    ``graph.operations`` (a flat view, or the real list), and a node wrapped under
    it would change what the rest of the pass sees. The pass loop calls
    :func:`build_pending_loop_nodes` once the pass has returned.
    """
    if inductions:
        pending = getattr(graph, _PENDING_ATTR, None) or {}
        pending.update(inductions)
        setattr(graph, _PENDING_ATTR, pending)


def build_pending_loop_nodes(graph: Any) -> None:
    """Wrap the loops :func:`request_loop_nodes` named, leaving every other op
    (existing nodes, flat loops no lowering has converted yet) where it is.

    Called with the real list, after the pass that built the loops has returned.
    Node names continue after the nodes already present.
    """
    pending = getattr(graph, _PENDING_ATTR, None)
    if not pending:
        return
    setattr(graph, _PENDING_ATTR, None)
    operations = _pipeline_list(graph.operations)
    existing = sum(1 for _ in _nodes_in(operations))
    with building_loop():
        operations[:] = _wrap(
            list(operations), 0, (), pending, [existing], frozenset(pending)
        )
        _record_node_facts(operations)
    _mark_loop_free(graph.operations, False)


def _nodes_in(operations: Iterable[ir.Operation]) -> Iterator["LoopNode"]:
    for op in operations:
        if isinstance(op, LoopNode):
            yield op
            yield from _nodes_in(op.body)


def _record_node_facts(operations: list[ir.Operation]) -> None:
    """Fill every node's per-member tiling and every leaf's node chain, after the
    nodes were built from the ops' ``loop_member``, then drop that record from the
    ops the nodes hold and from the extern kernels of those loops left outside them
    (:func:`_spend_extern_records`)."""
    for entry in operations:
        _set_chain(entry, ())
        _fill_tiling(entry)
    # Only the nodes this build made: a node an earlier build recorded has already
    # lost its leaves' records, so reading them again would find none and turn its
    # ``strict_loop_vars`` off.
    new = [n for n in _nodes_in(operations) if not n.facts_recorded]
    for node in new:
        node.facts_recorded = True
        flags = {
            bool(leaf.loop_member.strict_loop_vars)
            for leaf in all_ops(node.body)
            if getattr(leaf, "loop_member", None) is not None
        }
        if len(flags) > 1:
            # strict_loop_vars is a property of the loop, not of an op: the
            # loop-tiling lowering makes whole loops and refuses an op that is
            # already in one. A node that mixes the two would read a for_each_tile
            # op's "lists no loop variable" as a compiler bug.
            raise RuntimeError(
                f"{node.get_name()} holds ops of the loop-tiling lowering and of "
                "another lowering"
            )
        node.strict_loop_vars = flags == {True}
    # The nodes own the facts now: the lowering's record is spent. Removing it
    # means nothing after the build can read it by accident. After every node's
    # flag is set, so an outer node does not delete what an inner node still reads.
    for node in new:
        for leaf in all_ops(node.body):
            if hasattr(leaf, "loop_member"):
                del leaf.loop_member  # type: ignore[attr-defined]
    # Outermost nodes only: a path's first entry names an outermost loop, and a
    # nested loop's group index can repeat an outer one's.
    fresh = {id(n) for n in new}
    _spend_extern_records(
        operations,
        {
            op.group_id
            for op in operations
            if isinstance(op, LoopNode) and id(op) in fresh
        },
    )


def _spend_extern_records(operations: list[ir.Operation], built: set[Any]) -> None:
    """Drop ``loop_member`` from each top-level op that :func:`runs_once_outside_loops`
    and whose record names an outermost loop in ``built``. Such an op runs once,
    outside the loop, so the nodes own the facts and its record is spent: whether
    ``_wrap`` moved it out of the span or it sat before the first member or after
    the last, where no span reaches it (#7044). An extern of a loop this build did
    not wrap (``build_pending_loop_nodes``) keeps its record for that loop's build.
    """
    for op in operations:
        if isinstance(op, LoopNode) or not runs_once_outside_loops(op):
            continue
        path = counted_loop_path(op, include_extern=True)
        if path and path[0] in built:
            del op.loop_member  # type: ignore[attr-defined]


def collapse(
    graph: Any, *, inductions: Mapping[int, sympy.Symbol] | None = None
) -> None:
    """Wrap each counted loop's ops in ``graph.operations`` into ``LoopNode``s.

    ``inductions`` maps a level's group index (an entry of ``loop_group_id``)
    to its loop variable; a level missing from it gets ``induction=None``.
    The list is rewritten in place, so its identity is kept.
    """
    operations = _pipeline_list(graph.operations)
    if not any(_group_path(op) for op in operations):
        return
    with building_loop():
        operations[:] = _wrap(list(operations), 0, (), inductions or {}, [0], None)
        _record_node_facts(operations)
    _mark_loop_free(graph.operations, False)


def expand(graph: Any) -> None:
    """Flatten every ``LoopNode`` in ``graph.operations`` back to its leaf ops,
    in program order, in place.  The inverse of :func:`collapse`, except that an
    extern kernel :func:`collapse` moved before its loop stays there."""
    operations = _pipeline_list(graph.operations)
    if has_loop_nodes(operations):
        with building_loop():
            operations[:] = list(all_ops(operations))
            # The ops keep their ``_loop_chain``: the nodes still exist (the
            # scheduler patch calls this after it built its nodes, and each
            # LoopNode keeps its body), so the chain and the node's tiling stay
            # true for kernel codegen.
    _mark_loop_free(graph.operations, True)
