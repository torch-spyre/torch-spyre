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

"""``LoopProgram``: where an op runs, how often, and which loops it shares.

Three relations are kept apart:

* *placement*: the ``LoopNode`` bodies an op sits in (the tree);
* *execution*: how the op actually runs. An op placed in a body runs every trip of
  each node it sits in. That includes a non-member LX clone in a body and an
  allocation (a zero-element buffer, ``is_no_op()``): an allocation computes
  nothing and the loop's kernel is emitted with its buffers already reserved, so
  modelling it as happening every trip, where it is placed, changes no answer about
  when its buffer holds a value. Node build keeps every Spyre extern kernel out of
  loop bodies (``loop_facts.runs_once_outside_loops``), so for an op in a node,
  execution equals placement; a Spyre extern kernel found in a body raises
  ``RuntimeError``, since a pass bypassed the ``loop_node`` helpers;
* *membership*: whether a node holds a tiling entry for the op (what it tiles, how
  its accesses advance). This stays ``loop_facts``'s domain (``enclosing_loops``,
  ``counted_loop_path``) and is not what these queries answer.

Every query here is about execution. The program is the leaf ops in program order,
numbered from 0: an op's *slot*. ``__init__`` walks the tree once for the loop
structure; the buffer index is built on the first buffer query, from the ops'
accesses at that moment. Nothing is stored on the IR ops.

A program describes one state of the graph. Build it once per graph state, per
pass, and ask it everything; after any edit (a list edit or an ``inner_fn``
rewrite) build a new one. Building one per query inside a loop over candidates
turns a linear walk into a quadratic one.

``check_current(graph, where=...)`` fails loudly when a program is used after its
graph's op list or loop structure changed: it compares the leaf ops and their loops
the program was built from with a fresh program's walk of the graph now. It runs
only while the loop checks are on (``loop_checker.checking_enabled``) and is a
no-op, with no walk, otherwise.

Buffer queries: ``accessed_buffers()`` lists the buffers some op names, then
``uses``, ``runtime_reads`` and ``live_interval`` answer per buffer.

Built from the graph, a program knows the graph's inputs. Built from
``graph.operations`` or a list, it answers the loop queries, but a buffer query
raises ``ValueError`` unless ``input_names`` was given: an input written inside a
loop is born outside it, which the program could not know otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Iterable
from typing import Any

import sympy
from torch._inductor.dependencies import MemoryDep, ReadWrites
from torch._inductor.ir import MutationLayoutSHOULDREMOVE, Operation

from .loop_facts import (
    in_built_node,
    is_looped,
    loop_depth,
    pending_levels,
    runs_once_outside_loops,
    strict_loop_vars,
)
from .loop_node import LoopNode, OpsView, top_level
from .pass_utils import op_read_writes, trip_count_estimate


def _advancing_level(op: Operation, dep: MemoryDep) -> int | None:
    """Index into the op's loops of the outermost one whose variable the write
    ``dep`` uses, or ``None`` when the write does not move with any loop.

    Liveness only needs to know whether the write depends on a level's variable,
    not its affine step, so this never raises: a non-affine use is still a per-trip
    dependence. The variables are the ``dim_hints`` entries that carry a
    ``loop_var_range``, outermost first, paired with the op's ``loop_depth`` levels
    as in ``loop_facts._index_advance``. When their count differs from the depth the
    pairing of variable to level is unknown, and so is a strict op that lists none
    (a compiler bug that codegen reports with its own message): both widen to the
    outermost loop, the safe direction. A non-strict op with no variable has none in
    its index and does not widen.
    """
    if not is_looped(op):
        return None
    depth = loop_depth(op)
    variables = [
        h.loop_var
        for h in getattr(op, "dim_hints", None) or ()
        if h.loop_var is not None and h.loop_var_range is not None
    ]
    if not variables:
        return 0 if strict_loop_vars(op) else None
    if len(variables) != depth:
        return 0
    used = dep.index.free_symbols
    return next((i for i, v in enumerate(variables) if v in used), None)


def _mutated_storages(op: Operation) -> list[str]:
    """Names of the storage an in-place write by ``op`` lands in, nearest first: the
    ``MutationLayoutSHOULDREMOVE`` target (``get_buffer`` unwraps views and boxes),
    then that buffer's own target while it is itself an in-place write. Empty for
    an op that writes its own buffer. Read from the ops' layouts on every call."""
    names: list[str] = []
    layout = getattr(op, "layout", None)
    while isinstance(layout, MutationLayoutSHOULDREMOVE):
        buf = layout.get_buffer()
        name = buf.get_name()
        if name == op.get_name() or name in names:
            break  # a cycle is malformed; stop rather than loop
        names.append(name)
        layout = getattr(buf, "layout", None)
    return names


@dataclass(eq=False, frozen=True)
class Loop:
    """One loop of a program. A handle: compare by identity.

    ``node`` is ``None`` for a pending loop (lowered, not built into a node yet),
    which is identified by ``path``, its group path. ``path`` identifies pending
    loops only; a built loop is identified by ``node`` and its ``path`` is ``()``.
    """

    node: LoopNode | None
    path: tuple[int, ...]
    trip_count: Any


class _Leaf:
    """What the walk records per leaf; later queries add fields here."""

    __slots__ = ("op", "slot", "placement", "loops")

    def __init__(self, op, slot, placement, loops):
        self.op = op
        self.slot = slot
        self.placement = placement  # enclosing node loops, outermost first
        self.loops = loops  # execution loops, outermost first


class _BufferIndex:
    """Per-buffer accesses, built once from the program on the first buffer query."""

    __slots__ = ("uses", "accessed", "readers", "intervals")

    def __init__(self) -> None:
        self.uses: dict[str, list[int]] = {}  # buffer -> sorted distinct slots
        self.accessed: list[str] = []  # buffers some op names, first access first
        self.readers: dict[str, list[Operation]] = {}  # each reading op once
        self.intervals: dict[str, tuple[int, int] | None] = {}


class LoopProgram:
    """The loop structure of a graph's operations, answered per op.

    A program describes one state of the graph; ``check_current`` raises
    ``RuntimeError`` when it is used after the graph's ops or the loops they run in
    changed (only while the loop checks are on)."""

    def __init__(
        self,
        source,
        *,
        input_names: Iterable[str] | None = None,
        accesses: Callable[[Operation], ReadWrites] | None = None,
        exempt_from_depth_check: Callable[[Operation], bool] | None = None,
    ) -> None:
        """``source`` is a graph, ``graph.operations`` or a list of ops/nodes.

        A graph supplies its own input names. For any other source, a buffer query
        needs ``input_names`` (``()`` when the ops touch no graph input) and raises
        ``ValueError`` without it. Giving both a graph and ``input_names`` raises
        ``ValueError``.

        The last two are for an adapter that answers over another IR level (see
        ``scheduled_queries``). ``accesses`` gives an op's reads and writes in place
        of ``op_read_writes``, so accesses that level records (a scheduler's fake
        dependencies) go through the same rules. An op for which
        ``exempt_from_depth_check`` is true skips the check that its ``loop_depth``
        is the number of loops it runs in, and its writes are not judged as
        advancing: it must be one that writes no data (an allocation-only op the
        schedule placed outside its loops)."""
        self._accesses = accesses or op_read_writes
        self._exempt = exempt_from_depth_check or (lambda op: False)
        graph_inputs = getattr(source, "graph_input_names", None)
        if graph_inputs is not None and input_names is not None:
            raise ValueError(
                "input_names: the graph already has graph_input_names; pass one"
            )
        self._input_names: tuple[str, ...] | None = (
            tuple(graph_inputs)
            if graph_inputs is not None
            else None
            if input_names is None
            else tuple(input_names)
        )
        self._index: _BufferIndex | None = None
        if hasattr(source, "operations"):
            source = top_level(source.operations)
        elif isinstance(source, OpsView):
            source = top_level(source)
        self._leaves: list[_Leaf] = []
        self._by_id: dict[int, _Leaf] = {}
        self._node_loops: dict[int, Loop] = {}
        self._pending: dict[tuple[int, ...], Loop] = {}
        self._span: dict[int, list[int]] = {}  # id(loop) -> [first, last]
        self._walk(list(source), ())
        self._built_from = self._fingerprint()

    def _fingerprint(self) -> tuple:
        """Per leaf, the op's identity and its loops' (a node's identity, or a
        pending loop's group path)."""
        return tuple(
            (
                id(leaf.op),
                tuple(
                    id(lp.node) if lp.node is not None else lp.path for lp in leaf.loops
                ),
            )
            for leaf in self._leaves
        )

    def check_current(self, source, *, where: str) -> None:
        """Raise ``RuntimeError`` if ``source`` no longer has the leaf ops (in order)
        and loop structure this program was built from. ``source`` is what
        ``__init__`` takes. ``where`` names the caller. A no-op, with no walk,
        unless the loop checks are on.

        A fresh ``LoopProgram`` walks the source, so both sides come from the same
        walk. An op inserted, removed, reordered or reconstructed is caught, and so
        is a change of loop structure (an op wrapped in a new node, or moved into or
        out of a body); a change made in place to the same op object or node is not,
        including a trip count changed in place. Adding or removing an empty
        ``LoopNode`` is not caught either; that is harmless, since an empty node has
        no ops and no span. A source the fresh walk cannot walk at all raises the
        same error, with the walk's exception chained."""
        # Imported here, not at the top, so a patch of
        # ``loop_checker.checking_enabled`` takes effect (no import cycle exists).
        from .loop_checker import checking_enabled

        if not checking_enabled():
            return
        stale = (
            f"{where}: this LoopProgram is stale: the graph was edited after the "
            "program was built (ops inserted, removed, reordered or re-nested); "
            "build a new LoopProgram after an edit"
        )
        try:
            now = LoopProgram(source)._built_from
        except Exception as e:
            raise RuntimeError(
                f"{where}: this LoopProgram is stale, or the graph can no longer be "
                f"walked: {type(e).__name__}: {e}"
            ) from e
        if now != self._built_from:
            raise RuntimeError(stale)

    def _record(self, loop: Loop, slot: int) -> None:
        s = self._span.get(id(loop))
        if s is None:
            self._span[id(loop)] = [slot, slot]
        else:
            s[1] = slot

    def _walk(self, entries, stack: tuple[Loop, ...]) -> None:
        for op in entries:
            if isinstance(op, LoopNode):
                loop = Loop(op, (), op.trip_count)
                self._node_loops[id(op)] = loop
                self._walk(op.body, stack + (loop,))
                continue
            if stack and runs_once_outside_loops(op):
                inner = stack[-1].node
                assert inner is not None  # a body's loops are all nodes
                raise RuntimeError(
                    f"extern kernel {op.get_name()} in the body of "
                    f"{inner.get_name()}: node build keeps Spyre extern "
                    "kernels out of loop bodies, so a pass bypassed the loop_node "
                    "helpers"
                )
            slot = len(self._leaves)
            for loop in stack:
                self._record(loop, slot)
            if stack:
                # Rule 6 of the loop checker keeps loop_member off every op in
                # pipeline-built nodes, so an op in a built body has no pending
                # levels of its own.
                loops = stack
            elif (
                not in_built_node(op)
                and not runs_once_outside_loops(op)  # node build hoists it out
                and (levels := pending_levels(op))
            ):
                made = []
                for level in levels:
                    path = tuple(level.group_path)
                    pending = self._pending.get(path)
                    if pending is None:
                        pending = Loop(None, path, level.trip_count)
                        self._pending[path] = pending
                    self._record(pending, slot)
                    made.append(pending)
                loops = tuple(made)
            else:
                loops = ()
            leaf = _Leaf(op, slot, stack, loops)
            self._leaves.append(leaf)
            self._by_id[id(op)] = leaf

    def _leaf(self, op: Operation) -> _Leaf:
        leaf = self._by_id.get(id(op))
        if leaf is None:
            raise KeyError(op.get_name())
        return leaf

    def ops(self) -> list[Operation]:
        return [leaf.op for leaf in self._leaves]

    def slot(self, op: Operation) -> int:
        return self._leaf(op).slot

    def loops_of(self, op: Operation) -> tuple[Loop, ...]:
        """The loops ``op`` executes in, outermost first."""
        return self._leaf(op).loops

    def placement(self, op: Operation) -> tuple[Loop, ...]:
        """The node loops whose bodies hold ``op``, outermost first. It differs from
        ``loops_of`` only for an op of a loop no node holds yet (pending)."""
        return self._leaf(op).placement

    def outermost(self, op: Operation) -> Loop | None:
        loops = self._leaf(op).loops
        return loops[0] if loops else None

    def span(self, loop: Loop | LoopNode) -> tuple[int, int] | None:
        """Inclusive slots the loop covers; ``None`` for an empty node. A
        ``LoopNode`` is looked up with ``loop_for``; a ``Loop`` from another
        program raises ``KeyError``."""
        if isinstance(loop, LoopNode):
            loop = self.loop_for(loop)
        elif not (
            self._node_loops.get(id(loop.node)) is loop
            or self._pending.get(loop.path) is loop
        ):
            raise KeyError(f"loop {loop.path or loop.node} is not from this program")
        s = self._span.get(id(loop))
        return (s[0], s[1]) if s else None

    def executions(self, op: Operation) -> sympy.Expr:
        loops = self._leaf(op).loops
        if not loops:
            return sympy.Integer(1)
        return sympy.Mul(*(loop.trip_count for loop in loops))

    def executions_estimate(self, op: Operation) -> int:
        n = 1
        for loop in self._leaf(op).loops:
            n *= trip_count_estimate(loop.trip_count)
        return n

    def shared_loops(self, a: Operation, b: Operation) -> tuple[Loop, ...]:
        shared = []
        for x, y in zip(self.loops_of(a), self.loops_of(b)):
            if x is not y:
                break
            shared.append(x)
        return tuple(shared)

    def same_iteration(self, a: Operation, b: Operation) -> bool:
        return self.loops_of(a) == self.loops_of(b)

    def loop_for(self, node: LoopNode) -> Loop:
        loop = self._node_loops.get(id(node))
        if loop is None:
            raise KeyError(node.get_name())
        return loop

    # Buffer queries. The index is built lazily on the first one. The index
    # belongs to this program; after an edit, build a new program. While the loop
    # checks are on, ``check_current`` detects a change to the op list (an op's
    # identity or order) or to the loop structure (the loops each op runs in). A
    # rewrite that reconstructs an op (as ``redirect_computed_buffer_reads`` does)
    # gives a new op and is caught; a change made in place to the same op object
    # (its ``inner_fn`` or accesses) is not.

    def input_names(self) -> tuple[str, ...]:
        return self._known_inputs()

    def _known_inputs(self) -> tuple[str, ...]:
        if self._input_names is None:
            raise ValueError(
                "a buffer query needs the graph's input names: build the program "
                "from the graph, or pass input_names= (() when there are none)"
            )
        return self._input_names

    def _buffers(self) -> _BufferIndex:
        if self._index is not None:
            return self._index
        inputs = self._known_inputs()
        index = _BufferIndex()
        first: dict[str, tuple[int, Operation, bool]] = {}  # slot, op, is a write
        slots: dict[str, set[int]] = {}
        advancing: dict[str, list[Loop]] = {}
        for leaf in self._leaves:
            op = leaf.op
            slot = leaf.slot
            rw = self._accesses(op)
            written = {d.name for d in rw.writes}
            read = {d.name for d in rw.reads}
            # Reads then writes, in the op's own order (an OrderedSet), so the
            # buffers' first-access order does not depend on PYTHONHASHSEED.
            for name in dict.fromkeys(d.name for d in (*rw.reads, *rw.writes)):
                slots.setdefault(name, set()).add(slot)
                # The earliest leaf makes the buffer (the first one on a tie); one
                # op that reads and writes it counts as a write.
                cur = first.get(name)
                if cur is None or slot < cur[0]:
                    first[name] = (slot, op, name in written)
            exempt = self._exempt(op)
            if is_looped(op) and not runs_once_outside_loops(op) and not exempt:
                depth = loop_depth(op)
                if depth != len(leaf.loops):
                    # The write's loop variables are paired with the op's levels;
                    # with the levels not the loops it runs in, a variable could
                    # name the wrong loop.
                    raise RuntimeError(
                        f"{op.get_name()}: {depth} loop level(s) recorded "
                        f"(loop_depth) but it runs in {len(leaf.loops)} loop(s): "
                        "its membership and its placement disagree"
                    )
            if leaf.loops and not exempt:
                # A write that moves to the next tile each trip leaves the earlier
                # tiles to survive the rest of the loop: the buffer is live over the
                # outermost loop whose variable the write index uses. Every
                # MemoryDep write is judged.
                for dep in rw.writes:
                    if not isinstance(dep, MemoryDep):
                        continue
                    k = _advancing_level(op, dep)
                    if k is None:
                        continue
                    names = [dep.name]
                    if dep.name == op.get_name():
                        # An in-place write: each trip's tile lands in the storage
                        # the alias mutates, so that storage is live over the loop.
                        names += _mutated_storages(op)
                    for name in names:
                        advancing.setdefault(name, []).append(leaf.loops[k])
            for name in read:
                index.readers.setdefault(name, []).append(op)
        index.accessed = list(slots)
        for name in inputs:
            slots.setdefault(name, set())
        index.uses = {name: sorted(ts) for name, ts in slots.items()}
        # A carry crosses the back edge of its own loop: the node whose body holds
        # its update directly. A node also lists a carry when only the storage's
        # initial value is made directly in its body (an outer node around an inner
        # loop's accumulator, reset every outer trip); that value does not survive
        # the outer back edge, so such a node does not widen. With no update op to
        # find, every node that lists the carry widens (the safe direction).
        by_name = {leaf.op.get_name(): leaf for leaf in self._leaves}
        carried: dict[str, list[Loop]] = {}
        for loop in self._node_loops.values():
            assert loop.node is not None
            for carry in loop.node.carries:
                update = by_name.get(carry.update_name)
                target = (
                    update.placement[-1]
                    if update is not None and update.placement
                    else loop
                )
                if not any(target is c for c in carried.get(carry.storage_name, ())):
                    carried.setdefault(carry.storage_name, []).append(target)
        for name, ts in index.uses.items():
            if not ts:
                index.intervals[name] = None
                continue
            lo, hi = ts[0], ts[-1]
            _, writer, wrote = first[name]
            # A graph input is born outside every loop, whoever writes it later.
            born_in = wrote and name not in inputs
            birth = self._leaf(writer).loops if born_in else ()
            widen = list(carried.get(name, ())) + advancing.get(name, [])
            for op in index.readers.get(name, ()):
                for loop in self._leaf(op).loops:
                    if not any(loop is b for b in birth):
                        widen.append(loop)
                        break  # outermost loop that holds the read, not the birth
            for loop in widen:
                span = self.span(loop)
                if span is not None:
                    lo, hi = min(lo, span[0]), max(hi, span[1])
            index.intervals[name] = (lo, hi)
        # A storage that only an in-place write reaches (no op names it, as for an
        # intermediate alias in a chain or an otherwise unused input) is live over
        # the loops that write it.
        for name, loops in advancing.items():
            if index.uses.get(name):
                continue
            spans = [s for s in map(self.span, loops) if s is not None]
            if spans:
                lo = min(s[0] for s in spans)
                index.intervals[name] = (lo, max(s[1] for s in spans))
        self._index = index
        return index

    def accessed_buffers(self) -> list[str]:
        """Names of the buffers some op reads or writes, in order of first access.

        A graph input no op names is not listed (``uses`` answers ``[]`` for it);
        ``input_names`` lists the inputs."""
        return list(self._buffers().accessed)

    def uses(self, buffer: str) -> list[int]:
        """Sorted distinct slots of the ops that read or write ``buffer``."""
        return list(self._buffers().uses.get(buffer, ()))

    def runtime_reads(self, buffer: str) -> int:
        """Sum of ``executions_estimate`` over the ops that read ``buffer``."""
        return sum(
            self.executions_estimate(op)
            for op in self._buffers().readers.get(buffer, ())
        )

    def live_interval(self, buffer: str) -> tuple[int, int] | None:
        """Inclusive slots ``buffer`` is live over; ``None`` when it is unused.

        The uses' range, widened for a read to the span of the outermost loop that
        holds the read but not the buffer's birth (a value read again every trip
        must survive the back edge), for a carry to the span of its own loop, the
        node whose body holds its update directly (the back edge it crosses), and for
        a write that advances to the span of the outermost loop whose variable the
        write index uses (each trip writes the next tile; the earlier tiles must
        survive the rest of the loop). A write that overwrites the whole buffer
        every trip does not widen. Every ``MemoryDep`` write of an op is judged; one
        whose variables cannot be paired with its loops widens to the outermost
        loop. An op whose ``loop_depth`` is not the number of loops it runs in
        raises ``RuntimeError`` when the index is built. An op for which the
        program's ``exempt_from_depth_check`` is true is the exception to both: it
        skips the depth check and its writes are not judged.

        The interval is per buffer name, with one exception. An in-place write
        (``MutationLayoutSHOULDREMOVE``) is named for its own op, but its tiles land
        in the storage it mutates: when such a write advances (a ``MemoryDep``
        write that is the op's own name), the same loop span widens the
        alias and every buffer down its target chain, so the storage is live over
        the loop. A storage no op names is then live over that span alone. The
        widening only adds span and never adds uses. Nothing else merges an alias
        with its storage: a read or a non-advancing write through an alias touches
        only the alias name, and merging those is the caller's job."""
        return self._buffers().intervals.get(buffer)
