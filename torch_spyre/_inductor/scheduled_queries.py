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


"""Loop and lifetime questions over scheduled nodes, after fusion.

``LoopProgram`` (``loop_queries``) answers these questions before scheduling.
A pass that runs on fused scheduler nodes, such as HBM-pool planning, asks
``ScheduledProgram``, which answers from the same engine: it rebuilds the
scheduled structure as the input ``LoopProgram`` walks and translates names at
its boundary, so the lifetime rules (widening for a value born outside a loop,
carries, advancing writes) are written once.

``ScheduledProgram(nodes)`` describes one list of scheduler nodes (a bundle's
direct children, or ``[loop]`` for a bare loop bundle) in one schedule state.

- A ``FusedSchedulerNode`` that is not a loop is flattened.
- A ``CountedLoopSchedulerNode`` becomes a fresh ``LoopNode`` over its own
  scheduled children, in schedule order, with the trip count, induction, carries
  and count source of the IR loop it holds. The IR ``LoopNode`` itself is not
  walked: the schedule can place a body op elsewhere.
- Any other node contributes its IR op.

Execution model: inside one kernel, ops run one after another and so do a loop's
trips (trip ``i`` ends before trip ``i + 1`` begins). A slot reused after a live
interval ends, by a body op or across the back edge, is therefore safe.

The adapter adds three rules the engine does not have:

1. Every read the loop node records (its trip-count buffer's ``StarDep``, its
   other fake dependencies, and the children's reads from outside the loop) is
   a read by its first leaf, inside the loop, so a value born outside lives over
   the whole loop. A child's own reads are also kept at its slot (rule 3). A
   read of a body temporary (a name the loop's leaves write before any of them
   reads it) is left out: the value never leaves the trip.
2. An allocation-only op (``fusion._is_hoistable_node``) is exempt from the
   engine's loop-depth check: the scheduler hoists such an op out of its loop
   to the top level, where its chain still records the loop. It never happens
   inside a pool bundle (nops are bundles of their own), but a program over the
   whole schedule meets it (test_scheduled_queries_parity).
3. Every read the scheduler records for a leaf (fake and weak dependencies
   included) is fed into the engine as an access of that leaf, in IR names.

``input_names`` is the graph's inputs alone. A value made by an earlier bundle
needs no rule: no op in ``nodes`` writes it, so the engine already finds it born
outside every loop.

Names: the engine works in IR names. A scheduler name differs from them only by
mutation renames (``snode.mutation_renames``, IR name -> scheduler name). Every
name in a rename class (the names an in-place write chain joins) answers with
the union over the class, so either spelling gets a safe answer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from torch._inductor.dependencies import ReadWrites, StarDep
from torch._inductor.ir import Operation
from torch._inductor.scheduler import BaseSchedulerNode, FusedSchedulerNode
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from .fusion import _is_hoistable_node
from .ir import FixedTiledLayout
from .loop_node import LoopNode
from .loop_queries import _mutated_storages, LoopProgram
from .pass_utils import op_read_writes
from .scheduler import CountedLoopSchedulerNode


def _graph_alloc_id(name: str) -> int | None:
    """``id(layout.allocation)`` of graph buffer ``name``: names that share it
    are one storage. ``None`` for a name with no ``FixedTiledLayout``."""
    buf = V.graph.get_buffer(name)
    if buf is None:
        return None
    layout = buf.maybe_get_layout()
    if not isinstance(layout, FixedTiledLayout):
        return None
    return id(layout.allocation)


class _Names:
    """Union-find over names an in-place write chain joins."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, name: str) -> str:
        parent = self._parent.setdefault(name, name)
        if parent != name:
            parent = self._parent[name] = self.find(parent)
        return parent

    def join(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra

    def classes(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for name in list(self._parent):
            out.setdefault(self.find(name), []).append(name)
        return out


class ScheduledProgram:
    """The loop structure and lifetimes of a list of scheduler nodes.

    Answers are keyed by scheduler node and scheduler buffer name; intervals are
    inclusive slots, as ``LoopProgram``'s. A program describes one schedule
    state: build a new one after the nodes change."""

    def __init__(
        self,
        nodes: Sequence[BaseSchedulerNode],
        *,
        graph_inputs: Iterable[str] | None = None,
        alloc_id_of: Callable[[str], int | None] | None = None,
    ) -> None:
        """``graph_inputs`` defaults to ``V.graph.graph_input_names``.
        ``alloc_id_of`` gives the storage identity of a name (names that share
        one are aliases); it defaults to ``id(layout.allocation)`` of the graph
        buffer."""
        if graph_inputs is None:
            graph_inputs = V.graph.graph_input_names
        self._alloc_id_of = alloc_id_of or _graph_alloc_id
        self._nodes = list(nodes)
        self._leaves: list[BaseSchedulerNode] = []  # slot order
        self._steps: list[int] = []  # slot -> index into nodes
        self._snode_of: dict[int, BaseSchedulerNode] = {}  # id(op) -> leaf
        self._loop_of: dict[int, CountedLoopSchedulerNode] = {}  # id(shell) -> loop
        self._extra: dict[int, list[str]] = {}  # id(op) -> scheduler-only reads
        self._names = _Names()
        tree: list[Any] = []
        for step, snode in enumerate(self._nodes):
            tree.extend(self._entries(snode, step))
        self._program = LoopProgram(
            tree,
            input_names=tuple(graph_inputs),
            accesses=self._accesses,
            exempt_from_depth_check=self._exempt,
        )
        ops = self._program.ops()
        assert [id(op) for op in ops] == [id(s.node) for s in self._leaves], (
            "ScheduledProgram: the program's leaves are not the schedule's"
        )
        self._classes = self._names.classes()
        self._storage: dict[int, list[str]] | None = None

    # -- construction ---------------------------------------------------------

    def _entries(self, snode: BaseSchedulerNode, step: int) -> list[Any]:
        if isinstance(snode, CountedLoopSchedulerNode):
            first = len(self._leaves)
            body: list[Any] = []
            for child in snode.snodes:
                body.extend(self._entries(child, step))
            shell = self._shell(snode, body)
            self._loop_of[id(shell)] = snode
            if len(self._leaves) > first:
                # Rule 1: the loop node's own reads are its first leaf's.
                inside = self._leaves[first:]
                self._add_reads(
                    self._leaves[first],
                    snode,
                    renames_of=inside,
                    skip=self._made_each_trip(inside),
                )
            return [shell]
        if isinstance(snode, FusedSchedulerNode):
            out: list[Any] = []
            for child in snode.get_nodes():
                out.extend(self._entries(child, step))
            return out
        op = snode.node
        if op is None:
            raise RuntimeError(
                f"ScheduledProgram: scheduler node {snode.get_name()} has no IR op"
            )
        self._leaves.append(snode)
        self._steps.append(step)
        self._snode_of[id(op)] = snode
        for ir_name, sched_name in snode.mutation_renames.items():
            self._names.join(ir_name, sched_name)
        for target in _mutated_storages(op):
            self._names.join(target, op.get_name())
        self._add_reads(snode, snode)
        return [op]

    def _shell(self, loop: CountedLoopSchedulerNode, body: list[Any]) -> LoopNode:
        ir_loop = getattr(loop, "loop_node", None)
        if ir_loop is None:
            return LoopNode(
                f"scheduled_loop_{id(loop)}",
                body,
                induction=None,
                trip_count=loop.loop_count,
            )
        shell = LoopNode(
            ir_loop.get_name(),
            body,
            induction=ir_loop.induction,
            trip_count=ir_loop.trip_count,
            carries=ir_loop.carries,
            group_id=ir_loop.group_id,
        )
        shell.count_source = ir_loop.count_source
        shell.strict_loop_vars = ir_loop.strict_loop_vars
        return shell

    def _add_reads(
        self,
        leaf: BaseSchedulerNode,
        owner: BaseSchedulerNode,
        *,
        renames_of: Sequence[BaseSchedulerNode] = (),
        skip: Iterable[str] = (),
    ) -> None:
        """Rule 3: ``owner``'s scheduler reads, in IR names, as reads of
        ``leaf``'s op. A renamed read maps back through ``leaf``'s renames,
        ``owner``'s and those of ``renames_of`` (a loop's leaves). IR names in
        ``skip`` are left out."""
        back: dict[str, list[str]] = {}
        for node in (leaf, owner, *renames_of):
            for ir_name, sched_name in node.mutation_renames.items():
                back.setdefault(sched_name, []).append(ir_name)
        skipped = set(skip)
        extra = self._extra.setdefault(id(leaf.node), [])
        for dep in owner.read_writes.reads:
            extra.extend(n for n in back.get(dep.name, [dep.name]) if n not in skipped)

    def _made_each_trip(self, inside: Sequence[BaseSchedulerNode]) -> set[str]:
        """IR names a loop's leaves write before any of them reads (an op that
        reads and writes a name reads it first): a body temporary, made afresh
        every trip. A loop node can still record a read of one, when the read's
        dep differs from the write's (``ReadWrites.merge_list`` removes only an
        equal dep), and rule 1 leaves such a read out: filed under the first
        leaf it would widen the temporary over the whole loop. Every leaf's own
        read stays at its slot (rule 3), so a value read before the loop makes
        it still widens."""
        read: set[str] = set()
        made: set[str] = set()
        for leaf in inside:
            rw = self._accesses(leaf.node)
            read.update(d.name for d in rw.reads)
            made.update(d.name for d in rw.writes if d.name not in read)
        return made

    def _accesses(self, op: Operation) -> ReadWrites:
        rw = op_read_writes(op)
        extra = self._extra.get(id(op))
        if not extra:
            return rw
        have = {d.name for d in (*rw.reads, *rw.writes)}
        added = [StarDep(n) for n in dict.fromkeys(extra) if n not in have]
        if not added:
            return rw
        return ReadWrites(
            OrderedSet([*rw.reads, *added]),
            rw.writes,
            rw.index_exprs,
            rw.range_vars,
            rw.var_ranges,
        )

    def _exempt(self, op: Operation) -> bool:
        snode = self._snode_of.get(id(op))
        return snode is not None and _is_hoistable_node(snode)

    # -- queries --------------------------------------------------------------

    def ops(self) -> list[BaseSchedulerNode]:
        """The leaf scheduler nodes, in slot order."""
        return list(self._leaves)

    def slot(self, snode: BaseSchedulerNode) -> int:
        return self._program.slot(snode.node)

    def step_of(self, slot: int) -> int:
        """Index into ``nodes`` of the direct child that holds ``slot``."""
        return self._steps[slot]

    def loops_of(
        self, snode: BaseSchedulerNode
    ) -> tuple[CountedLoopSchedulerNode, ...]:
        """The loops ``snode`` runs in, outermost first."""
        return tuple(
            self._loop_of[id(loop.node)] for loop in self._program.loops_of(snode.node)
        )

    def executions(self, snode: BaseSchedulerNode) -> Any:
        """How many times ``snode`` runs: the product of its loops' trip counts."""
        return self._program.executions(snode.node)

    def _class(self, name: str) -> list[str]:
        return self._classes.get(self._names.find(name), [name])

    def uses(self, name: str) -> list[int]:
        """Sorted slots of the leaves that access ``name`` or a name its in-place
        chain joins."""
        return sorted({t for n in self._class(name) for t in self._program.uses(n)})

    def live_interval(self, name: str) -> tuple[int, int] | None:
        """Inclusive slots ``name`` is live over (the union over its rename
        class); ``None`` when unused."""
        return _union(self._program.live_interval(n) for n in self._class(name))

    def storage_live_interval(self, name: str) -> tuple[int, int] | None:
        """``live_interval`` unioned over every name that shares ``name``'s
        storage (``alloc_id_of``). The group is closed over both relations: a
        rename-class member's aliases, and an alias's rename class, belong to
        the same storage.

        It describes ``nodes`` only. A storage read after them (by a later
        bundle, or as a graph output) is live past the last slot, and the
        interval does not say so: a buffer written and never read in ``nodes``
        answers ``(s, s)``. A caller placing memory must keep such a storage
        alive itself; HBM-pool planning excludes it, since it pools only buffers
        written and read within one bundle."""
        group: set[str] = set()
        pending = [name]
        while pending:
            n = pending.pop()
            if n in group:
                continue
            group.add(n)
            pending.extend(self._class(n))
            alloc_id = self._alloc_id_of(n)
            if alloc_id is not None:
                pending.extend(self._storage_groups().get(alloc_id, ()))
        return _union(self.live_interval(n) for n in sorted(group))

    def _storage_groups(self) -> dict[int, list[str]]:
        if self._storage is None:
            groups: dict[int, list[str]] = {}
            for name in self._program.accessed_buffers():
                alloc_id = self._alloc_id_of(name)
                if alloc_id is not None:
                    groups.setdefault(alloc_id, []).append(name)
            self._storage = groups
        return self._storage


def _union(
    intervals: Iterable[tuple[int, int] | None],
) -> tuple[int, int] | None:
    present = [iv for iv in intervals if iv is not None]
    if not present:
        return None
    return min(lo for lo, _ in present), max(hi for _, hi in present)
