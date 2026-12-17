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

"""The division pairs the solve may use, read from the lowering once the menus exist.

A pair table indexes the menus of its two ops, where a menu that may be pinned lists
its pin last, so the solve keeps the pairs of the entries it keeps
(``solver_inputs``).
"""

import functools
import logging
import math
from collections.abc import Callable, Mapping
from typing import Optional

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, MutationLayoutSHOULDREMOVE, Operation

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.loop_node import LoopCarryRecord, all_ops
from torch_spyre._inductor.optimizer.division_inputs import core_division
from torch_spyre._inductor.optimizer.solve_facts import (
    CarryWrite,
    CloneConsumerRead,
    CloneReadEntry,
    DivisionMenu,
    DivisionPairs,
    PairTable,
    SolveFacts,
)
from torch_spyre._inductor.pass_utils import op_read_writes
from torch_spyre._inductor.scratchpad.graph_editor import (
    input_clone_view_failure,
    preview_input_clone,
)
from torch_spyre._inductor.scratchpad.lx_relayout import (
    local_lx_read_geometry,
    prefix_lx_contraction_axis,
)
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionAndTiling
from torch_spyre._inductor.scratchpad.utils import (
    clone_at_graph_boundaries,
    get_buffer_users,
)
from torch_spyre._inductor.work_division import (
    ResidencyEdge,
    _view_for_div,
    build_residency_edge,
)

logger = logging.getLogger(__name__)


def loop_carry_mutation_target(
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


def views_for_divisions(
    op: Operation,
    dep: MemoryDep,
    buf_name: str,
    divs: list[CoreDivisionAndTiling],
    prep_cache: dict,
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


def parent_residency_edges(
    consumer_op: Optional[Operation],
    parent_names: list[str],
    op_by_name: Mapping[str, Operation],
    prep_cache: dict,
    residency_by_buf: Mapping[str, Optional[str]],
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


def loop_carry_update_edge(
    update_op: Optional[Operation],
    op_by_name: Mapping[str, Operation],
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
    return carry_writer_edge(
        update_op, record.storage_name, op_by_name, prep_cache, graph=graph
    )


def carry_writer_edge(
    writer: Operation,
    storage_name: str,
    op_by_name: Mapping[str, Operation],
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


def loop_carry_read_edges(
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
    :func:`loop_carry_update_edge` does for the update's own write. A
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


def read_division_pairs(
    lowering: GraphLowering, menus: Mapping[str, DivisionMenu], facts: SolveFacts
) -> DivisionPairs:
    """The pairs of every producer read, loop-carry write and read, and input clone,
    over the full ``menus``. A buffer the solve can never keep in LX has no pairs
    computed."""
    return _PairReader(lowering, menus, facts).read()


class _PairReader:
    def __init__(
        self,
        lowering: GraphLowering,
        menus: Mapping[str, DivisionMenu],
        facts: SolveFacts,
    ) -> None:
        self.lowering = lowering
        self.facts = facts
        self.op_by_name = {op.get_name(): op for op in all_ops(lowering.operations)}
        self.divisions = {
            name: [core_division(option) for option in menu.options]
            for name, menu in menus.items()
        }
        self.prep_cache: dict = {}
        self.residency = {
            name: None if self._may_reside(name) else "barred"
            for name in self.op_by_name
        }

    def _may_reside(self, name: str) -> bool:
        """Whether the buffer may reside in LX, tiled or not; a name that is no
        buffer of the solve may."""
        buffer = self.facts.buffers.get(name)
        return (
            buffer is None
            or buffer.residency_reason is None
            or buffer.tiled_residency_reason is None
        )

    def read(self) -> DivisionPairs:
        writes, edges = self._carry_writes()
        return DivisionPairs(
            producers=self._producers(),
            carry_writes=writes,
            carry_reads=self._carry_reads(writes, edges),
            clone_reads=self._clone_reads(),
        )

    def _pairs(self, edge: ResidencyEdge, parent: str, consumer: str) -> PairTable:
        return tuple(edge.match_pairs(self.divisions[parent], self.divisions[consumer]))

    def _producers(self) -> dict[str, dict[str, PairTable]]:
        producers = {}
        for name, buffer in self.facts.buffers.items():
            if buffer.tick is None:
                continue
            edges = parent_residency_edges(
                self.op_by_name[name],
                list(dict.fromkeys(buffer.read_names)),
                self.op_by_name,
                self.prep_cache,
                self.residency,
                graph=self.lowering,
            )
            if edges:
                producers[name] = {
                    parent: self._pairs(edge, parent, name)
                    for parent, edge in edges.items()
                }
        return producers

    def _carry_writes(
        self,
    ) -> tuple[dict[str, CarryWrite], dict[str, ResidencyEdge]]:
        writes: dict[str, CarryWrite] = {}
        edges: dict[str, ResidencyEdge] = {}
        for name, op in self.op_by_name.items():
            record = getattr(op, "_loop_carry_record", None)
            update = (
                record
                if isinstance(record, LoopCarryRecord) and record.update_name == name
                else None
            )
            target = loop_carry_mutation_target(op, self.op_by_name)
            storage = target if update is None else update.storage_name
            if storage is None or not self._may_reside(storage):
                continue
            edge = (
                carry_writer_edge(
                    op, storage, self.op_by_name, self.prep_cache, graph=self.lowering
                )
                if update is None
                else loop_carry_update_edge(
                    op, self.op_by_name, self.prep_cache, graph=self.lowering
                )
            )
            if edge is not None:
                edges[name] = edge
            writes[name] = CarryWrite(
                storage,
                update is not None,
                target is not None,
                None if edge is None else self._pairs(edge, storage, name),
            )
        return writes, edges

    def _carry_reads(
        self, writes: dict[str, CarryWrite], edges: dict[str, ResidencyEdge]
    ) -> dict[str, dict[str, PairTable]]:
        """A storage is read through its writers only where every writer has an
        edge: any other loses its edges."""
        unowned = {
            write.storage_name for write in writes.values() if write.pairs is None
        }
        usable = {
            name: edge for name, edge in edges.items() if edge.buf_name not in unowned
        }
        reads = {}
        for name, op in self.op_by_name.items():
            read_edges = loop_carry_read_edges(
                op, usable, self.prep_cache, graph=self.lowering
            )
            if read_edges:
                reads[name] = {
                    storage: self._pairs(edge, storage, name)
                    for storage, edge in read_edges.items()
                }
        return reads

    def _clone_reads(self) -> dict[str, tuple[CloneConsumerRead, ...]]:
        if not clone_at_graph_boundaries():
            return {}
        eligible = [
            name
            for name in self.lowering.graph_input_names
            if (buffer := self.facts.buffers.get(name)) is not None
            and buffer.residency_reason is None
        ]
        if not eligible:
            return {}
        users = get_buffer_users(self.lowering)
        reads = {}
        for input_name in eligible:
            input_users = list(users.get(input_name, ()))
            consumers = {op.get_name(): op for op in input_users}
            if consumers:
                # The preview takes its loop metadata from the first consumer, as
                # the push will after the solve. ``apply_chosen_tilings`` runs in
                # between and restamps the ops it tiles, but ``views_for_divisions``
                # reports a tiled division unrepresentable, so an input with a tiled
                # consumer is never placed and the push sees the consumer this
                # preview saw.
                clone = preview_input_clone(
                    self.lowering, self.lowering.get_buffer(input_name), input_users
                )
                clone_view_failure = functools.partial(input_clone_view_failure, clone)
                partitions: dict[tuple, int] = {}
                unowned: set[tuple] = set()
                reads[input_name] = tuple(
                    CloneConsumerRead(
                        name,
                        self._clone_entries(
                            input_name,
                            op,
                            partitions,
                            unowned,
                            clone_view_failure,
                        ),
                    )
                    for name, op in consumers.items()
                )
        return reads

    def _clone_entries(
        self,
        input_name: str,
        consumer: Operation,
        partitions: dict[tuple, int],
        unowned: set[tuple],
        clone_view_failure: Callable[[PerCoreView], Optional[str]],
    ) -> tuple[CloneReadEntry | None, ...]:
        """A consumer division is served by the clone unless it broadcast-reads the
        input: its view then covers fewer cores than its division runs, and the cores
        without a local copy would read stale scratchpad. There is no single-base LX
        broadcast, so this is the whole broadcast defense on this edge: unlike a
        producer-consumer edge, a clone has no write-view of its own to compare against,
        since the clone's view *is* the consumer's.

        Nor is it served when the clone cannot own the view. The consumer slices
        the input through its own loop; the clone writes the same slices through a
        loop over the input's own shape, and ``clone_view_failure`` says why it
        cannot for a given view (``None`` when it can). A view the clone cannot own
        is offered to no consumer: the push would otherwise fail on it after the
        solve, when the LX address is already assigned (issue #7013).
        ``unowned`` holds the partitions found so, so each is asked about once."""
        name = consumer.get_name()
        rw = op_read_writes(consumer)
        read_dep = next(
            (r for r in rw.reads if r.name == input_name and isinstance(r, MemoryDep)),
            None,
        )
        write = next((w for w in rw.writes if isinstance(w, MemoryDep)), None)
        if read_dep is None or write is None:
            return ()
        divisions = self.divisions[name]
        views = views_for_divisions(
            consumer, read_dep, input_name, divisions, self.prep_cache
        )
        entries: list[CloneReadEntry | None] = []
        for (view, _, repr_ok), division in zip(views, divisions):
            # ``num_cores`` is the division's core count; the split product is what
            # the view covers. They differ exactly on a broadcast read.
            if (
                not repr_ok
                or math.prod(factor for _, factor in view.work_slice_dims)
                != view.num_cores
            ):
                entries.append(None)
                continue
            # A view with no partition key equals no other, itself included.
            key = view.partition_key
            if key is None:
                key = ("unkeyed", len(partitions) + len(unowned))
            if key in unowned:
                entries.append(None)
                continue
            if key not in partitions:
                failure = clone_view_failure(view)
                if failure is not None:
                    logger.debug(
                        "[lx input clone] %s: clone cannot own view %s read by %s: %s",
                        input_name,
                        dict(view.work_slice_dims),
                        name,
                        failure,
                    )
                    unowned.add(key)
                    entries.append(None)
                    continue
            partition = partitions.setdefault(key, len(partitions))
            # Project onto the input: a consumer split on an axis the input lacks
            # does not slice it, so it must not count toward the clone's cores.
            # Otherwise a broadcast read could not be told from a sliced one.
            read_symbols = read_dep.index.free_symbols
            entries.append(
                CloneReadEntry(
                    partition,
                    tuple(
                        (symbol, split)
                        for symbol, split in division.splits.items()
                        if split > 1 and symbol in read_symbols
                    ),
                )
            )
        return tuple(entries)
