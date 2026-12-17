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

from collections.abc import Mapping
from typing import Optional

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, MutationLayoutSHOULDREMOVE, Operation

from torch_spyre._inductor.loop_node import LoopCarryRecord, all_ops
from torch_spyre._inductor.optimizer.division_inputs import core_division
from torch_spyre._inductor.optimizer.solve_facts import (
    CarryWrite,
    DivisionMenu,
    DivisionPairs,
    PairTable,
    SolveFacts,
)
from torch_spyre._inductor.pass_utils import op_read_writes
from torch_spyre._inductor.scratchpad.lx_relayout import (
    local_lx_read_geometry,
    prefix_lx_contraction_axis,
)
from torch_spyre._inductor.work_division import (
    ResidencyEdge,
    build_residency_edge,
)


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
    """The pairs of every producer read and loop-carry write and read, over the full
    ``menus``. A buffer the solve can never keep in LX has no pairs computed."""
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
