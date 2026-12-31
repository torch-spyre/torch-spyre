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

"""Buffers written in place: which they are, and for the storage of a loop carry
the ownership edges its writers and later readers have on it."""

from collections.abc import Mapping
from typing import (
    Any,
    Callable,
    Optional,
)

from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Operation,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    op_read_writes,
)
from torch_spyre._inductor.work_division import (
    ResidencyEdge,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
)

from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_node import (
    LoopCarryRecord,
    all_ops,
)
from torch_spyre._inductor.scratchpad.lx_relayout import (
    local_lx_read_geometry,
)


logger = get_inductor_logger("scratchpad.allocator")


def mutation_target_names(graph: GraphLowering) -> set[str]:
    return {
        op.layout.target.get_name()
        for op in all_ops(graph.operations)
        if isinstance(op.layout, MutationLayoutSHOULDREMOVE)
    }


def _loop_carry_mutation_target(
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


def extend_drained_lifetimes(
    live_ranges: dict[str, tuple[int, int]],
    drain_plans: Mapping[str, DrainPlan],
    graph_end: int,
) -> None:
    """Extend each graph-output drain storage's lifetime to the graph exit, in place.

    All solver intervals are pre-insertion indices and ``graph_end =
    len(graph.operations)`` is the exclusive end every pre-insertion op lies
    before.  Extending a storage's end to ``graph_end`` means no solver buffer
    can share its address after its birth (a sharer would have to be dead
    strictly before the fill), which is what makes the post-solve drain read
    safe regardless of where the scheduler eventually places it.  This only
    removes reuse; it adds no unpriced occupancy and no cost term.

    A collective drain is not extended: the collective reads the storage, so
    the storage already lives until the collective, which must run after the
    drain it reads.  Extending it would hold every layer's carry in LX to the
    graph exit.
    """

    for planned_name, plan in drain_plans.items():
        if plan.collective is not None or planned_name not in live_ranges:
            continue
        start, end = live_ranges[planned_name]
        live_ranges[planned_name] = (start, max(end, graph_end))


def loop_carry_update_edge(
    update_op: Optional[Operation],
    op_named: Callable[[str], Any],
    prep_cache: dict,
    *,
    graph: GraphLowering | None = None,
) -> Optional[ResidencyEdge]:
    """Return the physical-ownership edge for an aliased carry update.

    Inductor names the mutation write after ``update_op`` rather than the
    storage it aliases.  Renaming that dependency lets the ordinary
    :class:`ResidencyEdge` machinery interpret its index against the carry
    storage's device layout.  ``op_named`` finds the storage's op by name,
    ``None`` when there is none.
    """
    if update_op is None:
        return None
    record = getattr(update_op, "_loop_carry_record", None)
    if not isinstance(record, LoopCarryRecord):
        return None
    if record.update_name != update_op.get_name():
        return None
    return _carry_writer_edge(
        update_op, record.storage_name, op_named, prep_cache, graph=graph
    )


def add_carry_writer_edges(
    graph: GraphLowering,
    op_by_name: dict[str, Operation],
    prep_cache: dict,
    residency_by_buf: dict[str, Optional[str]],
    carry_update_edges: dict[str, ResidencyEdge],
) -> dict[str, list[str]]:
    """Give each other writer of a carry, e.g. the copy-back of an
    all_reduce_ into the loop result, the storage's ownership edge.

    A writer without one leaves the storage in HBM and drops every edge
    on it. Returns the writers of each storage the edges kept, which the
    builder hands to the storage's node (``GraphNode.carry_writers``).
    """
    carry_writers: dict[str, list[str]] = {}
    for writer in all_ops(graph.operations):
        storage_name = _loop_carry_mutation_target(writer, op_by_name)
        if storage_name is None or writer.get_name() in carry_update_edges:
            continue
        if residency_by_buf.get(storage_name) is not None:
            continue
        edge = _carry_writer_edge(
            writer, storage_name, op_by_name.get, prep_cache, graph=graph
        )
        if edge is not None:
            carry_update_edges[writer.get_name()] = edge
            carry_writers.setdefault(storage_name, []).append(writer.get_name())
            continue
        logger.warning(
            "loop carry %s stays in HBM: its writer %s has no ownership edge",
            storage_name,
            writer.get_name(),
        )
        # Warned here, so apply_plan's spilled-carry warning must not warn
        # again.
        carry_writers.pop(storage_name, None)
        residency_by_buf[storage_name] = "loop carry writer ownership unavailable"
        for name in [
            name
            for name, edge in carry_update_edges.items()
            if edge.buf_name == storage_name
        ]:
            del carry_update_edges[name]
    return carry_writers


def _carry_writer_edge(
    writer: Operation,
    storage_name: str,
    op_named: Callable[[str], Any],
    prep_cache: dict,
    *,
    graph: GraphLowering | None = None,
) -> Optional[ResidencyEdge]:
    """The ownership edge for ``writer``'s write through carry ``storage_name``,
    whose op ``op_named`` finds."""
    storage_op = op_named(storage_name)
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
