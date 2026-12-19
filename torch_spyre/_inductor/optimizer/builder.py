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


"""How the allocator joins the boxes it built into a graph: reads become data
edges, which carry the division pairs the residency gate admits, the residency
relations, tile reads and priced relayouts built for them, and in-place
permissions name those edges. The relayout copies the solve may fire are added
last, as :class:`Relayout` steps."""

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.optimizer.graph import Box, DataEdge, InPort
from torch_spyre._inductor.optimizer.nodes import InputNode
from torch_spyre._inductor.optimizer.steps import Relayout
from torch_spyre._inductor.optimizer.tiling import CoreDivisionAndTiling

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads
    from torch_spyre._inductor.scratchpad.lx_relayout import RelayoutCandidate
    from torch_spyre._inductor.work_division import ResidencyEdge

logger = get_inductor_logger("optimizer.builder")


def connect(parent: Box, child: Box, *, drained: bool = False) -> DataEdge:
    """Add a read of ``parent``'s output to ``child``'s reads."""
    port = InPort(child)
    edge = DataEdge(parent.out, port, drained)
    port.edge = edge
    child.in_ports.append(port)
    parent.out.edges.append(edge)
    return edge


def connect_reads(
    child: Box,
    names: Iterable[str],
    nodes: dict[str, Box],
    *,
    drained: Collection[str] = (),
) -> None:
    """Connect a read of each of ``names`` to ``child``, in order: one edge per
    name, a repeated name included. ``nodes`` holds the graph's nodes by name; a
    read of one it lacks (an uncloned graph input, a constant) gets an
    :class:`InputNode` there that is no box, since the solve places nothing for
    it. A name in ``drained`` is read after its post-loop drain."""
    for name in names:
        parent = nodes.get(name)
        if parent is None:
            parent = nodes[name] = InputNode(name, 0, [], first_use_is_read=True)
        connect(parent, child, drained=name in drained)


def set_in_place(child: Box, parents: Iterable[str]) -> None:
    """Let ``child`` take each of ``parents``' LX slot in place, in that order:
    through its first read of the parent the drain leaves alone, else its first.

    Raises ``RuntimeError`` for a parent ``child`` does not read: the in-place
    candidates come from the op's reads, so that is a broken premise.
    """
    in_place = []
    for name in parents:
        read = child.read_of(name)
        if read is None:
            raise RuntimeError(
                f"in-place parent {name} of {child.name} is not one of its reads"
            )
        in_place.append(read)
    child.in_place = tuple(in_place)


def _undrained_reads(
    child: Box, names: Iterable[str], what: str
) -> dict[str, list[DataEdge]]:
    """``child.parents()`` by parent name. Raises ``RuntimeError`` for a name
    in ``names`` that is none of them: ``what`` is computed over the op's
    undrained reads, so that is a broken premise."""
    reads: dict[str, list[DataEdge]] = {}
    for edge in child.parents():
        reads.setdefault(edge.parent.name, []).append(edge)
    for name in names:
        if name not in reads:
            raise RuntimeError(
                f"{what} for {name}, which {child.name} does not read before a drain"
            )
    return reads


def set_division_pairs(
    child: Box, pairs: Mapping[str, Sequence[tuple[int, int]]]
) -> None:
    """Put each parent's ``(parent division, child division)`` pairs on every
    read of it in ``child.parents()``. A parent ``pairs`` leaves out keeps
    ``None``: the gate built no edge for it.

    Raises ``RuntimeError`` for a name that is none of those reads: the pairs
    are computed over the op's undrained reads, so that is a broken premise.
    """
    reads = _undrained_reads(child, pairs, "division pairs")
    for name, matches in pairs.items():
        for edge in reads[name]:
            edge.division_pairs = tuple((a, b) for a, b in matches)


def set_residency(child: Box, relations: Mapping[str, "ResidencyEdge"]) -> None:
    """Put each parent's residency relation on every read of it in
    ``child.parents()``. Raises ``RuntimeError`` as :func:`set_division_pairs`
    does."""
    reads = _undrained_reads(child, relations, "a residency relation")
    for name, relation in relations.items():
        for edge in reads[name]:
            edge.residency = relation


def set_relayouts(
    child: Box, candidates: Mapping[str, Sequence["RelayoutCandidate"]]
) -> None:
    """Put each parent's priced relayout candidates on ``child``'s first read of
    it the drain leaves alone (:meth:`Box.read_of`): a parent with candidates
    is read once (``solver_relayout_edge_context``). Raises ``RuntimeError`` as
    :func:`set_division_pairs` does."""
    reads = _undrained_reads(child, candidates, "relayout candidates")
    for name, priced in candidates.items():
        reads[name][0].relayouts = tuple(priced)


def set_tile_reads(child: Box, tile_reads: Mapping[str, "TileReads"]) -> None:
    """Put each parent's :class:`TileReads` on every read of it, the drained
    ones included. Raises ``RuntimeError`` for a parent ``child`` does not read:
    they are computed over the op's reads."""
    for name in tile_reads:
        if child.read_of(name) is None:
            raise RuntimeError(
                f"tile reads for {name}, which {child.name} does not read"
            )
    for edge in child.reads():
        if edge.parent.name in tile_reads:
            edge.tile_reads = tile_reads[edge.parent.name]


RELAYOUT_COPY_PREFIX = "__spyre_lx_relayout__:copy:"


def relayout_copy_name(parent: str, group: int) -> str:
    """Name of the copy buffer for relayout group ``group`` of ``parent``.

    Shares the ``__spyre_lx_relayout__:`` prefix of the materialized
    destination buffers so every synthetic-name gate in the allocator (nothing
    to push, nothing to commit) applies, and differs from them so a copy can
    never be mistaken for the buffer ``materialize_lx_relayouts`` creates."""
    return f"{RELAYOUT_COPY_PREFIX}{parent}:g{group}"


def build_relayout_copy(
    parent: Box,
    group: int,
    candidates: Sequence["RelayoutCandidate"],
    consumer_ticks: dict[str, int],
) -> Relayout:
    """The copy buffer for one relayout group, live from the group's first
    consumer tick to its last. ``consumer_ticks`` maps each consumer to the
    schedule position at which it reads (its own ``start_time``); the shuffle
    that fills the copy is scheduled directly before the first of them."""
    ordered = tuple(
        sorted(
            candidates,
            key=lambda c: (c.consumer, c.source_division, c.consumer_division),
        )
    )
    assert ordered, f"relayout group {parent.name}/g{group} has no candidates"
    # The copy is the destination: its geometry is the destination view's span on
    # the destination's cores. Candidates on one destination view may come from
    # source divisions on DIFFERENT core counts (a producer's menu spans 1..32
    # cores; every one of them may broadcast to a 32-core matmul consumer), each
    # priced by its own source division, so only the destination count must agree.
    cores = {c.destination_num_cores for c in ordered}
    assert len(cores) == 1, (
        f"relayout group {parent.name}/g{group} mixes destination core counts "
        f"{sorted(cores)}"
    )
    assert all(c.parent == parent.name and c.group == group for c in ordered)
    # One destination view per group, hence one span; the candidates were
    # measured against the same layout, so a disagreement is an enumeration
    # error, not something to take the max of.
    spans = {c.destination_footprint_bytes for c in ordered}
    assert len(spans) == 1, (
        f"relayout group {parent.name}/g{group} mixes destination spans {sorted(spans)}"
    )
    num_cores = cores.pop()
    return Relayout(
        name=relayout_copy_name(parent.name, group),
        size=spans.pop() * num_cores,
        uses=sorted({consumer_ticks[c.consumer] for c in ordered}),
        # A copy has no reduction axis.
        core_divisions=[
            CoreDivisionAndTiling(
                splits={"relayout_copy": num_cores}, reduction_syms=frozenset()
            )
        ],
        relayout_parent=parent.name,
        group=group,
        candidates=ordered,
    )


def add_relayout_copies(
    boxes: list[Box], capacity: int | None = None
) -> list[Relayout]:
    """Append one :class:`Relayout` per relayout group enumerated on the reads
    of ``boxes`` and return them: the destination the solver places, live from
    the group's first consumer to its last, carrying every priced candidate
    that lands on it. A group whose source is not among the boxes has nothing
    to shuffle from and gets no copy; the solver then ignores its candidates.

    ``capacity`` is the planner's per-core LX budget. A group whose
    destination span alone exceeds it can never be resident, so building a
    copy for it only adds a buffer the solver must place and prove out; such
    groups get no copy either (the residency gate ignores candidates whose
    group has none). On the 304-op decode attention graph these copies are a
    measurable share of a model whose presolve alone outlived the time limit.
    """
    by_name = {b.name: b for b in boxes}
    groups: dict[tuple[str, int], list["RelayoutCandidate"]] = {}
    for consumer in boxes:
        for read in consumer.parents():
            for candidate in read.relayouts:
                groups.setdefault(candidate.group_key, []).append(candidate)
    ticks = {b.name: b.start_time for b in boxes}
    copies: list[Relayout] = []
    oversized = 0
    for (parent, group), candidates in sorted(groups.items()):
        source = by_name.get(parent)
        if source is None:
            logger.debug(
                "[lx solver relayout] %s/g%d: source is not in the solve; "
                "no copy built",
                parent,
                group,
            )
            continue
        copy = build_relayout_copy(source, group, candidates, ticks)
        if capacity is not None and copy.per_core_footprint > capacity:
            oversized += 1
            continue
        copies.append(copy)
    if oversized:
        logger.debug(
            "[lx solver relayout] %d relayout group(s) skipped: destination "
            "span exceeds the %d-byte LX budget",
            oversized,
            capacity,
        )
    boxes.extend(copies)
    return copies
