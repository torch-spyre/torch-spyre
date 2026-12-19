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
edges, which carry the division pairs the residency gate admits, and in-place
permissions name those edges."""

from collections.abc import Collection, Iterable, Mapping, Sequence

from torch_spyre._inductor.optimizer.graph import Box, DataEdge, InPort
from torch_spyre._inductor.optimizer.nodes import InputNode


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
    edges = [port.edge for port in child.in_ports if port.edge is not None]

    def read_of(name: str) -> DataEdge:
        reads = [edge for edge in edges if edge.parent.name == name]
        if not reads:
            raise RuntimeError(
                f"in-place parent {name} of {child.name} is not one of its reads"
            )
        return next((edge for edge in reads if not edge.drained), reads[0])

    child.in_place = tuple(read_of(name) for name in parents)


def set_division_pairs(
    child: Box, pairs: Mapping[str, Sequence[tuple[int, int]]]
) -> None:
    """Put each parent's ``(parent division, child division)`` pairs on every
    read of it in ``child.parents()``. A parent ``pairs`` leaves out keeps
    ``None``: the gate built no edge for it.

    Raises ``RuntimeError`` for a name that is none of those reads: the pairs
    are computed over the op's undrained reads, so that is a broken premise.
    """
    named = {edge.parent.name for edge in child.parents()}
    for name in pairs:
        if name not in named:
            raise RuntimeError(
                f"division pairs for {name}, which {child.name} does not read "
                "before a drain"
            )
    for edge in child.parents():
        if edge.parent.name in pairs:
            edge.division_pairs = tuple((a, b) for a, b in pairs[edge.parent.name])
