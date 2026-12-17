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

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import Operation

from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.optimizer.division_inputs import core_division
from torch_spyre._inductor.optimizer.solve_facts import (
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


def read_division_pairs(
    lowering: GraphLowering, menus: Mapping[str, DivisionMenu], facts: SolveFacts
) -> DivisionPairs:
    """The pairs of every producer read, over the full ``menus``. A buffer the solve
    can never keep in LX has no pairs computed."""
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
        return DivisionPairs(producers=self._producers())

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
