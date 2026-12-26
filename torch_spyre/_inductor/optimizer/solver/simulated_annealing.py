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

"""The packer's view of a buffer (:class:`PackerRecord`), shared by the
simulated annealing co-optimizer (:mod:`.sa_cooptimizer`) and the tests of
:class:`NativePermutationLayoutSolver`."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

from torch_spyre._inductor.optimizer.graph import GraphNode


@dataclass(eq=False)
class PackerRecord:
    """One buffer as :class:`NativePermutationLayoutSolver` reads it: its
    footprint, its lifetime and its in-place parents (by name), and the
    ``address`` its ``finalize`` writes back.

    Plain values, no graph object: the annealers build these from their nodes
    (the co-optimizer at the per-core sizes it chooses), so a packer never
    holds a node.
    """

    name: str
    size: int
    uses: list[int]
    first_use_is_read: bool
    start_time: int
    end_time: int
    in_place_parents: list[str]
    address: Optional[int] = None

    @classmethod
    def of(
        cls,
        node: GraphNode,
        *,
        size: Optional[int] = None,
        in_place_parents: Optional[Iterable[str]] = None,
    ) -> "PackerRecord":
        """``node``'s record, at ``size`` (default ``node.size``) and with
        ``in_place_parents`` (default: every parent of ``node.in_place``)."""
        if in_place_parents is None:
            in_place_parents = (edge.parent.name for edge in node.in_place)
        return cls(
            node.name,
            node.memory_block.size if size is None else size,
            node.memory_block.uses,
            node.memory_block.first_use_is_read,
            node.memory_block.start_time,
            node.memory_block.end_time,
            list(in_place_parents),
        )
