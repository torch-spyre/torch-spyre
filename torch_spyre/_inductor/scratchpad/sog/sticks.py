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

"""The layouts an op can take for each stick, from the rules layout propagation
applies."""

from collections import defaultdict
from collections.abc import Mapping

from torch._inductor.ir import ComputedBuffer

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.insert_restickify import _fixed_tiled
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.propagate_layouts import LayoutCandidate, layout_candidates
from torch_spyre._inductor.scratchpad.sog.nodes import stick_host_dim


def candidates_by_stick(
    op: ComputedBuffer, read_as: Mapping[str, SpyreTensorLayout] | None = None
) -> dict[int | None, list[LayoutCandidate]]:
    """The candidates the rules offer ``op`` now, grouped by the host dim their stick
    runs along. ``read_as`` is as for ``layout_candidates``."""
    assert isinstance(op.layout, FixedTiledLayout)
    grouped: dict[int | None, list[LayoutCandidate]] = defaultdict(list)
    for candidate in layout_candidates(op, read_as):
        grouped[stick_host_dim(_fixed_tiled(op.layout, candidate.layout))].append(
            candidate
        )
    return dict(grouped)


def candidate_for_stick(
    op: ComputedBuffer,
    stick: int | None,
    read_as: Mapping[str, SpyreTensorLayout] | None = None,
) -> LayoutCandidate | None:
    """The candidate with the stick ``stick``, the one ``op`` has now if it is among
    them; ``None`` when the rules offer none."""
    assert isinstance(op.layout, FixedTiledLayout)
    offered = candidates_by_stick(op, read_as).get(stick, [])
    kept = [c for c in offered if c.layout == op.layout.device_layout]
    chosen = kept or offered
    return chosen[0] if chosen else None
