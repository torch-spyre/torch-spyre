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

"""The stand-in for a solve that chooses sticks and step order: it decides each open
field as the passes before the solve did."""

from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.nodes import stick_host_dim


def keep_pre_solve_decisions(graph: SpyreOptimizationGraph) -> None:
    """Give each node whose stick is open the stick of its layout, and each edge's
    unplaced steps their listed order, placing no new step."""
    for node in graph.nodes:
        if node.stick is None and node.layout is not None:
            node.stick = stick_host_dim(node.layout)
    for edge in graph.data_edges:
        if all(step.position is None for step in edge.steps):
            for position, step in enumerate(edge.steps):
                step.position = position
