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

"""The graph the LX allocator plans over: ports, data edges and their op order.

Plain data types. This module imports no solver, and the graph holds no hardware
description, so it can be built and tested without either.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from torch_spyre._inductor.optimizer.nodes import OpNode


@dataclass(eq=False)
class SpyreOptimizationGraph:
    """The program the allocator plans over: op nodes in program order."""

    nodes: list["OpNode"] = field(default_factory=list)

    def add(self, node: "OpNode") -> "OpNode":
        self.nodes.append(node)
        return node
