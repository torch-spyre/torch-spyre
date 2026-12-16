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
"""The graph types of the LX allocator that production uses."""


def test_tile_spec_is_defined_once_in_the_graph_layer():
    from torch_spyre._inductor.scratchpad import plan_solver
    from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec

    assert not hasattr(plan_solver, "TileAxis")
    assert isinstance(plan_solver.CoreDivisionAndTiling().tiling, TileSpec)
    assert TileSpec((TileAxis(0, 2), TileAxis(1, 4))).tile_count == 8
