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
"""The names of the symbols the cost expression is written over. No device and no
lowering: the buffers are handcrafted."""

import sympy

from torch_spyre._inductor.optimizer.symbols import Sym
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
)
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec


def test_symbol_names_are_the_scheme():
    assert Sym.is_lx("buf0") == sympy.Symbol(
        "is_lx_buf0", integer=True, nonnegative=True
    )
    assert Sym.division("buf0") == sympy.Symbol(
        "division_buf0", integer=True, nonnegative=True
    )
    assert Sym.split("buf0", "d1") == sympy.Symbol(
        "split_buf0_d1", integer=True, positive=True
    )
    assert Sym.tile_count("buf0", 2, True) == sympy.Symbol(
        "tile_buf0_r2", integer=True, positive=True
    )
    assert Sym.tile_count("buf0", 2, False) == sympy.Symbol(
        "tile_buf0_o2", integer=True, positive=True
    )
    assert Sym.padding("buf0", 3) == sympy.Symbol(
        "padding_buf0_o3", integer=True, nonnegative=True
    )


def test_a_buffer_hands_out_the_scheme_symbols():
    tiling = TileSpec((TileAxis(host_dim=1, count=2, is_reduction=True),))
    buffer = CoreDivisionBuffer(
        "P",
        64,
        [0, 2],
        core_divisions=[
            CoreDivisionAndTiling(splits={0: 4}),
            CoreDivisionAndTiling(splits={1: 4}, tiling=tiling),
        ],
    )
    assert buffer.sym_is_lx == Sym.is_lx("P")
    assert buffer.sym_division == Sym.division("P")
    assert buffer.sym_core_divs == {0: Sym.split("P", 0), 1: Sym.split("P", 1)}
    assert buffer.sym_tile_counts == {(1, True): Sym.tile_count("P", 1, True)}
