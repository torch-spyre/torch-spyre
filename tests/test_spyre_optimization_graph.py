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
"""The graph types of the LX allocator that production uses: an op's axes and how
its work splits across cores."""

import sympy

from torch_spyre._inductor.scratchpad.sog.graph import Axis, WorkSplit


def test_work_split_reports_the_factor_per_axis_and_the_cores_it_uses():
    rows = Axis(sympy.Symbol("d0"), sympy.Integer(64))
    cols = Axis(sympy.Symbol("d1"), sympy.Integer(128))
    depth = Axis(sympy.Symbol("d2"), sympy.Integer(32), reduction=True)
    split = WorkSplit(((rows, 4), (depth, 2)))
    assert [split.factor(a) for a in (rows, cols, depth)] == [4, 1, 2]
    assert split.cores_used == 8
    assert WorkSplit().cores_used == 1
    assert {split: 1}[WorkSplit(((rows, 4), (depth, 2)))] == 1


def test_a_split_over_axes_keeps_the_factors_above_one_in_axis_order():
    rows = Axis(sympy.Symbol("d0"), sympy.Integer(64))
    cols = Axis(sympy.Symbol("d1"), sympy.Integer(128))
    depth = Axis(sympy.Symbol("d2"), sympy.Integer(32), reduction=True)
    factors = {depth.symbol: 2, cols.symbol: 1, rows.symbol: 4, sympy.Symbol("x"): 8}
    split = WorkSplit.over((rows, cols, depth), factors)
    assert split == WorkSplit(((rows, 4), (depth, 2)))
    assert split.by_symbol() == {rows.symbol: 4, depth.symbol: 2}
    assert WorkSplit.over((rows,), {}) == WorkSplit()
