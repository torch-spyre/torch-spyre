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
"""The ``SPYRE_V1`` cost function. No device and no lowering: the buffers and the
bundle terms are handcrafted, and the expected expression is written out by hand
over symbols spelled by name, so it does not depend on the code that builds it."""

import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.optimizer.cost import (
    extra_tile_tiebreak,
    idle_core_tiebreak,
    planner_tiling_tiebreak,
    relayout_charge,
    spyre_v1_cost,
)
from torch_spyre._inductor.optimizer.cost_inputs import CostInputs
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec
from torch_spyre._inductor.pass_utils import PerCoreView
from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
from torch_spyre._inductor.scratchpad.lx_relayout import RelayoutCandidate
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
    RelayoutCharge,
)

_CORE = sympy.Symbol("core_id")
# Exact in binary, so the hand-written expression equals the built one.
PARAMS = CostParams(
    idle_core_tiebreak_ns=0.5,
    extra_tile_tiebreak_ns=0.25,
    planner_tiling_tiebreak_ns=0.125,
)


def _symbol(name: str, **assumptions) -> sympy.Symbol:
    return sympy.Symbol(name, integer=True, **assumptions)


def _view(slot: int) -> PerCoreView:
    return PerCoreView(((1, 4),), ((1, sympy.Mod(_CORE + slot, 4)),), 4)


def _buffers_and_copy():
    p = CoreDivisionBuffer(
        "P",
        64,
        [0, 2],
        core_divisions=[
            CoreDivisionAndTiling(splits={1: 4}),
            CoreDivisionAndTiling(splits={0: 4}),
        ],
    )
    c = CoreDivisionBuffer(
        "C",
        64,
        [1, 2],
        core_divisions=[CoreDivisionAndTiling(splits={1: 4})],
        parents=["P"],
        cd_parent_relayouts={
            "P": [
                RelayoutCandidate(
                    parent="P",
                    consumer="C",
                    source_division=1,
                    consumer_division=0,
                    group=0,
                    source_view=_view(0),
                    destination_view=_view(1),
                    cost_ns=3000.0,
                    source_footprint_bytes=16,
                    destination_footprint_bytes=16,
                )
            ]
        },
    )
    (copy,) = CoOptimizingAllocator._relayout_copy_buffers([p, c])
    return p, c, copy


def _tiled_buffer() -> CoreDivisionBuffer:
    """A buffer on a span-overflow menu: 2 or 8 tiles on output dim 0."""
    return CoreDivisionBuffer(
        "T",
        64,
        [0, 1],
        core_divisions=[
            CoreDivisionAndTiling(tiling=TileSpec((TileAxis(host_dim=0, count=n),)))
            for n in (2, 8)
        ],
        residency_reason="no consumer reads it from LX",
    )


def _inputs(buffers, bundles=(), features=(), menus=None) -> CostInputs:
    return CostInputs(
        buffers, dict.fromkeys(features), list(bundles), PARAMS, menus or {}
    )


def _same(expr: sympy.Expr, expected: sympy.Expr) -> bool:
    return sympy.expand(expr - expected) == 0


def test_the_relayout_charge_is_priced_by_the_source_division():
    p, _, copy = _buffers_and_copy()
    charge = relayout_charge(copy)
    assert isinstance(charge, RelayoutCharge)
    # Only source division 1 is priced; division 0 reads 0.
    is_lx = _symbol(f"is_lx_{copy.name}", nonnegative=True)
    assert charge.args == (is_lx, _symbol("division_P", nonnegative=True), 0, 3000)
    assert charge.free_symbols == {copy.sym_is_lx, p.sym_division}


def test_the_cost_is_written_out_term_by_term(monkeypatch):
    monkeypatch.setattr(config, "sencores", 32)
    p, c, copy = _buffers_and_copy()
    t = _tiled_buffer()
    is_lx = {n: _symbol(f"is_lx_{n}", nonnegative=True) for n in ("P", "C")}
    split_p0, split_p1, split_c1 = (
        _symbol("split_P_0", positive=True),
        _symbol("split_P_1", positive=True),
        _symbol("split_C_1", positive=True),
    )
    tiles = _symbol("tile_T_o0", positive=True)
    menu = (
        TileSpec((TileAxis(host_dim=0, count=2),)),
        TileSpec((TileAxis(host_dim=0, count=8),)),
    )
    bundles = [
        (["P"], 4000 * (1 - is_lx["P"])),
        (["C"], 2000 * (1 - is_lx["C"])),
    ]
    inputs = _inputs([p, c, copy, t], bundles, ["P", "C"], {"T": menu})

    expected = (
        # the bundle terms
        4000 * (1 - is_lx["P"])
        + 2000 * (1 - is_lx["C"])
        # one charge per relayout copy
        + RelayoutCharge(
            _symbol(f"is_lx_{copy.name}", nonnegative=True),
            _symbol("division_P", nonnegative=True),
            0,
            3000,
        )
        # the idle-core tie-break, over the priced ops only
        + 0.5 * (32 - split_p0 * split_p1)
        + 0.5 * (32 - split_c1)
        # the extra trips of the tiled op, then the planner's tiling
        + 0.25 * (tiles - 1)
        + 0.125 * (1 - sympy.KroneckerDelta(_symbol("division_T", nonnegative=True), 0))
    )
    assert _same(spyre_v1_cost(SpyreOptimizationGraph(), inputs), expected)


def test_each_tiebreak_is_one_term_of_the_cost(monkeypatch):
    monkeypatch.setattr(config, "sencores", 32)
    p, c, _ = _buffers_and_copy()
    t = _tiled_buffer()
    menu = (
        TileSpec((TileAxis(host_dim=0, count=2),)),
        TileSpec((TileAxis(host_dim=0, count=8),)),
    )
    inputs = _inputs([p, c, t], [], ["P", "C"], {"T": menu})
    cost = spyre_v1_cost(SpyreOptimizationGraph(), inputs)
    assert _same(
        cost,
        idle_core_tiebreak([p, c], PARAMS)
        + extra_tile_tiebreak([t], PARAMS)
        + planner_tiling_tiebreak(inputs),
    )


def test_a_graph_without_bundles_or_copies_costs_nothing():
    p, c, _ = _buffers_and_copy()
    assert spyre_v1_cost(SpyreOptimizationGraph(), _inputs([p, c])) == 0


def test_the_hardware_carries_the_cost_function():
    assert SPYRE_V1.cost_model is spyre_v1_cost
