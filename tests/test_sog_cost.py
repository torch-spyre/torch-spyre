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

"""The ``SPYRE_V1`` cost function and the symbol names it is written over. No device
and no lowering: the buffers and the bundle terms are handcrafted."""

import sympy

from torch_spyre._inductor import cost_model
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.pass_utils import PerCoreView
from torch_spyre._inductor.scratchpad import allocator as allocator_module
from torch_spyre._inductor.scratchpad.lx_relayout import RelayoutCandidate
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
    RelayoutCharge,
)
from torch_spyre._inductor.scratchpad.sog.cost import relayout_charge, spyre_v1_cost
from torch_spyre._inductor.scratchpad.sog.cost_inputs import CostInputs
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.hardware import SPYRE_V1
from torch_spyre._inductor.scratchpad.sog.symbols import Sym

_CORE = sympy.Symbol("core_id")


def _view(slot: int) -> PerCoreView:
    return PerCoreView(((1, 4),), ((1, sympy.Mod(_CORE + slot, 4)),), 4)


def _buffers_and_copy():
    p = CoreDivisionBuffer(
        "P",
        64,
        [0, 2],
        core_divisions=[CoreDivision(splits={1: 4}), CoreDivision(splits={0: 4})],
    )
    c = CoreDivisionBuffer(
        "C",
        64,
        [1, 2],
        core_divisions=[CoreDivision(splits={1: 4})],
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
    (copy,) = allocator_module.CoOptimizingAllocator._relayout_copy_buffers([p, c])
    return p, c, copy


def _inputs(buffers) -> CostInputs:
    return CostInputs(buffers, [], {}, CostParams())


def test_symbol_names_are_the_scheme():
    assert Sym.is_lx("buf0") == sympy.Symbol(
        "is_lx_buf0", integer=True, nonnegative=True
    )
    assert Sym.division("buf0").name == "division_buf0"
    assert Sym.split("buf0", "d1").name == "split_buf0_d1"
    assert Sym.tile_count("buf0", 2, True).name == "tile_buf0_r2"
    assert Sym.tile_count("buf0", 2, False).name == "tile_buf0_o2"


def test_buffers_hand_out_the_scheme_symbols():
    p, _, copy = _buffers_and_copy()
    assert p.sym_is_lx == Sym.is_lx("P")
    assert p.sym_division == Sym.division("P")
    assert set(p.sym_core_divs.values()) == {Sym.split("P", 0), Sym.split("P", 1)}
    assert copy.sym_is_lx == Sym.is_lx(copy.name)


def test_the_relayout_charge_is_priced_by_the_source_division():
    p, _, copy = _buffers_and_copy()
    charge = relayout_charge(copy)
    assert isinstance(charge, RelayoutCharge)
    # Only source division 1 is priced; division 0 reads 0.
    assert charge.args == (Sym.is_lx(copy.name), Sym.division("P"), 0, 3000)
    assert charge.free_symbols == {copy.sym_is_lx, p.sym_division}


def test_the_cost_is_the_bundle_terms_plus_one_charge_per_copy(monkeypatch):
    p, c, copy = _buffers_and_copy()
    bundles = [
        (["P"], 4000 * (1 - p.sym_is_lx)),
        (["C"], 2000 * (1 - c.sym_is_lx)),
    ]
    monkeypatch.setattr(cost_model, "predict_bundles", lambda *a, **k: bundles)
    expr = spyre_v1_cost(SpyreOptimizationGraph(), _inputs([p, c, copy]))
    assert expr == sympy.sympify(
        sum(term for _, term in bundles) + relayout_charge(copy)
    )
    assert expr.free_symbols == {
        p.sym_is_lx,
        c.sym_is_lx,
        copy.sym_is_lx,
        p.sym_division,
    }


def test_a_graph_without_bundles_or_copies_costs_nothing(monkeypatch):
    p, c, _ = _buffers_and_copy()
    monkeypatch.setattr(cost_model, "predict_bundles", lambda *a, **k: [])
    assert spyre_v1_cost(SpyreOptimizationGraph(), _inputs([p, c])) == 0


def test_the_hardware_carries_the_cost_function():
    assert SPYRE_V1.cost_model is spyre_v1_cost
