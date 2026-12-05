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

"""SAFamily on hand-built buffers: what ``encode`` makes of them, ``score``, and
``read_back`` onto a graph. No device and no compile."""

import dataclasses
import pickle
from typing import get_type_hints

import sympy
import torch
from sympy import Mod
from torch._inductor.ir import FlexibleLayout

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.scratchpad import utils
from torch_spyre._inductor.scratchpad.plan_solver import (
    BufferType,
    CoreDivision,
    CoreDivisionBuffer,
)
from torch_spyre._inductor.scratchpad.sa_cooptimizer import (
    SAFamily,
    _MenuDivisions,
    _TableRelation,
)
from torch_spyre._inductor.scratchpad.sog.anneal_inputs import anneal_nodes
from torch_spyre._inductor.scratchpad.sog.check import check_decisions
from torch_spyre._inductor.scratchpad.sog.family import (
    Encoding,
    Family,
    SolveSettings,
    family_for,
)
from torch_spyre._inductor.scratchpad.sog.graph import (
    Axis,
    InPort,
    OutPort,
    SpyreOptimizationGraph,
    WorkSplit,
)
from torch_spyre._inductor.scratchpad.sog.hardware import SPYRE_V1
from torch_spyre._inductor.scratchpad.sog.nodes import PointwiseNode
from torch_spyre._inductor.scratchpad.sog.ortools_inputs import (
    plan_buffers,
    write_decisions,
)
from torch_spyre._inductor.scratchpad.sog.read_back_allocation import (
    read_back_allocation,
)

SPYRE = torch.device("spyre", 0)
HARDWARE = dataclasses.replace(SPYRE_V1, cores=4, lx_bytes=4096)
ROWS = Axis(sympy.Symbol("d0"), sympy.Integer(8))
COLUMNS = Axis(sympy.Symbol("d1"), sympy.Integer(8))
SPLITS = [
    CoreDivision({}),
    CoreDivision({ROWS.symbol: 2}),
    CoreDivision({ROWS.symbol: 4}),
]


def tiled_layout(shape):
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
    device_layout = SpyreTensorLayout(list(shape), stride, torch.float16, [0, 1])
    return FixedTiledLayout(SPYRE, torch.float16, list(shape), stride, device_layout)


def per_core_view(split):
    return PerCoreView(
        ((0, split),), ((0, Mod(sympy.Symbol("core_id"), split)),), split
    )


def chain(count=2):
    """``count`` pointwise nodes where node i reads node i-1, nothing decided."""
    graph = SpyreOptimizationGraph()
    nodes = []
    for i in range(count):
        ports = (
            InPort(name="in0", operand=0, index=sympy.Symbol("i"), source=f"n{i - 1}"),
        )
        node = PointwiseNode(
            name=f"n{i}",
            layout=tiled_layout([4, 128]),
            axes=(ROWS, COLUMNS),
            out=OutPort(index=sympy.Symbol("i")),
            inputs=ports if i else (),
        )
        nodes.append(graph.add(node))
        if i:
            graph.connect(nodes[i - 1].out, ports[0])
    return graph


def buffers(matches):
    """Buffers ``n0 -> n1`` whose divisions are paired as ``matches`` says."""
    return [
        CoreDivisionBuffer(
            name=f"n{i}",
            size=1024,
            uses=[i, i + 1],
            first_use_is_read=False,
            in_place_parents=[],
            residency_reason=None,
            core_divisions=list(SPLITS),
            parents=[f"n{i - 1}"] if i else [],
            cd_parent_matches={"n0": matches} if i else {},
            boundary=BufferType.Intermediate,
            lx_view=per_core_view(2),
        )
        for i in range(2)
    ]


def family(matches):
    """The family, and the buffers it plans."""
    return SAFamily(HARDWARE), buffers(matches)


def encoded(matches, cost_expr=None):
    solver, bufs = family(matches)
    return solver, bufs, solver.encode(SpyreOptimizationGraph(), bufs, cost_expr)


def planned(matches, cost_expr=None):
    solver, bufs = family(matches)
    solution = plan_buffers(
        solver, SpyreOptimizationGraph(), bufs, cost_expr, SolveSettings()
    )
    return solver, bufs, solution


def lowering():
    return type(
        "Lowering",
        (),
        {"operations": [], "get_output_names": lambda self: []},
    )()


def test_the_family_meets_the_protocols():
    solver, _, model = encoded([(1, 1)])
    for name in get_type_hints(Family):
        assert hasattr(solver, name), name
    for name in get_type_hints(Encoding):
        assert hasattr(model, name), name
    for name in ("encode", "solve", "read_back"):
        assert callable(getattr(solver, name)), name


def test_the_family_is_the_one_registered_for_its_solver():
    assert isinstance(family_for("simulated_annealing", HARDWARE), SAFamily)


def test_encode_keys_the_model_by_node_and_edge_name():
    _, _, model = encoded([(1, 1), (2, 2)])
    assert [node.name for node in model.nodes] == ["n0", "n1"]
    assert set(model.domains) == {"n0", "n1"}
    assert all(isinstance(source, _MenuDivisions) for source in model.domains.values())
    assert [len(model.domains[name].configs) for name in ("n0", "n1")] == [3, 3]
    (edge,) = model.relations
    assert edge == ("n0", "n1")
    assert [box.name for box in model.boxes] == ["n0", "n1"]


def test_encode_relates_exactly_the_paired_divisions():
    _, _, model = encoded([(1, 1), (2, 2)])
    relation = model.relations[("n0", "n1")]
    assert isinstance(relation, _TableRelation)
    parents = model.domains["n0"].configs
    children = model.domains["n1"].configs
    compatible = [
        (i, j)
        for i, parent in enumerate(parents)
        for j, child in enumerate(children)
        if relation.compatible(parent, child)
    ]
    assert compatible == [(1, 1), (2, 2)]
    assert not relation.is_cut
    assert model.cuts == []


def test_encode_makes_a_cut_where_no_pair_is_compatible():
    _, _, model = encoded([])
    assert model.relations[("n0", "n1")].is_cut
    assert model.cuts == [("n0", "n1")]


def test_the_model_carries_plain_data_only():
    _, bufs = family([(1, 1)])
    nodes = anneal_nodes(bufs)
    assert pickle.loads(pickle.dumps(nodes)) == nodes
    assert all(node.box.name == node.name for node in nodes)


def test_score_is_the_cost_expression_at_the_state():
    solver, bufs = family([(1, 1)])
    model = solver.encode(
        SpyreOptimizationGraph(), bufs, 1000 * (1 - bufs[1].sym_is_lx)
    )
    chosen = [source.seed() for source in model.domains.values()]
    assert solver.score(model, chosen, frozenset()) == utils.to_fixed_us(1.0)
    assert solver.score(model, chosen, frozenset({"n1"})) == 0


def test_score_is_none_without_a_cost_expression():
    solver, _, model = encoded([(1, 1)])
    assert solver.score(model, [s.seed() for s in model.domains.values()], ()) is None


def test_solve_is_the_same_plan_for_the_same_seed():
    plans = []
    for _ in range(2):
        solver, bufs = family([(1, 1), (2, 2)])
        model = solver.encode(
            SpyreOptimizationGraph(), bufs, 1000 * (1 - bufs[1].sym_is_lx)
        )
        plans.append(solver.solve(model, SolveSettings()))
    one, two = plans
    assert one.objective == two.objective
    assert {n: d.address for n, d in one.decisions.items()} == {
        n: d.address for n, d in two.decisions.items()
    }
    assert one.stats["restarts"] == two.stats["restarts"]


def test_read_back_fills_the_graph_as_the_old_read_back_does():
    solver, bufs = family([(1, 1), (2, 2)])
    solution = plan_buffers(
        solver,
        SpyreOptimizationGraph(),
        bufs,
        1000 * (1 - bufs[1].sym_is_lx),
        SolveSettings(),
    )
    native, old = chain(), chain()
    solver.read_back(solution, native, lowering())
    read_back_allocation(old, HARDWARE, lowering(), bufs, [])
    for new_node, old_node in zip(native.nodes, old.nodes):
        for name in ("resident", "offset", "footprint", "view", "tiling"):
            assert getattr(new_node, name) == getattr(old_node, name), name
        assert new_node.work_split == old_node.work_split
    assert [e.in_place for e in native.data_edges] == [
        e.in_place for e in old.data_edges
    ]
    assert native.nodes[0].resident is not None
    assert all(node.work_split is not None for node in native.nodes)
    assert check_decisions(native, HARDWARE) == []


def test_read_back_keeps_a_pinned_field():
    solver, _, solution = planned([(1, 1)])
    graph = chain()
    pinned = WorkSplit(((ROWS, 4),))
    graph.nodes[0].work_split = pinned
    solver.read_back(solution, graph, lowering())
    assert graph.nodes[0].work_split is pinned


def test_write_decisions_puts_the_solution_on_the_buffers():
    _, bufs, solution = planned([(1, 1)])
    before = [buffer.chosen_division for buffer in bufs]
    for buffer in bufs:
        buffer.chosen_division = None
    write_decisions(solution, bufs)
    assert [buffer.chosen_division for buffer in bufs] == before


def test_an_empty_solve_is_an_empty_solution():
    solver = SAFamily(HARDWARE)
    solution = solver.solve(
        solver.encode(SpyreOptimizationGraph(), [], None), SolveSettings()
    )
    assert solution.decisions == {}
