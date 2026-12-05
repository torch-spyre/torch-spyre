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

"""``OrToolsFamily``: the family lookup, what the model records about itself, the
packed placement and the decode onto the graph. No device and no compile: each test
builds its buffers and graph by hand and solves with CP-SAT."""

import dataclasses
from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor.ir import FlexibleLayout

# ortools is not installed on s390x or ppc64le (pyproject.toml): skip the file there
# rather than fail to collect it.
pytest.importorskip("ortools.sat.python.cp_model")

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
)
from torch_spyre._inductor.scratchpad.sog.family import (
    FAMILIES,
    UNATTRIBUTED,
    SolveSettings,
    family_for,
)
from torch_spyre._inductor.scratchpad.sog.graph import (
    Axis,
    InPort,
    OutPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.scratchpad.sog.hardware import SPYRE_V1
from torch_spyre._inductor.scratchpad.sog.nodes import PointwiseNode
from torch_spyre._inductor.scratchpad.sog.ortools_family import (
    OrToolsFamily,
    _PlacementUnit,
    first_fit_pack,
)
from torch_spyre._inductor.scratchpad.sog.ortools_inputs import plan_buffers
from torch_spyre._inductor.scratchpad.sog.read_back_allocation import (
    read_back_allocation,
)

SPYRE = torch.device("spyre", 0)
ROWS = Axis(sympy.Symbol("d0"), sympy.Integer(8))
SETTINGS = SolveSettings(time_limit_seconds=30, workers=1, deterministic=True)


def hardware(lx_bytes):
    return dataclasses.replace(SPYRE_V1, lx_bytes=lx_bytes, alignment=1)


def whole():
    return [CoreDivision()]


def buffer(name, size, uses, parents=(), **fields):
    return CoreDivisionBuffer(
        name,
        size,
        uses,
        core_divisions=fields.pop("core_divisions", whole()),
        parents=list(parents),
        cd_parent_matches={p: [(0, 0)] for p in parents},
        **fields,
    )


def with_reader(buffers, lx_bytes, placement="no_overlap"):
    """Plan ``buffers`` plus a sink that reads each, so each may be resident."""
    last = max(max(b.uses) for b in buffers)
    names = [b.name for b in buffers]
    sink = buffer("sink", 1, [last + 1], parents=names)
    family = OrToolsFamily(
        hardware(lx_bytes), placement=placement, bottom_justify=False
    )
    everything = [*buffers, sink]
    solution = plan_buffers(
        family, SpyreOptimizationGraph(), everything, None, SETTINGS
    )
    return solution, {b.name: b for b in everything}


def test_family_for_picks_the_class_by_the_layout_solver_name():
    family = family_for("cpsat", hardware(1024))
    assert isinstance(family, OrToolsFamily)
    assert family.hardware.lx_bytes == 1024
    assert FAMILIES["cpsat"] is OrToolsFamily


def test_family_for_refuses_an_unknown_solver():
    with pytest.raises(ValueError, match="no_such_solver"):
        family_for("no_such_solver", hardware(1024))


def encoded_chain():
    p = buffer(
        "p",
        1024,
        [0, 1],
        core_divisions=[CoreDivision(), CoreDivision({ROWS.symbol: 2})],
    )
    c = CoreDivisionBuffer(
        "c",
        1024,
        [1, 2],
        core_divisions=[CoreDivision(), CoreDivision({ROWS.symbol: 2})],
        parents=["p"],
        cd_parent_matches={"p": [(0, 0), (1, 1)]},
    )
    barred = buffer("barred", 64, [0, 2], residency_reason="op not allowed")
    return OrToolsFamily(hardware(4096)).encode(
        SpyreOptimizationGraph(), [p, c, barred], None
    )


def test_every_constraint_is_recorded_under_a_rule():
    encoding = encoded_chain()
    recorded = {(entry.subject, entry.rule) for entry in encoding.provenance}
    assert ("p", "split_in_domain") in recorded
    assert ("lx capacity", "lx_fit") in recorded
    assert ("barred", "residency") in recorded
    assert ("p->c", "residency") in recorded
    counted = sum(entry.count for entry in encoding.provenance)
    assert counted == len(encoding.model.proto.constraints)


def test_a_constraint_no_rule_names_is_recorded_as_unattributed():
    encoding = encoded_chain()
    assert encoding.unattributed()
    assert all(entry.rule == UNATTRIBUTED for entry in encoding.unattributed())


def test_a_table_a_rule_cut_down_is_recorded_with_what_was_kept():
    encoding = encoded_chain()
    pruned = {(entry.subject, entry.table): entry for entry in encoding.pruned}
    pairs = pruned[("p->c", "division pairs")]
    assert (pairs.rule, pairs.kept, pairs.of) == ("residency", 2, 4)
    barred = pruned[("barred", "residency")]
    assert (barred.kept, barred.of) == (1, 2)


def test_pack_places_an_in_place_pair_as_one_box():
    parent = buffer("parent", 4, [0, 1])
    child = buffer("child", 4, [1, 2], parents=["parent"], in_place_parents=["parent"])
    solution, placed = with_reader([parent, child], 4, placement="pack")
    assert (placed["parent"].address, placed["child"].address) == (0, 0)
    assert solution.merged == (("parent", "child"),)


def test_pack_lowers_the_roof_by_what_first_fit_overflows():
    spec = [("b0", 2, [6, 9]), ("b1", 3, [2, 3]), ("b2", 2, [4, 7])]
    spec += [("b3", 1, [4, 5]), ("b4", 3, [5, 7])]
    solution, placed = with_reader([buffer(*b) for b in spec], 5, placement="pack")
    assert solution.stats["pack_roofs"] == [5, 4]
    resident = [b for b in placed.values() if b.address is not None]
    assert all(b.address + b.size <= 5 for b in resident)
    for a in resident:
        for b in resident:
            overlaps_in_time = a.start_time < b.end_time and b.start_time < a.end_time
            if a is not b and overlaps_in_time:
                assert (
                    a.address + a.size <= b.address or b.address + b.size <= a.address
                )


def test_pack_keeps_the_roof_when_first_fit_fits():
    solution, _ = with_reader(
        [buffer("a", 2, [0, 1]), buffer("b", 2, [1, 2])], 8, "pack"
    )
    assert solution.stats["pack_roofs"] == [8]


def test_first_fit_pack_reports_the_overflow_and_drops_nothing():
    units = [
        _PlacementUnit(["a"], 3, 0, 2, 0),
        _PlacementUnit(["b"], 3, 1, 3, 3),
    ]
    offsets, overflow = first_fit_pack(units, 5)
    assert offsets == {"a": 0, "b": 3}
    assert overflow == 1


def test_first_fit_pack_places_a_merged_unit_at_one_base():
    units = [_PlacementUnit(["parent", "child"], 4, 0, 3, 0)]
    offsets, overflow = first_fit_pack(units, 4)
    assert offsets == {"parent": 0, "child": 0}
    assert overflow == 0


def tiled_layout(shape):
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
    device_layout = SpyreTensorLayout(list(shape), stride, torch.float16, [0, 1])
    return FixedTiledLayout(SPYRE, torch.float16, list(shape), stride, device_layout)


def chain(count=3):
    graph = SpyreOptimizationGraph()
    nodes = []
    for i in range(count):
        ports = (
            InPort(name="in0", operand=0, index=sympy.Symbol("i"), source=f"n{i - 1}"),
        )
        node = PointwiseNode(
            name=f"n{i}",
            layout=tiled_layout([4, 128]),
            axes=(ROWS,),
            out=OutPort(index=sympy.Symbol("i")),
            inputs=ports if i else (),
        )
        nodes.append(graph.add(node))
        if i:
            graph.connect(nodes[i - 1].out, ports[0])
    return graph, nodes


def chain_buffers():
    divisions = [CoreDivision(), CoreDivision({ROWS.symbol: 2})]
    return [
        buffer("n0", 512, [0, 1], core_divisions=divisions),
        buffer(
            "n1",
            512,
            [1, 2],
            parents=["n0"],
            in_place_parents=["n0"],
            core_divisions=divisions,
        ),
        buffer("n2", 512, [2, 3], parents=["n1"], core_divisions=divisions),
    ]


def node_fields(graph):
    fields = {
        node.name: (
            node.resident,
            node.offset,
            node.footprint,
            node.view,
            node.work_split,
            node.tiling,
        )
        for node in graph.nodes
    }
    fields["edges"] = [(e.in_place, len(e.steps)) for e in graph.data_edges]
    fields["cuts"] = sorted(step.name for step in graph.cuts)
    return fields


# A lowering with no ops: the chain's plans tile nothing, so the read asks it for no
# loop groups.
EMPTY_LOWERING = SimpleNamespace(operations=[], get_output_names=lambda: [])


def test_read_back_fills_the_graph_with_what_the_solve_decided():
    graph, (n0, n1, n2) = chain()
    buffers = chain_buffers()
    family = OrToolsFamily(hardware(1024), bottom_justify=False)
    solution = plan_buffers(family, graph, buffers, None, SETTINGS)
    family.read_back(solution, graph, EMPTY_LOWERING)
    assert n0.resident and n1.resident
    assert n0.offset == solution.decisions["n0"].address
    assert n1.footprint == solution.decisions["n1"].footprint
    assert n0.work_split is not None
    assert [e.in_place for e in graph.data_edges] == [n1.offset == n0.offset, False]


def test_read_back_agrees_with_the_decode_of_the_buffers_field_for_field():
    graph, _ = chain()
    other, _ = chain()
    buffers = chain_buffers()
    family = OrToolsFamily(hardware(1024), bottom_justify=False)
    solution = plan_buffers(family, graph, buffers, None, SETTINGS)
    family.read_back(solution, graph, EMPTY_LOWERING)
    read_back_allocation(other, family.hardware, EMPTY_LOWERING, buffers, [])
    assert node_fields(graph) == node_fields(other)
    assert all(n.resident for n in graph.nodes[:2])
