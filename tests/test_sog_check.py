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
"""The check of a decided optimization graph, and the temporary read-back of today's
plan onto it. No device and no compile: graphs are small hand-built chains."""

import dataclasses
from types import SimpleNamespace

import pytest
import sympy
import torch
from sympy import Mod
from torch._inductor.ir import FlexibleLayout

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionAndTiling,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
)
from torch_spyre._inductor.optimizer.check import (
    ALWAYS,
    RuleViolation,
    Violation,
    check_decisions,
)
from torch_spyre._inductor.optimizer.flags import Optimization
from torch_spyre._inductor.optimizer.graph import (
    InPort,
    OutPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.work_division import Axis, CoreDivision
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.nodes import InputNode, PointwiseNode
from torch_spyre._inductor.optimizer.read_back_allocation import (
    read_back_allocation,
)
from torch_spyre._inductor.optimizer.steps import CopyOut, Relayout, Restickify
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec

SPYRE = torch.device("spyre", 0)
HARDWARE = dataclasses.replace(SPYRE_V1, cores=4, lx_bytes=1024)
ROWS = Axis(sympy.Symbol("d0"), sympy.Integer(8))
REDUCED = Axis(sympy.Symbol("d1"), sympy.Integer(8), reduction=True)
OTHER_REDUCED = Axis(sympy.Symbol("d2"), sympy.Integer(8), reduction=True)


def tiled_layout(shape, stick_dim_order=None):
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
    order = list(range(len(shape))) if stick_dim_order is None else stick_dim_order
    device_layout = SpyreTensorLayout(list(shape), stride, torch.float16, order)
    return FixedTiledLayout(SPYRE, torch.float16, list(shape), stride, device_layout)


def per_core_view(split):
    return PerCoreView(
        ((0, split),), ((0, Mod(sympy.Symbol("core_id"), split)),), split
    )


def placed(node, offset, footprint=128, view=None):
    node.resident, node.offset, node.footprint = True, offset, footprint
    node.view = view
    return node


def chain(count=3, **fields):
    """``count`` pointwise nodes where node i reads node i-1, none placed yet."""
    graph = SpyreOptimizationGraph()
    nodes = []
    for i in range(count):
        ports = (
            InPort(name="in0", operand=0, index=sympy.Symbol("i"), source=f"n{i - 1}"),
        )
        node = PointwiseNode(
            name=f"n{i}",
            layout=tiled_layout([4, 128]),
            axes=(ROWS, REDUCED),
            out=OutPort(index=sympy.Symbol("i")),
            inputs=ports if i else (),
            **fields,
        )
        nodes.append(graph.add(node))
        if i:
            graph.connect(nodes[i - 1].out, ports[0])
    return graph, nodes


def rules(violations):
    return sorted(v.rule for v in violations)


def test_a_graph_that_decides_nothing_reports_nothing():
    graph, _ = chain()
    assert check_decisions(graph, HARDWARE) == []


def test_a_plan_that_keeps_every_rule_reports_nothing():
    graph, (a, b, c) = chain()
    placed(a, 0)
    placed(b, 128)
    placed(c, 256)
    for node in (a, b, c):
        node.core_division = CoreDivision(((ROWS, 2),))
        node.split_domain = {ROWS: (1, 2, 4), REDUCED: (1,)}
    assert check_decisions(graph, HARDWARE) == []


def test_always_names_one_function_per_always_on_rule():
    assert [f.__name__.lstrip("_") for f in ALWAYS] == [
        "split_in_domain",
        "restrictions_hold",
        "core_budget",
        "residency",
        "lx_fit",
        "lx_no_overlap",
        "in_place",
        "restickify_where_stick_differs",
        "steps_read_their_input",
        "consumer_reads_the_edge_view",
    ]


def test_split_in_domain_rejects_a_factor_outside_the_axis_domain():
    graph, (a, _, _) = chain()
    a.split_domain = {ROWS: (1, 2, 4)}
    a.core_division = CoreDivision(((ROWS, 4),))
    assert check_decisions(graph, HARDWARE) == []
    a.core_division = CoreDivision(((ROWS, 3),))
    (violation,) = check_decisions(graph, HARDWARE)
    assert (violation.rule, violation.subject) == ("split_in_domain", "n0")


def test_split_in_domain_rejects_an_unsplit_axis_whose_domain_has_a_floor():
    graph, (a, _, _) = chain()
    a.split_domain = {ROWS: (2, 4)}
    a.core_division = CoreDivision()
    assert rules(check_decisions(graph, HARDWARE)) == ["split_in_domain"]


def test_split_in_domain_judges_a_restickify_step_too():
    graph, (a, b, _) = chain()
    step = Restickify(
        name="r",
        pinned=True,
        position=0,
        axes=(ROWS,),
        core_division=CoreDivision(((ROWS, 3),)),
        split_domain={ROWS: (1, 2)},
    )
    graph.add_pinned_step(step)
    b.in_ports()[0].edge.steps.append(step)
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("split_in_domain", "r")
    ]


def test_core_budget_rejects_more_cores_than_the_card_has():
    graph, (a, _, _) = chain()
    a.core_division = CoreDivision(((ROWS, 4),))
    assert check_decisions(graph, HARDWARE) == []
    a.core_division = CoreDivision(((ROWS, 4), (REDUCED, 2)))
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("core_budget", "n0")
    ]


def test_residency_rejects_a_resident_box_without_an_address_or_size():
    graph, (a, b, _) = chain()
    a.resident = True
    b.resident, b.footprint = True, 128
    violations = check_decisions(graph, HARDWARE)
    assert [(v.rule, v.subject) for v in violations] == [
        ("residency", "n0"),
        ("residency", "n1"),
    ]


def test_residency_rejects_an_address_on_a_box_that_is_not_resident():
    graph, (a, _, _) = chain()
    a.resident, a.offset = False, 0
    assert rules(check_decisions(graph, HARDWARE)) == ["residency"]


@pytest.mark.parametrize(
    ("offset", "footprint", "fits"),
    [(0, 1024, True), (896, 128, True), (896, 256, False), (-128, 128, False)],
)
def test_lx_fit_keeps_a_box_inside_the_card(offset, footprint, fits):
    graph, (a, _, _) = chain()
    placed(a, offset, footprint)
    assert (check_decisions(graph, HARDWARE) == []) is fits
    if not fits:
        assert rules(check_decisions(graph, HARDWARE)) == ["lx_fit"]


def test_lx_no_overlap_rejects_two_live_boxes_sharing_bytes():
    graph, (a, b, c) = chain()
    placed(a, 0, 256)
    placed(b, 128, 256)
    (violation,) = check_decisions(graph, HARDWARE)
    assert (violation.rule, violation.subject) == ("lx_no_overlap", "n1")
    assert "n0" in violation.detail


def test_lx_no_overlap_lets_boxes_that_are_never_live_together_share_bytes():
    graph, (a, b, c) = chain()
    placed(a, 0, 256)
    placed(c, 0, 256)
    assert check_decisions(graph, HARDWARE) == []


def test_lx_no_overlap_lets_an_in_place_pair_share_its_bytes():
    graph, (a, b, _) = chain()
    placed(a, 0)
    placed(b, 0)
    b.in_ports()[0].edge.in_place = True
    assert check_decisions(graph, HARDWARE) == []
    b.in_ports()[0].edge.in_place = False
    assert rules(check_decisions(graph, HARDWARE)) == ["lx_no_overlap"]


def test_lx_no_overlap_holds_an_input_from_its_first_read():
    graph = SpyreOptimizationGraph()
    early = graph.add(
        InputNode(name="early", layout=tiled_layout([4, 128]), out=OutPort())
    )
    late = graph.add(
        InputNode(name="late", layout=tiled_layout([4, 128]), out=OutPort())
    )
    port = InPort(name="in0", operand=0, index=sympy.Symbol("i"), source="late")
    consumer = graph.add(
        PointwiseNode(
            name="use",
            layout=tiled_layout([4, 128]),
            axes=(),
            out=OutPort(),
            inputs=(port,),
        )
    )
    graph.connect(late.out, port)
    placed(early, 0)
    placed(late, 0)
    early.live_from, early.live_until = 0, 1
    late.live_from = 2
    assert check_decisions(graph, HARDWARE) == []
    late.live_from = None
    assert rules(check_decisions(graph, HARDWARE)) == ["lx_no_overlap"]
    assert consumer.name == "use"


def test_a_live_until_holds_a_box_past_its_last_read():
    graph, (a, b, c) = chain()
    placed(a, 0)
    placed(c, 0)
    a.live_until = 2
    assert rules(check_decisions(graph, HARDWARE)) == ["lx_no_overlap"]


def handed_over():
    graph, (a, b, c) = chain()
    placed(a, 0)
    placed(b, 0)
    edge = b.in_ports()[0].edge
    edge.in_place = True
    return graph, a, b, edge


def test_in_place_accepts_a_clean_handover():
    graph, *_ = handed_over()
    assert check_decisions(graph, HARDWARE) == []


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(lambda a, b, e: setattr(b, "offset", 128), id="offset"),
        pytest.param(lambda a, b, e: setattr(b, "footprint", 256), id="footprint"),
        pytest.param(lambda a, b, e: setattr(b, "resident", None), id="residency"),
        pytest.param(
            lambda a, b, e: setattr(b, "layout", tiled_layout([4, 128], [1, 0])),
            id="layout",
        ),
        pytest.param(
            lambda a, b, e: setattr(e.dst, "index", sympy.Symbol("j")), id="index"
        ),
        pytest.param(lambda a, b, e: setattr(b, "live_from", 0), id="start"),
    ],
)
def test_in_place_rejects_a_handover_that_breaks_a_condition(spoil):
    graph, a, b, edge = handed_over()
    spoil(a, b, edge)
    assert "in_place" in rules(check_decisions(graph, HARDWARE))


def test_in_place_allows_at_most_one_edge_into_and_out_of_a_node():
    graph, (a, b, c) = chain()
    for node in (a, b, c):
        placed(node, 0)
    second = InPort(name="in1", operand=1, index=sympy.Symbol("i"), source="n0")
    c.inputs = (*c.inputs, second)
    second.node = c
    graph.connect(a.out, second)
    for port in (*b.in_ports(), *c.in_ports()):
        port.edge.in_place = True
    found = [v for v in check_decisions(graph, HARDWARE) if v.rule == "in_place"]
    assert any("into it" in v.detail for v in found)
    assert any("out of it" in v.detail for v in found)


def test_in_place_leaves_a_loop_carry_update_to_its_storage():
    graph, (storage, update, _) = chain()
    update.writes_into = storage
    placed(storage, 0)
    update.in_ports()[0].edge.in_place = True
    assert check_decisions(graph, HARDWARE) == []


def restickified():
    graph, (a, b, _) = chain()
    step = Restickify(
        name="r",
        pinned=True,
        position=0,
        layout=tiled_layout([4, 128], [1, 0]),
        read_stick_axis=REDUCED,
        write_stick_axis=ROWS,
    )
    graph.add_pinned_step(step)
    b.in_ports()[0].edge.steps.append(step)
    return graph, a, b, step


def test_restickify_where_stick_differs_accepts_a_changed_stick():
    graph, *_ = restickified()
    assert check_decisions(graph, HARDWARE) == []


def test_restickify_where_stick_differs_rejects_the_same_stick():
    graph, a, b, step = restickified()
    step.read_stick_axis = ROWS
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("restickify_where_stick_differs", "r")
    ]


def test_restickify_where_stick_differs_leaves_an_unknown_stick_alone():
    graph, a, b, step = restickified()
    step.write_stick_axis = None
    assert check_decisions(graph, HARDWARE) == []


def test_a_restickify_may_not_read_a_core_sliced_resident_source():
    graph, a, b, step = restickified()
    placed(a, 0, view=per_core_view(2))
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("steps_read_their_input", "r")
    ]
    a.view = per_core_view(1)
    assert check_decisions(graph, HARDWARE) == []


def test_a_restickify_that_slices_its_read_as_its_source_is_sliced_reads_locally():
    graph, a, b, step = restickified()
    placed(a, 0, view=per_core_view(2))
    step.read_view = per_core_view(4)
    assert rules(check_decisions(graph, HARDWARE)) == ["steps_read_their_input"]
    step.read_view = per_core_view(2)
    assert check_decisions(graph, HARDWARE) == []


def test_a_relayout_reads_only_a_resident_source():
    graph, (a, b, _) = chain()
    relayout = Relayout(position=0, view=per_core_view(2), resident=True, offset=512)
    relayout.footprint = 128
    b.in_ports()[0].edge.steps.append(relayout)
    assert [(v.rule, v.subject[:8]) for v in check_decisions(graph, HARDWARE)] == [
        ("steps_read_their_input", "Relayout")
    ]
    placed(a, 0, view=per_core_view(4))
    assert check_decisions(graph, HARDWARE) == []


def test_lx_no_overlap_times_a_relayout_by_the_restickify_that_reads_it():
    # The copy is read when the restickify runs, before the consumer writes, so the
    # consumer may take the copy's bytes; the restickify's own output may not.
    graph = SpyreOptimizationGraph()
    source = graph.add(
        InputNode(name="src", layout=tiled_layout([4, 128]), out=OutPort())
    )
    step = graph.add_pinned_step(
        Restickify(name="r", pinned=True, position=1, resident=True, offset=512)
    )
    port = InPort(name="in0", operand=0, index=sympy.Symbol("i"), source="src")
    consumer = graph.add(
        PointwiseNode(
            name="use",
            layout=tiled_layout([4, 128]),
            axes=(),
            out=OutPort(),
            inputs=(port,),
        )
    )
    relayout = Relayout(position=0, resident=True, offset=256, footprint=128)
    graph.connect(source.out, port).steps.extend([relayout, step])
    step.footprint = 128
    placed(source, 0)
    placed(consumer, 256)
    assert "lx_no_overlap" not in rules(check_decisions(graph, HARDWARE))
    step.offset, consumer.offset = 256, 768
    assert [
        (v.subject, "overlaps Relayout" in v.detail)
        for v in check_decisions(graph, HARDWARE)
        if v.rule == "lx_no_overlap"
    ] == [("r", True)]


def test_lx_no_overlap_reads_a_shared_relayouts_source_once():
    # One copy serves both consumers, filled before the first, so the first may
    # write over the source; it may not write over the copy the second still reads.
    graph = SpyreOptimizationGraph()
    source = graph.add(
        InputNode(name="src", layout=tiled_layout([4, 128]), out=OutPort())
    )
    consumers = []
    for name in ("first", "second"):
        port = InPort(name="in0", operand=0, index=sympy.Symbol("i"), source="src")
        consumers.append(
            graph.add(
                PointwiseNode(
                    name=name,
                    layout=tiled_layout([4, 128]),
                    axes=(),
                    out=OutPort(),
                    inputs=(port,),
                )
            )
        )
        graph.connect(source.out, port)
    relayout = Relayout(position=0, resident=True, offset=512, footprint=128)
    for consumer in consumers:
        consumer.in_ports()[0].edge.steps.append(relayout)
    first, second = consumers
    placed(source, 0)
    placed(first, 0)
    placed(second, 256)
    assert "lx_no_overlap" not in rules(check_decisions(graph, HARDWARE))
    first.offset = 512
    assert [
        (v.subject, "overlaps Relayout" in v.detail)
        for v in check_decisions(graph, HARDWARE)
        if v.rule == "lx_no_overlap"
    ] == [("first", True)]


def test_a_step_may_change_only_what_its_kind_names():
    graph, (a, b, _) = chain()
    placed(a, 0, view=per_core_view(2))
    relayout = Relayout(position=0, layout=tiled_layout([4, 128], [1, 0]))
    b.in_ports()[0].edge.steps.append(relayout)
    assert [v.detail for v in check_decisions(graph, HARDWARE)] == [
        "changes the layout"
    ]
    relayout.layout = None
    copy_out = CopyOut(position=1, view=per_core_view(4))
    b.in_ports()[0].edge.steps.append(copy_out)
    assert [v.detail for v in check_decisions(graph, HARDWARE)] == ["changes the view"]


def test_the_consumer_must_read_the_view_its_resident_source_holds():
    graph, (a, b, _) = chain()
    placed(a, 0, view=per_core_view(2))
    port = b.in_ports()[0]
    port.view = per_core_view(2)
    assert check_decisions(graph, HARDWARE) == []
    port.view = per_core_view(4)
    (violation,) = check_decisions(graph, HARDWARE)
    assert (violation.rule, violation.subject) == (
        "consumer_reads_the_edge_view",
        "n1.in0",
    )


def test_the_consumer_view_is_waived_when_a_copy_out_cuts_the_edge():
    graph, (a, b, _) = chain()
    placed(a, 0, view=per_core_view(2))
    port = b.in_ports()[0]
    port.view = per_core_view(4)
    port.edge.steps.append(CopyOut(position=0, resident=False))
    assert check_decisions(graph, HARDWARE) == []


def test_one_reduction_split_allows_a_single_reduction_axis_split():
    graph, (a, _, _) = chain()
    a.core_division = CoreDivision(((REDUCED, 2),))
    assert check_decisions(graph, HARDWARE) == []
    a.core_division = CoreDivision(((REDUCED, 2), (OTHER_REDUCED, 2)))
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("ONE_REDUCTION_SPLIT", "n0")
    ]
    off = dataclasses.replace(HARDWARE, rules=None)
    assert check_decisions(graph, off) == []


def test_tiles_off_stick_rejects_a_stick_dim_tile_of_unknown_size():
    graph, (a, _, _) = chain()
    a.stick = 1
    a.tiling = TileSpec((TileAxis(host_dim=0, count=2),))
    assert check_decisions(graph, HARDWARE) == []
    a.tiling = TileSpec((TileAxis(host_dim=1, count=2),))
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("TILES_OFF_STICK", "n0")
    ]
    a.tiling = TileSpec((TileAxis(host_dim=1, count=2, is_reduction=True),))
    assert check_decisions(graph, HARDWARE) == []
    a.tiling = TileSpec((TileAxis(host_dim=1, count=2),))
    a.loop_path = (0,)  # a for_each_tile loop tiles what the program says
    assert check_decisions(graph, HARDWARE) == []


@pytest.mark.parametrize(
    "extent, count, cuts",
    [(128, 2, False), (128, 4, True), (192, 2, True), (100, 3, True)],
)
def test_a_tile_on_the_stick_dim_holds_whole_sticks(extent, count, cuts):
    # The planner's tiling may divide the stick dim: an fp16 stick is 64 elements.
    graph, (a, _, _) = chain()
    columns = Axis(sympy.Symbol("d3"), sympy.Integer(extent))
    a.axes, a.stick = (ROWS, columns), 1
    a.out.axis_map.update({ROWS: 0, columns: 1})
    a.tiling = TileSpec((TileAxis(host_dim=1, count=count),))
    expected = ["TILES_OFF_STICK"] if cuts else []
    assert rules(check_decisions(graph, HARDWARE)) == expected


def test_a_resident_tile_that_is_copied_out_may_not_split_a_reduction():
    graph, (a, b, _) = chain()
    placed(a, 0)
    a.core_division = CoreDivision(((REDUCED, 2),))
    assert check_decisions(graph, HARDWARE) == []
    b.in_ports()[0].edge.steps.append(CopyOut(position=0, resident=False))
    assert [(v.rule, v.subject) for v in check_decisions(graph, HARDWARE)] == [
        ("RESIDENT_TILE_UNREDUCED", "n0")
    ]
    a.core_division = CoreDivision()
    assert check_decisions(graph, HARDWARE) == []


def test_a_copy_out_lives_in_hbm():
    graph, (_, b, _) = chain()
    copy_out = CopyOut(position=0, resident=True, offset=0, footprint=128)
    b.in_ports()[0].edge.steps.append(copy_out)
    assert "COPY_OUT_IN_HBM" in rules(check_decisions(graph, HARDWARE))
    copy_out.resident, copy_out.offset, copy_out.footprint = False, None, None
    assert check_decisions(graph, HARDWARE) == []


@pytest.mark.parametrize(
    ("axis", "use"),
    [
        (
            Optimization.CORE_SPLIT,
            lambda g, a, b: setattr(a, "core_division", CoreDivision(((ROWS, 2),))),
        ),
        (Optimization.LX_RESIDENCY, lambda g, a, b: placed(a, 0)),
        (
            Optimization.IN_PLACE,
            lambda g, a, b: setattr(b.in_ports()[0].edge, "in_place", True),
        ),
        (
            Optimization.COARSE_TILING,
            lambda g, a, b: setattr(a, "tiling", TileSpec((TileAxis(0, 2),))),
        ),
    ],
    ids=lambda value: getattr(value, "name", ""),
)
def test_a_card_without_an_optimization_rejects_a_plan_that_uses_it(axis, use):
    graph, (a, b, _) = chain()
    use(graph, a, b)
    off = dataclasses.replace(HARDWARE, optimizations=~axis)
    violations = check_decisions(graph, off)
    assert axis.name in {v.rule.removeprefix("optimization:") for v in violations}
    assert not any(
        v.rule.startswith("optimization:") for v in check_decisions(graph, HARDWARE)
    )


def test_a_card_without_prefetch_rejects_a_resident_graph_input():
    graph = SpyreOptimizationGraph()
    node = graph.add(InputNode(name="x", layout=tiled_layout([4, 128]), out=OutPort()))
    placed(node, 0)
    off = dataclasses.replace(HARDWARE, optimizations=~Optimization.PREFETCH)
    assert [v.rule for v in check_decisions(graph, off)] == ["optimization:PREFETCH"]
    assert check_decisions(graph, HARDWARE) == []


def test_a_violation_names_its_rule_subject_and_detail():
    violation = Violation("rule", "n0", "why")
    assert (violation.rule, violation.subject, violation.detail) == (
        "rule",
        "n0",
        "why",
    )


def lowering_of(*names):
    """A lowering that holds one op per name, in order: what ``read_back_allocation``
    reads of it to group the tiled ops."""
    return SimpleNamespace(
        operations=[
            SimpleNamespace(
                get_name=lambda name=name: name,
                get_operation_name=lambda name=name: f"op_{name}",
            )
            for name in names
        ],
        get_output_names=lambda: [],
    )


LOWERING = lowering_of()


def solved(name, address, size=130, **fields):
    return LifetimeBoundBuffer(name, size, [0, 1], address=address, **fields)


def test_read_back_decides_residency_address_footprint_and_view():
    graph, (a, b, _) = chain()
    view = per_core_view(2)
    read_back_allocation(
        graph,
        HARDWARE,
        LOWERING,
        [solved("n0", 256, lx_view=view), solved("n1", None)],
        [],
    )
    assert (a.resident, a.offset, a.footprint, a.view) == (True, 256, 256, view)
    assert (b.resident, b.offset, b.footprint) == (False, None, None)


def test_read_back_leaves_every_pinned_field_as_it_was():
    graph, (a, _, _) = chain()
    pinned_view = per_core_view(4)
    pinned_split = CoreDivision(((ROWS, 4),))
    pinned_tiling = TileSpec((TileAxis(0, 2),))
    a.resident, a.offset, a.footprint, a.view = False, 64, 32, pinned_view
    a.core_division, a.tiling = pinned_split, pinned_tiling
    buffer = CoreDivisionBuffer(
        "n0",
        512,
        [0, 1],
        address=0,
        lx_view=per_core_view(2),
        core_divisions=[CoreDivisionAndTiling({ROWS.symbol: 2})],
        chosen_division=0,
    )
    read_back_allocation(graph, HARDWARE, LOWERING, [buffer], [])
    assert (a.resident, a.offset, a.footprint) == (False, 64, 32)
    assert a.view is pinned_view
    assert a.core_division is pinned_split and a.tiling is pinned_tiling


def test_read_back_gives_a_node_the_chosen_division_and_its_per_core_footprint():
    graph, (a, _, _) = chain()
    division = CoreDivisionAndTiling(
        {ROWS.symbol: 2, REDUCED.symbol: 2}, frozenset({REDUCED.symbol})
    )
    buffer = CoreDivisionBuffer(
        "n0",
        1000,
        [0, 1],
        address=128,
        lx_view=per_core_view(2),
        core_divisions=[CoreDivisionAndTiling(), division],
        chosen_division=1,
    )
    read_back_allocation(graph, HARDWARE, LOWERING, [buffer], [])
    assert a.core_division == CoreDivision(((ROWS, 2), (REDUCED, 2)))
    assert a.footprint == 512
    assert a.tiling is not None and a.tiling.is_untiled


def test_read_back_marks_a_shared_address_at_a_one_tick_handover_as_in_place():
    graph, (a, b, c) = chain()
    parent = solved("n0", 0, size=128)
    parent.uses = [0, 1]
    child = LifetimeBoundBuffer("n1", 128, [1, 2], address=0, in_place_parents=["n0"])
    other = LifetimeBoundBuffer("n2", 128, [2, 3], address=128)
    read_back_allocation(graph, HARDWARE, LOWERING, [parent, child, other], [])
    edges = [e.in_place for e in graph.data_edges]
    assert edges == [True, False]


def test_read_back_does_not_mark_a_pair_that_got_different_addresses():
    graph, _ = chain(2)
    parent = solved("n0", 0, size=128)
    child = LifetimeBoundBuffer("n1", 128, [1, 2], address=128, in_place_parents=["n0"])
    read_back_allocation(graph, HARDWARE, LOWERING, [parent, child], [])
    assert [e.in_place for e in graph.data_edges] == [False]


def test_read_back_keeps_a_pinned_in_place_edge():
    graph, _ = chain(2)
    graph.data_edges[0].in_place = True
    read_back_allocation(graph, HARDWARE, LOWERING, [], [])
    assert graph.data_edges[0].in_place is True


def test_read_back_does_not_mark_an_edge_that_goes_through_a_copy_as_in_place():
    graph, _ = chain(2)
    parent = solved("n0", 0, size=128)
    child = LifetimeBoundBuffer("n1", 128, [1, 2], address=0, in_place_parents=["n0"])
    plan = LXRelayoutPlan(
        "n0",
        ("n1",),
        per_core_view(2),
        per_core_view(4),
        2,
        destination_footprint_bytes=128,
        destination_address=256,
    )
    read_back_allocation(graph, HARDWARE, LOWERING, [parent, child], [plan])
    (edge,) = graph.data_edges
    assert [type(step) for step in edge.steps] == [Relayout]
    assert edge.in_place is False


def test_the_message_of_a_rule_violation_lists_every_violation():
    violations = [Violation("a", "n0", "first"), Violation("b", "n1", "second")]
    message = str(RuleViolation(violations))
    assert "2 rule(s)" in message
    assert "a on n0: first" in message and "b on n1: second" in message


def test_lx_no_overlap_leaves_out_a_restickify_the_solve_tiled():
    graph = SpyreOptimizationGraph()
    source = graph.add(
        InputNode(name="src", layout=tiled_layout([4, 128]), out=OutPort())
    )
    step = graph.add_pinned_step(Restickify(name="r", pinned=True, position=1))
    port = InPort(name="in0", operand=0, index=sympy.Symbol("i"), source="src")
    node = PointwiseNode(
        name="use",
        layout=tiled_layout([4, 128]),
        axes=(),
        out=OutPort(),
        inputs=(port,),
    )
    graph.add(node)
    graph.connect(source.out, port).steps.append(step)
    placed(source, 0)
    placed(step, 0)
    assert "lx_no_overlap" in rules(check_decisions(graph, HARDWARE))
    step.tiling = TileSpec((TileAxis(0, 2),))
    assert "lx_no_overlap" not in rules(check_decisions(graph, HARDWARE))


def test_read_back_gives_a_restickify_the_tiling_the_solve_chose():
    graph, _ = chain(1)
    step = Restickify(name="r", pinned=True, position=1, axes=(ROWS,))
    graph.add_pinned_step(step)
    spec = TileSpec((TileAxis(0, 2),))
    buffer = CoreDivisionBuffer(
        "r",
        256,
        [0, 1],
        core_divisions=[CoreDivisionAndTiling(tiling=spec)],
        chosen_division=0,
    )
    read_back_allocation(graph, HARDWARE, lowering_of("n0", "r"), [buffer], [])
    assert step.tiling == spec


@pytest.mark.parametrize("axis", [ROWS, REDUCED], ids=["output", "reduction"])
def test_read_back_copies_out_an_output_tile_but_not_a_reduction_tile(axis):
    graph, (a, b) = chain(2)
    a.tiling = None
    spec = TileSpec((TileAxis(0, 2, is_reduction=axis.reduction),))
    buffer = CoreDivisionBuffer(
        "n0",
        256,
        [0, 1],
        core_divisions=[CoreDivisionAndTiling(tiling=spec)],
        chosen_division=0,
    )
    read_back_allocation(graph, HARDWARE, lowering_of("n0", "n1"), [buffer], [])
    steps = b.inputs[0].edge.steps
    assert [type(step) for step in steps] == ([] if axis.reduction else [CopyOut])


def test_read_back_refuses_to_drop_a_placement_the_graph_cannot_hold():
    graph, _ = chain(1)
    read_back_allocation(graph, HARDWARE, LOWERING, [solved("gone", None)], [])
    with pytest.raises(AssertionError, match="gone: placed in LX"):
        read_back_allocation(graph, HARDWARE, LOWERING, [solved("gone", 0)], [])
