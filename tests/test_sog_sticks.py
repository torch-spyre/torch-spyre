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

"""The builder with the stick left to the solve, and ``apply_plan`` writing the sticks
the solve chose and the restickifies it placed, over small hand-made IR. No device and
no compile."""

import pytest
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import StorageBox, TensorBox
from torch._inductor.virtualized import V

from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.insert_restickify import _fixed_tiled
from torch_spyre._inductor.scratchpad.sog.apply_plan import (
    _insert_restickify_steps,
    _write_sticks,
)
from torch_spyre._inductor.scratchpad.sog.builder import Builder
from torch_spyre._inductor.scratchpad.sog.division_menus import DivisionMenus
from torch_spyre._inductor.scratchpad.sog.hardware import SPYRE_V1
from torch_spyre._inductor.scratchpad.sog.keep_pre_solve import (
    keep_pre_solve_decisions,
)
from torch_spyre._inductor.scratchpad.sog.nodes import stick_host_dim
from torch_spyre._inductor.scratchpad.sog.steps import Restickify
from test_sog_pinned_sticks import (
    SHAPE,
    copy_of,
    loader_of,
    operations,
    stick_on_dim_0,
    tiled_layout,
)
from test_spyre_optimization_graph import IrBuilder


@pytest.fixture
def ir():
    with V.set_graph_handler(GraphLowering(fx.symbolic_trace(lambda: None))):
        yield IrBuilder()


@pytest.fixture
def lowering(ir):
    """a -> r (restickify) -> c -> d -> out, and an untouched e = a + b -> out2."""
    _, load_a = ir.input_buffer("a", SHAPE)
    _, load_b = ir.input_buffer("b", SHAPE)
    restickify = copy_of(ir, "r", load_a, stick_on_dim_0())
    reader = copy_of(ir, "c", loader_of(restickify), stick_on_dim_0())
    later = copy_of(ir, "d", loader_of(reader), stick_on_dim_0())
    other = ir.pointwise("e", SHAPE, lambda i: load_a(i) + load_b(i))
    result = copy_of(ir, "out", loader_of(other), tiled_layout(SHAPE))
    operations(restickify, reader, later, other, result)
    V.graph.graph_outputs = [TensorBox(StorageBox(result))]
    return V.graph


def sticks(graph):
    return {node.name: node.stick for node in graph.nodes}


def test_with_the_flag_off_every_node_keeps_the_stick_its_layout_has(lowering):
    graph = Builder(SPYRE_V1).build(lowering)
    assert sticks(graph) == {"a": 1, "b": 1, "c": 0, "d": 0, "e": 1, "out": 1}


def test_with_the_flag_on_only_the_ops_no_layout_pass_touched_are_left_open(lowering):
    graph = Builder(SPYRE_V1).build(lowering, solve_sticks=True)
    assert sticks(graph) == {
        "a": 1,  # a graph input arrives with its stick
        "b": 1,
        "c": 0,  # reads a restickify
        "d": None,
        "e": None,
        "out": 1,  # a graph output: its layout is already reported to the caller
    }


def test_with_the_flag_on_a_pre_pass_restickify_stays_a_pinned_step_with_no_position(
    lowering,
):
    pinned = [
        step
        for step in Builder(SPYRE_V1).build(lowering, solve_sticks=True).order
        if isinstance(step, Restickify)
    ]
    assert [(step.name, step.pinned, step.position) for step in pinned] == [
        ("r", True, None)
    ]
    placed = Builder(SPYRE_V1).build(lowering).order
    assert [s.position for s in placed if isinstance(s, Restickify)] == [0]


def test_an_open_node_records_the_facts_of_its_layout_under_each_stick_it_may_take(
    lowering,
):
    graph = Builder(SPYRE_V1).build(lowering, solve_sticks=True)
    by_name = {node.name: node for node in graph.nodes}
    assert set(by_name["e"].out.facts_by_stick) == {0, 1}
    assert by_name["c"].out.facts_by_stick is None
    (read,) = by_name["out"].in_ports()
    assert read.facts_by_stick == by_name["e"].out.facts_by_stick
    (pinned_read,) = by_name["c"].in_ports()
    assert pinned_read.facts_by_stick is None


def test_keeping_the_pre_solve_decisions_gives_an_open_node_its_layouts_stick(
    lowering,
):
    graph = Builder(SPYRE_V1).build(lowering, solve_sticks=True)
    keep_pre_solve_decisions(graph)
    assert sticks(graph) == {"a": 1, "b": 1, "c": 0, "d": 0, "e": 1, "out": 1}
    assert all(
        step.position is not None
        for step in graph.order
        if isinstance(step, Restickify)
    )


def solved_graph(lowering):
    graph = Builder(SPYRE_V1).build(lowering, solve_sticks=True)
    keep_pre_solve_decisions(graph)
    return graph, {node.name: node for node in graph.nodes}


def op_named(lowering, name):
    return next(op for op in lowering.operations if op.get_name() == name)


class RecordingEditor:
    """Stands in for the ``GraphEditor``: builds the restickify op by hand."""

    def __init__(self, ir):
        self.ir = ir
        self.calls = []

    def insert_restickify(self, consumer, source_name, dep_index, occurrence, layout):
        self.calls.append((consumer.get_name(), source_name, dep_index, occurrence))
        source = V.graph.get_buffer(source_name)
        return copy_of(
            self.ir, f"restickify{len(self.calls)}", loader_of(source), layout
        )


def test_a_node_left_on_its_stick_keeps_the_layout_object_it_has(lowering):
    graph, nodes = solved_graph(lowering)
    before = {name: op_named(lowering, name).layout for name in ("d", "e")}
    _write_sticks(graph, lowering)
    assert {name: op_named(lowering, name).layout for name in before} == before
    assert all(op_named(lowering, name).layout is before[name] for name in before)


def place_restickifies(nodes, *names):
    """A restickify step on every edge into each named node; the steps by node."""
    placed = {}
    for name in names:
        placed[name] = []
        for port in nodes[name].in_ports():
            step = Restickify(footprint=0, position=0)
            port.edge.steps.append(step)
            placed[name].append(step)
    return placed


def test_a_moved_stick_that_its_inputs_cannot_be_read_without_a_restickify_is_refused(
    lowering,
):
    graph, nodes = solved_graph(lowering)
    nodes["e"].stick = 0
    with pytest.raises(Unsupported, match="placed no restickify"):
        _write_sticks(graph, lowering)


def test_a_restickify_the_chosen_stick_does_not_need_is_refused(lowering):
    graph, nodes = solved_graph(lowering)
    place_restickifies(nodes, "d")
    with pytest.raises(Unsupported, match="accepts"):
        _write_sticks(graph, lowering)


def test_a_node_the_solve_moved_gets_a_layout_with_that_stick_and_its_restickifies_theirs(
    lowering,
):
    graph, nodes = solved_graph(lowering)
    nodes["e"].stick = 0
    nodes["out"].stick = 0
    placed = place_restickifies(nodes, "e")
    _write_sticks(graph, lowering)
    assert stick_host_dim(op_named(lowering, "e").layout) == 0
    assert nodes["e"].layout is op_named(lowering, "e").layout
    assert [stick_host_dim(step.layout) for step in placed["e"]] == [0, 0]
    assert stick_host_dim(op_named(lowering, "out").layout) == 0


def test_a_restickify_the_solve_gave_a_layout_decides_what_its_consumer_can_take(
    lowering,
):
    graph, nodes = solved_graph(lowering)
    nodes["e"].stick = 0
    placed = place_restickifies(nodes, "e", "out")
    for step in placed["e"]:
        step.layout = stick_on_dim_0()
    (to_out,) = placed["out"]
    to_out.layout = _fixed_tiled(
        op_named(lowering, "e").layout, tiled_layout(SHAPE).device_layout
    )
    _write_sticks(graph, lowering)
    assert stick_host_dim(op_named(lowering, "out").layout) == 1


def test_a_placed_restickify_that_writes_another_layout_than_the_consumer_reads_is_refused(
    lowering,
):
    graph, nodes = solved_graph(lowering)
    nodes["e"].stick = 0
    placed = place_restickifies(nodes, "e")
    for step in placed["e"]:
        step.layout = tiled_layout(SHAPE)
    with pytest.raises(Unsupported, match="other than the one"):
        _write_sticks(graph, lowering)


def test_each_placed_restickify_becomes_an_op_just_before_the_op_that_reads_it(
    ir, lowering
):
    graph, nodes = solved_graph(lowering)
    nodes["e"].stick = 0
    nodes["out"].stick = 0
    placed = place_restickifies(nodes, "e")
    _write_sticks(graph, lowering)

    editor = RecordingEditor(ir)
    _insert_restickify_steps(graph, lowering, editor)
    assert [(call[0], call[1], call[3]) for call in editor.calls] == [
        ("e", "a", 0),
        ("e", "b", 0),
    ]
    assert [step.pinned for step in placed["e"]] == [True, True]
    assert all(
        step.read_stick_axis is not None and step.write_stick_axis is not None
        for step in placed["e"]
    )
    assert graph.step(placed["e"][-1]) + 1 == graph.step(nodes["e"])
    assert [step.name for step in placed["e"]] == ["restickify1", "restickify2"]


def test_a_restickify_placed_beside_one_already_in_the_program_is_refused(lowering):
    graph, nodes = solved_graph(lowering)
    place_restickifies(nodes, "c")
    with pytest.raises(Unsupported, match="beside one already"):
        _insert_restickify_steps(graph, lowering, editor=None)


def test_a_restickify_is_inserted_where_every_work_division_is_pinned(ir, lowering):
    menus = DivisionMenus(tilings_from_menu=False, pin_all=True)
    graph = Builder(SPYRE_V1).build(lowering, menus=menus, solve_sticks=True)
    keep_pre_solve_decisions(graph)
    nodes = {node.name: node for node in graph.nodes}
    pinned = nodes["e"].work_split
    nodes["e"].stick = 0
    nodes["out"].stick = 0
    placed = place_restickifies(nodes, "e")
    _write_sticks(graph, lowering)

    _insert_restickify_steps(graph, lowering, RecordingEditor(ir))
    assert [step.pinned for step in placed["e"]] == [True, True]
    assert graph.step(placed["e"][-1]) + 1 == graph.step(nodes["e"])
    assert nodes["e"].work_split == pinned
