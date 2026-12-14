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

"""``apply_plan`` and its parts on small hand-built graphs and lowerings. No device
and no compile."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import sympy
from torch._inductor import dependencies as inductor_deps
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.optimizer import apply_plan as apply_plan_module
from torch_spyre._inductor.optimizer.apply_plan import (
    _commit_divisions,
    apply_plan,
)
from torch_spyre._inductor.optimizer.check import RuleViolation
from torch_spyre._inductor.optimizer.graph import (
    InPort,
    OutPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.work_division import Axis, CoreDivision
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.nodes import OpaqueNode, PointwiseNode
from torch_spyre._inductor.optimizer.read_back_allocation import (
    read_back_allocation,
)
from torch_spyre._inductor.optimizer.steps import Restickify
from torch_spyre._inductor.work_division import _DEFERRED_WORK_DIVISION
from torch_spyre._inductor.wsr.loop_tiling_lowering import CUT_COPY_OF_ATTR

HARDWARE = dataclasses.replace(SPYRE_V1, cores=4, lx_bytes=1024)
ROWS = Axis(sympy.Symbol("d0"), sympy.Integer(8))
REDUCED = Axis(sympy.Symbol("d1"), sympy.Integer(8), reduction=True)
LOWERING = SimpleNamespace(operations=[], get_output_names=lambda: [])


def chain(count=3):
    """``count`` pointwise nodes where node i reads node i-1."""
    # A fixed division: apply_plan writes no views and stages nothing.
    graph = SpyreOptimizationGraph(division_is_fixed=True)
    nodes = []
    for i in range(count):
        ports = (
            InPort(name="in0", operand=0, index=sympy.Symbol("i"), source=f"n{i - 1}"),
        )
        node = PointwiseNode(
            name=f"n{i}",
            layout=None,
            axes=(ROWS, REDUCED),
            out=OutPort(index=sympy.Symbol("i")),
            inputs=ports if i else (),
        )
        nodes.append(graph.add(node))
        if i:
            graph.connect(nodes[i - 1].out, ports[0])
    return graph, nodes


def operation(name, reads=(), **attrs):
    deps = inductor_deps.ReadWrites(
        OrderedSet(inductor_deps.MemoryDep(n, sympy.S.Zero, (), ()) for n in reads),
        OrderedSet([inductor_deps.MemoryDep(name, sympy.S.Zero, (), ())]),
        OrderedSet(),
    )
    return SimpleNamespace(
        name=name,
        get_name=lambda: name,
        get_read_writes=lambda: deps,
        get_mutation_names=lambda: [],
        origins=(),
        **attrs,
    )


def lowering_of(graph, *, deferred=()):
    """A lowering with one op per node of ``graph``, each reading the one before."""
    ops = [
        operation(n.name, reads=(f"n{i - 1}",) * bool(i))
        for i, n in enumerate(graph.nodes)
    ]
    layouts = {op.name: SimpleNamespace(allocation={}, lx_view=None) for op in ops}
    buffers = {
        op.name: SimpleNamespace(get_layout=lambda name=op.name: layouts[name])
        for op in ops
    }
    lowering = SimpleNamespace(
        operations=ops,
        graph=object(),
        graph_input_names=[],
        graph_outputs=[],
        get_output_names=lambda: [],
        get_buffer=buffers.get,
        layouts=layouts,
    )
    setattr(lowering, _DEFERRED_WORK_DIVISION, set(deferred))
    return lowering


def test_apply_plan_writes_each_resident_nodes_offset_and_view():
    graph, (a, b, c) = chain()
    view = PerCoreView((), (), num_cores=1)
    a.resident, a.offset, a.footprint, a.view = True, 0, 128, view
    b.resident, c.resident = False, False
    lowering = lowering_of(graph)
    apply_plan(graph, lowering, HARDWARE, {})
    assert lowering.layouts["n0"].allocation == {"lx": 0}
    assert lowering.layouts["n0"].lx_view is view
    assert lowering.layouts["n1"].allocation == {}


def test_a_plan_that_breaks_a_rule_raises_and_writes_nothing():
    graph, (a, _, _) = chain()
    view = PerCoreView((), (), num_cores=1)
    a.resident, a.offset, a.footprint, a.view = True, 1024, 128, view
    lowering = lowering_of(graph)
    with pytest.raises(RuleViolation) as caught:
        apply_plan(graph, lowering, HARDWARE, {})
    assert [v.rule for v in caught.value.violations] == ["lx_fit"]
    assert lowering.layouts["n0"].allocation == {}


def test_every_op_the_solve_divided_is_committed():
    graph, (first, second, _) = chain()
    graph.division_is_fixed = False
    first.core_division = CoreDivision(((ROWS, 2),))
    second.core_division = CoreDivision(((ROWS, 4),))
    lowering = lowering_of(graph, deferred={"n1"})
    for op in lowering.operations:
        op.iteration_space_ownership = None
    editor = MagicMock()
    _commit_divisions(graph, lowering, editor, {})
    assert [
        (call.args[0].name, call.args[1])
        for call in editor.commit_division.call_args_list
    ] == [("n0", {ROWS.symbol: 2}), ("n1", {ROWS.symbol: 4})]
    assert getattr(lowering, _DEFERRED_WORK_DIVISION) == set()
    editor.divide_deferred_ops.assert_called_once_with()


def test_an_op_the_graph_does_not_model_is_committed_the_division_it_was_given():
    graph, _ = chain(count=1)
    graph.division_is_fixed = False
    graph.add(OpaqueNode(name="n9", layout=None, inputs=(), out=None))
    opaque = graph.nodes[-1]
    opaque.division = {ROWS.symbol: 4, REDUCED.symbol: 1}
    lowering = lowering_of(graph, deferred={"n9"})
    lowering.operations.append(operation("n9", iteration_space_ownership=None))
    editor = MagicMock()
    _commit_divisions(graph, lowering, editor, {})
    assert [
        (c.args[0].name, c.args[1]) for c in editor.commit_division.call_args_list
    ] == [("n9", {ROWS.symbol: 4, REDUCED.symbol: 1})]


def test_an_allocator_that_keeps_the_committed_division_commits_none():
    graph, (first, _, _) = chain()
    first.core_division = CoreDivision(((ROWS, 2),))
    lowering = lowering_of(graph)
    editor = MagicMock()
    _commit_divisions(graph, lowering, editor, {})
    editor.commit_division.assert_not_called()


@pytest.mark.parametrize("reads", [("n0",), ("n0", "accum")], ids=["copy", "combine"])
def test_a_cut_copy_takes_the_output_division_of_the_op_it_drains(reads):
    # A K tiling's combine also reads the accumulator, which the tiling added too.
    graph, (source, _, _) = chain()
    source.core_division = CoreDivision(((ROWS, 2), (REDUCED, 4)))
    lowering = lowering_of(graph, deferred={"copy_of_n0"})
    copy = operation("copy_of_n0", reads=reads, iteration_space_ownership=None)
    lowering.operations.append(copy)
    editor = MagicMock()
    _commit_divisions(graph, lowering, editor, {"copy_of_n0": "n0"})
    ((op, splits),) = [call.args for call in editor.commit_division.call_args_list]
    assert (op, splits) == (copy, {ROWS.symbol: 2})


def test_a_copy_the_graph_planned_keeps_its_own_division(monkeypatch):
    # The planner tiles some groups before the solve, so the solve planned their copies.
    graph, (source, _, _) = chain()
    source.core_division = CoreDivision(((ROWS, 2),))
    lowering = lowering_of(graph, deferred={"n1"})
    setattr(lowering.operations[1], CUT_COPY_OF_ATTR, "n0")
    editor = MagicMock()
    monkeypatch.setattr(apply_plan_module, "GraphEditor", lambda lowering: editor)
    apply_plan(graph, lowering, HARDWARE, {})
    editor.commit_division.assert_not_called()


def relayout_plan(*consumers):
    return LXRelayoutPlan(
        "n0",
        consumers,
        PerCoreView(((0, 4),), ((0, sympy.Symbol("core_id")),), 4),
        PerCoreView(((0, 2),), ((0, sympy.Symbol("core_id")),), 4),
        4,
        source_footprint_bytes=64,
        destination_footprint_bytes=96,
        source_address=0,
        destination_address=512,
    )


def test_a_relayout_that_serves_two_consumers_is_held_once_with_its_plan():
    graph, (source, first, second) = chain()
    # Both consumers read the source: rewire the second one's edge.
    second.inputs[0].edge.src.edges.remove(second.inputs[0].edge)
    graph.data_edges.remove(second.inputs[0].edge)
    second.inputs[0].edge = None
    second.inputs[0].source = "n0"
    other = graph.connect(source.out, second.inputs[0])
    plan = relayout_plan("n1", "n2")
    read_back_allocation(graph, HARDWARE, LOWERING, [], [plan])
    (step,) = graph.relayouts
    assert step.plan is plan
    assert first.inputs[0].edge.steps == [step] and other.steps == [step]


def test_a_relayout_into_a_restickify_no_node_reads_is_still_held():
    # The restickify writes a graph output, so no node reads it and no edge carries
    # it, nor the copy that comes before it.
    graph, _ = chain(1)
    graph.add_pinned_step(Restickify(name="r", pinned=True, footprint=0, position=1))
    plan = relayout_plan("r")
    read_back_allocation(graph, HARDWARE, LOWERING, [], [plan])
    assert not graph.data_edges
    assert [step.plan for step in graph.relayouts] == [plan]


def test_read_back_records_the_in_place_handoff_on_the_input():
    graph, (a, b, _) = chain()
    read_back_allocation(graph, HARDWARE, LOWERING, [], [], handoffs={"n0": "n1"})
    assert (a.handoff_child, b.handoff_child) == ("n1", None)
