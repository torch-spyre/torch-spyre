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
from torch._inductor.ir import ComputedBuffer, Pointwise
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.optimizer import apply_plan as apply_plan_module
from torch_spyre._inductor.optimizer.apply_plan import (
    _apply_tilings,
    _assert_same_ops,
    _commit_divisions,
    _name_copy_outs,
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
    _read_cuts,
    read_back_allocation,
)
from torch_spyre._inductor.optimizer.steps import CopyOut, Restickify
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec
from torch_spyre._inductor.work_division import (
    _DEFERRED_WORK_DIVISION,
    deferred_work_division,
)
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


def test_a_graph_built_from_another_lowering_is_refused():
    graph, _ = chain()
    lowering = lowering_of(graph)
    _assert_same_ops(graph, lowering)
    lowering.operations.reverse()
    with pytest.raises(AssertionError, match="not built from this lowering"):
        _assert_same_ops(graph, lowering)
    lowering.operations.reverse()
    lowering.operations.append(operation("inserted"))
    with pytest.raises(AssertionError, match="inserted"):
        _assert_same_ops(graph, lowering)


def test_apply_plan_writes_each_resident_nodes_offset_and_view():
    graph, (a, b, c) = chain()
    view = PerCoreView((), (), num_cores=1)
    a.resident, a.offset, a.footprint, a.view = True, 0, 128, view
    b.resident, c.resident = False, False
    lowering = lowering_of(graph)
    apply_plan(graph, lowering, HARDWARE)
    assert lowering.layouts["n0"].allocation == {"lx": 0}
    assert lowering.layouts["n0"].lx_view is view
    assert lowering.layouts["n1"].allocation == {}


def test_a_plan_that_breaks_a_rule_raises_and_writes_nothing():
    graph, (a, _, _) = chain()
    view = PerCoreView((), (), num_cores=1)
    a.resident, a.offset, a.footprint, a.view = True, 1024, 128, view
    lowering = lowering_of(graph)
    with pytest.raises(RuleViolation) as caught:
        apply_plan(graph, lowering, HARDWARE)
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
    apply_plan(graph, lowering, HARDWARE)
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


def test_each_copy_out_must_match_one_inserted_copy():
    graph, (source, consumer, _) = chain()
    step = CopyOut(resident=False, position=0)
    consumer.inputs[0].edge.steps.append(step)
    copy = operation("copy_of_n0", reads=("n0",), **{CUT_COPY_OF_ATTR: "n0"})
    # An op the tiling adds that names no op it drains is not a cut copy.
    fill = operation("fill_n1")
    assert _name_copy_outs(graph, [fill, copy], []) == {"copy_of_n0": "n0"}
    assert step.name == "copy_of_n0"
    with pytest.raises(AssertionError, match="tiling inserted copies of"):
        _name_copy_outs(graph, [fill], [])
    with pytest.raises(AssertionError, match="two cut copies"):
        _name_copy_outs(
            graph,
            [copy, operation("again", reads=("n0",), **{CUT_COPY_OF_ATTR: "n0"})],
            [],
        )


def test_a_copy_with_no_step_is_a_graph_output_with_no_crossing_edge():
    graph, _ = chain()
    copy = operation("copy_of_n2", reads=("n2",), **{CUT_COPY_OF_ATTR: "n2"})
    assert _name_copy_outs(graph, [copy], ["n2"]) == {"copy_of_n2": "n2"}
    with pytest.raises(AssertionError, match="does not copy out"):
        _name_copy_outs(graph, [copy], [])
    # A restickify no node reads is on no edge, and may be what the copy feeds.
    graph.add_pinned_step(Restickify(name="r", pinned=True, position=1))
    assert _name_copy_outs(graph, [copy], []) == {"copy_of_n2": "n2"}


def test_the_copy_of_a_tiled_restickify_needs_no_step():
    graph, _ = chain(1)
    spec = TileSpec((TileAxis(host_dim=0, count=2),))
    step = Restickify(name="r", pinned=True, position=1, tiling=spec)
    graph.add_pinned_step(step)
    # Every restickify on an edge, so none is dangling.
    graph.data_edges.append(SimpleNamespace(steps=[step], src=None))
    copy = operation("copy_of_r", reads=("r",), **{CUT_COPY_OF_ATTR: "r"})
    assert _name_copy_outs(graph, [copy], []) == {"copy_of_r": "r"}
    step.tiling = TileSpec()
    with pytest.raises(AssertionError, match="does not copy out"):
        _name_copy_outs(graph, [copy], [])


def test_the_combine_of_a_reduction_tiling_needs_no_step():
    # It drains the tile into the accumulator, so the graph copies nothing out.
    graph, (source, _, _) = chain()
    combine = operation("combine_n0", reads=("n0", "accum"), **{CUT_COPY_OF_ATTR: "n0"})
    source.tiling = TileSpec((TileAxis(host_dim=0, count=2, is_reduction=True),))
    assert _name_copy_outs(graph, [combine], []) == {"combine_n0": "n0"}
    source.tiling = TileSpec((TileAxis(host_dim=0, count=2),))
    with pytest.raises(AssertionError, match="does not copy out"):
        _name_copy_outs(graph, [combine], [])


def test_the_fill_of_a_reduction_tiling_is_left_to_work_division(monkeypatch):
    # The fill runs before the loop. The combine runs in it, and takes a split from
    # the plan.
    graph, (source, _, _) = chain()
    source.tiling = TileSpec((TileAxis(host_dim=0, count=2, is_reduction=True),))
    lowering = lowering_of(graph)
    for op in lowering.operations:
        op.get_operation_name = op.get_name

    def added(name, **attrs):
        op = MagicMock(spec=ComputedBuffer, data=MagicMock(spec=Pointwise), **attrs)
        op.get_name.return_value = name
        return op

    fill = added("fill_n0")
    combine = added("combine_n0", **{CUT_COPY_OF_ATTR: "n0"})
    monkeypatch.setattr(
        apply_plan_module,
        "apply_tilings",
        lambda choices, lowering: lowering.operations.extend([fill, combine]),
    )
    monkeypatch.setattr(apply_plan_module, "is_looped", lambda op: op is combine)
    assert _apply_tilings(graph, lowering) == {"combine_n0": "n0"}
    assert deferred_work_division(lowering) == {"fill_n0"}


@pytest.mark.parametrize("same_group", [True, False])
def test_a_producer_copies_out_when_its_first_reader_leaves_its_loop_group(
    same_group,
):
    """A restickify on the edge reads the producer's value, not the node at the
    edge's end."""
    spec = TileSpec((TileAxis(host_dim=0, count=2),))
    graph, (producer, consumer) = chain(2)
    producer.tiling = spec
    step = Restickify(name="r", pinned=True, position=0)
    consumer.inputs[0].edge.steps.append(step)
    group_of = {"n0": 0, "r": 0 if same_group else 1, "n1": 1}
    _read_cuts(graph, {"n0"}, set(), group_of)
    copied = [s for s in consumer.inputs[0].edge.steps if isinstance(s, CopyOut)]
    assert len(copied) == (0 if same_group else 1)
