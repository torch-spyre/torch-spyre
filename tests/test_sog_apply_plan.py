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

"""``apply_plan`` and its phases on small hand-built graphs and lowerings. No device
and no compile."""

import dataclasses
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import sympy
from torch._inductor import dependencies as inductor_deps
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivision
from torch_spyre._inductor.scratchpad.sog.apply_plan import (
    _assert_same_ops,
    _commit_divisions,
    _division_label,
    _name_copy_outs,
    _relayout_plans,
    apply_plan,
    first_free_address,
)
from torch_spyre._inductor.scratchpad.sog.check import RuleViolation, Violation
from torch_spyre._inductor.scratchpad.sog.graph import (
    Axis,
    InPort,
    OutPort,
    SpyreOptimizationGraph,
    WorkSplit,
)
from torch_spyre._inductor.scratchpad.sog.hardware import SPYRE_V1
from torch_spyre._inductor.scratchpad.sog.nodes import OpaqueNode, PointwiseNode
from torch_spyre._inductor.scratchpad.sog.decode_solution import _read_relayouts
from torch_spyre._inductor.scratchpad.sog.steps import CopyOut, Relayout, Restickify
from torch_spyre._inductor.work_division import _DEFERRED_WORK_DIVISION
from torch_spyre._inductor.wsr.loop_tiling_lowering import CUT_COPY_OF_ATTR

HARDWARE = dataclasses.replace(SPYRE_V1, cores=4, lx_bytes=1024)
ROWS = Axis(sympy.Symbol("d0"), sympy.Integer(8))
REDUCED = Axis(sympy.Symbol("d1"), sympy.Integer(8), reduction=True)


def chain(count=3, **fields):
    """``count`` pointwise nodes where node i reads node i-1."""
    graph = SpyreOptimizationGraph()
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
            **fields,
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
    graph, (a, b, c) = chain()
    view = PerCoreView((), (), num_cores=1)
    a.resident, a.offset, a.footprint, a.view = True, 1024, 128, view
    lowering = lowering_of(graph)
    with pytest.raises(RuleViolation) as caught:
        apply_plan(graph, lowering, HARDWARE)
    assert [v.rule for v in caught.value.violations] == ["lx_fit"]
    assert "lx_fit on n0" in str(caught.value)
    assert lowering.layouts["n0"].allocation == {}


def test_the_message_of_a_rule_violation_lists_every_violation():
    violations = [Violation("a", "n0", "first"), Violation("b", "n1", "second")]
    message = str(RuleViolation(violations))
    assert "2 rule(s)" in message
    assert "a on n0: first" in message and "b on n1: second" in message


def test_every_op_the_solve_divided_is_committed():
    graph, (first, second, _) = chain()
    first.work_split = WorkSplit(((ROWS, 2),))
    second.work_split = WorkSplit(((ROWS, 4),))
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


def test_a_pinned_division_is_committed_like_any_other():
    graph, (first, _, _) = chain()
    first.work_split = WorkSplit(((ROWS, 2),))
    lowering = lowering_of(graph)
    for op in lowering.operations:
        op.iteration_space_ownership = SimpleNamespace(work_slices={ROWS.symbol: 2})
    editor = MagicMock()
    _commit_divisions(graph, lowering, editor, {})
    assert [
        (call.args[0].name, call.args[1])
        for call in editor.commit_division.call_args_list
    ] == [("n0", {ROWS.symbol: 2})]


def test_a_cut_copy_takes_the_output_division_of_the_op_it_drains():
    graph, (source, _, _) = chain()
    source.work_split = WorkSplit(((ROWS, 2), (REDUCED, 4)))
    lowering = lowering_of(graph, deferred={"copy_of_n0"})
    copy = operation("copy_of_n0", reads=("n0",), iteration_space_ownership=None)
    lowering.operations.append(copy)
    editor = MagicMock()
    _commit_divisions(graph, lowering, editor, {"copy_of_n0": "n0"})
    ((op, splits),) = [call.args for call in editor.commit_division.call_args_list]
    assert (op, splits) == (copy, {ROWS.symbol: 2})


def test_a_relayout_step_shared_by_two_edges_makes_one_plan():
    graph, (source, first, second) = chain()
    # Both consumers read the source: rewire the second one's edge.
    second.inputs[0].edge.src.edges.remove(second.inputs[0].edge)
    graph.data_edges.remove(second.inputs[0].edge)
    second.inputs[0].edge = None
    second.inputs[0].source = "n0"
    other = graph.connect(source.out, second.inputs[0])
    source_view = PerCoreView(((0, 4),), ((0, sympy.Symbol("core_id")),), 4)
    destination_view = PerCoreView(((0, 2),), ((0, sympy.Symbol("core_id")),), 4)
    step = Relayout(
        resident=True,
        offset=512,
        footprint=128,
        view=destination_view,
        source_name="n0",
        consumer_names=("n1", "n2"),
        source_view=source_view,
        source_address=0,
        num_cores=4,
        source_footprint_bytes=64,
        destination_footprint_bytes=96,
    )
    graph.relayouts.append(step)
    first.inputs[0].edge.steps.append(step)
    other.steps.append(step)
    (plan,) = _relayout_plans(graph)
    assert plan == LXRelayoutPlan(
        "n0",
        ("n1", "n2"),
        source_view,
        destination_view,
        4,
        source_footprint_bytes=64,
        destination_footprint_bytes=96,
        source_address=0,
        destination_address=512,
    )


def test_a_relayout_into_a_restickify_no_node_reads_still_makes_its_plan():
    # The restickify writes a graph output, so no node reads it and no edge carries
    # it, nor the copy that comes before it.
    graph, _ = chain(1)
    graph.add_pinned_step(Restickify(name="r", pinned=True, footprint=0, position=1))
    plan = LXRelayoutPlan(
        "n0",
        ("r",),
        PerCoreView(((0, 4),), ((0, sympy.Symbol("core_id")),), 4),
        PerCoreView(((0, 2),), ((0, sympy.Symbol("core_id")),), 4),
        4,
        source_footprint_bytes=64,
        destination_footprint_bytes=96,
        source_address=0,
        destination_address=512,
    )
    _read_relayouts(graph, [plan], HARDWARE.alignment)
    assert not graph.data_edges
    assert _relayout_plans(graph) == [plan]


def test_each_copy_out_must_match_one_inserted_copy():
    graph, (source, consumer, _) = chain()
    step = CopyOut(resident=False, position=0)
    consumer.inputs[0].edge.steps.append(step)
    copy = operation("copy_of_n0", reads=("n0",), **{CUT_COPY_OF_ATTR: "n0"})
    # The fill and the combine a tiling adds are not cut copies.
    fill = operation("fill_n0")
    combine = operation("combine_n0", reads=("n0", "fill_n0"))
    assert _name_copy_outs(graph, [fill, copy, combine], []) == {"copy_of_n0": "n0"}
    assert step.name == "copy_of_n0"
    with pytest.raises(AssertionError, match="tiling inserted copies of"):
        _name_copy_outs(graph, [fill, combine], [])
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


@pytest.mark.parametrize(
    "factors",
    [(), ((ROWS, 4),), ((REDUCED, 2),), ((ROWS, 2), (REDUCED, 4))],
)
def test_the_division_label_is_the_one_a_core_division_prints(factors):
    division = CoreDivision(
        splits={axis.symbol: factor for axis, factor in factors},
        reduction_syms=frozenset(axis.symbol for axis, _ in factors if axis.reduction),
    )
    assert _division_label(WorkSplit(factors)) == division.label


@pytest.mark.parametrize(
    "occupied, size, expected",
    [
        ([], 128, 0),
        ([(0, 256)], 128, 256),
        ([(0, 256), (384, 512)], 128, 256),
        ([(0, 256), (320, 512)], 128, 512),
        ([(0, 900)], 128, None),
        ([(0, 100)], 128, 128),
        ([(0, 512), (512, 1024)], 1, None),
    ],
)
def test_the_first_free_address_is_the_lowest_aligned_one_that_fits(
    occupied, size, expected
):
    assert first_free_address(occupied, size, 1024, 128) == expected


def test_apply_plan_imports_no_solver_and_not_the_allocator():
    """The writer takes a decided graph: no solver and not the allocator come in
    with it. (``plan_solver`` does, through the work-division passes.)"""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import torch_spyre._inductor.scratchpad.sog.apply_plan\n"
        "banned = ('ortools', 'torch_spyre._inductor.scratchpad.allocator',\n"
        "          'torch_spyre._inductor.scratchpad.sa_cooptimizer',\n"
        "          'torch_spyre._inductor.scratchpad.firstfit_bestfit_solver',\n"
        "          'torch_spyre._inductor.scratchpad.firstfit_solver',\n"
        "          'torch_spyre._inductor.scratchpad.sog.ortools_family')\n"
        "print(sorted(m for m in sys.modules if m.startswith(banned)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )
    assert out.stdout.strip().splitlines()[-1] == "[]"
