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

import pytest
import sympy
from torch._inductor import dependencies as inductor_deps
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.optimizer.apply_plan import apply_plan
from torch_spyre._inductor.optimizer.check import RuleViolation
from torch_spyre._inductor.optimizer.graph import (
    Axis,
    InPort,
    OutPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.nodes import PointwiseNode
from torch_spyre._inductor.optimizer.read_back_allocation import (
    read_back_allocation,
)
from torch_spyre._inductor.optimizer.steps import Restickify

HARDWARE = dataclasses.replace(SPYRE_V1, cores=4, lx_bytes=1024)
ROWS = Axis(sympy.Symbol("d0"), sympy.Integer(8))
LOWERING = SimpleNamespace(operations=[], get_output_names=lambda: [])


def chain(count=3):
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
            axes=(ROWS,),
            out=OutPort(index=sympy.Symbol("i")),
            inputs=ports if i else (),
        )
        nodes.append(graph.add(node))
        if i:
            graph.connect(nodes[i - 1].out, ports[0])
    return graph, nodes


def operation(name, reads=()):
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
    )


def lowering_of(graph):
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
    return SimpleNamespace(
        operations=ops,
        graph=object(),
        graph_input_names=[],
        graph_outputs=[],
        get_output_names=lambda: [],
        get_buffer=buffers.get,
        layouts=layouts,
    )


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


def test_read_back_records_the_handoff_and_the_staged_drain_on_the_node():
    graph, (a, b, _) = chain()
    read_back_allocation(
        graph,
        HARDWARE,
        LOWERING,
        [],
        [],
        handoffs={"n0": "n1"},
        collective_stages={"n1": (operation("all_reduce"), operation("wait"))},
    )
    assert (a.handoff_child, b.handoff_child) == ("n1", None)
    assert (a.drain_readers, b.drain_readers) == ((), ("all_reduce", "wait"))
