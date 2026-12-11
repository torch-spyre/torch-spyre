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

"""The optimization-graph builder on real compiles.

Each test compiles the smallest program that shows one thing the builder reads off
the ``GraphLowering``, and looks at the graph ``Builder.build`` made for it. The graph
is captured by wrapping ``Builder.build``, so the compile runs as in production.
"""

import dataclasses

import pytest
import torch
import torch.nn.functional as F
from torch._inductor import config as inductor_config

from torch_spyre._inductor import config as ts_config
from torch_spyre._inductor.scratchpad.sog.builder import Builder
from torch_spyre._inductor.scratchpad.sa_cooptimizer import SAFamily
from torch_spyre._inductor.scratchpad.sog.ortools_family import OrToolsFamily
from torch_spyre._inductor.scratchpad.sog.nodes import (
    ComputeNode,
    GatherNode,
    InputNode,
    MatmulNode,
    OpaqueNode,
    PointwiseNode,
    ReductionNode,
    ScatterNode,
)
from torch_spyre._inductor.scratchpad.sog.steps import Restickify
from torch_spyre._inductor.work_division import deferred_work_division

from for_each_tile_fixtures import split_k_fn
from utils_inductor import DEVICE

HALF = torch.float16


@dataclasses.dataclass
class Build:
    """What one compile handed the builder, and the lowering as it stood around it."""

    graph: object
    lowering: object
    before: tuple
    after: tuple
    deferred: frozenset
    deferred_after: frozenset

    def kinds(self):
        return [type(entry).__name__ for entry in self.graph.order]

    def node(self, node_class):
        (found,) = [n for n in self.graph.nodes if type(n) is node_class]
        return found

    def edges(self):
        """Every edge as (producer index, consumer index, port name) in ``order``."""
        graph = self.graph
        return [
            (graph.step(e.src.node), graph.step(e.dst.node), e.dst.name)
            for e in graph.data_edges
        ]


def snapshot(lowering):
    """What a build must leave alone: each op's name, class, layout and ownership."""
    return tuple(
        (
            op.get_name(),
            type(op).__name__,
            str(op.maybe_get_layout()),
            str(getattr(op, "iteration_space_ownership", None)),
        )
        for op in lowering.operations
    )


@pytest.fixture
def builds(monkeypatch):
    recorded = []
    build = Builder.build

    def recording_build(self, lowering, **kwargs):
        before = snapshot(lowering)
        deferred = frozenset(deferred_work_division(lowering))
        graph = build(self, lowering, **kwargs)
        recorded.append(
            Build(
                graph,
                lowering,
                before,
                snapshot(lowering),
                deferred,
                frozenset(deferred_work_division(lowering)),
            )
        )
        return graph

    monkeypatch.setattr(Builder, "build", recording_build)
    # The plan is not read onto the graph, so each test sees what the builder made.
    monkeypatch.setattr(OrToolsFamily, "read_back", lambda *args: None)
    monkeypatch.setattr(SAFamily, "read_back", lambda *args: None)
    return recorded


def compile_and_build(builds, fn, *args, **config):
    """Compile ``fn`` on the device and return the build of the compile's last graph."""
    torch._dynamo.reset()
    builds.clear()
    device_args = [a.to(DEVICE) for a in args]
    with inductor_config.patch(fx_graph_cache=False), ts_config.patch(**config):
        torch.compile(fn, fullgraph=True)(*device_args)
    assert builds, "the compile never reached the builder"
    return builds[-1]


def rand(*shape):
    return torch.randn(*shape, dtype=HALF)


def test_a_pointwise_chain_is_inputs_first_then_the_ops_in_program_order(builds):
    build = compile_and_build(
        builds, lambda a, b: (a + b) * a, rand(64, 128), rand(64, 128)
    )
    assert build.kinds() == [
        "InputNode",
        "InputNode",
        "PointwiseNode",
        "PointwiseNode",
    ]
    names = [entry.name for entry in build.graph.order]
    assert names[:2] == list(build.lowering.graph_input_names)
    assert sorted(build.edges()) == [
        (0, 2, "in0"),
        (0, 3, "in1"),
        (1, 2, "in1"),
        (2, 3, "in0"),
    ]
    assert [n.stick for n in build.graph.nodes] == [1, 1, 1, 1]
    assert [n.loop_path for n in build.graph.nodes] == [()] * 4
    graph = build.graph
    # An input is live from its first read, not from its place in the order.
    assert [graph.lifetime(entry) for entry in graph.order] == [
        (2, 3),
        (2, 2),
        (2, 3),
        (3, 3),
    ]


def test_a_matmul_binds_x_and_y_to_the_operands_and_names_k_and_n(builds):
    build = compile_and_build(builds, lambda a, b: a @ b, rand(64, 128), rand(128, 256))
    node = build.node(MatmulNode)
    assert (node.x.edge.src.node.name, node.y.edge.src.node.name) == tuple(
        build.lowering.graph_input_names
    )
    assert node.k.reduction and node.k.extent == 128
    assert not node.n.reduction and node.n.extent == 256
    assert node.k in node.axes and node.n in node.axes


def test_a_reduction_reads_its_one_operand_over_a_reduction_axis(builds):
    build = compile_and_build(builds, lambda a: a.sum(-1), rand(64, 128))
    node = build.node(ReductionNode)
    assert build.kinds() == ["InputNode", "ReductionNode"]
    assert [axis.reduction for axis in node.axes] == [False, True]
    assert node.src.edge.src.node is build.graph.nodes[0]
    assert build.graph.nodes[0].stick == 1
    # The sum collapses the stick, so the output has none on a host dim.
    assert node.stick is None


def test_an_embedding_is_a_gather_with_a_table_and_an_index(builds):
    build = compile_and_build(
        builds,
        lambda indices, table: F.embedding(indices, table),
        torch.randint(0, 100, (64,), dtype=torch.int32),
        rand(100, 128),
    )
    node = build.node(GatherNode)
    # The lowering re-lays the index out before the gather reads it, so walk back
    # through those one-input copies to where the index comes from.
    source = node.index.edge.src.node
    while isinstance(source, PointwiseNode):
        (port,) = source.in_ports()
        source = port.edge.src.node
    assert isinstance(source, InputNode)
    assert source.layout.dtype == torch.int32
    assert node.table.edge is not None
    assert [port.name for port in node.in_ports()] == ["table", "index"]


def test_index_put_is_a_scatter_with_an_index_and_values_and_no_destination_edge(
    builds,
):
    build = compile_and_build(
        builds,
        lambda table, indices, values: table.index_put((indices,), values),
        rand(100, 128),
        torch.randint(0, 100, (64,), dtype=torch.int32),
        rand(64, 128),
    )
    node = build.node(ScatterNode)
    assert isinstance(node.index.edge.src.node, InputNode)
    assert isinstance(node.values.edge.src.node, InputNode)
    # The destination is written, not read: it has no operand to read it from.
    assert node.dest.edge is None and node.dest.source is None


def test_a_transposed_read_gets_a_pinned_restickify_step_on_its_edge(builds):
    build = compile_and_build(
        builds, lambda a, b: a + b.t() + b.t() * a, rand(128, 128), rand(128, 128)
    )
    graph = build.graph
    steps = [entry for entry in graph.order if isinstance(entry, Restickify)]
    assert steps
    names = [node.name for node in graph.nodes]
    for step in steps:
        assert step.pinned and step.position == 0 and step.footprint is None
        assert step.name not in names
        carrying = [e for e in graph.data_edges if step in e.steps]
        assert carrying and all(e.steps == [step] for e in carrying)
        for edge in carrying:
            assert edge.read_layout() is step.layout
        first, last = graph.lifetime(step)
        assert first == graph.step(step)
        assert last == max(graph.step(e.dst.node) for e in carrying)
        assert graph.order.index(step) < min(graph.step(e.dst.node) for e in carrying)


def test_an_op_the_device_does_not_run_is_an_opaque_node_kept_out_of_lx(builds):
    build = compile_and_build(
        builds,
        lambda a: a + torch.arange(128, dtype=HALF, device=DEVICE),
        rand(64, 128),
    )
    opaque = [n for n in build.graph.nodes if isinstance(n, OpaqueNode)]
    assert opaque and all(n.resident is False for n in opaque)


def test_a_loop_carry_update_writes_into_its_storage_through_an_in_place_edge(builds):
    build = compile_and_build(builds, split_k_fn, rand(256, 256), rand(256, 64))
    graph = build.graph
    (update,) = [n for n in graph.nodes if getattr(n, "writes_into", None)]
    storage = update.writes_into
    assert update.layout is None and storage.layout is not None
    assert update.loop_path != () and storage.loop_path == ()
    in_place = [e for e in graph.data_edges if e.in_place]
    assert [(e.src.node, e.dst.node) for e in in_place] == [(storage, update)]
    matmul = build.node(MatmulNode)
    assert matmul.loop_path == update.loop_path
    (axis,) = matmul.tiling.axes
    assert axis.is_reduction and axis.count == 4
    assert update.tiling.is_untiled
    assert storage.tiling is None


def test_a_carry_returned_from_the_graph_drains_after_its_loop(builds):
    build = compile_and_build(builds, split_k_fn, rand(256, 256), rand(256, 64))
    graph = build.graph
    (update,) = [n for n in graph.nodes if getattr(n, "writes_into", None)]
    assert update.writes_into.deferred_write is not None
    assert graph.step(update.writes_into.deferred_write) >= graph.step(update)


def test_work_division_is_pinned_when_committed_and_open_when_deferred(builds):
    solved = compile_and_build(builds, lambda a, b: a + b, rand(64, 128), rand(64, 128))
    assert solved.deferred
    (node,) = [n for n in solved.graph.nodes if isinstance(n, PointwiseNode)]
    assert node.work_split is None
    committed = compile_and_build(
        builds,
        lambda a, b: a + b,
        rand(64, 128),
        rand(64, 128),
        co_optimizing_lx_planning=False,
        sencores=4,
    )
    assert not committed.deferred
    (node,) = [n for n in committed.graph.nodes if isinstance(n, PointwiseNode)]
    assert node.work_split is not None
    assert 1 <= node.work_split.cores_used <= 4


def test_a_committed_work_split_is_one_of_the_factors_its_domain_allows(builds):
    build = compile_and_build(
        builds,
        lambda a, b: (a + a, a @ b.t()),
        rand(64, 128),
        rand(128, 128),
        co_optimizing_lx_planning=False,
        sencores=4,
    )
    computed = [n for n in build.graph.nodes if isinstance(n, ComputeNode)]
    assert computed
    for node in computed:
        assert node.work_split is not None and node.split_domain
        for axis, factors in node.split_domain.items():
            assert node.work_split.factor(axis) in factors


def test_a_value_that_crosses_a_counted_loop_is_held_for_the_whole_loop(builds):
    build = compile_and_build(builds, split_k_fn, rand(256, 256), rand(256, 64))
    graph = build.graph
    loop = [n for n in graph.nodes if n.loop_path]
    loop_end = max(graph.step(n) for n in loop)
    crossing = [
        edge.src.node
        for edge in graph.data_edges
        if edge.dst.node.loop_path and not edge.src.node.loop_path
    ]
    assert crossing
    for producer in crossing:
        assert graph.lifetime(producer)[1] >= loop_end


def test_a_build_leaves_the_lowering_as_it_found_it(builds):
    build = compile_and_build(
        builds, lambda a, b: (a + b.t(), a @ b), rand(128, 128), rand(128, 128)
    )
    assert build.before == build.after
    assert build.deferred == build.deferred_after


def test_every_in_port_with_a_source_has_its_edge(builds):
    build = compile_and_build(
        builds, lambda a, b: (a + b.t()).sum(-1), rand(128, 128), rand(128, 128)
    )
    for node in build.graph.nodes:
        for port in node.in_ports():
            assert (port.edge is None) == (port.source is None)
    assert build.graph.data_edges
