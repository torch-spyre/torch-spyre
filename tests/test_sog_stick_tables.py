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

"""The stick tables a node's class names with ``POINTWISE_STICKS`` and
``MATMUL_STICKS``, and the check that judges a decided graph against them. No device
and no compile: nodes are built by hand."""

import sympy
import torch
from torch._inductor.ir import FlexibleLayout

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.scratchpad.sog.check import check_decisions
from torch_spyre._inductor.scratchpad.sog.flags import Restriction
from torch_spyre._inductor.scratchpad.sog.graph import (
    Axis,
    InPort,
    OutPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.scratchpad.sog.hardware import SPYRE_V1
from torch_spyre._inductor.scratchpad.sog.nodes import (
    InputNode,
    MatmulNode,
    PointwiseNode,
    stick_host_dim,
)
from torch_spyre._inductor.scratchpad.sog.rules import stick_tables

SPYRE = torch.device("spyre", 0)
BATCH = Axis(sympy.Symbol("d0"), sympy.Integer(2))
M = Axis(sympy.Symbol("d1"), sympy.Integer(64))
N = Axis(sympy.Symbol("d2"), sympy.Integer(128))
K = Axis(sympy.Symbol("d3"), sympy.Integer(128), reduction=True)


def tiled_layout(shape, stick_dim):
    """A contiguous layout of ``shape`` whose stick runs along host dim
    ``stick_dim``."""
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
    order = [d for d in range(len(shape)) if d != stick_dim] + [stick_dim]
    device_layout = SpyreTensorLayout(list(shape), stride, torch.float16, order)
    return FixedTiledLayout(SPYRE, torch.float16, list(shape), stride, device_layout)


def source(graph, name, shape, stick_dim):
    node = InputNode(name=name, layout=tiled_layout(shape, stick_dim), out=OutPort())
    node.stick = stick_host_dim(node.layout)
    return graph.add(node)


def walked(axis_map):
    """The axes that walk each dim, for ports whose axes each walk one dim."""
    by_dim = {}
    for axis, dim in axis_map.items():
        by_dim[dim] = by_dim.get(dim, frozenset()) | {axis}
    return by_dim


def decided(node, graph, reads):
    """Join each producer to the in port that reads it and set the node's stick."""
    graph.add(node)
    node.stick = stick_host_dim(node.layout)
    for in_port, producer in reads:
        graph.connect(producer.out, in_port)
    return node


def matmul(x_stick, y_stick, out_stick, unit_n=False):
    """A 64 x 128 times 128 x 128 matmul (128 x 1 when ``unit_n``) with the given
    host dim of each stick."""
    graph = SpyreOptimizationGraph()
    n_extent = 1 if unit_n else 128
    x_src = source(graph, "x", [64, 128], x_stick)
    y_src = source(graph, "y", [128, n_extent], y_stick)
    x_map = {M: 0, K: 1}
    x = InPort(
        name="x",
        operand=0,
        index=sympy.Symbol("i"),
        axis_map=x_map,
        axes_by_dim=walked(x_map),
    )
    y_map = {K: 0} if unit_n else {K: 0, N: 1}
    y = InPort(
        name="y",
        operand=1,
        index=sympy.Symbol("i"),
        axis_map=y_map,
        axes_by_dim=walked(y_map),
    )
    out_map = {M: 0} if unit_n else {M: 0, N: 1}
    node = MatmulNode(
        name="mm",
        layout=tiled_layout([64, n_extent], out_stick),
        axes=(M, N, K),
        out=OutPort(axis_map=out_map, axes_by_dim=walked(out_map)),
        x=x,
        y=y,
        k=K,
        n=N if not unit_n else M,
    )
    decided(node, graph, [(x, x_src), (y, y_src)])
    return graph, node


def pointwise(shapes, sticks, out_stick):
    """An add of tensors of ``shapes`` onto a 64 x 128 output. Each input indexes
    the output axes its shape keeps: a dim of size 1 is broadcast."""
    graph = SpyreOptimizationGraph()
    axes = (M, N)
    reads = []
    for i, (shape, stick) in enumerate(zip(shapes, sticks)):
        src = source(graph, f"src{i}", shape, stick)
        axis_map = {axis: dim for dim, axis in enumerate(axes) if shape[dim] > 1}
        reads.append(
            (
                InPort(
                    name=f"in{i}",
                    operand=i,
                    index=sympy.Symbol("i"),
                    axis_map=axis_map,
                    axes_by_dim=walked(axis_map),
                ),
                src,
            )
        )
    node = PointwiseNode(
        name="add",
        layout=tiled_layout([64, 128], out_stick),
        axes=axes,
        out=OutPort(axis_map={M: 0, N: 1}, axes_by_dim=walked({M: 0, N: 1})),
        inputs=tuple(p for p, _ in reads),
    )
    decided(node, graph, reads)
    return graph, node


def flags(graph):
    return [(v.rule, v.subject) for v in check_decisions(graph, SPYRE_V1)]


def test_a_matmul_table_sticks_x_on_k_and_y_and_the_output_on_n():
    _, node = matmul(1, 1, 1)
    (table,) = stick_tables(node, Restriction.MATMUL_STICKS)
    assert table.ports == ("out", "x", "y")
    assert table.rows == {(N, K, N)}


def test_a_matmul_with_unit_n_has_no_stick_axis_on_y_or_the_output():
    _, node = matmul(1, 1, 1, unit_n=True)
    (table,) = stick_tables(node, Restriction.MATMUL_STICKS)
    assert table.rows == {(None, K, None)}


def test_a_batch_matmul_keeps_the_matmul_table():
    graph = SpyreOptimizationGraph()
    x_src = source(graph, "x", [2, 64, 128], 2)
    y_src = source(graph, "y", [2, 128, 128], 2)
    x_map = {BATCH: 0, M: 1, K: 2}
    y_map = {BATCH: 0, K: 1, N: 2}
    out_map = {BATCH: 0, M: 1, N: 2}
    x = InPort(
        name="x",
        operand=0,
        index=sympy.Symbol("i"),
        axis_map=x_map,
        axes_by_dim=walked(x_map),
    )
    y = InPort(
        name="y",
        operand=1,
        index=sympy.Symbol("i"),
        axis_map=y_map,
        axes_by_dim=walked(y_map),
    )
    node = MatmulNode(
        name="bmm",
        layout=tiled_layout([2, 64, 128], 2),
        axes=(BATCH, M, N, K),
        out=OutPort(axis_map=out_map, axes_by_dim=walked(out_map)),
        x=x,
        y=y,
        k=K,
        n=N,
    )
    decided(node, graph, [(x, x_src), (y, y_src)])
    (table,) = stick_tables(node, Restriction.MATMUL_STICKS)
    assert table.rows == {(N, K, N)}
    assert flags(graph) == []


def test_a_matmul_that_sticks_every_port_on_its_table_is_accepted():
    graph, _ = matmul(1, 1, 1)
    assert flags(graph) == []


def flattened_x(stick_dim):
    """The matmul of ``matmul(1, 1, 1)`` whose x is a 64 x 2 x 64 tensor read as
    64 x 128: K walks its dims 1 and 2, and its stick runs along ``stick_dim``."""
    graph, node = matmul(1, 1, 1)
    assert node.x.edge is not None and node.x.edge.src.node is not None
    node.x.edge.src.node.layout = tiled_layout([64, 2, 64], stick_dim)
    node.x.axis_map = {M: 0, K: 1}
    node.x.axes_by_dim = {0: frozenset({M}), 1: frozenset({K}), 2: frozenset({K})}
    return graph


def test_a_flattened_x_stuck_on_the_inner_dim_of_k_is_accepted():
    assert flags(flattened_x(2)) == []


def test_a_flattened_x_stuck_on_m_is_a_violation():
    assert flags(flattened_x(0)) == [("MATMUL_STICKS", "mm")]


def test_a_matmul_whose_x_is_not_stuck_on_k_is_a_violation():
    graph, _ = matmul(0, 1, 1)
    assert flags(graph) == [("MATMUL_STICKS", "mm")]


def test_a_matmul_whose_y_is_stuck_on_k_is_a_violation():
    graph, _ = matmul(1, 0, 1)
    assert flags(graph) == [("MATMUL_STICKS", "mm")]


def test_a_matmul_whose_output_is_not_stuck_on_n_is_a_violation():
    graph, _ = matmul(1, 1, 0)
    assert flags(graph) == [("MATMUL_STICKS", "mm")]


def test_a_unit_n_matmul_sticks_x_on_k_and_nothing_else():
    graph, _ = matmul(1, 1, 1, unit_n=True)
    assert flags(graph) == []
    graph, _ = matmul(0, 1, 1, unit_n=True)
    assert flags(graph) == [("MATMUL_STICKS", "mm")]
    graph, _ = matmul(1, 0, 1, unit_n=True)
    assert flags(graph) == [("MATMUL_STICKS", "mm")]


def test_a_pointwise_table_has_a_row_per_output_axis_and_one_with_no_stick():
    _, node = pointwise([[64, 128], [64, 128]], [1, 1], 1)
    (table,) = stick_tables(node, Restriction.POINTWISE_STICKS)
    assert table.ports == ("out", "in0", "in1")
    assert table.rows == {(M, M, M), (N, N, N), (None, None, None)}


def test_a_broadcast_input_has_no_stick_axis_in_the_row_of_its_broadcast_axis():
    _, node = pointwise([[64, 128], [1, 128], [64, 1]], [1, 1, 1], 1)
    (table,) = stick_tables(node, Restriction.POINTWISE_STICKS)
    assert table.rows == {(M, M, None, M), (N, N, N, None), (None, None, None, None)}


def test_pointwise_inputs_that_stick_on_the_output_stick_are_accepted():
    graph, _ = pointwise([[64, 128], [64, 128]], [1, 1], 1)
    assert flags(graph) == []
    graph, _ = pointwise([[64, 128], [64, 128]], [0, 0], 0)
    assert flags(graph) == []


def test_a_pointwise_input_stuck_on_another_axis_is_a_violation():
    graph, _ = pointwise([[64, 128], [64, 128]], [1, 0], 1)
    assert flags(graph) == [("POINTWISE_STICKS", "add")]


def test_a_pointwise_output_stuck_on_another_axis_than_its_inputs_is_a_violation():
    graph, _ = pointwise([[64, 128], [64, 128]], [1, 1], 0)
    assert flags(graph) == [("POINTWISE_STICKS", "add")]


def test_a_broadcast_input_may_stick_on_its_own_dim_while_the_others_stick_on_n():
    graph, _ = pointwise([[64, 128], [64, 1]], [1, 1], 1)
    assert flags(graph) == []


def test_a_class_without_the_flag_gets_no_table():
    _, matmul_node = matmul(1, 1, 1)
    _, pointwise_node = pointwise([[64, 128]], [1], 1)
    assert stick_tables(matmul_node, Restriction.POINTWISE_STICKS) == ()
    assert stick_tables(pointwise_node, Restriction.MATMUL_STICKS) == ()


def test_a_node_whose_sticks_are_not_decided_is_not_judged():
    graph, node = matmul(0, 1, 1)
    node.layout = None
    assert flags(graph) == []


def test_a_node_reading_a_producer_without_a_layout_is_not_judged():
    graph, node = pointwise([[64, 128]], [1], 0)
    assert flags(graph) == [("POINTWISE_STICKS", "add")]
    (read,) = node.inputs
    assert read.edge is not None and read.edge.src.node is not None
    read.edge.src.node.layout = None
    assert flags(graph) == []
