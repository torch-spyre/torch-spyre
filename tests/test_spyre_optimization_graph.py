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
"""The graph types of the LX allocator: nodes, ports, edges, steps and the hardware
that picks a card's node classes. No device and no compile: ops are small hand-made IR
over real ``ComputedBuffer`` and ``InputBuffer`` objects, and graphs are built by hand.
"""

import dataclasses
import os
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
import sympy
import torch
from sympy import Mod
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    FlexibleLayout,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    Reduction,
    Scan,
    Scatter,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V, ops

from torch_spyre._C import ElementArrangement, SpyreTensorLayout, get_device_dtype
from torch_spyre._inductor import config
from torch_spyre._inductor.constants import AVGPOOL2D_OP
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.pass_utils import (
    iteration_space_from_op,
    make_iteration_space_ownership,
)
from torch_spyre._inductor.optimizer.builder import (
    committed_core_division,
    stick_host_dim,
)
from torch_spyre._inductor.optimizer.division_frame import DivisionFrame
from torch_spyre._inductor.optimizer.flags import PortFact, Restriction
from torch_spyre._inductor.optimizer.rules import constraint_results_for_op
from torch_spyre._inductor.optimizer.graph import (
    InPort,
    OutPort,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.work_division import Axis, CoreDivision
from torch_spyre._inductor.optimizer.check import check_decisions
from torch_spyre._inductor.optimizer.hardware import (
    HARDWARE,
    NODE_CLASSES,
    SHARED_NODE_CLASSES,
    SPYRE_V1,
    OpFactory,
    UnsupportedOp,
    replace_class,
)
from torch_spyre._inductor.optimizer.nodes import (
    ComputeNode,
    GatherNode,
    InputNode,
    KeepByIndexNode,
    MatmulNode,
    OpaqueNode,
    PointwiseNode,
    ReductionNode,
    ScanNode,
    ScatterNode,
    TopKNode,
    WindowedReductionNode,
    layout_facts,
    restrictions,
)
from torch_spyre._inductor.optimizer.steps import (
    CopyOut,
    Memory,
    Relayout,
    Restickify,
)

CPU = torch.device("cpu")
SPYRE = torch.device("spyre", 0)


def tiled_layout(shape, dtype=torch.float16):
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
    device_layout = SpyreTensorLayout(
        list(shape), stride, dtype, list(range(len(shape)))
    )
    return FixedTiledLayout(SPYRE, dtype, list(shape), stride, device_layout)


def per_core_view(split):
    return PerCoreView(
        ((0, split),), ((0, Mod(sympy.Symbol("core_id"), split)),), split
    )


class IrBuilder:
    """Registers hand-made IR ops with the active graph handler."""

    def input_buffer(self, name, shape, dtype=torch.float16):
        buffer = InputBuffer(name=name, layout=tiled_layout(shape, dtype))
        V.graph.name_to_buffer[name] = buffer
        return buffer, TensorBox(StorageBox(buffer)).make_loader()

    def computed(self, name, layout, data):
        op = ComputedBuffer(name=name, layout=layout, data=data)
        op.operation_name = name
        V.graph.name_to_buffer[name] = op
        return op

    def pointwise(self, name, shape, inner_fn):
        data = Pointwise.create(
            device=CPU, dtype=torch.float16, inner_fn=inner_fn, ranges=list(shape)
        )
        return self.computed(name, tiled_layout(shape), data.data.data)

    def reduction(self, name, shape, reduction_shape, inner_fn, reduction_type="sum"):
        data = Reduction.create(
            device=CPU,
            dst_dtype=torch.float16,
            src_dtype=torch.float16,
            inner_fn=inner_fn,
            ranges=list(shape),
            reduction_ranges=list(reduction_shape),
            reduction_type=reduction_type,
        )
        return self.computed(name, tiled_layout(shape), data.data.data)


@pytest.fixture
def ir():
    with V.set_graph_handler(GraphLowering(fx.symbolic_trace(lambda: None))):
        yield IrBuilder()


@pytest.fixture
def factory():
    return OpFactory(SPYRE_V1)


def make_pointwise_op(ir):
    _, load_a = ir.input_buffer("a", [4, 128])
    _, load_b = ir.input_buffer("b", [4, 128])
    return ir.pointwise("add", [4, 128], lambda i: load_a(i) + load_b(i))


def make_reduction_op(ir):
    _, load = ir.input_buffer("a", [4, 128])
    return ir.reduction("sum", [4], [128], lambda i, r: load([i[0], r[0]]))


def make_topk_op(ir):
    _, load = ir.input_buffer("a", [4, 128])
    return ir.reduction(
        "topk",
        [4, 8],
        [128],
        lambda i, r: load([i[0], r[0]]),
        reduction_type="topkvalue",
    )


def make_pool_op(ir):
    _, load = ir.input_buffer("a", [4, 128])
    return ir.reduction(
        "pool",
        [4],
        [3, 3],
        lambda i, r: load([i[0], r[0] * 3 + r[1]]),
        reduction_type=AVGPOOL2D_OP,
    )


def make_keep_by_index_op(ir):
    _, load_values = ir.input_buffer("values", [4, 128])
    _, load_indices = ir.input_buffer("indices", [4, 8], torch.int32)
    return ir.reduction(
        "keep",
        [4, 128],
        [8],
        lambda i, r: load_values([i[0], i[1]]) * load_indices([i[0], r[0]]),
        reduction_type="keepbyindex",
    )


def make_matmul_op(ir):
    _, load_x = ir.input_buffer("x", [8, 64, 128])
    _, load_y = ir.input_buffer("y", [8, 128, 256])
    return ir.reduction(
        "mm",
        [8, 64, 256],
        [128],
        lambda i, r: load_x([i[0], i[1], r[0]]) * load_y([i[0], r[0], i[2]]),
        reduction_type="batchmatmul",
    )


def make_gather_op(ir):
    _, load_table = ir.input_buffer("table", [100, 128])
    _, load_index = ir.input_buffer("idx", [4], torch.int32)

    def inner_fn(i):
        row = ops.indirect_indexing(load_index([i[0]]), 100)
        return load_table([row, i[1]])

    return ir.pointwise("gather", [4, 128], inner_fn)


def make_scatter_op(ir):
    _, load_values = ir.input_buffer("values", [4, 128])
    _, load_index = ir.input_buffer("idx", [4], torch.int32)
    dest = ir.pointwise("dest", [100, 128], lambda i: load_values([i[0] % 4, i[1]]))

    def output_indexer(i):
        return [ops.indirect_indexing(load_index([i[0]]), 100), i[1]]

    data = Scatter(
        device=CPU,
        dtype=torch.float16,
        inner_fn=load_values,
        ranges=[4, 128],
        output_indexer=output_indexer,
        scatter_mode=None,
    )
    return ir.computed("scatter", MutationLayoutSHOULDREMOVE(dest), data)


def make_input_op(ir):
    return ir.input_buffer("a", [4, 128])[0]


def make_host_op(ir):
    _, load = ir.input_buffer("a", [4, 128])
    data = Pointwise.create(
        device=CPU, dtype=torch.float16, inner_fn=load, ranges=[4, 128]
    )
    layout = FixedLayout(CPU, torch.float16, [4, 128])
    return ir.computed("host", layout, data.data.data)


OPS = {
    InputNode: make_input_op,
    OpaqueNode: make_host_op,
    PointwiseNode: make_pointwise_op,
    ReductionNode: make_reduction_op,
    TopKNode: make_topk_op,
    KeepByIndexNode: make_keep_by_index_op,
    WindowedReductionNode: make_pool_op,
    MatmulNode: make_matmul_op,
    GatherNode: make_gather_op,
    ScatterNode: make_scatter_op,
}


def node_names(ports):
    return [port.name for port in ports]


def axis_dims(port):
    return {axis.symbol.name: dim for axis, dim in port.axis_map.items()}


@pytest.mark.parametrize("node_class", list(OPS), ids=lambda c: c.__name__)
def test_each_ir_op_shape_maps_to_its_node_class(ir, factory, node_class):
    node = factory.make(OPS[node_class](ir))
    assert type(node) is node_class


def test_a_split_of_two_scatter_entry_axes_is_not_two_reduction_splits(ir, factory):
    """A 2-d index gives a scatter two entry axes, and the planner may split both."""
    _, load_values = ir.input_buffer("values", [4, 64, 128])
    _, load_index = ir.input_buffer("idx", [4, 64], torch.int32)
    dest = ir.pointwise(
        "dest", [100, 128], lambda i: load_values([i[0] % 4, i[0] % 64, i[1]])
    )
    data = Scatter(
        device=CPU,
        dtype=torch.float16,
        inner_fn=load_values,
        ranges=[4, 64, 128],
        output_indexer=lambda i: [
            ops.indirect_indexing(load_index([i[0], i[1]]), 100),
            i[2],
        ],
        scatter_mode=None,
    )
    op = ir.computed("scatter", MutationLayoutSHOULDREMOVE(dest), data)
    node = factory.make(op)
    rows, columns, _ = node.axes
    assert rows.reduction and columns.reduction
    assert node.entry_axes == (rows, columns)

    graph = SpyreOptimizationGraph()
    graph.add(node)
    node.core_division = CoreDivision(((rows, 2), (columns, 2)))
    assert check_decisions(graph, SPYRE_V1) == []
    node.entry_axes = ()
    assert [v.rule for v in check_decisions(graph, SPYRE_V1)] == ["ONE_REDUCTION_SPLIT"]


def test_the_first_matching_class_is_the_intended_one_for_each_ir_op_shape(ir):
    # A matmul is also a Reduction and a gather a Pointwise, to the broad classes.
    for node_class, make in OPS.items():
        op = make(ir)
        matching = [cls for cls in SHARED_NODE_CLASSES if cls.matches(op)]
        assert matching[0] is node_class, matching


def test_a_scan_is_a_pointwise_node_picked_before_the_broad_class():
    scan = MagicMock(spec=ComputedBuffer, data=MagicMock(spec=Scan))
    assert ScanNode.matches(scan)
    assert not PointwiseNode.matches(scan)
    assert issubclass(ScanNode, PointwiseNode)
    assert SHARED_NODE_CLASSES.index(ScanNode) < SHARED_NODE_CLASSES.index(
        PointwiseNode
    )


def test_pointwise_node_reads_each_operand_in_read_order(ir, factory):
    node = factory.make(make_pointwise_op(ir))
    assert node.name == "add"
    assert isinstance(node.layout, FixedTiledLayout)
    assert [(a.symbol.name, a.extent, a.reduction) for a in node.axes] == [
        ("d0", 4, False),
        ("d1", 128, False),
    ]
    assert node_names(node.inputs) == ["in0", "in1"]
    assert [port.operand for port in node.inputs] == [0, 1]
    assert [axis_dims(port) for port in node.inputs] == [{"d0": 0, "d1": 1}] * 2
    assert axis_dims(node.out) == {"d0": 0, "d1": 1}
    assert node.core_division is None and node.tiling is None and node.stick is None


def test_a_topk_is_its_own_class_with_the_search_axis_a_reduction(ir, factory):
    node = factory.make(make_topk_op(ir))
    assert isinstance(node, TopKNode)
    assert [(a.symbol.name, a.reduction) for a in node.axes] == [
        ("d0", False),
        ("d1", False),
        ("d2", True),
    ]
    assert Restriction.TOPK_SPLITS in restrictions(node)
    assert Restriction.TOPK_SPLITS not in restrictions(
        factory.make(make_reduction_op(ir))
    )


@pytest.mark.parametrize(
    "params_key, strides, expected",
    [
        ("conv_params", {"stride_h": 2, "stride_w": 1}, ["d2", "d3"]),
        ("conv_params", {"stride_i": 1, "stride_j": 2}, ["d2", "d3"]),
        ("conv_params", {"stride_h": 1, "stride_w": 1}, []),
        ("pool_params", {"stride_h": 2, "stride_w": 2}, ["d3"]),
    ],
)
def test_a_strided_window_names_the_output_spatial_vars_it_forbids_splitting(
    ir, factory, params_key, strides, expected
):
    _, load = ir.input_buffer("a", [2, 3, 8, 16])
    op = ir.reduction(
        "windowed",
        [2, 3, 8, 16],
        [3, 3],
        lambda i, r: load([i[0], i[1], i[2], i[3]]),
    )
    # Reduction is frozen, and its constructor does not know the window ops.
    reduction_type = "conv2d" if params_key == "conv_params" else AVGPOOL2D_OP
    object.__setattr__(op.data, "reduction_type", reduction_type)
    object.__setattr__(op.data, "op_info", {params_key: strides})
    node = factory.make(op)
    assert isinstance(node, WindowedReductionNode)
    assert [symbol.name for symbol in node.strided_spatial_syms] == expected


def test_reduction_node_flags_its_reduction_axis(ir, factory):
    node = factory.make(make_reduction_op(ir))
    assert [(a.symbol.name, a.reduction) for a in node.axes] == [
        ("d0", False),
        ("d1", True),
    ]
    assert axis_dims(node.src) == {"d0": 0, "d1": 1}
    assert axis_dims(node.out) == {"d0": 0}


def test_reduction_over_two_reads_keeps_the_first_as_src_and_the_rest_as_others(
    ir, factory
):
    _, load_a = ir.input_buffer("a", [4, 128])
    _, load_b = ir.input_buffer("b", [4, 128])
    op = ir.reduction(
        "dot", [4], [128], lambda i, r: load_a([i[0], r[0]]) * load_b([i[0], r[0]])
    )
    node = factory.make(op)
    assert isinstance(node, ReductionNode)
    assert [port.name for port in node.in_ports()] == ["src", "other1"]
    assert [port.operand for port in node.in_ports()] == [0, 1]
    assert [node.src, *node.others] == list(node.in_ports())


def test_matmul_node_binds_x_y_k_and_n(ir, factory):
    node = factory.make(make_matmul_op(ir))
    assert (node.x.name, node.x.operand, axis_dims(node.x)) == (
        "x",
        0,
        {"d0": 0, "d1": 1, "d3": 2},
    )
    assert (node.y.name, node.y.operand, axis_dims(node.y)) == (
        "y",
        1,
        {"d0": 0, "d3": 1, "d2": 2},
    )
    assert (node.k.symbol.name, node.k.reduction) == ("d3", True)
    assert (node.n.symbol.name, node.n.reduction) == ("d2", False)
    assert node.k in node.axes and node.n in node.axes
    assert axis_dims(node.out) == {"d0": 0, "d1": 1, "d2": 2}


def test_gather_node_binds_table_and_index(ir, factory):
    node = factory.make(make_gather_op(ir))
    assert (node.table.operand, node.index.operand) == (0, 1)
    assert "tmp" in str(node.table.index)
    assert axis_dims(node.table) == {"d1": 1}
    assert axis_dims(node.index) == {"d0": 0}


def test_scatter_node_binds_dest_index_and_values(ir, factory):
    node = factory.make(make_scatter_op(ir))
    assert node_names(node.in_ports()) == ["dest", "index", "values"]
    assert node.layout is None
    assert axis_dims(node.dest) == {"d1": 1}
    assert axis_dims(node.index) == {"d0": 0}
    assert axis_dims(node.values) == {"d0": 0, "d1": 1}


def make_constant_scatter_op(ir, rows=100):
    """``dest.scatter_(0, idx, 0.0)``: the store reads only its index."""
    _, load_index = ir.input_buffer("idx", [4], torch.int32)
    dest = ir.pointwise("dest", [rows, 128], lambda i: ops.constant(1.0, torch.float16))

    def output_indexer(i):
        return [ops.indirect_indexing(load_index([i[0]]), rows), i[1]]

    data = Scatter(
        device=CPU,
        dtype=torch.float16,
        inner_fn=lambda i: ops.constant(0.0, torch.float16),
        ranges=[4, 128],
        output_indexer=output_indexer,
        scatter_mode=None,
    )
    return ir.computed("scatter", MutationLayoutSHOULDREMOVE(dest), data)


def test_a_scatter_of_a_constant_has_an_index_and_no_values(ir, factory):
    node = factory.make(make_constant_scatter_op(ir))
    assert node_names(node.in_ports()) == ["dest", "index"]
    assert node.values is None
    assert node.index.source == "idx"


def test_input_node_has_a_layout_and_no_in_ports(ir, factory):
    node = factory.make(make_input_op(ir))
    assert node.name == "a"
    assert isinstance(node.layout, FixedTiledLayout)
    assert node.in_ports() == ()
    assert node.out.axis_map == {}


def test_node_ports_start_without_a_node_or_facts(ir, factory):
    node = factory.make(make_matmul_op(ir))
    for port in (*node.in_ports(), node.out):
        assert port.node is None
        assert not port.facts


def test_an_op_no_class_matches_raises_unsupported_op(ir, monkeypatch):
    monkeypatch.setitem(NODE_CLASSES, "inputs_only", (InputNode,))
    hardware = dataclasses.replace(SPYRE_V1, name="inputs_only")
    op = make_pointwise_op(ir)
    with pytest.raises(UnsupportedOp) as raised:
        OpFactory(hardware).make(op)
    assert raised.value.op is op


def test_an_op_no_class_matches_keeps_every_axis_unsplit(ir, monkeypatch):
    monkeypatch.setitem(NODE_CLASSES, "inputs_only", (InputNode,))
    monkeypatch.setitem(
        HARDWARE, "inputs_only", dataclasses.replace(SPYRE_V1, name="inputs_only")
    )
    monkeypatch.setattr(config, "hardware", "inputs_only")
    rows, cols = sympy.symbols("rows cols")
    frame = DivisionFrame(
        it_space={rows: 8, cols: 128},
        it_space_adjusted={rows: 8, cols: 2},
        output_td=None,
        input_tds=[],
        stick_vars={cols: 64},
        reduction_vars=[],
    )
    ((_, result),) = constraint_results_for_op(make_pointwise_op(ir), frame)
    assert result.blocked == {rows, cols}


@pytest.mark.parametrize("name", list(NODE_CLASSES))
def test_each_cards_tuple_is_the_shared_tuple_with_subclasses_swapped_in(name):
    classes = NODE_CLASSES[name]
    assert len(classes) == len(SHARED_NODE_CLASSES)
    for card_class, shared_class in zip(classes, SHARED_NODE_CLASSES):
        assert issubclass(card_class, shared_class)


def test_shared_classes_are_ordered_specific_before_broad():
    names = [cls.__name__ for cls in SHARED_NODE_CLASSES]
    assert names == [
        "InputNode",
        "OpaqueNode",
        "GatherNode",
        "ScatterNode",
        "MatmulNode",
        "TopKNode",
        "KeepByIndexNode",
        "WindowedReductionNode",
        "ReductionNode",
        "ScanNode",
        "PointwiseNode",
    ]


def test_replace_class_keeps_the_position_and_requires_a_subclass():
    class MatmulNodeV2(MatmulNode):
        pass

    swapped = replace_class(SHARED_NODE_CLASSES, MatmulNode, MatmulNodeV2)
    assert swapped.index(MatmulNodeV2) == SHARED_NODE_CLASSES.index(MatmulNode)
    assert MatmulNode not in swapped
    assert [c for c in swapped if c is not MatmulNodeV2] == [
        c for c in SHARED_NODE_CLASSES if c is not MatmulNode
    ]
    with pytest.raises(AssertionError, match="is not a subclass"):
        replace_class(SHARED_NODE_CLASSES, MatmulNode, PointwiseNode)


def test_a_card_that_swaps_the_matmul_class_changes_only_matmul_nodes(ir, monkeypatch):
    @dataclasses.dataclass(eq=False, kw_only=True)
    class MatmulNodeV2(MatmulNode):
        RESTRICTIONS = MatmulNode.RESTRICTIONS & ~Restriction.ENCODED_K_UNSPLIT

    test_card = dataclasses.replace(SPYRE_V1, name="test_card")
    monkeypatch.setitem(HARDWARE, "test_card", test_card)
    monkeypatch.setitem(
        NODE_CLASSES,
        "test_card",
        replace_class(SHARED_NODE_CLASSES, MatmulNode, MatmulNodeV2),
    )
    ops_by_class = {cls: make(ir) for cls, make in OPS.items()}
    v1 = OpFactory(SPYRE_V1)
    v2 = OpFactory(HARDWARE["test_card"])
    for node_class, op in ops_by_class.items():
        expected = MatmulNodeV2 if node_class is MatmulNode else node_class
        assert type(v2.make(op)) is expected
        assert type(v1.make(op)) is node_class
    v1_matmul = v1.make(ops_by_class[MatmulNode])
    v2_matmul = v2.make(ops_by_class[MatmulNode])
    assert Restriction.ENCODED_K_UNSPLIT in restrictions(v1_matmul)
    assert Restriction.ENCODED_K_UNSPLIT not in restrictions(v2_matmul)
    assert restrictions(v2_matmul) == restrictions(v1_matmul) & ~(
        Restriction.ENCODED_K_UNSPLIT
    )
    assert axis_dims(v2_matmul.x) == axis_dims(v1_matmul.x)


@pytest.mark.parametrize(
    "node_class, expected",
    [
        (
            PointwiseNode,
            Restriction.WHOLE_STICKS
            | Restriction.POINTWISE_STICKS
            | Restriction.PADDED_REDUCTION_UNSPLIT
            | Restriction.ALIGNED_OWNERSHIP
            | Restriction.OVERLAPPING_WINDOW_UNSPLIT
            | Restriction.COARSE_TILE_LOCAL_UNSPLIT
            | Restriction.RESTICKIFY_PADDING_UNSPLIT
            | Restriction.DIRECT_READ_SOURCE_UNSPLIT,
        ),
        (
            MatmulNode,
            Restriction.WHOLE_STICKS
            | Restriction.MATMUL_STICKS
            | Restriction.PADDED_REDUCTION_UNSPLIT
            | Restriction.ALIGNED_OWNERSHIP
            | Restriction.OVERLAPPING_WINDOW_UNSPLIT
            | Restriction.COARSE_TILE_LOCAL_UNSPLIT
            | Restriction.ENCODED_K_UNSPLIT,
        ),
        (
            ReductionNode,
            Restriction.WHOLE_STICKS
            | Restriction.PADDED_REDUCTION_UNSPLIT
            | Restriction.ALIGNED_OWNERSHIP
            | Restriction.OVERLAPPING_WINDOW_UNSPLIT
            | Restriction.COARSE_TILE_LOCAL_UNSPLIT
            | Restriction.MULTI_AXIS_REDUCTION_UNSPLIT,
        ),
        (
            TopKNode,
            Restriction.WHOLE_STICKS
            | Restriction.PADDED_REDUCTION_UNSPLIT
            | Restriction.ALIGNED_OWNERSHIP
            | Restriction.OVERLAPPING_WINDOW_UNSPLIT
            | Restriction.COARSE_TILE_LOCAL_UNSPLIT
            | Restriction.TOPK_SPLITS,
        ),
        (
            # Their windows are realized through dedicated SDSC fields.
            WindowedReductionNode,
            Restriction.WHOLE_STICKS
            | Restriction.PADDED_REDUCTION_UNSPLIT
            | Restriction.ALIGNED_OWNERSHIP
            | Restriction.COARSE_TILE_LOCAL_UNSPLIT
            | Restriction.WINDOW_UNSPLIT
            | Restriction.STRIDED_SPATIAL_UNSPLIT,
        ),
        (
            GatherNode,
            Restriction.WHOLE_STICKS
            | Restriction.INDIRECT_ACCESS
            | Restriction.PADDED_REDUCTION_UNSPLIT
            | Restriction.ALIGNED_OWNERSHIP
            | Restriction.OVERLAPPING_WINDOW_UNSPLIT
            | Restriction.COARSE_TILE_LOCAL_UNSPLIT
            | Restriction.RESTICKIFY_PADDING_UNSPLIT,
        ),
        (
            ScatterNode,
            Restriction.WHOLE_STICKS
            | Restriction.INDIRECT_ACCESS
            | Restriction.PADDED_REDUCTION_UNSPLIT
            | Restriction.ALIGNED_OWNERSHIP
            | Restriction.OVERLAPPING_WINDOW_UNSPLIT
            | Restriction.COARSE_TILE_LOCAL_UNSPLIT,
        ),
    ],
    ids=lambda value: getattr(value, "__name__", None),
)
def test_each_compute_class_carries_the_planned_restrictions(
    ir, factory, node_class, expected
):
    assert restrictions(factory.make(OPS[node_class](ir))) == expected


def test_a_scan_swaps_the_pointwise_copy_rules_for_its_own_axis_rule():
    # A scan is not an ``ir.Pointwise``, so the rules that read one never judged it.
    scan = restrictions(hand_node(ScanNode, name="scan", inputs=()))
    pointwise = restrictions(hand_node(PointwiseNode, name="add", inputs=()))
    assert scan == (
        pointwise
        & ~(
            Restriction.RESTICKIFY_PADDING_UNSPLIT
            | Restriction.DIRECT_READ_SOURCE_UNSPLIT
        )
    ) | (Restriction.SCAN_AXIS_UNSPLIT)


def test_input_node_is_not_a_compute_node():
    assert not issubclass(InputNode, ComputeNode)


def hand_node(node_class, **fields):
    defaults = dict(name="n", layout=None, axes=(), out=OutPort())
    return node_class(**{**defaults, **fields})


def test_in_ports_come_back_in_operand_order_with_a_tuple_field_flattened():
    late = InPort(name="late", operand=2, index=sympy.Integer(0))
    early = InPort(name="early", operand=0, index=sympy.Integer(0))
    middle = InPort(name="middle", operand=1, index=sympy.Integer(0))
    node = hand_node(PointwiseNode, inputs=(late, early, middle))
    assert node.in_ports() == (early, middle, late)


def test_in_ports_of_a_matmul_are_x_then_y_and_exclude_the_out_port():
    k, n = (
        Axis(sympy.Symbol("k"), sympy.Integer(8), True),
        Axis(sympy.Symbol("n"), sympy.Integer(8)),
    )
    y = InPort(name="y", operand=1, index=sympy.Integer(0))
    x = InPort(name="x", operand=0, index=sympy.Integer(0))
    node = hand_node(MatmulNode, x=x, y=y, k=k, n=n)
    assert node.in_ports() == (x, y)
    assert node.out_port() is node.out


def test_a_loop_carry_update_has_no_layout_and_writes_into_its_storage():
    storage = hand_node(PointwiseNode, name="storage", inputs=())
    update = hand_node(PointwiseNode, name="update", inputs=(), writes_into=storage)
    graph = SpyreOptimizationGraph()
    graph.add(storage)
    graph.add(update)
    assert update.layout is None and update.writes_into is storage
    assert update.out.node is update and update.out.edges == []
    with pytest.raises(AssertionError, match="writes into another"):
        graph.lifetime(update)


def pointwise_chain(count):
    """``count`` pointwise nodes; node i reads node i-1 (node 0 reads nothing)."""
    graph = SpyreOptimizationGraph()
    nodes = []
    for i in range(count):
        port = InPort(name="in0", operand=0, index=sympy.Integer(0))
        nodes.append(graph.add(hand_node(PointwiseNode, name=f"n{i}", inputs=(port,))))
    return graph, nodes


def test_add_records_program_order_and_attaches_ports_to_their_node():
    graph, nodes = pointwise_chain(3)
    assert graph.nodes == nodes
    assert [graph.step(node) for node in nodes] == [0, 1, 2]
    for node in nodes:
        assert node.out.node is node
        assert all(port.node is node for port in node.in_ports())


def test_connect_sets_both_ends_and_an_in_port_takes_one_edge():
    graph, (first, second, _) = pointwise_chain(3)
    (in_port,) = second.in_ports()
    edge = graph.connect(first.out, in_port)
    assert in_port.edge is edge and first.out.edges == [edge]
    assert (edge.src, edge.dst, edge.steps, edge.in_place) == (
        first.out,
        in_port,
        [],
        None,
    )
    with pytest.raises(AssertionError, match="one edge"):
        graph.connect(first.out, in_port)


def test_data_edges_stay_in_consumer_then_port_order_whatever_the_connect_order():
    graph = SpyreOptimizationGraph()
    sources = [
        graph.add(hand_node(PointwiseNode, name=f"s{i}", inputs=())) for i in "01"
    ]
    ports = {
        (consumer, operand): InPort(name=f"in{operand}", operand=operand, index=0)
        for consumer in "AB"
        for operand in (1, 0)
    }
    for consumer in "AB":
        graph.add(
            hand_node(
                PointwiseNode,
                name=consumer,
                inputs=(ports[consumer, 1], ports[consumer, 0]),
            )
        )
    order = [("B", 1), ("A", 1), ("B", 0), ("A", 0)]
    for consumer, operand in order:
        graph.connect(sources[operand].out, ports[consumer, operand])
    assert [(e.dst.node.name, e.dst.operand) for e in graph.data_edges] == [
        ("A", 0),
        ("A", 1),
        ("B", 0),
        ("B", 1),
    ]


def test_lifetime_ends_at_the_last_consumer_or_at_the_node_without_consumers():
    graph, (a, b, c, d) = pointwise_chain(4)
    graph.connect(a.out, b.in_ports()[0])
    graph.connect(a.out, d.in_ports()[0])
    assert graph.lifetime(a) == (0, 3)
    assert graph.lifetime(b) == (1, 1)
    assert graph.lifetime(c) == (2, 2)
    assert graph.cuts == set()


def edge_between_nodes_with_layouts():
    graph, (producer, consumer) = pointwise_chain(2)
    producer.layout = tiled_layout([4, 128])
    producer.view = per_core_view(2)
    return graph.connect(producer.out, consumer.in_ports()[0]), producer


def test_an_edge_with_no_steps_reads_the_producers_layout_and_view():
    edge, producer = edge_between_nodes_with_layouts()
    assert edge.read_layout() is producer.layout
    assert edge.read_view() is producer.view


def test_a_relayout_keeps_the_layout_and_a_restickify_keeps_the_view():
    edge, producer = edge_between_nodes_with_layouts()
    new_view = per_core_view(4)
    edge.steps.append(Relayout(footprint=0, position=0, view=new_view))
    assert edge.read_layout() is producer.layout
    assert edge.read_view() is new_view

    edge.steps.clear()
    new_layout = producer.layout.unallocated_copy()
    edge.steps.append(Restickify(footprint=0, position=0, layout=new_layout))
    assert edge.read_layout() is new_layout
    assert edge.read_view() is producer.view


def test_the_last_step_by_position_wins_whatever_the_list_order():
    edge, producer = edge_between_nodes_with_layouts()
    first_layout = producer.layout.unallocated_copy()
    last_layout = producer.layout.unallocated_copy()
    first_view, last_view = per_core_view(4), per_core_view(8)
    edge.steps.extend(
        [
            Restickify(footprint=0, position=2, layout=last_layout),
            Relayout(footprint=0, position=1, view=last_view),
            CopyOut(footprint=0, position=3),
            Restickify(footprint=0, position=0, layout=first_layout, view=first_view),
        ]
    )
    assert edge.read_layout() is last_layout
    assert edge.read_view() is last_view


def test_a_step_without_a_position_cannot_be_read_through():
    edge, _ = edge_between_nodes_with_layouts()
    edge.steps.append(CopyOut(footprint=0))
    with pytest.raises(AssertionError, match="position"):
        edge.read_layout()
    with pytest.raises(AssertionError, match="position"):
        edge.read_view()


def test_step_metadata_follows_the_planned_table():
    assert [
        (cls.CHOSEN, cls.LOCATIONS, cls.CHANGES)
        for cls in (CopyOut, Restickify, Relayout)
    ] == [
        (False, frozenset({Memory.HBM}), frozenset({"memory"})),
        (False, frozenset({Memory.LX, Memory.HBM}), frozenset({"layout"})),
        (True, frozenset({Memory.LX, Memory.HBM}), frozenset({"view"})),
    ]


@pytest.mark.parametrize("memory", list(Memory))
@pytest.mark.parametrize("split", [None, 1, 4], ids=["no view", "unsplit", "split"])
def test_each_step_class_accepts_what_the_plan_says(memory, split):
    layout = tiled_layout([4, 128])
    view = None if split is None else per_core_view(split)
    sliced_resident = memory is Memory.LX and split == 4
    assert CopyOut(footprint=0).accepts(layout, view, memory)
    assert Restickify(footprint=0).accepts(layout, view, memory) is (
        not sliced_resident
    )
    assert Relayout(footprint=0).accepts(layout, view, memory) is (memory is Memory.LX)


def test_each_step_class_changes_only_what_its_metadata_names():
    layout, view = tiled_layout([4, 128]), per_core_view(2)
    new_layout, new_view = layout.unallocated_copy(), per_core_view(4)
    assert CopyOut(footprint=0).output(layout, view) == (layout, view)
    assert Restickify(footprint=0, layout=new_layout).output(layout, view) == (
        new_layout,
        view,
    )
    assert Restickify(footprint=0, layout=new_layout, view=new_view).output(
        layout, view
    ) == (new_layout, new_view)
    assert Relayout(footprint=0, view=new_view).output(layout, view) == (
        layout,
        new_view,
    )
    assert Relayout(footprint=0, view=new_view, reduction_split=2).reduction_split == 2


def test_the_config_names_the_shipped_card():
    assert HARDWARE[config.hardware] is SPYRE_V1
    assert SPYRE_V1.steps == {CopyOut, Restickify, Relayout}


def test_the_config_card_is_part_of_the_compile_cache_key():
    assert "hardware" in config.save_config_portable()


def test_tile_spec_is_defined_once_in_the_graph_layer():
    from torch_spyre._inductor.scratchpad import plan_solver
    from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec

    assert not hasattr(plan_solver, "TileAxis")
    assert isinstance(plan_solver.CoreDivisionAndTiling().tiling, TileSpec)
    assert TileSpec((TileAxis(0, 2), TileAxis(1, 4))).tile_count == 8


def test_the_graph_layer_imports_no_solver():
    # ``plan_solver`` is not banned: ``work_division``, where ``Axis`` and
    # ``CoreDivision`` live, imports its ``CoreDivisionAndTiling`` data class.
    script = (
        "import sys, torch\n"
        "import torch_spyre._inductor.optimizer.graph\n"
        "import torch_spyre._inductor.optimizer.hardware\n"
        "import torch_spyre._inductor.optimizer.tiling\n"
        "banned = ('ortools', 'torch_spyre._inductor.scratchpad.sa_cooptimizer',\n"
        "          'torch_spyre._inductor.scratchpad.ilp_solver_ortools',\n"
        "          'torch_spyre._inductor.scratchpad.allocator')\n"
        "loaded = [m for m in sys.modules\n"
        "          if any(m == b or m.startswith(b + '.') for b in banned)]\n"
        "print(loaded)\n"
        "sys.exit(1 if loaded else 0)\n"
    )
    # Torch's backend autoload would import torch_spyre in full, solvers included.
    env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_an_opaque_node_reads_through_empty_axis_maps_and_is_pinned_out_of_lx(
    ir, factory
):
    node = factory.make(make_host_op(ir))
    assert isinstance(node, OpaqueNode)
    assert node.resident is False
    assert node.layout is None
    assert [(port.name, port.source) for port in node.in_ports()] == [("in0", "a")]
    assert all(port.axis_map == {} for port in node.in_ports())
    assert node.out_port() is node.out


def test_opaque_matching_names_its_kinds_and_leaves_a_scatter_to_its_class(ir):
    assert OpaqueNode.matches(make_host_op(ir))
    assert not OpaqueNode.matches(make_scatter_op(ir))
    assert not OpaqueNode.matches(make_pointwise_op(ir))
    assert not OpaqueNode.matches(make_input_op(ir))


def test_an_in_place_write_that_no_loop_carry_declares_is_opaque(ir):
    _, load = ir.input_buffer("a", [4, 128])
    target = ir.pointwise("target", [4, 128], load)
    data = Pointwise.create(
        device=CPU, dtype=torch.float16, inner_fn=load, ranges=[4, 128]
    )
    update = ir.computed("update", MutationLayoutSHOULDREMOVE(target), data.data.data)
    assert OpaqueNode.matches(update)


def test_a_node_with_no_output_has_no_out_port_and_no_lifetime_consumers():
    node = OpaqueNode(name="extern", layout=None, inputs=(), out=None)
    graph = SpyreOptimizationGraph()
    graph.add(node)
    assert node.out_port() is None
    assert graph.lifetime(node) == (0, 0)


def test_a_pinned_step_takes_its_place_in_order_and_ends_its_sources_lifetime():
    _, (a, b, c, d) = pointwise_chain(4)
    step = Restickify(name="r", pinned=True, footprint=0, position=0)
    graph = SpyreOptimizationGraph()
    graph.add(a)
    graph.add(b)
    graph.add_pinned_step(step)
    graph.add(c)
    graph.add(d)
    assert graph.order == [a, b, step, c, d]
    assert graph.nodes == [a, b, c, d]
    assert graph.step(step) == 2 and graph.step(d) == 4
    graph.connect(a.out, c.in_ports()[0]).steps.append(step)
    graph.connect(b.out, d.in_ports()[0]).steps.append(step)
    assert graph.lifetime(step) == (2, 4)
    assert graph.lifetime(a) == (0, 2)


def test_a_lifetime_starts_and_ends_where_the_node_says_it_does():
    graph, (a, b, c, d) = pointwise_chain(4)
    graph.connect(a.out, b.in_ports()[0])
    b.live_from, b.live_until = 0, 3
    assert graph.lifetime(b) == (0, 3)
    c.live_until = 1
    assert graph.lifetime(c) == (2, 2)


def test_a_step_is_read_by_the_next_pinned_step_or_else_by_the_consumer():
    graph, (a, b, c) = pointwise_chain(3)
    first = Restickify(name="r1", pinned=True, footprint=0, position=0)
    second = Restickify(name="r2", pinned=True, footprint=0, position=1)
    relayout = Relayout(footprint=0, position=2)
    graph.add_pinned_step(first)
    graph.add_pinned_step(second)
    edge = graph.connect(a.out, c.in_ports()[0])
    edge.steps.extend([second, relayout, first])
    assert edge.step_after(a) is first
    assert edge.step_after(first) is second
    assert edge.step_after(relayout) is None
    assert graph.readers(a) == [(edge, first)]
    assert graph.readers(first) == [(edge, second)]
    assert graph.readers(second) == [(edge, c)]
    assert graph.lifetime(a) == (0, graph.step(first))


def test_a_relayout_into_a_pinned_step_is_read_by_that_step():
    graph, (a, _, c) = pointwise_chain(3)
    restickify = Restickify(name="r", pinned=True, footprint=0, position=1)
    relayout = Relayout(footprint=0, position=0)
    graph.add_pinned_step(restickify)
    edge = graph.connect(a.out, c.in_ports()[0])
    edge.steps.extend([restickify, relayout])
    assert graph.readers(a) == [(edge, restickify)]
    assert graph.readers(relayout) == [(edge, restickify)]
    assert graph.readers(restickify) == [(edge, c)]


def test_only_a_pinned_step_can_be_placed_in_the_program():
    with pytest.raises(AssertionError, match="was an op"):
        SpyreOptimizationGraph().add_pinned_step(Restickify(footprint=0))


def test_a_restickify_step_carries_the_axes_and_division_of_its_op():
    split = CoreDivision()
    step = Restickify(footprint=0, name="r", core_division=split)
    assert step.axes == () and step.core_division is split and step.name == "r"
    assert Relayout(footprint=0).name is None


def padded_layout(shape, stick_dim_order):
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
    device_layout = SpyreTensorLayout(
        list(shape), stride, torch.float16, stick_dim_order
    )
    return FixedTiledLayout(SPYRE, torch.float16, list(shape), stride, device_layout)


def test_the_stick_host_dim_follows_the_layout_not_the_last_dim():
    assert stick_host_dim(padded_layout([4, 128], [0, 1])) == 1
    assert stick_host_dim(padded_layout([4, 128], [1, 0])) == 0
    assert stick_host_dim(padded_layout([1, 128], [0, 1])) == 1


def test_a_size_one_dim_sharing_the_stick_stride_does_not_take_the_stick():
    layout = padded_layout([128, 1], [1, 0])
    assert stick_host_dim(layout) == 0


def test_a_stick_that_spans_two_dims_has_no_one_host_dim():
    # A QFP8WT weight [K, N]: the stick is the trailing [64, 2], N by K.
    k, n = 256, 128
    device_layout = SpyreTensorLayout(
        [n // 64, k // 2, 64, 2],
        [64, 2 * n, 1, n],
        get_device_dtype(torch.float8_e4m3fn),
        {(0, 2): n, (1, 3): k},
        ElementArrangement.QFP8WT,
    )
    layout = FixedTiledLayout(SPYRE, torch.float8_e4m3fn, [k, n], [n, 1], device_layout)
    assert stick_host_dim(layout) is None


def with_arrangement(layout, arrangement):
    return FixedTiledLayout(
        "spyre:0",
        torch.float16,
        list(layout.size),
        list(layout.stride),
        layout.device_layout.with_element_arrangement(arrangement),
    )


def test_layout_facts_name_the_element_arrangement():
    plain = tiled_layout([4, 128])
    assert layout_facts(None) is None
    assert layout_facts(plain) is None
    for arrangement, fact in (
        (ElementArrangement.QFP8WT, PortFact.QFP8WT),
        (ElementArrangement.FP32_TO_DL16, PortFact.STAGGERED_EA),
        (ElementArrangement.DL16_TO_FP32, PortFact.STAGGERED_EA),
    ):
        assert layout_facts(with_arrangement(plain, arrangement)) == fact


def test_committed_core_division_reads_the_ownership_and_leaves_a_deferred_op_open(ir):
    op = make_pointwise_op(ir)
    axes = tuple(
        Axis(symbol, extent) for symbol, extent in iteration_space_from_op(op).items()
    )
    assert committed_core_division(op, axes, set(), True) == CoreDivision()
    op.iteration_space_ownership = make_iteration_space_ownership(
        op, {axes[0].symbol: 2}
    )
    assert committed_core_division(op, axes, set(), True) == CoreDivision(
        ((axes[0], 2),)
    )
    assert committed_core_division(op, axes, {"add"}, True) is None
    # Under co-optimization the solve decides it, whatever is committed.
    assert committed_core_division(op, axes, set(), False) is None
