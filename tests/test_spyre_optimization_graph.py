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
"""The graph types of the LX allocator that production uses. No device and no
compile: ops are small hand-made IR, and graphs are built by hand."""

import dataclasses
import os
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
import torch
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

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor import config
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.pass_utils import (
    iteration_space_from_op,
    make_iteration_space_ownership,
)
from torch_spyre._inductor.optimizer.builder import (
    committed_core_division,
)
from torch_spyre._inductor.work_division import Axis, CoreDivision
from torch_spyre._inductor.optimizer.check import check_decisions
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import (
    HARDWARE,
    NODE_CLASSES,
    SHARED_NODE_CLASSES,
    SPYRE_V1,
    OpFactory,
    UnsupportedOp,
)
from torch_spyre._inductor.optimizer.nodes import (
    ComputeNode,
    GatherNode,
    InputNode,
    MatmulNode,
    OpaqueNode,
    PointwiseNode,
    ReductionNode,
    ScanNode,
    ScatterNode,
)

CPU = torch.device("cpu")
SPYRE = torch.device("spyre", 0)


def tiled_layout(shape, dtype=torch.float16):
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(shape)]
    device_layout = SpyreTensorLayout(
        list(shape), stride, dtype, list(range(len(shape)))
    )
    return FixedTiledLayout(SPYRE, dtype, list(shape), stride, device_layout)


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
    MatmulNode: make_matmul_op,
    GatherNode: make_gather_op,
    ScatterNode: make_scatter_op,
}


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


def test_an_op_no_class_matches_raises_unsupported_op(ir, monkeypatch):
    monkeypatch.setitem(NODE_CLASSES, "inputs_only", (InputNode,))
    hardware = dataclasses.replace(SPYRE_V1, name="inputs_only")
    op = make_pointwise_op(ir)
    with pytest.raises(UnsupportedOp) as raised:
        OpFactory(hardware).make(op)
    assert raised.value.op is op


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
        "ReductionNode",
        "ScanNode",
        "PointwiseNode",
    ]


def test_input_node_is_not_a_compute_node():
    assert not issubclass(InputNode, ComputeNode)


def test_the_config_names_the_shipped_card():
    assert HARDWARE[config.hardware] is SPYRE_V1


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


def test_committed_core_division_reads_the_ownership_and_leaves_a_deferred_op_open(ir):
    op = make_pointwise_op(ir)
    axes = tuple(
        Axis(symbol, extent) for symbol, extent in iteration_space_from_op(op).items()
    )
    assert committed_core_division(op, axes, set()) == CoreDivision()
    op.iteration_space_ownership = make_iteration_space_ownership(
        op, {axes[0].symbol: 2}
    )
    assert committed_core_division(op, axes, set()) == CoreDivision(((axes[0], 2),))
    assert committed_core_division(op, axes, {"add"}) is None
