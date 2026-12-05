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

"""The buffers whose stick the solve keeps, one pass at a time, over small hand-made
IR. No device and no compile."""

import pytest
import torch
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FlexibleLayout,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V

from torch_spyre._C import ElementArrangement, SpyreTensorLayout
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.scratchpad.sog.pinned_sticks import (
    coupled_by_mutation,
    pinned_stick_ops,
    touched_by_ea_shuffle,
    touched_by_indirect_access_layout,
    touched_by_restickify,
    touched_by_staggered_ea_padding,
)
from test_spyre_optimization_graph import (
    CPU,
    SPYRE,
    IrBuilder,
    make_gather_op,
    make_scatter_op,
    tiled_layout,
)

SHAPE = [128, 128]


@pytest.fixture
def ir():
    with V.set_graph_handler(GraphLowering(fx.symbolic_trace(lambda: None))):
        yield IrBuilder()


def stick_on_dim_0(dtype=torch.float16) -> FixedTiledLayout:
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(SHAPE)]
    device_layout = SpyreTensorLayout(SHAPE, stride, dtype, [1, 0])
    return FixedTiledLayout(SPYRE, dtype, SHAPE, stride, device_layout)


def loader_of(op: ComputedBuffer):
    return TensorBox(StorageBox(op)).make_loader()


def copy_of(ir, name, load, layout) -> ComputedBuffer:
    data = Pointwise.create(
        device=CPU, dtype=layout.dtype, inner_fn=load, ranges=list(layout.size)
    )
    return ir.computed(name, layout, data.data.data)


def operations(*ops):
    V.graph.operations[:] = ops
    return list(ops)


def test_a_restickify_pins_its_source_and_its_readers_and_no_stranger(ir):
    _, load_a = ir.input_buffer("a", SHAPE)
    _, load_b = ir.input_buffer("b", SHAPE)
    restickify = copy_of(ir, "r", load_a, stick_on_dim_0())
    reader = copy_of(ir, "c", loader_of(restickify), tiled_layout(SHAPE))
    stranger = copy_of(ir, "u", load_b, tiled_layout(SHAPE))
    ops = operations(restickify, reader, stranger)
    assert touched_by_restickify(ops, V.graph) == {"r", "a", "c"}


def test_an_ea_shuffle_pins_its_source_and_the_op_that_reads_it(ir):
    _, load_a = ir.input_buffer("a", SHAPE)
    shuffle = copy_of(ir, "s", load_a, tiled_layout(SHAPE))
    shuffle.ea_shuffle = True
    reader = copy_of(ir, "c", loader_of(shuffle), tiled_layout(SHAPE))
    stranger = copy_of(ir, "u", load_a, tiled_layout(SHAPE))
    assert touched_by_ea_shuffle(operations(shuffle, reader, stranger)) == {
        "s",
        "a",
        "c",
    }


def test_a_gather_pins_its_index_and_its_table(ir):
    gather = make_gather_op(ir)
    _, load = ir.input_buffer("a", SHAPE)
    stranger = copy_of(ir, "u", load, tiled_layout(SHAPE))
    assert touched_by_indirect_access_layout(operations(gather, stranger)) == {
        "gather",
        "table",
        "idx",
    }


def test_a_scatter_pins_its_destination_values_and_index(ir):
    scatter = make_scatter_op(ir)
    found = touched_by_indirect_access_layout(operations(scatter))
    assert {"scatter", "dest", "idx", "values"} <= found


def test_a_typecast_pins_what_it_reads_and_a_same_width_copy_pins_nothing(ir):
    _, load_wide = ir.input_buffer("wide", SHAPE, torch.float32)
    _, load_a = ir.input_buffer("a", SHAPE)
    cast = copy_of(ir, "cast", load_wide, tiled_layout(SHAPE))
    same_width = copy_of(ir, "copy", load_a, tiled_layout(SHAPE))
    assert touched_by_staggered_ea_padding(operations(cast, same_width), V.graph) == {
        "cast",
        "wide",
    }


def test_an_upcast_to_dl16_to_fp32_pins_itself_and_its_input(ir):
    _, load_a = ir.input_buffer("a", SHAPE)
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(SHAPE)]
    upcast_layout = FixedTiledLayout(
        SPYRE,
        torch.float32,
        SHAPE,
        stride,
        SpyreTensorLayout(
            SHAPE,
            stride,
            torch.float32,
            [0, 1],
            ElementArrangement.DL16_TO_FP32,
        ),
    )
    upcast = copy_of(ir, "up", load_a, upcast_layout)
    assert touched_by_staggered_ea_padding(operations(upcast), V.graph) == {"up", "a"}


def test_an_in_place_write_and_a_loop_carry_storage_are_coupled(ir):
    scatter = make_scatter_op(ir)
    assert isinstance(scatter.layout, MutationLayoutSHOULDREMOVE)
    assert coupled_by_mutation(operations(scatter)) == {"scatter", "dest"}


def test_the_pinned_set_is_the_union_of_the_passes_and_the_graph_outputs(ir):
    _, load_a = ir.input_buffer("a", SHAPE)
    _, load_b = ir.input_buffer("b", SHAPE)
    restickify = copy_of(ir, "r", load_a, stick_on_dim_0())
    reader = copy_of(ir, "c", loader_of(restickify), tiled_layout(SHAPE))
    untouched = copy_of(ir, "u", load_b, tiled_layout(SHAPE))
    result = copy_of(ir, "out", loader_of(untouched), tiled_layout(SHAPE))
    operations(restickify, reader, untouched, result)
    V.graph.graph_outputs = [TensorBox(StorageBox(result))]
    pinned = pinned_stick_ops(V.graph)
    assert {"r", "a", "c", "out"} <= pinned
    assert "u" not in pinned
