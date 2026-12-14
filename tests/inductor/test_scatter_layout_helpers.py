# Copyright 2025 The Torch-Spyre Authors.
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

"""Unit tests for scatter layout enforcement helper functions.

Tests the core layout-checking logic in nonstick_dim_order.py:
- _dim_order_is_compliant: checks if indirect dim is at device position 0
- _indirect_stride_idx: finds which coordinate carries IndirectAccess
- _ia_rotate_stl: constructs compliant layout by rotating dimensions
- _retile_entry_per_stick: re-tiles when the indexed coordinate is the stick
"""

import unittest
from dataclasses import replace
from unittest import mock

import sympy
import torch
from torch._inductor.dependencies import MemoryDep, ReadWrites
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    NoneAsConstantBuffer,
    Pointwise,
    ReinterpretView,
    Scatter,
    ShapeAsConstantBuffer,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V

from torch_spyre._C import ElementArrangement, SpyreTensorLayout, get_device_dtype
from torch_spyre._inductor import enforce_indirect_access_layout as eial
from torch_spyre._inductor import nonstick_dim_order as ndo
from torch_spyre._inductor.enforce_indirect_access_layout import (
    _dense_scatter_source_stl,
)
from torch_spyre._inductor.nonstick_dim_order import (
    _dim_order_is_compliant,
    _ia_rotate_stl,
    _indirect_stride_idx,
    _is_permutation_of,
    _retile_entry_per_stick,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout, SpyreConstantFallback
from torch_spyre._inductor.loop_node import LoopNode
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.op_spec import IndirectAccess
from torch_spyre._inductor.views import UnalignedStickSplit
from torch_spyre._inductor.work_division import MAX_SPAN_BYTES


class TestDimOrderCompliance(unittest.TestCase):
    """Tests for _dim_order_is_compliant."""

    def test_indirect_at_position_0_is_compliant(self):
        """Indirect dim at device position 0 (outermost): compliant."""
        _ds = [8, 2, 1, 64]
        stl = SpyreTensorLayout(
            device_size=_ds,
            stride_map=[128, 64, 0, 1],
            device_dtype=get_device_dtype(torch.float16),
            valid_elements={(0,): 8, (1, 3): 128, (2,): 1},
        )
        # stride_idx from right: 3 (rightmost coordinate)
        # device_pos = 4 - 1 - 3 = 0 ✓
        self.assertTrue(_dim_order_is_compliant(stl, stride_idx=3))

    def test_indirect_at_position_1_non_compliant(self):
        """Indirect dim at device position 1: non-compliant."""
        _ds = [2, 8, 1, 64]
        stl = SpyreTensorLayout(
            device_size=_ds,
            stride_map=[512, 64, 0, 1],
            device_dtype=get_device_dtype(torch.float16),
            valid_elements={(0,): 2, (1, 3): 512, (2,): 1},
        )
        # stride_idx from right: 2
        # device_pos = 4 - 1 - 2 = 1 ✗
        self.assertFalse(_dim_order_is_compliant(stl, stride_idx=2))

    def test_indirect_at_position_2_non_compliant(self):
        """Indirect dim at device position 2: non-compliant."""
        _ds = [2, 4, 1, 64]
        stl = SpyreTensorLayout(
            device_size=_ds,
            stride_map=[256, 64, 0, 1],
            device_dtype=get_device_dtype(torch.float16),
            valid_elements={(0,): 2, (1, 3): 256, (2,): 1},
        )
        # stride_idx from right: 1
        # device_pos = 4 - 1 - 1 = 2 ✗
        self.assertFalse(_dim_order_is_compliant(stl, stride_idx=1))


class TestIndirectStrideIdx(unittest.TestCase):
    """Tests for _indirect_stride_idx."""

    def test_finds_indirect_access_marker(self):
        """Finds coordinate carrying IndirectAccess marker."""
        idx_sym = sympy.Symbol("idx")
        coords = [
            IndirectAccess(idx_sym),
            sympy.S(0),
            sympy.S(0),
            sympy.S(1),
        ]
        access_subs = {}
        stride_idx = _indirect_stride_idx(coords, access_subs)
        self.assertEqual(stride_idx, 3)  # rightmost is index 0, so 3 from left

    def test_finds_indirect_after_substitution(self):
        """Finds IndirectAccess after applying substitutions."""
        idx_sym = sympy.Symbol("idx")
        coords = [
            idx_sym,
            sympy.S(0),
            sympy.S(0),
            sympy.S(1),
        ]
        access_subs = {idx_sym: IndirectAccess(sympy.Symbol("index_buffer"))}
        stride_idx = _indirect_stride_idx(coords, access_subs)
        self.assertEqual(stride_idx, 3)

    def test_returns_none_no_indirect(self):
        """Returns None when no IndirectAccess found."""
        coords = [
            sympy.S(0),
            sympy.S(1),
            sympy.S(2),
            sympy.S(3),
        ]
        access_subs = {}
        stride_idx = _indirect_stride_idx(coords, access_subs)
        self.assertIsNone(stride_idx)

    def test_finds_first_indirect_from_right(self):
        """Returns stride_idx (0-indexed from right) of first IndirectAccess."""
        idx_sym = sympy.Symbol("idx")
        coords = [
            IndirectAccess(idx_sym),
            IndirectAccess(sympy.Symbol("idx2")),
            sympy.S(0),
            sympy.S(1),
        ]
        access_subs = {}
        stride_idx = _indirect_stride_idx(coords, access_subs)
        # rightmost IndirectAccess is at index 1 in original list
        # which is index 2 in reversed list (4 - 1 - 1 = 2)
        self.assertEqual(stride_idx, 2)


class TestIaRotateStl(unittest.TestCase):
    """Tests for _ia_rotate_stl."""

    def test_rotate_indirect_to_position_0(self):
        """Rotates indirect dim from position 1 to position 0."""
        _ds = [2, 4, 1, 64]
        original_stl = SpyreTensorLayout(
            device_size=_ds,
            stride_map=[256, 64, 0, 1],
            device_dtype=get_device_dtype(torch.float16),
            valid_elements={(0,): 2, (1, 3): 256, (2,): 1},
        )
        required_stl = _ia_rotate_stl(original_stl, indirect_device_pos=1)

        # Should move dim 1 (size 4) to position 0
        self.assertEqual(required_stl.device_size[0], 4)
        # Stick (pos 3, size 64) should stay at end
        self.assertEqual(required_stl.device_size[3], 64)
        self.assertEqual(required_stl.stride_map[3], 1)

    def test_already_at_position_0_unchanged(self):
        """Returns same STL when indirect already at position 0."""
        _ds = [8, 2, 1, 64]
        original_stl = SpyreTensorLayout(
            device_size=_ds,
            stride_map=[128, 64, 0, 1],
            device_dtype=get_device_dtype(torch.float16),
            valid_elements={(0,): 8, (1, 3): 128, (2,): 1},
        )
        required_stl = _ia_rotate_stl(original_stl, indirect_device_pos=0)

        self.assertEqual(required_stl.device_size, original_stl.device_size)
        self.assertEqual(required_stl.stride_map, original_stl.stride_map)

    def test_rotate_indirect_from_position_1(self):
        """Rotates indirect dim from position 1 to position 0."""
        _ds = [2, 8, 1, 64]
        original_stl = SpyreTensorLayout(
            device_size=_ds,
            stride_map=[512, 64, 0, 1],
            device_dtype=get_device_dtype(torch.float16),
            valid_elements={(0,): 2, (1, 3): 512, (2,): 1},
        )
        required_stl = _ia_rotate_stl(original_stl, indirect_device_pos=1)

        # Dim 1 (size 8) moves to position 0
        self.assertEqual(required_stl.device_size[0], 8)
        # Dim 0 (size 2) should move to position 1
        self.assertEqual(required_stl.device_size[1], 2)
        # Stick (pos 3, size 64) stays at end
        self.assertEqual(required_stl.device_size[3], 64)


class TestIndirectInsideStick(unittest.TestCase):
    """The re-tile taken when the indexed coordinate is the stick.

    Rotating cannot repair that case: it lists the stick twice and grows the
    rank, which the gather then reads garbage through.
    """

    def _table(self, entries, device_size=None, stride_map=None, valid_elements=None):
        """A 1-D bf16 table read at an indirect index, and its device layout."""
        entry = sympy.Symbol("e", integer=True, nonnegative=True)
        dep = MemoryDep("table", entry, (entry,), (entries,))
        host = FixedLayout(torch.device("cpu"), torch.bfloat16, [entries], [1])
        if device_size is None:
            stl = SpyreTensorLayout([entries], [1], torch.bfloat16, [0])
        else:
            stl = SpyreTensorLayout(
                device_size=device_size,
                stride_map=stride_map,
                device_dtype=get_device_dtype(torch.bfloat16),
                valid_elements=valid_elements,
            )
        access_subs = {entry: IndirectAccess(sympy.Symbol("index_buffer"))}
        return stl, host, dep, access_subs

    def _retile(self, entries, **layout):
        stl, host, dep, access_subs = self._table(entries, **layout)
        return _retile_entry_per_stick(stl, host, dep, None, access_subs, None)

    def test_retiles_to_one_entry_per_stick(self):
        """Entries get their own outermost dim; the stick maps to no host dim."""
        required_stl = self._retile(128)

        self.assertEqual(list(required_stl.device_size), [128, 64])
        self.assertEqual(list(required_stl.stride_map), [1, 0])

    def test_entries_moved_out_of_a_spare_size1_dim(self):
        """A spare size-1 dim takes the entries, then a reorder puts them first."""
        required_stl = self._retile(
            128,
            device_size=[2, 1, 64],
            stride_map=[64, 0, 1],
            valid_elements={(0, 2): 128, (1,): 1},
        )

        # The layout a host [N, 1] input already receives.
        self.assertEqual(list(required_stl.device_size), [128, 1, 64])
        self.assertEqual(list(required_stl.stride_map), [1, 0, 0])

    def test_entry_count_comes_from_the_host_extent(self):
        """A 100-entry table keeps its length, not the 128 slots it sits in."""
        self.assertEqual(list(self._retile(100).device_size), [100, 64])

    def test_table_within_one_stick(self):
        """Fewer entries than a stick holds: the tile dim carries no index."""
        for entries in (2, 63):
            with self.subTest(entries=entries):
                required_stl = self._retile(entries)
                self.assertEqual(list(required_stl.device_size), [entries, 64])

    def test_retile_is_not_a_permutation(self):
        """A re-tile has to go through a copy, not a producer relabel."""
        original_stl = self._table(128)[0]

        self.assertFalse(_is_permutation_of(original_stl, self._retile(128)))

    def test_rotation_is_a_permutation(self):
        """A rotation only reorders dims, so relabelling stays safe."""
        original_stl = SpyreTensorLayout(
            device_size=[2, 8, 1, 64],
            stride_map=[512, 64, 0, 1],
            device_dtype=get_device_dtype(torch.float16),
            valid_elements={(0,): 2, (1, 3): 512, (2,): 1},
        )
        required_stl = _ia_rotate_stl(original_stl, indirect_device_pos=1)

        self.assertTrue(_is_permutation_of(original_stl, required_stl))

    def test_rejects_a_table_over_the_span_limit(self):
        """One stick per entry must still fit a core's span."""
        with self.assertRaises(Unsupported):
            self._retile(MAX_SPAN_BYTES // 128 + 1)


class TestDenseScatterSourceStl(unittest.TestCase):
    def test_preserves_logical_dtype_and_element_arrangement(self):
        host_size = [1, 64, 8, 2, 1, 128]
        host_stride = [131072, 2048, 256, 128, 128, 1]
        _ds = [128, 8, 4, 1, 64]
        source_stl = SpyreTensorLayout(
            _ds,
            [256, 32768, 64, 262144, 1],
            get_device_dtype(torch.bfloat16),
            {(0,): 128, (1,): 8, (2, 4): 256, (3,): 1},
            ElementArrangement.FP32_TO_DL16,
        )
        layout = FixedTiledLayout(
            torch.device("spyre"),
            torch.bfloat16,
            host_size,
            host_stride,
            source_stl,
        )

        dense = _dense_scatter_source_stl(layout)

        self.assertEqual(dense.device_dtype, source_stl.device_dtype)
        self.assertEqual(dense.element_arrangement, source_stl.element_arrangement)
        self.assertEqual(
            dense,
            SpyreTensorLayout(
                host_size,
                host_stride,
                torch.bfloat16,
                list(range(len(host_size))),
                source_stl.element_arrangement,
            ),
        )


class TestMaterializeUnalignedScatterSourceSkipsDense(unittest.TestCase):
    """``_materialize_unaligned_scatter_source`` skips a source that is already
    dense, judged by geometry alone (#6850).

    ``_dense_scatter_source_stl`` rebuilds the layout from host sizes, so its
    ``valid_elements`` can differ from the source's.  Alignment does not read
    ``valid_elements`` today, so with ``==`` the source would be retried with an
    identical geometry, fail the same way, and still not be materialized.  The
    only effect of the skip is the alignment attempt it saves, so the test
    counts those.  If alignment comes to read ``valid_elements`` (e.g. #741),
    the skip changes the outcome and this should become a test of that.
    """

    HOST_SIZE = [4, 128]
    HOST_STRIDE = [128, 1]

    def _source_buf(self, device_layout):
        layout = FixedTiledLayout(
            torch.device("spyre"),
            torch.float16,
            self.HOST_SIZE,
            self.HOST_STRIDE,
            device_layout,
        )
        return mock.Mock(get_layout=mock.Mock(return_value=layout))

    def _alignment_attempts(self, source_stl):
        """Run the function on a scatter whose one direct read has
        ``source_stl``; return the number of alignment attempts."""
        d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
        source = MemoryDep("src", 128 * d0 + d1, (d0, d1), (4, 128))
        op = mock.Mock(
            get_read_writes=mock.Mock(return_value=ReadWrites({source}, set(), set()))
        )
        graph = mock.Mock(
            get_buffer=mock.Mock(return_value=self._source_buf(source_stl))
        )
        error = UnalignedStickSplit(0, d1, 16, 32)
        with (
            mock.patch.object(eial, "_scatter_alignment_inputs", return_value=object()),
            mock.patch.object(eial, "align_tensors_pure", side_effect=error) as align,
            mock.patch.object(
                eial, "_resolve_mutation_target", return_value=("dst", None)
            ),
            mock.patch.object(
                eial, "_find_scatter_index_buf_names", return_value=set()
            ),
        ):
            with self.assertRaises(UnalignedStickSplit) as raised:
                eial._materialize_unaligned_scatter_source(graph, op, set())
        # Nothing resolves the split, so the original error comes back.
        self.assertIs(raised.exception, error)
        return align.call_count

    def test_dense_source_with_other_valid_elements_is_skipped(self):
        dense = _dense_scatter_source_stl(
            FixedTiledLayout(
                torch.device("spyre"),
                torch.float16,
                self.HOST_SIZE,
                self.HOST_STRIDE,
                SpyreTensorLayout(
                    self.HOST_SIZE, self.HOST_STRIDE, torch.float16, [0, 1]
                ),
            )
        )
        padded = SpyreTensorLayout(
            list(dense.device_size),
            list(dense.stride_map),
            dense.device_dtype,
            {key: extent - 1 for key, extent in dense.valid_elements.items()},
        )
        # Without this the test would pass with an == comparison too.
        self.assertTrue(padded.equals_ignoring_valid_elements(dense))
        self.assertNotEqual(padded, dense)
        # One attempt for the scatter as it is; no retry for the dense source.
        self.assertEqual(self._alignment_attempts(padded), 1)

    def test_non_dense_source_is_retried(self):
        """Control: the setup above reaches the density check, and a source
        that is not dense is retried in its dense layout."""
        transposed = SpyreTensorLayout(
            self.HOST_SIZE, self.HOST_STRIDE, torch.float16, [1, 0]
        )
        self.assertEqual(self._alignment_attempts(transposed), 2)


class TestFreshScatterOutput(unittest.TestCase):
    """Use real IR to check both the permitted rewrite and conservative copies."""

    def setUp(self):
        self.graph = GraphLowering(fx.symbolic_trace(lambda: None))
        ctx = V.set_graph_handler(self.graph)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        self.graph.operations = []
        self.graph.graph_outputs = []
        self.graph.nonstick_deferred = []
        self.device = torch.device("spyre")
        self.size = [17, 128]  # includes a non-stick-aligned sentinel token row
        self.current = SpyreTensorLayout(
            [2, 17, 64],
            [64, 128, 1],
            get_device_dtype(torch.float16),
            {(0, 2): 128, (1,): 17},
        )

    def register(self, buf):
        buf.operation_name = buf.get_name()
        self.graph.name_to_buffer[buf.get_name()] = buf
        self.graph.name_to_op[buf.get_name()] = buf
        return buf

    def input(self, name, size):
        buf = InputBuffer(
            name=name, layout=FixedLayout(self.device, torch.float16, size)
        )
        self.graph.name_to_buffer[name] = buf
        self.graph.graph_inputs[name] = TensorBox(StorageBox(buf))
        return buf

    def pointwise(self, name, inner_fn, size):
        return self.register(
            ComputedBuffer(
                name=name,
                layout=FixedLayout(self.device, torch.float16, size),
                data=Pointwise(
                    device=self.device,
                    dtype=torch.float16,
                    inner_fn=inner_fn,
                    ranges=size,
                ),
            )
        )

    def make(self, *, nonconstant=False, column_gather=False):
        constant = SpyreConstantFallback(
            torch.ops.spyre.constant.default, 0, torch.float16, self.device
        )
        self.input("values", [8, 128])
        self.input("indices", [8])
        if nonconstant:
            self.input("initial", self.size)
        dest = self.pointwise(
            "dest",
            lambda i: V.ops.load(
                "initial" if nonconstant else constant.get_name(),
                128 * i[0] + i[1] if nonconstant else 0,
            ),
            self.size,
        )
        dest.committed_stl = self.current
        gather = self.pointwise(
            "gather",
            lambda i: V.ops.load(
                "dest",
                (
                    128 * i[0]
                    + V.ops.indirect_indexing(V.ops.load("indices", i[1]), 128)
                    if column_gather
                    else 128 * V.ops.indirect_indexing(V.ops.load("indices", i[0]), 17)
                    + i[1]
                ),
            ),
            [8, 8] if column_gather else [8, 128],
        )
        scatter = self.register(
            ComputedBuffer(
                name="scatter",
                layout=MutationLayoutSHOULDREMOVE(dest),
                data=Scatter(
                    device=self.device,
                    dtype=torch.float16,
                    inner_fn=lambda i: V.ops.load("values", 128 * i[0] + i[1]),
                    ranges=[8, 128],
                    output_indexer=lambda i: [
                        V.ops.indirect_indexing(V.ops.load("indices", i[0]), 17),
                        i[1],
                    ],
                ),
            )
        )
        inner = LoopNode("inner", [gather, scatter], induction=None, trip_count=2)
        outer = LoopNode("outer", [inner], induction=None, trip_count=3)
        self.graph.operations = [constant, dest, outer]
        self.graph.graph_outputs = [TensorBox(StorageBox(dest))]
        return dest, scatter, inner

    def decide(self, scatter):
        ndo._apply_scatter_ia_constraint(scatter, {"dest"}, {}, LoopProgram(self.graph))
        self.assertEqual(len(self.graph.nonstick_deferred), 1)
        return self.graph.nonstick_deferred[0]

    def test_fresh_output_uses_one_allocation_layout_and_keeps_output_metadata(self):
        dest, scatter, _ = self.make()
        entry = self.decide(scatter)
        self.assertEqual(entry.kind, "producer_rewrite")
        self.assertEqual(list(entry.required_stl.device_size), [17, 2, 64])
        self.assertEqual(dest.committed_stl, self.current)  # deferred, not relabeled
        dest.layout = FixedTiledLayout(
            self.device, torch.float16, self.size, [128, 1], self.current
        )
        ndo.reorder_nonstick_dims_mutation(self.graph)
        self.assertEqual(dest.layout.device_layout, entry.required_stl)
        self.assertEqual(list(dest.get_size()), self.size)
        self.assertEqual(list(dest.get_stride()), [128, 1])
        self.assertIs(self.graph.graph_outputs[0].get_layout(), dest.layout)
        self.assertIs(scatter.layout.get_buffer(), dest)

    def test_constant_none_and_shape_outputs_do_not_block_the_rewrite(self):
        _, scatter, _ = self.make()
        self.graph.graph_outputs.extend(
            [NoneAsConstantBuffer(), ShapeAsConstantBuffer(expr=sympy.Integer(17))]
        )
        self.assertEqual(self.decide(scatter).kind, "producer_rewrite")

    def test_nonconstant_output_keeps_copy(self):
        _, scatter, _ = self.make(nonconstant=True)
        self.assertEqual(self.decide(scatter).kind, "copy")

    def test_fill_inside_loop_keeps_copy(self):
        dest, scatter, inner = self.make()
        self.graph.operations.remove(dest)
        inner.body.insert(0, dest)
        self.assertEqual(self.decide(scatter).kind, "copy")

    def test_partial_fill_keeps_copy(self):
        dest, scatter, _ = self.make()
        dest.data = replace(dest.data, ranges=[16, 128])
        self.assertEqual(self.decide(scatter).kind, "copy")

    def test_conflicting_gather_axis_keeps_copy(self):
        _, scatter, _ = self.make(column_gather=True)
        self.assertEqual(self.decide(scatter).kind, "copy")

    def test_conflicting_scatter_axis_keeps_copy(self):
        dest, scatter, inner = self.make()
        other = self.register(
            ComputedBuffer(
                name="column_scatter",
                layout=MutationLayoutSHOULDREMOVE(dest),
                data=Scatter(
                    device=self.device,
                    dtype=torch.float16,
                    inner_fn=lambda i: V.ops.load("values", 128 * i[0] + i[1]),
                    ranges=[8, 8],
                    output_indexer=lambda i: [
                        i[0],
                        V.ops.indirect_indexing(V.ops.load("indices", i[1]), 128),
                    ],
                ),
            )
        )
        inner.body.append(other)
        self.assertEqual(self.decide(scatter).kind, "copy")

    def test_output_prefix_view_preserves_logical_metadata(self):
        dest, scatter, _ = self.make()
        view = ReinterpretView(
            data=StorageBox(dest),
            layout=FixedLayout(self.device, torch.float16, [16, 128], [128, 1]),
        )
        self.graph.graph_outputs = [view]
        entry = self.decide(scatter)
        self.assertEqual(entry.kind, "producer_rewrite")
        dest.layout = FixedTiledLayout(
            self.device, torch.float16, self.size, [128, 1], self.current
        )
        ndo.reorder_nonstick_dims_mutation(self.graph)
        from torch_spyre._inductor.parallel_precompile import _output_specs

        spec = _output_specs(self.graph)[0]
        self.assertEqual(spec[0], "view")
        self.assertEqual(spec[1:6], (self.size, [128, 1], [16, 128], [128, 1], 0))
        self.assertEqual(spec[-1], repr(entry.required_stl))

    def test_output_transpose_keeps_copy(self):
        dest, scatter, _ = self.make()
        self.graph.graph_outputs = [
            ReinterpretView(
                data=StorageBox(dest),
                layout=FixedLayout(self.device, torch.float16, [128, 17], [1, 128]),
            )
        ]
        self.assertEqual(self.decide(scatter).kind, "copy")

    def test_output_offset_keeps_copy(self):
        dest, scatter, _ = self.make()
        self.graph.graph_outputs = [
            ReinterpretView(
                data=StorageBox(dest),
                layout=FixedLayout(
                    self.device, torch.float16, [16, 128], [128, 1], offset=128
                ),
            )
        ]
        self.assertEqual(self.decide(scatter).kind, "copy")

    def test_mutation_view_keeps_copy(self):
        dest, scatter, _ = self.make()
        scatter.layout = MutationLayoutSHOULDREMOVE(
            ReinterpretView(
                data=StorageBox(dest),
                layout=FixedLayout(self.device, torch.float16, self.size),
            )
        )
        self.assertEqual(self.decide(scatter).kind, "copy")

    def test_unknown_reader_keeps_copy(self):
        _, scatter, inner = self.make()
        with mock.patch.object(
            inner.body[0], "get_read_writes", side_effect=RuntimeError("unknown")
        ):
            self.assertEqual(self.decide(scatter).kind, "copy")

    def test_alias_keeps_copy(self):
        _, scatter, inner = self.make()
        with mock.patch.object(
            inner.body[0], "get_inputs_that_alias_output", return_value=["dest"]
        ):
            self.assertEqual(self.decide(scatter).kind, "copy")

    def test_caller_owned_destination_keeps_copy(self):
        dest, scatter, _ = self.make()
        caller = self.input("caller", self.size)
        caller.layout = FixedTiledLayout(
            self.device, torch.float16, self.size, [128, 1], self.current
        )
        scatter.layout = MutationLayoutSHOULDREMOVE(caller)
        self.assertEqual(self.decide(scatter).kind, "copy")
        self.assertEqual(caller.layout.device_layout, self.current)


if __name__ == "__main__":
    unittest.main()
