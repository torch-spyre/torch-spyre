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
from unittest import mock

import sympy
import torch
from torch._inductor.dependencies import MemoryDep, ReadWrites
from torch._inductor.ir import FixedLayout

from torch_spyre._C import ElementArrangement, SpyreTensorLayout, get_device_dtype
from torch_spyre._inductor import enforce_indirect_access_layout as eial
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
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.op_spec import IndirectAccess
from torch_spyre._inductor.views import UnalignedStickSplit
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1, target_hardware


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
            self._retile(SPYRE_V1.span_limit // 128 + 1)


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
        ):
            with self.assertRaises(UnalignedStickSplit) as raised:
                sog = SpyreOptimizationGraph([], 0, target_hardware())
                eial._materialize_unaligned_scatter_source(sog, graph, op, set())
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


if __name__ == "__main__":
    unittest.main()
