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

"""Unit tests for the index scan order helper in nonstick_dim_order.py.

The topkindex kernel numbers the reduced dim by counting as it scans the device
dims of its input, outermost first. A read through a view that merges host dims
puts the reduced loop variable on several device dims, and
``_index_scan_order_stl`` gives the layout that holds them in host order
(#6880).
"""

import itertools
import unittest

import sympy
import torch

from torch_spyre._C import ElementArrangement, SpyreTensorLayout
from torch_spyre._inductor.nonstick_dim_order import _index_scan_order_stl
from torch_spyre._inductor.views import compute_coordinates

r, c, a = sympy.symbols("r c a", integer=True, nonnegative=True)


def _default_stl(size, dtype=torch.float16):
    """The layout a fresh host tensor of ``size`` gets on the device."""
    return SpyreTensorLayout(size, dtype)


def _coords(stl, ranges, index):
    return compute_coordinates(
        list(stl.device_size), list(stl.stride_map), ranges, index
    )


def _scan_count(stl, ranges, index, scan_sym):
    """The number the kernel gives each value of ``scan_sym``.

    It counts the device dims carrying ``scan_sym`` as nested loops, outermost
    first, so the count of an element is the rank of its coordinates on those
    dims. Returned for each value of ``scan_sym`` in turn, the other loop
    variables at zero.
    """
    coords = _coords(stl, ranges, index)
    dims = [i for i, coord in enumerate(coords) if scan_sym in coord.free_symbols]
    others = {sym: 0 for sym in ranges if sym != scan_sym}
    seen = [
        tuple(int(coords[i].subs({**others, scan_sym: value})) for i in dims)
        for value in range(ranges[scan_sym])
    ]
    scanned = list(itertools.product(*(range(stl.device_size[i]) for i in dims)))
    return [scanned.index(point) for point in seen]


class TestIndexScanOrderStl(unittest.TestCase):
    def test_two_merged_dims_out_of_host_order(self):
        """float16 [2, 4, 256] read as view(8, 256), reduced over dim 0 (#6880)."""
        stl = _default_stl([2, 4, 256])
        # Host dim 1 is held outside host dim 0.
        self.assertEqual(list(stl.device_size), [4, 4, 2, 64])
        self.assertEqual(list(stl.stride_map), [256, 64, 1024, 1])
        ranges = {r: 8, c: 256}
        index = 256 * r + c
        # Row a * 4 + b is counted as b * 2 + a.
        self.assertEqual(_scan_count(stl, ranges, index, r), [0, 2, 4, 6, 1, 3, 5, 7])

        new = _index_scan_order_stl(stl, _coords(stl, ranges, index), {r})

        self.assertIsNotNone(new)
        # The two dims of the row trade places; the stick dims stay.
        self.assertEqual(list(new.device_size), [2, 4, 4, 64])
        self.assertEqual(list(new.stride_map), [1024, 64, 256, 1])
        self.assertEqual(_scan_count(new, ranges, index, r), list(range(8)))
        # In host order, nothing is left to do.
        self.assertIsNone(_index_scan_order_stl(new, _coords(new, ranges, index), {r}))

    def test_three_merged_dims(self):
        stl = _default_stl([2, 3, 4, 128])
        ranges = {r: 24, c: 128}
        index = 128 * r + c
        self.assertNotEqual(_scan_count(stl, ranges, index, r), list(range(24)))

        new = _index_scan_order_stl(stl, _coords(stl, ranges, index), {r})

        self.assertIsNotNone(new)
        self.assertEqual(sorted(new.device_size), sorted(stl.device_size))
        self.assertEqual(_scan_count(new, ranges, index, r), list(range(24)))

    def test_unmerged_dim_is_left_alone(self):
        """One device dim has one order, whichever host dim is reduced."""
        stl = _default_stl([2, 4, 256])
        ranges = {a: 2, r: 4, c: 256}
        index = 1024 * a + 256 * r + c
        self.assertIsNone(_index_scan_order_stl(stl, _coords(stl, ranges, index), {r}))
        self.assertIsNone(_index_scan_order_stl(stl, _coords(stl, ranges, index), {a}))

    def test_other_dims_keep_their_place(self):
        """Only the dims of the reduced variable move: [2, 4, 3, 64] as (8, 3, 64)."""
        stl = _default_stl([2, 4, 3, 64])
        ranges = {r: 8, a: 3, c: 64}
        index = 192 * r + 64 * a + c
        coords = _coords(stl, ranges, index)
        moved = {i for i, coord in enumerate(coords) if r in coord.free_symbols}

        new = _index_scan_order_stl(stl, coords, {r})

        self.assertIsNotNone(new)
        for i in range(len(stl.device_size)):
            if i not in moved:
                self.assertEqual(new.device_size[i], stl.device_size[i])
                self.assertEqual(new.stride_map[i], stl.stride_map[i])
        self.assertEqual(_scan_count(new, ranges, index, r), list(range(8)))

    def test_padded_stick_keeps_its_padding(self):
        """A stick of 100 valid elements stays padded after the reorder."""
        stl = _default_stl([2, 4, 100])
        ranges = {r: 8, c: 100}
        index = 100 * r + c

        new = _index_scan_order_stl(stl, _coords(stl, ranges, index), {r})

        self.assertIsNotNone(new)
        self.assertEqual(new.element_arrangement, stl.element_arrangement)
        self.assertEqual(
            sorted(new.valid_elements.values()), sorted(stl.valid_elements.values())
        )
        self.assertEqual(_scan_count(new, ranges, index, r), list(range(8)))

    def test_stick_dims_keep_their_place(self):
        """A stick held on two device dims stays innermost (#6845)."""
        # Hand-built: host [K=2, A=2, B=4, N=32] held as device [B, A, K, N],
        # the stick being the last two dims.
        stl = SpyreTensorLayout(
            [4, 2, 2, 32],
            [32, 128, 256, 1],
            _default_stl([64]).device_dtype,
            {},
            ElementArrangement.STANDARD,
        )
        ranges = {r: 16, c: 32}
        index = 32 * r + c
        coords = _coords(stl, ranges, index)
        # The row is on both outer dims and on the outer stick dim.
        self.assertTrue(all(r in coords[i].free_symbols for i in range(3)))

        new = _index_scan_order_stl(stl, coords, {r})

        # The outer dims trade places. The stick dim holds the most significant
        # digit of the row, and still is not moved outside them.
        self.assertIsNotNone(new)
        self.assertEqual(list(new.device_size), [2, 4, 2, 32])
        self.assertEqual(list(new.stride_map), [128, 32, 256, 1])


if __name__ == "__main__":
    unittest.main()
