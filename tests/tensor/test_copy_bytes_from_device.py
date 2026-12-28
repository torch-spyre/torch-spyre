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

# Owner(s): ["module: spyre"]

"""Raw device -> pinned host copy (_copy_bytes_from_device).

The bytes of a Spyre allocation are copied as they are: no conversion, no
pageable staging. The reference is the same bytes read through an int8 alias of
the storage with the ordinary copy path. Needs a Spyre card.

Run with:
    python -m pytest tests/tensor/test_copy_bytes_from_device.py -v
"""

import unittest

import torch
from torch.testing._internal.common_utils import TestCase, run_tests

from torch_spyre._C import (
    SpyreTensorLayout,
    _copy_bytes_from_device,
    reinterpret_tensor_with_layout,
)


def _spyre_available() -> bool:
    try:
        torch.zeros(1, dtype=torch.float16, device="spyre")
        return True
    except Exception:
        return False


requires_spyre = unittest.skipUnless(_spyre_available(), "requires a Spyre card")


def _reference_bytes(dev: torch.Tensor) -> torch.Tensor:
    """Device bytes of ``dev``, through an int8 alias of its whole storage."""
    n = dev.untyped_storage().nbytes()
    m = n // 128
    stl = SpyreTensorLayout([m, 128], torch.int8)
    alias = torch.empty(0, dtype=torch.int8, device=dev.device)
    alias.set_(dev.untyped_storage(), 0, [m, 128], [128, 1])
    view = reinterpret_tensor_with_layout(alias, (m, 128), (128, 1), 0, stl)
    return view.cpu().reshape(-1).view(torch.uint8)


class TestCopyBytesFromDevice(TestCase):
    def setUp(self):
        torch.manual_seed(0xD2)

    @requires_spyre
    def test_whole_allocation_matches_reference(self):
        dev = torch.randn(1 << 20, dtype=torch.float16).to("spyre")
        out = torch.empty(
            dev.untyped_storage().nbytes(), dtype=torch.uint8
        ).pin_memory()
        _copy_bytes_from_device(dev, out, 0)
        self.assertEqual(out, _reference_bytes(dev))

    @requires_spyre
    def test_offset_range_matches_reference(self):
        dev = torch.randn(1 << 20, dtype=torch.float16).to("spyre")
        ref = _reference_bytes(dev)
        off, n = 4096, 1 << 16
        out = torch.empty(n, dtype=torch.uint8).pin_memory()
        _copy_bytes_from_device(dev, out, off)
        self.assertEqual(out, ref[off : off + n])

    @requires_spyre
    def test_pageable_destination_is_refused(self):
        dev = torch.zeros(4096, dtype=torch.float16).to("spyre")
        out = torch.empty(8192, dtype=torch.uint8)
        with self.assertRaisesRegex(RuntimeError, "pinned"):
            _copy_bytes_from_device(dev, out, 0)

    @requires_spyre
    def test_unaligned_range_is_refused_and_stream_stays_usable(self):
        dev = torch.randn(1 << 20, dtype=torch.float16).to("spyre")
        ref = _reference_bytes(dev)
        out = torch.empty(256, dtype=torch.uint8).pin_memory()
        # Offset and length must be multiples of 128 bytes. Refused before enqueue.
        with self.assertRaisesRegex(RuntimeError, "multiples of 128"):
            _copy_bytes_from_device(dev, out[:100], 0)
        with self.assertRaisesRegex(RuntimeError, "multiples of 128"):
            _copy_bytes_from_device(dev, out[:128], 64)
        # A refused call must not leave the stream in an error state.
        _copy_bytes_from_device(dev, out, 128)
        self.assertEqual(out, ref[128:384])

    @requires_spyre
    def test_range_outside_allocation_is_refused(self):
        dev = torch.zeros(4096, dtype=torch.float16).to("spyre")
        out = torch.empty(1 << 20, dtype=torch.uint8).pin_memory()
        with self.assertRaises(RuntimeError):
            _copy_bytes_from_device(dev, out, 0)


if __name__ == "__main__":
    run_tests()
