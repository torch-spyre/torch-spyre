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


"""Eager ``dist.scatter`` on the spyreccl backend."""

import os

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

from utils import _unique_rank_input

# Skip all tests if RANK is not defined, or WORLD_SIZE is not set or less than 2
if "RANK" not in os.environ:
    pytest.skip(
        "RANK environment variable not defined, skipping distributed tests",
        allow_module_level=True,
    )

if "WORLD_SIZE" not in os.environ:
    pytest.skip(
        "WORLD_SIZE environment variable not defined, skipping distributed tests",
        allow_module_level=True,
    )

try:
    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if world_size < 2:
        pytest.skip(
            f"WORLD_SIZE is {world_size}, need at least 2 for distributed tests",
            allow_module_level=True,
        )
except ValueError:
    pytest.skip(
        "WORLD_SIZE environment variable is not a valid integer, skipping distributed tests",
        allow_module_level=True,
    )

DEVICE = torch.device(f"spyre:{os.getenv('RANK', '0')}")
C10D_BACKEND = "spyreccl"


@instantiate_parametrized_tests
class TestScatter(TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up the distributed environment once for all tests."""
        if not dist.distributed_c10d.is_backend_available(C10D_BACKEND):
            raise RuntimeError(f"Error: Missing the C10 Backend {C10D_BACKEND}")
        if C10D_BACKEND != dist.get_default_backend_for_device("spyre"):
            raise RuntimeError(
                f"Error: Missing a C10 Backend for 'spyre'! Expected {C10D_BACKEND}"
            )

        if not dist.is_initialized():
            dist.init_process_group(f"cpu:gloo,spyre:{C10D_BACKEND}")

        cls.comm_size = dist.get_world_size()
        cls.comm_rank = dist.get_rank()

    @classmethod
    def tearDownClass(cls):
        """Clean up the distributed environment after all tests."""
        if dist.is_initialized():
            dist.destroy_process_group()

    def _finish(self, work, async_op):
        if async_op:
            self.assertIsNotNone(work, "async_op=True must return a Work handle")
            work.wait()
            self.assertTrue(work.is_completed())
        else:
            self.assertIsNone(work, "async_op=False must return None")

    # Per-rank chunk shapes. (64,) is one stick; (1, 64) has A == 1, so the
    # staging permute is trivial; (4, 128) has a last dim of two sticks, so its
    # default device layout tiles dim 1 outside dim 0; (3, 104) pads every
    # row; (2, 3, 64) is 3-D, so the result is copied into the output. A naive
    # flat-slab split gets the last three wrong.
    CHUNKS = [(64,), (1, 64), (4, 128), (3, 104), (2, 3, 64)]

    def _root_input(self, src, chunk, dtype):
        # Values that differ between rows and ranks, so a transfer that hands
        # out the wrong device slab cannot match.
        shape = (self.comm_size * chunk[0], *chunk[1:])
        return _unique_rank_input(src, shape, dtype)

    def _scatter_list(self, src, chunk, dtype):
        x = self._root_input(src, chunk, dtype)
        return [c.contiguous().to(DEVICE) for c in x.chunk(self.comm_size)]

    def _expected(self, src, chunk, dtype):
        x = self._root_input(src, chunk, dtype)
        return x.chunk(self.comm_size)[self.comm_rank]

    @parametrize("chunk", CHUNKS)
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("root", ["first", "last"])
    @parametrize("async_op", [False, True])
    def test_scatter(self, chunk, dtype, root, async_op):
        src = 0 if root == "first" else self.comm_size - 1
        scatter_list = None
        if self.comm_rank == src:
            scatter_list = self._scatter_list(src, chunk, dtype)
        out = torch.zeros(chunk, dtype=dtype, device=DEVICE)
        work = dist.scatter(out, scatter_list, src=src, async_op=async_op)
        self._finish(work, async_op)
        self.assertEqual(out.cpu(), self._expected(src, chunk, dtype), rtol=0, atol=0)
        if scatter_list is not None:
            # The root's inputs are staged, not modified.
            expected_inputs = self._root_input(src, chunk, dtype).chunk(self.comm_size)
            for got, want in zip(scatter_list, expected_inputs):
                self.assertEqual(got.cpu(), want, rtol=0, atol=0)

    def test_rejects_unaligned_1d_chunk(self):
        # Checked on every rank before any transfer, so no rank is left
        # waiting on the others.
        out = torch.zeros(32, dtype=torch.float16, device=DEVICE)
        scatter_list = None
        if self.comm_rank == 0:
            scatter_list = [
                torch.zeros(32, dtype=torch.float16, device=DEVICE)
                for _ in range(self.comm_size)
            ]
        with self.assertRaisesRegex(RuntimeError, "must be a multiple of the stick"):
            dist.scatter(out, scatter_list, src=0)


if __name__ == "__main__":
    run_tests()
