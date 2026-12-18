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

"""Indirect loads fused into a bmm operand (RFC 5979, sparse MoE expert weights).

A gather whose only consumer is a bmm stays inlined in the bmm's ``inner_fn``
(``patches.spyre_has_large_inner_fn``), so one ``batchmatmul`` op carries both
the matmul layout rules and the indirect access. The expert id selects a slice
of the weight along its leading (batch) dim, as RFC A23/A24/A27 do.

Shapes are scaled down from the RFC prefill step: ``g`` slots of ``G`` tokens,
``K = dmodel``, ``N = dff_e``, ``E`` experts. The slot count is a multiple of
32 (one int32 index stick); a batch of 2 is pinned as a backend gap below.
"""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(__file__))
from indirect_access_common import run_e2e  # noqa: E402

# fp16 output: a sum over K=128 of values in [0, 1) reaches about 44, whose fp16
# ulp is 0.03. The fused result and the fp32 CPU reference differ by a few ulps
# of accumulation (measured: max 0.16 at this scale), so the bounds allow about
# 8 ulps at the largest magnitude and 1% relative elsewhere.
FP16_ATOL = 0.25
FP16_RTOL = 1e-2

E, G, K, N = 4, 64, 128, 128


def _expert_bmm(x, w, ex):
    return torch.bmm(x, w[ex])


class TestFusedBmmIndirectAccess(unittest.TestCase):
    def test_expert_gather_prefill(self):
        """RFC A23: bmm(exp_in[g,G,K], W[E,K,N][ex]), one expert id per slot.

        The ids repeat across slots, which is a legal read of the weight.
        """
        torch.manual_seed(0)
        g = 32
        x = torch.rand(g, G, K, dtype=torch.float16).to("spyre")
        w = torch.rand(E, K, N, dtype=torch.float16).to("spyre")
        ex = torch.randint(0, E, (g,), dtype=torch.int32).to("spyre")
        run_e2e(self, _expert_bmm, x, w, ex, atol=FP16_ATOL, rtol=FP16_RTOL)

    def test_expert_gather_decode_single_expert(self):
        """RFC B19 decode shape: a one-id index, a partial int32 stick, fused."""
        torch.manual_seed(1)
        b = 32
        x = torch.rand(1, b, K, dtype=torch.float16).to("spyre")
        w = torch.rand(E, K, N, dtype=torch.float16).to("spyre")
        sel = torch.full((1,), 2, dtype=torch.int32).to("spyre")
        run_e2e(self, _expert_bmm, x, w, sel, atol=FP16_ATOL, rtol=FP16_RTOL)

    def test_gather_with_second_consumer_is_not_fused(self):
        """A gather read by the bmm and by a second op is not fused. It is
        realized as before, and the bmm must still read the right expert rows."""
        torch.manual_seed(2)
        g = 32
        x = torch.rand(g, G, K, dtype=torch.float16).to("spyre")
        w = torch.rand(E, K, N, dtype=torch.float16).to("spyre")
        ex = torch.randint(0, E, (g,), dtype=torch.int32).to("spyre")

        def kernel(x, w, ex):
            gathered = w[ex]
            return torch.bmm(x, gathered) + gathered.sum(dim=1, keepdim=True)

        run_e2e(self, kernel, x, w, ex, atol=FP16_ATOL, rtol=FP16_RTOL)

    def test_expert_gather_batch_two(self):
        """Two slots: a partial int32 stick, fused."""
        torch.manual_seed(3)
        x = torch.rand(2, G, K, dtype=torch.float16).to("spyre")
        w = torch.rand(E, K, N, dtype=torch.float16).to("spyre")
        ex = torch.tensor([2, 0], dtype=torch.int32).to("spyre")
        run_e2e(self, _expert_bmm, x, w, ex, atol=FP16_ATOL, rtol=FP16_RTOL)


if __name__ == "__main__":
    unittest.main()
