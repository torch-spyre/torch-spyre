# Copyright 2025-2026 The Torch-Spyre Authors.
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

"""End-to-end gather and scatter on the KTIR path.

``torch.compile`` -> OpSpec -> KTIR (``generate_ktir``) -> ``dbo-opt
--from-ktir`` -> Spyre card, compared with CPU.  Each test also asserts the
kernel really went through the KTIR emitter and used
``ktdp.construct_indirect_access_tile``, so a silent fall back to SDSC cannot
pass.

Needs a Spyre card, ``mlir_ktdp`` and a ``dbo-opt`` with dataflow-scheduler
#263 (``access_granularity``) or later; skipped without the dialect or
``dbo-opt``.  Run as ``SENCORES=1``-equivalent with LX planning off (both
patched here): multi-stage kernels (fused gather + add, ``index_add``) need
``lx_planning=False`` on the KTIR path for now.

The SDSC-path coverage of the same ops is ``test_indirect_access_gather.py`` and
``test_indirect_access_scatter.py``.
"""

import shutil
import unittest
from unittest import mock

import torch
from torch._inductor.utils import fresh_cache

from torch_spyre._inductor import config
from torch_spyre._inductor.codegen import ktir

F = torch.nn.functional
ROWS, COLS, N = 128, 256, 32


@unittest.skipUnless(
    ktir.dialect_available() and shutil.which("dbo-opt"),
    "needs mlir_ktdp and dbo-opt (and a Spyre card)",
)
class TestKtirIndirectAccessE2E(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.table = torch.randn(ROWS, COLS, dtype=torch.float16)
        self.src = torch.randn(N, COLS, dtype=torch.float16)
        self.idx = torch.randint(0, ROWS, (N,))  # repeats allowed: gathers
        self.uidx = torch.randperm(ROWS)[:N]  # unique: scatters
        for name, value in (
            ("ktir_emitter", True),
            ("lx_planning", False),
            ("sencores", 1),
        ):
            patcher = mock.patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _check(self, fn, *args):
        """Run ``fn`` on the card through KTIR and compare with CPU."""
        emitted: list[str] = []
        real = ktir.generate_ktir

        def recording(*a, **kw):
            text = real(*a, **kw)
            emitted.append(text)
            return text

        expected = fn(*[a.float() if a.is_floating_point() else a for a in args])
        torch._dynamo.reset()
        with fresh_cache(), mock.patch.object(ktir, "generate_ktir", recording):
            got = torch.compile(fn)(*[a.to("spyre") for a in args]).cpu()
        self.assertTrue(emitted, "no kernel went through the KTIR emitter")
        self.assertTrue(
            any("ktdp.construct_indirect_access_tile" in t for t in emitted),
            "no KTIR kernel used an indirect access tile",
        )
        torch.testing.assert_close(got.float(), expected, atol=2e-2, rtol=2e-2)

    # -- gathers -----------------------------------------------------------

    def test_advanced_indexing(self):
        self._check(lambda t, i: t[i], self.table, self.idx)

    def test_embedding(self):
        self._check(lambda t, i: F.embedding(i, t), self.table, self.idx)

    def test_index_select_dim0(self):
        self._check(lambda t, i: torch.index_select(t, 0, i), self.table, self.idx)

    def test_torch_gather_dim0(self):
        self._check(
            lambda t, i: torch.gather(t, 0, i[:, None].expand(N, COLS)),
            self.table,
            self.idx,
        )

    def test_gather_then_add(self):
        self._check(lambda t, i: t[i] + 1.0, self.table, self.idx)

    # -- scatters ----------------------------------------------------------

    def test_index_copy(self):
        self._check(
            lambda t, s, i: t.index_copy(0, i, s), self.table, self.src, self.uidx
        )

    def test_index_put(self):
        self._check(
            lambda t, s, i: torch.index_put(t, (i,), s),
            self.table,
            self.src,
            self.uidx,
        )

    def test_scatter_dim0(self):
        self._check(
            lambda t, s, i: t.scatter(0, i[:, None].expand(N, COLS), s),
            self.table,
            self.src,
            self.uidx,
        )

    def test_index_add(self):
        self._check(
            lambda t, s, i: t.index_add(0, i, s), self.table, self.src, self.uidx
        )


if __name__ == "__main__":
    unittest.main()
