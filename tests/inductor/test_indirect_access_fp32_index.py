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

"""fp32 index tensors through ``spyre.as_index`` (#6233, sparse-MoE epic #5979).

The backend's index conversion reads an fp32 tensor holding integers, but
PyTorch and Inductor accept only integer indices. ``spyre.as_index`` retypes an
fp32 tensor as host int32 and keeps the fp32 device format, so the index reaches
the backend without a conversion. The SDSC labels such an index IEEE_FP32.
"""

import os
import sys

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch._inductor.exc import InductorError

sys.path.insert(0, os.path.dirname(__file__))
from indirect_access_common import (  # noqa: E402
    GATHER_OP_SPEC,
    SCATTER_OP_SPEC,
    iter_sdsc_op_bodies,
    register_multicore_variants,
)
from utils_inductor import expects_raise  # noqa: E402

SENCORES = (1, 2, 4, 32)

_COMPILE_ERRORS = (InductorError, BackendCompilerFailed, RuntimeError)

as_index = torch.ops.spyre.as_index


def _index_formats(sdsc_jsons) -> set:
    """dataFormat_ of every index tensor in the SDSC bundle."""
    formats = set()
    for _, body in iter_sdsc_op_bodies(sdsc_jsons):
        labeled = {ld["ldsIdx_"]: ld for ld in body["labeledDs_"]}
        for node in body["scheduleTree_"]:
            if node.get("indirectAllocType_") == "index_tensor":
                formats.add(labeled[node["ldsIdx_"]]["dataFormat_"])
    return formats


class _Fp32IndexScenarios:
    """Mixin run at several SENCORES values by register_multicore_variants."""

    M, N, P = 128, 256, 3

    def _row_store(self, dtype=torch.float32, seed=0):
        g = torch.Generator().manual_seed(seed)
        out = torch.zeros(self.M, self.N, dtype=torch.float16).to("spyre")
        src = torch.rand(self.P, self.N, generator=g).to(torch.float16).to("spyre")
        idx = torch.tensor([5, 17, 99], dtype=dtype).to("spyre")
        self.name_dims(out, {"M": self.M, "N": self.N})
        self.name_dims(src, {"P": self.P, "N": self.N})
        self.name_dims(idx, {"P": self.P})
        return out, src, idx

    def _e2e(self, kernel, *dev_args, index_pos, rows=None, ref_kernel=None):
        """Run on device; the reference gets the index as int64 on the CPU.

        ``ref_kernel`` is the same computation without ``as_index``, for ops whose
        CPU kernel takes only an int64 index (``index_copy_``).
        """
        cpu = [a.cpu().clone() for a in dev_args]
        cpu[index_pos] = cpu[index_pos].to(torch.int64)
        ref = (ref_kernel or kernel)(*cpu)
        torch._dynamo.reset()
        out = torch.compile(kernel)(*dev_args).cpu()
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(out.dtype, ref.dtype)
        if rows is not None:
            out, ref = out[:rows], ref[:rows]
        self.assertTrue(
            torch.allclose(out.float(), ref.float(), atol=0.01, rtol=0.01),
            f"fp32-index result differs from the int64-index reference "
            f"(max abs diff {(out.float() - ref.float()).abs().max().item():.4g})",
        )

    # -- scatter spellings ---------------------------------------------------------
    def test_setitem(self):
        def kernel(out, src, idx):
            out[as_index(idx)] = src
            return out

        self._e2e_with_as_index(kernel)

    def _e2e_with_as_index(self, kernel):
        out, src, idx = self._row_store()
        self.check(kernel, out, src, idx, expect=SCATTER_OP_SPEC)
        self._e2e(kernel, *self._row_store(), index_pos=2)

    def test_index_put_accumulate(self):
        def kernel(out, src, idx):
            return out.index_put_((as_index(idx),), src, accumulate=True)

        self._e2e(kernel, *self._row_store(), index_pos=2)

    def test_index_copy(self):
        def kernel(out, src, idx):
            return out.index_copy_(0, as_index(idx), src)

        def ref_kernel(out, src, idx):
            return out.index_copy_(0, idx, src)

        self._e2e(kernel, *self._row_store(), index_pos=2, ref_kernel=ref_kernel)

    def test_permutation_scatter(self):
        """A full 128-row permutation: every row is written once."""
        E, S = 128, 32
        g = torch.Generator().manual_seed(3)
        perm = torch.randperm(E, generator=g)
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()

        def kernel(src, idx):
            d = torch.zeros((E, S), dtype=torch.int32, device=src.device)
            return d.index_put((as_index(idx),), src)

        ref = torch.zeros((E, S), dtype=torch.int32).index_put((perm,), src)
        torch._dynamo.reset()
        out = torch.compile(kernel)(
            src.to("spyre"), perm.to(torch.float32).to("spyre")
        ).cpu()
        self.assertTrue(torch.equal(out, ref))

    # -- SDSC format -----------------------------------------------------------------
    def test_sdsc_index_format_fp32(self):
        def kernel(out, src, idx):
            out[as_index(idx)] = src
            return out

        r = self.check(kernel, *self._row_store(), expect=SCATTER_OP_SPEC)
        self.assertEqual(_index_formats(r.sdsc_jsons), {"IEEE_FP32"})

    def test_sdsc_index_format_int32_unchanged(self):
        def kernel(out, src, idx):
            out[idx] = src
            return out

        r = self.check(kernel, *self._row_store(torch.int32), expect=SCATTER_OP_SPEC)
        self.assertEqual(_index_formats(r.sdsc_jsons), {"SENUINT32"})

    # -- gather: the host dtype is int32, so as_index also feeds a gather -----------------
    def _table_and_rows(self):
        """A table whose row m holds m, and 128 distinct rows to gather."""
        V, D, T = 2048, 64, 128
        g = torch.Generator().manual_seed(0)
        # fp16 holds integers up to 2048 exactly; clamp to keep every value exact
        table = torch.arange(V, dtype=torch.float16).clamp(max=1000)
        table = table.view(V, 1).expand(V, D).contiguous()
        rows = torch.randperm(1000, generator=g)[:T]
        return table, rows

    def test_gather_index_select(self):
        table, rows = self._table_and_rows()

        def kernel(t, i):
            return t.index_select(0, as_index(i))

        dev = (table.to("spyre"), rows.to(torch.float32).to("spyre"))
        r = self.check(kernel, *dev, expect=GATHER_OP_SPEC)
        self.assertEqual(_index_formats(r.sdsc_jsons), {"IEEE_FP32"})
        torch._dynamo.reset()
        out = torch.compile(kernel)(*dev).cpu()
        self.assertTrue(torch.equal(out, table[rows]))

    def test_gather_getitem(self):
        table, rows = self._table_and_rows()

        def kernel(t, i):
            return t[as_index(i)]

        torch._dynamo.reset()
        out = torch.compile(kernel)(
            table.to("spyre"), rows.to(torch.float32).to("spyre")
        ).cpu()
        self.assertTrue(torch.equal(out, table[rows]))

    # -- destination dtype equal to the index's host-independent fp32 format --------
    def test_fp32_destination(self):
        M, N, P = 128, 64, 4
        g = torch.Generator().manual_seed(1)
        out = torch.zeros(M, N, dtype=torch.float32).to("spyre")
        src = torch.rand(P, N, generator=g).to("spyre")
        idx = torch.arange(P, dtype=torch.float32).to("spyre")

        def kernel(out, src, idx):
            return out.index_put_((as_index(idx),), src)

        self._e2e(kernel, out, src, idx, index_pos=2)

    def test_fresh_fp32_destination(self):
        M, N, P = 128, 64, 4
        g = torch.Generator().manual_seed(2)
        src = torch.rand(P, N, generator=g).to("spyre")
        idx = torch.arange(P, dtype=torch.float32).to("spyre")

        def kernel(src, idx):
            d = torch.empty(M, N, dtype=torch.float32, device=src.device)
            return d.index_put_((as_index(idx),), src)

        self._e2e(kernel, src, idx, index_pos=1, rows=P)

    # -- staggered input: as_index restores the arrangement ---------------------------
    def test_staggered_input(self):
        """fp16 -> fp32 on device leaves a staggered tensor; as_index makes it STANDARD."""
        E, S = 128, 32
        g = torch.Generator().manual_seed(3)
        perm = torch.randperm(E, generator=g)
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()

        def kernel(src, i16):
            d = torch.zeros((E, S), dtype=torch.int32, device=src.device)
            return d.index_put((as_index(i16.to(torch.float32)),), src)

        ref = torch.zeros((E, S), dtype=torch.int32).index_put((perm,), src)
        torch._dynamo.reset()
        out = torch.compile(kernel)(
            src.to("spyre"), perm.to(torch.float16).to("spyre")
        ).cpu()
        self.assertTrue(torch.equal(out, ref))

    # -- 2^24 guard ------------------------------------------------------------------
    @expects_raise
    def test_range_guard(self):
        n = (1 << 24) + 64  # destination rows an fp32 index cannot address exactly
        out = torch.zeros(n, dtype=torch.float16).to("spyre")
        src = torch.rand(self.P, dtype=torch.float16).to("spyre")
        idx = torch.arange(self.P, dtype=torch.float32).to("spyre")

        def kernel(out, src, idx):
            out[as_index(idx)] = src
            return out

        torch._dynamo.reset()
        with pytest.raises(_COMPILE_ERRORS, match="exact float32"):
            torch.compile(kernel)(out, src, idx)

    # -- RFC shapes ---------------------------------------------------------------------
    def test_rfc_b16_1d_index(self):
        E, S = 128, 32
        g = torch.Generator().manual_seed(0)
        picked = torch.rand(E, generator=g) < 0.1
        run_pos = torch.where(picked, picked.cumsum(0) - 1, torch.full((E,), E))
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()

        def kernel(src, idx):
            d = torch.zeros((E + 1, S), dtype=torch.int32, device=src.device)
            return d.index_put((as_index(idx),), src)

        self._e2e(
            kernel,
            src.to("spyre"),
            run_pos.to(torch.float32).to("spyre"),
            index_pos=1,
            rows=int(picked.sum()),
        )

    @pytest.mark.xfail(
        strict=True,
        raises=_COMPILE_ERRORS,
        reason="#6719: index_put with a 2-D index and a broadcast value",
    )
    def test_rfc_b16_2d_index(self):
        """run_pos [E, 32] (dummy stick), as the RFC writes it.

        Fails on main with "Expected stride is not None", with an int32 index too.
        """
        E, S = 128, 32
        g = torch.Generator().manual_seed(0)
        picked = torch.rand(E, generator=g) < 0.1
        rp = torch.where(picked, picked.cumsum(0) - 1, torch.full((E,), E))
        run_pos = rp.view(E, 1).expand(E, S).contiguous().to(torch.float32)
        src = torch.arange(E, dtype=torch.int32).view(E, 1, 1)
        ref = torch.zeros((E + 1, S), dtype=torch.int32).index_put(
            (rp,), src.view(E, 1).expand(E, S).contiguous()
        )

        def kernel(src, idx):
            d = torch.zeros((E + 1, S), dtype=torch.int32, device=src.device)
            return d.index_put((as_index(idx),), src)

        torch._dynamo.reset()
        out = torch.compile(kernel)(src.to("spyre"), run_pos.to("spyre")).cpu()
        rows = int(picked.sum())
        self.assertTrue(torch.equal(out[:rows], ref[:rows]))

    # -- as_index of a view ----------------------------------------------------------
    def _view_scatter(self, make_v, read, rows=128):
        """Scatter ``src`` through ``as_index(read(v))``; ``v`` holds a permutation."""
        E, S = 128, 32
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(E, generator=g)
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()
        v = make_v(perm.to(torch.float32))

        def kernel(src, v):
            d = torch.zeros((E, S), dtype=torch.int32, device=src.device)
            return d.index_put((as_index(read(v)),), src[:rows])

        self._e2e(kernel, src.to("spyre"), v.to("spyre"), index_pos=1)

    def test_view_column_slice(self):
        """as_index(v[:, 0]): the B16 decode form."""
        self._view_scatter(
            lambda p: p.view(-1, 1).expand(-1, 2).contiguous(), lambda v: v[:, 0]
        )

    def test_view_row_slice(self):
        self._view_scatter(lambda p: p, lambda v: v[:64], rows=64)

    def test_view_transpose(self):
        """as_index(x.t()[:, 0]): an unservable read of the source buffer."""
        self._view_scatter(
            lambda p: p.view(1, -1).expand(2, -1).contiguous(), lambda v: v.t()[:, 0]
        )

    def test_view_flat(self):
        self._view_scatter(lambda p: p.view(-1, 1), lambda v: v.view(-1))

    # -- what is rejected ----------------------------------------------------------------
    @expects_raise
    def test_fp32_index_without_as_index_rejected(self):
        """Pin: Inductor refuses a float index; as_index is the way in."""
        out, src, idx = self._row_store(torch.float32)

        def kernel(out, src, idx):
            out[idx] = src
            return out

        torch._dynamo.reset()
        with pytest.raises(
            _COMPILE_ERRORS, match="indices must be int64, byte or bool"
        ):
            torch.compile(kernel)(out, src, idx)

    @expects_raise
    def test_as_index_rejects_non_fp32(self):
        idx = torch.arange(self.P, dtype=torch.float16).to("spyre")
        out = torch.zeros(self.M, self.N, dtype=torch.float16).to("spyre")
        src = torch.rand(self.P, self.N, dtype=torch.float16).to("spyre")

        def kernel(out, src, idx):
            out[as_index(idx)] = src
            return out

        torch._dynamo.reset()
        with pytest.raises(_COMPILE_ERRORS, match="expected float32"):
            torch.compile(kernel)(out, src, idx)

    @expects_raise
    def test_as_index_result_cannot_be_returned(self):
        """Pin: the result has host int32 and an fp32 device format; it is index-only."""
        idx = torch.arange(self.P, dtype=torch.float32).to("spyre")
        torch._dynamo.reset()
        with pytest.raises(_COMPILE_ERRORS, match="Unsupported DCI data format"):
            torch.compile(lambda i: as_index(i))(idx).cpu()


def test_as_index_cpu():
    x = torch.tensor([0.0, 3.0, 127.0])
    out = as_index(x)
    assert out.dtype == torch.int32
    assert out.tolist() == [0, 3, 127]


register_multicore_variants(
    _Fp32IndexScenarios, "TestFp32Index", globals(), counts=SENCORES
)
