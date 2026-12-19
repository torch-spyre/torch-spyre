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

"""fp32 index tensors produced on the device (#6233, sparse-MoE epic #5979).

The backend's index conversion reads an fp32 tensor holding integers. The ops
that make such an index return it as host int32 and device fp32, so it reaches
the backend without a conversion and PyTorch accepts it as an index:

* ``non_zero_pos_to_idx`` of an fp32 input with an integral ``padval`` of
  magnitude at most 2**24;
* ``topkvalue(..., host_int32=True)``.

The SDSC labels such an index IEEE_FP32.
"""

import math
import os
import sys

import pytest
import torch
from torch._inductor.exc import InductorError
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, os.path.dirname(__file__))
from indirect_access_common import (  # noqa: E402
    GATHER_OP_SPEC,
    SCATTER_OP_SPEC,
    iter_sdsc_op_bodies,
    register_multicore_variants,
)
from utils_inductor import expects_raise  # noqa: E402

SENCORES = (1, 2, 4, 32)

topkvalue = torch.ops.spyre.topkvalue
non_zero_pos_to_idx = torch.ops.spyre.non_zero_pos_to_idx

_KEY_WIDTH = 32  # one stick of fp32


def _keys(idx):
    """fp32 ``[len(idx), 32]``: row r holds ``idx[r]``, so the row maximum is the index."""
    return idx.to(torch.float32).view(-1, 1).expand(-1, _KEY_WIDTH).contiguous()


def _topk_idx(keys):
    """The index as the device makes it: host int32, device fp32."""
    return topkvalue(keys, 1, 1, True).reshape(keys.shape[0])


def _cpu_idx(keys):
    return keys[:, 0].to(torch.int64)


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

    def _row_store(self, idx_dtype=torch.float32, seed=0):
        """``out, src, idx`` for a row store of rows 5, 17 and 99.

        ``idx_dtype=torch.float32`` makes ``idx`` the keys ``[P, 32]`` that
        ``_kernel`` turns into the index on the device; ``torch.int32`` makes it
        a plain int32 index ``[P]``.
        """
        g = torch.Generator().manual_seed(seed)
        out = torch.zeros(self.M, self.N, dtype=torch.float16).to("spyre")
        src = torch.rand(self.P, self.N, generator=g).to(torch.float16).to("spyre")
        idx = torch.tensor([5, 17, 99])
        idx = _keys(idx) if idx_dtype == torch.float32 else idx.to(idx_dtype)
        idx = idx.to("spyre")
        self.name_dims(out, {"M": self.M, "N": self.N})
        self.name_dims(src, {"P": self.P, "N": self.N})
        self.name_dims(
            idx, {"P": self.P, "K": _KEY_WIDTH} if idx.dim() == 2 else {"P": self.P}
        )
        return out, src, idx

    @staticmethod
    def _kernel(body, key_pos):
        """``body`` with the argument at ``key_pos`` turned into an index on the device."""

        def kernel(*args):
            args = list(args)
            args[key_pos] = _topk_idx(args[key_pos])
            return body(*args)

        return kernel

    def _e2e(self, body, *dev_args, key_pos, rows=None):
        """Run on device; the reference gets the index as int64 on the CPU."""
        cpu = [a.cpu().clone() for a in dev_args]
        cpu[key_pos] = _cpu_idx(cpu[key_pos])
        ref = body(*cpu)
        torch._dynamo.reset()
        out = torch.compile(self._kernel(body, key_pos))(*dev_args).cpu()
        assert out.shape == ref.shape
        assert out.dtype == ref.dtype
        if rows is not None:
            out, ref = out[:rows], ref[:rows]
        assert torch.allclose(out.float(), ref.float(), atol=0.01, rtol=0.01), (
            f"fp32-index result differs from the int64-index reference "
            f"(max abs diff {(out.float() - ref.float()).abs().max().item():.4g})"
        )

    # -- scatter spellings ---------------------------------------------------------
    def test_setitem(self):
        def body(out, src, idx):
            out[idx] = src
            return out

        self.check(self._kernel(body, 2), *self._row_store(), expect=SCATTER_OP_SPEC)
        self._e2e(body, *self._row_store(), key_pos=2)

    def test_index_put_accumulate(self):
        def body(out, src, idx):
            return out.index_put_((idx,), src, accumulate=True)

        self._e2e(body, *self._row_store(), key_pos=2)

    def test_index_copy(self):
        def body(out, src, idx):
            return out.index_copy_(0, idx, src)

        self._e2e(body, *self._row_store(), key_pos=2)

    def test_permutation_scatter(self):
        """A full 128-row permutation: every row is written once."""
        E, S = 128, 32
        g = torch.Generator().manual_seed(3)
        perm = torch.randperm(E, generator=g)
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()

        def body(src, idx):
            d = torch.zeros((E, S), dtype=torch.int32, device=src.device)
            return d.index_put((idx,), src)

        ref = torch.zeros((E, S), dtype=torch.int32).index_put((perm,), src)
        torch._dynamo.reset()
        out = torch.compile(self._kernel(body, 1))(
            src.to("spyre"), _keys(perm).to("spyre")
        ).cpu()
        assert torch.equal(out, ref)

    # -- SDSC format -----------------------------------------------------------------
    def test_sdsc_index_format_fp32(self):
        def body(out, src, idx):
            out[idx] = src
            return out

        r = self.check(
            self._kernel(body, 2), *self._row_store(), expect=SCATTER_OP_SPEC
        )
        assert _index_formats(r.sdsc_jsons) == {"IEEE_FP32"}

    def test_sdsc_index_format_int32_unchanged(self):
        def kernel(out, src, idx):
            out[idx] = src
            return out

        r = self.check(kernel, *self._row_store(torch.int32), expect=SCATTER_OP_SPEC)
        assert _index_formats(r.sdsc_jsons) == {"SENUINT32"}

    # -- gather: the host dtype is int32, so the same index feeds a gather ----------------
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

        def body(t, i):
            return t.index_select(0, i)

        kernel = self._kernel(body, 1)
        dev = (table.to("spyre"), _keys(rows).to("spyre"))
        r = self.check(kernel, *dev, expect=GATHER_OP_SPEC)
        assert _index_formats(r.sdsc_jsons) == {"IEEE_FP32"}
        torch._dynamo.reset()
        out = torch.compile(kernel)(*dev).cpu()
        assert torch.equal(out, table[rows])

    def test_gather_getitem(self):
        table, rows = self._table_and_rows()

        def body(t, i):
            return t[i]

        torch._dynamo.reset()
        out = torch.compile(self._kernel(body, 1))(
            table.to("spyre"), _keys(rows).to("spyre")
        ).cpu()
        assert torch.equal(out, table[rows])

    # -- destination dtype equal to the index's host-independent fp32 format --------
    def test_fp32_destination(self):
        M, N, P = 128, 64, 4
        g = torch.Generator().manual_seed(1)
        out = torch.zeros(M, N, dtype=torch.float32).to("spyre")
        src = torch.rand(P, N, generator=g).to("spyre")
        idx = _keys(torch.arange(P)).to("spyre")

        def body(out, src, idx):
            return out.index_put_((idx,), src)

        self._e2e(body, out, src, idx, key_pos=2)

    def test_fresh_fp32_destination(self):
        M, N, P = 128, 64, 4
        g = torch.Generator().manual_seed(2)
        src = torch.rand(P, N, generator=g).to("spyre")
        idx = _keys(torch.arange(P)).to("spyre")

        def body(src, idx):
            d = torch.empty(M, N, dtype=torch.float32, device=src.device)
            return d.index_put_((idx,), src)

        self._e2e(body, src, idx, key_pos=1, rows=P)

    # -- 2^24 guard ------------------------------------------------------------------
    @expects_raise
    def test_range_guard(self):
        n = (1 << 24) + 64  # destination rows an fp32 index cannot address exactly
        out = torch.zeros(n, dtype=torch.float16).to("spyre")
        src = torch.rand(self.P, dtype=torch.float16).to("spyre")
        idx = _keys(torch.arange(self.P)).to("spyre")

        def body(out, src, idx):
            out[idx] = src
            return out

        torch._dynamo.reset()
        with pytest.raises(InductorError, match="exact float32"):
            torch.compile(self._kernel(body, 2))(out, src, idx)

    # -- RFC shapes: the index is made by non_zero_pos_to_idx ----------------------------
    def _rfc_b16_inputs(self):
        E, S = 128, 32
        g = torch.Generator().manual_seed(0)
        picked = torch.rand(E, generator=g) < 0.1
        # [E, 32] mask: every column is the picked expert set, so run_pos is [E, 32]
        mask = picked.view(E, 1).expand(E, S).contiguous().to(torch.float32)
        rp = torch.where(picked, picked.cumsum(0) - 1, torch.full((E,), E))
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()
        return E, S, picked, mask, rp, src

    def test_rfc_b16_1d_index(self):
        """B13a -> B16: ``run_pos[:, 0]`` of the scan, with ``padval = E``."""
        E, S, picked, mask, rp, src = self._rfc_b16_inputs()

        def kernel(src, mask):
            run_pos = non_zero_pos_to_idx(mask, 0, float(E))
            d = torch.zeros((E + 1, S), dtype=torch.int32, device=src.device)
            return d.index_put((run_pos[:, 0],), src)

        ref = torch.zeros((E + 1, S), dtype=torch.int32).index_put((rp,), src)
        torch._dynamo.reset()
        out = torch.compile(kernel)(src.to("spyre"), mask.to("spyre")).cpu()
        rows = int(picked.sum())
        assert torch.equal(out[:rows], ref[:rows])

    def test_rfc_b16_2d_index(self):
        """run_pos [E, 32] (dummy stick), as the RFC writes it (#6719, fixed by #6830)."""
        E, S, picked, mask, rp, src = self._rfc_b16_inputs()
        ref = torch.zeros((E + 1, S), dtype=torch.int32).index_put(
            (rp,), src.view(E, S)
        )

        def kernel(src, mask):
            run_pos = non_zero_pos_to_idx(mask, 0, float(E))
            d = torch.zeros((E + 1, S), dtype=torch.int32, device=src.device)
            return d.index_put((run_pos,), src.view(E, 1, S))

        torch._dynamo.reset()
        out = torch.compile(kernel)(src.to("spyre"), mask.to("spyre")).cpu()
        rows = int(picked.sum())
        assert torch.equal(out[:rows], ref[:rows])

    # -- the scan result as an index, through a view -------------------------------------
    def _scan_view_scatter(self, read, rows=128):
        """Scatter through ``read(scan)``, where ``read`` takes column 0.

        Column 0 of the mask is all ones, so its scan is 0..127. Every other column
        has zeros at other rows, so its scan differs: a read of the wrong column
        gives other indices and the scatter differs from the reference.
        """
        E, S = 128, 32
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()
        r = torch.arange(E).view(E, 1)
        c = torch.arange(S).view(1, S)
        mask = ((c == 0) | ((r + c) % 3 != 0)).float()
        assert (mask[:, 0] == 1).all() and (mask[:, 1] != mask[:, 2]).any()

        def kernel(src, mask):
            run_pos = non_zero_pos_to_idx(mask, 0, -1.0)
            d = torch.zeros((E, S), dtype=torch.int32, device=src.device)
            return d.index_put((read(run_pos),), src[:rows])

        ref = torch.zeros((E, S), dtype=torch.int32)
        ref[:rows] = src[:rows]
        torch._dynamo.reset()
        out = torch.compile(kernel)(src.to("spyre"), mask.to("spyre")).cpu()
        assert torch.equal(out, ref)

    def test_scan_view_column_slice(self):
        self._scan_view_scatter(lambda v: v[:, 0])

    def test_scan_view_row_slice(self):
        self._scan_view_scatter(lambda v: v[:64, 0], rows=64)

    # -- what is rejected ----------------------------------------------------------------
    @expects_raise
    def test_fp32_index_without_the_op_rejected(self):
        """Pin: Inductor refuses a float index, so a plain fp32 tensor is not one."""
        out, src, idx = self._row_store(torch.float32)

        def kernel(out, src, idx):
            out[idx[:, 0]] = src
            return out

        torch._dynamo.reset()
        with pytest.raises(InductorError, match="indices must be int64, byte or bool"):
            torch.compile(kernel)(out, src, idx)

    @expects_raise
    def test_topkvalue_host_int32_rejects_non_fp32(self):
        keys = _keys(torch.arange(self.P)).to(torch.float16).to("spyre")

        def kernel(keys):
            return topkvalue(keys, 1, 1, True)

        torch._dynamo.reset()
        with pytest.raises(InductorError, match="needs float32"):
            torch.compile(kernel)(keys)

    # -- reading the index back --------------------------------------------------------
    def test_topk_index_reads_back_as_int32(self):
        """Host int32 over an fp32 device format: the readback converts."""
        idx = torch.tensor([5, 17, 99, 0, 1, 2, 3, 4])
        keys = _keys(idx).to("spyre")
        torch._dynamo.reset()
        out = torch.compile(_topk_idx)(keys)
        assert out.dtype == torch.int32
        assert out.cpu().tolist() == idx.tolist()

    def test_scan_index_reads_back_as_int32(self):
        ones = torch.ones(64, 32).to("spyre")
        torch._dynamo.reset()
        out = torch.compile(lambda x: non_zero_pos_to_idx(x, 0, -1.0))(ones)
        assert out.dtype == torch.int32
        assert out.cpu()[:, 0].tolist() == list(range(64))

    def test_index_reads_back_non_blocking(self):
        """``non_blocking=True`` must not let the host cast run before the DMA ends."""
        ones = torch.ones(256, 32).to("spyre")
        torch._dynamo.reset()
        out = torch.compile(lambda x: non_zero_pos_to_idx(x, 0, -1.0))(ones)
        for _ in range(5):
            got = out.to("cpu", non_blocking=True)
            assert got.dtype == torch.int32
            assert got[:, 0].tolist() == list(range(256))

    def test_topk_values_k8_read_back_as_int32(self):
        from torch_spyre._inductor import config

        if config.sencores < 2:
            self.skipTest("topk with k=8 needs at least 2 cores")
        x = (torch.rand(64, 32) * 100).floor()
        ref = x.topk(8, dim=1).values.to(torch.int32)
        torch._dynamo.reset()
        out = torch.compile(lambda t: topkvalue(t, 8, 1, True))(x.to("spyre"))
        assert out.dtype == torch.int32
        assert torch.equal(out.cpu(), ref)

    def test_topkvalue_host_int32_short_row(self):
        """Fewer than K finite keys: the finite results are right and come first.

        The RFC guarantees K finite keys per row (A15). Without that, the missing
        results are -inf, which is not an index: only the finite ones are checked.
        """
        K = 4
        x = torch.full((64, 32), float("-inf"))
        x[:, :3] = torch.tensor([50.0, 40.0, 30.0])
        torch._dynamo.reset()
        out = torch.compile(lambda t: topkvalue(t, K, 1, True))(x.to("spyre"))
        assert out.dtype == torch.int32
        assert out.shape == (64, K)
        assert torch.equal(
            out.cpu()[:, :3],
            torch.tensor([50, 40, 30], dtype=torch.int32).expand(64, 3),
        )

    def _need_k8_cores(self):
        from torch_spyre._inductor import config

        if config.sencores < 2:
            self.skipTest("topk with k=8 needs at least 2 cores")

    def test_topk_values_k8_dim0_read_back(self):
        self._need_k8_cores()
        x = (torch.rand(64, 32) * 1000).floor()
        torch._dynamo.reset()
        out = torch.compile(lambda t: topkvalue(t, 8, 0, True))(x.to("spyre"))
        assert out.dtype == torch.int32
        assert torch.equal(out.cpu(), x.topk(8, dim=0).values.to(torch.int32))

    def test_topk_values_2d_index_gather(self):
        """A [Tq, K] index of a gather, the shape of the RFC's addr_k."""
        self._need_k8_cores()
        x = (torch.rand(64, 32) * 200).floor()
        table = torch.arange(256, dtype=torch.float32).view(256, 1)
        table = table.expand(256, 64).contiguous()
        torch._dynamo.reset()
        out = torch.compile(lambda t, b: b[topkvalue(t, 8, 1, True)])(
            x.to("spyre"), table.to("spyre")
        ).cpu()
        assert torch.equal(out, table[x.topk(8, dim=1).values.long()])

    def test_topk_values_exact_below_2p24(self):
        """The largest fp32 integers an index can hold are returned exactly."""
        self._need_k8_cores()
        x = (2**24 - 1 - torch.arange(32, dtype=torch.float32)).view(1, 32)
        x = x.expand(64, 32).contiguous()
        torch._dynamo.reset()
        out = torch.compile(lambda t: topkvalue(t, 8, 1, True))(x.to("spyre"))
        assert torch.equal(out.cpu(), x.topk(8, dim=1).values.to(torch.int32))

    def test_topk_values_index_and_readback_in_one_graph(self):
        """The same index is scattered with and returned to the host."""
        x = (torch.rand(64, 32) * 60).floor()
        src = torch.ones(64, 32, dtype=torch.int32)

        def kernel(t, s):
            i = topkvalue(t, 1, 1, True).reshape(64)
            d = torch.zeros((64, 32), dtype=torch.int32, device=s.device)
            return d.index_put((i,), s), i

        torch._dynamo.reset()
        _, idx = torch.compile(kernel)(x.to("spyre"), src.to("spyre"))
        want = x.topk(1, dim=1).values.reshape(64).to(torch.int32)
        assert torch.equal(idx.cpu(), want)

    @expects_raise
    def test_topkvalue_host_int32_rejects_bf16(self):
        keys = _keys(torch.arange(self.P)).to(torch.bfloat16).to("spyre")
        torch._dynamo.reset()
        with pytest.raises(InductorError, match="needs float32"):
            torch.compile(lambda k: topkvalue(k, 1, 1, True))(keys)

    # -- the scan result in arithmetic and with a NaN padval ---------------------------------
    def test_scan_plus_float_constant_reads_back_as_float(self):
        m = (torch.rand(64, 32) > 0.5).float()
        ref = non_zero_pos_to_idx(m, 0, -1.0) + 1.0
        torch._dynamo.reset()
        out = torch.compile(lambda x: non_zero_pos_to_idx(x, 0, -1.0) + 1.0)(
            m.to("spyre")
        )
        assert out.dtype == torch.float32
        assert torch.equal(out.cpu(), ref)

    @expects_raise
    def test_scan_plus_int_constant_rejected(self):
        """Pin the limit: an int constant is a real int32 buffer next to an fp32 one."""
        m = (torch.rand(64, 32) > 0.5).float().to("spyre")
        torch._dynamo.reset()
        with pytest.raises(InductorError, match="IEEE_INT32 operand mixed"):
            torch.compile(lambda x: non_zero_pos_to_idx(x, 0, -1.0) + 1)(m)

    def test_scan_nan_padval_keeps_float(self):
        m = (torch.rand(64, 32) > 0.5).float()
        ref = non_zero_pos_to_idx(m, 0, float("nan"))
        torch._dynamo.reset()
        out = torch.compile(lambda x: non_zero_pos_to_idx(x, 0, float("nan")))(
            m.to("spyre")
        ).cpu()
        assert out.dtype == torch.float32
        assert torch.equal(out.nan_to_num(-7.0), ref.nan_to_num(-7.0))

    # -- the RFC prefill: K=8 keys per token, a [Tq, K] index ------------------------------
    def test_rfc_prefill_k8_chain(self):
        """A11 -> A13 -> A15 -> A17b: scan(-inf), + seed, topk values K=8, scatter."""
        self._need_k8_cores()
        Tq, E, K, S = 256, 32, 8, 32
        g = torch.Generator().manual_seed(0)
        sel = torch.rand(Tq, E, generator=g).topk(K, dim=1).indices
        score = torch.zeros(Tq, E)
        score.scatter_(1, sel, 1.0)
        seed = (torch.arange(E, dtype=torch.float32) * Tq).view(1, E)
        tok = torch.arange(Tq, dtype=torch.int32).view(Tq, 1, 1)
        tok = tok.expand(Tq, K, S).contiguous()
        key = non_zero_pos_to_idx(score, 0, float("-inf")) + seed
        addr = key.topk(K, dim=1).values.long()
        ref = torch.full((E * Tq, S), Tq, dtype=torch.int32).index_put((addr,), tok)

        def kernel(x, tok, seed):
            a = topkvalue(non_zero_pos_to_idx(x, 0, float("-inf")) + seed, K, 1, True)
            d = torch.full((E * Tq, S), Tq, dtype=torch.int32, device=tok.device)
            return d.index_put((a,), tok)

        torch._dynamo.reset()
        out = torch.compile(kernel)(
            score.to("spyre"), tok.to("spyre"), seed.to("spyre")
        ).cpu()
        assert torch.equal(out, ref)

    # -- D2H into a non-contiguous destination ----------------------------------------
    def test_index_reads_back_into_non_contiguous_dst(self):
        """The host cast goes through a temporary, so a strided dst must still fill."""
        ones = torch.ones(64, 32).to("spyre")
        torch._dynamo.reset()
        dev = torch.compile(lambda x: non_zero_pos_to_idx(x, 0, -1.0))(ones)
        assert dev.dtype == torch.int32
        want = list(range(64))
        dst = torch.full((64, 32), 7, dtype=torch.int32)
        dst[:, 0].copy_(dev[:, 0])  # a column view: stride 32
        assert dst[:, 0].tolist() == want
        assert set(dst[:, 1:].reshape(-1).tolist()) == {7}
        dst = torch.full((32, 64), 7, dtype=torch.int32).t()  # a transposed whole dst
        dst.copy_(dev)
        assert dst[:, 5].tolist() == want

    # -- the index through a pointwise op before its use ----------------------------------
    def _idx_through(self, make_idx, fn):
        """Scatter rows of ``src`` by ``fn(make_idx(...))``; read the result back."""
        E, S = 128, 32
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()
        ones = torch.ones(E, S)

        def kernel(src, ones):
            d = torch.zeros((E, S), dtype=torch.int32, device=src.device)
            return d.index_put((fn(make_idx(ones)),), src)

        torch._dynamo.reset()
        return torch.compile(kernel)(src.to("spyre"), ones.to("spyre")).cpu(), src

    @staticmethod
    def _scan_col(ones):
        return non_zero_pos_to_idx(ones, 0, -1.0)[:, 0]

    @staticmethod
    def _topk_col(ones):
        return topkvalue(
            torch.arange(128, dtype=torch.float32, device=ones.device)
            .view(128, 1)
            .expand(128, 32)
            .contiguous(),
            1,
            1,
            True,
        ).reshape(128)

    def test_index_through_where(self):
        """A ``torch.where`` of two producers survives to lowering, unlike ``idx * 1``.

        Inductor drops ``* 1`` and ``+ 0`` before lowering, so such a test would read
        the producer's buffer directly. The arms differ (``scan`` is the row number,
        ``topk`` is the row number + 128), so a wrong arm or a mislabelled format
        gives a wrong row.
        """
        E, S = 128, 32
        src = torch.arange(E, dtype=torch.int32).view(E, 1).expand(E, S).contiguous()
        ones = torch.ones(E, S)
        even = (torch.arange(E) % 2 == 0).float().view(E, 1).expand(E, S).contiguous()
        keys = (torch.arange(E) + 128).float().view(E, 1).expand(E, S).contiguous()

        def kernel(src, ones, even, keys):
            scan = non_zero_pos_to_idx(ones, 0, -1.0)[:, 0]
            topk = topkvalue(keys, 1, 1, True).reshape(E)
            d = torch.full((2 * E, S), -1, dtype=torch.int32, device=src.device)
            return d.index_put((torch.where(even[:, 0] > 0, scan, topk),), src)

        rows = torch.where(
            torch.arange(E) % 2 == 0, torch.arange(E), torch.arange(E) + 128
        )
        ref = torch.full((2 * E, S), -1, dtype=torch.int32)
        ref[rows] = src
        torch._dynamo.reset()
        dev = [a.to("spyre") for a in (src, ones, even, keys)]
        assert torch.equal(torch.compile(kernel)(*dev).cpu(), ref)

    def test_index_flip_keeps_the_fp32_format(self):
        """``idx.flip(0)`` gathers the index through a multi-arg pointwise op.

        It labelled the fp32 bits int32, so the readback was int32 garbage. The scan
        result is not covered: a column of a ``[128, 32]`` tensor flipped gives the
        wrong values even for a plain fp32 tensor.
        """
        out, src = self._idx_through(self._topk_col, lambda i: i.flip(0))
        assert torch.equal(out, src.flip(0))

        torch._dynamo.reset()
        keys = (
            torch.arange(128, dtype=torch.float32).view(128, 1).expand(128, 32)
        ).contiguous()
        got = torch.compile(lambda k: topkvalue(k, 1, 1, True).reshape(128).flip(0))(
            keys.to("spyre")
        ).cpu()
        assert got.dtype == torch.int32
        assert torch.equal(got, torch.arange(127, -1, -1, dtype=torch.int32))

    def test_index_spyre_copy_keeps_the_fp32_format(self):
        """``spyre.copy`` is data movement that is not a clone: same format rule."""
        for make_idx in (self._scan_col, self._topk_col):
            out, src = self._idx_through(make_idx, lambda i: torch.ops.spyre.copy(i))
            assert torch.equal(out, src)

    def test_index_eager_copy_into_int32_device_tensor(self):
        """``dst.copy_(idx)`` and ``idx.clone()`` in eager mode convert on the host.

        The d2d kernel moves the bits as they are, so an fp32-held index copied
        into an ordinary int32 tensor read back as int32 garbage.
        """
        torch._dynamo.reset()
        keys = (
            torch.arange(127, -1, -1, dtype=torch.float32).view(128, 1).expand(128, 32)
        ).contiguous()
        idx = torch.compile(lambda k: topkvalue(k, 1, 1, True).reshape(128))(
            keys.to("spyre")
        )
        want = torch.arange(127, -1, -1, dtype=torch.int32)
        dst = torch.empty(128, dtype=torch.int32, device="spyre")
        dst.copy_(idx)
        assert torch.equal(dst.cpu(), want)
        assert torch.equal(idx.clone().cpu(), want)

    def test_index_clone_keeps_the_fp32_format(self):
        """``idx.clone()`` kept the fp32 bits but labelled them int32: garbage rows."""
        for make_idx in (self._scan_col, self._topk_col):
            out, src = self._idx_through(make_idx, lambda i: i.clone())
            assert torch.equal(out, src)

    # -- the index with another operand, no conversion of the index in between -----------
    def _idx_readback(self, make_idx, fn, *extra):
        """Read ``fn(index, *extra)`` back, with the index it is made from on the CPU."""
        ones = torch.ones(128, 32)
        torch._dynamo.reset()
        out = torch.compile(lambda o, *e: fn(make_idx(o), *e))(
            ones.to("spyre"), *[e.to("spyre") for e in extra]
        ).cpu()
        return out, torch.arange(128, dtype=torch.int32)

    def test_index_with_itself_in_pointwise_ops(self):
        """``where(i > 5, i, i)`` and ``i * i`` have no ``to_dtype`` on the index.

        Both operands are the same fp32-held index, so the int32 result takes that
        format and reads back as the integers.
        """
        for make_idx in (self._scan_col, self._topk_col):
            for fn in (lambda i: torch.where(i > 5, i, i), lambda i: i * i):
                out, ref = self._idx_readback(make_idx, fn)
                assert out.dtype == torch.int32
                assert torch.equal(out, fn(ref))

    def test_index_with_plain_int32_in_where(self):
        """``where(i > 5, i, plain)``: an fp32-held index beside a plain int32 tensor.

        Not rejected, and correct: the plain operand is read as a number, not a
        bit pattern (measured for both producers).
        """
        plain = torch.arange(127, -1, -1, dtype=torch.int32)
        for make_idx in (self._scan_col, self._topk_col):
            out, ref = self._idx_readback(
                make_idx, lambda i, p: torch.where(i > 5, i, p), plain
            )
            assert torch.equal(out, torch.where(ref > 5, ref, plain))

    @expects_raise
    def test_index_arithmetic_with_plain_int32_rejected(self):
        """``i * plain`` and ``i + plain`` mix an fp32 index with a real int32 operand."""
        plain = torch.arange(127, -1, -1, dtype=torch.int32)
        for fn in (lambda i, p: i * p, lambda i, p: i + p):
            with pytest.raises(InductorError, match="IEEE_INT32 operand mixed"):
                self._idx_readback(self._topk_col, fn, plain)

    @expects_raise
    def test_index_cast_to_int64_rejected(self):
        """``idx.to(int64)`` would label the fp32 bits int64: rejected, not wrong."""
        for make_idx in (self._scan_col, self._topk_col):
            with pytest.raises(InductorError, match="fp32-held int32 index"):
                self._idx_through(make_idx, lambda i: i.to(torch.int64))

    @expects_raise
    def test_index_arithmetic_rejected(self):
        """``idx * 2`` and ``idx + 1`` take an int constant: a real int32 operand."""
        for fn in (lambda i: i * 2, lambda i: i + 1):
            with pytest.raises(InductorError, match="IEEE_INT32 operand mixed"):
                self._idx_through(self._scan_col, fn)

    def test_topkvalue_default_stays_float(self):
        x = (torch.rand(64, 32) * 100).floor()
        ref = x.topk(1, dim=1).values
        torch._dynamo.reset()
        out = torch.compile(lambda t: topkvalue(t, 1, 1))(x.to("spyre"))
        assert out.dtype == torch.float32
        assert torch.equal(out.cpu(), ref)


@pytest.mark.parametrize(
    "padval, dtype",
    [
        (-1.0, torch.int32),
        (-1, torch.int32),
        (0.0, torch.int32),
        (128.0, torch.int32),
        (float(2**24), torch.int32),
        (-float(2**24), torch.int32),
        # an integer int32 cannot take as given, or that fp32 cannot hold exactly
        (float(2**24 + 2), torch.float32),
        (-3e9, torch.float32),
        (1e30, torch.float32),
        # a fraction int32 would truncate
        (0.5, torch.float32),
        (-0.5, torch.float32),
        (float("-inf"), torch.float32),
        (float("inf"), torch.float32),
        (float("nan"), torch.float32),
    ],
)
def test_non_zero_pos_to_idx_dtype(padval, dtype):
    """An fp32 input gives int32 only for an integral padval of magnitude <= 2**24.

    The CPU kernel, the fake kernel and the lowering share one rule, so a padval
    that int32 cannot hold must give the same float32 on all of them.
    """
    x = torch.tensor([[0.0, 1.0], [2.0, 0.0], [0.0, 3.0]])
    cpu = non_zero_pos_to_idx(x, 0, padval)
    assert cpu.dtype == dtype
    with FakeTensorMode():
        assert non_zero_pos_to_idx(torch.empty(3, 2), 0, padval).dtype == dtype
    # the zero positions hold the padval as given, in whichever dtype
    zeros = cpu[x == 0]
    if math.isnan(padval):
        assert torch.isnan(zeros).all()
    else:
        assert (zeros == padval).all()


@pytest.mark.parametrize("padval", [10**400, -(10**400), 2**63, -(2**63)])
def test_non_zero_pos_to_idx_dtype_huge_int_padval(padval):
    """A Python int too large for a float keeps the input dtype, with no error."""
    from torch_spyre._inductor.customops import non_zero_pos_to_idx_dtype

    assert non_zero_pos_to_idx_dtype(torch.float32, padval) == torch.float32


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("padval", [-1.0, 0.5, float("-inf")])
def test_non_zero_pos_to_idx_dtype_not_fp32(dtype, padval):
    """fp16 and bf16 keep their dtype whatever the padval."""
    x = torch.tensor([[0.0, 1.0], [2.0, 0.0]]).to(dtype)
    assert non_zero_pos_to_idx(x, 0, padval).dtype == dtype
    with FakeTensorMode():
        assert (
            non_zero_pos_to_idx(torch.empty(2, 2, dtype=dtype), 0, padval).dtype
            == dtype
        )


def test_topkvalue_fake_dtype():
    with FakeTensorMode():
        x = torch.empty(64, 32)
        assert topkvalue(x, 8, 1).dtype == torch.float32
        assert topkvalue(x, 8, 1, True).dtype == torch.int32
        assert topkvalue(x, 8, 1, True).shape == (64, 8)


register_multicore_variants(
    _Fp32IndexScenarios, "TestFp32Index", globals(), counts=SENCORES
)
