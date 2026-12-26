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

"""Consolidated scatter-style indirect-access tests (one file per op family).

Each scenario routes its compile through
self._stage_and_e2e(...): it asserts across every capture-path stage --
classification, op-spec structure (IndirectAccess on the output), and SDSC
fields -- and then runs the kernel end-to-end on the real backend.

The two forms that crash during compilation -- index_fill (rank-0 scalar
Constant codegen) and masked_scatter (mask-based CPU fallback) -- stay
capture-only via check(expect=CRASHED); there is no bundle to run end-to-end.

"""

import os
import sys

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch._inductor.exc import InductorError
from torch._inductor.utils import run_and_get_code

sys.path.insert(0, os.path.dirname(__file__))
from indirect_access_common import (  # noqa: E402
    CRASHED,
    GATHER_OP_SPEC,
    SCATTER_OP_SPEC,
    register_multicore_variants,
)
from utils_inductor import expects_raise  # noqa: E402

from torch_spyre._C import (  # noqa: E402
    SpyreTensorLayout,
    get_device_dtype,
    get_elem_in_stick,
)
from torch_spyre._inductor.errors import Unsupported  # noqa: E402


# The backend scheduler's rejection of a scatter bundle (#4409), as it appears in
# the BackendCompilerFailed message.
_INDEX_STICK_DIM_ERROR = "Expect index stick dim to be innermost in chunk loop order"

# dbo-opt's rejection of a full-rank torch.scatter index on a non-leading dim of a
# 5-D destination (GatherIndexConversion.cpp), as it appears in the compile error.
_GATHER_INDEX_CONVERSION_ERROR = r"fmod\(dsDim, size\) == 0"
_STICK_DIM_SCATTER = pytest.mark.xfail(
    strict=True,
    raises=InductorError,
    reason=(
        "index_add along the stick (last) dim fails to compile with "
        "'cannot re-tile: no size-1 stick target' (#4399)"
    ),
)


class _ScatterScenarios:
    """torch scatter-family ops: one compile + all-stage checks per scenario.

    A plain mixin (not a TestCase, so it is not collected on its own). The
    concrete, collectable classes ``TestScatter_cores{1,2,4,8,16,32}`` are
    generated at the bottom of the module by ``register_multicore_variants``,
    each pinned to its SENCORES value via ``@config.patch``.
    """

    def _row_store(self, M=128, N=256, P=3, dtype=torch.int32):
        """Common row-store operands: out[M,N], src[P,N], 1-D idx[P], all named."""
        out = torch.zeros(M, N, dtype=torch.float16).to("spyre")
        src = torch.rand(P, N, dtype=torch.float16).to("spyre")
        idx = torch.arange(P, dtype=dtype).to("spyre")
        self.name_dims(out, {"M": M, "N": N})
        self.name_dims(src, {"P": P, "N": N})
        self.name_dims(idx, {"P": P})
        return out, src, idx

    def _full_index_store(self, M=128, N=256, P=3, dtype=torch.int32):
        """Operands for scatter with a full [P,N] index tensor: out[M,N], src[P,N].
        Index is uniform per row (all N columns in a row scatter to the same target
        row) to ensure collision-free unique indices; per-element variation within
        a row is not exercised."""
        out = torch.zeros(M, N, dtype=torch.float16).to("spyre")
        src = torch.rand(P, N, dtype=torch.float16).to("spyre")
        index = (
            torch.randperm(M, dtype=dtype)[:P]
            .unsqueeze(1)
            .expand(P, N)
            .contiguous()
            .to("spyre")
        )
        self.name_dims(out, {"M": M, "N": N})
        self.name_dims(src, {"P": P, "N": N})
        self.name_dims(index, {"P": P, "N": N})
        return out, src, index

    # -- Working index-tensor scatters: op spec with output IndirectAccess --
    def test_index_put(self):
        """out[idx] = src"""
        out, src, idx = self._row_store()

        def kernel(out, src, idx):
            out[idx] = src
            return out

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC)

    def test_index_put_with_exp(self):
        """out[idx] = src.exp() -- index_put fused with a unary operation."""
        out, src, idx = self._row_store()

        def kernel(out, src, idx):
            out[idx] = src.exp()
            return out

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, op="exp")

    def test_index_put_batched_dim1(self):
        """y[:, i] = src -- batched scatter indexing a non-leading dim.

        y[B,M,N], src[B,P,N], 1-D idx[P] shared across the batch: every batch
        slice scatters its P rows into the same M-dim positions.
        """
        Bn, M, N, P = 4, 16, 1024, 6
        y = torch.rand(Bn, M, N, dtype=torch.float16).to("spyre")
        src = torch.rand(Bn, P, N, dtype=torch.float16).to("spyre")
        # Unique rows: with a repeated index `y[:, idx] = src` has no defined winner.
        idx = torch.randperm(M, dtype=torch.int32)[:P].to("spyre")
        self.name_dims(y, {"B": Bn, "M": M, "N": N})
        self.name_dims(src, {"B": Bn, "P": P, "N": N})
        self.name_dims(idx, {"P": P})

        def kernel(y, src, idx):
            y[:, idx] = src
            return y

        self._stage_and_e2e(kernel, y, src, idx, expect=SCATTER_OP_SPEC)

    def test_index_put_4d_dim2_default_layout_destination(self):
        """Scatter on dim 2 of a 4-D destination that has the DEFAULT device layout.

        Indirect access addresses the indexed dimension through the *device* layout and
        requires it at device position 0. A destination allocated plainly --
        ``torch.zeros(...).to("spyre")`` -- puts dim 2 elsewhere, so unless the layout
        is enforced the scatter writes the wrong rows **silently, with no error**
        (torch-spyre#3705).

        The existing dim-0 and dim-1 scatter tests above do not cover this: their
        shapes happen to place the indexed dim at device position 0 already. This is
        the shape a decode-time query stick uses (``[batch, heads, 64, head_dim]``,
        writing one row), which is where the silent corruption was first observed.
        """
        Bn, H, M, N, P = 1, 4, 64, 256, 1
        dst = torch.zeros(Bn, H, M, N, dtype=torch.float16)
        src = torch.rand(Bn, H, P, N, dtype=torch.float16)
        # int64: index_copy_ requires a long index, unlike the index_put tests above.
        idx = torch.tensor([7], dtype=torch.int64)

        def kernel(dst, src, idx):
            dst.index_copy_(2, idx, src)
            return dst

        expected = kernel(dst.clone(), src.clone(), idx.clone())
        actual = torch.compile(kernel, dynamic=False)(
            dst.clone().to("spyre"), src.to("spyre"), idx.to("spyre")
        ).to("cpu")
        torch.testing.assert_close(actual, expected)

    def test_index_copy_transposed_source(self):
        """Scatter a computed ``[B, L, H, D] -> [B, H, L, D]`` view.

        RoPE produces K in this form before writing it into a pinned KV cache.
        The cache is longer than K, so an inserted restickify must retain K's
        source geometry rather than inheriting the destination extent.  The
        scatter must not require an explicit ``contiguous()`` in the model.
        """
        Bn, H, L, D, M = 1, 8, 320, 256, 384
        dtype = torch.bfloat16
        generator = torch.Generator().manual_seed(0)
        src = torch.randn(Bn, L, H, D, dtype=dtype, generator=generator)
        freqs = torch.randn(Bn, L, 2, 2, D // 2, dtype=dtype, generator=generator)
        dst = torch.zeros(Bn, H, M, D, dtype=dtype)
        eps = get_elem_in_stick(dtype)
        cache_layout = SpyreTensorLayout(
            device_size=[M, H, D // eps, Bn, eps],
            stride_map=[D, M * D, eps, H * M * D, 1],
            device_dtype=get_device_dtype(dtype),
            valid_elements={(0,): M, (1,): H, (2, 4): D, (3,): Bn},
        )

        def apply_rope(src, freqs):
            source = src.transpose(1, 2)
            source = source.transpose(1, 2).reshape(Bn, L, H, 2, D // 2)
            return (
                freqs[:, :, None, :, :, :]
                .mul(source.unsqueeze(-3))
                .sum(4, keepdim=True)
                .flatten(3)
                .transpose(1, 2)
            )

        def kernel(dst, src, freqs, idx):
            source = apply_rope(src, freqs)
            dst.index_copy_(2, idx, source)
            return dst

        def kernel_with_contiguous_source(dst, src, freqs, idx):
            source = apply_rope(src, freqs).contiguous()
            dst.index_copy_(2, idx, source)
            return dst

        spyre_src = src.to("spyre")
        spyre_freqs = freqs.to("spyre")
        idx = torch.arange(L, dtype=torch.int64)
        expected = kernel(dst.clone(), src, freqs, idx)
        actual = torch.compile(kernel, dynamic=False)(
            dst.to("spyre", device_layout=cache_layout),
            spyre_src,
            spyre_freqs,
            idx.to("spyre"),
        ).to("cpu")
        contiguous_actual = torch.compile(kernel_with_contiguous_source, dynamic=False)(
            dst.to("spyre", device_layout=cache_layout),
            spyre_src,
            spyre_freqs,
            idx.to("spyre"),
        ).to("cpu")
        torch.testing.assert_close(actual, contiguous_actual)
        # CPU and Spyre may accumulate the two-term bf16 RoPE reduction in a
        # different order; layout corruption is orders of magnitude larger.
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.02)

    def test_index_copy_fp8_e4m3_kv_cache(self):
        """FP8 (torch.float8_e4m3fn) static KV-cache update via index_copy_ (#4710).

        A pinned [B, H, max_seq, D] FP8 cache (max_seq at device position 0,
        D=128 is one FP8 stick) takes a 128-token prefill write and then a
        1-token decode write on dim 2, both into the same device tensor. The
        scatter lowers to an identity copy, which create_op_spec allows for
        every dtype, so no SPYRE_FP8_OPS entry is needed. CPU has no float8
        index_copy_, so the reference runs in fp32; small integers are exact in
        E4M3, so the compare is exact.
        """
        Bn, H, L, D, M = 1, 8, 128, 128, 512
        dtype = torch.float8_e4m3fn
        eps = get_elem_in_stick(dtype)
        cache_layout = SpyreTensorLayout(
            device_size=[M, H, (D + eps - 1) // eps, Bn, eps],
            stride_map=[D, M * D, eps, H * M * D, 1],
            device_dtype=get_device_dtype(dtype),
            valid_elements={(0,): M, (1,): H, (2, 4): D, (3,): Bn},
        )

        def store(dst, src, idx):
            dst.index_copy_(2, idx, src)
            return dst

        compiled = torch.compile(store, dynamic=False)
        expected = torch.zeros(Bn, H, M, D)
        # One device-resident cache takes both writes, as a real KV cache does:
        # prefill writes positions [0, L), then decode appends position L.
        cache = expected.to(dtype).to("spyre", device_layout=cache_layout)
        for idx in (torch.arange(L), torch.tensor([L])):
            src = torch.randint(-10, 10, (Bn, H, len(idx), D)).float()
            expected = store(expected, src, idx)
            compiled(cache, src.to(dtype).to("spyre"), idx.to("spyre"))
            torch.testing.assert_close(cache.cpu().float(), expected, atol=0, rtol=0)

    def test_index_copy_fp8_e4m3_paged_kv_cache_e2e(self):
        """FP8 index_copy into a paged-KV-cache-shaped destination (#4710).

        FP8 variant of test_index_copy_e2e / test_index_copy_decode_e2e: a
        [L, H, D] cache on the paged layout (L outermost, D=128 one FP8 stick)
        takes a multi-token (P=3) and a single-token decode (P=1) write at
        unique random slots. The reference runs in fp32 (no CPU float8
        index_copy); small integers are exact in E4M3, so the compare is exact.
        """
        dtype = torch.float8_e4m3fn
        L, H, D = 576, 8, 128
        eps = get_elem_in_stick(dtype)
        stl = SpyreTensorLayout(
            device_size=[L, H, (D + eps - 1) // eps, eps],
            stride_map=[H * D, D, eps, 1],
            device_dtype=get_device_dtype(dtype),
            valid_elements={(0,): L, (1,): H, (2, 3): D},
        )

        def kernel(c, s, i):
            return c.index_copy(0, i, s)

        for P in (3, 1):
            with self.subTest(P=P):
                torch._dynamo.reset()
                cache = torch.randint(-10, 10, (L, H, D)).float()
                src = torch.randint(-10, 10, (P, H, D)).float()
                idx = torch.randperm(L, dtype=torch.int64)[:P]
                expected = kernel(cache, src, idx)
                actual = torch.compile(kernel, dynamic=False)(
                    cache.to(dtype).to("spyre", device_layout=stl),
                    src.to(dtype).to("spyre"),
                    idx.to("spyre"),
                ).cpu()
                torch.testing.assert_close(actual.float(), expected, atol=0, rtol=0)

    def test_fp8_kv_cache_write_then_read_e2e(self):
        """FP8 KV-cache round trip: quantize, scatter, gather pages, dequantize.

        The path paged attention uses with an FP8 cache (#4710, #4711): new
        tokens are quantized on device (qfp8ch), written into the paged cache
        by slot with index_copy_, then whole pages are read with index_select
        and dequantized. The cache stays on device across the two graphs.

        The cache starts as zeros on purpose: a nonzero host-loaded FP8 cache
        decodes wrongly today, because the gather/scatter writes the QFP8CH
        bytes under a STANDARD tag and fp8todl16 assumes QFP8CH order for any
        FP8 input (#QFP8CH_ISSUE). This test must keep passing once that is fixed.
        Small integers with scale 1.0 are exact, so the compare is exact.
        """
        dtype = torch.float8_e4m3fn
        NP, BLK, H, D, P = 16, 64, 8, 128, 5
        L = NP * BLK
        eps = get_elem_in_stick(dtype)
        stl = SpyreTensorLayout(
            device_size=[L, H, (D + eps - 1) // eps, eps],
            stride_map=[H * D, D, eps, 1],
            device_dtype=get_device_dtype(dtype),
            valid_elements={(0,): L, (1,): H, (2, 3): D},
        )
        scale = torch.tensor([1.0], dtype=torch.float16)

        def write(cache, k, scale, slots):
            q = torch.ops.spyre.quantize_fp8_with_scale(k, scale)
            cache.index_copy_(0, slots, q)
            return cache

        def read(cache, scale, page_ids):
            pages = cache.view(NP, BLK, H, D).index_select(0, page_ids)
            return torch.ops.spyre.dequantize_fp8_with_scale(pages, scale)

        k = torch.randint(-10, 10, (P, H, D)).to(torch.float16)
        slots = torch.randperm(L, dtype=torch.int64)[:P]
        page_ids = torch.randperm(NP).to(torch.int32)
        expected = torch.zeros(L, H, D, dtype=torch.float16).index_copy(0, slots, k)
        expected = expected.view(NP, BLK, H, D).index_select(0, page_ids)

        cache = torch.zeros(L, H, D).to(dtype).to("spyre", device_layout=stl)
        scale_dev = scale.to("spyre")
        torch.compile(write, dynamic=False)(
            cache, k.to("spyre"), scale_dev, slots.to("spyre")
        )
        actual = torch.compile(read, dynamic=False)(
            cache, scale_dev, page_ids.to("spyre")
        ).cpu()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_index_put_p7(self):
        """y[idx] = src -- 1-D scatter with an odd (non-power-of-2) P=7."""
        M, N, P = 16, 1024, 7
        y = torch.rand(M, N, dtype=torch.float16).to("spyre")
        src = torch.rand(P, N, dtype=torch.float16).to("spyre")
        idx = torch.arange(P, dtype=torch.int32).to("spyre")
        self.name_dims(y, {"M": M, "N": N})
        self.name_dims(src, {"P": P, "N": N})
        self.name_dims(idx, {"P": P})

        def kernel(y, src, idx):
            y[idx] = src
            return y

        self._stage_and_e2e(kernel, y, src, idx, expect=SCATTER_OP_SPEC)

    def test_index_put_3d_dim0(self):
        """y[idx] = src -- 3-D scatter on dim 0.

        y[M,N,K], src[P,N,K], 1-D idx[P]: scatter P rows into M dimension
        of a 3-D tensor.
        """
        M, N, K, P = 32, 64, 128, 8
        y = torch.rand(M, N, K, dtype=torch.float16).to("spyre")
        src = torch.rand(P, N, K, dtype=torch.float16).to("spyre")
        idx = torch.arange(P, dtype=torch.int32).to("spyre")
        self.name_dims(y, {"M": M, "N": N, "K": K})
        self.name_dims(src, {"P": P, "N": N, "K": K})
        self.name_dims(idx, {"P": P})

        def kernel(y, src, idx):
            y[idx] = src
            return y

        self._stage_and_e2e(kernel, y, src, idx, expect=SCATTER_OP_SPEC)

    def test_index_put_4d_dim0(self):
        """y[idx] = src -- 4-D scatter on dim 0.

        y[M,N,K,L], src[P,N,K,L], 1-D idx[P]: scatter P rows into M dimension
        of a 4-D tensor.
        """
        M, N, K, L, P = 16, 32, 64, 256, 6
        y = torch.rand(M, N, K, L, dtype=torch.float16).to("spyre")
        src = torch.rand(P, N, K, L, dtype=torch.float16).to("spyre")
        idx = torch.arange(P, dtype=torch.int32).to("spyre")
        self.name_dims(y, {"M": M, "N": N, "K": K, "L": L})
        self.name_dims(src, {"P": P, "N": N, "K": K, "L": L})
        self.name_dims(idx, {"P": P})

        def kernel(y, src, idx):
            y[idx] = src
            return y

        self._stage_and_e2e(kernel, y, src, idx, expect=SCATTER_OP_SPEC)

    def test_scatter(self):
        """torch.scatter(out, 0, index, src)"""
        out, src, index = self._full_index_store(dtype=torch.int64)

        def kernel(out, src, index):
            return torch.scatter(out, 0, index, src)

        # torch.scatter on dim 0 does not compile: the backend scheduler rejects
        # the bundle (#4409). Drop the pin once that is fixed.
        self._stage_and_e2e(
            kernel,
            out,
            src,
            index,
            expect=SCATTER_OP_SPEC,
            expect_backend_error=_INDEX_STICK_DIM_ERROR,
        )

    @expects_raise
    def test_scatter_5d_dim2(self):
        """torch.scatter(out, 2, index, src) on a 5-D destination, full-rank index.

        out[2,4,8,16,64], src[2,4,3,16,64], and an int64 index with src's shape
        whose entries along dim 2 are 3 unique rows (constant over every other
        dim, so there is no write collision). The frontend reaches a scatter op
        spec, then dbo-opt rejects the bundle (#4844). The same compile with a
        1-D index (index_copy_ / index_put, see test_index_copy_5d_each_dim_e2e)
        works.
        """
        shape, P = (2, 4, 8, 16, 64), 3
        src_shape = (*shape[:2], P, *shape[3:])
        out = torch.zeros(shape, dtype=torch.float16).to("spyre")
        src = torch.rand(src_shape, dtype=torch.float16).to("spyre")
        rows = torch.randperm(shape[2], dtype=torch.int64)[:P]
        index = rows.view(1, 1, P, 1, 1).expand(src_shape).contiguous().to("spyre")

        def kernel(out, src, index):
            return torch.scatter(out, 2, index, src)

        self.check(kernel, out, src, index, expect=SCATTER_OP_SPEC)

        # TODO(#4844): a full-rank torch.scatter index does not compile (dbo-opt
        # asserts in GatherIndexConversion.cpp; torch.gather with a 2-D index fails
        # the same way, see test_torch_gather). Once it is fixed turn this into a
        # positive test that compares with the CPU result.
        torch._dynamo.reset()
        with pytest.raises(
            BackendCompilerFailed,
            match=_GATHER_INDEX_CONVERSION_ERROR,
        ):
            torch.compile(kernel, dynamic=False)(out, src, index)

    def test_scatter_method_without_unary(self):
        """out.scatter_(0, index, src) -- in-place method form without a unary."""
        out, src, index = self._full_index_store()

        def kernel(out, src, index):
            return out.scatter_(0, index, src)

        # torch.scatter on dim 0 does not compile: the backend scheduler rejects
        # the bundle (#4409). Drop the pin once that is fixed.
        self._stage_and_e2e(
            kernel,
            out,
            src,
            index,
            expect=SCATTER_OP_SPEC,
            expect_backend_error=_INDEX_STICK_DIM_ERROR,
        )

    def test_scatter_with_exp(self):
        """y.scatter_(0, index, src.exp()) -- fused unary, exp runs on Spyre.

        Also pins the detection gap: indirect_info_from_op flags gather
        loads but not scatter stores (the output is recognized later in
        superdsc via is_output_tensor), so detected=False here.
        """
        out, src, index = self._full_index_store()

        def kernel(out, src, index):
            return out.scatter_(0, index, src.exp())

        # The backend scheduler rejects the bundle (#4409); drop the pin once fixed.
        self._stage_and_e2e(
            kernel,
            out,
            src,
            index,
            expect=SCATTER_OP_SPEC,
            op="exp",
            detected=False,
            expect_backend_error=_INDEX_STICK_DIM_ERROR,
        )

    def test_scatter_add(self):
        """y.scatter_add_(0, index, src)"""
        out, src, index = self._full_index_store()

        def kernel(out, src, index):
            return out.scatter_add_(0, index, src)

        # torch.scatter on dim 0 does not compile: the backend scheduler rejects
        # the bundle (#4409). Drop the pin once that is fixed.
        self._stage_and_e2e(
            kernel,
            out,
            src,
            index,
            expect=SCATTER_OP_SPEC,
            expect_backend_error=_INDEX_STICK_DIM_ERROR,
        )

    def test_index_copy(self):
        """torch.index_copy(out, 0, idx, src).

        index_copy requires a long (int64) index, unlike the int32-friendly
        index_put/index_add, so the CPU reference needs an int64 index here.
        """
        out, src, idx = self._row_store(dtype=torch.int64)

        def kernel(out, src, idx):
            return torch.index_copy(out, 0, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC)

    def test_index_copy_inplace_3d(self):
        """out.index_copy_(0, idx, src) for 3-D tensor [rows, 8, 128] covering small
        row counts including the P=1 single-row scatter scenario (rows in (1, 2)).
        """

        def store(out, index, src):
            out.index_copy_(0, index, src)

        for rows in (1, 2):
            with self.subTest(rows=rows):
                torch._dynamo.reset()
                out = torch.zeros(rows, 8, 128, dtype=torch.float16, device="spyre")
                src = torch.randn(rows, 8, 128, dtype=torch.float16).to("spyre")
                idx = torch.arange(rows, dtype=torch.int64).to("spyre")
                torch.compile(store, dynamic=False)(out, idx, src)
                self.assertFalse(
                    bool(out.cpu().eq(0).all()),
                    f"rows={rows}: destination still all zero?",
                )

    def test_index_copy_inplace_3d_e2e(self):
        """Regression test for index_copy_ on 3-D tensor [rows, 8, 128] covering
        the P=1 (rows=1) single-row write path (verifying writes are not silently elided)
        and normal scatter (rows=2), comparing results against CPU reference.
        """
        for rows in (1, 2):
            with self.subTest(rows=rows):
                torch._dynamo.reset()
                out = torch.zeros(rows, 8, 128, dtype=torch.float16)
                src = torch.randn(rows, 8, 128, dtype=torch.float16)
                idx = torch.arange(rows, dtype=torch.int64)

                def store(out, idx, src):
                    out.index_copy_(0, idx, src)
                    return out

                self._assert_compiled_matches_cpu(
                    store, out.clone().to("spyre"), idx.to("spyre"), src.to("spyre")
                )

    def test_index_put_p1_2d_e2e(self):
        """Regression: P=1 index_put on a 2-D default-layout destination.

        The core P=1 bug: Inductor eliminates the scatter-index loop when the
        index has exactly one element.  Before the fix, the store-side builder
        returned no scatter symbols, requirement was None, and the destination
        layout was never enforced -- so out[idx] = src silently wrote nothing.
        This is the simplest 2-D manifestation of that path.
        """
        M, N = 64, 256
        for idx_val in (0, M // 2, M - 1):
            with self.subTest(idx_val=idx_val):
                torch._dynamo.reset()
                out = torch.zeros(M, N, dtype=torch.float16)
                src = torch.randn(1, N, dtype=torch.float16)
                idx = torch.tensor([idx_val], dtype=torch.int64)

                def store(out, idx, src):
                    out[idx] = src
                    return out

                self._assert_compiled_matches_cpu(
                    store, out.clone().to("spyre"), idx.to("spyre"), src.to("spyre")
                )

    def test_index_put_p1_3d_e2e(self):
        """Regression: P=1 index_put on a 3-D default-layout tensor.

        Mirrors test_index_put_3d_dim0 but with P=1 to exercise the P=1
        singleton-placeholder path through _p1_scatter_device_pos for a 3-D
        shape (device layout has an extra non-stick leading dim).
        """
        M, N, K = 32, 8, 128
        for idx_val in (0, M - 1):
            with self.subTest(idx_val=idx_val):
                torch._dynamo.reset()
                out = torch.zeros(M, N, K, dtype=torch.float16)
                src = torch.randn(1, N, K, dtype=torch.float16)
                idx = torch.tensor([idx_val], dtype=torch.int64)

                def store(out, idx, src):
                    out[idx] = src
                    return out

                self._assert_compiled_matches_cpu(
                    store, out.clone().to("spyre"), idx.to("spyre"), src.to("spyre")
                )

    def test_index_copy_p1_4d_nonleading_dim_e2e(self):
        """Regression: P=1 index_copy_ on a 4-D tensor where the scattered dim
        is NOT dim 0.

        Mirrors test_index_put_4d_dim2_default_layout_destination (P=1 there too,
        but via index_copy_ on dim 2 of [Bn, H, M, N]).  The default device layout
        places dim 2 behind dim 1 (H) in device address space, so without layout
        enforcement the single-row write lands at the wrong address or is elided.
        """
        Bn, H, M, N = 1, 4, 64, 256
        dst = torch.zeros(Bn, H, M, N, dtype=torch.float16)
        src = torch.randn(Bn, H, 1, N, dtype=torch.float16)
        idx = torch.tensor([7], dtype=torch.int64)

        def kernel(dst, idx, src):
            dst.index_copy_(2, idx, src)
            return dst

        self._assert_compiled_matches_cpu(
            kernel, dst.clone().to("spyre"), idx.to("spyre"), src.to("spyre")
        )

    def test_index_copy_p1_multi_singleton_target_dim1_e2e(self):
        """Regression: P=1 scatter targeting dim=1 on a shape with multiple singleton dimensions [1, 1, 64, 256].

        When a tensor contains multiple singleton dimensions, the disambiguation logic in
        _p1_scatter_device_pos ensures dim 1 is targeted and rotated outermost instead of
        wrongly picking dim 0.
        """
        batch, num_heads, seq, head_dim = 1, 1, 64, 256
        dst = torch.zeros(batch, num_heads, seq, head_dim, dtype=torch.float16)
        src = torch.randn(batch, 1, seq, head_dim, dtype=torch.float16)
        idx = torch.tensor([0], dtype=torch.int64)

        def kernel(dst, idx, src):
            dst.index_copy_(1, idx, src)
            return dst

        self._assert_compiled_matches_cpu(
            kernel, dst.clone().to("spyre"), idx.to("spyre"), src.to("spyre")
        )

    def test_index_copy_p1_multi_singleton_target_dim2_e2e(self):
        """Regression: P=1 scatter targeting dim=2 on a shape with multiple leading singleton dimensions [1, 1, 64, 256]."""
        batch, num_heads, seq, head_dim = 1, 1, 64, 256
        dst = torch.zeros(batch, num_heads, seq, head_dim, dtype=torch.float16)
        src = torch.randn(batch, num_heads, 1, head_dim, dtype=torch.float16)
        idx = torch.tensor([7], dtype=torch.int64)

        def kernel(dst, idx, src):
            dst.index_copy_(2, idx, src)
            return dst

        self._assert_compiled_matches_cpu(
            kernel, dst.clone().to("spyre"), idx.to("spyre"), src.to("spyre")
        )

    def test_index_put_decode_e2e(self):
        """Regression: P=1 index_put on a paged-KV-cache-shaped layout.

        Symmetric to test_index_copy_decode_e2e: the same single-token decode
        shape ([576, 8, 128], P=1) but accessed via index_put (out[idx] = src)
        instead of index_copy.  Pins that the P=1 fix applies to both surface
        APIs when the destination has a custom (non-default) device layout.
        """
        cache, src, idx = self._paged_kv_cache_operands(P=1)

        def kernel(c, s, i):
            c[i] = s
            return c

        self._assert_compiled_matches_cpu(kernel, cache, src, idx)

    def _paged_cache_layout(self, L=576, H=8, D=128):
        """The paged-KV-cache device layout for a [L, H, D] fp16 tensor: L
        (the indirectly-accessed dim) outermost, then H, then D split into
        (stick_count, elems_per_stick) -- mirroring the real paged-KV-cache
        layout used by attention decode/prefill (see test_paged.py)."""
        eps = get_elem_in_stick(torch.float16)
        return SpyreTensorLayout(
            [L, H, (D + eps - 1) // eps, eps],
            [H * D, D, eps, 1],
            get_device_dtype(torch.float16),
            {(0,): L, (1,): H, (2, 3): D},
        )

    def _paged_kv_cache_operands(self, L=576, H=8, D=128, P=3):
        """A paged-KV-store-shaped scatter target: cache[L, H, D] on the paged
        device layout, plus a matching src[P, H, D] and an int64 idx[P]."""
        stl = self._paged_cache_layout(L=L, H=H, D=D)
        cache = torch.rand(L, H, D, dtype=torch.float16)
        src = torch.rand(P, H, D, dtype=torch.float16)
        idx = torch.randperm(L, dtype=torch.int64)[:P]
        cache_dev = cache.to("spyre", device_layout=stl)
        src_dev = src.to("spyre")
        idx_dev = idx.to("spyre")
        return cache_dev, src_dev, idx_dev

    def _assert_compiled_matches_cpu(self, kernel, *dev_args):
        """Run `kernel` through torch.compile on device and require the result
        to match the CPU eager reference -- a hard assertion.
        Compute CPU reference from pristine inputs before compiled run to catch
        mutations that corrupt non-indexed regions."""
        cpu_args = [
            a.cpu()
            if isinstance(a, torch.Tensor) and a.device.type == "spyre"
            else a.clone()
            if isinstance(a, torch.Tensor)
            else a
            for a in dev_args
        ]
        reference = kernel(*cpu_args)
        result = torch.compile(kernel, dynamic=False)(*dev_args)
        torch.testing.assert_close(result.cpu(), reference)

    def test_index_copy_e2e(self):
        """torch.compile(index_copy) against a paged-KV-cache-shaped device
        layout ([576, 8, 128]), run e2e and
        require the result to match the CPU reference."""
        cache, src, idx = self._paged_kv_cache_operands()

        def kernel(c, s, i):
            return c.index_copy(0, i, s)

        self._assert_compiled_matches_cpu(kernel, cache, src, idx)

    def test_index_copy_decode_e2e(self):
        """Decode-shaped variant: a single-token write (P=1), the common
        per-step KV-cache update pattern during autoregressive decode."""
        cache, src, idx = self._paged_kv_cache_operands(P=1)

        def kernel(c, s, i):
            return c.index_copy(0, i, s)

        self._assert_compiled_matches_cpu(kernel, cache, src, idx)

    def test_index_put_e2e(self):
        """y[idx] = src against a paged-KV-cache-shaped device layout --
        index_put's simpler assignment form, run e2e against the CPU
        reference (cf. test_index_put's default-layout version)."""
        y, src, idx = self._paged_kv_cache_operands()

        def kernel(y, src, idx):
            y[idx] = src
            return y

        self._assert_compiled_matches_cpu(kernel, y, src, idx)

    def test_index_put_second_target_e2e(self):
        """z[idx] = src against a *second*, differently-shaped paged-cache
        tensor (fewer, wider rows) -- pins that the paged-cache path isn't
        special-cased to one shape."""
        z, src, idx = self._paged_kv_cache_operands(L=288, H=4, D=128, P=5)

        def kernel(z, src, idx):
            z[idx] = src
            return z

        self._assert_compiled_matches_cpu(kernel, z, src, idx)

    def test_index_put_two_targets_sum_e2e(self):
        """z[j] = src_z; y[i] = src_y; return z + y -- two independent
        indirect-output scatters into differently-shaped paged caches
        combined by a direct pointwise op in the same compiled graph."""
        y, src_y, idx_y = self._paged_kv_cache_operands(L=576, H=8, D=128)
        z, src_z, idx_z = self._paged_kv_cache_operands(L=576, H=8, D=128)

        def kernel(y, src_y, idx_y, z, src_z, idx_z):
            y[idx_y] = src_y
            z[idx_z] = src_z
            return z + y

        self._assert_compiled_matches_cpu(kernel, y, src_y, idx_y, z, src_z, idx_z)

    def test_scatter_dim1_router(self):
        """dst.scatter(1, idx, src) on a [192, 128] fp16 router map -- #4404.

        Llama 4 router densify (K=1). The destination is re-tiled so its stick
        sits on a size-1 dim, and the copy-back out of it is a restickify with
        an elided input, which needs a gap dim on the destination itself.
        insert_restickify_padding cannot pad a buffer written in place (#6730),
        so the compile stops there, before codegen. It stops at the same place
        whether or not the copy-in records an input-layout override, so this
        test does not cover #4404's codegen assert;
        TestMutationRelayoutCopyReadsPaddedTarget in test_padding.py does.
        """
        T, E = 192, 128
        dst = torch.full((T, E), float("-inf"), dtype=torch.float16).to("spyre")
        # One column per row, so no two writes share a destination.
        idx = torch.stack([torch.randperm(E)[:1] for _ in range(T)]).to("spyre")
        src = (torch.arange(T, dtype=torch.float32) / 7.0).to(torch.float16)
        src = src.unsqueeze(1).to("spyre")

        # TODO(#6730): once the copy-back restickifies into a fresh buffer, run
        # this end to end with _stage_and_e2e; the values still differ from CPU
        # until #4403 is fixed, so pin that with expect_close=False.
        result = self.check(
            lambda d, i, s: d.scatter(1, i, s), dst, idx, src, expect=CRASHED
        )
        self.assertRegex(
            str(result.exc),
            r"insert_restickify_padding: restickify written into a slice of "
            r"another buffer",
        )

    def test_index_copy_twice_into_one_destination_e2e(self):
        """Two in-place index_copy_ calls into one graph input: the second
        scatter must start from the destination the first one wrote."""
        dst = torch.zeros(128, 128, dtype=torch.float16).to("spyre")
        src0 = torch.rand(4, 128, dtype=torch.float16).to("spyre")
        src1 = torch.rand(4, 128, dtype=torch.float16).to("spyre")
        idx0 = torch.arange(0, 4, dtype=torch.int64).to("spyre")
        idx1 = torch.arange(64, 68, dtype=torch.int64).to("spyre")

        def kernel(dst, src0, src1, idx0, idx1):
            dst.index_copy_(0, idx0, src0)
            dst.index_copy_(0, idx1, src1)
            return dst

        self._assert_compiled_matches_cpu(kernel, dst, src0, src1, idx0, idx1)

    def test_substick_index_copy_over_many_outer_entries_e2e(self):
        """index_copy_ into [T, N, 1] with N >= 64: every outer entry of every
        row must go to the row its index names. The index is one value per
        row, repeated over N; it must not be read as an N-long tensor."""
        for n in (64, 128):
            with self.subTest(n=n):
                cache = torch.zeros(8, n, 1, dtype=torch.float16).to("spyre")
                src = torch.rand(4, n, 1, dtype=torch.float16).to("spyre")
                idx = torch.tensor([7, 6, 5, 4], dtype=torch.int64).to("spyre")

                def kernel(cache, idx, src):
                    cache.index_copy_(0, idx, src)
                    return cache

                self._assert_compiled_matches_cpu(kernel, cache, idx, src)

    @staticmethod
    def _lx_planner(co_opt):
        """LX planning on; both planners decide input clones, in separate code."""
        from torch_spyre._inductor import config

        torch._dynamo.reset()
        return config.patch(lx_planning=True, co_optimizing_lx_planning=co_opt)

    def _default_layout_pool_operands(self, P=192, D=64, rows=32):
        """A default-layout pool, which a scatter relayouts, two row sets, a source."""
        pool = torch.full((P, D), 3.0, dtype=torch.float16)
        src = torch.rand(rows, D, dtype=torch.float16)
        perm = torch.randperm(P)
        idx_a, idx_b = perm[:rows], perm[rows : 2 * rows]
        return pool.to("spyre"), src.to("spyre"), idx_a.to("spyre"), idx_b.to("spyre")

    def test_index_copy_then_read_default_layout_input_e2e(self):
        """A later read of a scattered graph input sees the write, not a stale LX clone."""

        def kernel(pool, src, idx):
            pool.index_copy_(0, idx, src)
            return pool * 2

        for co_opt in (True, False):
            with self.subTest(co_opt=co_opt), self._lx_planner(co_opt):
                pool, src, idx, _ = self._default_layout_pool_operands()
                self._assert_compiled_matches_cpu(kernel, pool, src, idx)

    def test_index_copy_twice_into_default_layout_input_e2e(self):
        """Two scatters into one graph input keep both writes."""

        def kernel(pool, src, idx_a, idx_b):
            pool.index_copy_(0, idx_a, src)
            pool.index_copy_(0, idx_b, src + 1)
            return pool

        for co_opt in (True, False):
            with self.subTest(co_opt=co_opt), self._lx_planner(co_opt):
                pool, src, idx_a, idx_b = self._default_layout_pool_operands()
                self._assert_compiled_matches_cpu(kernel, pool, src, idx_a, idx_b)

    def test_index_put_3d_scatter_dim1_e2e(self):
        """3-D tensor [B, H, D] scatter on dim 1 (H): y[:, idx, :] = src.
        Tests indirect access on a non-leading dimension, validating stride
        handling for multi-dim indexing."""
        B, H, D = 576, 8, 128
        y = torch.rand(B, H, D, dtype=torch.float16).to("spyre")
        P = 3
        src = torch.rand(B, P, D, dtype=torch.float16).to("spyre")
        idx = torch.randperm(H, dtype=torch.int64)[:P].to("spyre")

        def kernel(y, src, idx):
            y[:, idx, :] = src
            return y

        self._assert_compiled_matches_cpu(kernel, y, src, idx)

    def test_index_put_4d_scatter_dim1_e2e(self):
        """4-D tensor [B, L, H, D] scatter on dim 1 (L): y[:, idx, :, :] = src.
        Tests indirect access on a mid-rank dimension."""
        B, L, H, D = 2, 576, 8, 128
        y = torch.rand(B, L, H, D, dtype=torch.float16).to("spyre")
        P = 4
        src = torch.rand(B, P, H, D, dtype=torch.float16).to("spyre")
        idx = torch.randperm(L, dtype=torch.int64)[:P].to("spyre")

        def kernel(y, src, idx):
            y[:, idx, :, :] = src
            return y

        self._assert_compiled_matches_cpu(kernel, y, src, idx)

    # ===== 5-D scatter on each non-stick dim =====
    # No 5-D coverage existed; these extend the 4-D index_put/index_copy_ cases
    # by one rank. The last dim (64) is one full fp16 stick and is not indexed.
    _SCATTER_5D_SHAPE = (8, 4, 8, 16, 64)
    _SCATTER_5D_P = 3  # rows written along the indexed dim

    def _scatter_5d_operands(self, dim):
        """y[8,4,8,16,64] zeros, src with size P on `dim`, unique int64 idx[P]."""
        shape = self._SCATTER_5D_SHAPE
        P = self._SCATTER_5D_P
        src_shape = list(shape)
        src_shape[dim] = P
        torch.manual_seed(0)  # reproducible failures; rows are unique either way
        y = torch.zeros(shape, dtype=torch.float16).to("spyre")
        src = torch.rand(src_shape, dtype=torch.float16).to("spyre")
        # Unique rows: repeated indices have no defined winner.
        idx = torch.randperm(shape[dim], dtype=torch.int64)[:P].to("spyre")
        return y, src, idx

    def test_index_copy_5d_each_dim_e2e(self):
        """y.index_copy_(dim, idx, src) on a 5-D destination, dim 0..3."""
        for dim in range(4):
            with self.subTest(dim=dim):
                torch._dynamo.reset()
                y, src, idx = self._scatter_5d_operands(dim)

                def kernel(y, src, idx, dim=dim):
                    y.index_copy_(dim, idx, src)  # index_copy needs int64
                    return y

                self._assert_compiled_matches_cpu(kernel, y, src, idx)

    def test_index_put_5d_each_dim_e2e(self):
        """y[:, ..., idx] = src on a 5-D destination, indexing dim 0..3."""
        for dim in range(4):
            with self.subTest(dim=dim):
                torch._dynamo.reset()
                y, src, idx = self._scatter_5d_operands(dim)

                def kernel(y, src, idx, dim=dim):
                    y[(slice(None),) * dim + (idx,)] = src
                    return y

                self._assert_compiled_matches_cpu(kernel, y, src, idx)

    # ===== scatter through a view of the destination =====================
    # The scatter writes through a view, so the shape the index uses and the
    # shape the destination was allocated with are not the same.

    def _view_cache_operands(self, pages, slots, P, dtype=torch.bfloat16):
        """A paged cache addressed through ``view(-1, 8, 128)``, with a
        matching source and P unique slots.
        """
        cache = torch.rand(pages, slots, 8, 128, dtype=dtype).to("spyre")
        src = torch.rand(P, 8, 128, dtype=dtype).to("spyre")
        idx = torch.randperm(pages * slots, dtype=torch.int64)[:P].to("spyre")
        return cache, src, idx

    @staticmethod
    def _put_through_view(c, s, i):
        c.view(-1, 8, 128).index_put_((i,), s)
        return c

    @staticmethod
    def _copy_through_view(c, s, i):
        c.view(-1, 8, 128).index_copy_(0, i, s)
        return c

    def test_index_put_through_view_consecutive_slots_e2e(self):
        """8192 consecutive slots in a 1024-page cache."""
        cache = torch.rand(1024, 16, 8, 128, dtype=torch.bfloat16).to("spyre")
        src = torch.rand(8192, 8, 128, dtype=torch.bfloat16).to("spyre")
        idx = torch.arange(8192, dtype=torch.int64).to("spyre")
        self._assert_compiled_matches_cpu(self._put_through_view, cache, src, idx)

    def test_index_put_through_view_scattered_slots_e2e(self):
        """A few slots scattered across the same cache."""
        cache, src, idx = self._view_cache_operands(1024, 16, P=64)
        self._assert_compiled_matches_cpu(self._put_through_view, cache, src, idx)

    def test_index_put_through_view_page_geometries_e2e(self):
        """Several page counts and page sizes."""
        for pages, slots_per_page in ((4, 16), (16, 4), (4, 32), (64, 16), (512, 16)):
            with self.subTest(pages=pages, slots_per_page=slots_per_page):
                cache, src, idx = self._view_cache_operands(
                    pages, slots_per_page, P=max(1, pages * slots_per_page // 2)
                )
                self._assert_compiled_matches_cpu(
                    self._put_through_view, cache, src, idx
                )

    def test_index_copy_through_view_e2e(self):
        """The index_copy_ form of the same write."""
        cache, src, idx = self._view_cache_operands(8, 16, P=16)
        self._assert_compiled_matches_cpu(self._copy_through_view, cache, src, idx)

    def test_index_put_through_three_level_view_e2e(self):
        """Three leading dims collapsed into the indexed dimension."""
        cache = torch.rand(2, 4, 16, 8, 128, dtype=torch.bfloat16).to("spyre")
        src = torch.rand(32, 8, 128, dtype=torch.bfloat16).to("spyre")
        idx = torch.randperm(2 * 4 * 16, dtype=torch.int64)[:32].to("spyre")
        self._assert_compiled_matches_cpu(self._put_through_view, cache, src, idx)

    def test_index_put_through_view_of_5d_cache_e2e(self):
        """Four leading dims collapsed into the indexed dimension."""
        cache = torch.rand(2, 2, 4, 16, 8, 128, dtype=torch.bfloat16).to("spyre")
        src = torch.rand(32, 8, 128, dtype=torch.bfloat16).to("spyre")
        idx = torch.randperm(2 * 2 * 4 * 16, dtype=torch.int64)[:32].to("spyre")
        self._assert_compiled_matches_cpu(self._put_through_view, cache, src, idx)

    def test_index_put_through_partial_view_e2e(self):
        """A view that collapses only some leading dims, leaving one in place."""
        cache = torch.rand(2, 4, 16, 8, 128, dtype=torch.bfloat16).to("spyre")
        src = torch.rand(4, 16, 8, 128, dtype=torch.bfloat16).to("spyre")
        idx = torch.randperm(8, dtype=torch.int64)[:4].to("spyre")

        def kernel(c, s, i):
            c.view(8, 16, 8, 128).index_put_((i,), s)
            return c

        self._assert_compiled_matches_cpu(kernel, cache, src, idx)

    def test_index_copy_through_view_on_middle_dim_e2e(self):
        """A non-leading indexed dim, which can still be made outermost."""
        idx = torch.randperm(128, dtype=torch.int64)[:4].to("spyre")

        def kept_tail(c, s, i):
            c.view(2, -1, 8, 128).index_copy_(1, i, s)
            return c

        def flat_tail(c, s, i):
            c.view(2, 128, -1).index_copy_(1, i, s)
            return c

        for name, kernel, src_shape in (
            ("trailing dims kept", kept_tail, (2, 4, 8, 128)),
            ("trailing dims flattened", flat_tail, (2, 4, 8 * 128)),
        ):
            with self.subTest(view=name):
                cache = torch.rand(2, 8, 16, 8, 128, dtype=torch.bfloat16).to("spyre")
                src = torch.rand(*src_shape, dtype=torch.bfloat16).to("spyre")
                self._assert_compiled_matches_cpu(kernel, cache, src, idx)

    # -- a view that keeps the indexed dim and flattens the rest -----------
    def _flat_view_operands(self, N=8192, P=64, dtype=torch.bfloat16):
        x = torch.rand(N, 8, 128, dtype=dtype).to("spyre")
        values = torch.rand(P, 8 * 128, dtype=dtype).to("spyre")
        return x, values, torch.arange(P, dtype=torch.int64).to("spyre")

    def test_scatter_through_flat_view_e2e(self):
        """Both scatter ops on x.view(N, H*D), mutating the view itself."""

        def put(x, v, i):
            x.view(x.shape[0], 8 * 128).index_put_((i,), v, accumulate=False)
            return x

        def copy(x, v, i):
            x.view(x.shape[0], 8 * 128).index_copy_(0, i, v)
            return x

        for name, kernel in (("index_put_", put), ("index_copy_", copy)):
            with self.subTest(op=name):
                self._assert_compiled_matches_cpu(kernel, *self._flat_view_operands())

    def test_scatter_through_flat_view_clone_e2e(self):
        """Controls -- .clone() breaks the alias, so no view is written through."""

        def put(x, v, i):
            x2 = x.view(x.shape[0], 8 * 128).clone()
            x2.index_put_((i,), v, accumulate=False)
            return x2

        def copy(x, v, i):
            x2 = x.view(x.shape[0], 8 * 128).clone()
            x2.index_copy_(0, i, v)
            return x2

        for name, kernel in (("index_put_", put), ("index_copy_", copy)):
            with self.subTest(op=name):
                self._assert_compiled_matches_cpu(kernel, *self._flat_view_operands())

    def test_index_copy_through_small_flat_view_fp16_e2e(self):
        """The same pattern at 8 rows, in fp16."""

        def kernel(x, v, i):
            x.view(x.shape[0], 8 * 128).index_copy_(0, i, v)
            return x

        self._assert_compiled_matches_cpu(
            kernel, *self._flat_view_operands(N=8, P=4, dtype=torch.float16)
        )

    @expects_raise
    def test_scatter_1d_fp32_below_one_stick_unsupported(self):
        """out.scatter_(0, index, src) on a 1-D fp32 tensor of 5 elements.

        The indexed coordinate is the stick, so the destination is re-tiled to
        one entry per stick (copy-in, scatter, copy-back). The re-tile needs the
        scattered dim's size, recovered from the output_indexer's
        indirect_indexing() call. Restickify planning leaves the scatter row
        for this later re-tile, so it does not reject the original stick layout.

        The copy-back is a restickify written into a mutation target, which
        insert_restickify_padding cannot pad, so the compile is rejected there.
        """
        x = torch.zeros(5, dtype=torch.float32).to("spyre")
        index = torch.tensor([1, 3], dtype=torch.int64).to("spyre")
        src = torch.tensor([100.0, 200.0], dtype=torch.float32).to("spyre")

        def kernel(d, i, s):
            out = d.clone()
            out.scatter_(0, i, s)
            return out

        # TODO(#6730): the copy-back restickify cannot be padded in place. Once
        # insert_restickify_padding restickifies into a fresh stick-multiple
        # buffer and copies it into the target, turn this into a positive test
        # that compares with the CPU result via _assert_compiled_matches_cpu.
        with pytest.raises(
            InductorError,
            match="restickify written into a slice of another buffer",
        ):
            torch.compile(kernel, dynamic=False)(x, index, src)

    def test_scatter_through_bias_view_e2e(self):
        """A 4-D fp32 attention bias viewed as [B, S*S].

        Uses a tensor source because an indirect store of a scalar constant is
        unsupported.
        """
        B, S = 4, 64
        idx = torch.tensor([0, 2], dtype=torch.int64).to("spyre")
        values = torch.rand(2, S * S, dtype=torch.float32).to("spyre")

        def put(b, i, v):
            b.view(b.shape[0], -1).index_put_((i,), v)
            return b

        def copy(b, i, v):
            b.view(b.shape[0], -1).index_copy_(0, i, v)
            return b

        for name, kernel in (("index_put_", put), ("index_copy_", copy)):
            with self.subTest(op=name):
                bias = torch.rand(B, 1, S, S, dtype=torch.float32).to("spyre")
                self._assert_compiled_matches_cpu(kernel, bias, idx, values)

    # -- other shapes, dtypes and index patterns ---------------------------
    def test_index_put_through_view_fp32_e2e(self):
        """fp32, where a stick holds 32 elements rather than 64."""
        cache, src, idx = self._view_cache_operands(8, 16, P=16, dtype=torch.float32)
        self._assert_compiled_matches_cpu(self._put_through_view, cache, src, idx)

    def test_index_put_through_view_feature_widths_e2e(self):
        """Trailing widths of one, three and four sticks."""
        for head_dim in (64, 192, 256):
            with self.subTest(head_dim=head_dim):
                cache = torch.rand(8, 16, 8, head_dim, dtype=torch.bfloat16).to("spyre")
                src = torch.rand(16, 8, head_dim, dtype=torch.bfloat16).to("spyre")
                idx = torch.randperm(128, dtype=torch.int64)[:16].to("spyre")

                def kernel(c, s, i, hd=head_dim):
                    c.view(-1, 8, hd).index_put_((i,), s)
                    return c

                self._assert_compiled_matches_cpu(kernel, cache, src, idx)

    def test_index_put_through_view_single_head_e2e(self):
        """A middle dimension of size 1."""
        cache = torch.rand(8, 16, 1, 128, dtype=torch.bfloat16).to("spyre")
        src = torch.rand(16, 1, 128, dtype=torch.bfloat16).to("spyre")
        idx = torch.randperm(128, dtype=torch.int64)[:16].to("spyre")

        def kernel(c, s, i):
            c.view(-1, 1, 128).index_put_((i,), s)
            return c

        self._assert_compiled_matches_cpu(kernel, cache, src, idx)

    def test_index_put_through_view_int32_index_e2e(self):
        """An int32 index, which skips the int64 downcast."""
        cache = torch.rand(8, 16, 8, 128, dtype=torch.bfloat16).to("spyre")
        src = torch.rand(16, 8, 128, dtype=torch.bfloat16).to("spyre")
        idx = torch.randperm(128)[:16].to(torch.int32).to("spyre")
        self._assert_compiled_matches_cpu(self._put_through_view, cache, src, idx)

    def test_index_put_through_view_narrow_slot_sets_e2e(self):
        """A single slot, and the last slot.

        Duplicates are excluded: index_put_ with accumulate=False is
        nondeterministic when the index repeats.
        """
        rows = 8 * 16
        for name, slot_list in (("one slot", [77]), ("last slot", [rows - 1])):
            with self.subTest(slots=name):
                cache = torch.rand(8, 16, 8, 128, dtype=torch.bfloat16).to("spyre")
                src = torch.rand(len(slot_list), 8, 128, dtype=torch.bfloat16).to(
                    "spyre"
                )
                idx = torch.tensor(slot_list, dtype=torch.int64).to("spyre")
                self._assert_compiled_matches_cpu(
                    self._put_through_view, cache, src, idx
                )

    # ===== index_add: gather + add + overwrite-scatter decomposition =====
    # aten.index_add lowers (spyre_index_add in decompositions.py) to
    # index_select (indirect gather) + add + index_put (indirect overwrite
    # store). The final store is an indirect OUTPUT, so each scenario still
    # classifies as SCATTER_OP_SPEC (_label_for checks indirect-output first).

    def _index_add_operands(
        self,
        M=128,
        N=256,
        P=3,
        *,
        data_dtype=torch.float16,
        idx_dtype=torch.int32,
        nonzero_dest=False,
        idx=None,
    ):
        """Operands for index_add scenarios: out[M,N], src[P,N], 1-D idx[P].

        Parameters
        ----------
        M, N, P:
            Destination rows, feature width, and number of updated rows.
        data_dtype:
            Element dtype for out and src (float16 or float32).
        idx_dtype:
            Dtype for the index tensor (int32 or int64).
        nonzero_dest:
            When True, out is filled with random values instead of zeros.
            Use this to pin that the gather step reads the existing dest
            values (gathered + src, not just src).
        idx:
            Explicit CPU index tensor of length P.  When None the helper
            generates torch.arange(P), producing the consecutive unique
            indices used by the majority of scenarios.  Pass an explicit
            tensor for boundary rows, strided, or random-permutation indices.
        """
        out_data = (
            torch.rand(M, N, dtype=data_dtype)
            if nonzero_dest
            else torch.zeros(M, N, dtype=data_dtype)
        )
        out = out_data.to("spyre")
        src = torch.rand(P, N, dtype=data_dtype).to("spyre")
        if idx is None:
            idx = torch.arange(P, dtype=idx_dtype).to("spyre")
        else:
            idx = idx.to(idx_dtype).to("spyre")
        self.name_dims(out, {"M": M, "N": N})
        self.name_dims(src, {"P": P, "N": N})
        self.name_dims(idx, {"P": P})
        return out, src, idx

    # NOTE: index_add lowers to gather (index_select) + add + overwrite-scatter
    # (index_put), so the bundle is BOTH a gather and a scatter. It still
    # classifies as SCATTER_OP_SPEC (terminal indirect-output store), but
    # assert_indirect_sdsc_fields' scatter-only invariant ("every indirect value
    # tensor is the output") does not hold -- the gather's value tensor is an
    # input. Hence sdsc=False on these (classification + e2e still run).

    def test_index_add(self):
        """out.index_add_(0, idx, src) -- canonical row scatter-add."""
        out, src, idx = self._index_add_operands()

        def kernel(out, src, idx):
            return out.index_add_(0, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_narrow_feature(self):
        """Small feature dim (N=4), far below one stick."""
        out, src, idx = self._index_add_operands(N=4)

        def kernel(out, src, idx):
            return out.index_add_(0, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_single_index(self):
        """P == 1: a single-row update (decode-step shape)."""
        out, src, idx = self._index_add_operands(P=1)

        def kernel(out, src, idx):
            return out.index_add_(0, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_many_updates(self):
        """More update rows (P=32) into a 128-row destination."""
        out, src, idx = self._index_add_operands(M=128, P=32)

        def kernel(out, src, idx):
            return out.index_add_(0, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_int64_index(self):
        """int64 index (downcast to int32 on device)."""
        out, src, idx = self._index_add_operands(idx_dtype=torch.int64)

        def kernel(out, src, idx):
            return out.index_add_(0, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_alpha(self):
        """torch.index_add with a non-unit alpha scaling factor (0.5, 1.0, 2.0)."""
        for alpha in (0.5, 1.0, 2.0):
            out, src, idx = self._index_add_operands(
                M=8,
                N=4,
                P=3,
                data_dtype=torch.float32,
                idx_dtype=torch.int64,
                idx=torch.tensor([1, 3, 6]),
            )

            def kernel(out, src, idx, _alpha=alpha):
                return torch.index_add(out, 0, idx, src, alpha=_alpha)

            self._assert_compiled_matches_cpu(kernel, out, src, idx)

    def test_index_add_3d(self):
        """3-D destination [M, A, B], scatter-add along dim 0."""
        M, A, B, P = 128, 8, 64, 3
        out = torch.zeros(M, A, B, dtype=torch.float16).to("spyre")
        src = torch.rand(P, A, B, dtype=torch.float16).to("spyre")
        idx = torch.arange(P, dtype=torch.int32).to("spyre")
        self.name_dims(out, {"M": M, "A": A, "B": B})
        self.name_dims(src, {"P": P, "A": A, "B": B})
        self.name_dims(idx, {"P": P})

        def kernel(out, src, idx):
            return out.index_add_(0, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_moe_shape(self):
        """MoE shape [64,2816], P=3."""
        out, src, idx = self._index_add_operands(
            M=64,
            N=2816,
            P=3,
            nonzero_dest=True,
        )

        def kernel(out, src, idx):
            return out.index_add_(0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_tiny_zeros(self):
        """Sanity: [8,4] dest (zeros), 3 unique indices, functional API."""
        out, src, idx = self._index_add_operands(
            M=8,
            N=4,
            P=3,
            idx=torch.tensor([0, 2, 5], dtype=torch.int32),
        )

        def kernel(out, src, idx):
            return torch.index_add(out, 0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_nonzero_dest(self):
        """Gather correctness: [8,4] non-zero dest -- gathered values must be
        added to src, not src written directly."""
        out, src, idx = self._index_add_operands(
            M=8,
            N=4,
            P=3,
            nonzero_dest=True,
            idx=torch.tensor([1, 4, 7], dtype=torch.int32),
        )

        def kernel(out, src, idx):
            return torch.index_add(out, 0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_moe_inplace(self):
        """MoE full-coverage inplace: [64,2816] dest, all 64 rows updated via
        index_add_().  The original user-reported failing shape."""
        out, src, idx = self._index_add_operands(M=64, N=2816, P=64)

        def kernel(out, src, idx):
            out = out.clone()
            out.index_add_(0, idx, src)
            return out

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_moe_functional(self):
        """MoE full-coverage functional: same [64,2816] shape via
        torch.index_add (out-of-place)."""
        out, src, idx = self._index_add_operands(M=64, N=2816, P=64)

        def kernel(out, src, idx):
            return torch.index_add(out, 0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_partial_update(self):
        """Partial update: [128,256] dest, only 3 rows (first, middle, last).
        Non-indexed rows must be unchanged."""
        out, src, idx = self._index_add_operands(
            M=128,
            N=256,
            P=3,
            nonzero_dest=True,
            idx=torch.tensor([0, 63, 127], dtype=torch.int32),
        )

        def kernel(out, src, idx):
            return torch.index_add(out, 0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_dense_update(self):
        """Dense update: [64,256] dest, every other row updated (32 of 64)."""
        out, src, idx = self._index_add_operands(
            M=64,
            N=256,
            P=32,
            nonzero_dest=True,
            idx=torch.arange(0, 64, 2, dtype=torch.int32),  # 0,2,...,62
        )

        def kernel(out, src, idx):
            return torch.index_add(out, 0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_large_p(self):
        """Large P: [32,512] dest, 24 of 32 rows updated (randomly chosen)."""
        _idx = (
            torch.randperm(32, generator=torch.Generator().manual_seed(0))[:24]
            .sort()
            .values
        )
        out, src, idx = self._index_add_operands(
            M=32,
            N=512,
            P=24,
            nonzero_dest=True,
            idx=_idx,
        )

        def kernel(out, src, idx):
            return torch.index_add(out, 0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_ragged_n(self):
        """Non-aligned N: [64,63] dest -- N is not a multiple of stick size (64)."""
        out, src, idx = self._index_add_operands(M=64, N=63, P=8)

        def kernel(out, src, idx):
            return torch.index_add(out, 0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    def test_index_add_fp32(self):
        """fp32 dtype: [16,128] dest, 5 unique indices."""
        out, src, idx = self._index_add_operands(
            M=16,
            N=128,
            P=5,
            data_dtype=torch.float32,
            idx=torch.tensor([1, 3, 7, 10, 14], dtype=torch.int32),
        )

        def kernel(out, src, idx):
            return torch.index_add(out, 0, idx, src)

        self._stage_and_e2e(
            kernel,
            out,
            src,
            idx,
            expect=SCATTER_OP_SPEC,
            sdsc=False,
        )

    # --- index_add along a dim other than 0 -------------------------------
    # Every scenario above uses dim 0, the one dim whose index list needs no
    # leading entry for the dims it skips.

    def _index_add_3d_operands(self, dim, *, M=8, A=4, B=64, P=3, dtype=torch.float16):
        """Operands for a 3-D index_add along `dim`: out[M,A,B], src with P on `dim`.

        Sizes are distinct so each named dim keeps one size across the pair.
        """
        names, shape = ["M", "A", "B"], [M, A, B]
        src_names, src_shape = list(names), list(shape)
        src_names[dim % 3], src_shape[dim % 3] = "P", P
        out = torch.rand(*shape, dtype=dtype).to("spyre")
        src = torch.rand(*src_shape, dtype=dtype).to("spyre")
        idx = torch.arange(P, dtype=torch.int32).to("spyre")
        self.name_dims(out, dict(zip(names, shape)))
        self.name_dims(src, dict(zip(src_names, src_shape)))
        self.name_dims(idx, {"P": P})
        return out, src, idx

    def test_index_add_3d_middle_dim(self):
        """3-D destination, scatter-add along the middle dim."""
        out, src, idx = self._index_add_3d_operands(1)

        def kernel(out, src, idx):
            return out.index_add_(1, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_3d_negative_middle_dim(self):
        """The same scatter, named with a negative dim."""
        out, src, idx = self._index_add_3d_operands(-2)

        def kernel(out, src, idx):
            return out.index_add_(-2, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_negative_dim_matches_positive(self):
        """dim=-2 and dim=1 name the same dim, so the results must be identical."""
        out, src, idx = self._index_add_3d_operands(1)

        def positive(out, src, idx):
            return torch.index_add(out, 1, idx, src)

        def negative(out, src, idx):
            return torch.index_add(out, -2, idx, src)

        got_pos = torch.compile(positive, dynamic=False)(out, src, idx)
        got_neg = torch.compile(negative, dynamic=False)(out, src, idx)
        torch.testing.assert_close(got_pos.cpu(), got_neg.cpu(), atol=0, rtol=0)

    def test_index_add_fp32_middle_dim(self):
        """fp32 along the middle dim, where the comparison is exact."""
        out, src, idx = self._index_add_3d_operands(1, dtype=torch.float32)

        def kernel(out, src, idx):
            return torch.index_add(out, 1, idx, src)

        self._assert_compiled_matches_cpu(kernel, out, src, idx)

    def test_index_add_alpha_middle_dim(self):
        """A negative alpha along the middle dim."""
        out, src, idx = self._index_add_3d_operands(1, dtype=torch.float32)

        def kernel(out, src, idx):
            return torch.index_add(out, 1, idx, src, alpha=-1.0)

        self._assert_compiled_matches_cpu(kernel, out, src, idx)

    def test_index_reduce_mean_middle_dim(self):
        """index_reduce_(mean) along the middle dim.

        Upstream expands index_reduce into index_add, so it shares this
        decomposition and its dim handling.
        """
        out, src, idx = self._index_add_3d_operands(1, dtype=torch.float32)

        def kernel(out, src, idx):
            out = out.clone()
            out.index_reduce_(1, idx, src, reduce="mean", include_self=True)
            return out

        self._assert_compiled_matches_cpu(kernel, out, src, idx)

    def test_index_add_bf16_middle_dim(self):
        """bfloat16 along the middle dim."""
        out, src, idx = self._index_add_3d_operands(1, dtype=torch.bfloat16)

        def kernel(out, src, idx):
            return out.index_add_(1, idx, src)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_add_4d_middle_dims(self):
        """A 4-D destination, scattered along each middle dim in turn."""
        for dim in (1, 2):
            with self.subTest(dim=dim):
                src_shape = [8, 4, 6, 64]
                src_shape[dim] = 3
                out = torch.rand(8, 4, 6, 64, dtype=torch.float32).to("spyre")
                src = torch.rand(*src_shape, dtype=torch.float32).to("spyre")
                idx = torch.arange(3, dtype=torch.int32).to("spyre")

                def kernel(out, src, idx, _dim=dim):
                    return torch.index_add(out, _dim, idx, src)

                self._assert_compiled_matches_cpu(kernel, out, src, idx)

    def test_index_reduce_mean_negative_dim(self):
        """index_reduce_(mean) named with a negative dim."""
        out, src, idx = self._index_add_3d_operands(-2, dtype=torch.float32)

        def kernel(out, src, idx):
            out = out.clone()
            out.index_reduce_(-2, idx, src, reduce="mean", include_self=True)
            return out

        self._assert_compiled_matches_cpu(kernel, out, src, idx)

    @_STICK_DIM_SCATTER
    def test_index_add_bf16_last_dim(self):
        """bfloat16 with a negative alpha along the last dim.

        The shape and dtype first reported against this decomposition.
        """
        out = torch.randn(2, 8, 8, dtype=torch.bfloat16).to("spyre")
        src = torch.randn(2, 8, 4, dtype=torch.bfloat16).to("spyre")
        idx = torch.arange(4, dtype=torch.int32).to("spyre")

        def kernel(out, src, idx):
            return torch.index_add(out, -1, idx, src, alpha=-1.0)

        self._assert_compiled_matches_cpu(kernel, out, src, idx)

    @_STICK_DIM_SCATTER
    def test_index_add_2d_last_dim(self):
        """2-D destination, scatter-add along the last dim."""
        M, N, P = 4, 8, 3
        out = torch.zeros(M, N, dtype=torch.float16).to("spyre")
        src = torch.rand(M, P, dtype=torch.float16).to("spyre")
        idx = torch.arange(P, dtype=torch.int32).to("spyre")
        self.name_dims(out, {"M": M, "N": N})
        self.name_dims(src, {"M": M, "P": P})
        self.name_dims(idx, {"P": P})

        def kernel(out, src, idx):
            return out.index_add_(1, idx, src)

        self._assert_compiled_matches_cpu(kernel, out, src, idx)

    @_STICK_DIM_SCATTER
    def test_index_add_3d_last_dim(self):
        """3-D destination, scatter-add along the last dim."""
        out, src, idx = self._index_add_3d_operands(2)

        def kernel(out, src, idx):
            return out.index_add_(2, idx, src)

        self._assert_compiled_matches_cpu(kernel, out, src, idx)

    @_STICK_DIM_SCATTER
    def test_index_add_3d_negative_last_dim(self):
        """The same scatter, named with a negative dim."""
        out, src, idx = self._index_add_3d_operands(-1)

        def kernel(out, src, idx):
            return out.index_add_(-1, idx, src)

        self._assert_compiled_matches_cpu(kernel, out, src, idx)

    def test_scatter_reduce(self):
        """out.scatter_reduce_(0, index, src, "sum")"""
        out, src, index = self._full_index_store(dtype=torch.int64)

        def kernel(out, src, index):
            return out.scatter_reduce_(0, index, src, "sum")

        # torch.scatter on dim 0 does not compile: the backend scheduler rejects
        # the bundle (#4409). Drop the pin once that is fixed.
        self._stage_and_e2e(
            kernel,
            out,
            src,
            index,
            expect=SCATTER_OP_SPEC,
            expect_backend_error=_INDEX_STICK_DIM_ERROR,
        )

    def test_index_put_accumulate(self):
        """out.index_put_((idx,), src, accumulate=True) -- out[idx] += src."""
        out, src, idx = self._row_store()

        def kernel(out, src, idx):
            return out.index_put_((idx,), src, accumulate=True)

        self._stage_and_e2e(kernel, out, src, idx, expect=SCATTER_OP_SPEC)

    def _row_scatter_add_bf16_operands(self, M=128, N=64, P=4):
        """2-D row scatter in bf16: dst[M,N] zeros, src[P,N], 1-D int32 idx[P].

        Indexed along dim 0, contiguous along dim 1 (the stick dim; N=64 is one
        full 16-bit stick). idx is arange(P), so rows are unique and the result
        does not depend on accumulation order.
        """
        dst = torch.zeros(M, N, dtype=torch.bfloat16).to("spyre")
        src = torch.randn(P, N, dtype=torch.bfloat16).to("spyre")
        idx = torch.arange(P, dtype=torch.int32).to("spyre")
        self.name_dims(dst, {"M": M, "N": N})
        self.name_dims(src, {"P": P, "N": N})
        self.name_dims(idx, {"P": P})
        return dst, src, idx

    def test_index_add_2d_row_bf16(self):
        """torch.index_add(dst, 0, idx, src) on a 2-D bf16 [128, 64] destination."""
        dst, src, idx = self._row_scatter_add_bf16_operands()

        def kernel(dst, src, idx):
            return torch.index_add(dst, 0, idx, src)

        # sdsc=False: spyre_index_add (decompositions.py) lowers index_add to
        # index_select (gather) + add + index_put (overwrite scatter), so the
        # bundle holds both a gather and a scatter. It still classifies as
        # SCATTER_OP_SPEC (terminal indirect store), but assert_indirect_sdsc_fields
        # (kind="scatter") requires every indirect value tensor to be the output;
        # the gather's value tensor is an input, so the check would fail on a
        # correct bundle. Only that field check is skipped: the classification and
        # the on-device result vs. CPU are still asserted (see NOTE above).
        self._stage_and_e2e(kernel, dst, src, idx, expect=SCATTER_OP_SPEC, sdsc=False)

    def test_index_put_accumulate_2d_row_bf16(self):
        """dst.index_put_((idx,), src, accumulate=True) on a 2-D bf16 [128, 64]
        destination."""
        dst, src, idx = self._row_scatter_add_bf16_operands()

        def kernel(dst, src, idx):
            return dst.index_put_((idx,), src, accumulate=True)

        # sdsc stays True (default): index_put_ is not decomposed into a gather
        # first, so the bundle is a pure scatter and the scatter-only SDSC check
        # applies (same as the fp16 test_index_put_accumulate above). It guards
        # the bf16 indirect-access encoding: index/value cross-links, HBM-only
        # int32 index tensor, and the value tensor being the output.
        self._stage_and_e2e(kernel, dst, src, idx, expect=SCATTER_OP_SPEC)

    def test_scatter_add_functional(self):
        """torch.scatter_add(out, 0, index, src) -- functional accumulating scatter."""
        out, src, index = self._full_index_store()

        def kernel(out, src, index):
            return torch.scatter_add(out, 0, index, src)

        # torch.scatter on dim 0 does not compile: the backend scheduler rejects
        # the bundle (#4409). Drop the pin once that is fixed.
        self._stage_and_e2e(
            kernel,
            out,
            src,
            index,
            expect=SCATTER_OP_SPEC,
            expect_backend_error=_INDEX_STICK_DIM_ERROR,
        )

    # ------------- Not Detected As Indirect Access Scatter -------------
    # These modes lower to a mutating fallback rather than an indirect
    # store, so the backend rejects the form before any op spec.
    # TODO(issue#4361): stage and run them once they lower on device.
    def test_scatter_reduce_amax(self):
        """out.scatter_reduce_(0, index, src, "amax")"""
        out, src, index = self._full_index_store(dtype=torch.int64)

        def kernel(out, src, index):
            return out.scatter_reduce_(0, index, src, "amax")

        result = self.check(kernel, out, src, index, expect=CRASHED)
        self.assertIn("has no Spyre kernel", str(result.exc))

    def test_scatter_reduce_amin(self):
        """out.scatter_reduce_(0, index, src, "amin")"""
        out, src, index = self._full_index_store(dtype=torch.int64)

        def kernel(out, src, index):
            return out.scatter_reduce_(0, index, src, "amin")

        result = self.check(kernel, out, src, index, expect=CRASHED)
        self.assertIn("has no Spyre kernel", str(result.exc))

    def test_scatter_reduce_prod(self):
        """out.scatter_reduce_(0, index, src, "prod")"""
        out, src, index = self._full_index_store(dtype=torch.int64)

        def kernel(out, src, index):
            return out.scatter_reduce_(0, index, src, "prod")

        result = self.check(kernel, out, src, index, expect=CRASHED)
        self.assertIn("has no Spyre kernel", str(result.exc))

    # -- Known crashes (separate from the indirect-store path) -------------
    def test_index_fill_crashes(self):
        """out.index_fill_(0, idx, 0.0) -- scalar fill -> rank-0 Constant codegen."""
        # Main 6e92c9ec and lift 89c7c210 both reject the scalar Constant
        # before producing an OpSpec. The lift also rejects this unsupported
        # scatter's missing index bound during preflight; this is not a
        # successful-finalization case and must not hide any other fallback.
        out = torch.rand(128, 256, dtype=torch.float16).to("spyre")
        idx = torch.randint(0, 128, (3,), dtype=torch.int32).to("spyre")
        self.name_dims(out, {"M": 128, "N": 256})
        self.name_dims(idx, {"P": 3})

        def kernel(out, idx):
            return out.index_fill_(0, idx, 0.0)

        result = self.check(kernel, out, idx, expect=CRASHED)
        self.assertIn("store value of unexpected type", str(result.exc))
        self.assertIn("Constant", str(result.exc))

    def test_masked_scatter_element_mask_unsupported(self):
        """Element-level mask (stride(-1) != 0): the decomposition rejects it.

        A full [M, N] per-element mask is not broadcast along the last dim, so
        spyre_masked_scatter raises Unsupported -- an element scatter would index
        into a packed 1-D source, and a lane within a stick is not addressable on
        Spyre. The raise propagates out of torch.compile before any op spec is
        produced (CRASHED in this harness); there is no bundle to run e2e.
        """
        M, N = 64, 64
        out = torch.zeros(M, N, dtype=torch.float16).to("spyre")
        mask = torch.randint(0, 2, (M, N), dtype=torch.bool).to("spyre")
        src = torch.rand(M, N, dtype=torch.float16).to("spyre")
        self.name_dims(out, {"M": M, "N": N})

        def kernel(out, mask, src):
            return torch.masked_scatter(out, mask, src)

        self.check(kernel, out, mask, src, expect=CRASHED)

    # -- Supported masked_scatter: row-broadcast mask lowers to a gather -------
    def test_masked_scatter_row_broadcast(self):
        """torch.masked_scatter with a mask broadcast along the last dim.

        A row-broadcast mask (stride(-1) == 0 -- e.g. an attention mask [B, S]
        expanded to [B, S, C]) selects whole rows, so spyre_masked_scatter lowers
        it to a stick gather source_2d[row_idx] plus a where. That is an indirect
        *read*, hence a GATHER_OP_SPEC (not an indirect-output scatter).
        """
        ROWS, COLS, SRC_ROWS, N_TRUE = 855, 5120, 266, 266
        inp = torch.rand(1, ROWS, COLS, dtype=torch.float16).to("spyre")
        src = torch.rand(SRC_ROWS, COLS, dtype=torch.float16).to("spyre")
        # Row-broadcast mask: [1, ROWS] expanded to [1, ROWS, COLS] (stride(-1)==0).
        mask_1d = torch.zeros(1, ROWS, dtype=torch.bool)
        mask_1d[0, torch.randperm(ROWS)[:N_TRUE]] = True
        mask = mask_1d.unsqueeze(-1).to("spyre").expand(1, ROWS, COLS)
        self.name_dims(inp, {"B": 1, "ROWS": ROWS, "COLS": COLS})
        self.name_dims(src, {"SRC_ROWS": SRC_ROWS, "COLS": COLS})

        def kernel(inp, mask, src):
            return torch.masked_scatter(inp, mask, src)

        self._stage_and_e2e(kernel, inp, mask, src, expect=GATHER_OP_SPEC)

    def test_masked_scatter_unexpanded_row_broadcast(self):
        """torch.masked_scatter with a row mask left in its UN-EXPANDED form:
        a literal size-1 last dim [B, S, 1] (stride(-1) == 1), not broadcast up
        to [B, S, C]. This is what real models hand us (e.g. Mistral-Small-3.2's
        `inputs_embeds.masked_scatter(special_image_mask, image_features)` with
        mask [1, 855, 1] into self [1, 855, 5120]).

        It is the same whole-row selection as the expanded form -- mask[..., 0]
        collapses either spelling to one bool per row -- so it must also lower to
        a gather.
        """
        ROWS, COLS, SRC_ROWS, N_TRUE = 855, 5120, 266, 266
        inp = torch.rand(1, ROWS, COLS, dtype=torch.float16).to("spyre")
        src = torch.rand(SRC_ROWS, COLS, dtype=torch.float16).to("spyre")
        # Un-expanded: [1, ROWS, 1], NOT .expand()-ed to [1, ROWS, COLS].
        mask_1d = torch.zeros(1, ROWS, dtype=torch.bool)
        mask_1d[0, torch.randperm(ROWS)[:N_TRUE]] = True
        mask = mask_1d.unsqueeze(-1).to("spyre")  # shape [1, ROWS, 1]
        self.assertEqual(tuple(mask.shape), (1, ROWS, 1))
        self.name_dims(inp, {"B": 1, "ROWS": ROWS, "COLS": COLS})
        self.name_dims(src, {"SRC_ROWS": SRC_ROWS, "COLS": COLS})

        def kernel(inp, mask, src):
            return torch.masked_scatter(inp, mask, src)

        self._stage_and_e2e(kernel, inp, mask, src, expect=GATHER_OP_SPEC)

    def _row_broadcast_operands(self, shape, src_rows, n_true):
        """Supported masked_scatter operands: `self` of `shape`, a mask broadcast
        along the last dim (stride(-1) == 0) with `n_true` selected rows, and a
        2-D `src[src_rows, shape[-1]]`. Returns (inp, mask, src) on "spyre"."""
        *lead, cols = shape
        rows = 1
        for d in lead:
            rows *= d
        inp = torch.rand(*shape, dtype=torch.float16).to("spyre")
        src = torch.rand(src_rows, cols, dtype=torch.float16).to("spyre")
        flat = torch.zeros(rows, dtype=torch.bool)
        flat[torch.randperm(rows)[:n_true]] = True
        mask = flat.reshape(*lead, 1).to("spyre").expand(*shape)
        # Share the column dim name "C" across self and src (house convention:
        # the two operands' common last dim is one named dim, cf. _row_store).
        lead_names = [f"L{i}" for i in range(len(lead))]
        self.name_dims(inp, dict(zip(lead_names + ["C"], list(lead) + [cols])))
        self.name_dims(src, {"SRC": src_rows, "C": cols})
        return inp, mask, src

    def test_masked_scatter_2d_row_broadcast(self):
        """2-D self [M, N] with a row-broadcast mask -- the smallest supported
        shape. Capture-only: assert it reaches a gather op spec (and a valid
        indirect-access SDSC bundle), no device run needed."""
        inp, mask, src = self._row_broadcast_operands(
            (128, 256), src_rows=40, n_true=40
        )

        def kernel(inp, mask, src):
            return torch.masked_scatter(inp, mask, src)

        self.check(kernel, inp, mask, src, expect=GATHER_OP_SPEC)

    def test_masked_scatter_batched_row_broadcast(self):
        """Batched self [B, S, C] (rows = B*S) with a row-broadcast mask. Pins
        that a leading batch dim still collapses to whole-row selection and
        reaches a gather op spec."""
        inp, mask, src = self._row_broadcast_operands(
            (2, 64, 128), src_rows=40, n_true=40
        )

        def kernel(inp, mask, src):
            return torch.masked_scatter(inp, mask, src)

        self.check(kernel, inp, mask, src, expect=GATHER_OP_SPEC)

    def test_masked_scatter_all_rows_selected(self):
        """All-True mask: every row is selected, so src must supply exactly `rows`
        rows and the result is `src` row-for-row. Exercises the max-selection
        boundary end-to-end."""
        M, N = 8, 128
        inp = torch.rand(M, N, dtype=torch.float16).to("spyre")
        src = torch.rand(M, N, dtype=torch.float16).to("spyre")
        mask = torch.ones(M, 1, dtype=torch.bool).to("spyre").expand(M, N)
        self.name_dims(inp, {"M": M, "N": N})
        self.name_dims(src, {"M": M, "N": N})

        def kernel(inp, mask, src):
            return torch.masked_scatter(inp, mask, src)

        self._stage_and_e2e(kernel, inp, mask, src, expect=GATHER_OP_SPEC)

    def test_masked_scatter_no_rows_selected(self):
        """All-False mask: nothing is selected, so the result must equal `self`
        unchanged. The gather still lowers (the mask is a runtime input, not a
        compile-time constant), so this stays a GATHER_OP_SPEC."""
        M, N = 8, 128
        inp = torch.rand(M, N, dtype=torch.float16).to("spyre")
        src = torch.rand(4, N, dtype=torch.float16).to("spyre")
        mask = torch.zeros(M, 1, dtype=torch.bool).to("spyre").expand(M, N)
        self.name_dims(inp, {"M": M, "N": N})
        self.name_dims(src, {"SRC": 4, "N": N})

        def kernel(inp, mask, src):
            return torch.masked_scatter(inp, mask, src)

        self._stage_and_e2e(kernel, inp, mask, src, expect=GATHER_OP_SPEC)

    def test_masked_scatter_degenerate_last_dim_unsupported(self):
        """Degenerate last dim (cols == 1): a single-column row is not a real
        shared row for the block-per-row equivalence, so the decomposition
        rejects it with Unsupported (CRASHED here)."""
        M = 128
        inp = torch.rand(M, 1, dtype=torch.float16).to("spyre")
        src = torch.rand(4, 1, dtype=torch.float16).to("spyre")
        mask = torch.zeros(M, 1, dtype=torch.bool)
        mask[torch.randperm(M)[:4]] = True
        mask = mask.to("spyre")
        self.name_dims(inp, {"M": M, "ONE": 1})

        def kernel(inp, mask, src):
            return torch.masked_scatter(inp, mask, src)

        self.check(kernel, inp, mask, src, expect=CRASHED)

    # -- masked_scatter in eager mode ------------------------------------------
    def test_masked_scatter_eager_row_mask(self):
        """Eager masked_scatter with an un-expanded [rows, 1] row mask.

        The form real models pass, e.g. Mistral's
        inputs_embeds.masked_scatter(image_mask, image_features).
        """
        for rows in (5, 6, 7, 8, 9, 31):
            with self.subTest(rows=rows):
                g = torch.Generator().manual_seed(rows)
                mask = torch.rand(rows, 1, generator=g) > 0.5
                x = torch.randn(rows, 64, dtype=torch.float16, generator=g)
                src = torch.randn(rows, 64, dtype=torch.float16, generator=g)
                expected = x.masked_scatter(mask, src)
                out = x.to("spyre").masked_scatter(mask.to("spyre"), src.to("spyre"))
                # fp16 values round-trip with 1-ulp error on device, so not exact.
                torch.testing.assert_close(out.cpu(), expected)

    def test_masked_scatter_eager_inplace_row_mask(self):
        """Eager masked_scatter_ writes into ``self`` and returns it.

        masked_scatter_ had no Spyre kernel and failed at ATen lookup (#4437).
        """
        rows = 7
        g = torch.Generator().manual_seed(0)
        mask = torch.rand(rows, 1, generator=g) > 0.5
        x = torch.randn(rows, 64, dtype=torch.float16, generator=g)
        src = torch.randn(rows, 64, dtype=torch.float16, generator=g)
        expected = x.clone().masked_scatter_(mask, src)
        x_spyre = x.to("spyre")
        out = x_spyre.masked_scatter_(mask.to("spyre"), src.to("spyre"))
        self.assertIs(out, x_spyre)
        torch.testing.assert_close(x_spyre.cpu(), expected)

    def test_masked_scatter_eager_inplace_element_mask_rejected(self):
        """Eager masked_scatter_ with a per-element mask raises Unsupported.

        A deliberate rejection: a lane within a stick is not addressable on
        Spyre (#4437). In-place now reaches it instead of failing at ATen
        lookup with NotImplementedError.
        """
        x = torch.zeros(4, dtype=torch.float16, device="spyre")
        mask = torch.tensor([True, False, True, False], device="spyre")
        src = torch.tensor([10.0, 20.0], dtype=torch.float16, device="spyre")
        with self.assertRaisesRegex(Unsupported, "masked_scatter needs a mask"):
            x.masked_scatter_(mask, src)

    # -- Rank-changing view (issue #4443) -----------------

    @expects_raise
    def test_scatter_rank_changing_view_unsupported(self):
        """Scatter ops into a rank-changing view whose inner dims are sub-stick.

        x has allocation shape [8, 32, 32]; a .view(8, 1024) collapses the two
        sub-stick inner dims (32 < 64 elems/stick) before the scatter.  The
        merged dim produces an unrepresentable stick expression (Mod(d1, 32))
        against the allocation layout.  Regression for issue #4443: every
        scatter-lowered write must fail with a clear InductorError naming the
        buffer, the stick expression and elems_per_stick.
        """

        def index_put(x, idx, src):
            x.view(8, 1024).index_put_((idx,), src, accumulate=False)
            return x

        def index_put_accumulate(x, idx, src):
            x.view(8, 1024).index_put_((idx,), src, accumulate=True)
            return x

        def index_copy(x, idx, src):
            x.view(8, 1024).index_copy_(0, idx, src)
            return x

        def index_add(x, idx, src):
            x.view(8, 1024).index_add_(0, idx, src)
            return x

        # (kernel, index dtype): index_copy requires a long index.
        kernels = {
            "index_put": (index_put, torch.int32),
            "index_put_accumulate": (index_put_accumulate, torch.int32),
            "index_copy": (index_copy, torch.int64),
            "index_add": (index_add, torch.int32),
        }
        for name, (kernel, idx_dtype) in kernels.items():
            with self.subTest(op=name):
                torch._dynamo.reset()
                x = torch.zeros(8, 32, 32, dtype=torch.float16).to("spyre")
                idx = torch.arange(4, dtype=idx_dtype).to("spyre")
                src = torch.ones(4, 1024, dtype=torch.float16).to("spyre")
                with pytest.raises(
                    InductorError,
                    match=(
                        r"sub-stick.*innermost allocation stride \(32\)"
                        r".*elems_per_stick \(64\)"
                    ),
                ):
                    torch.compile(kernel, dynamic=False)(x, idx, src)

    @expects_raise
    def test_scatter_rank_changing_view_unsupported_fp32(self):
        """Same view collapse with fp32 (32 elems/stick): [8, 16, 16] -> [8, 256].

        The merged inner dim has stride 16 < 32, so the message must report the
        fp32 stick size rather than the fp16 one.
        """
        x = torch.zeros(8, 16, 16, dtype=torch.float32).to("spyre")
        idx = torch.arange(4, dtype=torch.int32).to("spyre")
        src = torch.ones(4, 256, dtype=torch.float32).to("spyre")

        def kernel(x, idx, src):
            x.view(8, 256).index_put_((idx,), src, accumulate=False)
            return x

        with pytest.raises(
            InductorError,
            match=(
                r"sub-stick.*innermost allocation stride \(16\)"
                r".*elems_per_stick \(32\)"
            ),
        ):
            torch.compile(kernel, dynamic=False)(x, idx, src)

    @expects_raise
    def test_scatter_rank_changing_view_unsupported_reshape(self):
        """reshape (which returns a view here) behaves like view."""
        x = torch.zeros(8, 32, 32, dtype=torch.float16).to("spyre")
        idx = torch.arange(4, dtype=torch.int32).to("spyre")
        src = torch.ones(4, 1024, dtype=torch.float16).to("spyre")

        def kernel(x, idx, src):
            x.reshape(8, 1024).index_put_((idx,), src, accumulate=False)
            return x

        with pytest.raises(
            InductorError,
            match=(
                r"sub-stick.*innermost allocation stride \(32\)"
                r".*elems_per_stick \(64\)"
            ),
        ):
            torch.compile(kernel, dynamic=False)(x, idx, src)

    @expects_raise
    def test_scatter_rank_changing_view_unsupported_row_counts(self):
        """The failure does not depend on the number of leading rows."""

        def kernel(x, idx, src):
            x.view(x.shape[0], 1024).index_put_((idx,), src, accumulate=False)
            return x

        for rows in (2, 16):
            with self.subTest(rows=rows):
                torch._dynamo.reset()
                x = torch.zeros(rows, 32, 32, dtype=torch.float16).to("spyre")
                idx = torch.arange(2, dtype=torch.int32).to("spyre")
                src = torch.ones(2, 1024, dtype=torch.float16).to("spyre")
                with pytest.raises(
                    InductorError,
                    match=(
                        r"sub-stick.*innermost allocation stride \(32\)"
                        r".*elems_per_stick \(64\)"
                    ),
                ):
                    torch.compile(kernel, dynamic=False)(x, idx, src)

    @expects_raise
    def test_scatter_rank_changing_view_unsupported_bf16(self):
        """bf16 shares fp16's 64-element stick, so the message matches fp16."""
        x = torch.zeros(8, 32, 32, dtype=torch.bfloat16).to("spyre")
        idx = torch.arange(4, dtype=torch.int32).to("spyre")
        src = torch.ones(4, 1024, dtype=torch.bfloat16).to("spyre")

        def kernel(x, idx, src):
            x.view(8, 1024).index_put_((idx,), src, accumulate=False)
            return x

        with pytest.raises(
            InductorError,
            match=(
                r"sub-stick.*innermost allocation stride \(32\)"
                r".*elems_per_stick \(64\)"
            ),
        ):
            torch.compile(kernel, dynamic=False)(x, idx, src)

    @expects_raise
    def test_scatter_rank_changing_view_4d_to_2d_unsupported(self):
        """4-D -> 2-D collapse when inner three dims are all sub-stick.

        [4, 8, 8, 16] -> [4, 1024]: inner strides are 16 and 8 and 8 — all
        below elems_per_stick=64.  The merged write index produces an
        unrepresentable stick expression and must raise InductorError.
        """
        x = torch.zeros(4, 8, 8, 16, dtype=torch.float16).to("spyre")
        idx = torch.arange(2, dtype=torch.int32).to("spyre")
        src = torch.ones(2, 1024, dtype=torch.float16).to("spyre")

        def kernel(x, idx, src):
            x.view(4, 1024).index_put_((idx,), src, accumulate=False)
            return x

        with pytest.raises(
            InductorError,
            match=(
                r"sub-stick.*innermost allocation stride \(16\)"
                r".*elems_per_stick \(64\)"
            ),
        ):
            torch.compile(kernel, dynamic=False)(x, idx, src)

    @expects_raise
    def test_scatter_rank_changing_view_partial_collapse_unsupported(self):
        """Partial collapse: three sub-stick trailing dims collapsed to one.

        [8, 4, 32, 32] -> [8, 4096]: the three inner dims (strides 32 and 32)
        are merged into a single dim while the leading dim stays intact.  The
        merged inner stride is still 32 < 64, so still unrepresentable.
        """
        x = torch.zeros(8, 4, 32, 32, dtype=torch.float16).to("spyre")
        idx = torch.arange(2, dtype=torch.int32).to("spyre")
        src = torch.ones(2, 4096, dtype=torch.float16).to("spyre")

        def kernel(x, idx, src):
            x.view(8, 4096).index_put_((idx,), src, accumulate=False)
            return x

        with pytest.raises(
            InductorError,
            match=(
                r"sub-stick.*innermost allocation stride \(32\)"
                r".*elems_per_stick \(64\)"
            ),
        ):
            torch.compile(kernel, dynamic=False)(x, idx, src)

    @expects_raise
    def test_scatter_rank_changing_view_int8_unsupported(self):
        """int8 has elems_per_stick=128; inner dim of 64 is sub-stick for int8.

        [8, 8, 64] -> [8, 512]: inner stride 64 < 128 (int8 stick size), so
        unrepresentable.  The error must report elems_per_stick=128.
        """
        x = torch.zeros(8, 8, 64, dtype=torch.int8).to("spyre")
        idx = torch.arange(4, dtype=torch.int32).to("spyre")
        src = torch.ones(4, 512, dtype=torch.int8).to("spyre")

        def kernel(x, idx, src):
            x.view(8, 512).index_put_((idx,), src, accumulate=False)
            return x

        with pytest.raises(
            InductorError,
            match=(
                r"sub-stick.*innermost allocation stride \(64\)"
                r".*elems_per_stick \(128\)"
            ),
        ):
            torch.compile(kernel, dynamic=False)(x, idx, src)


# Op-behaviour scenarios run once at the default 32 cores. They classify / lower
# / run each op and do not depend on the core count, so sweeping them across every
# SENCORES value added little coverage for a 7x test-count blowup.
register_multicore_variants(_ScatterScenarios, "TestScatter", globals(), counts=(32,))


class _ScatterMulticoreScenarios:
    """Scatter scenarios whose BEHAVIOUR depends on the core count -- the
    work-division split-map tests -- swept across SENCORES, unlike the
    op-behaviour scenarios above (which run once at 32). See MULTICORE_SENCORES."""

    # -- Work-division scenarios -----------------------------------------
    # Swept across SENCORES, so each TestScatterMulticore_cores{N} variant
    # checks the split map that N produces. The invariant for dest[i] = src: the
    # planner must split the index-entry dim (c0) and never the destination data
    # dim (c1 = K) -- splitting K makes every core write address 0 of the shared
    # destination, silently returning wrong results. Shapes are chosen so the
    # planner *would* prefer K if the guard were absent. assert_indexed_dim_split()
    # reads the current SENCORES and expects c0 to split by
    # min(SENCORES, index_size // 32) with c1 pinned at 1.
    #
    # After the split-map check each scenario runs through the shared
    # _stage_and_e2e path (fresh inputs, since run_and_get_code has already
    # executed the split-map compile and the overwrite-scatter mutates its
    # destination) -- the same capture-path stage checks + e2e leg every other
    # scatter scenario uses -- so the multicore split is also exercised
    # end-to-end. (Skipped at sencores=1 by assert_indexed_dim_split -- nothing
    # to divide.)

    @staticmethod
    def _scatter_fn(dst, s, idx):
        dst[idx] = s
        return dst

    def test_work_division_entry_split_full(self):
        """Entry dim has 32 sticks (Q=1024): it would split a full 32 ways, but
        the indirect uint32 address cap (INDIRECT_ACCESS_MAX_CORES) holds it below
        that, so at SENCORES=32 core_split rounds it down to 16-way while dest
        K=64 stays unsplit. Verifies the split map and that the cap keeps a
        full-scale entry off the 32-way path the backend rejects (a per-core
        address past 4 GB overflows its uint32 UINT32_TO_16* encoding)."""

        def make():
            # One destination row per entry: with a repeated index `dest[i] = src`
            # has no defined winner, so the device could not be checked.
            src = torch.rand(1024, 64, 1024, dtype=torch.float16).to("spyre")
            dest = torch.zeros(1024, 64, 1024, dtype=torch.float16).to("spyre")
            i = torch.randperm(1024).int().to("spyre")
            return dest, src, i

        fn = self._scatter_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_indexed_dim_split(source_codes[0], index_size=1024, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=SCATTER_OP_SPEC)

    def test_work_division_entry_split_capped(self):
        """Entry dim of 256 entries (8 sticks): beyond 8 cores the split follows the
        per-core entry rule (16 or 32 ways) and must never spill onto the forbidden
        dest K dim."""

        def make():
            # One destination row per entry (see test_work_division_entry_split_full).
            src = torch.rand(256, 64, 256, dtype=torch.float16).to("spyre")
            dest = torch.zeros(256, 64, 256, dtype=torch.float16).to("spyre")
            i = torch.randperm(256).int().to("spyre")
            return dest, src, i

        fn = self._scatter_fn
        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), *make())
        self.assert_indexed_dim_split(source_codes[0], index_size=256, data_size=64)
        self._stage_and_e2e(fn, *make(), expect=SCATTER_OP_SPEC)


# Scenarios whose BEHAVIOUR varies with the core count -- the work-division
# split-map tests -- are swept across all SENCORES values.
register_multicore_variants(
    _ScatterMulticoreScenarios, "TestScatterMulticore", globals()
)


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()
