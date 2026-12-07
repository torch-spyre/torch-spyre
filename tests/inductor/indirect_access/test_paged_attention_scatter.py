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

"""
Pytest coverage for Torch-Spyre paged KV-cache operations and indirect
memory access patterns.

This test suite validates correctness of KV-cache updates and related
operations on Spyre by comparing device execution against CPU reference
results. Tests cover both eager and torch.compile execution modes.

Coverage includes:

Decode and prefill: Single-token decode scatter, split key/value
cache updates, wide-row Gemma cache layouts, large-batch scatter,
prefill context lengths, ragged batches, and chunked prefill.

Paged-cache addressing: Block-table lookup, two-level page
indirection, non-contiguous page mappings, duplicate-page handling,
prefix caching, and variable page sizes.

Scatter and indexed updates: index_put_, index_add_, index_copy_,
index_fill_, scatter_add_, and masked_scatter operations, including
duplicate indices, accumulation, and selective slot updates.

Scatter reductions: sum, amax, amin, prod, and mean reductions,
including grouped-query attention, sliding-window filtering, and
quantization-scale tracking.

Cache layouts and boundary conditions: Page-boundary updates,
near-maximum slot indices, empty batches, out-of-bounds indices,
negative padding slots, slot invalidation and rollback, and
non-contiguous cache layouts.

Dtype and mixed precision: BF16 and FP8 cache updates, BF16
computation with FP8 quantization, dtype preservation, element-size
verification, and quantization error correction.

Attention and sequence operations: Sliding-window and
interleaved KV-cache routing, beam-search cache copying, attention
mask filling, causal triangular masks, padding-token handling,
and threshold-based slot selection.

Index selection: Selection of active KV-cache rows and scores
based on threshold conditions."""

from contextlib import nullcontext

import pytest
import torch
from torch._inductor.exc import InductorError

from utils_inductor import compare_with_cpu, _compile_and_run, DEVICE, expects_raise

PAGE_SIZE = 16
KV_HEADS = 8
HEAD_DIM = 128

MODES = ["eager", "compile"]

# Missing kernels fail with a stable error, so the tests assert it (an
# ``(exception, message regex)`` pair) rather than xfail. Each is a TODO: when the
# kernel lands the assertion stops raising, the test fails with "DID NOT RAISE",
# and the case becomes a positive test.
# TODO(#692): eager index_put_ (``aten::_index_put_impl_``).
INDEX_PUT_MISSING = (NotImplementedError, r"Could not run 'aten::_index_put_impl_'")
# TODO(#3507): eager index_add_ (``aten::index_add``).
INDEX_ADD_MISSING = (NotImplementedError, r"Could not run 'aten::index_add")
# TODO(#4396): eager scatter_add_ (``aten::scatter_add``).
SCATTER_ADD_MISSING = (NotImplementedError, r"Could not run 'aten::scatter_add")
# TODO(#4361): eager scatter_reduce_ (``aten::scatter_reduce``).
SCATTER_REDUCE_MISSING = (
    NotImplementedError,
    r"Could not run 'aten::scatter_reduce\.two_out'",
)
# TODO(#4414): eager index_fill_ (``aten::index_fill_``).
INDEX_FILL_MISSING = (
    NotImplementedError,
    r"Could not run 'aten::index_fill_\.int_Scalar'",
)
# TODO(#4361): compiled scatter_reduce_ lowers to ``aten.scatter_reduce_.two``, a
# mutating fallback with no Spyre kernel; Spyre rejects it during layout propagation.
SCATTER_REDUCE_COMPILE_MISSING = (
    InductorError,
    r"upstream lowers this form to a mutating fallback",
)
# TODO(#6163): compiled scatter_reduce_(sum) on a (4,) fp32 destination. The re-tile
# (#4399) now succeeds, and the copy-back restickify, written into a mutation target,
# is rejected by insert_restickify_padding.
SCATTER_REDUCE_SUM_PADDING = (
    InductorError,
    r"insert_restickify_padding: restickify written into a slice of another buffer",
)
# TODO(#6685): fp32 ``masked_fill`` with a bool mask, in eager and compiled mode. The
# input is native fp32, but the bool mask is cast to fp32 on device, which gives a
# DL16_TO_FP32 element arrangement; with a stick dim of 32 the shuffle counts one stick
# and refuses it ("requires whole stick pairs, got 1 stick(s) for a stick dim of 32").
# A stick dim of 64 passes, which matches the #6685 stick-dim condition.
MASKED_FILL_FP32 = (InductorError, r"requires whole stick pairs")
# TODO(#6335): boolean-mask ``aten::index.Tensor``, in eager and compiled mode.
BOOL_INDEX_MISSING = (
    NotImplementedError,
    r"supports only x\[index\] with a single 1-D int32/int64 index tensor on dim 0",
)


def _compile_xfail(raises, reason):
    """The ``"compile"`` mode parameter, xfailed for a real bug (not a missing kernel)."""
    return pytest.param(
        "compile",
        marks=pytest.mark.xfail(strict=True, raises=raises, reason=reason),
    )


def _missing(missing):
    """Context manager asserting the ``(exception, regex)`` pair in ``missing``."""
    exc, fragment = missing
    return pytest.raises(exc, match=fragment)


def _expected_error(mode, eager_missing, raises, compile_missing=None):
    """The assertion for ``mode``: ``raises`` in both modes, else the mode's own."""
    mode_missing = eager_missing if mode == "eager" else compile_missing
    missing = raises or mode_missing
    return _missing(missing) if missing else nullcontext()


@pytest.fixture(autouse=True)
def reset_dynamo():
    """Reset Dynamo graph compilation caches prior to each test."""
    torch._dynamo.reset()


# ---------------------------------------------------------------------------
# Core Helpers & Shared Kernels
# ---------------------------------------------------------------------------


def _cache(num_pages, kv_heads=KV_HEADS, head_dim=HEAD_DIM, dtype=torch.bfloat16):
    """Return a zero-filled [num_pages, PAGE_SIZE, kv_heads, head_dim] cache on CPU."""
    return torch.zeros(num_pages, PAGE_SIZE, kv_heads, head_dim, dtype=dtype)


def _index_put_kv_kernel(key_cache, val_cache, new_keys, new_vals, slots):
    """Scatter separate key and value tensors into flattened KV caches at specified slots (supports 2D and 3D)."""
    if new_keys.dim() == 3:
        H, Dh = new_keys.shape[1], new_keys.shape[2]
        key_cache.view(-1, H, Dh).index_put_((slots,), new_keys)
        val_cache.view(-1, H, Dh).index_put_((slots,), new_vals)
    else:
        key_cache.index_put_((slots,), new_keys)
        val_cache.index_put_((slots,), new_vals)
    return key_cache, val_cache


def _index_put_single_kernel(key_cache, new_keys, slots):
    """Scatter key tensor into flattened cache at specified slots."""
    if new_keys.dim() == 3:
        H, Dh = new_keys.shape[1], new_keys.shape[2]
        key_cache.view(-1, H, Dh).index_put_((slots,), new_keys)
    else:
        key_cache.index_put_((slots,), new_keys)
    return key_cache


def _index_add_kernel(cache, slots, delta):
    """Accumulate delta tensor into cache rows at specified slots."""
    cache.index_add_(0, slots, delta)
    return cache


def _index_copy_kernel(dst_cache, dst_rows, src_rows):
    """Copy rows within cache using index_copy_ on a flattened view."""
    cache_flat = dst_cache.view(-1, KV_HEADS, HEAD_DIM)
    cache_flat.index_copy_(0, dst_rows, cache_flat[src_rows].clone())
    return dst_cache


def _index_fill_kv_kernel(key_cache_flat, val_cache_flat, slots, fill_value=0.0):
    """Fill specified slot rows with fill_value across both key and value caches."""
    key_cache_flat.index_fill_(0, slots, fill_value)
    val_cache_flat.index_fill_(0, slots, fill_value)
    return key_cache_flat, val_cache_flat


def _run_and_compare(
    kernel,
    args,
    mode,
    atol=0.0,
    rtol=0.0,
    clone_inputs=True,
    compare_args=None,
    eager_missing=None,
    compile_missing=None,
    raises=None,
):
    """Execute kernel on Spyre accelerator and compare against CPU reference.

    ``eager_missing``, ``compile_missing`` and ``raises`` are ``(exception, regex)``
    pairs for a kernel that is not implemented. ``eager_missing`` is asserted in eager
    mode only, ``compile_missing`` in compiled mode only and ``raises`` in both; the
    call then returns None instead of comparing.
    """
    with _expected_error(mode, eager_missing, raises, compile_missing):
        sp_res = _compile_and_run(
            kernel,
            [a.clone() if isinstance(a, torch.Tensor) else a for a in args],
            DEVICE,
            compile=(mode == "compile"),
        )
        compare_with_cpu(
            kernel,
            *(compare_args or args),
            atol=atol,
            rtol=rtol,
            clone_inputs=clone_inputs,
            target=sp_res,
            run_compile=(mode == "compile"),
            run_eager=(mode == "eager"),
        )
        return sp_res


# ===========================================================================
# 1. Single-Token Decode Scenarios (Autoregressive Hot Path)
# ===========================================================================


@pytest.mark.parametrize(
    "num_pages, B, slots_list, dtype",
    [
        pytest.param(512, 4, [47, 63, 80, 95], torch.bfloat16, id="bf16_single_token"),
        pytest.param(512, 4, [47, 63, 80, 95], torch.float8_e4m3fn, id="fp8_quantized"),
        pytest.param(
            1024,
            8,
            [100, 200, 300, 400, 500, 600, 700, 800],
            torch.bfloat16,
            id="granite_large_pool",
        ),
    ],
)
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_decode_split_kv_scatter(mode, num_pages, B, slots_list, dtype):
    """Parametrized single-token decode scatter across standard BF16, FP8, and Granite large-pool caches."""
    torch.manual_seed(42)
    slots = torch.tensor(slots_list, dtype=torch.int32)
    kc = _cache(num_pages, dtype=dtype)
    vc = _cache(num_pages, dtype=dtype)
    if dtype == torch.float8_e4m3fn:
        k = (
            torch.tensor([0.0, 1.0, -1.0, 448.0], dtype=torch.float32)
            .reshape(B, 1, 1)
            .expand(B, KV_HEADS, HEAD_DIM)
            .to(dtype)
        )
        v = (
            torch.tensor([0.5, 2.0, -2.0, 240.0], dtype=torch.float32)
            .reshape(B, 1, 1)
            .expand(B, KV_HEADS, HEAD_DIM)
            .to(dtype)
        )
    else:
        k = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)
        v = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)

    _run_and_compare(
        _index_put_kv_kernel,
        [kc, vc, k, v, slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_decode_split_kv_wide_row_gemma(mode):
    """Single-token decode scatter into 2D wide-row cache format for Gemma-style models."""
    torch.manual_seed(42)
    num_pages, B, wide_dim = 512, 4, 2816
    slots = torch.tensor([47, 63, 80, 95], dtype=torch.int32)
    kc = torch.zeros(num_pages, wide_dim, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    k = torch.randn(B, wide_dim, dtype=torch.float32).to(torch.bfloat16)
    v = torch.randn(B, wide_dim, dtype=torch.float32).to(torch.bfloat16)
    _run_and_compare(
        _index_put_kv_kernel,
        [kc, vc, k, v, slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_decode_large_batch_to_non_contiguous_pages(mode):
    """Scatter a large batch (64 sequences) to non-contiguous random cache slots."""
    torch.manual_seed(0)
    B, num_pages = 64, 4096
    slots = torch.randperm(num_pages * PAGE_SIZE, dtype=torch.int64)[:B].to(torch.int32)
    new_keys = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(
        torch.bfloat16
    )
    _run_and_compare(
        _index_put_single_kernel,
        [_cache(num_pages), new_keys, slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


# ===========================================================================
# 2. Prefill & Context Length Scenarios
# ===========================================================================


@pytest.mark.parametrize(
    "T, num_pages",
    [
        (512, 2048),
        (8192, 1024),
        (16384, 1024),
    ],
)
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_prefill_context_lengths(mode, T, num_pages):
    """Parametrized prefill context lengths across dense, 8k, and 16k sequence sizes with unique seeded data."""
    torch.manual_seed(42)
    new_keys = torch.randn(T, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(
        torch.bfloat16
    )
    slot_mapping = torch.arange(T, dtype=torch.int32)
    _run_and_compare(
        _index_put_single_kernel,
        [_cache(num_pages), new_keys, slot_mapping],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_prefill_ragged_packed_batch(mode):
    """Write ragged packed batch K/V values into non-contiguous slots using `index_put_`."""
    torch.manual_seed(42)
    seq_lens = [32, 48, 16]
    T, num_pages = sum(seq_lens), 512
    new_keys = torch.randn(T, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(
        torch.bfloat16
    )

    page_offsets = [0, 10, 20]
    slot_mapping = torch.cat(
        [
            torch.arange(p * PAGE_SIZE, p * PAGE_SIZE + length, dtype=torch.int32)
            for length, p in zip(seq_lens, page_offsets)
        ]
    )
    _run_and_compare(
        _index_put_single_kernel,
        [_cache(num_pages), new_keys, slot_mapping],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_chunked_prefill_8_chunks(mode):
    """Chunked prefill with 8 × 512-token sequential chunks using distinct seeded floats."""
    torch.manual_seed(42)
    CHUNKS, CHUNK_SIZE = 8, 512
    T_total, num_pages = CHUNKS * CHUNK_SIZE, 512
    new_keys_all = torch.randn(T_total, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(
        torch.bfloat16
    )
    slot_mapping_all = torch.arange(T_total, dtype=torch.int32)

    with _expected_error(mode, INDEX_PUT_MISSING, None):
        cache_chunked = _cache(num_pages)
        for chunk_id in range(CHUNKS):
            start = chunk_id * CHUNK_SIZE
            end = start + CHUNK_SIZE
            cache_chunked = _compile_and_run(
                _index_put_single_kernel,
                [cache_chunked, new_keys_all[start:end], slot_mapping_all[start:end]],
                DEVICE,
                compile=(mode == "compile"),
            )

        compare_with_cpu(
            _index_put_single_kernel,
            _cache(num_pages),
            new_keys_all,
            slot_mapping_all,
            atol=0,
            rtol=0,
            clone_inputs=True,
            target=cache_chunked,
            run_compile=(mode == "compile"),
            run_eager=(mode == "eager"),
        )


# ===========================================================================
# 3. Block Table Indirection & Prefix Caching
# ===========================================================================


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_block_table_two_level_page_lookup(mode):
    """Write K/V values into a 4-D paged cache using a flattened slot mapping derived from a block table."""
    torch.manual_seed(42)
    num_pages, batch, seq_len = 256, 2, 32
    block_table = torch.tensor([[5, 12], [3, 99]], dtype=torch.int32)
    new_keys = torch.randn(batch * seq_len, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(
        torch.bfloat16
    )
    flat_slots = torch.tensor(
        [
            block_table[b, pos // PAGE_SIZE].item() * PAGE_SIZE + (pos % PAGE_SIZE)
            for b in range(batch)
            for pos in range(seq_len)
        ],
        dtype=torch.int32,
    )
    _run_and_compare(
        _index_put_single_kernel,
        [_cache(num_pages), new_keys, flat_slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        "compile",
    ],
)
def test_block_copy_duplicate_pages_for_prefix_caching(mode):
    """Write entire pages of cache data (prefix cache block copies) into destination pages."""
    num_pages = 512
    src_pages = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    dst_pages = torch.tensor(
        [200, 201, 202, 203, 204, 205, 206, 207], dtype=torch.int32
    )
    src_rows = (
        (src_pages.long() * PAGE_SIZE).unsqueeze(1) + torch.arange(PAGE_SIZE)
    ).reshape(-1)
    dst_rows = (
        (dst_pages.long() * PAGE_SIZE).unsqueeze(1) + torch.arange(PAGE_SIZE)
    ).reshape(-1)

    def prefilled():
        kc = _cache(num_pages)
        for i, p in enumerate(src_pages.tolist()):
            kc[p] = float(i + 1)
        return kc

    _run_and_compare(
        _index_copy_kernel,
        [prefilled(), dst_rows, src_rows],
        mode,
        compare_args=[prefilled(), dst_rows, src_rows],
    )


# ===========================================================================
# 4. Accumulating Scatter (index_add_, scatter_add_)
# ===========================================================================


@pytest.mark.parametrize(
    ("mode", "slots_list"),
    [
        pytest.param("eager", [10, 50, 100, 200], id="eager-unique_slots"),
        pytest.param("eager", [10, 20, 30, 10], id="eager-duplicate_slots"),
        pytest.param("compile", [10, 50, 100, 200], id="compile-unique_slots"),
        pytest.param(
            "compile",
            [10, 20, 30, 10],
            id="compile-duplicate_slots",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Duplicate-slot index_add accumulation mismatch, #4411",
            ),
        ),
    ],
)
@expects_raise
def test_index_add_accumulation(mode, slots_list):
    """Parametrized index_add_ accumulation testing unique and duplicate slots."""
    torch.manual_seed(0)
    slots = torch.tensor(slots_list, dtype=torch.int32)
    original = torch.rand(512, 1024, dtype=torch.bfloat16)
    delta = torch.rand(4, 1024, dtype=torch.bfloat16)
    _run_and_compare(
        _index_add_kernel,
        [original, slots, delta],
        mode,
        atol=1e-5,
        rtol=1.6e-2,
        clone_inputs=False,
        eager_missing=INDEX_ADD_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_index_add_fp8_quantization_error_correction(mode):
    """Adds the FP8 quantization correction (delta) to approximate KV values in selected slots."""
    torch.manual_seed(1)
    slots = torch.tensor([10, 100, 200, 300], dtype=torch.int32)
    true_kv = torch.rand(4, 1024, dtype=torch.bfloat16)
    approximate_kv = true_kv.to(torch.float8_e4m3fn).to(torch.bfloat16)
    delta = true_kv - approximate_kv

    cache_init = torch.zeros(512, 1024, dtype=torch.bfloat16)
    cache_init[slots] = approximate_kv
    _run_and_compare(
        _index_add_kernel,
        [cache_init, slots, delta],
        mode,
        atol=1e-5,
        rtol=1.6e-2,
        clone_inputs=False,
        eager_missing=INDEX_ADD_MISSING,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        _compile_xfail(
            InductorError,
            "compiled scatter_add fails in the Spyre lowering subprocess, #4409",
        ),
    ],
)
@expects_raise
def test_scatter_add_accumulate_attention_scores_gqa(mode):
    """Adds partial attention scores across Q heads to each KV head using scatter_add_."""

    def _scatter_add_kernel(score_accum, index, partial_scores):
        score_accum.scatter_add_(0, index, partial_scores)
        return score_accum

    Q_HEADS, KV_H, H_DIM = 32, 8, 128
    partial_scores = torch.randn(Q_HEADS, H_DIM, dtype=torch.float32).to(torch.bfloat16)
    index = (
        (torch.arange(Q_HEADS, dtype=torch.int64) // 4)
        .unsqueeze(1)
        .expand_as(partial_scores)
    )
    _run_and_compare(
        _scatter_add_kernel,
        [torch.zeros(KV_H, H_DIM, dtype=torch.bfloat16), index, partial_scores],
        mode,
        atol=1e-5,
        rtol=1.6e-2,
        clone_inputs=False,
        eager_missing=SCATTER_ADD_MISSING,
    )


# ===========================================================================
# 5. Scatter Reductions (sum, amax, amin, prod, mean)
# ===========================================================================


@pytest.mark.parametrize(
    "reduce_op, init_val, src_data, index_list, atol, rtol",
    [
        (
            "sum",
            0.0,
            torch.tensor(
                [
                    1.0,
                    2.0,
                    3.0,
                    4.0,
                    0.5,
                    1.5,
                    2.5,
                    3.5,
                    2.0,
                    4.0,
                    6.0,
                    8.0,
                    1.0,
                    1.0,
                    1.0,
                    2.0,
                ],
                dtype=torch.float32,
            ),
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            0.0,
            0.0,
        ),
        (
            "amax",
            float("-inf"),
            torch.tensor(
                [
                    1.0,
                    3.0,
                    2.0,
                    4.0,
                    0.5,
                    1.5,
                    2.5,
                    3.5,
                    2.0,
                    4.0,
                    6.0,
                    8.0,
                    1.0,
                    1.0,
                    1.0,
                    2.0,
                ],
                dtype=torch.float32,
            ),
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            0.0,
            0.0,
        ),
        (
            "prod",
            1.0,
            torch.tensor(
                [
                    -0.1,
                    -0.2,
                    -0.3,
                    -0.4,
                    -0.5,
                    -0.6,
                    -0.7,
                    -0.8,
                    -0.2,
                    -0.2,
                    -0.2,
                    -0.2,
                    -0.1,
                    -0.1,
                    -0.1,
                    -0.1,
                ],
                dtype=torch.float32,
            ).exp(),
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            1e-5,
            1e-5,
        ),
        (
            "prod",
            1.0,
            torch.tensor(
                [
                    0.9,
                    0.8,
                    0.95,
                    0.85,
                    0.7,
                    0.6,
                    0.5,
                    0.4,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    0.5,
                    0.5,
                    0.5,
                    0.5,
                ],
                dtype=torch.float32,
            ),
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            1e-4,
            1e-4,
        ),
    ],
)
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_scatter_reductions_standard(
    mode, reduce_op, init_val, src_data, index_list, atol, rtol
):
    """Parametrized 1D scatter reductions covering sum, amax, and prod."""
    out_tensor = torch.full((4,), init_val, dtype=torch.float32)
    index = torch.tensor(index_list, dtype=torch.int64)

    def _reduce_kernel(out_t, idx, src):
        out_t.scatter_reduce_(0, idx, src, reduce=reduce_op)
        return out_t

    _run_and_compare(
        _reduce_kernel,
        [out_tensor, index, src_data],
        mode,
        atol=atol,
        rtol=rtol,
        clone_inputs=False,
        eager_missing=SCATTER_REDUCE_MISSING,
        compile_missing=SCATTER_REDUCE_SUM_PADDING
        if reduce_op == "sum"
        else SCATTER_REDUCE_COMPILE_MISSING,
    )


@pytest.mark.parametrize(
    "reduce_op, init_val, B, N",
    [
        ("amax", 0.0, 4, 1024),
        ("amin", float("inf"), 4, 1024),
    ],
)
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_scatter_reduce_2d_quantization_tracking(mode, reduce_op, init_val, B, N):
    """Parametrized 2D scatter reduction (amax/amin) reducing 8 input rows into 4 target bins."""
    torch.manual_seed(42)
    src_rows = B * 2
    src = torch.randn(src_rows, N, dtype=torch.float32)
    if reduce_op == "amax":
        src = src.abs()
    slot_to_seq = (
        (torch.arange(src_rows, dtype=torch.int64) // 2).unsqueeze(1).expand_as(src)
    )

    def _reduce_kernel(out_t, idx, s):
        out_t.scatter_reduce_(0, idx, s, reduce=reduce_op)
        return out_t

    _run_and_compare(
        _reduce_kernel,
        [torch.full((B, N), init_val, dtype=torch.float32), slot_to_seq, src],
        mode,
        clone_inputs=False,
        eager_missing=SCATTER_REDUCE_MISSING,
        compile_missing=SCATTER_REDUCE_COMPILE_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_scatter_reduce_amax_sliding_window_filtered_pages(mode):
    """Reduces window-active page scores into sequence sliding-window maximums."""
    BATCH, PAGES_PER_SEQ, ACTIVE_PER_SEQ = 4, 8, 4
    total_pages = BATCH * PAGES_PER_SEQ
    all_page_max = torch.zeros(total_pages, dtype=torch.float32)
    all_page_to_seq = torch.zeros(total_pages, dtype=torch.int64)
    for s in range(BATCH):
        base = s * PAGES_PER_SEQ
        for p in range(PAGES_PER_SEQ):
            all_page_to_seq[base + p] = s
            all_page_max[base + p] = (
                99.0
                if p < ACTIVE_PER_SEQ
                else float(s + 1) + (p - ACTIVE_PER_SEQ) * 0.5
            )
    window_mask = torch.zeros(total_pages, dtype=torch.bool)
    for s in range(BATCH):
        base = s * PAGES_PER_SEQ
        window_mask[base + ACTIVE_PER_SEQ : base + PAGES_PER_SEQ] = True

    def _kernel(seq_window_max, page_to_seq, window_page_max):
        seq_window_max.scatter_reduce_(0, page_to_seq, window_page_max, reduce="amax")
        return seq_window_max

    _run_and_compare(
        _kernel,
        [
            torch.full((BATCH,), float("-inf"), dtype=torch.float32),
            all_page_to_seq[window_mask],
            all_page_max[window_mask],
        ],
        mode,
        clone_inputs=False,
        eager_missing=SCATTER_REDUCE_MISSING,
        compile_missing=SCATTER_REDUCE_COMPILE_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_scatter_reduce_amax_gqa_fixed_head_mapping(mode):
    """Reduces Q-head attention scores into KV-head maximums across unique group values using scatter_reduce_(reduce="amax")."""
    Q_HEADS, NUM_KV_HEADS = 32, 8
    torch.manual_seed(42)
    q_head_max = torch.randn(Q_HEADS, dtype=torch.float32)
    head_mapping = torch.arange(Q_HEADS, dtype=torch.int64) // 4

    def _kernel(kv_head_max, h_map, q_max):
        kv_head_max.scatter_reduce_(0, h_map, q_max, reduce="amax")
        return kv_head_max

    _run_and_compare(
        _kernel,
        [
            torch.full((NUM_KV_HEADS,), float("-inf"), dtype=torch.float32),
            head_mapping,
            q_head_max,
        ],
        mode,
        clone_inputs=False,
        eager_missing=SCATTER_REDUCE_MISSING,
        compile_missing=SCATTER_REDUCE_COMPILE_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_scatter_reduce_prod_per_layer_quantization_scale_fixed_index(mode):
    """Reduces per-layer quantization scales for each sequence using scatter_reduce_(reduce="prod")."""
    LAYERS, BATCH = 32, 4
    scale_per_seq = [0.5, 0.9, 0.8, 0.7]
    layer_scale = torch.tensor(
        [scale_per_seq[s] for s in range(BATCH) for _ in range(LAYERS)],
        dtype=torch.float32,
    )
    layer_to_seq = torch.arange(LAYERS * BATCH, dtype=torch.int64) // LAYERS

    def _kernel(seq_scale_prod, l2s, l_scale):
        seq_scale_prod.scatter_reduce_(0, l2s, l_scale, reduce="prod")
        return seq_scale_prod

    _run_and_compare(
        _kernel,
        [torch.ones(BATCH, dtype=torch.float32), layer_to_seq, layer_scale],
        mode,
        atol=1e-5,
        rtol=1e-5,
        clone_inputs=False,
        eager_missing=SCATTER_REDUCE_MISSING,
        compile_missing=SCATTER_REDUCE_COMPILE_MISSING,
    )


@pytest.mark.parametrize(
    "include_self, init_val",
    [
        (False, 0.0),
        (True, 10.0),
    ],
)
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_scatter_reduce_mean(mode, include_self, init_val):
    """Parametrized mean reduction testing include_self=False and include_self=True."""
    page_score = torch.tensor([1.0, 2.0, 3.0, 4.0] * 4, dtype=torch.float32)
    page_to_seq = torch.tensor(
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=torch.int64
    )

    def _kernel(seq_mean_score, p2s, p_score):
        seq_mean_score.scatter_reduce_(
            0, p2s, p_score, reduce="mean", include_self=include_self
        )
        return seq_mean_score

    _run_and_compare(
        _kernel,
        [torch.full((4,), init_val, dtype=torch.float32), page_to_seq, page_score],
        mode,
        clone_inputs=False,
        eager_missing=SCATTER_REDUCE_MISSING,
        compile_missing=SCATTER_REDUCE_COMPILE_MISSING,
    )


# ===========================================================================
# 6. Sliding Window & Interleaved Routing
# ===========================================================================


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_ministral_sliding_window_masked_scatter(mode):
    """Write Ministral SWA-masked K/V values into the paged KV cache using `index_put_`."""
    torch.manual_seed(42)

    def _kernel(key_cache, val_cache, new_keys, new_vals, slots, window_mask):
        key_cache_flat = key_cache.view(-1, KV_HEADS, HEAD_DIM)
        val_cache_flat = val_cache.view(-1, KV_HEADS, HEAD_DIM)
        key_cache_flat.index_put_((slots[window_mask],), new_keys[window_mask])
        val_cache_flat.index_put_((slots[window_mask],), new_vals[window_mask])
        return key_cache, val_cache

    B, num_pages = 4, 512
    slots = torch.tensor([47, 63, 80, 95], dtype=torch.int32)
    window_mask = torch.tensor([True, False, True, False], dtype=torch.bool)
    new_keys = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(
        torch.bfloat16
    )
    new_vals = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(
        torch.bfloat16
    )
    _run_and_compare(
        _kernel,
        [_cache(num_pages), _cache(num_pages), new_keys, new_vals, slots, window_mask],
        mode,
        raises=BOOL_INDEX_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_gemma_interleaved_global_local_caches(mode):
    """Write interleaved Gemma global/local K/V values into separate caches based on layer types."""
    torch.manual_seed(42)

    def _kernel(global_cache, local_cache, new_kv, slots, layer_types):
        g_cache_flat = global_cache.view(-1, KV_HEADS, HEAD_DIM)
        l_cache_flat = local_cache.view(-1, KV_HEADS, HEAD_DIM)
        g_cache_flat.index_put_((slots[layer_types == 1],), new_kv[layer_types == 1])
        l_cache_flat.index_put_((slots[layer_types == 0],), new_kv[layer_types == 0])
        return global_cache, local_cache

    B, num_pages = 4, 512
    slots = torch.tensor([47, 63, 80, 95], dtype=torch.int32)
    layer_types = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
    new_kv = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)
    _run_and_compare(
        _kernel,
        [_cache(num_pages), _cache(num_pages), new_kv, slots, layer_types],
        mode,
        raises=BOOL_INDEX_MISSING,
    )


# ===========================================================================
# 7. Edge Cases & Boundary Conditions
# ===========================================================================


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_duplicate_slots_non_deterministic_write(mode):
    """
    Validates index_put_ with duplicate slots and accumulate=False.

    Which of the repeated writes wins is undefined, so the result is not compared with
    CPU. Each duplicated slot must hold one of its candidate values, and every other
    slot must stay untouched.
    """
    slots = torch.tensor([10, 10, 20, 20], dtype=torch.int32)
    new_keys = (
        torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
        .reshape(4, 1, 1)
        .expand(4, KV_HEADS, HEAD_DIM)
        .contiguous()
    )
    with _expected_error(mode, INDEX_PUT_MISSING, None):
        result = _compile_and_run(
            _index_put_single_kernel,
            [
                torch.zeros(8192, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16),
                new_keys,
                slots,
            ],
            DEVICE,
            compile=(mode == "compile"),
        )
        candidates = {10: (1.0, 2.0), 20: (3.0, 4.0)}
        for slot, values in candidates.items():
            row = result[slot]
            assert any(torch.equal(row, torch.full_like(row, v)) for v in values), (
                f"slot {slot} holds none of {values}"
            )
        untouched = torch.ones(result.shape[0], dtype=torch.bool)
        untouched[list(candidates)] = False
        assert not result[untouched].any(), "a slot that was not a target was written"


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        _compile_xfail(
            AssertionError, "index_put_ accumulate=True result mismatch, #4411"
        ),
    ],
)
@expects_raise
def test_index_put_accumulate_true(mode):
    """Validates index_put_ with accumulate=True correctly sums values at duplicate and unique slots."""

    def _kernel(cache_flat, sl, n_keys):
        cache_flat.index_put_((sl,), n_keys, accumulate=True)
        return cache_flat

    slots = torch.tensor([10, 10, 20, 30], dtype=torch.int32)
    new_keys = torch.ones(4, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    _run_and_compare(
        _kernel,
        [torch.zeros(8192, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16), slots, new_keys],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_padded_slots_negative_one_mapping(mode):
    """
    Validates vLLM-style slot mapping containing -1 sentinels for padded tokens.
    Filters valid non-negative slot indices before scattering into the cache.
    """

    def _kernel(cache_flat, slot_mapping, new_kv):
        valid_mask = slot_mapping >= 0
        valid_slots = slot_mapping[valid_mask]
        cache_flat.index_put_((valid_slots,), new_kv[valid_mask])
        return cache_flat

    torch.manual_seed(42)
    B = 8
    slot_mapping = torch.tensor([10, -1, 20, -1, 30, 40, -1, 50], dtype=torch.int32)
    new_kv = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)
    _run_and_compare(
        _kernel,
        [
            torch.zeros(8192, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16),
            slot_mapping,
            new_kv,
        ],
        mode,
        raises=BOOL_INDEX_MISSING,
    )


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_slot_index_dtypes_int32_and_int64(mode, slot_dtype):
    """Validates index_put_ scatter supports both int32 and int64 index tensors."""
    torch.manual_seed(42)
    slots = torch.tensor([10, 20, 30, 40], dtype=slot_dtype)
    new_keys = torch.randn(4, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(
        torch.bfloat16
    )
    _run_and_compare(
        _index_put_single_kernel,
        [torch.zeros(8192, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16), new_keys, slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_variable_page_block_sizes(mode, block_size):
    """Validates paged cache scatter across common page/block sizes (16, 32, 64, 128)."""
    torch.manual_seed(42)
    num_pages, B = 64, 4
    cache = torch.zeros(num_pages, block_size, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    slots = torch.tensor(
        [0, block_size - 1, block_size, 2 * block_size - 1], dtype=torch.int32
    )
    new_kv = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)

    def _kernel(c, sl, kv):
        c.view(-1, KV_HEADS, HEAD_DIM).index_put_((sl,), kv)
        return c

    _run_and_compare(
        _kernel, [cache, slots, new_kv], mode, eager_missing=INDEX_PUT_MISSING
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_non_contiguous_cache_layout(mode):
    """Validates scattering into non-contiguous cache views (e.g. transposed [H, num_pages*PAGE_SIZE, D])."""
    torch.manual_seed(42)
    B = 4
    slots = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    # [KV_HEADS, total_slots, HEAD_DIM] transposed to non-contiguous view [total_slots, KV_HEADS, HEAD_DIM]
    raw_cache = torch.zeros(KV_HEADS, 8192, HEAD_DIM, dtype=torch.bfloat16)
    non_contig_cache = raw_cache.transpose(
        0, 1
    )  # Stride: (128, 8192*128, 1) -> non-contiguous
    assert not non_contig_cache.is_contiguous()

    new_kv = torch.randn(B, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)

    def _kernel(c, sl, kv):
        c.index_put_((sl,), kv)
        return c

    _run_and_compare(
        _kernel,
        [non_contig_cache, slots, new_kv],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        _compile_xfail(InductorError, "cycle detected in memory planning graph, #6762"),
    ],
)
@expects_raise
def test_empty_batch_scatter_is_noop(mode):
    """Performs no writes when input contains zero tokens, leaving KV cache unchanged."""
    torch.manual_seed(42)
    new_keys = torch.zeros(0, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    slots = torch.zeros(0, dtype=torch.int32)
    cache_initial = torch.rand(8192, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    _run_and_compare(
        _index_put_single_kernel,
        [cache_initial, new_keys, slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        pytest.param(
            "compile",
            marks=pytest.mark.skip(
                reason="device StreamError requires process restart; #6763",
            ),
        ),
    ],
)
@expects_raise
def test_out_of_bounds_slot_raises_error(mode):
    """Out-of-bounds slot index raises an IndexError or RuntimeError on Spyre.

    Eager ``index_put_`` does not exist yet (#692), and its ``NotImplementedError`` is a
    ``RuntimeError``, so a bare ``pytest.raises((IndexError, RuntimeError))`` would pass
    without any bounds check running. Eager therefore asserts the missing kernel.
    TODO(#692): once ``index_put_`` lands, assert the bounds-check message here.
    """
    cache_flat = torch.zeros(8192, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    new_keys = torch.ones(1, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    slots = torch.tensor([99999], dtype=torch.int32)
    with _expected_error(mode, INDEX_PUT_MISSING, None):
        _compile_and_run(
            _index_put_single_kernel,
            [cache_flat, new_keys, slots],
            DEVICE,
            compile=(mode == "compile"),
        )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_scatter_at_page_boundary(mode):
    """Writes KV vectors to tokens at the last slot of one page and the first slot of the next page."""
    num_pages = 128
    new_keys = torch.zeros(2, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    new_keys[0] = 1.0
    new_keys[1] = 2.0
    slots = torch.tensor([15, 16], dtype=torch.int32)
    _run_and_compare(
        _index_put_single_kernel,
        [
            torch.zeros(
                num_pages * PAGE_SIZE, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16
            ),
            new_keys,
            slots,
        ],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


# The 2M-slot shape (2097152, 16, 256) is not used: the work-division pass cannot
# split d0, so it exceeds Spyre's per-core span limit, and its ~16 GiB host tensor
# (32 GiB with the clone) was only ever allocated to reach the eager #692 error.
@pytest.mark.parametrize(
    "total_slots, num_heads, head_dim", [(131072, 1, 2048), (32768, 16, 128)]
)
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_near_max_slot_index_large_models(mode, total_slots, num_heads, head_dim):
    """Parametrized boundary/near-max slot index tests for large Gemma & Granite models."""
    slots = torch.tensor([total_slots - 1, total_slots - 2, 0], dtype=torch.int32)
    new_kv = torch.full(
        (3, num_heads, head_dim) if num_heads > 1 else (3, head_dim),
        7.0,
        dtype=torch.bfloat16,
    )

    shape = (
        (total_slots, num_heads, head_dim) if num_heads > 1 else (total_slots, head_dim)
    )
    _run_and_compare(
        _index_put_single_kernel,
        [torch.zeros(shape, dtype=torch.bfloat16), new_kv, slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


# ===========================================================================
# 8. Dtype, Mixed Precision & Memory Scale
# ===========================================================================


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_bf16_scatter_preserves_dtype_no_silent_promotion(mode):
    """Scatters BF16 KV vectors into the BF16 cache bit-exactly while asserting dtype preservation."""
    num_pages, B = 512, 4
    slots = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    new_keys = (
        torch.tensor([0.125, 0.25, 0.375, 0.5], dtype=torch.bfloat16)
        .reshape(B, 1, 1)
        .expand(B, KV_HEADS, HEAD_DIM)
        .contiguous()
    )
    res = _run_and_compare(
        _index_put_single_kernel,
        [_cache(num_pages), new_keys, slots],
        mode,
        atol=0.0,
        rtol=0.0,
        clone_inputs=False,
        eager_missing=INDEX_PUT_MISSING,
    )
    if mode != "eager":  # eager asserts the missing kernel (#692) and returns None
        assert res.dtype == torch.bfloat16


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_fp8_cache_bf16_compute_quantize_then_scatter(mode):
    """Quantizes BF16 KV vectors to FP8 and scatters the resulting FP8 values into the FP8 cache."""
    num_pages, B = 512, 4
    slots = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    torch.manual_seed(0)
    new_keys_bf16 = torch.rand(B, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16) * 2 - 1
    FP8_MAX = 448.0
    kv_scale = max(new_keys_bf16.float().abs().amax().item() / FP8_MAX, 1e-6)
    new_keys_fp8 = (new_keys_bf16.float() / kv_scale).to(torch.float8_e4m3fn)
    _run_and_compare(
        _index_put_single_kernel,
        [_cache(num_pages, dtype=torch.float8_e4m3fn), new_keys_fp8, slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_per_head_scatter_specific_kv_heads(mode):
    """Writes new KV values to selected heads [0, 3, 7] at the specified slots."""

    def _kernel(key_cache, slots, head_indices, new_head_keys):
        cache_flat = key_cache.view(-1, KV_HEADS, HEAD_DIM)
        rows = cache_flat[slots].clone()
        rows[:, head_indices, :] = new_head_keys
        cache_flat[slots] = rows
        return key_cache

    B, num_pages = 4, 512
    head_indices = torch.tensor([0, 3, 7], dtype=torch.int64)
    slots = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    new_head_keys = torch.full((B, 3, HEAD_DIM), 1.0, dtype=torch.bfloat16)
    _run_and_compare(
        _kernel,
        [
            torch.full(
                (num_pages, PAGE_SIZE, KV_HEADS, HEAD_DIM), 99.0, dtype=torch.bfloat16
            ),
            slots,
            head_indices,
            new_head_keys,
        ],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.bfloat16,
        torch.float8_e4m3fn,
    ],
)
@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_cache_dtype_element_size_verification(mode, dtype):
    """Verifies cache allocation element size scaling and dtype preservation under scatter."""
    num_pages, B = 512, 4
    slots = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    new_kv = torch.full((B, KV_HEADS, HEAD_DIM), 1.0, dtype=torch.float32).to(dtype)
    cache = _cache(num_pages, dtype=dtype)
    expected_elem_size = 2 if dtype == torch.bfloat16 else 1
    assert cache.element_size() == expected_elem_size
    _run_and_compare(
        _index_put_single_kernel,
        [cache, new_kv, slots],
        mode,
        eager_missing=INDEX_PUT_MISSING,
    )


# ===========================================================================
# 9. Beam Search, Slot Invalidation & Mask-Based Operations
# ===========================================================================


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        "compile",
    ],
)
def test_beam_search_copy_surviving_beam_kv_pages(mode):
    """Copies KV-cache pages from surviving parent beams to destination pages with overlapping/replicated parents."""

    def _kernel(key_flat, val_flat, dst_rows, src_rows):
        key_flat.index_copy_(0, dst_rows, key_flat[src_rows])
        val_flat.index_copy_(0, dst_rows, val_flat[src_rows])
        return key_flat, val_flat

    num_pages, num_beams = 512, 8
    key_cache, val_cache = _cache(num_pages), _cache(num_pages)
    for i in range(num_beams):
        key_cache[i], val_cache[i] = float(i + 1), float(i + 1)

    # Replicate surviving parent beams into new slots
    src_pages = torch.tensor([0, 0, 1, 2, 2, 3, 4, 4], dtype=torch.int32)
    dst_pages = torch.arange(num_beams, num_beams * 2, dtype=torch.int32)
    src_rows = (
        (src_pages.long() * PAGE_SIZE).unsqueeze(1) + torch.arange(PAGE_SIZE)
    ).reshape(-1)
    dst_rows = (
        (dst_pages.long() * PAGE_SIZE).unsqueeze(1) + torch.arange(PAGE_SIZE)
    ).reshape(-1)

    _run_and_compare(
        _kernel,
        [
            key_cache.clone().view(-1, KV_HEADS, HEAD_DIM),
            val_cache.clone().view(-1, KV_HEADS, HEAD_DIM),
            dst_rows,
            src_rows,
        ],
        mode,
        compare_args=[
            key_cache.view(-1, KV_HEADS, HEAD_DIM),
            val_cache.view(-1, KV_HEADS, HEAD_DIM),
            dst_rows,
            src_rows,
        ],
    )


@pytest.mark.parametrize(
    "N, slots_list",
    [
        (512 * PAGE_SIZE, [10, 50, 100, 200, 300, 350, 400, 450]),
        (1024 * PAGE_SIZE, [10, 20, 30, 40]),
    ],
)
@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        _compile_xfail(
            InductorError,
            "compiled index_fill_ store of a Constant is unsupported, #4472",
        ),
    ],
)
@expects_raise
def test_slot_invalidation_and_rollback(mode, N, slots_list):
    """Parametrized index_fill_ zeroing for freed pages and speculative decode rollback."""
    slots = torch.tensor(slots_list, dtype=torch.int64)
    key_init = torch.ones(N, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    val_init = torch.ones(N, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    _run_and_compare(
        _index_fill_kv_kernel,
        [key_init, val_init, slots, 0.0],
        mode,
        eager_missing=INDEX_FILL_MISSING,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        "compile",
    ],
)
def test_attention_mask_padding_fill_with_neg_inf(mode):
    """Fills attention-bias positions corresponding to per-sequence padded tokens with -inf before softmax."""

    def _kernel(attn_bias, mask):
        attn_bias.masked_fill_(mask, float("-inf"))
        return attn_bias

    B, S, seq_lens = 4, 64, [32, 16, 24, 8]
    mask = torch.zeros(B, 1, 1, S, dtype=torch.bool)
    for b, length in enumerate(seq_lens):
        mask[b, 0, 0, length:] = True
    _run_and_compare(
        _kernel, [torch.zeros(B, 1, 1, S, dtype=torch.float32), mask], mode
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_selective_scatter_padding_tokens(mode):
    """Selective scatter update writing valid non-padding token slots into the cache."""
    torch.manual_seed(42)
    N, T = 512 * PAGE_SIZE, 64
    slots = torch.arange(T, dtype=torch.int64)
    new_kv = torch.randn(T, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)
    cache = torch.zeros(N, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)

    def _kernel(cache_flat, sl, n_kv):
        cache_flat.index_put_((sl,), n_kv)
        return cache_flat

    _run_and_compare(
        _kernel, [cache, slots, new_kv], mode, eager_missing=INDEX_PUT_MISSING
    )


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_selective_scatter_thresholded_slots(mode):
    """Selective scatter update writing stride-thresholded slots into the cache."""
    N = 8192
    slots = torch.arange(1, N, 2, dtype=torch.int64)
    T_actual = slots.shape[0]
    new_kv = torch.full((T_actual, KV_HEADS, HEAD_DIM), 9.0, dtype=torch.bfloat16)
    cache = torch.full((N, KV_HEADS, HEAD_DIM), 5.0, dtype=torch.bfloat16)

    def _kernel(cache_flat, sl, n_kv):
        cache_flat.index_put_((sl,), n_kv)
        return cache_flat

    _run_and_compare(
        _kernel, [cache, slots, new_kv], mode, eager_missing=INDEX_PUT_MISSING
    )


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        "compile",
    ],
)
def test_masked_fill_boolean_eviction(mode):
    """Masked fill zeroing evicted slots in the KV cache using a boolean mask."""
    N = 512 * PAGE_SIZE
    mask = torch.zeros(N, 1, 1, dtype=torch.bool)
    mask[[10, 50, 100, 200, 300, 350, 400, 450]] = True
    cache = torch.ones(N, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16)

    def _kernel(c, m):
        c.masked_fill_(m, 0.0)
        return c

    _run_and_compare(_kernel, [cache, mask], mode)


@pytest.mark.parametrize("mode", MODES)
@expects_raise
def test_masked_fill_causal_triangular_mask(mode):
    """Masked fill applying causal triangular attention masking with -inf."""
    B, HEADS, S = 4, 32, 32
    causal_mask = torch.ones(S, S, dtype=torch.bool).triu(diagonal=1)

    def _kernel(attn_scores, m):
        attn_scores.masked_fill_(m, float("-inf"))
        return attn_scores

    _run_and_compare(
        _kernel,
        [torch.ones(B, HEADS, S, S, dtype=torch.float32), causal_mask],
        mode,
        raises=MASKED_FILL_FP32,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        "compile",
    ],
)
def test_index_select_active_kv_rows(mode):
    """Extracts active KV rows from cache using index_select."""
    torch.manual_seed(42)
    N, T = 512 * PAGE_SIZE, 64
    cache = torch.randn(N, KV_HEADS, HEAD_DIM, dtype=torch.float32).to(torch.bfloat16)
    slots = torch.arange(T, dtype=torch.int64)

    def _kernel(c, sl):
        return c.index_select(0, sl).view(-1)

    _run_and_compare(_kernel, [cache, slots], mode)


@pytest.mark.parametrize(
    "mode",
    [
        "eager",
        "compile",
    ],
)
def test_index_select_scores_above_threshold(mode):
    """Extracts attention scores above threshold using index_select on nonzero indices."""
    N = 8192
    attn_scores = torch.zeros(N, dtype=torch.float32)
    attn_scores[0::2] = 0.8
    attn_scores[1::2] = 0.2
    score_indices = (attn_scores > 0.5).nonzero(as_tuple=False).squeeze(1)

    def _kernel(scores, idx):
        return scores.index_select(0, idx)

    _run_and_compare(_kernel, [attn_scores, score_indices], mode)
