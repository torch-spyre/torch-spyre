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

"""Shared cases and helpers for the FP8 paged-attention FVT.

The tests are split across files so that each runs as its own CI shard:
test_fp8_paged_attention_shapes.py (model-shape pipelines at several core counts),
test_fp8_paged_attention_semantics.py (everything else, at CORES_SEMANTIC) and
test_fp8_gemma4_modules.py (Gemma-4 modules with FP8 linears).

The path under test is the one #5178 enables: a K cache allocated in QFP8WT layout
with zeros_qfp8wt, filled by index_copy_ / index_put_, read by index_select through
a block table, and scored in FP8 x FP8 by spyre.scaled_bmm. V is stored as QFP8CH
and dequantized for P @ V.

tests/inductor/test_fp8_paged_attention.py (#5178) tests the same primitives at
one synthetic geometry (KV = 2, D = 128, a 4-page cache): its QFP8WT direct-matmul
tests gather one page with a one-entry index, and its multi-page gathers read a
QFP8CH cache that is dequantized to fp16. These suites run the QFP8WT path at
model geometries and several core counts, with multi-entry gathers, long block
tables, batches and whole modules, which is where the KNOWN_FAILURES entries show
up.

Geometries come from Granite-3.3/4.1-8B-FP8 (identical attention dims) and the two
Gemma-4-26B-A4B attention layer types. A K page is [KV, D, BS]: the QFP8WT [K, N]
matrix has K = head_dim and N = block size, so the token axis is N.

Decode runs one query head per KV head (M = 1). Folding the GQA group into M, or
expanding a gathered page to every query head, does not compile today (#6437);
test_gqa_decode in the semantics file records that.

Generic helpers (_cores, _fp8_exact, _assert_within_bound) come from
scaled_bmm_common, so both FP8 suites share one error bound.

Cases that fail today are listed in KNOWN_FAILURES and run as strict xfails that
also check a fragment of the error message (expect_known_failure).
"""

import math
import os
import sys
import zlib
from typing import NamedTuple

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch._inductor.exc import InductorError
from utils_inductor import DEVICE

sys.path.insert(0, os.path.dirname(__file__))
from scaled_bmm_common import (  # noqa: E402
    ACC_ULPS,
    FP8,
    FP16_OUTPUT_FLOOR,
    _expect_known_failure,
    _assert_within_bound,
    _cores,
    _fp8_exact,
    _KnownFailure,
)

from torch_spyre.model_utils import zeros_qfp8wt  # noqa: E402

__all__ = [
    "ACC_ULPS",
    "FP8",
    "FP16_OUTPUT_FLOOR",
    "_assert_within_bound",
    "_cores",
    "_fp8_exact",
]

# --------------------------------------------------------------------------
# Known failures
# --------------------------------------------------------------------------

_OUTSIDE_BOUND = "elements outside"
_NO_DIM_MAPPING = "Could not find any suitable dimension mapping"
_STICK_MULTIPLE = "Expect parameter value is multiple of stick size"
_NO_CANDIDATE = "There must be at least one valid candidate"
_SPLATTING = "No system in place for splatting of data formats with <16b"
# Both errors below have an empty message, so the fragment comes from the
# traceback: the function that raises StopIteration, and the failing assert.
_PLANNER = "_cost_model_matmul_planner"
_C_IN_SIZE_ASSERT = "len(c_in_size) == len(projected_dim_order)"

_ISSUE_6914 = (
    "#6914: [fp8] paged attention: scaled_bmm on a QFP8WT page gathered with "
    "index_select returns wrong values for head_dim > 128"
)
_ISSUE_6917 = (
    "#6917: [fp8] paged attention: scaled_bmm on QFP8WT pages gathered with a "
    "multi-entry index, or from a one-page cache, fails in dbo-opt"
)
_ISSUE_6918 = (
    "#6918: [fp8] _scaled_mm fails in dbo-opt when N is not a multiple of 128 "
    "and the core count is high"
)
_ISSUE_6437 = (
    "#6437: [fp8] scaled_bmm: StopIteration in _cost_model_matmul_planner "
    "(no QFP8WT input)"
)
_ISSUE_2831 = (
    "#2831: FP8 _scaled_mm fails for K not a multiple of 128 "
    "(down_proj K = 2112, expert down_proj K = 704)"
)

# Cases that fail today, each tied to the open issue that records it. Run through
# expect_known_failure: a strict xfail with ``raises`` that also checks ``match``
# against the error, so a case that starts failing for another reason fails the
# run (StaleKnownFailure) instead of xfailing under the wrong issue. Patterns are
# matched against the pytest case id; the first matching entry wins, so narrower
# patterns come first. When an issue is fixed, remove its entries.
KNOWN_FAILURES = [
    # Issue #6914: wrong scores, no error.
    _KnownFailure(
        "test_decode_scores",
        r"gemma4-sliding_b1_ctx1024_bs64-cores(1|3)",
        AssertionError,
        _OUTSIDE_BOUND,
        "Unstable: " + _ISSUE_6914 + " (with 64-token pages at 1 and 3 cores, only "
        "after an earlier program has run on the card)",
        strict=False,
    ),
    _KnownFailure(
        "test_decode_scores",
        r"gemma4-(sliding_b1_ctx1024_bs(128|64)-cores32"
        r"|global_b1_ctx2048_bs128-cores(16|32))",
        AssertionError,
        _OUTSIDE_BOUND,
        _ISSUE_6914,
    ),
    _KnownFailure(
        "test_decode_attention",
        r"gemma4-(sliding|global)_b1_ctx512_bs128-cores32",
        AssertionError,
        _OUTSIDE_BOUND,
        _ISSUE_6914,
    ),
    _KnownFailure(
        "test_per_page_scales",
        r"gemma4-global-cores32",
        AssertionError,
        _OUTSIDE_BOUND,
        _ISSUE_6914,
    ),
    _KnownFailure(
        "test_decode_masking",
        r"gemma4-sliding_ctx1500_win1024-cores32",
        AssertionError,
        _OUTSIDE_BOUND,
        _ISSUE_6914,
    ),
    _KnownFailure(
        "test_multi_layer",
        r"gemma4_sliding_and_global-cores32",
        AssertionError,
        _OUTSIDE_BOUND,
        _ISSUE_6914,
    ),
    _KnownFailure(
        "test_for_each_tile_cache",
        r"gemma4-global_ctx2048-cores32",
        AssertionError,
        _OUTSIDE_BOUND,
        _ISSUE_6914,
    ),
    # Issue #6917: dbo-opt failure on a multi-entry gather or a one-page cache.
    _KnownFailure(
        "test_decode_scores",
        r"granite-8b_b4_ctx64_bs128-cores32",
        InductorError,
        _STICK_MULTIPLE,
        _ISSUE_6917,
    ),
    _KnownFailure(
        "test_decode_scores",
        r"granite-8b_b4_ctx(64|512|2048)_bs128-cores\d+",
        InductorError,
        _NO_DIM_MAPPING,
        _ISSUE_6917,
    ),
    _KnownFailure(
        "test_decode_attention",
        r"granite-8b_b4_ctx512_bs128-cores\d+",
        InductorError,
        _NO_DIM_MAPPING,
        _ISSUE_6917,
    ),
    _KnownFailure(
        "test_concat_pages_one_bmm",
        r"granite-8b_4_pages-cores32",
        InductorError,
        _NO_DIM_MAPPING,
        _ISSUE_6917,
    ),
    _KnownFailure(
        "test_single_page",
        r"granite-8b_one_page-cores32",
        InductorError,
        _STICK_MULTIPLE,
        _ISSUE_6917,
    ),
    # Issue #6918: _scaled_mm with N = 2112 at 32 cores.
    _KnownFailure(
        "test_fp8_linear_module",
        r"gate_up_proj-decode-cores32",
        InductorError,
        _NO_CANDIDATE,
        _ISSUE_6918,
    ),
    _KnownFailure(
        "test_fp8_gemma4_module",
        r"mlp_l0-decode-cores32",
        InductorError,
        _NO_CANDIDATE,
        _ISSUE_6918 + " (fails on gate_proj, the first Linear)",
    ),
    # Existing issues.
    _KnownFailure(
        "test_prefill_attention",
        r".*",
        InductorError,
        _PLANNER,
        _ISSUE_6437 + ", here for M > 1 against a gathered page",
    ),
    _KnownFailure(
        "test_gqa_decode",
        r".*",
        InductorError,
        _PLANNER,
        _ISSUE_6437 + ", here for M > 1 against a gathered page",
    ),
    _KnownFailure(
        "test_fp8_linear_module",
        r"down_proj-prefill-cores\d+",
        InductorError,
        _PLANNER,
        _ISSUE_6437 + ", here for _scaled_mm with an unaligned K; " + _ISSUE_2831,
    ),
    _KnownFailure(
        "test_fp8_linear_module",
        r"down_proj-decode-cores\d+",
        InductorError,
        _SPLATTING,
        _ISSUE_2831,
    ),
    _KnownFailure(
        "test_fp8_gemma4_module",
        r"(mlp|experts)_l0-prefill-cores\d+",
        InductorError,
        _PLANNER,
        _ISSUE_6437
        + ", here for _scaled_mm with an unaligned K; "
        + _ISSUE_2831
        + " (fails on down_proj)",
    ),
    _KnownFailure(
        "test_fp8_gemma4_module",
        r"mlp_l0-decode-cores1|experts_l0-decode-cores\d+",
        InductorError,
        _SPLATTING,
        _ISSUE_2831 + " (fails on down_proj)",
    ),
    _KnownFailure(
        "test_fp8_gemma4_module",
        r"decoder_l(0|5)-(prefill|decode)-cores1",
        BackendCompilerFailed,
        "splits across 1 cores",
        "The router's topk(k=8) cannot run on one core: topk allows at most 4 "
        "results per core (TOPK_MAX_K_PER_CORE), and spyre_topk rejects it at "
        "trace time. With more cores it compiles and reaches #3732 (the entry below)",
    ),
    _KnownFailure(
        "test_fp8_gemma4_module",
        r"(attn|decoder)_l(0|5)-(prefill|decode)-cores\d+",
        InductorError,
        _C_IN_SIZE_ASSERT,
        "#3732: propagate_layouts asserts len(c_in_size) == len(projected_dim_order) "
        "for quantize_fp8_with_scale after the [1, 16, T, 256] -> [1, T, 4096] "
        "reshape before o_proj",
    ),
    _KnownFailure(
        "test_fp8_gemma4_module",
        r"attn_l(0|5)_fp8_cache-decode-cores\d+",
        InductorError,
        _C_IN_SIZE_ASSERT,
        "#3732: propagate_layouts asserts len(c_in_size) == len(projected_dim_order) "
        "for quantize_fp8_with_scale after the reshape before o_proj (attention "
        "with the FP8 KV cache; the cat followed by a dtype cast, #6263, now lowers)",
    ),
    _KnownFailure(
        "test_append_token_column",
        r"",
        InductorError,
        "no mechanism to resolve stick incompatibility",
        "#5216: writing one token into a QFP8WT page column fails with no mechanism "
        "to resolve stick incompatibility",
    ),
]


def expect_known_failure(request):
    """Run the body as an xfail if a KNOWN_FAILURES entry matches this case.

    The shared scaled_bmm_common helper, reading this suite's table.
    """
    return _expect_known_failure(request, KNOWN_FAILURES)


CORES_BASE = (1, 32)
# Production default; the semantic (non-shape) tests run here only.
CORES_SEMANTIC = (32,)

UNIT = 1.0
# A power-of-two stand-in for 1/sqrt(head_dim), so the score scaling is exact in
# fp16 and the attention reference does not depend on its rounding.
ATTN_SCALE = 2.0**-4


class Geometry(NamedTuple):
    """One attention layer type: KV heads, query heads per KV head, head dim."""

    kv: int
    gqa: int
    d: int


GEOMETRIES = {
    # Granite-3.3-8B-Instruct-FP8 and Granite-4.1-8B-FP8: H=32, KV=8, D=128.
    "granite-8b": Geometry(8, 4, 128),
    # Gemma-4-26B-A4B sliding layers: H=16, KV=8, D=256, window 1024.
    "gemma4-sliding": Geometry(8, 2, 256),
    # Gemma-4-26B-A4B global layers: H=16, KV=2, D=512.
    "gemma4-global": Geometry(2, 8, 512),
}


class DecodeCase(NamedTuple):
    """A decode shape: B sequences of ``context`` tokens in ``block_size`` pages."""

    fvt_id: str
    key: str
    geometry: str
    batch: int
    context: int
    block_size: int
    cores: tuple
    source: str  # the scaled_bmm FVT case the shape comes from

    @property
    def geo(self):
        return GEOMETRIES[self.geometry]

    @property
    def pages(self):
        return math.ceil(self.context / self.block_size)

    @property
    def num_blocks(self):
        # Two spare pages that no block table references: they must stay untouched.
        return self.batch * self.pages + 2


# Decode QK^T through the paged cache.
DECODE_CASES = [
    DecodeCase(
        "PADQ-01",
        "granite-8b_b1_ctx64_bs64",
        "granite-8b",
        1,
        64,
        64,
        (1, 7, 8, 32),
        "SBDEC-01",
    ),
    DecodeCase(
        "PADQ-02",
        "granite-8b_b1_ctx512_bs128",
        "granite-8b",
        1,
        512,
        128,
        (1, 4, 7, 32),
        "SBDEC-03",
    ),
    DecodeCase(
        "PADQ-03",
        "granite-8b_b1_ctx2048_bs128",
        "granite-8b",
        1,
        2048,
        128,
        (1, 7, 8, 32),
        "SBDEC-05",
    ),
    DecodeCase(
        "PADQ-04",
        "granite-8b_b4_ctx64_bs128",
        "granite-8b",
        4,
        64,
        128,
        (1, 3, 4, 32),
        "SBDEC-07",
    ),
    DecodeCase(
        "PADQ-05",
        "granite-8b_b4_ctx512_bs128",
        "granite-8b",
        4,
        512,
        128,
        (1, 7, 16, 32),
        "SBDEC-09",
    ),
    DecodeCase(
        "PADQ-06",
        "granite-8b_b4_ctx2048_bs128",
        "granite-8b",
        4,
        2048,
        128,
        (1, 7, 8, 32),
        "SBDEC-11",
    ),
    DecodeCase(
        "PADQ-07",
        "gemma4-sliding_b1_ctx1024_bs128",
        "gemma4-sliding",
        1,
        1024,
        128,
        (1, 7, 8, 32),
        "SBDEC-15",
    ),
    DecodeCase(
        "PADQ-08",
        "gemma4-sliding_b1_ctx1024_bs64",
        "gemma4-sliding",
        1,
        1024,
        64,
        (1, 3, 8, 32),
        "SBDEC-15",
    ),
    DecodeCase(
        "PADQ-09",
        "gemma4-global_b1_ctx2048_bs128",
        "gemma4-global",
        1,
        2048,
        128,
        (1, 3, 16, 32),
        "SBDEC-13",
    ),
]

DECODE = {c.fvt_id: c for c in DECODE_CASES}

# Full decode attention. The online softmax is unrolled per page and
# compile time grows with the page count (about 110 s for 16 pages), so these run
# 4 pages per sequence; test_decode_scores covers the full contexts.
ATTENTION_CASES = [
    DecodeCase(
        "PADA-01",
        "granite-8b_b1_ctx512_bs128",
        "granite-8b",
        1,
        512,
        128,
        CORES_BASE,
        "SBDEC-03",
    ),
    DecodeCase(
        "PADA-02",
        "granite-8b_b4_ctx512_bs128",
        "granite-8b",
        4,
        512,
        128,
        CORES_BASE,
        "SBDEC-09",
    ),
    DecodeCase(
        "PADA-03",
        "gemma4-sliding_b1_ctx512_bs128",
        "gemma4-sliding",
        1,
        512,
        128,
        CORES_BASE,
        "SBDEC-15",
    ),
    DecodeCase(
        "PADA-04",
        "gemma4-global_b1_ctx512_bs128",
        "gemma4-global",
        1,
        512,
        128,
        CORES_BASE,
        "SBDEC-13",
    ),
]

ATTENTION = {c.fvt_id: c for c in ATTENTION_CASES}


class PrefillCase(NamedTuple):
    """A prompt of ``tokens`` tokens per sequence, written into 128-token pages."""

    fvt_id: str
    key: str
    geometry: str
    batch: int
    tokens: int
    cores: tuple
    source: str

    @property
    def geo(self):
        return GEOMETRIES[self.geometry]

    @property
    def pages(self):
        return math.ceil(self.tokens / 128)


# Prefill on the direct FP8 path. M = tokens * gqa (row m = t*gqa + g).
PREFILL_CASES = [
    PrefillCase(
        "PAPF-01", "granite-3.3_t41", "granite-8b", 1, 41, CORES_BASE, "SBMDL-01"
    ),
    PrefillCase(
        "PAPF-02", "granite-4.1_t29", "granite-8b", 1, 29, CORES_BASE, "SBMDL-03"
    ),
    PrefillCase(
        "PAPF-03", "granite-8b_b2_t128", "granite-8b", 2, 128, CORES_BASE, "SBQK-03"
    ),
    PrefillCase(
        "PAPF-04", "granite-8b_b2_t512", "granite-8b", 2, 512, CORES_BASE, "SBQK-04"
    ),
    PrefillCase(
        "PAPF-05",
        "gemma4-sliding_t12",
        "gemma4-sliding",
        1,
        12,
        (1, 3, 8, 32),
        "SBMDL-07",
    ),
    PrefillCase(
        "PAPF-06",
        "gemma4-sliding_t24",
        "gemma4-sliding",
        1,
        24,
        (1, 3, 8, 32),
        "SBMDL-09",
    ),
    PrefillCase(
        "PAPF-07",
        "gemma4-global_t12",
        "gemma4-global",
        1,
        12,
        (1, 3, 16, 32),
        "SBMDL-05",
    ),
    PrefillCase(
        "PAPF-08",
        "gemma4-global_t24",
        "gemma4-global",
        1,
        24,
        (1, 3, 16, 32),
        "SBMDL-11",
    ),
]

PREFILL = {c.fvt_id: c for c in PREFILL_CASES}


# --------------------------------------------------------------------------
# Running graphs
# --------------------------------------------------------------------------


def _to_cpu(x):
    if isinstance(x, (tuple, list)):
        return type(x)(_to_cpu(t) for t in x)
    return x.cpu() if isinstance(x, torch.Tensor) else x


def _run(fn, args, fullgraph=False):
    """Compile ``fn`` with static shapes, run it on Spyre and return CPU results.

    Tensor arguments already on the device (the caches) are passed as they are,
    so in-place writes land in them. The full Dynamo reset keeps one case from
    reusing another case's graph.
    """
    torch._dynamo.reset()
    torch._inductor.codecache.FxGraphCache.clear()
    dev_args = [
        a.to(DEVICE) if isinstance(a, torch.Tensor) and a.device.type == "cpu" else a
        for a in args
    ]
    compiled = torch.compile(fn, dynamic=False, fullgraph=fullgraph)
    return _to_cpu(compiled(*dev_args))


# --------------------------------------------------------------------------
# Caches and block tables
# --------------------------------------------------------------------------


def _seed(*tag):
    return zlib.crc32(repr(tag).encode())


def _page_ids(num_blocks, used, tag):
    """A fixed permutation of the page ids; the first ``used`` are handed out.

    The block table is out of order, so a gather that reads the wrong page, or
    pages in storage order, gives the wrong scores.
    """
    g = torch.Generator().manual_seed(_seed("pages", tag))
    return torch.randperm(num_blocks, generator=g)[:used]


def _block_table(batch, pages, num_blocks, tag):
    """Block table [B, P] (int32) of distinct page ids."""
    return _page_ids(num_blocks, batch * pages, tag).reshape(batch, pages).int()


def _columns(block_table):
    """One [B] index tensor per page position.

    The graphs take the block table already split by column. Slicing a column
    out of a [B, P] table inside the graph fails for an fp16 cache too
    ("restickify op_spec has 3 args"), so it is not an FP8 property and is left
    to the indirect-access suites.
    """
    return tuple(block_table[:, p].contiguous() for p in range(block_table.shape[1]))


def _k_pages(num, geo, block_size, tag):
    """FP8-exact K pages [num, KV, D, BS] (as fp32), the QFP8WT matrices."""
    return _fp8_exact((num, geo.kv, geo.d, block_size), ("k", tag))


def _as_tokens(k_pages):
    """[n, KV, D, BS] pages -> the token-major [n, BS, KV, D] the model produces."""
    return k_pages.permute(0, 3, 1, 2).contiguous().to(torch.float16)


def _fill_k_fn(k_tokens, sk, idx, cache):
    """Quantize token-major K pages as QFP8WT and scatter them into the cache."""
    k8 = torch.ops.spyre.quantize_weight_fp8_with_scale(
        k_tokens.permute(0, 2, 3, 1).contiguous(), sk
    )
    cache.index_copy_(0, idx, k8)


def _fill_v_fn(v_tokens, sv, idx, cache):
    """Quantize token-major V pages [n, BS, KV, D] as QFP8CH and scatter them."""
    cache.index_copy_(0, idx, torch.ops.spyre.quantize_fp8_with_scale(v_tokens, sv))


def _unit():
    return torch.tensor(UNIT, dtype=torch.float16)


def fill_k_cache(cache, k_pages, page_ids):
    """Write ``k_pages`` [n, KV, D, BS] into ``cache`` at ``page_ids`` on device."""
    _run(_fill_k_fn, (_as_tokens(k_pages), _unit(), page_ids.int(), cache))


def assert_cache_holds(cache, expected):
    """The device cache reads back byte-equal to ``expected`` (fp32).

    ``expected`` holds FP8-exact values, so the CPU FP8 cast is the exact
    quantization the device must have produced.
    """
    host = cache.cpu().view(torch.uint8)
    want = expected.to(FP8).view(torch.uint8)
    assert host.shape == want.shape, f"{tuple(host.shape)} != {tuple(want.shape)}"
    diff = (host != want).flatten(1).any(dim=1).nonzero().flatten().tolist()
    assert not diff, f"cache pages {diff} differ from the bytes written"


def build_k_cache(case_tag, geo, block_size, batch, pages, spare=2, tokens=None):
    """A zeros_qfp8wt K cache, filled on the device through a block table.

    With ``tokens``, each sequence's keys at positions >= ``tokens`` are zero,
    as a prompt that ends inside its last page is padded.

    Returns (cache, block_table [B, P], expected cache contents as fp32).
    """
    num_blocks = batch * pages + spare
    bt = _block_table(batch, pages, num_blocks, case_tag)
    k = _k_pages(batch * pages, geo, block_size, case_tag)
    if tokens is not None:
        for i in range(batch * pages):
            keep = min(max(tokens - (i % pages) * block_size, 0), block_size)
            k[i, ..., keep:] = 0
    cache = zeros_qfp8wt((num_blocks, geo.kv, geo.d, block_size))
    fill_k_cache(cache, k, bt.flatten())
    expected = torch.zeros(num_blocks, geo.kv, geo.d, block_size)
    expected[bt.flatten().long()] = k
    return cache, bt, expected


def build_v_cache(case_tag, geo, block_size, block_table, num_blocks, values=None):
    """A QFP8CH V cache [NB, BS, KV, D] filled on the device; returns (cache, v).

    ``values`` ([used pages, BS, KV, D], FP8-exact) replaces the random pages.
    The write always goes through quantize_fp8_with_scale on the device: QFP8CH
    bytes are not plain FP8 host bytes, so a host copy into this cache would not
    be read back as written. ``v`` is the fp32 cache content the reference uses.
    """
    used = block_table.flatten()
    v = values
    if v is None:
        v = _fp8_exact((used.numel(), block_size, geo.kv, geo.d), ("v", case_tag))
    cache = torch.zeros(num_blocks, block_size, geo.kv, geo.d, dtype=FP8).to(DEVICE)
    _run(_fill_v_fn, (v.to(torch.float16), _unit(), used.int(), cache))
    full = torch.zeros(num_blocks, block_size, geo.kv, geo.d)
    full[used.long()] = v
    return cache, full


# --------------------------------------------------------------------------
# Decode graphs and references
# --------------------------------------------------------------------------


def decode_scores_fn(pages):
    """Q [B, KV, M, D] against each page of the block table; scores concatenated."""

    def fn(q, sq, cache, *cols):
        q8 = torch.ops.spyre.quantize_fp8_with_scale(q, sq)
        return torch.cat(
            [
                torch.ops.spyre.scaled_bmm(
                    q8, cache.index_select(0, cols[p]), out_dtype=torch.float16
                )
                for p in range(pages)
            ],
            dim=-1,
        )

    return fn


def ref_scores(q, k_cache_values, block_table):
    """CPU scores and sum|ab| for Q [B, KV, M, D] over the block table's pages."""
    pages = k_cache_values[block_table.long()]  # [B, P, KV, D, BS]
    ref = torch.cat([q @ pages[:, p] for p in range(pages.shape[1])], dim=-1)
    absum = torch.cat(
        [q.abs() @ pages[:, p].abs() for p in range(pages.shape[1])], dim=-1
    )
    return ref, absum


def attention_fn(pages, v_scale_cache=False, masked=False):
    """Decode or prefill attention over the pages, with online softmax.

    Returns (output [B, KV, M, D], raw scores [B, KV, M, P * BS]). The raw scores
    are returned so assert_bound judges them and assert_attention can start
    from them.
    """

    def fn(q, sq, kc, vc, vs, *rest):
        cols = rest[:pages]
        masks = rest[pages:]
        q8 = torch.ops.spyre.quantize_fp8_with_scale(q, sq)
        scores = []
        m = acc = den = None
        for p in range(pages):
            raw = torch.ops.spyre.scaled_bmm(
                q8, kc.index_select(0, cols[p]), out_dtype=torch.float16
            )
            scores.append(raw)
            x = raw * ATTN_SCALE
            if masked:
                x = x.masked_fill(masks[p], float("-inf"))
            scale = vs.index_select(0, cols[p]) if v_scale_cache else vs
            v = torch.ops.spyre.dequantize_fp8_with_scale(
                vc.index_select(0, cols[p]), scale
            ).permute(0, 2, 1, 3)  # [B, KV, BS, D]
            mp = x.amax(dim=-1, keepdim=True)
            if m is None:
                m = mp
                e = torch.exp(x - m)
                den = e.sum(dim=-1, keepdim=True)
                acc = e @ v
            else:
                m_new = torch.maximum(m, mp)
                alpha = torch.exp(m - m_new)
                e = torch.exp(x - m_new)
                den = den * alpha + e.sum(dim=-1, keepdim=True)
                acc = acc * alpha + e @ v
                m = m_new
        return acc / den, torch.cat(scores, dim=-1)

    return fn


def assert_bound(out, ref, absum, dtype=torch.float16):
    """The matmul check: shape and dtype, then every element within the bound.

    ``_assert_within_bound`` (the scaled_bmm FVT's check) asserts the shape and the
    element-wise bound ``ACC_ULPS * u * sum|ab| + floor``; a NaN or Inf fails it.
    """
    assert out.dtype == dtype, f"output dtype {out.dtype}, expected {dtype}"
    _assert_within_bound(out, ref, absum, dtype)


def assert_attention(out, raw_scores, v_values, block_table, mask=None):
    """Check ``out`` against softmax of the device's own scores times V.

    Starting from the device scores keeps a score error from being judged twice
    (assert_bound already bounds it). Bound: ACC_ULPS * u * sum_j p_j |v_j| + floor.
    A masked key that leaks into the output fails it, since v carries values up
    to 448 there.
    """
    x = raw_scores.float() * ATTN_SCALE
    if mask is not None:
        x = x.masked_fill(mask, float("-inf"))
    p = torch.softmax(x, dim=-1)
    pages = v_values[block_table.long()]  # [B, P, BS, KV, D]
    v = torch.cat([pages[:, i] for i in range(pages.shape[1])], dim=1)
    v = v.permute(0, 2, 1, 3)  # [B, KV, P*BS, D]
    ref = p @ v
    absum = p @ v.abs()
    assert_bound(out, ref, absum)


def params(table, ids, cores=None):
    """pytest params for each case id x its core counts (or ``cores`` if given)."""
    return [
        pytest.param(i, n, id=f"{table[i].key}-cores{n}")
        for i in ids
        for n in (cores or table[i].cores)
    ]


DECODE_PARAMS = params(DECODE, list(DECODE))
ATTENTION_PARAMS = params(ATTENTION, list(ATTENTION))
PREFILL_PARAMS = params(PREFILL, list(PREFILL))
