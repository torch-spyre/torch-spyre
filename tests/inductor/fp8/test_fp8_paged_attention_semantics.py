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

"""FP8 paged-attention FVT for the cache contract, writes, block tables, scales,
masking, multi-layer caches, host transfer, input dtype and for_each_tile.

These properties do not depend on the core count, so they run at CORES_SEMANTIC
only. Shared cases and helpers are in paged_attention_common.py;
the model-shape sections are in test_fp8_paged_attention_shapes.py.
"""

import os
import sys


import pytest
import torch
from utils_inductor import DEVICE, expects_raise

from torch_spyre._C import ElementArrangement, copy_tensor
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.model_utils import zeros_qfp8wt

sys.path.insert(0, os.path.dirname(__file__))
from paged_attention_common import (  # noqa: E402
    expect_known_failure,
    CORES_SEMANTIC,
    FP8,
    GEOMETRIES,
    _as_tokens,
    assert_bound,
    _columns,
    _cores,
    _fill_k_fn,
    _fp8_exact,
    _k_pages,
    _run,
    _unit,
    assert_attention,
    assert_cache_holds,
    attention_fn,
    build_k_cache,
    build_v_cache,
    decode_scores_fn,
    fill_k_cache,
    ref_scores,
)

GRANITE = GEOMETRIES["granite-8b"]
(SEMANTIC_CORES,) = CORES_SEMANTIC
BS = 128


def _granite_q(tag, batch=1):
    """FP8-exact query [B, KV, 1, D] for the Granite geometry."""
    return _fp8_exact((batch, GRANITE.kv, 1, GRANITE.d), ("q", tag))


def _filled(ids, num_blocks, tag, geo=GRANITE, block_size=BS):
    """A zeros_qfp8wt cache with FP8-exact pages written at ``ids`` on device."""
    k = _k_pages(len(ids), geo, block_size, tag)
    cache = zeros_qfp8wt((num_blocks, geo.kv, geo.d, block_size))
    fill_k_cache(cache, k, torch.tensor(ids))
    expected = torch.zeros(num_blocks, geo.kv, geo.d, block_size)
    expected[torch.tensor(ids)] = k
    return cache, expected


def _p(fvt_id, key, *values):
    """One case at CORES_SEMANTIC, id ``<key>-cores<N>`` as the shape tests."""
    return pytest.param(fvt_id, *values, id=f"{key}-cores{SEMANTIC_CORES}")


# --------------------------------------------------------------------------
# Cache allocation and layout contract
# --------------------------------------------------------------------------

_LAYOUT_CASES = [
    pytest.param((18, 8, 128, 128), id="granite-8b_bs128"),
    pytest.param((34, 8, 128, 64), id="granite-8b_bs64"),
    pytest.param((10, 8, 256, 128), id="gemma4-sliding_bs128"),
    pytest.param((18, 2, 512, 128), id="gemma4-global_bs128"),
]


class TestPagedCacheLayout:
    """zeros_qfp8wt at the model caches, and the block sizes it refuses."""

    @pytest.mark.parametrize("shape", _LAYOUT_CASES)
    def test_cache_layout(self, shape):
        """The cache is QFP8WT, [NB, KV, D, 1, BS] on device, zero."""
        cache = zeros_qfp8wt(shape)
        assert cache.dtype == FP8
        assert cache.device.type == DEVICE
        stl = cache.device_tensor_layout()
        assert stl.element_arrangement == ElementArrangement.QFP8WT
        assert list(stl.device_size) == [*shape[:-1], 1, shape[-1]]
        assert tuple(cache.shape) == shape
        assert not cache.cpu().view(torch.uint8).any()

    @expects_raise
    @pytest.mark.parametrize("block_size", [16, 32], ids=["bs16", "bs32"])
    def test_cache_rejects_block_size(self, block_size):
        """Block sizes vLLM uses (16 is its GPU default) violate N % 64.

        A design limit of the QFP8WT [2, 64] stick, not a missing feature.
        """
        with pytest.raises(
            ValueError, match=rf"N={block_size} must be divisible by 64"
        ):
            zeros_qfp8wt((18, GRANITE.kv, GRANITE.d, block_size))


# --------------------------------------------------------------------------
# Cache write path
# --------------------------------------------------------------------------


class TestPagedCacheWrite:
    """The writes a serving loop makes, other than one whole-page copy."""

    def test_index_put(self):
        """index_put_ of two QFP8WT pages into a graph input (assert_cache_holds)."""
        ids = [6, 1]
        k = _k_pages(2, GRANITE, BS, "PAWR-02")
        cache = zeros_qfp8wt((8, GRANITE.kv, GRANITE.d, BS))

        def fn(k_tokens, sk, idx, cache):
            k8 = torch.ops.spyre.quantize_weight_fp8_with_scale(
                k_tokens.permute(0, 2, 3, 1).contiguous(), sk
            )
            cache.index_put_((idx,), k8)

        with _cores(SEMANTIC_CORES):
            _run(fn, (_as_tokens(k), _unit(), torch.tensor(ids), cache))
        expected = torch.zeros(8, GRANITE.kv, GRANITE.d, BS)
        expected[torch.tensor(ids)] = k
        assert_cache_holds(cache, expected)

    @pytest.mark.skip(
        reason="device page fault (kills the process) in two index_copy_ into one "
        "QFP8WT cache plus decode reads in one graph, #7169"
    )
    def test_two_scatters_one_graph(self):
        """Two index_copy_ into one cache, then both pages read back.

        The second scatter and the reads must see the first write (#5178's
        read-after-mutation fix in the scratchpad allocator), on a QFP8WT cache.
        """
        k = _k_pages(2, GRANITE, BS, "PAWR-03")
        cache = zeros_qfp8wt((6, GRANITE.kv, GRANITE.d, BS))
        q = _granite_q("PAWR-03")
        ids = (torch.tensor([1]).int(), torch.tensor([3]).int())

        def fn(k0, k1, sk, i0, i1, cache, q, sq):
            for kt, i in ((k0, i0), (k1, i1)):
                _fill_k_fn(kt, sk, i, cache)
            return decode_scores_fn(2)(q, sq, cache, i0, i1)

        tokens = _as_tokens(k)
        with _cores(SEMANTIC_CORES):
            out = _run(
                fn,
                (tokens[:1], tokens[1:], _unit(), *ids, cache, q.half(), _unit()),
            )
        expected = torch.zeros(6, GRANITE.kv, GRANITE.d, BS)
        expected[torch.tensor([1, 3])] = k
        assert_cache_holds(cache, expected)
        assert_bound(out, *ref_scores(q, expected, torch.tensor([[1, 3]])))

    def test_fill_and_decode_one_graph(self):
        """Fill the last page and decode it in the same graph.

        #5178's end-to-end test uses page 0 only; a non-zero page index in one
        fill-and-decode graph is not covered elsewhere.
        """
        k = _k_pages(1, GRANITE, BS, "PAWR-04")
        cache = zeros_qfp8wt((6, GRANITE.kv, GRANITE.d, BS))
        q = _granite_q("PAWR-04")
        idx = torch.tensor([5]).int()

        def fn(k_tokens, sk, idx, cache, q, sq):
            _fill_k_fn(k_tokens, sk, idx, cache)
            return decode_scores_fn(1)(q, sq, cache, idx)

        with _cores(SEMANTIC_CORES):
            out = _run(fn, (_as_tokens(k), _unit(), idx, cache, q.half(), _unit()))
        expected = torch.zeros(6, GRANITE.kv, GRANITE.d, BS)
        expected[5] = k[0]
        assert_cache_holds(cache, expected)
        assert_bound(out, *ref_scores(q, expected, torch.tensor([[5]])))

    def test_v_scale_unpadded(self):
        """Per-token V scales in an unpadded [NB, BS, KV, 1] scale cache.

        #5178's end-to-end test pads this cache to 64 to keep the scatter
        stick-aligned; here it uses the sub-stick scatter #5178 added, inside a
        real decode (assert_bound, assert_attention, and the scales read back as
        written).
        """
        tag, pages = "PAWR-05", 2
        kc, bt, k_values = build_k_cache(tag, GRANITE, BS, 1, pages)
        nb = bt.numel() + 2
        used = bt.flatten()
        v = _fp8_exact((pages, BS, GRANITE.kv, GRANITE.d), ("v", tag))
        g = torch.Generator().manual_seed(5)
        sv = 2.0 ** torch.randint(-2, 3, (pages, BS, GRANITE.kv, 1), generator=g)
        vc = torch.zeros(nb, BS, GRANITE.kv, GRANITE.d, dtype=FP8).to(DEVICE)
        vs = torch.zeros(nb, BS, GRANITE.kv, 1, dtype=torch.float16).to(DEVICE)

        def fill(v, sv, idx, vc, vs):
            vc.index_copy_(0, idx, torch.ops.spyre.quantize_fp8_with_scale(v, sv))
            vs.index_copy_(0, idx, sv)

        q = _granite_q(tag)
        with _cores(SEMANTIC_CORES):
            _run(fill, ((v * sv).half(), sv.half(), used.int(), vc, vs))
            out, raw = _run(
                attention_fn(pages, v_scale_cache=True),
                (q.half(), _unit(), kc, vc, vs, *_columns(bt)),
            )
        scales = torch.zeros(nb, BS, GRANITE.kv, 1)
        scales[used.long()] = sv
        assert torch.equal(vs.cpu().float(), scales)
        assert_bound(raw, *ref_scores(q, k_values, bt))
        v_values = torch.zeros(nb, BS, GRANITE.kv, GRANITE.d)
        v_values[used.long()] = v * sv
        assert_attention(out, raw, v_values, bt)

    def test_append_token_column(self, request):
        """One decode token written into its column of a QFP8WT page.

        A token is one N column of the page, inside a [2, 64] stick. The column
        must hold the token and nothing else may change (assert_cache_holds). A
        serving loop that cannot append rewrites the whole page
        (test_page_rewrite_steps).
        """
        with expect_known_failure(request):
            token = _fp8_exact((1, GRANITE.kv, GRANITE.d, 1), ("tok", "PAWR-06"))
            cache = zeros_qfp8wt((3, GRANITE.kv, GRANITE.d, BS))
            pos = 5

            def fn(k, sk, cache):
                k8 = torch.ops.spyre.quantize_weight_fp8_with_scale(k, sk)
                cache[1:2, :, :, pos : pos + 1].copy_(k8)

            with _cores(SEMANTIC_CORES):
                _run(fn, (token.half(), _unit(), cache))
            expected = torch.zeros(3, GRANITE.kv, GRANITE.d, BS)
            expected[1, :, :, pos] = token[0, :, :, 0]
            assert_cache_holds(cache, expected)

    def test_page_rewrite_steps(self):
        """Five decode steps, each rewriting the current page whole.

        The context grows from 126 to 130 tokens, so step 3 starts a second page.
        Each step re-quantizes the page from an fp16 staging buffer, writes it with
        index_copy_ and scores the pages so far, in separately compiled graphs
        that reuse one cache (assert_cache_holds and assert_bound after every step).
        """
        page_ids = [2, 0]
        cache = zeros_qfp8wt((4, GRANITE.kv, GRANITE.d, BS))
        full = _k_pages(2, GRANITE, BS, "PAWR-07")
        q = _granite_q("PAWR-07")
        torch._dynamo.reset()
        fill = torch.compile(_fill_k_fn, dynamic=False)
        decode = {p: torch.compile(decode_scores_fn(p), dynamic=False) for p in (1, 2)}
        expected = torch.zeros(4, GRANITE.kv, GRANITE.d, BS)
        with _cores(SEMANTIC_CORES):
            for ctx in range(126, 131):
                page = (ctx - 1) // BS
                staged = full[page].clone()
                staged[..., ctx - page * BS :] = 0
                idx = torch.tensor([page_ids[page]]).int()
                fill(
                    _as_tokens(staged[None]).to(DEVICE),
                    _unit().to(DEVICE),
                    idx.to(DEVICE),
                    cache,
                )
                expected[page_ids[page]] = staged
                assert_cache_holds(cache, expected)
                pages = page + 1
                bt = torch.tensor([page_ids[:pages]]).int()
                out = decode[pages](
                    q.half().to(DEVICE),
                    _unit().to(DEVICE),
                    cache,
                    *(c.to(DEVICE) for c in _columns(bt)),
                ).cpu()
                assert_bound(out, *ref_scores(q, expected, bt))

    def test_page_rewrite_through_bmm(self):
        """Rewrite pages by reading them back through an identity scaled_bmm.

        The K store of a serving loop that keeps no fp16 staging buffer (#6808):
        gather the pages, read them out to fp16 as I @ page with scaled_bmm
        (M = head_dim, so the planner needs the gathered pages to stay QFP8WT),
        put the new tokens' columns in, re-quantize with qfp8wt and scatter the
        pages back (assert_cache_holds).
        """
        ids = [1, 3]
        cache, expected = _filled(ids, 4, "PAWR-09")
        nbw, kv, d = len(ids), GRANITE.kv, GRANITE.d
        blocks = torch.tensor(ids).int()
        token_rows = torch.tensor([5, BS + 7]).int()  # one new token per page
        k_new = _fp8_exact((len(token_rows), kv * d), ("k_new", "PAWR-09"))

        def fn(eye, s, cache, blocks, token_rows, k_new):
            i8 = torch.ops.spyre.quantize_fp8_with_scale(
                eye.expand(nbw, kv, d, d).contiguous(), s
            )
            old = torch.ops.spyre.scaled_bmm(
                i8, cache.index_select(0, blocks), out_dtype=torch.float16
            )
            rows = old.permute(0, 3, 1, 2).reshape(nbw * BS, kv * d)
            rows = rows.index_copy(0, token_rows, k_new)
            new = rows.reshape(nbw, BS, kv, d).permute(0, 2, 3, 1)
            cache.index_copy_(0, blocks, torch.ops.spyre.qfp8wt(new.contiguous()))

        eye = torch.eye(d, dtype=torch.float16)
        with _cores(SEMANTIC_CORES):
            _run(fn, (eye, _unit(), cache, blocks, token_rows, k_new.half()))
        rows = expected[blocks.long()].permute(0, 3, 1, 2).reshape(nbw * BS, kv * d)
        rows[token_rows.long()] = k_new
        expected[blocks.long()] = rows.reshape(nbw, BS, kv, d).permute(0, 2, 3, 1)
        assert_cache_holds(cache, expected)

    @pytest.mark.parametrize(
        "fvt_id",
        [_p("PAWR-08", "granite-8b")],
    )
    def test_non_contiguous_fill(self, fvt_id):
        """Fill from the permuted K view without .contiguous().

        #5178's tests add .contiguous() before quantizing, to avoid a K-inner
        layout heuristic; this checks a fill without it (assert_cache_holds).
        """
        k = _k_pages(1, GRANITE, BS, fvt_id)
        cache = zeros_qfp8wt((3, GRANITE.kv, GRANITE.d, BS))

        def fn(k_tokens, sk, idx, cache):
            k8 = torch.ops.spyre.quantize_weight_fp8_with_scale(
                k_tokens.permute(0, 2, 3, 1), sk
            )
            cache.index_copy_(0, idx, k8)

        with _cores(SEMANTIC_CORES):
            _run(fn, (_as_tokens(k), _unit(), torch.tensor([1]).int(), cache))
            expected = torch.zeros(3, GRANITE.kv, GRANITE.d, BS)
            expected[1] = k[0]
            assert_cache_holds(cache, expected)


# --------------------------------------------------------------------------
# Block table and page reuse (+ GQA forms)
# --------------------------------------------------------------------------


class TestPagedBlockTable:
    """Gather patterns that serving produces, on the QFP8WT path."""

    def test_shared_prefix(self):
        """Two sequences whose block tables both start with page 3."""
        cache, expected = _filled([3, 0, 4], 5, "PABT-01")
        qa, qb = _granite_q("PABT-01a"), _granite_q("PABT-01b")
        bta, btb = torch.tensor([[3, 0]]).int(), torch.tensor([[3, 4]]).int()

        def fn(qa, qb, sq, cache, a0, a1, b0, b1):
            dec = decode_scores_fn(2)
            return dec(qa, sq, cache, a0, a1), dec(qb, sq, cache, b0, b1)

        with _cores(SEMANTIC_CORES):
            out_a, out_b = _run(
                fn,
                (
                    qa.half(),
                    qb.half(),
                    _unit(),
                    cache,
                    *_columns(bta),
                    *_columns(btb),
                ),
            )
        assert_bound(out_a, *ref_scores(qa, expected, bta))
        assert_bound(out_b, *ref_scores(qb, expected, btb))

    def test_boundary_pages(self):
        """Block table [0, NB-1], the first and last page addresses."""
        cache, expected = _filled([0, 5], 6, "PABT-02")
        q = _granite_q("PABT-02")
        bt = torch.tensor([[0, 5]]).int()
        with _cores(SEMANTIC_CORES):
            out = _run(decode_scores_fn(2), (q.half(), _unit(), cache, *_columns(bt)))
        assert_bound(out, *ref_scores(q, expected, bt))

    @pytest.mark.parametrize(
        "fvt_id",
        [_p("PABT-03", "granite-8b_4_pages")],
    )
    def test_concat_pages_one_bmm(self, fvt_id, request):
        """Gather 4 pages at once, lay them side by side, one scaled_bmm.

        The reshape crosses the QFP8WT N-strip interleave of the gathered pages.
        """
        with expect_known_failure(request):
            ids = [4, 1, 3, 0]
            cache, expected = _filled(ids, 6, fvt_id)
            q = _granite_q(fvt_id)

            def fn(q, sq, cache, idx):
                pages = cache.index_select(0, idx)  # [P, KV, D, BS]
                p, kv, d, bs = pages.shape
                k = pages.permute(1, 2, 0, 3).reshape(1, kv, d, p * bs)
                q8 = torch.ops.spyre.quantize_fp8_with_scale(q, sq)
                return torch.ops.spyre.scaled_bmm(q8, k, out_dtype=torch.float16)

            with _cores(SEMANTIC_CORES):
                out = _run(fn, (q.half(), _unit(), cache, torch.tensor(ids).int()))
            assert_bound(out, *ref_scores(q, expected, torch.tensor([ids])))

    @pytest.mark.parametrize(
        "fvt_id,geometry,form",
        [
            _p("PABT-04", "granite-8b_expand", "granite-8b", "expand"),
            _p("PABT-05", "granite-8b_fold", "granite-8b", "fold"),
            _p("PABT-06", "gemma4-sliding_fold", "gemma4-sliding", "fold"),
            _p("PABT-07", "gemma4-global_fold", "gemma4-global", "fold"),
        ],
    )
    def test_gqa_decode(self, fvt_id, geometry, form, request):
        """All gqa query heads of a KV head against one gathered page.

        ``fold`` puts the group in M (Q [1, KV, gqa, D]); ``expand`` expands the
        page to every query head (the repeat_kv form, M = 1). Both are how a GQA
        model would score a page. The gathered page keeps the cache's QFP8WT
        arrangement, so M > 1 compiles as with a freshly quantized weight (#6808).
        """
        with expect_known_failure(request):
            geo = GEOMETRIES[geometry]
            cache, expected = _filled([2], 3, fvt_id, geo=geo)
            idx = torch.tensor([2]).int()
            if form == "fold":
                q = _fp8_exact((1, geo.kv, geo.gqa, geo.d), ("q", fvt_id))
                fn = decode_scores_fn(1)
                ref, absum = ref_scores(q, expected, idx[None])
            else:
                q = _fp8_exact((geo.kv, geo.gqa, 1, geo.d), ("q", fvt_id))

                def fn(q, sq, cache, idx):
                    page = cache.index_select(0, idx).squeeze(0).unsqueeze(1)
                    k = page.expand(geo.kv, geo.gqa, geo.d, BS)
                    q8 = torch.ops.spyre.quantize_fp8_with_scale(q, sq)
                    return torch.ops.spyre.scaled_bmm(q8, k, out_dtype=torch.float16)

                k = expected[2].unsqueeze(1)
                ref, absum = q @ k, q.abs() @ k.abs()
            with _cores(SEMANTIC_CORES):
                out = _run(fn, (q.half(), _unit(), cache, idx))
                assert_bound(out, ref, absum)


# --------------------------------------------------------------------------
# Scales through the cache
# --------------------------------------------------------------------------

# Per-page magnitudes 2**6 apart: a page scored with another page's scale is
# off by 64x or more. Powers of two keep the scaled values exact in fp16.
_PAGE_MAGNITUDES = (1.0, 2.0**6, 2.0**-6, 1.0)


class TestPagedScales:
    """Scale handling that only exists in a cache."""

    @pytest.mark.parametrize(
        "fvt_id,geometry",
        [
            _p("PASC-01", "granite-8b", "granite-8b"),
            _p("PASC-02", "gemma4-global", "gemma4-global"),
        ],
    )
    def test_per_page_scales(self, fvt_id, geometry, request):
        """Each page's sk is read from a [NB, 1, 1, 1] scale cache.

        Each page is quantized with its own scale and scored with the scale the
        same block table gathers (assert_bound, with the scale in the bound).
        """
        with expect_known_failure(request):
            geo = GEOMETRIES[geometry]
            ids = [5, 2, 0, 3]
            nb = 6
            k = _k_pages(len(ids), geo, BS, fvt_id)
            cache = zeros_qfp8wt((nb, geo.kv, geo.d, BS))
            sk = torch.zeros(nb, 1, 1, 1, dtype=torch.float16)
            q = _fp8_exact((1, geo.kv, 1, geo.d), ("q", fvt_id))
            bt = torch.tensor([ids]).int()

            def fn(q, sq, cache, skc, *cols):
                q8 = torch.ops.spyre.quantize_fp8_with_scale(q, sq)
                return torch.cat(
                    [
                        torch.ops.spyre.scaled_bmm(
                            q8, cache.index_select(0, c), out_dtype=torch.float16
                        )
                        * skc.index_select(0, c)
                        for c in cols
                    ],
                    dim=-1,
                )

            with _cores(SEMANTIC_CORES):
                torch._dynamo.reset()
                fill = torch.compile(_fill_k_fn, dynamic=False)
                for i, (page, mag) in enumerate(zip(ids, _PAGE_MAGNITUDES)):
                    fill(
                        _as_tokens(k[i : i + 1] * mag).to(DEVICE),
                        torch.tensor(mag, dtype=torch.float16).to(DEVICE),
                        torch.tensor([page]).int().to(DEVICE),
                        cache,
                    )
                    sk[page] = mag
                out = _run(fn, (q.half(), _unit(), cache, sk, *_columns(bt)))
                values = torch.zeros(nb, geo.kv, geo.d, BS)
                values[torch.tensor(ids)] = k
                ref, absum = ref_scores(q, values, bt)
                scale = torch.tensor(_PAGE_MAGNITUDES).repeat_interleave(BS)
                assert_bound(out, ref * scale, absum * scale)

    def test_per_head_q_scale(self):
        """A different per-token Q scale for each KV head's query."""
        cache, expected = _filled([1, 0], 3, "PASC-03")
        q = _granite_q("PASC-03")
        g = torch.Generator().manual_seed(3)
        sq = 2.0 ** torch.randint(-3, 4, (1, GRANITE.kv, 1, 1), generator=g).float()
        bt = torch.tensor([[1, 0]]).int()

        def fn(q, sq, cache, *cols):
            return decode_scores_fn(2)(q, sq, cache, *cols) * sq

        with _cores(SEMANTIC_CORES):
            out = _run(fn, ((q * sq).half(), sq.half(), cache, *_columns(bt)))
        ref, absum = ref_scores(q, expected, bt)
        assert_bound(out, ref * sq, absum * sq)

    @pytest.mark.parametrize(
        "fvt_id",
        [_p("PASC-04", "granite-8b")],
    )
    def test_per_token_k_scale(self, fvt_id):
        """A K scale per token (per N column of the page).

        #5178 quantizes K with one scale per page; this checks a per-column scale
        [1, 1, 1, BS] for the page, applied to the scores after the matmul.
        """
        k = _k_pages(1, GRANITE, BS, fvt_id)
        g = torch.Generator().manual_seed(4)
        sk = 2.0 ** torch.randint(-3, 4, (1, 1, 1, BS), generator=g).float()
        cache = zeros_qfp8wt((2, GRANITE.kv, GRANITE.d, BS))
        q = _granite_q(fvt_id)
        idx = torch.tensor([1]).int()

        def fn(k_tokens, sk, idx, cache, q, sq):
            k8 = torch.ops.spyre.quantize_weight_fp8_with_scale(
                k_tokens.permute(0, 2, 3, 1).contiguous(), sk
            )
            cache.index_copy_(0, idx, k8)
            return decode_scores_fn(1)(q, sq, cache, idx) * sk

        tokens = _as_tokens(k * sk)

        with _cores(SEMANTIC_CORES):
            out = _run(fn, (tokens, sk.half(), idx, cache, q.half(), _unit()))
        values = torch.zeros(2, GRANITE.kv, GRANITE.d, BS)
        values[1] = k[0]
        ref, absum = ref_scores(q, values, idx[None])
        assert_bound(out, ref * sk, absum * sk)


# --------------------------------------------------------------------------
# Masking and sliding window
# --------------------------------------------------------------------------

_STALE_V = 448.0


class TestPagedMasking:
    """Decode where the valid keys do not fill whole pages."""

    @pytest.mark.parametrize(
        "fvt_id,geometry,context,window",
        [
            _p("PAMK-01", "granite-3.3_ctx41", "granite-8b", 41, None),
            _p(
                "PAMK-02",
                "gemma4-sliding_ctx1500_win1024",
                "gemma4-sliding",
                1500,
                1024,
            ),
        ],
    )
    def test_decode_masking(self, fvt_id, geometry, context, window, request):
        """Keys outside the context or the window get probability 0.

        Invalid slots hold stale nonzero K and V = 448, so masking alone hides
        them (assert_attention). With a window the pages before it are not
        gathered, and the first gathered page is masked up to the window start.
        """
        with expect_known_failure(request):
            geo = GEOMETRIES[geometry]
            first = 0 if window is None else (context - window) // BS
            start = 0 if window is None else context - window
            pages = (context + BS - 1) // BS - first
            keys = torch.arange(first * BS, (first + pages) * BS)
            mask = ((keys < start) | (keys >= context))[None, :]
            v = _fp8_exact((pages, BS, geo.kv, geo.d), ("v", fvt_id))
            v[mask[0].reshape(pages, BS)] = _STALE_V
            with _cores(SEMANTIC_CORES):
                kc, bt, k_values = build_k_cache(fvt_id, geo, BS, 1, pages)
                vc, v_values = build_v_cache(fvt_id, geo, BS, bt, bt.numel() + 2, v)
                q = _fp8_exact((1, geo.kv, 1, geo.d), ("q", fvt_id))
                page_masks = [mask[:, p * BS : (p + 1) * BS] for p in range(pages)]
                out, raw = _run(
                    attention_fn(pages, masked=True),
                    (q.half(), _unit(), kc, vc, _unit(), *_columns(bt), *page_masks),
                )
                assert_bound(raw, *ref_scores(q, k_values, bt))
                assert_attention(out, raw, v_values, bt, mask=mask)


# --------------------------------------------------------------------------
# Multi-layer caches and persistence
# --------------------------------------------------------------------------


class TestPagedMultiLayer:
    """More than one QFP8WT cache per graph, and reuse across calls."""

    @pytest.mark.parametrize(
        "fvt_id,geometries",
        [
            _p("PAML-01", "granite-8b_2_layers", ("granite-8b", "granite-8b")),
            _p(
                "PAML-02",
                "gemma4_sliding_and_global",
                ("gemma4-sliding", "gemma4-global"),
            ),
        ],
    )
    def test_multi_layer(self, fvt_id, geometries, request):
        """Two caches filled and scored in one graph (assert_cache_holds, assert_bound).

        Each layer gets its block table as one index tensor per page, as every
        graph here does.
        """
        with expect_known_failure(request):
            geos = [GEOMETRIES[g] for g in geometries]
            ids = [[2, 0], [1, 3]]
            ks = [_k_pages(2, g, BS, (fvt_id, i)) for i, g in enumerate(geos)]
            caches = [zeros_qfp8wt((4, g.kv, g.d, BS)) for g in geos]
            qs = [
                _fp8_exact((1, g.kv, 1, g.d), ("q", fvt_id, i))
                for i, g in enumerate(geos)
            ]
            cols = [_columns(torch.tensor([i]).int()) for i in ids]

            def fn(k0, k1, sk, i0, i1, c0, c1, q0, q1, sq, *page_cols):
                out = []
                layers = (
                    (k0, i0, c0, q0, page_cols[:2]),
                    (k1, i1, c1, q1, page_cols[2:]),
                )
                for kt, i, c, q, pc in layers:
                    _fill_k_fn(kt, sk, i, c)
                    out.append(decode_scores_fn(2)(q, sq, c, *pc))
                return tuple(out)

            with _cores(SEMANTIC_CORES):
                outs = _run(
                    fn,
                    (
                        _as_tokens(ks[0]),
                        _as_tokens(ks[1]),
                        _unit(),
                        torch.tensor(ids[0]).int(),
                        torch.tensor(ids[1]).int(),
                        *caches,
                        qs[0].half(),
                        qs[1].half(),
                        _unit(),
                        *cols[0],
                        *cols[1],
                    ),
                )
                for out, k, c, q, i, g in zip(outs, ks, caches, qs, ids, geos):
                    expected = torch.zeros(4, g.kv, g.d, BS)
                    expected[torch.tensor(i)] = k
                    assert_cache_holds(c, expected)
                    assert_bound(out, *ref_scores(q, expected, torch.tensor([i])))

    def test_cache_persists(self):
        """One fill, then four calls of one compiled decode graph.

        Each call uses a different block table; the cache keeps its layout and
        contents across calls.
        """
        cache, bt0, expected = build_k_cache("PAML-03", GRANITE, BS, 1, 4)
        q = _granite_q("PAML-03")
        torch._dynamo.reset()
        decode = torch.compile(decode_scores_fn(4), dynamic=False)
        with _cores(SEMANTIC_CORES):
            for call in range(4):
                bt = bt0.roll(call, dims=1)
                out = decode(
                    q.half().to(DEVICE),
                    _unit().to(DEVICE),
                    cache,
                    *(c.to(DEVICE) for c in _columns(bt)),
                ).cpu()
                layout = cache.device_tensor_layout()
                assert layout.element_arrangement == ElementArrangement.QFP8WT
                assert_bound(out, *ref_scores(q, expected, bt))
        assert_cache_holds(cache, expected)


# --------------------------------------------------------------------------
# Host transfer of model caches
# --------------------------------------------------------------------------


def _host_cache(shape, tag):
    """FP8-exact host values and a zeros_qfp8wt cache holding them."""
    host = _fp8_exact(shape, ("host", tag)).to(FP8)
    dev = zeros_qfp8wt(shape)
    copy_tensor(host, dev, non_blocking=False)
    return host, dev


class TestPagedTransfer:
    """Host <-> device transfers of zeros_qfp8wt caches."""

    @pytest.mark.parametrize(
        "fvt_id",
        [_p("PATR-01", "granite-8b_one_page")],
    )
    def test_single_page(self, fvt_id, request):
        """A [1, KV, D, BS] cache, a page dim of extent 1.

        The transfer skips batch dims of extent 1 when it lays out the N-strip
        interleave; the host read back and a device decode must both see the
        page the host wrote.
        """
        with expect_known_failure(request):
            host, dev = _host_cache((1, GRANITE.kv, GRANITE.d, BS), fvt_id)
            assert torch.equal(dev.cpu().view(torch.uint8), host.view(torch.uint8))
            q = _granite_q(fvt_id)
            bt = torch.tensor([[0]]).int()
            with _cores(SEMANTIC_CORES):
                out = _run(decode_scores_fn(1), (q.half(), _unit(), dev, *_columns(bt)))
                assert_bound(out, *ref_scores(q, host.float(), bt))

    def test_page_range_view(self):
        """dev[1:3] reads pages 1-2, and a write to it changes only them."""
        shape = (6, GRANITE.kv, GRANITE.d, BS)
        host, dev = _host_cache(shape, "PATR-02")
        assert torch.equal(
            dev[1:3].cpu().view(torch.uint8), host[1:3].view(torch.uint8)
        )
        new = _fp8_exact((2, *shape[1:]), ("new", "PATR-02")).to(FP8)
        dev[1:3].copy_(new)
        want = host.clone()
        want[1:3] = new
        assert torch.equal(dev.cpu().view(torch.uint8), want.view(torch.uint8))

    def test_head_view(self):
        """dev[:, 7], a view strided over a non-leading batch dim."""
        host, dev = _host_cache((6, GRANITE.kv, GRANITE.d, BS), "PATR-03")
        assert torch.equal(
            dev[:, 7].cpu().view(torch.uint8), host[:, 7].view(torch.uint8)
        )

    @expects_raise
    def test_rank5_rejected(self):
        """A cache with stacked layers is rank 5; transfers take 2-4.

        TODO: a missing feature. zeros_qfp8wt allocates it, and its zero fill
        is the transfer that refuses it.
        """
        with pytest.raises(RuntimeError, match="rank 2 to 4, got 5"):
            zeros_qfp8wt((2, 6, GRANITE.kv, GRANITE.d, BS))

    @expects_raise
    def test_partial_matrix_view_rejected(self):
        """A view that does not cover whole [K, N] matrices."""
        _, dev = _host_cache((2, GRANITE.kv, GRANITE.d, BS), "PATR-05")
        with pytest.raises(
            RuntimeError,
            match=r"must cover whole \[K, N\] matrices: view is \[128, 64\], "
            r"allocation is \[128, 128\]",
        ):
            dev[0, :, :, :64].cpu()

    @expects_raise
    def test_unaligned_offset_rejected(self):
        """A view starting half-way through a [K, N] matrix."""
        _, dev = _host_cache((2, GRANITE.kv, GRANITE.d, BS), "PATR-06")
        half = GRANITE.d * BS // 2
        view = dev.as_strided(
            (1, GRANITE.kv, GRANITE.d, BS), dev.stride(), dev.storage_offset() + half
        )
        with pytest.raises(
            RuntimeError,
            match=rf"must start on a whole \[K, N\] matrix, got storage offset {half}",
        ):
            view.cpu()


# --------------------------------------------------------------------------
# Input dtype
# --------------------------------------------------------------------------


class TestPagedInputs:
    """K and Q that arrive in bf16, as both models run."""

    @pytest.mark.parametrize(
        "fvt_id",
        [_p("PAIN-01", "granite-8b_ctx512")],
    )
    def test_bf16_inputs(self, fvt_id):
        """bf16 K quantized to QFP8WT and bf16 Q quantized to QFP8CH."""
        pages = 4
        bt = torch.tensor([[3, 0, 5, 1]]).int()
        k = _k_pages(pages, GRANITE, BS, fvt_id)
        cache = zeros_qfp8wt((6, GRANITE.kv, GRANITE.d, BS))
        q = _granite_q(fvt_id)
        one = torch.tensor(1.0, dtype=torch.bfloat16)
        with _cores(SEMANTIC_CORES):
            _run(_fill_k_fn, (_as_tokens(k).bfloat16(), one, bt.flatten(), cache))
            expected = torch.zeros(6, GRANITE.kv, GRANITE.d, BS)
            expected[bt.flatten().long()] = k
            assert_cache_holds(cache, expected)
            out = _run(
                decode_scores_fn(pages), (q.bfloat16(), one, cache, *_columns(bt))
            )
            assert_bound(out, *ref_scores(q, expected, bt))


# --------------------------------------------------------------------------
# Paged attention inside for_each_tile
# --------------------------------------------------------------------------


def _page_table(block_table_row):
    """The [P, 32] int32 table a for_each_tile page loop tiles, page id at col 0.

    One stick (32 int32) per trip: the index-table layout for counted loops in
    docs/source/compiler/working_set_reduction.md.
    """
    table = torch.zeros(block_table_row.numel(), 32, dtype=torch.int32)
    table[:, 0] = block_table_row
    return table


class TestPagedForEachTile:
    """A for_each_tile loop that gathers its pages from the cache."""

    @pytest.mark.parametrize(
        "fvt_id,geometry,pages",
        [
            _p("PAFT-01", "granite-8b_ctx2048", "granite-8b", 16),
            _p("PAFT-02", "gemma4-global_ctx2048", "gemma4-global", 16),
        ],
    )
    def test_for_each_tile_cache(self, fvt_id, geometry, pages, request):
        """One page per trip, picked from the cache in the body.

        The loop tiles a [P, 32] page table; each trip reads its page id and
        index_selects the page, as the real decode kernel's page loop does. The
        scaled_bmm FVT's SBFT cases quantize a fresh weight per trip instead
        (assert_bound over the concatenated per-trip scores).
        """
        with expect_known_failure(request):
            geo = GEOMETRIES[geometry]
            with _cores(SEMANTIC_CORES):
                cache, bt, expected = build_k_cache(fvt_id, geo, BS, 1, pages)
                q = _fp8_exact((1, geo.kv, 1, geo.d), ("q", fvt_id))

                def tiled(q, sq, cache, table):
                    q8 = torch.ops.spyre.quantize_fp8_with_scale(q, sq)

                    def body(_carry, tiles):
                        row, q8_whole, cache_whole = tiles
                        page = cache_whole.index_select(0, row[0, 0:1])
                        return None, torch.ops.spyre.scaled_bmm(
                            q8_whole, page, out_dtype=torch.float16
                        )

                    _, out = for_each_tile(
                        body,
                        (table, q8, cache),
                        dims=(0, None, None),
                        tile_size=1,
                        out_dim=3,
                    )
                    return out

                out = _run(
                    tiled,
                    (q.half(), _unit(), cache, _page_table(bt[0])),
                    fullgraph=True,
                )
                assert_bound(out, *ref_scores(q, expected, bt))
