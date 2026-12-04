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

"""FP8 paged-attention FVT at model-derived shapes and core counts (Sections 2-4).

Decode Q·Kᵀ, full decode attention and prefill attention through a QFP8WT K cache
at Granite-3.3/4.1-8B-FP8 and Gemma-4-26B-A4B geometries. Work division depends
on the core count, so these run at several. Shared cases and helpers
are in paged_attention_common.py; the other sections are in
test_fp8_paged_attention_semantics.py.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from paged_attention_common import (  # noqa: E402
    expect_known_failure,
    ATTENTION,
    ATTENTION_PARAMS,
    DECODE,
    DECODE_PARAMS,
    PREFILL,
    PREFILL_PARAMS,
    assert_bound,
    _columns,
    _cores,
    _fp8_exact,
    _run,
    _unit,
    assert_attention,
    assert_cache_holds,
    attention_fn,
    build_k_cache,
    build_v_cache,
    decode_scores_fn,
    ref_scores,
)


class TestPagedAttentionShapes:
    """Sections 2-4: the paged FP8 path at model shapes and core counts."""

    @pytest.mark.parametrize("fvt_id,sencores", DECODE_PARAMS)
    def test_decode_scores(self, fvt_id, sencores, request):
        """Section 2: decode Q·Kᵀ over every page of a block table.

        The cache is filled on the device by one multi-page index_copy_ in block
        table order, read back byte-exact (C-CACHE, spare pages included), then
        each page is gathered with index_select and scored with scaled_bmm
        (C-SCORE). One query head per KV head (M = 1); see test_gqa_decode for M
        > 1.
        """
        with expect_known_failure(request):
            case = DECODE[fvt_id]
            geo = case.geo
            with _cores(sencores):
                cache, bt, k_values = build_k_cache(
                    fvt_id, geo, case.block_size, case.batch, case.pages
                )
                assert_cache_holds(cache, k_values)
                q = _fp8_exact((case.batch, geo.kv, 1, geo.d), (fvt_id, "q"))
                out = _run(
                    decode_scores_fn(case.pages),
                    (q.to(torch.float16), _unit(), cache, *_columns(bt)),
                )
                assert_bound(out, *ref_scores(q, k_values, bt))

    @pytest.mark.parametrize("fvt_id,sencores", ATTENTION_PARAMS)
    def test_decode_attention(self, fvt_id, sencores, request):
        """Section 3: decode attention, online softmax across pages, then P @ V.

        V is a QFP8CH cache [NB, BS, KV, D] filled by index_copy_ and dequantized
        per page. The raw scores must pass C-SCORE and the output C-ATTN.
        """
        with expect_known_failure(request):
            case = ATTENTION[fvt_id]
            geo = case.geo
            with _cores(sencores):
                kc, bt, k_values = build_k_cache(
                    fvt_id, geo, case.block_size, case.batch, case.pages
                )
                vc, v_values = build_v_cache(
                    fvt_id, geo, case.block_size, bt, case.num_blocks
                )
                q = _fp8_exact((case.batch, geo.kv, 1, geo.d), (fvt_id, "q"))
                out, raw = _run(
                    attention_fn(case.pages),
                    (q.to(torch.float16), _unit(), kc, vc, _unit(), *_columns(bt)),
                )
                assert_bound(raw, *ref_scores(q, k_values, bt))
                assert_attention(out, raw, v_values, bt)

    @pytest.mark.parametrize("fvt_id,sencores", PREFILL_PARAMS)
    def test_prefill_attention(self, fvt_id, sencores, request):
        """Section 4: prefill attention on the direct FP8 path, causal.

        The prompt's K is written into 128-token pages (the last one padded with
        zeros) and scored with the GQA group folded into M: Q is [B, KV, T * gqa,
        D] with row m = t * gqa + g. Row m sees keys 0..t; padded keys are
        masked. Gemma's global layers have key length 12 or 24, which a bare
        scaled_bmm cannot take as N (SBMDL-05/11); a page makes it N = 128.
        """
        with expect_known_failure(request):
            case = PREFILL[fvt_id]
            geo = case.geo
            bs, m_rows = 128, case.tokens * geo.gqa
            with _cores(sencores):
                kc, bt, k_values = build_k_cache(
                    fvt_id, geo, bs, case.batch, case.pages, tokens=case.tokens
                )
                assert_cache_holds(kc, k_values)
                # V past the prompt stays random: a masked key that leaks shows up.
                vc, v_values = build_v_cache(fvt_id, geo, bs, bt, bt.numel() + 2)
                q = _fp8_exact((case.batch, geo.kv, m_rows, geo.d), (fvt_id, "q"))
                mask = _causal_mask(case.tokens, geo.gqa, case.pages * bs)
                page_masks = [mask[:, p * bs : (p + 1) * bs] for p in range(case.pages)]
                out, raw = _run(
                    attention_fn(case.pages, masked=True),
                    (
                        q.to(torch.float16),
                        _unit(),
                        kc,
                        vc,
                        _unit(),
                        *_columns(bt),
                        *page_masks,
                    ),
                )
                assert_bound(raw, *ref_scores(q, k_values, bt))
                assert_attention(out, raw, v_values, bt, mask=mask)


def _causal_mask(tokens, gqa, keys):
    """[tokens * gqa, keys] bool, True where masked: key > t(m) or key >= tokens."""
    t = torch.arange(tokens * gqa) // gqa
    j = torch.arange(keys)
    return (j[None, :] > t[:, None]) | (j[None, :] >= tokens)
