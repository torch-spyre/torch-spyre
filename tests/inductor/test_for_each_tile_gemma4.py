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

"""for_each_tile on Gemma 4 26B-A4B shapes.

Every positive case wraps a ``google/gemma-4-26b-a4b`` op, at its real shape and
a 2048-token prefill, in an explicit ``for_each_tile`` call, compiles it for the
Spyre device and checks two things:

* the loop formed: the generated source has a ``LoopSpec`` whose ``count`` is the
  expected trip count, so a silently untiled compile cannot pass;
* the numbers: the device output against an untiled fp32 CPU reference.

Most cases sweep the valid tile sizes, one test per size, named
``<scenario>_tile<N>``.

``[1, 2048, ...]`` activations are tiled along the sequence, dim 1. GELU's input
is the ``[1, 2048, 2112]`` gate output. RoPE rotates each head, so its input is Q
as ``[1, 2048, 16, head_dim]``, and the cos/sin tables are tiled along the
sequence with it.
"""

import functools
import sys
import unittest
from unittest import mock

import pytest
import regex as re
import torch
import torch.nn.functional as F
from torch._dynamo.exc import BackendCompilerFailed
from torch._inductor.exc import InductorError
from torch._inductor.utils import run_and_get_code

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor import config
from torch_spyre._inductor.wsr.for_each_tile import Gather, for_each_tile
from torch_spyre.constants import DEVICE_NAME

from utils_inductor import cached_randn, dl16_round, expects_raise

_decompositions = sys.modules["torch_spyre._inductor.decompositions"]


# ---------------------------------------------------------------------------
# google/gemma-4-26b-a4b text config
# ---------------------------------------------------------------------------

SEQ = 2048  # prefill length
HIDDEN = 2816
VOCAB = 262144
NUM_HEADS = 16
# Sliding-attention layers (25 of 30).
HEAD_DIM = 256
NUM_KV_HEADS = 8
SLIDING_WINDOW = 1024
SLIDING_ROPE_THETA = 10_000.0
# Full-attention override layers 5, 11, 17, 23, 29: K doubles as V
# (attention_k_eq_v), proportional RoPE over a quarter of the head.
GLOBAL_HEAD_DIM = 512
NUM_GLOBAL_KV_HEADS = 2
GLOBAL_ROPE_THETA = 1_000_000.0
GLOBAL_PARTIAL_ROTARY = 0.25
MAX_POSITIONS = 262144
DENSE_INTERMEDIATE = 2112
EXPERTS = 128
TOP_K = 8
MOE_INTERMEDIATE = 704
GATE_UP = 2 * MOE_INTERMEDIATE
RMS_EPS = 1e-6

# Tile sizes swept: powers of two up to 1024 for the 2048-long sequence
# axis, and every divisor up to the 256MB-per-core boundary for the others.
SEQ_TILES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
VOCAB_TILES = tuple(2**i for i in range(16))  # 1 .. 32768
GATE_UP_N_TILES = (1, 2, 4, 8, 11, 16, 22, 32, 44, 64, 88, 128, 176, 352)
DOWN_N_TILES = (1, 2, 4, 8, 11, 16, 22, 32, 44, 64, 88, 128, 176, 256, 352, 704, 1408)
DOWN_K_TILES = (1, 2, 4, 8, 11, 16, 22, 32, 44, 64, 88, 176, 352)
KV_CACHE_TILES = tuple(2**i for i in range(17))  # 1 .. 65536
# The nested inner loop tiles the output's stick axis, so its tile must be whole
# sticks: 64 and 128 are the stick-aligned divisors of 1408
# under the span limit.
NESTED_INNER_TILES = (64, 128)

# atol = rtol = 0.1 at fp16. Weights are scaled by fan_in**-0.5 and
# activations are unit normal, so every output here is O(1); at that magnitude
# 0.1 is about 25 dl16 steps, room for fp16 output rounding plus a K-long fp32
# accumulation, and far below the error of a wrong or stale tile.
ATOL = 0.1
RTOL = 0.1


def _known_failure(reason, strict=True, raises=InductorError):
    return pytest.mark.xfail(strict=strict, raises=raises, reason=reason)


WEIGHT_COPY_SPAN = _known_failure(
    "#6882: the whole-weight copy exceeds the 256 MB per-core span"
)
OUT_DIM_STACK_SPAN = _known_failure(
    "#7448: the stacked out_dim result exceeds the 256 MB per-core span"
)
PER_TRIP_OUTPUT_SPAN = _known_failure(
    "#7449: the per-trip expert output tile exceeds the 256 MB per-core span"
)
BMM_OUTPUT_STICK = _known_failure(
    "#7450: batchmatmul stick constraint violated on the N-tiled expert bank"
)
SPLIT_K_NEGATIVE_PAD = _known_failure(
    "#7451: insert_bmm_padding computes a negative pad for the K-tiled matmul"
)
NESTED_ARG_CARDINALITY = _known_failure(
    "#7452: nested read-copy elision changes the inner_fn argument cardinality"
)
CPSAT_TABLE_OVERFLOW = _known_failure(
    "#7453: CP-SAT table lowering overflows 2^50 on the gathered MoE block"
)
GATHER_LOOP_MEMBER = _known_failure(
    "#7454: lower_loop_tiling overwrites a loop_member on the embedding gather"
)
DBO_OPT_TIMEOUT = _known_failure(
    "#7455: dbo-opt can exceed the 60 s backend compile timeout",
    strict=False,
    raises=BackendCompilerFailed,
)


# ---------------------------------------------------------------------------
# Inputs. Cached: every tile size of a scenario reads the same tensors and
# reference. Callers never mutate them.
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _weight(shape, seed):
    """fp16 weight contracted over its last dim, scaled so outputs are O(1)."""
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=gen) * shape[-1] ** -0.5).to(torch.float16)


@functools.lru_cache(maxsize=None)
def _norm_weight(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return (1 + 0.1 * torch.randn(n, generator=gen)).to(torch.float16)


def _act(shape, seed=0):
    return cached_randn(tuple(shape), differentiation=seed)


def _linear_ref(x, w):
    """x @ w.T as the device computes it: dl16 operands, fp32 accumulation."""
    return dl16_round(x.float()) @ dl16_round(w.float()).transpose(-1, -2)


def _rms_norm_ref(x, w):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + RMS_EPS) * w.float()


def _rope_tables(head_dim, theta, fraction):
    """Gemma4TextRotaryEmbedding's cos/sin for positions 0..SEQ-1, [SEQ, head_dim].

    Proportional RoPE (the override layers) gives the first ``fraction *
    head_dim / 2`` frequencies only; the rest are zero, so those dims pass through
    unrotated (cos = 1, sin = 0).
    """
    angles = int(fraction * head_dim // 2)
    inv_freq = 1.0 / theta ** (
        torch.arange(0, 2 * angles, 2, dtype=torch.float32) / head_dim
    )
    inv_freq = torch.cat((inv_freq, torch.zeros(head_dim // 2 - angles)))
    position_ids = torch.arange(SEQ)
    freqs = position_ids.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.float16), emb.sin().to(torch.float16)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x, cos, sin):
    """apply_rotary_pos_emb for x [B, S, heads, D] and tables [S, D]."""
    return x * cos[None, :, None, :] + _rotate_half(x) * sin[None, :, None, :]


# ---------------------------------------------------------------------------
# for_each_tile kernels (the code under test)
# ---------------------------------------------------------------------------


def seq_tiled_rms_norm(x, w, tile_size):
    """RMSNorm over the last dim, the sequence axis (dim 1) tiled, w invariant."""

    def body(_, tiles):
        x_t, w_ = tiles
        return None, x_t * torch.rsqrt(x_t.pow(2).mean(-1, keepdim=True) + RMS_EPS) * w_

    _, out = for_each_tile(body, (x, w), dims=(1, None), tile_size=tile_size, out_dim=1)
    return out


def seq_tiled_linear(x, w, tile_size):
    """F.linear(x, w) with x's sequence axis tiled and the weight invariant."""

    def body(_, tiles):
        x_t, w_ = tiles
        return None, F.linear(x_t, w_)

    _, out = for_each_tile(body, (x, w), dims=(1, None), tile_size=tile_size, out_dim=1)
    return out


def seq_tiled_gelu(x, tile_size):
    def body(_, tiles):
        (x_t,) = tiles
        return None, F.gelu(x_t, approximate="tanh")

    _, out = for_each_tile(body, (x,), dims=(1,), tile_size=tile_size, out_dim=1)
    return out


def seq_tiled_rope(x, cos, sin, tile_size):
    """RoPE with Q and its cos/sin tables co-tiled along the sequence."""

    def body(_, tiles):
        x_t, cos_t, sin_t = tiles
        return None, _apply_rope(x_t, cos_t, sin_t)

    _, out = for_each_tile(
        body, (x, cos, sin), dims=(1, 0, 0), tile_size=tile_size, out_dim=1
    )
    return out


def vocab_tiled_lm_head(x, w, tile_size):
    """lm_head: the [VOCAB, HIDDEN] weight tiled by rows, logits laid on dim 2."""

    def body(_, tiles):
        x_, w_t = tiles
        return None, F.linear(x_, w_t)

    _, out = for_each_tile(body, (x, w), dims=(None, 0), tile_size=tile_size, out_dim=2)
    return out


def expert_n_tiled_matmul(x, w, tile_size):
    """[1, T, K] x [E, N, K] -> [E, T, N], the experts' N axis tiled."""

    def body(_, tiles):
        x_, w_t = tiles
        return None, x_ @ w_t.transpose(1, 2)

    _, out = for_each_tile(body, (x, w), dims=(None, 1), tile_size=tile_size, out_dim=2)
    return out


def expert_k_tiled_matmul(x, w, tile_size):
    """[1, T, K] x [E, N, K] -> [E, T, N], split-K: partial sums carried in init."""

    def body(acc, tiles):
        x_t, w_t = tiles
        return acc + x_t @ w_t.transpose(1, 2), None

    init = torch.zeros(
        (w.shape[0], x.shape[1], w.shape[1]), dtype=x.dtype, device=x.device
    )
    out, _ = for_each_tile(body, (x, w), dims=(2, 2), tile_size=tile_size, init=init)
    return out


def embedding_gather(table, token_ids, normalizer):
    """Gemma4 scaled word embedding: one table row per token, times sqrt(hidden)."""

    def body(_, tiles):
        (row,) = tiles
        return None, row * normalizer

    _, out = for_each_tile(
        body, (table,), dims=(Gather(axis=0, index=token_ids),), tile_size=1, out_dim=0
    )
    return out.unsqueeze(0)


def kv_cache_zero_init(kv_cache, tile_size):
    """Zero a preallocated cache tile by tile along its sequence axis (dim 2)."""

    def body(_, tiles):
        (kv_t,) = tiles
        return None, torch.zeros_like(kv_t)

    _, out = for_each_tile(body, (kv_cache,), dims=(2,), tile_size=tile_size, out_dim=2)
    return out


def dense_mlp_chain(x, gate_w, up_w, down_w, tile_size):
    """Gemma4TextMLP in one body: down(gelu_tanh(gate(x)) * up(x))."""

    def body(_, tiles):
        x_t, g, u, d = tiles
        act = F.gelu(F.linear(x_t, g), approximate="tanh")
        return None, F.linear(act * F.linear(x_t, u), d)

    _, out = for_each_tile(
        body,
        (x, gate_w, up_w, down_w),
        dims=(1, None, None, None),
        tile_size=tile_size,
        out_dim=1,
    )
    return out


def nested_gate_up(x, w, outer_tile, inner_tile):
    """Outer loop over x's sequence; inner loop over the experts' N axis."""

    def inner_body(_, tiles):
        x_t, w_t = tiles
        return None, x_t @ w_t.transpose(1, 2)

    def outer_body(_, tiles):
        x_t, w_ = tiles
        _, y = for_each_tile(
            inner_body, (x_t, w_), dims=(None, 1), tile_size=inner_tile, out_dim=2
        )
        return None, y

    _, out = for_each_tile(
        outer_body, (x, w), dims=(1, None), tile_size=outer_tile, out_dim=1
    )
    return out


def moe_block(hidden, router_w, tok_idx, gate_up_w, down_w, tile_size):
    """router -> top-8 -> routed experts through Gather -> weighted combine.

    The outer loop tiles the sequence. Its body routes each token of the tile,
    then an inner loop runs one (token, expert) pair per trip, gathering the
    token's row and that expert's weight slabs, so neither expert bank is ever
    read whole. ``tok_idx`` is ``arange(tile_size).repeat_interleave(8)``, the
    same for every outer trip, so it is passed in rather than built per trip.
    """

    def expert_body(_, tiles):
        row, gu_w, dn_w = tiles  # [1, H], [1, 2I, H], [1, H, I]
        gu = F.linear(row, gu_w[0])
        gate, up = gu[:, :MOE_INTERMEDIATE], gu[:, MOE_INTERMEDIATE:]
        return None, F.linear(F.gelu(gate, approximate="tanh") * up, dn_w[0])

    def seq_body(_, tiles):
        h_t, r_w, t_idx, gu_w, dn_w = tiles
        h = h_t[0]  # [tile, H]
        probs = torch.softmax(F.linear(h, r_w), dim=-1)
        top_w, top_ids = torch.topk(probs, TOP_K, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        exp_idx = top_ids.reshape(-1).contiguous()
        _, y = for_each_tile(
            expert_body,
            (h, gu_w, dn_w),
            dims=(Gather(0, t_idx), Gather(0, exp_idx), Gather(0, exp_idx)),
            tile_size=1,
            out_dim=0,
        )
        y = (y.view(h.shape[0], TOP_K, HIDDEN) * top_w.unsqueeze(-1)).sum(dim=1)
        return None, y.unsqueeze(0)

    _, out = for_each_tile(
        seq_body,
        (hidden, router_w, tok_idx, gate_up_w, down_w),
        dims=(1, None, None, None, None),
        tile_size=tile_size,
        out_dim=1,
    )
    return out


def fused_gate_and_router(x, gate_w, router_w, tile_size):
    """Two matmuls on one tiled input, returned as a pytree of two output tiles."""

    def body(_, tiles):
        x_t, g, r = tiles
        return None, (F.linear(x_t, g), F.linear(x_t, r))

    _, out = for_each_tile(
        body,
        (x, gate_w, router_w),
        dims=(1, None, None),
        tile_size=tile_size,
        out_dim=1,
    )
    return out


# ---------------------------------------------------------------------------
# Compile, run and check
# ---------------------------------------------------------------------------


def _loop_counts(src):
    return [int(c) for c in re.findall(r"count=sympify\('(\d+)'\)", src)]


def _lx_allocations(src):
    return re.findall(r"allocation=\{'lx': \d+\}", src)


def _run_on_spyre(fn, *args):
    """Compile ``fn`` for Spyre, run it, and return (output, generated source)."""
    torch._dynamo.reset()
    compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
    spyre_args = [a.to(DEVICE_NAME) if isinstance(a, torch.Tensor) else a for a in args]
    out, code = run_and_get_code(compiled, *spyre_args)
    return out, "\n".join(code)


def _assert_loops(tc, src, trips):
    """Every expected trip count has a LoopSpec of its own."""
    tc.assertIn("LoopSpec(", src, "for_each_tile formed no loop")
    counts = _loop_counts(src)
    for trip in set(trips):
        tc.assertGreaterEqual(
            counts.count(trip),
            list(trips).count(trip),
            f"expected a LoopSpec with count={trip}, got counts {counts}",
        )


def _check(tc, fn, args, ref, trips, atol=ATOL, rtol=RTOL):
    out, src = _run_on_spyre(fn, *args)
    _assert_loops(tc, src, trips)
    torch.testing.assert_close(out.cpu().float(), ref.float(), atol=atol, rtol=rtol)
    return src


def _add_sweep(cls, prefix, tiles, run, boundary=None, known_failures=None):
    """Add one test per tile size: ``<prefix>_tile<N>``, ``..._boundary`` at
    ``boundary``. ``run(self, tile_size)`` is the body. ``known_failures`` maps a
    tile size to its xfail mark."""
    known_failures = known_failures or {}
    assert set(known_failures) <= set(tiles), set(known_failures) - set(tiles)
    for tile in tiles:
        name = f"{prefix}_tile{tile}" + ("_boundary" if tile == boundary else "")

        def test(self, tile=tile):
            run(self, tile)

        test.__name__ = test.__qualname__ = name
        if tile in known_failures:
            test = known_failures[tile](test)
        setattr(cls, name, test)


def _all(tiles, mark, but=()):
    return {t: mark for t in tiles if t not in but}


# ---------------------------------------------------------------------------
# Op-level
# ---------------------------------------------------------------------------


class TestGemma4ForEachTileOps(unittest.TestCase):
    """One real op per for_each_tile call.

    Test methods are generated per tile size below the class.
    """

    # -- shared runners ------------------------------------------------------

    def _rms_norm(self, shape, tile, seed):
        x = _act(shape)
        w = _norm_weight(shape[-1], seed)
        _check(
            self,
            lambda x, w: seq_tiled_rms_norm(x, w, tile),
            (x, w),
            _rms_norm_ref_cached(tuple(shape), seed),
            trips=[SEQ // tile],
        )

    def _linear(self, in_features, out_features, tile, seed):
        x = _act((1, SEQ, in_features))
        w = _weight((out_features, in_features), seed)
        _check(
            self,
            lambda x, w: seq_tiled_linear(x, w, tile),
            (x, w),
            _linear_ref_cached(in_features, out_features, seed),
            trips=[SEQ // tile],
        )

    def _rope(self, kind, tile):
        head_dim = HEAD_DIM if kind == "sliding" else GLOBAL_HEAD_DIM
        x = _act((1, SEQ, NUM_HEADS, head_dim))
        cos, sin = _rope_tables_cached(kind)
        _check(
            self,
            lambda x, c, s: seq_tiled_rope(x, c, s, tile),
            (x, cos, sin),
            _apply_rope(x.float(), cos.float(), sin.float()),
            trips=[SEQ // tile],
        )

    def _gelu(self, shape, tile):
        x = _act(shape)
        _check(
            self,
            lambda x: seq_tiled_gelu(x, tile),
            (x,),
            F.gelu(x.float(), approximate="tanh"),
            trips=[SEQ // tile],
        )

    # -- runners with a scenario of their own ---------------------------------

    def _lm_head(self, tile):
        x = _act((1, SEQ, HIDDEN))
        w = _weight((VOCAB, HIDDEN), 4)
        _check(
            self,
            lambda x, w: vocab_tiled_lm_head(x, w, tile),
            (x, w),
            _linear_ref_cached(HIDDEN, VOCAB, 4),
            trips=[VOCAB // tile],
        )

    def _gate_up(self, tile):
        x = _act((1, SEQ, HIDDEN))
        w = _weight((EXPERTS, GATE_UP, HIDDEN), 8)
        _check(
            self,
            lambda x, w: expert_n_tiled_matmul(x, w, tile),
            (x, w),
            _expert_ref_cached("gate_up"),
            trips=[GATE_UP // tile],
        )

    def _down_n(self, tile):
        x = _act((1, SEQ, MOE_INTERMEDIATE))
        w = _weight((EXPERTS, HIDDEN, MOE_INTERMEDIATE), 9)
        _check(
            self,
            lambda x, w: expert_n_tiled_matmul(x, w, tile),
            (x, w),
            _expert_ref_cached("down"),
            trips=[HIDDEN // tile],
        )

    def _down_k(self, tile):
        """The contraction axis tiled; the carry reorders the sums."""
        x = _act((1, SEQ, MOE_INTERMEDIATE))
        w = _weight((EXPERTS, HIDDEN, MOE_INTERMEDIATE), 9)
        _check(
            self,
            lambda x, w: expert_k_tiled_matmul(x, w, tile),
            (x, w),
            _expert_ref_cached("down"),
            trips=[MOE_INTERMEDIATE // tile],
        )

    def _router(self, tile):
        """router.proj under LX planning with every op admitted to LX.

        A per-trip spill to HBM at large tiles is a bandwidth characteristic, not
        a failure, so residency is not asserted here; the dense MLP chain
        asserts it.
        """
        x = _act((1, SEQ, HIDDEN))
        w = _weight((EXPERTS, HIDDEN), 11)
        with config.patch(lx_planning=True, allow_all_ops_in_lx_planning=True):
            _check(
                self,
                lambda x, w: seq_tiled_linear(x, w, tile),
                (x, w),
                _linear_ref_cached(HIDDEN, EXPERTS, 11),
                trips=[SEQ // tile],
            )

    def _kv_cache(self, tile):
        """The input is not zero, so returning it unchanged cannot pass."""
        shape = (1, NUM_GLOBAL_KV_HEADS, MAX_POSITIONS, GLOBAL_HEAD_DIM)
        cache = _act(shape, seed=13)
        _check(
            self,
            lambda c: kv_cache_zero_init(c, tile),
            (cache,),
            torch.zeros(shape),
            trips=[MAX_POSITIONS // tile],
            atol=0,
            rtol=0,
        )

    def _experts_act_fn(self, tile):
        x = _act((EXPERTS, SEQ, MOE_INTERMEDIATE))
        _check(
            self,
            lambda x: seq_tiled_gelu(x, tile),
            (x,),
            F.gelu(x.float(), approximate="tanh"),
            trips=[SEQ // tile],
        )

    # -- the only valid tile_size of a gather-only call -----------------

    @GATHER_LOOP_MEMBER
    def test_embed_tokens_gather_lookup_gemma4_26b_tile1(self):
        """Gathered rows equal ``embed_tokens[input_ids] * sqrt(hidden)``.

        Each token id is distinct and spread over the whole table, so a wrong,
        stale or repeated row cannot match. Table values follow Gemma's 0.02
        initializer range, which keeps the scaled rows O(1).
        """
        gen = torch.Generator().manual_seed(12)
        table = (torch.randn(VOCAB, HIDDEN, generator=gen) * 0.02).to(torch.float16)
        input_ids = torch.randperm(VOCAB, generator=gen)[:SEQ].reshape(1, SEQ)
        token_ids = input_ids.reshape(-1).contiguous()
        normalizer = float(torch.tensor(HIDDEN**0.5, dtype=torch.float16))
        ref = (table[input_ids].float() * normalizer).to(torch.float16)
        _check(
            self,
            lambda t, i: embedding_gather(t, i, normalizer),
            (table, token_ids),
            ref,
            trips=[SEQ],
            atol=1e-2,
            rtol=1e-2,
        )


@functools.lru_cache(maxsize=None)
def _rms_norm_ref_cached(shape, seed):
    return _rms_norm_ref(_act(shape), _norm_weight(shape[-1], seed))


@functools.lru_cache(maxsize=None)
def _linear_ref_cached(in_features, out_features, seed):
    return _linear_ref(
        _act((1, SEQ, in_features)), _weight((out_features, in_features), seed)
    )


@functools.lru_cache(maxsize=1)
def _expert_ref_cached(which):
    if which == "gate_up":
        x, w = _act((1, SEQ, HIDDEN)), _weight((EXPERTS, GATE_UP, HIDDEN), 8)
    else:
        x = _act((1, SEQ, MOE_INTERMEDIATE))
        w = _weight((EXPERTS, HIDDEN, MOE_INTERMEDIATE), 9)
    return _linear_ref(x, w)


@functools.lru_cache(maxsize=None)
def _rope_tables_cached(kind):
    if kind == "sliding":
        return _rope_tables(HEAD_DIM, SLIDING_ROPE_THETA, 1.0)
    return _rope_tables(GLOBAL_HEAD_DIM, GLOBAL_ROPE_THETA, GLOBAL_PARTIAL_ROTARY)


_OPS = TestGemma4ForEachTileOps
# input_layernorm.
_add_sweep(
    _OPS,
    "test_input_layernorm_rmsnorm_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._rms_norm((1, SEQ, HIDDEN), t, 1),
)
# k_proj on the override layers, 2 KV heads of 512.
_add_sweep(
    _OPS,
    "test_self_attn_k_proj_override_matmul_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._linear(HIDDEN, NUM_GLOBAL_KV_HEADS * GLOBAL_HEAD_DIM, t, 3),
)
# lm_head, 8 trips of 176MB at the boundary tile.
_add_sweep(
    _OPS,
    "test_lm_head_matmul_exact_gemma4_26b",
    VOCAB_TILES,
    lambda self, t: self._lm_head(t),
    boundary=32768,
    known_failures=_all(VOCAB_TILES, WEIGHT_COPY_SPAN),
)
# dense mlp.act_fn.
_add_sweep(
    _OPS,
    "test_mlp_act_fn_gelu_standalone_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._gelu((1, SEQ, DENSE_INTERMEDIATE), t),
)
# RoPE, sliding layers (default, theta 1e4, whole head rotated).
_add_sweep(
    _OPS,
    "test_rotary_emb_sliding_layers_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._rope("sliding", t),
    known_failures={1: DBO_OPT_TIMEOUT},
)
# RoPE, override layers (proportional, theta 1e6, a quarter rotated).
_add_sweep(
    _OPS,
    "test_rotary_emb_full_attn_override_layers_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._rope("full", t),
    known_failures={1: DBO_OPT_TIMEOUT},
)
# experts.gate_up_proj, N tiled.
_add_sweep(
    _OPS,
    "test_experts_gate_up_proj_matmul_exact_gemma4_26b",
    GATE_UP_N_TILES,
    lambda self, t: self._gate_up(t),
    boundary=352,
    known_failures={
        1: WEIGHT_COPY_SPAN,
        **_all((2, 4), OUT_DIM_STACK_SPAN),
        **_all(GATE_UP_N_TILES, BMM_OUTPUT_STICK, but=(1, 2, 4)),
    },
)
# experts.down_proj, N tiled.
_add_sweep(
    _OPS,
    "test_experts_down_proj_matmul_exact_gemma4_26b",
    DOWN_N_TILES,
    lambda self, t: self._down_n(t),
    boundary=1408,
    known_failures={
        1: WEIGHT_COPY_SPAN,
        **_all((2, 4, 8), OUT_DIM_STACK_SPAN),
        **_all((704, 1408), PER_TRIP_OUTPUT_SPAN),
        **_all(DOWN_N_TILES, BMM_OUTPUT_STICK, but=(1, 2, 4, 8, 704, 1408)),
    },
)
# experts.down_proj, K tiled with a carry.
_add_sweep(
    _OPS,
    "test_experts_down_proj_matmul_reduction_gemma4_26b",
    DOWN_K_TILES,
    lambda self, t: self._down_k(t),
    known_failures=_all(DOWN_K_TILES, SPLIT_K_NEGATIVE_PAD, but=(64,)),
)
# router.proj under LX planning.
_add_sweep(
    _OPS,
    "test_router_proj_matmul_passing_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._router(t),
)
# KV-cache init on the override layers at the full context.
_add_sweep(
    _OPS,
    "test_kv_cache_lazy_init_full_attn_gemma4_26b",
    KV_CACHE_TILES,
    lambda self, t: self._kv_cache(t),
    boundary=65536,
    known_failures=_all(KV_CACHE_TILES, OUT_DIM_STACK_SPAN),
)
# v_proj, sliding layers only (the override layers have none).
_add_sweep(
    _OPS,
    "test_self_attn_v_proj_matmul_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._linear(HIDDEN, NUM_KV_HEADS * HEAD_DIM, t, 14),
)
# o_proj, sliding layers.
_add_sweep(
    _OPS,
    "test_self_attn_o_proj_matmul_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._linear(NUM_HEADS * HEAD_DIM, HIDDEN, t, 15),
)
# dense mlp.down_proj alone.
_add_sweep(
    _OPS,
    "test_mlp_down_proj_standalone_matmul_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._linear(DENSE_INTERMEDIATE, HIDDEN, t, 16),
)
# q_norm / k_norm, sliding layers.
_add_sweep(
    _OPS,
    "test_self_attn_q_norm_rmsnorm_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._rms_norm((1, SEQ, NUM_HEADS, HEAD_DIM), t, 17),
)
# experts.act_fn alone.
_add_sweep(
    _OPS,
    "test_experts_act_fn_gelu_standalone_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._experts_act_fn(t),
)
# q_proj, override layers.
_add_sweep(
    _OPS,
    "test_self_attn_q_proj_override_matmul_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._linear(HIDDEN, NUM_HEADS * GLOBAL_HEAD_DIM, t, 19),
)
# o_proj, override layers.
_add_sweep(
    _OPS,
    "test_self_attn_o_proj_override_matmul_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._linear(NUM_HEADS * GLOBAL_HEAD_DIM, HIDDEN, t, 20),
)
# q_norm / k_norm, override layers.
_add_sweep(
    _OPS,
    "test_self_attn_q_norm_override_rmsnorm_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._rms_norm((1, SEQ, NUM_HEADS, GLOBAL_HEAD_DIM), t, 21),
)
del _OPS  # an alias pytest would collect as a second copy of the class


# ---------------------------------------------------------------------------
# Module-level
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _dense_mlp_case():
    x = _act((1, SEQ, HIDDEN))
    gate_w = _weight((DENSE_INTERMEDIATE, HIDDEN), 21)
    up_w = _weight((DENSE_INTERMEDIATE, HIDDEN), 22)
    down_w = _weight((HIDDEN, DENSE_INTERMEDIATE), 23)
    xf, gf, uf, df = (dl16_round(t.float()) for t in (x, gate_w, up_w, down_w))
    act = F.gelu(xf @ gf.T, approximate="tanh") * (xf @ uf.T)
    return (x, gate_w, up_w, down_w), dl16_round(act) @ df.T


@functools.lru_cache(maxsize=1)
def _moe_case():
    """Hidden states whose top-8 experts are unambiguous, and the reference.

    The router reads only the first 128 hidden features (an identity block, the
    rest zero), and each token's first 128 features are a permutation of
    linspace(-4, 4): logits 0.063 apart, about 16 fp16 steps at that
    magnitude. The device's fp16 softmax/top-k therefore picks the same eight
    experts as the fp32 reference for every token, and a mismatch means a wrong
    routing, not a rounding tie.
    """
    gen = torch.Generator().manual_seed(40)
    hidden = torch.randn(1, SEQ, HIDDEN, generator=gen)
    ramp = torch.linspace(-4.0, 4.0, EXPERTS)
    perms = torch.stack([torch.randperm(EXPERTS, generator=gen) for _ in range(SEQ)])
    hidden[0, :, :EXPERTS] = ramp[perms]
    hidden = hidden.to(torch.float16)
    router_w = torch.zeros(EXPERTS, HIDDEN, dtype=torch.float16)
    router_w[:, :EXPERTS] = torch.eye(EXPERTS, dtype=torch.float16)
    gate_up_w = _weight((EXPERTS, GATE_UP, HIDDEN), 41)
    down_w = _weight((EXPERTS, HIDDEN, MOE_INTERMEDIATE), 42)

    h = hidden[0].float()
    probs = torch.softmax(h @ router_w.float().T, dim=-1)
    top_w, top_ids = torch.topk(probs, TOP_K, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)
    out = torch.zeros(SEQ, HIDDEN)
    hd = dl16_round(h)
    for e in torch.unique(top_ids).tolist():
        tok, slot = (top_ids == e).nonzero(as_tuple=True)
        gu = hd[tok] @ dl16_round(gate_up_w[e].float()).T
        act = F.gelu(gu[:, :MOE_INTERMEDIATE], approximate="tanh")
        act = act * gu[:, MOE_INTERMEDIATE:]
        y = dl16_round(act) @ dl16_round(down_w[e].float()).T
        out.index_add_(0, tok, y * top_w[tok, slot].unsqueeze(1))
    return (hidden, router_w, gate_up_w, down_w), out.unsqueeze(0)


class TestGemma4ForEachTileModules(unittest.TestCase):
    """Fused and nested compositions."""

    def _dense_mlp(self, tile):
        """Five ops in one body; the per-trip intermediates stay in LX."""
        args, ref = _dense_mlp_case()
        with config.patch(lx_planning=True, allow_all_ops_in_lx_planning=True):
            src = _check(
                self,
                lambda x, g, u, d: dense_mlp_chain(x, g, u, d, tile),
                args,
                ref,
                trips=[SEQ // tile],
            )
        # No counter of per-trip LX use exists, so residency is
        # structural evidence: LX-placed TensorArgs in the generated loop.
        loop_src = src[src.index("LoopSpec(") :]
        self.assertTrue(
            _lx_allocations(loop_src), "no LX-resident tensor in the loop body"
        )

    def _nested_gate_up(self, outer, inner):
        """Map over the sequence around a map over the experts' N axis."""
        x = _act((1, SEQ, HIDDEN))
        w = _weight((EXPERTS, GATE_UP, HIDDEN), 8)
        _check(
            self,
            lambda x, w: nested_gate_up(x, w, outer, inner),
            (x, w),
            _expert_ref_cached("gate_up"),
            trips=[SEQ // outer, GATE_UP // inner],
        )

    def _moe_block(self, tile):
        """The whole MoE block, routed tokens reaching experts by Gather.

        The top-8 weighted sum reorders arithmetic, so the usual tolerance
        applies.
        """
        (hidden, router_w, gate_up_w, down_w), ref = _moe_case()
        tok_idx = torch.arange(tile).repeat_interleave(TOP_K).contiguous()
        _check(
            self,
            lambda h, r, t, g, d: moe_block(h, r, t, g, d, tile),
            (hidden, router_w, tok_idx, gate_up_w, down_w),
            ref,
            trips=[SEQ // tile, tile * TOP_K],
        )

    def test_for_each_tile_multi_leaf_different_rank_output_gemma4_26b(self):
        """gate_proj and router.proj fused, two output leaves.

        ``out_dim`` lays each leaf of the body's output pytree along dim 1, so
        both the [1, 2048, 2112] and the [1, 2048, 128] result come back whole.
        """
        x = _act((1, SEQ, HIDDEN))
        gate_w = _weight((DENSE_INTERMEDIATE, HIDDEN), 21)
        router_w = _weight((EXPERTS, HIDDEN), 11)
        (gate, logits), src = _run_on_spyre(
            lambda x, g, r: fused_gate_and_router(x, g, r, 256), x, gate_w, router_w
        )
        _assert_loops(self, src, [SEQ // 256])
        torch.testing.assert_close(
            gate.cpu().float(), _linear_ref(x, gate_w), atol=ATOL, rtol=RTOL
        )
        torch.testing.assert_close(
            logits.cpu().float(), _linear_ref(x, router_w), atol=ATOL, rtol=RTOL
        )


_MODS = TestGemma4ForEachTileModules
# Dense MLP chain, LX residency.
_add_sweep(
    _MODS,
    "test_mlp_chain_lx_residency_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._dense_mlp(t),
)
# Nested gate_up: 11 outer x 2 inner tile sizes.
for _inner in NESTED_INNER_TILES:
    for _outer in SEQ_TILES:

        def _nested_test(self, outer=_outer, inner=_inner):
            self._nested_gate_up(outer, inner)

        _nested_test.__name__ = (
            "test_experts_gate_up_proj_nested_tiling_gemma4_26b"
            f"_outer{_outer}_inner{_inner}"
        )
        _mark = WEIGHT_COPY_SPAN if _outer == 1 else NESTED_ARG_CARDINALITY
        setattr(_MODS, _nested_test.__name__, _mark(_nested_test))
# Full MoE block, outer sweep, inner gather fixed at tile_size=1.
_add_sweep(
    _MODS,
    "test_moe_block_full_routing_gather_gemma4_26b",
    SEQ_TILES,
    lambda self, t: self._moe_block(t),
    known_failures=_all(SEQ_TILES, CPSAT_TABLE_OVERFLOW),
)
del _MODS, _inner, _outer, _nested_test, _mark


# ---------------------------------------------------------------------------
# Negative: frontend rules
# ---------------------------------------------------------------------------


def _rms_body(_, tiles):
    x_t, w = tiles
    return None, x_t * w


class TestGemma4ForEachTileFrontendRules(unittest.TestCase):
    """Each frontend rule raises at the call site, before tracing.

    The calls are eager, like the merged frontend tests in
    test_for_each_tile.py: the check runs in ``_normalize_in_specs`` either way.
    Oversized operands are meta tensors; only their shapes are read.
    """

    def setUp(self):
        torch._dynamo.reset()

    @expects_raise
    def test_for_each_tile_tile_size_zero_raises_gemma4_26b(self):
        x, w = _act((1, SEQ, HIDDEN)), _norm_weight(HIDDEN, 1)
        with pytest.raises(
            ValueError, match=r"tile_size must be a positive int, got 0"
        ):
            for_each_tile(_rms_body, (x, w), dims=(1, None), tile_size=0, out_dim=1)

    @expects_raise
    def test_lm_head_matmul_gemma4_26b_tile3000_ragged_raises(self):
        """262144 is not a multiple of 3000."""
        x = torch.empty(1, SEQ, HIDDEN, dtype=torch.float16, device="meta")
        w = torch.empty(VOCAB, HIDDEN, dtype=torch.float16, device="meta")
        with pytest.raises(
            ValueError,
            match=(
                r"operand 1 has size 262144 along dim 0, which is not a multiple "
                r"of tile_size=3000 \(ragged tiles are not supported\)"
            ),
        ):
            for_each_tile(
                lambda _, t: (None, F.linear(*t)),
                (x, w),
                dims=(None, 0),
                tile_size=3000,
                out_dim=2,
            )

    @expects_raise
    def test_for_each_tile_all_invariant_raises_gemma4_26b(self):
        x, w = _act((1, SEQ, HIDDEN)), _norm_weight(HIDDEN, 1)
        with pytest.raises(
            ValueError, match=r"needs at least one sliced or gathered operand"
        ):
            for_each_tile(
                _rms_body, (x, w), dims=(None, None), tile_size=256, out_dim=1
            )

    @expects_raise
    def test_gate_proj_matmul_no_init_no_out_dim_raises_gemma4_26b(self):
        x = _act((1, SEQ, HIDDEN))
        w = _weight((DENSE_INTERMEDIATE, HIDDEN), 21)
        with pytest.raises(
            ValueError, match=r"needs init= \(reduction\) or out_dim= \(map\)"
        ):
            for_each_tile(
                lambda _, t: (None, F.linear(*t)), (x, w), dims=(1, None), tile_size=256
            )

    @expects_raise
    def test_embed_tokens_gather_lookup_gemma4_26b_tile256_raises(self):
        """A gather-only call reads no tile_size, so it must be 1.

        The index is 1-D, int64 and contiguous, so only the tile_size check can
        raise.
        """
        table = torch.empty(VOCAB, HIDDEN, dtype=torch.float16, device="meta")
        token_ids = torch.arange(SEQ).reshape(1, SEQ).reshape(-1).contiguous()
        with pytest.raises(
            ValueError,
            match=(
                r"got tile_size=256 but no operand has a plain int dims entry; a "
                r"gathered step takes one pool row"
            ),
        ):
            for_each_tile(
                lambda _, t: (None, t[0] * 2),
                (table,),
                dims=(Gather(axis=0, index=token_ids),),
                tile_size=256,
                out_dim=0,
            )


# ---------------------------------------------------------------------------
# Negative: compiler-internal attention tile selectors
# ---------------------------------------------------------------------------


def _swa_reference(q, k, v, window):
    """Causal sliding-window attention as masked SDPA, fp32 on the host."""
    seq = q.shape[2]
    pos = torch.arange(seq)
    allowed = (pos[:, None] >= pos[None, :]) & (pos[:, None] - pos[None, :] < window)
    mask = torch.zeros(seq, seq).masked_fill(~allowed, float("-inf"))
    return F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), mask, scale=1.0, enable_gqa=True
    )


def _is_exact_odd_cover(blocks, block_size, buffer_width):
    """An unpadded tiling of the window by a block count that is not a power of 2."""
    return blocks * block_size == buffer_width and blocks & (blocks - 1) != 0


class TestGemma4AttentionTileSelectors(unittest.TestCase):
    """The SDPA and SWA tile selectors on Gemma 4 shapes.

    These selectors run inside the compiler for attention; no user
    for_each_tile call reaches them, so the tests drive the selectors and the
    attention op directly.
    """

    _LX = None

    @classmethod
    def setUpClass(cls):
        cls._LX = _decompositions._sdpa_lx_budget_bytes()

    def _swa_kwargs(self, **overrides):
        """Gemma 4 sliding prefill: a 64-row query block and its 1088-row window."""
        kwargs = dict(
            batch_size=1,
            num_heads=NUM_HEADS,
            num_kvheads=NUM_KV_HEADS,
            q_block=64,
            buffer_width=64 + SLIDING_WINDOW,
            head_dim=HEAD_DIM,
            element_size=2,
            num_cores=32,
            lx_budget_bytes=self._LX,
        )
        kwargs.update(overrides)
        return kwargs

    def test_sdpa_swa_tile_selector_odd_block_skip_gemma4_26b(self):
        """The selector never picks an exact odd cover of the window.

        On the 1088-row window, 17 x 64 covers it exactly with an odd count;
        its strides do not divide the cache's, so it cannot compile
        (working_set_reduction.md). The candidates include it, so the test
        first confirms that, then lowers the LX budget to exactly 17 x 64's
        resident floor: by floor alone it would then be the only plan that fits,
        and the selector must still take something else.
        """
        kwargs = self._swa_kwargs()
        width = kwargs["buffer_width"]
        work_div = _decompositions._sdpa_work_division(
            NUM_HEADS, NUM_KV_HEADS, kwargs["q_block"], width, 32
        )
        candidates = _decompositions._sdpa_kv_candidates(
            batch_size=1,
            num_heads=NUM_HEADS,
            num_kvheads=NUM_KV_HEADS,
            max_seqlen_q=kwargs["q_block"],
            max_seqlen_kv=width,
            head_dim=HEAD_DIM,
            element_size=2,
            num_cores=32,
            work_div=work_div,
            pad_extent=True,
        )
        odd = [
            c
            for c in candidates
            if _is_exact_odd_cover(c.num_blocks, c.block_size, width)
        ]
        self.assertEqual([(c.num_blocks, c.block_size) for c in odd], [(17, 64)])

        floor = (
            _decompositions._SDPA_PREFILL_RESIDENT_SCORE_BUFFERS
            * odd[0].score_bytes_per_core
            + _decompositions._SDPA_SCAN_RESIDENT_QUERY_BUFFERS
            * odd[0].query_bytes_per_core
        )
        for budget in (self._LX, floor):
            with self.subTest(lx_budget_bytes=budget):
                cfg = _decompositions._select_swa_tiling(
                    **self._swa_kwargs(lx_budget_bytes=budget)
                )
                self.assertFalse(
                    _is_exact_odd_cover(cfg.num_kv_blocks, cfg.kv_block_size, width),
                    f"selected an exact odd cover: {cfg.num_kv_blocks} x "
                    f"{cfg.kv_block_size} of {width}",
                )

    def test_sdpa_swa_sliding_layer_prefill_on_device_gemma4_26b(self):
        """On the device: a real sliding layer compiles and is right.

        Gemma 4's sliding layers at a 2048-token prefill (16 query heads over 8
        KV heads of 256, window 1024). Every plan the selector returned during
        the compile is checked against the odd-cover rule, and the output
        against the masked reference.
        """
        # Gemma calls attention with scale=1.0. With unit-normal Q and K that
        # gives scores of std 16, where rounding the scores to dl16 alone moves
        # thousands of outputs past 0.1 (measured on the host: 4595), so the
        # check could not tell a wrong block from rounding. Q at std
        # head_dim**-0.5 makes the scores unit-std; there rounding moves none.
        q = (_act((1, NUM_HEADS, SEQ, HEAD_DIM), seed=61) * HEAD_DIM**-0.5).to(
            torch.float16
        )
        k = _act((1, NUM_KV_HEADS, SEQ, HEAD_DIM), seed=62)
        v = _act((1, NUM_KV_HEADS, SEQ, HEAD_DIM), seed=63)
        pos = torch.arange(SEQ)
        allowed = (pos[:, None] >= pos[None, :]) & (
            pos[:, None] - pos[None, :] < SLIDING_WINDOW
        )
        mask = (
            torch.zeros(1, 1, SEQ, SEQ, dtype=torch.float16)
            .masked_fill(~allowed, float("-inf"))
            .contiguous()
        )

        def attention(q, k, v, mask):
            return torch.ops.spyre.sliding_window_attention(
                q, k, v, mask, SLIDING_WINDOW, True, 1.0
            )

        chosen = []
        select = _decompositions._select_swa_tiling

        def record(**kwargs):
            cfg = select(**kwargs)
            chosen.append((cfg, kwargs["buffer_width"]))
            return cfg

        with (
            mock.patch.object(_decompositions, "_select_swa_tiling", record),
            # A cache hit would skip the decomposition this test inspects.
            torch._inductor.config.patch(force_disable_caches=True),
        ):
            out, _ = _run_on_spyre(attention, q, k, v, mask)

        self.assertTrue(chosen, "the SWA tile selector never ran")
        for cfg, width in chosen:
            self.assertFalse(
                _is_exact_odd_cover(cfg.num_kv_blocks, cfg.kv_block_size, width)
            )
        torch.testing.assert_close(
            out.cpu().float(),
            _swa_reference(q, k, v, SLIDING_WINDOW),
            atol=ATOL,
            rtol=RTOL,
        )

    def test_sdpa_tile_selector_no_buildable_plan_gemma4_26b(self):
        """Full attention at the 262144-token context does not raise.

        The override layers at max_position_embeddings (16 query heads, 2 KV
        heads of 512). No plan keeps both score tiles in LX within the
        selector's compile limits, so it falls back to the buildable plan that
        spills the fewest scores. This pins that outcome, which
        working_set_reduction.md leaves unstated.
        """
        cfg = _decompositions._select_sdpa_tiling(
            batch_size=1,
            num_heads=NUM_HEADS,
            num_kvheads=NUM_GLOBAL_KV_HEADS,
            max_seqlen_q=MAX_POSITIONS,
            max_seqlen_kv=MAX_POSITIONS,
            head_dim=GLOBAL_HEAD_DIM,
            element_size=2,
            num_cores=32,
            lx_budget_bytes=self._LX,
        )
        self.assertIn("no buildable plan keeps both score tiles in LX", cfg.reason)
        self.assertIn("fewest spilled scores", cfg.reason)
        self.assertGreater(cfg.estimated_live_bytes_per_core, self._LX)
        # The compile limits: at most 1024 tile iterations.
        iterations = (
            cfg.num_batch_tiles
            * cfg.num_head_tiles
            * cfg.num_group_tiles
            * cfg.num_q_tiles
            * cfg.num_kv_blocks
        )
        self.assertLessEqual(iterations, 1024)
        self.assertEqual(
            cfg.num_kv_blocks * cfg.kv_block_size, MAX_POSITIONS, "K/V not covered"
        )
        self.assertEqual(
            cfg.num_q_tiles * cfg.q_tile_size, MAX_POSITIONS, "queries not covered"
        )


if __name__ == "__main__":
    unittest.main()
