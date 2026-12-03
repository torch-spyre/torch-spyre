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

"""Gemma-4-26B-A4B-it modules with FP8 linears (FP8 paged-attention FVT, Section 13).

The modules are the ones hf-adapters module-tests in bf16
(``tests/configs/module_tests/gemma-4-26B-A4B-it.yaml``), run as the FP8 checkpoint
``RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`` runs them: every ``nn.Linear`` the
checkpoint quantizes is FP8 (FP8 weight with a per-channel scale, the activation
quantized per token on the device), everything else stays bf16. torch-spyre tests
do not depend on ``transformers``, so each module is written out below following
``transformers`` v5.15.0 ``models/gemma4/modeling_gemma4.py`` with the real
26B-A4B config (as ``tests/inductor/test_moe_gemma4.py`` does in bf16).

An FP8 Linear is the checkpoint's path: the weight goes to the device through
``_dma_to_spyre_fp8_kernel`` (QFP8WT KERNEL layout), the activation through
``quantscalepertokenfp8`` -> ``quantize_fp8_with_scale``, the matmul is
``_scaled_mm`` with the per-token scale, and the per-channel weight scale is
applied after it (``scaled_bmm`` takes per-tensor scales only, FRS 5.1).

Checks (FVT Section 13 pass criteria):

* 13a, a single FP8 Linear: shape, bf16, and every element within the scaled_bmm
  FVT fp16 bound of ``(q_x @ q_w) * s_x * s_w[n]`` plus one bf16 rounding. The
  device's per-token scale must be within 2 ulps of ``amax / 448`` (the op encodes
  1/448 in 16 bits), and the reference quantizes the input with that scale.
* 13b, a module: as hf-adapters' ``test_with_cpu``, against the same module run on
  the CPU in fp32 with the same FP8 weights: the same output tensors, each bf16,
  finite and within relative L2 error 0.05 (the metric of the scaled_bmm FVT's
  SBDMA-08). Every FP8 Linear inside is also held to the 13a bound against its
  own device inputs, which the graph returns.
"""

import functools
import math
import os
import sys
import zlib
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
from utils_inductor import DEVICE

from torch_spyre._C import copy_tensor
from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel, zeros_qfp8wt

sys.path.insert(0, os.path.dirname(__file__))
from paged_attention_common import (  # noqa: E402
    expect_known_failure,
    ACC_ULPS,
    FP8,
    FP16_OUTPUT_FLOOR,
    _cores,
    _run,
    assert_bound,
    assert_cache_holds,
)

# Gemma-4-26B-A4B config (RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic, transformers
# v5.15.0).
HIDDEN = 2816
Q_HEADS = 16
MLP_INTERMEDIATE = 2112
MOE_INTERMEDIATE = 704
NUM_EXPERTS = 128
TOP_K = 8
RMS_NORM_EPS = 1e-6
SLIDING_WINDOW = 1024
FP8_MAX = 448.0
BF16 = torch.bfloat16

# hf-adapters inputs: prefill [1, 128, 2816], decode [1, 1, 2816].
PREFILL_T = 128
# A decode step attends over this many cached tokens plus its own.
DECODE_PAST = 127
# The hf-adapters routing inputs draw experts from 0..7 (randint, high = 8).
ROUTED_EXPERTS = 8
BLOCK = 128

REL_L2_LIMIT = 0.05


class Layer(NamedTuple):
    """One attention layer type of Gemma-4-26B-A4B."""

    kind: str
    kv: int
    d: int
    rope_theta: float
    rotary_fraction: float


LAYERS = {
    # Layer 0, sliding attention: 8 KV heads of 256, RoPE theta 1e4.
    "l0": Layer("sliding", 8, 256, 1e4, 1.0),
    # Layer 5, full attention: 2 KV heads of 512, V from k_proj
    # (attention_k_eq_v), proportional RoPE over a quarter of the head, theta 1e6.
    "l5": Layer("global", 2, 512, 1e6, 0.25),
}


def _gen(*tag):
    g = torch.Generator()
    g.manual_seed(zlib.crc32(repr(tag).encode()))
    return g


# --------------------------------------------------------------------------
# FP8 weights and the two Linear implementations
# --------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _fp8_weight(k, n, tag):
    """A checkpoint-style FP8 weight [K, N] and its per-channel scale [N] (bf16).

    The FP8 values have no subnormals; the scales are powers of two chosen so the
    effective weight has a standard deviation near K**-0.5.
    """
    g = _gen("weight", tag)
    q = (torch.randn(k, n, generator=g) * 64).clamp(-FP8_MAX, FP8_MAX)
    q = torch.where(q.abs() < 2.0**-6, torch.zeros_like(q), q).to(FP8)
    base = round(math.log2(k**-0.5 / 64))
    s = 2.0 ** (base + torch.randint(-1, 2, (n,), generator=g)).float()
    return q, s.to(BF16)


@functools.lru_cache(maxsize=None)
def _device_weight(k, n, tag):
    """The weight on the device in the QFP8WT KERNEL layout, as the loader puts it."""
    q, s = _fp8_weight(k, n, tag)
    return _dma_to_spyre_fp8_kernel(q.contiguous()), s.to(DEVICE)


def _device_linear(weights, records):
    """FP8 Linear on the device; appends (input, per-token scale, output)."""

    def linear(name, x):
        w, s_w = weights[name]
        x2 = x.reshape(-1, x.shape[-1])
        s_x = torch.ops.spyre.quantscalepertokenfp8(x2)
        q = torch.ops.spyre.quantize_fp8_with_scale(x2, s_x)
        one = torch.ones((), dtype=torch.float16, device=x.device)
        y = torch.ops.aten._scaled_mm(
            q, w, scale_a=s_x, scale_b=one, bias=None, out_dtype=torch.float16
        )
        y = (y * s_w).to(x.dtype).reshape(*x.shape[:-1], -1)
        records.extend((x2, s_x, y))
        return y

    return linear


def _cpu_linear(weights, names):
    """FP8 Linear on the CPU in fp32 (FRS 6.1 quantization); records call order."""

    def linear(name, x):
        q_w, s_w = weights[name]
        x2 = x.reshape(-1, x.shape[-1]).float()
        s_x = x2.abs().amax(dim=-1, keepdim=True) / FP8_MAX
        q = (x2 / s_x).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
        names.append(name)
        y = (q @ q_w.float()) * s_x * s_w.float()
        return y.reshape(*x.shape[:-1], -1)

    return linear


def _check_linear(name, x2, s_x, y, q_w, s_w):
    """13a: the per-token scale, then every element of y within the matmul bound."""
    xf, sx = x2.float(), s_x.float()
    eps = torch.finfo(s_x.dtype).eps
    expected_scale = xf.abs().amax(dim=-1, keepdim=True) / FP8_MAX
    scale_err = (sx - expected_scale).abs()
    assert (scale_err <= 2 * eps * expected_scale).all(), (
        f"{name}: per-token scale differs from amax / 448 by up to "
        f"{(scale_err / expected_scale).max().item():.2e} (limit {2 * eps:.2e})"
    )
    q = (xf / sx).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
    ref = (q @ q_w.float()) * sx * s_w.float()
    absum = (q.abs() @ q_w.float().abs()) * sx * s_w.float().abs()
    _assert_linear_bound(name, y.reshape(ref.shape), ref, absum)


def _assert_linear_bound(name, y, ref, absum):
    """y within the fp16 matmul bound, plus one rounding to bf16.

    _scaled_mm accumulates into fp16 (ACC_ULPS * u16 * sum|ab|, the scaled_bmm FVT
    rule); the power-of-two s_w is exact; the cast to bf16 adds at most u_bf16
    times the value. Using u_bf16 for the whole sum would allow an error larger
    than the output itself at K = 2816.
    """
    assert y.dtype == BF16, f"{name}: output dtype {y.dtype}, expected bfloat16"
    assert y.shape == ref.shape, f"{name}: shape {tuple(y.shape)} != {ref.shape}"
    u16 = torch.finfo(torch.float16).eps / 2
    u_bf16 = torch.finfo(BF16).eps / 2
    acc = ACC_ULPS * u16 * absum
    bound = acc * (1 + u_bf16) + u_bf16 * ref.abs() + FP16_OUTPUT_FLOOR
    err = (y.float() - ref).abs()
    bad = ~(err <= bound)
    assert not bad.any(), (
        f"{name}: {int(bad.sum())} / {bad.numel()} elements outside "
        f"{ACC_ULPS} x u16 x sum|ab| + u_bf16 x |ref|; worst err/bound = "
        f"{(err / bound).max().item():.3f}"
    )


def _check_linears(names, records, weights):
    """Every FP8 Linear the module ran on the device meets the 13a bound."""
    assert len(records) == 3 * len(names), (
        f"device ran {len(records) // 3} FP8 Linears, the CPU module {len(names)}"
    )
    for i, name in enumerate(names):
        x2, s_x, y = records[3 * i : 3 * i + 3]
        q_w, s_w = weights[name]
        _check_linear(name, x2, s_x, y, q_w, s_w)


def _assert_module_output(out, ref, what):
    """13b: shape, bf16, finite, relative L2 error < 0.05."""
    assert out.shape == ref.shape, f"{what}: shape {tuple(out.shape)} != {ref.shape}"
    assert out.dtype == BF16, f"{what}: dtype {out.dtype}, expected bfloat16"
    o = out.float()
    assert torch.isfinite(o).all(), f"{what}: NaN or Inf in the output"
    rel = ((o - ref.float()).norm() / ref.float().norm()).item()
    assert rel < REL_L2_LIMIT, (
        f"{what}: relative L2 error {rel:.4f} vs the CPU module (limit {REL_L2_LIMIT})"
    )


# --------------------------------------------------------------------------
# Gemma-4 module math (transformers v5.15.0 modeling_gemma4.py)
# --------------------------------------------------------------------------


def _rms_norm(x, weight=None):
    """Gemma4RMSNorm (L197): normalize in fp32, optional weight, back to x's dtype.

    ``rsqrt(mean + eps)`` equals the reference's ``pow(mean + eps, -0.5)``.
    """
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + RMS_NORM_EPS)
    if weight is not None:
        out = out * weight.float()
    return out.type_as(x)


def _rotate_half(x):
    """rotate_half (L777)."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope(x, cos, sin):
    """apply_rotary_pos_emb (L784) with unsqueeze_dim=2: x [1, T, heads, d]."""
    return x * cos.unsqueeze(2) + _rotate_half(x) * sin.unsqueeze(2)


def _repeat_kv(x, n):
    """repeat_kv (L806)."""
    b, h, s, d = x.shape
    if n == 1:
        return x
    return x[:, :, None].expand(b, h, n, s, d).reshape(b, h * n, s, d)


def _qkv(linear, L, layer, x, cos, sin, q_norm, k_norm):
    """Gemma4TextAttention.forward (L1218) up to the attention call."""
    t = x.shape[1]
    q = linear(f"{L}.q_proj", x).view(1, t, Q_HEADS, layer.d)
    q = _rope(_rms_norm(q, q_norm), cos, sin).transpose(1, 2)
    k = linear(f"{L}.k_proj", x).view(1, t, layer.kv, layer.d)
    # Full layers (attention_k_eq_v) take V from k_proj, before the K norm.
    v = k if layer.kind == "global" else linear(f"{L}.v_proj", x)
    v = v.view(1, t, layer.kv, layer.d)
    k = _rope(_rms_norm(k, k_norm), cos, sin).transpose(1, 2)
    v = _rms_norm(v).transpose(1, 2)
    return q, k, v


def _attention(linear, L, layer, x, cos, sin, q_norm, k_norm, past_k, past_v):
    """Gemma4TextAttention.forward with SDPA, scaling 1.0, optional KV cache.

    The sliding window (1024) is longer than every context here, so prefill is
    plain causal and decode attends to the whole cache.
    """
    t = x.shape[1]
    q, k, v = _qkv(linear, L, layer, x, cos, sin, q_norm, k_norm)
    if past_k is not None:
        k = torch.cat((past_k, k), dim=2)
        v = torch.cat((past_v, v), dim=2)
    groups = Q_HEADS // layer.kv
    out = F.scaled_dot_product_attention(
        q,
        _repeat_kv(k, groups),
        _repeat_kv(v, groups),
        is_causal=past_k is None and t > 1,
        scale=1.0,
    )
    out = out.transpose(1, 2).reshape(1, t, Q_HEADS * layer.d)
    return linear(f"{L}.o_proj", out)


def _mlp(linear, x):
    """Gemma4TextMLP.forward (L1081): down(gelu_tanh(gate(x)) * up(x))."""
    gate = F.gelu(linear("mlp.gate_proj", x), approximate="tanh")
    return linear("mlp.down_proj", gate * linear("mlp.up_proj", x))


def _experts(linear, h, ids, weights):
    """Gemma4TextExperts.forward (L1296) over the routed experts 0..7.

    The reference loops over the experts that were hit and adds each one's output
    to the tokens routed to it. Every expert here is evaluated for every token and
    weighted by that token's routing weight for it (zero when not routed), which
    gives the same sum without a data-dependent loop.
    """
    out = torch.zeros_like(h)
    for e in range(ROUTED_EXPERTS):
        w_e = (weights * (ids == e).to(weights.dtype)).sum(dim=-1, keepdim=True)
        gate, up = linear(f"expert{e}.gate_up_proj", h).chunk(2, dim=-1)
        y = linear(f"expert{e}.down_proj", F.gelu(gate, approximate="tanh") * up)
        out = out + (y * w_e).to(out.dtype)
    return out


def _router(h, scale, proj_t, per_expert_scale):
    """Gemma4TextRouter.forward (L1338), bf16: the checkpoint does not quantize it."""
    x = _rms_norm(h) * scale * HIDDEN**-0.5
    probs = torch.softmax((x @ proj_t).float(), dim=-1)
    weights, ids = torch.topk(probs, TOP_K, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    experts = torch.arange(NUM_EXPERTS, device=h.device)
    onehot = (ids[..., None] == experts).to(per_expert_scale.dtype)
    return weights * (onehot @ per_expert_scale).float(), ids


def _decoder(linear, L, layer, x, cos, sin, past_k, past_v, p):
    """Gemma4TextDecoderLayer.forward (L1395): layer_scalar 1, no per-layer input."""
    residual = x
    h = _rms_norm(x, p["input_norm"])
    h = _attention(
        linear, L, layer, h, cos, sin, p["q_norm"], p["k_norm"], past_k, past_v
    )
    h = residual + _rms_norm(h, p["post_attention_norm"])
    residual = h
    mlp = _mlp(linear, _rms_norm(h, p["pre_feedforward_norm"]))
    mlp = _rms_norm(mlp, p["post_feedforward_norm_1"])
    flat = residual.reshape(-1, HIDDEN)
    route_w, route_ids = _router(
        flat, p["router_scale"], p["router_proj_t"], p["per_expert_scale"]
    )
    moe = _experts(
        linear, _rms_norm(flat, p["pre_feedforward_norm_2"]), route_ids, route_w
    )
    moe = _rms_norm(moe.reshape(residual.shape), p["post_feedforward_norm_2"])
    out = residual + _rms_norm(mlp + moe, p["post_feedforward_norm"])
    return out, route_ids


# --------------------------------------------------------------------------
# Inputs and parameters
# --------------------------------------------------------------------------


def _bf16(shape, tag, scale=1.0):
    return (torch.randn(shape, generator=_gen("act", tag)) * scale).to(BF16)


def _norm_weight(n, tag, scale=1.0):
    g = _gen("norm", tag)
    return ((1 + 0.1 * torch.randn(n, generator=g)) * scale).to(BF16)


def _rope_tables(layer, positions):
    """Gemma4TextRotaryEmbedding tables [1, T, d] in bf16.

    Full layers use proportional RoPE: only the first quarter of the frequencies
    is non-zero, so the other dimensions pass through unrotated.
    """
    d = layer.d
    angles = int(layer.rotary_fraction * d // 2)
    inv_freq = 1.0 / layer.rope_theta ** (
        torch.arange(0, 2 * angles, 2, dtype=torch.float32) / d
    )
    inv_freq = torch.cat((inv_freq, torch.zeros(d // 2 - angles)))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(BF16)[None], emb.sin().to(BF16)[None]


def _linear_shapes(L, layer):
    """(name, K, N) of the attention linears of a layer."""
    shapes = [
        (f"{L}.q_proj", HIDDEN, Q_HEADS * layer.d),
        (f"{L}.k_proj", HIDDEN, layer.kv * layer.d),
        (f"{L}.o_proj", Q_HEADS * layer.d, HIDDEN),
    ]
    if layer.kind == "sliding":
        shapes.append((f"{L}.v_proj", HIDDEN, layer.kv * layer.d))
    return shapes


_MLP_SHAPES = [
    ("mlp.gate_proj", HIDDEN, MLP_INTERMEDIATE),
    ("mlp.up_proj", HIDDEN, MLP_INTERMEDIATE),
    ("mlp.down_proj", MLP_INTERMEDIATE, HIDDEN),
]

# Gemma4TextExperts keeps gate_up_proj [E, 2I, H] and down_proj [E, H, I] and
# applies them as x @ W.T, so the FP8 weights here are their transposes.
_EXPERT_SHAPES = [
    s
    for e in range(ROUTED_EXPERTS)
    for s in (
        (f"expert{e}.gate_up_proj", HIDDEN, 2 * MOE_INTERMEDIATE),
        (f"expert{e}.down_proj", MOE_INTERMEDIATE, HIDDEN),
    )
]


def _weights(shapes):
    """Host FP8 weights and their device copies, by Linear name."""
    host = {name: _fp8_weight(k, n, name) for name, k, n in shapes}
    device = {name: _device_weight(k, n, name) for name, k, n in shapes}
    return host, device


def _attention_params(L, layer):
    d = layer.d
    # With scaling 1.0 the trained q/k norms keep the scores small; d**-0.25 does
    # the same for random weights, so the softmax is not one-hot.
    return {
        "q_norm": _norm_weight(d, (L, "q_norm"), d**-0.25),
        "k_norm": _norm_weight(d, (L, "k_norm"), d**-0.25),
    }


def _attention_inputs(L, layer, phase, tag):
    """hidden, cos, sin and (for decode) a bf16 KV cache of DECODE_PAST tokens."""
    if phase == "prefill":
        x = _bf16((1, PREFILL_T, HIDDEN), (tag, "x"))
        cos, sin = _rope_tables(layer, torch.arange(PREFILL_T))
        return x, cos, sin, None, None
    x = _bf16((1, 1, HIDDEN), (tag, "x"))
    cos, sin = _rope_tables(layer, torch.tensor([DECODE_PAST]))
    # Cached keys are normed and rotated, cached values normed.
    past_k = _bf16((1, layer.kv, DECODE_PAST, layer.d), (tag, "pk"), layer.d**-0.25)
    past_v = _bf16((1, layer.kv, DECODE_PAST, layer.d), (tag, "pv"))
    return x, cos, sin, past_k, past_v


# The router sends every token to experts 0..7, the range the hf-adapters routing
# inputs use: the router's columns for those experts are constant (all along the
# direction u of all-ones), the other 120 columns are zero, and every input token
# has a component of 8 along u. Experts 0..7 then score about 10 to 10.6 and the
# rest 0, so the top 8 are 0..7 with a wide margin, and their weights stay
# comparable, so all eight experts contribute.
_ROUTER_DIRECTION = torch.ones(HIDDEN) / HIDDEN**0.5
_ROUTER_INPUT_SHIFT = 8.0


def _router_params(tag):
    proj_t = torch.zeros(HIDDEN, NUM_EXPERTS)
    for e in range(ROUTED_EXPERTS):
        proj_t[:, e] = 1.25 + 0.01 * e
    g = _gen("router", tag)
    return {
        "router_scale": torch.ones(HIDDEN, dtype=BF16),
        "router_proj_t": proj_t.to(BF16),
        "per_expert_scale": (1 + 0.1 * torch.randn(NUM_EXPERTS, generator=g)).to(BF16),
    }


def _decoder_hidden(shape, tag):
    """Hidden states with the routing component along the router's direction."""
    x = torch.randn(shape, generator=_gen("act", tag, "x"))
    return (x + _ROUTER_INPUT_SHIFT * _ROUTER_DIRECTION).to(BF16)


# --------------------------------------------------------------------------
# Section 13a: FP8 Linear projections
# --------------------------------------------------------------------------


class LinearCase(NamedTuple):
    fvt_ids: tuple  # (prefill id, decode id)
    key: str
    entry: str  # hf-adapters entry
    k: int
    n: int
    cores: tuple


LINEAR_CASES = [
    LinearCase(
        ("PAMD-01", "PAMD-02"),
        "q_proj_l0",
        "Linear_2816_4096_layer0",
        2816,
        4096,
        (1, 8, 32),
    ),
    LinearCase(
        ("PAMD-03", "PAMD-04"),
        "kv_proj_l0",
        "Linear_2816_2048_layer0",
        2816,
        2048,
        (1, 8, 32),
    ),
    LinearCase(
        ("PAMD-05", "PAMD-06"),
        "o_proj_l0",
        "Linear_4096_2816_layer0",
        4096,
        2816,
        (1, 8, 32),
    ),
    LinearCase(
        ("PAMD-07", "PAMD-08"),
        "q_proj_l5",
        "Linear_2816_8192_layer5",
        2816,
        8192,
        (1, 16, 32),
    ),
    LinearCase(
        ("PAMD-09", "PAMD-10"),
        "k_proj_l5",
        "Linear_2816_1024_layer5",
        2816,
        1024,
        (1, 16, 32),
    ),
    LinearCase(
        ("PAMD-11", "PAMD-12"),
        "o_proj_l5",
        "Linear_8192_2816_layer5",
        8192,
        2816,
        (1, 16, 32),
    ),
    LinearCase(
        ("PAMD-13", "PAMD-14"),
        "gate_up_proj",
        "Linear_2816_2112_layer0",
        2816,
        2112,
        (1, 3, 32),
    ),
    LinearCase(
        ("PAMD-15", "PAMD-16"),
        "down_proj",
        "Linear_2112_2816_layer0",
        2112,
        2816,
        (1, 3, 32),
    ),
]

_LINEARS = {c.key: c for c in LINEAR_CASES}

LINEAR_PARAMS = [
    pytest.param(c.key, phase, n, id=f"{c.key}-{phase}-cores{n}")
    for c in LINEAR_CASES
    for phase in ("prefill", "decode")
    for n in c.cores
]


class TestFp8Gemma4Linears:
    """Section 13a: each FP8 Linear shape of Gemma-4-26B-A4B-it."""

    @pytest.mark.parametrize("key,phase,sencores", LINEAR_PARAMS)
    def test_fp8_linear_module(self, key, phase, sencores, request):
        """PAMD-01..16: one FP8 Linear at an hf-adapters Linear entry's shape.

        x is the entry's bf16 input ([1, 128, K] prefill, [1, 1, K] decode); the
        output must be bf16 and within the matmul bound of (q_x @ q_w) s_x s_w.
        """
        with expect_known_failure(request):
            case = _LINEARS[key]
            t = PREFILL_T if phase == "prefill" else 1
            q_w, s_w = _fp8_weight(case.k, case.n, case.entry)
            w_dev, s_dev = _device_weight(case.k, case.n, case.entry)
            x = _bf16((1, t, case.k), (case.entry, phase))

            def fn(x):
                records = []
                y = _device_linear({case.entry: (w_dev, s_dev)}, records)(case.entry, x)
                return (y, *records)

            with _cores(sencores):
                y, x2, s_x, _ = _run(fn, (x,))
                assert y.shape == (1, t, case.n), f"output shape {tuple(y.shape)}"
                assert y.dtype == BF16, f"output dtype {y.dtype}"
                _check_linear(case.entry, x2, s_x, y.reshape(-1, case.n), q_w, s_w)


# --------------------------------------------------------------------------
# Section 13b: FP8 Gemma-4 modules
# --------------------------------------------------------------------------


class ModuleCase(NamedTuple):
    fvt_id: str
    key: str
    module: str  # mlp, attention, attention_fp8_cache, experts, decoder
    layer: str
    phase: str
    cores: tuple


MODULE_CASES = [
    ModuleCase("PAMD-17", "mlp_l0-prefill", "mlp", "l0", "prefill", (1, 32)),
    ModuleCase("PAMD-18", "mlp_l0-decode", "mlp", "l0", "decode", (1, 32)),
    ModuleCase("PAMD-19", "attn_l0-prefill", "attention", "l0", "prefill", (1, 8, 32)),
    ModuleCase("PAMD-20", "attn_l0-decode", "attention", "l0", "decode", (1, 8, 32)),
    ModuleCase("PAMD-21", "attn_l5-prefill", "attention", "l5", "prefill", (1, 16, 32)),
    ModuleCase("PAMD-22", "attn_l5-decode", "attention", "l5", "decode", (1, 16, 32)),
    ModuleCase(
        "PAMD-23",
        "attn_l0_fp8_cache-decode",
        "attention_fp8_cache",
        "l0",
        "decode",
        (1, 8, 32),
    ),
    ModuleCase(
        "PAMD-24",
        "attn_l5_fp8_cache-decode",
        "attention_fp8_cache",
        "l5",
        "decode",
        (1, 16, 32),
    ),
    ModuleCase(
        "PAMD-25", "experts_l0-prefill", "experts", "l0", "prefill", (1, 8, 11, 32)
    ),
    ModuleCase(
        "PAMD-26", "experts_l0-decode", "experts", "l0", "decode", (1, 8, 11, 32)
    ),
    ModuleCase("PAMD-27", "decoder_l0-prefill", "decoder", "l0", "prefill", (1, 32)),
    ModuleCase("PAMD-28", "decoder_l0-decode", "decoder", "l0", "decode", (1, 32)),
    ModuleCase("PAMD-29", "decoder_l5-prefill", "decoder", "l5", "prefill", (1, 32)),
    ModuleCase("PAMD-30", "decoder_l5-decode", "decoder", "l5", "decode", (1, 32)),
]

_MODULES = {c.key: c for c in MODULE_CASES}

MODULE_PARAMS = [
    pytest.param(c.key, n, id=f"{c.key}-cores{n}")
    for c in MODULE_CASES
    for n in c.cores
]


def _to_device(params):
    return {k: v.to(DEVICE) for k, v in params.items()}


def _to_float(params):
    return {k: v.float() for k, v in params.items()}


def _run_mlp(case):
    host, device = _weights(_MLP_SHAPES)
    t = PREFILL_T if case.phase == "prefill" else 1
    x = _bf16((1, t, HIDDEN), (case.key, "x"))

    def fn(x):
        records = []
        return (_mlp(_device_linear(device, records), x), *records)

    out, *records = _run(fn, (x,))
    names = []
    ref = _mlp(_cpu_linear(host, names), x.float())
    return [(out, ref, "MLP output")], names, records, host


def _run_attention(case):
    L, layer = case.layer, LAYERS[case.layer]
    host, device = _weights(_linear_shapes(L, layer))
    params = _attention_params(L, layer)
    x, cos, sin, past_k, past_v = _attention_inputs(L, layer, case.phase, case.key)
    dev = _to_device(params)
    decode = past_k is not None

    def fn(x, cos, sin, *past):
        records = []
        pk, pv = past if decode else (None, None)
        out = _attention(
            _device_linear(device, records),
            L,
            layer,
            x,
            cos,
            sin,
            dev["q_norm"],
            dev["k_norm"],
            pk,
            pv,
        )
        return (out, *records)

    args = (x, cos, sin, *((past_k, past_v) if decode else ()))
    out, *records = _run(fn, args)
    names = []
    cpu = _to_float(params)
    ref = _attention(
        _cpu_linear(host, names),
        L,
        layer,
        x.float(),
        cos.float(),
        sin.float(),
        cpu["q_norm"],
        cpu["k_norm"],
        None if past_k is None else past_k.float(),
        None if past_v is None else past_v.float(),
    )
    return [(out, ref, "attention output")], names, records, host


def _run_experts(case):
    host, device = _weights(_EXPERT_SHAPES)
    t = PREFILL_T if case.phase == "prefill" else 1
    h = _bf16((t, HIDDEN), (case.key, "h"))
    g = _gen("route", case.key)
    # Top-8 of experts 0..7: a permutation per token, as the router returns distinct
    # experts; positive weights that sum to 1 per token.
    ids = torch.stack([torch.randperm(ROUTED_EXPERTS, generator=g) for _ in range(t)])
    w = torch.rand(t, TOP_K, generator=g) + 0.1
    w = (w / w.sum(dim=-1, keepdim=True)).to(BF16)

    def fn(h, ids, w):
        records = []
        return (_experts(_device_linear(device, records), h, ids, w), *records)

    out, *records = _run(fn, (h, ids, w))
    names = []
    ref = _experts(_cpu_linear(host, names), h.float(), ids, w.float())
    return [(out, ref, "experts output")], names, records, host


_DECODER_NORMS = (
    "input_norm",
    "post_attention_norm",
    "pre_feedforward_norm",
    "post_feedforward_norm_1",
    "pre_feedforward_norm_2",
    "post_feedforward_norm_2",
    "post_feedforward_norm",
)


def _run_decoder(case):
    L, layer = case.layer, LAYERS[case.layer]
    shapes = _linear_shapes(L, layer) + _MLP_SHAPES + _EXPERT_SHAPES
    host, device = _weights(shapes)
    params = {
        **_attention_params(L, layer),
        **{n: _norm_weight(HIDDEN, (L, n)) for n in _DECODER_NORMS},
        **_router_params(L),
    }
    _, cos, sin, past_k, past_v = _attention_inputs(L, layer, case.phase, case.key)
    t = PREFILL_T if case.phase == "prefill" else 1
    x = _decoder_hidden((1, t, HIDDEN), case.key)
    dev = _to_device(params)
    decode = past_k is not None

    def fn(x, cos, sin, *past):
        records = []
        pk, pv = past if decode else (None, None)
        out, ids = _decoder(
            _device_linear(device, records), L, layer, x, cos, sin, pk, pv, dev
        )
        return (out, ids, *records)

    args = (x, cos, sin, *((past_k, past_v) if decode else ()))
    out, ids, *records = _run(fn, args)
    names = []
    ref, ref_ids = _decoder(
        _cpu_linear(host, names),
        L,
        layer,
        x.float(),
        cos.float(),
        sin.float(),
        None if past_k is None else past_k.float(),
        None if past_v is None else past_v.float(),
        _to_float(params),
    )
    # The router is bf16 on both sides; by construction every token is routed to
    # experts 0..7, with a wide margin over the other 120.
    assert torch.equal(ids.sort(dim=-1).values, ref_ids.sort(dim=-1).values), (
        "the device routed some token to a different set of experts"
    )
    return [(out, ref, "decoder hidden states")], names, records, host


# Static per-layer K scale of the FP8 KV cache (a power of two, as a calibrated
# k_scale is applied exactly).
_K_SCALE = 2.0**-6


def _assert_fp8_neighbour(got, exact):
    """Each FP8 value in ``got`` is one of the two E4M3 values around ``exact``."""
    e = exact.clamp(-FP8_MAX, FP8_MAX)
    exp = torch.floor(torch.log2(e.abs().clamp(min=2.0**-6)))
    step = 2.0 ** (exp - 3)  # E4M3: 3 mantissa bits; subnormal step 2**-9
    err = (got.float() - e).abs()
    assert (err < step).all(), (
        f"new key column: {int((err >= step).sum())} values are not an FP8 "
        f"neighbour of key / k_scale (worst {(err / step).max().item():.2f} steps)"
    )


def _run_attention_fp8_cache(case):
    """PAMD-23/24: decode attention whose K lives in a QFP8WT page cache.

    The cache holds ``pages`` full pages of past keys (positions 0 .. pages*128-1,
    FP8 with the static K scale). The step writes its own key as a new page
    (column 0, the rest of the page zero) with index_copy_, scores Q (the GQA group
    folded into M, per-row FP8 scale) against every page with scaled_bmm, masks the
    keys outside the window and the empty columns, and finishes in bf16 with the V
    cache and o_proj.
    """
    L, layer = case.layer, LAYERS[case.layer]
    host, device = _weights(_linear_shapes(L, layer))
    params = _attention_params(L, layer)
    dev = _to_device(params)
    pages = SLIDING_WINDOW // BLOCK if layer.kind == "sliding" else 16
    pos = pages * BLOCK
    groups = Q_HEADS // layer.kv
    x = _bf16((1, 1, HIDDEN), (case.key, "x"))
    cos, sin = _rope_tables(layer, torch.tensor([pos]))
    g = _gen("cache", case.key)
    past_k = (torch.randn(pages, layer.kv, layer.d, BLOCK, generator=g) * 16).clamp(
        -FP8_MAX, FP8_MAX
    )
    past_k = torch.where(past_k.abs() < 2.0**-6, torch.zeros_like(past_k), past_k)
    past_k = past_k.to(FP8)  # stored values; the keys are these times _K_SCALE
    past_v = _bf16((1, layer.kv, pages * BLOCK, layer.d), (case.key, "pv"))
    nb = pages + 2
    new_page = pages
    host_cache = torch.zeros(nb, layer.kv, layer.d, BLOCK, dtype=FP8)
    host_cache[:pages] = past_k
    cache = zeros_qfp8wt((nb, layer.kv, layer.d, BLOCK))
    copy_tensor(host_cache, cache, non_blocking=False)
    keys = torch.arange((pages + 1) * BLOCK)
    masked = keys > pos  # the empty columns of the new page
    if layer.kind == "sliding":
        masked |= keys <= pos - SLIDING_WINDOW
    mask = masked[None, None, None, :]
    cols = tuple(torch.tensor([p], dtype=torch.int32) for p in range(pages + 1))
    k_scale = torch.tensor(_K_SCALE, dtype=BF16)

    def fn(x, cos, sin, past_v, mask, k_scale, *cols):
        records = []
        linear = _device_linear(device, records)
        q, k, v = _qkv(linear, L, layer, x, cos, sin, dev["q_norm"], dev["k_norm"])
        qf = q.reshape(1, layer.kv, groups, layer.d)
        s_q = torch.ops.spyre.quantscalepertokenfp8(qf)
        q8 = torch.ops.spyre.quantize_fp8_with_scale(qf, s_q)
        page = F.pad(k.transpose(-1, -2), (0, BLOCK - 1))  # [1, KV, d, BLOCK]
        k8 = torch.ops.spyre.quantize_weight_fp8_with_scale(page, k_scale)
        cache.index_copy_(0, cols[-1], k8)
        raw = torch.cat(
            [
                torch.ops.spyre.scaled_bmm(
                    q8, cache.index_select(0, c), out_dtype=torch.float16
                )
                for c in cols
            ],
            dim=-1,
        )
        scores = (raw * s_q * k_scale).float().masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        v_all = torch.cat((past_v, F.pad(v, (0, 0, 0, BLOCK - 1))), dim=2)
        out = (probs.to(v_all.dtype) @ v_all).reshape(1, 1, Q_HEADS * layer.d)
        out = linear(f"{L}.o_proj", out)
        return (out, page, qf, s_q, raw, *records)

    out, page, qf, s_q, raw, *records = _run(
        fn, (x, cos, sin, past_v, mask, k_scale, *cols)
    )

    # The cache: past pages byte-equal, the new page's empty columns zero, and its
    # key column the device's key / k_scale rounded to an FP8 neighbour (the
    # device's rounding of non-representable values is not specified).
    held = cache.cpu()
    expected = host_cache.float()
    expected[new_page] = 0
    expected[new_page, ..., 0] = held[new_page, ..., 0].float()
    assert_cache_holds(cache, expected)
    _assert_fp8_neighbour(held[new_page, ..., 0], page[0, ..., 0].float() / _K_SCALE)
    # The scores: the device's Q quantized with its own per-row scale, against the
    # keys the cache holds, within the matmul bound (fp16, before the scales).
    q8 = (qf.float() / s_q.float()).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
    k_all = expected[: pages + 1].permute(1, 2, 0, 3).reshape(1, layer.kv, layer.d, -1)
    assert_bound(raw, q8 @ k_all, q8.abs() @ k_all.abs())

    # The CPU module, in fp32, with its own quantization.
    names = []
    cpu = _to_float(params)
    linear = _cpu_linear(host, names)
    q, k, v = _qkv(
        linear,
        L,
        layer,
        x.float(),
        cos.float(),
        sin.float(),
        cpu["q_norm"],
        cpu["k_norm"],
    )
    qf_c = q.reshape(1, layer.kv, groups, layer.d)
    s_q_c = qf_c.abs().amax(dim=-1, keepdim=True) / FP8_MAX
    q8_c = (qf_c / s_q_c).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
    page_c = F.pad(k.transpose(-1, -2), (0, BLOCK - 1))[0]
    k_c = host_cache.float()
    k_c[new_page] = (page_c / _K_SCALE).clamp(-FP8_MAX, FP8_MAX).to(FP8).float()
    k_c = k_c[: pages + 1].permute(1, 2, 0, 3).reshape(1, layer.kv, layer.d, -1)
    scores_c = (q8_c @ k_c) * s_q_c * _K_SCALE
    probs_c = torch.softmax(scores_c.masked_fill(mask, float("-inf")), dim=-1)
    v_c = torch.cat((past_v.float(), F.pad(v, (0, 0, 0, BLOCK - 1))), dim=2)
    ref = linear(f"{L}.o_proj", (probs_c @ v_c).reshape(1, 1, Q_HEADS * layer.d))
    return [(out, ref, "attention output")], names, records, host


_RUNNERS = {
    "mlp": _run_mlp,
    "attention": _run_attention,
    "attention_fp8_cache": _run_attention_fp8_cache,
    "experts": _run_experts,
    "decoder": _run_decoder,
}


class TestFp8Gemma4Modules:
    """Section 13b: Gemma-4-26B-A4B-it modules with FP8 linears."""

    @pytest.mark.parametrize("key,sencores", MODULE_PARAMS)
    def test_fp8_gemma4_module(self, key, sencores, request):
        """PAMD-17..30: a module vs the same module on the CPU, as test_with_cpu.

        Every output tensor is compared (rel-L2 < 0.05, bf16, finite) and every
        FP8 Linear inside the module meets the 13a bound against its own inputs.
        """
        with expect_known_failure(request):
            case = _MODULES[key]
            with _cores(sencores):
                outputs, names, records, weights = _RUNNERS[case.module](case)
                for out, ref, what in outputs:
                    _assert_module_output(out, ref, what)
                _check_linears(names, records, weights)
