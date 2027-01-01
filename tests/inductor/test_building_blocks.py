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

import dataclasses
import math
import sys
import unittest
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._dynamo.utils import counters

from torch_spyre._inductor.wsr.for_each_tile import for_each_tile
from torch._inductor.utils import fresh_cache, run_and_get_code
from torch_spyre._C import SpyreTensorLayout, get_device_dtype
from torch_spyre._inductor import spyre_hint  # noqa: F401
from torch_spyre._inductor import config
from torch_spyre._inductor import decompositions as _decompositions

from utils_inductor import (
    DEVICE,
    _compile_and_run,
    compare_with_cpu,
    compare_with_pytorch,
)


class TestBuildingBlocks(unittest.TestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0xAFFE)

    def test_softplus(self):
        # beta * x >= threshold ? x : (log(1 + exp(-abs(beta * x)) + relu(beta * x)
        # Reference: https://github.com/onnx/onnx-mlir/pull/2792
        #
        # TODO: "one" and "minus" should be created inside the function, not passed via parameter
        def softplus(x, beta, threshold, one, minus):
            bx = beta * x
            return torch.where(
                bx >= threshold,
                x,
                torch.log(one + torch.exp(minus * abs(bx))) + F.relu(bx),
            )

        T, D = 128, 64
        beta = 1.0
        threshold = 20.0
        activation = torch.randn(D, T, dtype=torch.float16)

        compare_with_cpu(
            lambda x, beta, threshold, one, minus: softplus(
                x, beta, threshold, one, minus
            ),
            activation,
            torch.full([D, T], beta, dtype=torch.float16),
            torch.full([D, T], threshold, dtype=torch.float16),
            torch.full([D, T], 1.0, dtype=torch.float16),
            torch.full([D, T], -1.0, dtype=torch.float16),
            # aten::where.self is not registered for the Spyre eager dispatch
            run_eager=False,
        )

    def test__simple_attn(self):
        H = 4  # heads per group
        Q = 64  # Q len
        L = 256  # KV len
        D = 128  # head dim
        q = torch.randn(H * Q, D, dtype=torch.float16)
        k = torch.randn(L, D, dtype=torch.float16)
        v = torch.randn(L, D, dtype=torch.float16)
        sm_scale = torch.tensor(1 / (D**0.5), dtype=torch.float16)

        def attn(q, k, v, sm_scale):
            qk = q @ k.transpose(-1, -2).contiguous()
            qk = qk * sm_scale
            p = qk.softmax(dim=-1)
            return p @ v

        compare_with_cpu(
            lambda q, k, v, sm_scale: attn(q, k, v, sm_scale),
            q,
            k,
            v,
            sm_scale.repeat(k.shape[0]),
            # mm on Spyre tensors segfaults in libsenlib without the torch.compile
            # execution context that normally initialises the hardware session
            run_eager=False,
        )

    def test_mlp(self):
        seq_len = 256
        emb_dim = 1024
        x = torch.randn(seq_len, emb_dim, dtype=torch.float16)
        gate_proj_weight = torch.empty(emb_dim, 4 * emb_dim, dtype=torch.float16)
        up_proj_weight = torch.empty(emb_dim, 4 * emb_dim, dtype=torch.float16)
        down_proj_weight = torch.empty(4 * emb_dim, emb_dim, dtype=torch.float16)
        nn.init.kaiming_uniform_(gate_proj_weight)
        nn.init.kaiming_uniform_(up_proj_weight)
        nn.init.kaiming_uniform_(down_proj_weight)

        def mlp(x, gate, up, down):
            gate_out = x @ gate
            up_out = x @ up
            swiglu_out = up_out * F.silu(gate_out)
            out = swiglu_out @ down
            return out

        compare_with_cpu(
            lambda x, g, u, d: mlp(x, g, u, d),
            x,
            gate_proj_weight,
            up_proj_weight,
            down_proj_weight,
            cpu_compile=True,
        )

    def test_rms_norm(self):
        F16_EPS = 1e-6
        T = 128
        D = 256

        activation = torch.randn(D, T, dtype=torch.float16)
        weight = torch.randn(D, dtype=torch.float16)

        args = [
            activation,  # [D, T]
            weight.reshape(D, 1)
            .expand(D, T)
            .contiguous(),  # [D, T] # work around on device broadcast limitation
            torch.full([T], F16_EPS, dtype=torch.float16),  # [T,] # broadcasted scalar
            torch.full([T], D, dtype=torch.float16),  # [T,] # broadcasted scalar
        ]

        # NOTE: To work around reduction dimension restriction,
        #       this version performs rms_norm along dim 0
        #       The inputs and the output should be transposed on the host
        def rms_norm(x, weight, eps, d):
            x_sq = x * x
            x_mean_sq = x_sq.mean(dim=0)
            return (
                x  # [D, T]
                * torch.rsqrt(x_mean_sq + eps)[None, :]  # [D, T]
                * weight
            )  # [D, T]

        # Compare with pytorch native implementation
        def pytorch_fn(x, w, eps, d):
            return F.rms_norm(
                x.mT,
                normalized_shape=[
                    D,
                ],
                weight=weight,
                eps=F16_EPS,
            ).mT

        compare_with_pytorch(rms_norm, pytorch_fn, *args)

        # Compare with cpu implementation
        compare_with_cpu(rms_norm, *args, cpu_compile=True)

    def test_residual_rms_norm_fp32_upcast(self):
        # Regression for the mixed-EA layout gate in
        # _multi_arg_pointwise_layouts. A residual add feeding an fp32-upcast
        # RMSNorm: the add is a computed buffer that gives the upcast -- and
        # thus the reduction-broadcast operand (rsqrt) -- multiple layout
        # candidates, one with its device stick on a non-broadcast axis. The old
        # gate rejected the broadcast mul if ANY candidate was non-broadcast; it
        # now prunes to the broadcast candidate (case 3.1). WITHOUT the residual
        # add the operand got only the broadcast candidate and compiled, so the
        # residual add is essential to the repro.
        B, S, H = 1, 64, 1024
        eps = 1e-6
        hidden = torch.randn(B, S, H, dtype=torch.float16)
        residual = torch.randn(B, S, H, dtype=torch.float16)
        weight = torch.randn(H, dtype=torch.float16)

        def residual_rms_norm(hidden, residual, weight):
            x = (hidden + residual).to(torch.float32)
            var = x.pow(2).mean(-1, keepdim=True)
            normed = x * torch.rsqrt(var + eps)
            return weight * normed.to(torch.float16)

        # Spyre eager mishandles the fp32-upcast staggered layout (a separate,
        # pre-existing issue), so validate the compiled path only.
        compare_with_cpu(
            residual_rms_norm,
            hidden,
            residual,
            weight,
            cpu_compile=False,
            run_eager=False,
        )

    def test_rms_norm_fp32_upcast_non_normalized_input_stick(self):
        # Gemma 4's embedding output can enter a compiled decoder block with
        # the sequence dimension as its device stick. RMSNorm must restick the
        # input before its fp16-to-fp32 upcast: the reduction result is STANDARD
        # and has to broadcast along the normalized axis against the staggered
        # upcast tensor.
        B, S = 1, 64
        eps = 1e-6
        for H in (1536, 3840):
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(hidden_size=H, dtype=dtype):
                    hidden = torch.randn(B, S, H, dtype=dtype)
                    weight = torch.randn(H, dtype=dtype)

                    def rms_norm(hidden, weight):
                        x = hidden.to(torch.float32)
                        var = x.pow(2).mean(-1, keepdim=True)
                        normed = x * torch.rsqrt(var + eps)
                        return weight * normed.to(dtype)

                    expected = rms_norm(hidden, weight)
                    hidden_layout = SpyreTensorLayout(
                        hidden.size(), hidden.stride(), hidden.dtype, [0, 2, 1]
                    )
                    hidden_device = hidden.to(device_layout=hidden_layout)
                    weight_device = weight.to(DEVICE)
                    actual = torch.compile(rms_norm)(hidden_device, weight_device).cpu()
                    torch.testing.assert_close(
                        actual,
                        expected,
                        atol=0.1,
                        rtol=0.1,
                    )

    def test_chained_rms_norm_fp32_upcast(self):
        B, S, H = 1, 64, 2816
        eps = 1e-6
        residual = torch.randn(B, S, H, dtype=torch.float16) / 4
        dense = torch.randn(B, S, H, dtype=torch.float16) / 4
        moe = torch.randn(S, H, dtype=torch.float16) / 4
        weight1 = torch.randn(H, dtype=torch.float16) / 4
        weight2 = torch.randn(H, dtype=torch.float16) / 4
        scale = torch.tensor([0.5], dtype=torch.float16)

        def rms_norm(x, weight):
            x32 = x.to(torch.float32)
            var = x32.pow(2).mean(-1, keepdim=True)
            return (x32 * torch.rsqrt(var + eps)).to(x.dtype) * weight

        def chained_rms_norm(residual, dense, moe, weight1, weight2, scale):
            moe_out = rms_norm(moe, weight1).reshape_as(dense)
            ffn_out = rms_norm(dense + moe_out, weight2)
            return (residual + ffn_out) * scale

        compare_with_cpu(
            chained_rms_norm,
            residual,
            dense,
            moe,
            weight1,
            weight2,
            scale,
            cpu_compile=False,
            run_eager=False,
        )

    def test_mixed_ea_staggered_broadcaster_fp16(self):
        # Case 3.2 of the mixed-EA rule: the *staggered* operand is the
        # size-1-stick broadcaster (fp16 produced by an fp32->fp16 downcast,
        # FP32_TO_DL16) combined with a STANDARD full operand. A broadcastable
        # staggered operand reads only element zero of each stick, so its
        # within-stick ordering is unobservable and the op can produce a STANDARD
        # output.
        x = torch.randn(4, 1, dtype=torch.float32)  # -> .to(f16): staggered bcast
        w = torch.randn(4, 64, dtype=torch.float16)  # STANDARD full

        def fn(x, w):
            return torch.add(x.to(torch.float16), w)

        compare_with_cpu(fn, x, w, cpu_compile=False, run_eager=False)

    def test_mixed_ea_noncanonical_staggered_broadcaster_fp16(self):
        # Gemma 4 vision RMSNorm produces its mean in fp32, then downcasts it
        # before subtracting it from a full bf16 activation. The downcast keeps
        # the reduction's noncanonical device geometry, but its stick is sparse;
        # the FP32_TO_DL16 ordering is therefore unobservable to the broadcast.
        x = torch.rand(1, 280, 6912, dtype=torch.bfloat16)

        def fn(x):
            xf = x.to(torch.float32)
            mean = xf.mean(-1, keepdim=True)
            centered = xf - mean
            variance = (centered * centered).mean(-1, keepdim=True)
            inv = torch.rsqrt(variance + 1e-6).to(x.dtype)
            return (x - mean.to(x.dtype)) * inv

        compare_with_cpu(fn, x, cpu_compile=False, run_eager=False)

    def test_mixed_ea_staggered_broadcaster_fp32(self):
        # Case 3.2 with an fp32-physical staggered broadcaster (DL16_TO_FP32).
        # The mixed-EA gate allows it, being physically the equivalent
        # all-STANDARD fp32 broadcast, and the backend now emits an fp32
        # broadcast along the stick axis.
        x = torch.randn(4, 1, dtype=torch.float16)  # -> .to(f32): staggered bcast
        w = torch.randn(4, 64, dtype=torch.float32)  # STANDARD full

        def fn(x, w):
            return torch.add(x.to(torch.float32), w)

        compare_with_cpu(fn, x, w, cpu_compile=False, run_eager=False)

    def test_flash_attention(self):
        B, H, L, D = 1, 8, 256, 64
        block_size = 128

        Q = torch.randn(B, H, L, D, dtype=torch.float16)
        K = torch.randn(B, H, L, D, dtype=torch.float16)
        V = torch.randn(B, H, L, D, dtype=torch.float16)

        def flash(Q, K, V, block_size):
            output = torch.zeros_like(Q)
            M = torch.full(
                (B, H, L), float("-inf"), device=Q.device, dtype=torch.float16
            )
            denominator = torch.zeros((B, H, L), device=Q.device, dtype=torch.float16)
            scale = 1.0 / math.sqrt(D)

            for start in range(0, L, block_size):
                end = start + block_size
                K_block = K[:, :, start:end, :]
                V_block = V[:, :, start:end, :]
                K_block_T = K_block.transpose(-1, -2).contiguous()

                scores = torch.matmul(Q, K_block_T) * scale  # B, H, L, Block
                scores = scores.transpose(-1, -2).contiguous()  # avoid stick reduction
                block_max = torch.amax(scores, dim=-2)
                max_running = torch.maximum(M, block_max)

                exp_scores = torch.exp(
                    scores - max_running.unsqueeze(-2)
                )  # B, H, Block, L
                correction = torch.exp(M - max_running)

                denominator = denominator * correction + exp_scores.sum(dim=-2)
                output = output * correction.unsqueeze(-1) + torch.bmm(
                    exp_scores.transpose(-1, -2).flatten(0, 1), V_block.flatten(0, 1)
                ).unflatten(0, (B, H))

                M = max_running

            return output / denominator.unsqueeze(-1)

        def sdpa_ref(Q, K, V, block_size):
            return F.scaled_dot_product_attention(Q, K, V)

        compare_with_pytorch(
            flash,
            sdpa_ref,
            Q,
            K,
            V,
            block_size,
            atol=0.1,
            rtol=0.1,
        )

    @mock.patch(
        "torch_spyre._inductor.decompositions._sdpa_kv_block_sizes",
        new=lambda _: [64],
    )
    def test_sdpa_lk_uses_for_each_tile(self):
        """Multiple K/V blocks lower to one counted loop instead of unrolling."""
        batch, heads, query_length, kv_length, head_dim = 1, 2, 64, 128, 128
        query = torch.randn(batch, heads, query_length, head_dim, dtype=torch.float16)
        key = torch.randn(batch, heads, kv_length, head_dim, dtype=torch.float16)
        value = torch.randn(batch, heads, kv_length, head_dim, dtype=torch.float16)

        def sdpa(query, key, value):
            return F.scaled_dot_product_attention(query, key, value)

        expected = sdpa(query, key, value)
        actual, sources = run_and_get_code(
            torch.compile(sdpa, dynamic=False),
            query.to("spyre"),
            key.to("spyre"),
            value.to("spyre"),
        )

        torch.testing.assert_close(actual.cpu(), expected, atol=0.1, rtol=0.1)
        self.assertEqual(sum(source.count("LoopSpec(") for source in sources), 1)
        self.assertNotIn("while_loop_carry_snapshot", "\n".join(sources))

    def test_chained_matched_attention_compiles(self):
        """Two attentions fused post-grad compile and match CPU (#6418).

        Upstream fuse_attention rewrites each bmm -> softmax -> bmm into
        _scaled_dot_product_fused_attention_overrideable after AOT decomposition,
        and fallback_random chains the second behind the first with control_deps.
        The chain names the first one's unread logsumexp and other seed buffers,
        which deadcode_elimination removed; the scheduler then raised KeyError.
        A direct F.scaled_dot_product_attention is decomposed during AOT tracing
        and never takes this path. The fusion is off in Spyre compiles (#7185), so
        this test turns it back on to keep covering the chain.
        """

        def attn(q, k, v):
            return torch.bmm(torch.bmm(q, k.transpose(1, 2)).softmax(-1), v)

        def fn(q, k, v):
            a1 = attn(q, k, v)
            return a1, attn(a1, k, v)

        # Only q is scaled, by 1/sqrt(64).
        # logits are ~N(0, 1), so neither softmax is near uniform and
        # a wrong first attention moves both outputs by up to ~|a1| ~ 1,
        # far above the tolerance.
        q = torch.randn(2, 64, 64, dtype=torch.float16) * 0.125
        k = torch.randn(2, 64, 64, dtype=torch.float16)
        v = torch.randn(2, 64, 64, dtype=torch.float16)
        expected = fn(q.float(), k.float(), v.float())
        # fuse_attention runs in the joint graph, which a warm AOT/FX cache skips.
        # start cold so the pattern match (and the chain) always happen.
        torch._dynamo.reset()
        counters.clear()
        with (
            fresh_cache(),
            mock.patch(
                "torch_spyre._inductor.patches._attention_fusion_disabled",
                return_value=False,
            ),
        ):
            actual = torch.compile(fn, dynamic=False)(
                q.to(DEVICE), k.to(DEVICE), v.to(DEVICE)
            )
        # Both must be pattern-matched, or the test no longer covers the chain.
        self.assertEqual(counters["inductor"]["fuse_attention"], 2)
        # fp32 reference on the same fp16 values. The second attention's
        # logits (a1 . k) reach ~15, where fp16 spacing is 2**-7, which moves
        # its softmax weights by ~0.8%, ~2e-2 on outputs up to ~3 (max 2.1e-2
        # measured on x86_64 over 5 seeds; the first attention, 6.6e-3).
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got.cpu().float(), ref, atol=3e-2, rtol=1e-2)

    def test_causal_sdpa_unpadded_kv_no_inf(self):
        """Regression: causal SDPA must not produce inf when seqlen_kv % 64 != 0.

        The flash-attention decomposition tiles the kv dimension into 64-wide
        sticks. When seqlen_kv is not a multiple of 64 the final stick's padding
        lanes are uninitialized; the elementwise exp() over those garbage lanes
        overflows fp16 and poisons the numerator matmul, corrupting the output to
        inf. The fix seeds those lanes to exp(-inf)=0 via SAMV coordinate masking
        (see _POINTWISE_PADDING_MASK_VALUE in
        torch_spyre/_inductor/codegen/superdsc.py).

        Checks (per sequence length): (1) FINITENESS — no inf/nan, the property
        the bug directly violated; (2) ACCURACY — closeness to the CPU reference.
        The chosen tolerance (0.3) is deliberately loose: it comfortably passes
        the correct fp16 result (measured max abs diff <= ~0.11 for these sizes)
        while still catching a corrupted output, which manifests as inf or an
        error of order ~5. A tighter fp16-precision bound would be flaky for a
        reason unrelated to this fix.

        Scope note: only single-stick / multiple-of-64 lengths are checked for
        accuracy. Partial-multi-stick lengths (e.g. S=65) have a separate,
        pre-existing accuracy issue that also affects the dense (non-causal)
        path and is unrelated to this inf fix, so they are excluded from the
        accuracy assertion. S=13 and S=63 read back all-inf before the fix; S=64
        (one full stick) was already correct.
        """
        B, H, D = 1, 8, 128

        def sdpa(q, k, v):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)

        for S in (13, 63, 64):
            q = torch.randn(B, H, S, D, dtype=torch.float16)
            k = torch.randn(B, H, S, D, dtype=torch.float16)
            v = torch.randn(B, H, S, D, dtype=torch.float16)
            out = _compile_and_run(sdpa, (q, k, v), DEVICE)
            # (1) Finiteness — the direct signature of the bug.
            self.assertTrue(
                torch.isfinite(out).all(),
                msg=f"causal SDPA produced non-finite output at seqlen_kv={S} "
                f"(inf={int(torch.isinf(out).sum())}, "
                f"nan={int(torch.isnan(out).sum())})",
            )
            # (2) Accuracy — catches "finite but wrong" regressions. Reuses the
            # already-computed `out` via target= (no recompile). Loose tolerance
            # separates the correct result (<=~0.11) from corruption (~5); see
            # docstring.
            compare_with_pytorch(sdpa, sdpa, q, k, v, atol=0.3, rtol=0.3, target=out)

    def _run_granite_gqa_with_finite_broadcast_mask(
        self,
        LQ,
        *,
        dtype=torch.float16,
        LK=128,
        kv_padding=0,
        transposed_inputs=False,
        reshape_output=False,
    ):
        B, H, N_KV, D = 1, 32, 8, 128

        def sdpa(q, k, v, mask):
            result = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=0.0,
                scale=D**-0.5,
                enable_gqa=True,
            )
            if reshape_output:
                return result.transpose(1, 2).reshape(B, LQ, H * D)
            return result

        if transposed_inputs:
            # Match the model's post-RoPE tensors: logical BHLD views backed by
            # physical BLHD storage.
            q = torch.randn(B, LQ, H, D, dtype=dtype).transpose(1, 2)
            k = torch.randn(B, LK, N_KV, D, dtype=dtype).transpose(1, 2)
            v = torch.randn(B, LK, N_KV, D, dtype=dtype).transpose(1, 2)
        else:
            q = torch.randn(B, H, LQ, D, dtype=dtype)
            k = torch.randn(B, N_KV, LK + kv_padding, D, dtype=dtype)[:, :, :LK, :]
            v = torch.randn(B, N_KV, LK + kv_padding, D, dtype=dtype)[:, :, :LK, :]
        query_positions = torch.arange(LK - LQ, LK).view(1, 1, LQ, 1)
        key_positions = torch.arange(LK).view(1, 1, 1, LK)
        mask = torch.where(
            key_positions <= query_positions,
            torch.tensor(0.0, dtype=dtype),
            torch.tensor(torch.finfo(dtype).min / 2, dtype=dtype),
        )
        self.assertEqual(mask.shape, (B, 1, LQ, LK))

        expected = sdpa(q, k, v, mask)
        q_dev = q.to("spyre")
        if kv_padding:
            # Preserve the prefix view on device. Calling k.to("spyre")
            # directly would make a compact copy and miss the production
            # static-cache layout this regression covers.
            k_dev = k._base.to("spyre")[:, :, :LK, :]
            v_dev = v._base.to("spyre")[:, :, :LK, :]
        else:
            k_dev = k.to("spyre")
            v_dev = v.to("spyre")
        mask_dev = mask.to("spyre")
        actual = torch.compile(sdpa, dynamic=False)(q_dev, k_dev, v_dev, mask_dev).cpu()
        tolerance = 0.2 if dtype is torch.bfloat16 else 0.1
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)

    def test_granite_gqa_decode_with_finite_mask(self):
        """Decode SDPA uses all KV chunks through an unnamed broadcast mask."""
        self._run_granite_gqa_with_finite_broadcast_mask(LQ=1)

    def test_gqa_decode_group_tiling_with_projected_query_layout(self):
        """GQA tiling must rebase the noncanonical Q layout from projection."""
        batch, query_heads, kv_heads, query_length, kv_length, head_dim = (
            1,
            16,
            4,
            1,
            512,
            128,
        )
        dtype = torch.bfloat16

        def sdpa(query, key, value, mask):
            return F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=0.0,
                scale=0.0078125,
                enable_gqa=True,
            )

        query = torch.randn(
            batch, query_length, query_heads, head_dim, dtype=dtype
        ).transpose(1, 2)
        key = torch.zeros(batch, kv_heads, kv_length, head_dim, dtype=dtype)
        value = torch.zeros(batch, kv_heads, kv_length, head_dim, dtype=dtype)
        key[:, :, 59:65, :] = torch.randn(batch, kv_heads, 6, head_dim, dtype=dtype)
        value[:, :, 59:65, :] = torch.randn(batch, kv_heads, 6, head_dim, dtype=dtype)
        mask = torch.full(
            (batch, query_heads, query_length, kv_length),
            torch.finfo(dtype).min / 2,
            dtype=dtype,
        )
        mask[..., 59:65] = 0

        # Match the factorized physical layout emitted by Granite's compiled
        # Q projection and RoPE path while retaining logical BHLD strides.
        elems_per_stick = SpyreTensorLayout(query.shape, dtype).elems_per_stick()
        query_layout = SpyreTensorLayout(
            device_size=[
                head_dim // elems_per_stick,
                1,
                1,
                1,
                1,
                query_heads,
                elems_per_stick,
            ],
            stride_map=[
                elems_per_stick,
                -1,
                -1,
                -1,
                elems_per_stick,
                head_dim,
                1,
            ],
            device_dtype=get_device_dtype(dtype),
            valid_elements={
                (0, 6): head_dim,
                (1,): 1,
                (2,): 1,
                (3,): 1,
                (4,): 1,
                (5,): query_heads,
            },
        )

        select_sdpa_tiling = _decompositions._select_sdpa_tiling

        def tiled_group(**kwargs):
            return dataclasses.replace(
                select_sdpa_tiling(**kwargs), num_group_tiles=query_heads // kv_heads
            )

        expected = sdpa(query, key, value, mask)
        # The default decode plan keeps G visible inside the K/V scan (one
        # loop). A forced G-tile loop keeps the tiled-group path, where the Q
        # layout must be rebased, covered (a G-tile loop around the scan).
        for name, selector, expected_loops in (
            ("group_visible", None, 1),
            ("group_tiled", tiled_group, 2),
        ):
            with self.subTest(plan=name):
                patch = (
                    mock.patch.object(
                        _decompositions, "_select_sdpa_tiling", side_effect=selector
                    )
                    if selector is not None
                    else mock.patch.object(
                        _decompositions, "_select_sdpa_tiling", new=select_sdpa_tiling
                    )
                )
                # A fresh cache: the patched selector is not part of the compile
                # cache key, so a cached compile of the same graph would be reused.
                with fresh_cache(), patch:
                    torch._dynamo.reset()
                    actual, sources = run_and_get_code(
                        torch.compile(sdpa, dynamic=False),
                        query.to("spyre", device_layout=query_layout),
                        key.to("spyre"),
                        value.to("spyre"),
                        mask.to("spyre"),
                    )
                torch.testing.assert_close(actual.cpu(), expected, atol=0.01, rtol=0.01)
                self.assertEqual(
                    sum(source.count("LoopSpec(") for source in sources),
                    expected_loops,
                )

    def test_granite_gqa_prefill_with_finite_broadcast_mask(self):
        """Prefill SDPA accepts the model's ``[B,1,Lq,Lk]`` causal mask.

        The mask deliberately remains unexpanded and unnamed. Expanding or
        naming its singleton head dimension would hide the Hugging Face path.
        """
        self._run_granite_gqa_with_finite_broadcast_mask(LQ=128)

    @mock.patch(
        "torch_spyre._inductor.decompositions._sdpa_kv_block_sizes",
        new=lambda _: [64],
    )
    @config.patch(
        {
            "cpsat_time_limit_seconds": 30,
        }
    )
    def test_granite_gqa_prefill_noncontiguous_kv_prefix(self):
        """The Lk loop streams a padded cache prefix one tile at a time."""
        self._run_granite_gqa_with_finite_broadcast_mask(
            LQ=128,
            LK=128,
            kv_padding=64,
        )

    @mock.patch(
        "torch_spyre._inductor.decompositions._sdpa_kv_block_sizes",
        new=lambda _: [64],
    )
    @config.patch(
        {
            "cpsat_time_limit_seconds": 30,
        }
    )
    def test_noncontiguous_kv_prefix_keeps_one_tile_fallback(self):
        """A declined direct read retains the contracted one-tile staging copy."""
        # The direct-read test above compiles the same helper and shapes. Make
        # sure this test re-enters Inductor while the proof function is mocked.
        torch._dynamo.reset_code_caches()
        torch._inductor.codecache.FxGraphCache.clear()
        copy_sizes = []

        def decline_direct_read(_consumer, copy_op, _record):
            copy_sizes.append(tuple(int(size) for size in copy_op.get_size()))
            return None, "forced fallback for test"

        with mock.patch(
            "torch_spyre._inductor.read_copy_elision._prove_matmul_direct_read",
            side_effect=decline_direct_read,
        ) as prove:
            self._run_granite_gqa_with_finite_broadcast_mask(
                LQ=128,
                LK=128,
                kv_padding=64,
            )

        self.assertTrue(prove.called, "expected a direct-read proof attempt")
        self.assertIn(
            (1, 64, 1, 8, 128),
            copy_sizes,
            "the fallback was not the contracted one-Lk-tile staging buffer",
        )

    @mock.patch(
        "torch_spyre._inductor.decompositions._sdpa_kv_block_sizes",
        new=lambda _: [64],
    )
    # patch the cpsat time to bypass the CI job stall timeout
    @config.patch(
        {
            "cpsat_time_limit_seconds": 30,
        }
    )
    def test_noncontiguous_kv_prefix_direct_read_respects_span_limit(self):
        """A direct read held past the per-core span limit keeps its staging copy.

        Work division checks the limit against the copy; the direct read addresses
        the source, which can sweep further per core. A 1-byte limit forces the
        proof's span check to decline, and the result is still correct.
        """
        from torch_spyre._inductor import read_copy_elision

        torch._dynamo.reset_code_caches()
        torch._inductor.codecache.FxGraphCache.clear()
        prove = read_copy_elision._prove_matmul_direct_read
        details = []

        def record_detail(consumer, copy_op, record):
            direct_op, detail = prove(consumer, copy_op, record)
            details.append(detail)
            return direct_op, detail

        with (
            mock.patch.object(
                read_copy_elision, "_direct_read_span_limit", return_value=1
            ),
            mock.patch.object(
                read_copy_elision,
                "_prove_matmul_direct_read",
                side_effect=record_detail,
            ),
        ):
            self._run_granite_gqa_with_finite_broadcast_mask(
                LQ=128,
                LK=128,
                kv_padding=64,
            )

        self.assertTrue(details, "expected a direct-read proof attempt")
        self.assertTrue(
            any("per-core span" in detail for detail in details),
            f"the span check did not decline the direct read: {details}",
        )

    @mock.patch(
        "torch_spyre._inductor.decompositions._sdpa_query_tile_sizes",
        new=lambda _: [64],
    )
    @mock.patch(
        "torch_spyre._inductor.decompositions._sdpa_kv_block_sizes",
        new=lambda _: [64],
    )
    # patch the cpsat time to bypass the CI job stall timeout
    @config.patch(
        {
            "cpsat_time_limit_seconds": 30,
        }
    )
    def test_granite_gqa_prefill_four_by_four_sequence_tiling(self):
        """Exercise Granite's transposed attention inputs and fused consumer."""
        self._run_granite_gqa_with_finite_broadcast_mask(
            LQ=256,
            dtype=torch.bfloat16,
            LK=256,
            transposed_inputs=True,
            reshape_output=True,
        )

    # patch the cpsat time to bypass the CI job stall timeout
    @config.patch(
        {
            "cpsat_time_limit_seconds": 30,
        }
    )
    def test_siglip_multicrop_attention_span(self):
        """A seven-crop SigLIP prefill must fit each tiled BMM under 256 MB."""
        B, H, L, D = 7, 16, 576, 128
        generator = torch.Generator().manual_seed(1337)
        q = torch.randn((B, L, H, D), dtype=torch.bfloat16, generator=generator)
        k = torch.randn((B, L, H, D), dtype=torch.bfloat16, generator=generator)
        v = torch.randn((B, L, H, D), dtype=torch.bfloat16, generator=generator)

        def sdpa(q, k, v):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                dropout_p=0.0,
                scale=72**-0.5,
            )

        expected = sdpa(q, k, v)
        actual = torch.compile(sdpa, dynamic=False)(
            q.to("spyre"), k.to("spyre"), v.to("spyre")
        ).cpu()
        torch.testing.assert_close(actual, expected, atol=0.2, rtol=0.2)

    def test_ministral_vision_transposed_value_span(self):
        """Stick-aligned KV tiles keep Pixtral's transposed V under 256 MiB."""
        B, H, L, D = 1, 16, 3520, 128
        generator = torch.Generator().manual_seed(1337)
        q = torch.randn((B, H, L, D), dtype=torch.bfloat16, generator=generator)
        k = torch.randn((B, H, L, D), dtype=torch.bfloat16, generator=generator)
        v = torch.randn((B, L, H, D), dtype=torch.bfloat16, generator=generator)
        mask = torch.zeros((B, 1, L, L), dtype=torch.bfloat16)

        def sdpa(q, k, v, mask):
            return F.scaled_dot_product_attention(
                q,
                k,
                v.transpose(1, 2),
                attn_mask=mask,
                dropout_p=0.0,
                scale=D**-0.5,
            )

        actual = torch.compile(sdpa, dynamic=False)(
            q.to("spyre"),
            k.to("spyre"),
            v.to("spyre"),
            mask.to("spyre"),
        ).cpu()
        self.assertTrue(torch.isfinite(actual).all())

    def test_siglip_multicrop_attention_from_flat_projection(self):
        """A rank-3 projection may feed the tiled K transpose without a copy.

        SigLIP projects K as [B, L, H*D], views it as [B, L, H, D], and
        transposes it to [B, H, L, D].  The per-tile K restickify therefore
        reads the projection's last host coordinate as the dense mixed-radix
        expression D*head + feature.  This must remain a direct read of the
        projection rather than requiring k_blk.contiguous().
        """
        B, H, L, D, IN = 7, 16, 576, 128, 64
        generator = torch.Generator().manual_seed(1337)
        x = torch.randn((B, L, IN), dtype=torch.bfloat16, generator=generator)
        w = torch.randn((H * D, IN), dtype=torch.bfloat16, generator=generator) / 8
        q = torch.randn((B, H, L, D), dtype=torch.bfloat16, generator=generator)
        v = torch.randn((B, H, L, D), dtype=torch.bfloat16, generator=generator)

        def sdpa(x, w, q, v):
            k = F.linear(x, w).view(B, L, H, D).transpose(1, 2)
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=0.0,
                scale=72**-0.5,
            )

        expected = sdpa(x, w, q, v)
        actual = torch.compile(sdpa, dynamic=False)(
            x.to("spyre"), w.to("spyre"), q.to("spyre"), v.to("spyre")
        ).cpu()
        torch.testing.assert_close(actual, expected, atol=0.2, rtol=0.2)

    def test_grouped_sdpa_from_packed_rows(self):
        """A packed row dimension may be viewed as batch x sequence.

        The per-tile K restickify reads its physical row coordinate as the
        dense flattening ``L * batch + sequence``.  Input padding must account
        for all batches instead of assuming one symbol per physical dimension.
        """
        heads, head_dim = 12, 64
        generator = torch.Generator().manual_seed(4676)
        for group, extent in ((2, 63), (2, 64), (4, 512)):
            with self.subTest(group=group, extent=extent):
                rows = group * extent
                q, k, v = (
                    torch.randn(
                        (rows, heads, head_dim),
                        dtype=torch.float16,
                        generator=generator,
                    )
                    for _ in range(3)
                )
                mask = torch.zeros(group, 1, 1, extent, dtype=torch.float16)

                def sdpa_grouped(q_rows, k_rows, v_rows, mask):
                    def unpack(x):
                        return x.reshape(group, extent, heads, head_dim).transpose(1, 2)

                    attn = F.scaled_dot_product_attention(
                        unpack(q_rows),
                        unpack(k_rows),
                        unpack(v_rows),
                        attn_mask=mask,
                        scale=head_dim**-0.5,
                    )
                    return attn.transpose(1, 2).reshape(rows, heads, head_dim)

                expected = sdpa_grouped(q, k, v, mask)
                actual = torch.compile(sdpa_grouped, fullgraph=True, dynamic=False)(
                    q.to("spyre"),
                    k.to("spyre"),
                    v.to("spyre"),
                    mask.to("spyre"),
                ).cpu()
                torch.testing.assert_close(
                    actual,
                    expected,
                    atol=0.1,
                    rtol=0.1,
                )

    def test_sdpa_head_tiles_limit_heads_per_tile(self):
        """The hint value is a tile count, not a per-tile head extent."""
        # The backend entry point loaded by ``import torch`` has already
        # registered this module. Fetch it without importing torch_spyre here.
        decompositions = sys.modules["torch_spyre._inductor.decompositions"]
        num_head_tiles = decompositions._sdpa_num_head_tiles

        self.assertEqual(num_head_tiles(32), 8)
        self.assertEqual(num_head_tiles(16), 4)
        self.assertEqual(num_head_tiles(14), 7)

    def test_granite_gqa_prefill_sequence_tiling(self):
        """Native GQA remains unexpanded when Lq exceeds one sequence tile."""
        self._run_granite_gqa_with_finite_broadcast_mask(
            LQ=1024,
            dtype=torch.bfloat16,
            LK=1024,
            transposed_inputs=True,
            reshape_output=True,
        )

    @unittest.skip(
        "Test skipped solely because of runtime.  It passes but takes over 10 minutes."
    )
    @mock.patch(
        "torch_spyre._inductor.decompositions._sdpa_query_tile_sizes",
        new=lambda _: [64],
    )
    @mock.patch(
        "torch_spyre._inductor.decompositions._sdpa_kv_block_sizes",
        new=lambda _: [64],
    )
    def test_granite_gqa_prefill_grouped_sixteen_by_sixteen_tiling(self):
        """Sixteen KV loop groups preserve Granite's online-softmax carries."""
        self._run_granite_gqa_with_finite_broadcast_mask(
            LQ=1024,
            dtype=torch.bfloat16,
            LK=1024,
            transposed_inputs=True,
            reshape_output=True,
        )

    def test_refactored_plain_bundle_codegen(self):
        """Pointwise ops fuse into one bundle via the refactored codegen path."""

        def fn(x, y, z):
            # Three separate pointwise ops — the scheduler should fuse them
            # into one FusedSchedulerNode, exercising _codegen_into_kernel.
            a = x + y
            b = a * z
            return b - x

        T, D = 128, 64
        x = torch.randn(T, D, dtype=torch.float16)
        y = torch.randn(T, D, dtype=torch.float16)
        z = torch.randn(T, D, dtype=torch.float16)

        compare_with_cpu(fn, x, y, z, run_eager=False)

    def test_mixed_plain_and_loop_bundle_codegen(self):
        """Plain op + for_each_tile op fuse into one bundle; LoopSpec must appear."""
        T, D = 128, 64
        x_cpu = torch.randn(T, D, dtype=torch.float16)
        x_dev = x_cpu.to("spyre")

        def tiled_neg(y):
            def body(_, ops):
                (y_tile,) = ops
                return None, torch.neg(y_tile)

            return for_each_tile(body, (y,), dims=(0,), tile_size=T // 2, out_dim=0)[1]

        def fn(x):
            # abs is a plain SchedulerNode; neg inside the loop becomes a
            # CountedLoopSchedulerNode.  The two must fuse into one bundle.
            return tiled_neg(torch.abs(x))

        cfn = torch.compile(fn, fullgraph=True)
        spyre_result, source_codes = run_and_get_code(cfn, x_dev)
        self.assertTrue(len(source_codes) > 0)
        self.assertIn(
            "LoopSpec(",
            source_codes[0],
            "CountedLoopSchedulerNode must produce a LoopSpec in the bundle",
        )

        cpu_result = torch.neg(torch.abs(x_cpu))
        torch.testing.assert_close(spyre_result.cpu(), cpu_result, atol=1e-3, rtol=1e-3)

    def test_tiled_symbol_trip_counts_populated_via_compile(self):
        """OpSpec.tiled_symbol_trip_counts reflects each tiled symbol's own
        loop trip count after a real coarse-tiled compilation.
        """
        from torch_spyre._inductor import spyre_kernel

        T, D = 128, 64
        x_cpu = torch.randn(T, D, dtype=torch.float16)
        x_dev = x_cpu.to("spyre")

        def fn(x):
            def body(_, ops):
                (x_tile,) = ops
                return None, x_tile + x_tile

            return for_each_tile(body, (x,), dims=(0,), tile_size=T // 2, out_dim=0)[1]

        captured_op_specs = []
        original_create_op_spec = spyre_kernel.SpyreKernel.create_op_spec

        def _capturing_create_op_spec(self, *args, **kwargs):
            op_spec = original_create_op_spec(self, *args, **kwargs)
            captured_op_specs.append(op_spec)
            return op_spec

        with mock.patch.object(
            spyre_kernel.SpyreKernel,
            "create_op_spec",
            _capturing_create_op_spec,
        ):
            compiled = torch.compile(fn, fullgraph=True)
            compiled(x_dev)

        tiled_specs = [s for s in captured_op_specs if s.tiled_symbols]
        self.assertTrue(tiled_specs, "expected at least one tiled OpSpec")
        op_spec = tiled_specs[0]
        tiled_syms = {s for level in op_spec.tiled_symbols for s in level}
        self.assertTrue(tiled_syms.issubset(op_spec.tiled_symbol_trip_counts.keys()))
        for sym in tiled_syms:
            self.assertEqual(op_spec.tiled_symbol_trip_counts[sym], 2)


FrontendPoolAllocationTestBuildingBlocks = config.patch(
    {"frontend_pool_allocation": True}
)(type("FrontendPoolAllocationTestBuildingBlocks", (TestBuildingBlocks,), {}))


def test_tensor_arg_has_no_tile_advance_fields():
    from torch_spyre._inductor.op_spec import TensorArg

    field_names = {f.name for f in dataclasses.fields(TensorArg)}
    assert "tile_advance_expr" not in field_names
    assert "full_tiled_extent" not in field_names


def test_op_spec_has_no_tile_advance_fields():
    from torch_spyre._inductor.op_spec import OpSpec

    field_names = {f.name for f in dataclasses.fields(OpSpec)}
    assert "tile_advance_expr" not in field_names
    assert "full_tiled_extent" not in field_names


# Regression for #5458, with fixed weights and a common input prefix.
def fixed_inputs(tokens):
    # Preserve the issue's *failing* 2048-token tensors exactly. Draw the extra
    # 64 tokens separately so changing the extent cannot change either weight.
    generator = torch.Generator().manual_seed(1234)
    x = torch.randn(1, 2048, 768, generator=generator).half()
    wi = (0.02 * torch.randn(2304, 768, generator=generator)).half()
    wo = (0.02 * torch.randn(768, 1152, generator=generator)).half()
    tail = torch.randn(1, 64, 768, generator=torch.Generator().manual_seed(5678)).half()
    assert tokens in (1984, 2048, 2112)
    return torch.cat((x, tail), dim=1)[:, :tokens].contiguous(), wi, wo


def tanh_gelu(x):
    return (
        0.5
        * x
        * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))
    )


def geglu(x, wi, wo, *, decomposed=False, approximate="tanh"):
    inp, gate = F.linear(x, wi).chunk(2, dim=-1)
    activated = tanh_gelu(inp) if decomposed else F.gelu(inp, approximate=approximate)
    return F.linear(activated * gate, wo)


def reference(x, wi, wo, *, approximate="tanh"):
    return geglu(x.float(), wi.float(), wo.float(), approximate=approximate).half()


@pytest.mark.parametrize("tokens", [1984, 2048, 2112])
@pytest.mark.parametrize(
    ("decomposed", "approximate"),
    [(False, "none"), (False, "tanh"), (True, "tanh")],
    ids=["native-none", "native-tanh", "decomposed-tanh"],
)
def test_fused_geglu(tokens, decomposed, approximate):
    # Keep the final-output-only graph: returning intermediates changes fusion
    # and allocation, so it could mask a defect. Match the GELU approximation.
    import torch_spyre  # noqa: F401

    # Each parameter case must compile independently of earlier guard sets.
    torch._dynamo.reset()
    x, wi, wo = fixed_inputs(tokens)
    # Native Spyre currently uses tanh for both modes. The none case guards
    # the public reproducer, not full erf semantics (the mode gap here is tiny).
    expected = reference(x, wi, wo, approximate=approximate)

    def fn(x, wi, wo):
        return geglu(x, wi, wo, decomposed=decomposed, approximate=approximate)

    with torch._inductor.config.patch(force_disable_caches=True):
        actual = torch.compile(fn, fullgraph=True, dynamic=False)(
            x.to("spyre"), wi.to("spyre"), wo.to("spyre")
        ).cpu()
    assert torch.isfinite(actual).all()
    difference = (actual.float() - expected.float()).abs()
    bad = difference > 0.05
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0.05,
        msg=lambda message: (
            f"tokens={tokens}, decomposed={decomposed}, approximate={approximate}; "
            f"max_error={difference.max().item()}, "
            f"mismatches={bad.sum().item()}/{bad.numel()}, "
            f"affected_tokens={bad.any(dim=-1).sum().item()}, "
            f"affected_columns={bad.any(dim=1).sum().item()}\n{message}"
        ),
    )


def test_gelu_pinned_layout_reorder():
    """Keep #5458 covered even if Inductor changes its preferred GEGLU layout."""
    from sympy import Integer, Mod, floor, symbols

    from op_specs.runner import run_op_specs
    from torch_spyre._C import DataFormats, ElementArrangement, SpyreTensorLayout
    from torch_spyre._inductor import config
    from torch_spyre._inductor.op_spec import OpSpec, TensorArg

    c0, c1, core_id = symbols("c0 c1 core_id")
    dtype = DataFormats.SEN169_FP16
    source = torch.randn(
        2048, 2304, generator=torch.Generator().manual_seed(5458)
    ).half()
    expected = F.gelu(source[:, :1152].float(), approximate="tanh").half()
    actual = torch.zeros_like(expected)
    layouts = [
        SpyreTensorLayout(
            device_size=[2048, 36, 64],
            stride_map=[2304, 64, 1],
            device_dtype=dtype,
            valid_elements={(0,): 2048, (1, 2): 2304},
            element_arrangement=ElementArrangement.STANDARD,
        ),
        SpyreTensorLayout(
            device_size=[18, 2048, 64],
            stride_map=[64, 1152, 1],
            device_dtype=dtype,
            valid_elements={(0, 2): 1152, (1,): 2048},
            element_arrangement=ElementArrangement.STANDARD,
        ),
    ]
    op = OpSpec(
        op="gelufwd",
        is_reduction=False,
        iteration_space={c0: (Integer(2048), 32), c1: (Integer(1152), 1)},
        op_info={},
        core_id_to_work_slice={c0: Mod(core_id, 32), c1: Integer(0)},
        args=[
            TensorArg(
                is_input=index == 0,
                arg_index=index,
                device_dtype=dtype,
                device_size=size,
                device_coordinates=coordinates,
                allocation={"hbm": index},
            )
            for index, size, coordinates in [
                (0, [2048, 36, 64], [c0, floor(c1 / 64), Mod(c1, 64)]),
                (1, [18, 2048, 64], [floor(c1 / 64), c0, Mod(c1, 64)]),
            ]
        ],
    )
    with config.patch(bundle_symbolic_args=True):
        run_op_specs("gelu_pinned_layout_5458", [op], [source, actual], layouts=layouts)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0)
