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

"""Tests for FP8 pre-quantized weight loading via load_fp8_model_to_spyre.

Validates that pre-quantized FP8 checkpoint weights (torch.float8_e4m3fn)
are loaded directly into QFP8WT KERNEL layout on Spyre — without lazy
decompression or runtime qfp8wt quantization.

Covers:
  1. _dma_to_spyre_fp8_kernel: transfers a synthetic FP8 tensor to Spyre
     with the correct dtype, shape, and device.
  2. load_fp8_model_to_spyre: loads FP8 Linear weights of an nn.Module
     into QFP8WT KERNEL layout; non-FP8 weights use the normal path.
  3. _scaled_mm with pre-quantized FP8 weight in KERNEL layout.
  4. Section 12 of the FP8 scaled_bmm FVT plan (SBDMA-01..SBDMA-08): rank-2/3/4
     transfers at Granite shapes, and the loader at Granite Linear shapes.
"""

import pytest
import torch
from torch import nn
from torch._inductor.exc import InductorError
from utils_inductor import (
    DEVICE,
    _compile_and_run,
    cached_randn,
    compare_with_pytorch,
    expects_raise,
    strict_xfail,
)

import torch_spyre  # noqa: F401 — registers Spyre as the inductor backend
from torch_spyre._inductor import config
from torch_spyre._inductor.constants import FP8_E4M3FN_MAX


def _assert_fp8_pipeline_close(out, ref):
    """Compare an FP8 pipeline output with its CPU reference, in units of std(ref).

    The device quantises the activation differently from the reference (fp16
    is rounded to 9 mantissa bits on the device, and the E4M3 conversion rounds
    ties away from zero), and its matmul has a gain of about +0.4%. Measured on
    the card over 30 shapes (K 512 to 12800) and 3 to 20 seeds each (#5952),
    out - ref had an rms of at most 1.97% of std(ref), and its largest element
    was 0.084 * std(ref) beyond 0.02 * |ref|. Both scale with std(ref), i.e.
    with sqrt(K), so a fixed atol fails at large K. Device and reference are
    equally far from the exact fp64 product (rms 3.8% of its std).

    Bounds: 0.15 * std(ref) per element (1.8x the largest seen; an exponential
    fit to the measured tail puts a 1e-3 chance per seed of exceeding 0.116 *
    std(ref) at 5M elements), and an rms of 3% of std(ref) (1.5x the largest
    seen), which a 5% gain or scale error exceeds.
    """
    out, ref = out.float(), ref.float()
    sd = ref.std().item()
    rms = (out - ref).pow(2).mean().sqrt().item()
    assert rms <= 0.03 * sd, f"rms(out - ref) = {rms:.4g} > 3% of std(ref) = {sd:.4g}"
    torch.testing.assert_close(out, ref, atol=0.15 * sd, rtol=0.02)


# ---------------------------------------------------------------------------
# Unit tests — no model checkpoint required
# ---------------------------------------------------------------------------


class TestDmaToSpyreFp8Kernel:
    """Unit tests for _dma_to_spyre_fp8_kernel."""

    def test_basic_transfer(self):
        """FP8 weight transfers to Spyre with correct dtype and shape."""
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        weight = torch.randn(128, 256, dtype=torch.float16).to(torch.float8_e4m3fn)
        dev = _dma_to_spyre_fp8_kernel(weight)

        assert dev.device.type == DEVICE, f"Expected device {DEVICE}, got {dev.device}"
        assert dev.dtype == torch.float8_e4m3fn, f"Expected fp8, got {dev.dtype}"
        assert list(dev.shape) == [128, 256], f"Shape mismatch: {list(dev.shape)}"

    def test_non_contiguous_input(self):
        """Non-contiguous FP8 weight is transferred correctly without a CPU copy.

        The QFP8WT DCI path in spyre_mem.cpp derives host strides analytically
        from K and N, so it ignores the CPU tensor's actual strides. A transposed
        (non-contiguous) view can be passed directly without calling .contiguous().
        """
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        # t() produces a non-contiguous [128, 256] view with strides [1, 128]
        weight = torch.randn(256, 128, dtype=torch.float16).t().to(torch.float8_e4m3fn)
        assert not weight.is_contiguous(), (
            "pre-condition: weight must be non-contiguous"
        )
        dev = _dma_to_spyre_fp8_kernel(weight)

        assert dev.device.type == DEVICE
        assert dev.dtype == torch.float8_e4m3fn

    def test_rejects_non_fp8(self):
        """Raises AssertionError for non-FP8 dtype."""
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        weight = torch.randn(128, 128, dtype=torch.float16)
        with pytest.raises(AssertionError, match="float8_e4m3fn"):
            _dma_to_spyre_fp8_kernel(weight)

    def test_rejects_non_2d(self):
        """Raises AssertionError for non-2D tensor."""
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        weight = torch.randn(4, 128, 128, dtype=torch.float16).to(torch.float8_e4m3fn)
        with pytest.raises(AssertionError, match="2D"):
            _dma_to_spyre_fp8_kernel(weight)

    def test_production_shapes(self):
        """Common Granite-3.3 8B Linear weight shapes transfer correctly."""
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        shapes = [
            (4096, 4096),  # q_proj, o_proj
            (1024, 4096),  # k_proj, v_proj (GQA)
            (12800, 4096),  # gate_proj, up_proj
            (4096, 12800),  # down_proj
        ]
        for out_f, in_f in shapes:
            weight = torch.randn(out_f, in_f, dtype=torch.float16).to(
                torch.float8_e4m3fn
            )
            dev = _dma_to_spyre_fp8_kernel(weight)
            assert dev.device.type == DEVICE
            assert dev.dtype == torch.float8_e4m3fn
            assert list(dev.shape) == [out_f, in_f]


class TestLoadModelToSpyreUseFp8Weights:
    """Unit tests for load_model_to_spyre(use_fp8_weights=True) with a tiny model."""

    def _make_tiny_fp8_model(self):
        """Build a tiny 2-layer model with pre-quantized FP8 Linear weights.

        Shapes must satisfy the QFP8WT alignment constraints:
          - in_features (K after transpose) divisible by 2 (si=2)
          - out_features (N after transpose) divisible by 64 (so=64)
        """
        model = nn.Sequential(
            nn.Linear(128, 64, bias=False),
            nn.Linear(64, 64, bias=False),
        )
        # Simulate pre-quantized FP8 weights
        for module in model.modules():
            if isinstance(module, nn.Linear):
                module.weight = nn.Parameter(
                    module.weight.data.to(torch.float8_e4m3fn),
                    requires_grad=False,
                )
        return model

    def test_fp8_weights_loaded_to_spyre(self):
        """FP8 Linear weights are moved to Spyre device."""
        from torch_spyre.model_utils import load_model_to_spyre

        model = self._make_tiny_fp8_model()
        load_model_to_spyre(model, use_fp8_weights=True)

        for module in model.modules():
            if isinstance(module, nn.Linear):
                assert module.weight.device.type == DEVICE, (
                    f"Expected weight on {DEVICE}, got {module.weight.device}"
                )
                assert module.weight.dtype == torch.float8_e4m3fn, (
                    f"Expected fp8 dtype preserved, got {module.weight.dtype}"
                )

    def test_fp8_weights_dtype_preserved(self):
        """FP8 dtype is not upcast to BF16/FP16 during DMA."""
        from torch_spyre.model_utils import load_fp8_model_to_spyre

        model = self._make_tiny_fp8_model()
        load_fp8_model_to_spyre(model)

        fp8_weights = [
            (n, m.weight) for n, m in model.named_modules() if isinstance(m, nn.Linear)
        ]
        assert len(fp8_weights) == 2
        for name, w in fp8_weights:
            assert w.dtype == torch.float8_e4m3fn, (
                f"{name}: expected float8_e4m3fn, got {w.dtype}"
            )

    def test_non_fp8_weights_use_normal_path(self):
        """BF16 Linear weights still go through dim_order=[1,0] path."""
        from torch_spyre.model_utils import load_model_to_spyre

        model = nn.Sequential(nn.Linear(128, 64, bias=False))
        # BF16 weights — use_fp8_weights=True should NOT touch these
        model[0].weight = nn.Parameter(
            model[0].weight.data.to(torch.bfloat16), requires_grad=False
        )
        load_model_to_spyre(model, use_fp8_weights=True)

        assert model[0].weight.device.type == DEVICE
        # dtype should be preserved (bfloat16 on device)
        assert model[0].weight.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# scaled_mm with pre-quantized FP8 weight
# ---------------------------------------------------------------------------


class TestScaledMmWithPrequantizedWeight:
    """Test the pre-quantized FP8 weight loading path for _scaled_mm.

    Uses synthetic FP8 weights (no model checkpoint required).  The weight is
    transferred directly to Spyre via _dma_to_spyre_fp8_kernel (QFP8WT KERNEL
    layout), bypassing any runtime qfp8wt quantization.

    ``test_kernel_layout_properties`` verifies the DMA transfer itself (dtype,
    shape, device) is correct.

    ``test_scaled_mm_prequantized_weight_as_graph_input`` verifies that a
    pre-loaded QFP8WT KERNEL tensor can be passed as a compiled-graph input
    and produces correct results.  The weight must be transposed to [k, n]
    before calling _dma_to_spyre_fp8_kernel, matching the convention used by
    the closed-over pattern in TestScaledMmPrequantizedClosedOver.
    """

    @pytest.mark.parametrize(
        "n, k",
        [
            (128, 128),
            (4096, 4096),
            (12800, 4096),
        ],
    )
    def test_kernel_layout_properties(self, n, k):
        """_dma_to_spyre_fp8_kernel produces a Spyre FP8 tensor with correct properties."""
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        weight_fp8 = (
            torch.randn(n, k, dtype=torch.float32)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        q_weight = _dma_to_spyre_fp8_kernel(weight_fp8)

        assert q_weight.dtype == torch.float8_e4m3fn, (
            f"Expected float8_e4m3fn, got {q_weight.dtype}"
        )
        assert q_weight.device.type == DEVICE, (
            f"Expected on {DEVICE}, got {q_weight.device.type}"
        )
        assert q_weight.shape == torch.Size([n, k]), (
            f"Expected shape [{n}, {k}], got {q_weight.shape}"
        )

    @pytest.mark.parametrize(
        "m, k, n, scale_a, scale_b",
        [
            (1, 128, 128, 1.0, 1.0),
            (4, 4096, 4096, 2.0, 0.5),
        ],
    )
    def test_scaled_mm_prequantized_weight_as_graph_input(
        self, m, k, n, scale_a, scale_b
    ):
        """Pre-loaded QFP8WT KERNEL tensor passed as a compiled-graph input.

        The weight is quantized on CPU, transposed to [k, n], transferred to
        Spyre via _dma_to_spyre_fp8_kernel, then passed as an explicit argument
        to the compiled function.  This is equivalent to the closed-over pattern
        in TestScaledMmPrequantizedClosedOver but with the weight as a graph
        input rather than a frozen constant.

        The key requirement: the weight must be [k, n] (already transposed for
        the matmul) before being passed to _dma_to_spyre_fp8_kernel, matching
        the convention used everywhere else in this test file.
        """
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        torch.manual_seed(42)
        act = torch.randn(m, k, dtype=torch.float16)
        scale_a_t = torch.full((1,), scale_a, dtype=torch.float16)
        scale_b_t = torch.full((1,), scale_b, dtype=torch.float16)
        weight_fp16 = torch.randn(n, k, dtype=torch.float16)
        # Transpose to [k, n] before DMA — _dma_to_spyre_fp8_kernel expects the
        # matrix in the orientation the hardware will read it ([k, n] for matmul).
        weight_fp8_T = (
            weight_fp16.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).T.contiguous()
        )
        q_weight = _dma_to_spyre_fp8_kernel(weight_fp8_T)

        def spyre_fn(act, q_weight, scale_a, scale_b):
            q_act = torch.ops.spyre.quantize_fp8_with_scale(act, scale_a)
            return torch.ops.aten._scaled_mm(
                q_act,
                q_weight,
                scale_a=scale_a,
                scale_b=scale_b,
                bias=None,
                out_dtype=torch.float16,
            )

        def pytorch_fn(act, q_weight, scale_a, scale_b):
            # Mirror quantize_fp8_with_scale: divide by scale, clamp, cast to FP8
            q_a = (act / scale_a.item()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            a_f32 = q_a.to(torch.float32) * scale_a.item()
            b_f32 = (
                weight_fp16.clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .to(torch.float32)
                * scale_b.item()
            )
            return (a_f32 @ b_f32.T).to(torch.float16)

        compare_with_pytorch(
            spyre_fn,
            pytorch_fn,
            act,
            q_weight,
            scale_a_t,
            scale_b_t,
            atol=4.0,
            rtol=0.1,
        )


# ---------------------------------------------------------------------------
# Pre-quantized FP8 weight closed-over as frozen constant
# ---------------------------------------------------------------------------


class TestScaledMmPrequantizedClosedOver:
    """Test _scaled_mm with a pre-quantized FP8 weight closed over in the compiled fn.

    This is the production pattern for pre-quantized checkpoint weights:
      1. Weight arrives on CPU as float8_e4m3fn from the checkpoint.
      2. _dma_to_spyre_fp8_kernel transfers it to Spyre in QFP8WT KERNEL layout.
      3. The on-device tensor is captured in the closure of the @torch.compile
         function — it is NOT passed as a graph input.

    Bug history:
      - Non-square shapes (K ≠ N) were silently wrong before two fixes:
        (a) spyre_mem.cpp QFP8WT DCI: K and N were swapped after the
            PyTorch→hardware axis reversal, scrambling bytes for K ≠ N.
        (b) work_division.py: `core_fold` was set to N//128 (= n_sticks)
            instead of the hardware constant 4, giving wrong SDSC coordInfo
            for all N except 512.
    """

    @pytest.mark.parametrize(
        "m, k, n",
        [
            # Square (K == N): passed before fixes (self-consistent wrong encoding)
            (4, 512, 512),
            (4, 4096, 4096),
            # Non-square (K ≠ N): failed before fixes — now the primary regression guard
            (4, 4096, 512),  # K > N  (e.g. k_proj/v_proj in Granite GQA)
            (4, 512, 1024),  # K < N
            (4, 4096, 1024),  # K > N  (e.g. k_proj/v_proj)
            (4, 2048, 4096),  # K < N  (e.g. down_proj)
        ],
    )
    def test_prequantized_closed_over(self, m, k, n):
        """Pre-quantized FP8 weight closed over as frozen constant produces correct output.

        Weight is quantized on CPU to float8_e4m3fn, transferred to Spyre via
        _dma_to_spyre_fp8_kernel, and closed over in the compiled function.
        CPU reference: quantize both inputs to FP8, dequantize, matmul in FP16.
        """
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        torch.manual_seed(42)
        act_cpu = torch.randn(m, k, dtype=torch.float16)
        weight_cpu = torch.randn(n, k, dtype=torch.float16)  # [n, k] → T → [k, n]
        scale_a = torch.tensor(1.0, dtype=torch.float16)
        scale_b = torch.tensor(1.0, dtype=torch.float16)

        # Simulate a checkpoint FP8 weight: quantize [n,k], transpose to [k,n] for matmul
        weight_fp8_T = (
            weight_cpu.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).T.contiguous()
        )
        # Transfer to Spyre as QFP8WT KERNEL tensor; close over in compiled fn
        q_w_spyre = _dma_to_spyre_fp8_kernel(weight_fp8_T)

        torch._dynamo.reset()

        @torch.compile(backend="inductor")
        def spyre_fn(act, sa, sb):
            q_act = torch.ops.spyre.quantize_fp8_with_scale(act, sa)
            # q_w_spyre is a frozen constant from the enclosing scope
            return torch.ops.aten._scaled_mm(
                q_act,
                q_w_spyre,
                scale_a=sa,
                scale_b=sb,
                bias=None,
                out_dtype=torch.float16,
            )

        result = spyre_fn(
            act_cpu.to(DEVICE),
            scale_a.to(DEVICE),
            scale_b.to(DEVICE),
        )

        # CPU reference: quantize both to FP8, dequantize, matmul
        q_a = act_cpu.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float16)
        q_b = weight_cpu.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float16)
        cpu_ref = (q_a @ q_b.T) * 1.0

        out_cpu = result.to("cpu").to(torch.float16)
        # atol=4.0: both paths quantize to FP8 E4M3 (max spacing ~0.5 in the
        # range used here) and accumulate K terms. For K=4096 the worst-case
        # absolute error is O(K * fp8_spacing) ≈ 4096 * 0.5 * eps_fp16 ≈ 2–4.
        torch.testing.assert_close(out_cpu, cpu_ref, atol=4.0, rtol=0.1)


# ---------------------------------------------------------------------------
# End-to-end: quantscalepertokenfp8 + pre-quantized KERNEL weight
# ---------------------------------------------------------------------------


class TestQuantScalePerTokenFp8WithPrequantizedWeight:
    """End-to-end test for the full FP8 inference pipeline:

        quantscalepertokenfp8(act)
          → quantize_fp8_with_scale(act, scale)
          → _scaled_mm(q_act, q_weight_prequantized, ...)

    The pre-quantized weight is loaded via _dma_to_spyre_fp8_kernel and closed
    over as a frozen constant in the compiled function — the production pattern
    for FP8 checkpoint inference.
    """

    @pytest.mark.parametrize(
        "m, k, n",
        [
            (1, 512, 512),
            (4, 4096, 512),
            (4, 4096, 1024),
        ],
    )
    def test_full_fp8_pipeline(self, m, k, n):
        """quantscalepertokenfp8 + pre-loaded KERNEL weight produces correct output."""
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        torch.manual_seed(0)
        act_cpu = torch.randn(m, k, dtype=torch.float16)
        weight_cpu = torch.randn(n, k, dtype=torch.float16)

        # Simulate checkpoint: quantize [n, k], transpose to [k, n] for matmul
        weight_fp8_T = (
            weight_cpu.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).T.contiguous()
        )
        q_w_spyre = _dma_to_spyre_fp8_kernel(weight_fp8_T)

        torch._dynamo.reset()

        @torch.compile(backend="inductor")
        def spyre_fn(act):
            # Step 1: compute per-token scale from activation amax
            scale = torch.ops.spyre.quantscalepertokenfp8(act)
            # Step 2: quantize activation using computed scale
            q_act = torch.ops.spyre.quantize_fp8_with_scale(act, scale)
            # Step 3: matmul with pre-loaded KERNEL weight
            return torch.ops.aten._scaled_mm(
                q_act,
                q_w_spyre,
                scale_a=scale,
                scale_b=torch.tensor(1.0, dtype=torch.float16, device=act.device),
                bias=None,
                out_dtype=torch.float16,
            )

        result = spyre_fn(act_cpu.to(DEVICE))

        # CPU reference: quantize both inputs, dequantize, matmul
        amax = act_cpu.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        scale_ref = amax / 448.0
        q_a = (act_cpu / scale_ref).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        q_a_fp16 = q_a.to(torch.float16) * scale_ref
        q_b_fp16 = (
            weight_cpu.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float16)
        )
        cpu_ref = q_a_fp16 @ q_b_fp16.T

        out_cpu = result.to("cpu").to(torch.float16)
        _assert_fp8_pipeline_close(out_cpu, cpu_ref)


# ---------------------------------------------------------------------------
# Row slice of a pre-quantized FP8 weight
# ---------------------------------------------------------------------------


def _row_slice_spyre_fn(act, q_weight, scale_a, scale_b):
    q_act = torch.ops.spyre.quantize_fp8_with_scale(act, scale_a)
    return torch.ops.aten._scaled_mm(
        q_act,
        q_weight,
        scale_a=scale_a,
        scale_b=scale_b,
        bias=None,
        out_dtype=torch.float16,
    )


class TestScaledMmPrequantizedRowSlice:
    """_scaled_mm with a K-row slice of a QFP8WT weight (issue #5764).

    A QFP8WT K row is 64 bytes, but the slice start was counted at 128 bytes
    per row, so block kb read block 2 * kb. Weight [K=512, N=256], 128-row
    blocks.
    """

    @pytest.mark.parametrize(
        "kb, path",
        [(1, "eager_view"), (1, "in_graph_slice"), (3, "eager_view")],
        ids=["kb1-eager_view", "kb1-in_graph_slice", "kb3-eager_view"],
    )
    def test_row_slice_matches_standalone_slab(self, kb, path):
        """A row slice matches the same rows loaded as their own weight (#5764).

        Same data and ops, so the outputs must be bit-identical. eager_view
        slices before torch.compile; in_graph_slice slices inside the graph.
        """
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        rows = slice(kb * 128, (kb + 1) * 128)
        torch.manual_seed(0)
        codes = (torch.randn(512, 256) * 50).clamp(-448.0, 448.0)
        codes = codes.to(torch.float8_e4m3fn)
        w_full = _dma_to_spyre_fp8_kernel(codes)
        w_slab = _dma_to_spyre_fp8_kernel(codes[rows].contiguous())
        act = torch.randn(4, 128, dtype=torch.float16).to(DEVICE)
        scale_a = torch.full((1,), 1.0, dtype=torch.float16).to(DEVICE)
        scale_b = torch.full((1,), 1.0, dtype=torch.float16).to(DEVICE)

        def sliced_fn(act, q_weight, scale_a, scale_b):
            if path == "in_graph_slice":
                q_weight = q_weight[rows]
            return _row_slice_spyre_fn(act, q_weight, scale_a, scale_b)

        q_weight = w_full if path == "in_graph_slice" else w_full[rows]

        # Reset so each case compiles its own kernels; dynamic=False keeps the
        # slice offset a compile-time constant.
        torch._dynamo.reset()
        expected = torch.compile(_row_slice_spyre_fn, dynamic=False)(
            act, w_slab, scale_a, scale_b
        )
        actual = torch.compile(sliced_fn, dynamic=False)(
            act, q_weight, scale_a, scale_b
        )

        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

    @expects_raise
    @pytest.mark.parametrize(
        "act_k, take_slice, match",
        [
            (128, lambda w: w[1:129], "multiple of 2 rows"),
            (512, lambda w: w[:, 128:256], "column offset"),
        ],
        ids=["odd_row_start", "column_start"],
    )
    def test_unsupported_qfp8wt_slice_raises(self, act_k, take_slice, match):
        """A QFP8WT slice that cannot be addressed is rejected (#5764).

        odd_row_start begins inside a 2-row stick; column_start has a column
        offset, which is not modelled. Either would read the wrong data.
        """
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        torch.manual_seed(0)
        codes = (torch.randn(512, 256) * 50).clamp(-448.0, 448.0)
        w_full = _dma_to_spyre_fp8_kernel(codes.to(torch.float8_e4m3fn))
        act = torch.randn(4, act_k, dtype=torch.float16).to(DEVICE)
        scale = torch.full((1,), 1.0, dtype=torch.float16).to(DEVICE)

        # The helper is shared, so reset: the error must come from this compile.
        torch._dynamo.reset()
        with pytest.raises(InductorError, match=match):
            torch.compile(_row_slice_spyre_fn, dynamic=False)(
                act, take_slice(w_full), scale, scale
            )


SENCORES_BASE = (1, 32)
# KERNEL-layout [.., K, N] weights: Granite k_proj / v_proj and KV-cache shapes.
DMA_SHAPES = [
    ("SBDMA-01", (4096, 1024)),
    ("SBDMA-02", (32, 128, 128)),
    ("SBDMA-03", (32, 128, 2048)),
    ("SBDMA-04", (1, 32, 128, 512)),
    ("SBDMA-05", (1, 32, 128, 2048)),
    ("SBDMA-06", (1, 32, 2048, 128)),
    ("SBDMA-07", (2, 32, 128, 128)),
]
# Granite-3.3-8B-Instruct-FP8 Linear weights [N, K].
LOADER_SHAPES = [(4096, 4096), (1024, 4096), (12800, 4096), (4096, 12800)]


def _shape_id(shape):
    return "x".join(map(str, shape))


def _fp8_weight(shape, tag):
    return cached_randn(shape, differentiation=tag).to(torch.float8_e4m3fn)


# Smallest normal E4M3 magnitude; anything below it is a subnormal (#6067).
_FP8_MIN_NORMAL = 2.0**-6


def _fp8_weight_exact(shape, tag):
    """FP8 weight with no subnormals: values below the smallest normal become 0.

    The read-back goes through the FP8 matmul, which mis-decodes subnormals
    (#6067); excluding them makes test_dma_round_trip check only the layout.
    """
    x = cached_randn(shape, differentiation=tag).float()
    x = torch.where(x.abs() < _FP8_MIN_NORMAL, torch.zeros_like(x), x)
    return x.clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn)


def _read_back(q_weight, k):
    """Read a KERNEL-layout FP8 weight back as FP16 via an FP8 identity matmul.

    A plain copy does not undo the QFP8WT layout; each output here is 1 * w, so
    every FP8 value should come back exactly.
    """
    lead = tuple(q_weight.shape[:-2])
    eye = torch.eye(k, dtype=torch.float16).expand(*lead, k, k).contiguous()
    one = torch.tensor(1.0, dtype=torch.float16)

    def fn(eye, q_weight, one):
        q_eye = torch.ops.spyre.quantize_fp8_with_scale(eye, one)
        if q_weight.dim() == 2:
            return torch.ops.aten._scaled_mm(
                q_eye, q_weight, scale_a=one, scale_b=one, out_dtype=torch.float16
            )
        return torch.ops.spyre.scaled_bmm(
            q_eye, q_weight, scale_a=one, scale_b=one, out_dtype=torch.float16
        )

    return _compile_and_run(fn, (eye, q_weight, one), DEVICE)


class TestPrequantizedFp8ModelShapes:
    """FVT Section 12: pre-quantized FP8 weights reach Spyre unchanged (FRS 8.3)."""

    @pytest.mark.parametrize(
        "shape,sencores",
        [
            pytest.param(shape, n, id=f"{_shape_id(shape)}-cores{n}")
            for _, shape in DMA_SHAPES
            for n in SENCORES_BASE
        ],
    )
    def test_dma_round_trip(self, shape, sencores, request):
        """SBDMA-01..SBDMA-07: dtype, shape and device kept; every value exact.

        The weight has no subnormals (see test_dma_round_trip_subnormals), so a
        mismatch here means the layout round trip is wrong.
        """
        if len(shape) > 2:
            strict_xfail(
                request,
                raises=AssertionError,
                reason="#5633: Support rank-3/4 pre-quantized FP8 weights in "
                "_dma_to_spyre_fp8_kernel",
            )
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        w = _fp8_weight_exact(shape, ("SBDMA", shape))
        dev = _dma_to_spyre_fp8_kernel(w)
        assert dev.device.type == DEVICE
        assert dev.dtype == torch.float8_e4m3fn
        assert list(dev.shape) == list(shape)
        with config.patch({"sencores": sencores}):
            back = _read_back(dev, shape[-2])
        assert torch.equal(back, w.to(torch.float16)), "FP8 values changed"

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="#6067: [fp8] FP8 subnormals mis-decoded in the matmul",
    )
    def test_dma_round_trip_subnormals(self):
        """A rank-2 weight with subnormals reads back exactly (SBDMA-01, #6067)."""
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        shape = DMA_SHAPES[0][1]
        w = _fp8_weight(shape, ("SBDMA-subnormal", shape))
        assert (w.float().abs() < _FP8_MIN_NORMAL).logical_and(w.float() != 0).any()
        dev = _dma_to_spyre_fp8_kernel(w)
        with config.patch({"sencores": 32}):
            back = _read_back(dev, shape[-2])
        assert torch.equal(back, w.to(torch.float16)), "FP8 values changed"

    @pytest.mark.parametrize("m", [1, 4, 64])
    @pytest.mark.parametrize("variant", ["loader", "contiguous"])
    @pytest.mark.parametrize(
        "n_out,k_in,sencores",
        [
            pytest.param(n, k, c, id=f"{n}x{k}-cores{c}")
            for n, k in LOADER_SHAPES
            for c in SENCORES_BASE
        ],
    )
    def test_loader_matches_reference(self, n_out, k_in, variant, m, sencores):
        """SBDMA-08: the FP8 linear on a transferred weight gives the CPU result.

        "loader" transfers the weight through load_fp8_model_to_spyre, which passes
        the view p.t(); "contiguous" passes w.t().contiguous().
        """
        from torch_spyre.model_utils import (
            _dma_to_spyre_fp8_kernel,
            load_fp8_model_to_spyre,
        )

        w_fp8 = _fp8_weight((n_out, k_in), ("SBDMA-08-weight", n_out, k_in))
        if variant == "loader":
            model = nn.Sequential(nn.Linear(k_in, n_out, bias=False))
            model[0].weight = nn.Parameter(w_fp8.clone(), requires_grad=False)
            load_fp8_model_to_spyre(model)
            w_dev = model[0].weight  # [K, N] KERNEL layout on Spyre
        else:
            w_dev = _dma_to_spyre_fp8_kernel(w_fp8.t().contiguous())

        act = cached_randn((m, k_in), differentiation=("SBDMA-08-act", k_in))

        def fn(x):
            scale = torch.ops.spyre.quantscalepertokenfp8(x)
            q = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
            return torch.ops.aten._scaled_mm(
                q,
                w_dev,
                scale_a=scale,
                scale_b=torch.ones((), dtype=torch.float16, device=x.device),
                bias=None,
                out_dtype=torch.float16,
            )

        with config.patch({"sencores": sencores}):
            out = _compile_and_run(fn, (act,), DEVICE)

        amax = act.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        s = amax / FP8_E4M3FN_MAX
        q_ref = (act.float() / s).clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX)
        ref = (q_ref.to(torch.float8_e4m3fn).float() * s) @ w_fp8.float().T
        # FP8 rounding gives ~1-2% relative L2 error; a mis-laid-out weight ~140%.
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        assert rel < 0.05, f"relative L2 error {rel:.3f} vs CPU reference"


# ---------------------------------------------------------------------------
# for_each_tile over a pre-quantized weight (#6741)
# ---------------------------------------------------------------------------

# fp16 accumulation bound of tests/inductor/fp8/scaled_bmm_common.py: every
# product of FP8-exact inputs is exact, so |out - ref| stays within 16 unit
# roundoffs of sum|ab| plus a floor for outputs near zero.
_FET_ACC_ULPS = 16
_FET_OUTPUT_FLOOR = 4 * 2.0**-24
_FET_TILE = 128


def _fet_weight(k, n):
    """A [K, N] QFP8WT weight cut from one with 2K rows, and its CPU values.

    The extra rows keep a too-long step (#6741 read block 2t) inside the
    allocation, where it reads wrong values instead of past the end. A weight
    loaded from a transposed host view (p.t(), as the model loader passes it)
    is not covered: inside for_each_tile its matmul fails to compile today
    (StopIteration in _cost_model_matmul_planner), with or without this fix.
    """
    from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

    w = _fp8_weight_exact((2 * k, n), ("fet_w", n, k))
    return _dma_to_spyre_fp8_kernel(w)[:k], w[:k].float()


def _fet_step(x_t, w_t, scale):
    q = torch.ops.spyre.quantize_fp8_with_scale(x_t, scale)
    return torch.ops.spyre.scaled_mm(q, w_t, out_dtype=torch.float16)


def _assert_fet_within_bound(out, a, b):
    ref, absum = a @ b, a.abs() @ b.abs()
    u = torch.finfo(torch.float16).eps / 2
    err = (out.float() - ref).abs()
    bad = ~(err <= _FET_ACC_ULPS * u * absum + _FET_OUTPUT_FLOOR)
    assert not bad.any(), (
        f"{int(bad.sum())} / {bad.numel()} elements outside {_FET_ACC_ULPS} x u x "
        f"sum|ab|; worst err/sum|ab| = "
        f"{(err / absum.clamp(min=1e-30)).max().item():.5f}"
    )


class TestForEachTilePrequantizedWeight:
    """for_each_tile steps through a QFP8WT weight (#6741).

    A QFP8WT stick holds 2 K rows, so 128 rows are 8192 bytes; each step read
    16384 bytes further and so used weight block 2t. Inputs are FP8-exact and
    quantized with scale 1, so the only error is fp16 accumulation.
    """

    @pytest.mark.parametrize("mode", ["map", "accumulate"])
    @pytest.mark.parametrize("k", [256, 384, 512, 1024])
    @pytest.mark.parametrize("n", [128, 512])
    def test_k_loop(self, n, k, mode):
        """Step t multiplies x[:, 128t:128t+128] by weight rows 128t:128t+128."""
        from torch_spyre._inductor.wsr import for_each_tile

        m = 32
        x = _fp8_weight_exact((m, k), ("fet_x", k)).float()
        q_weight, w = _fet_weight(k, n)
        scale = torch.tensor(1.0, dtype=torch.float16).to(DEVICE)
        operands = (x.to(torch.float16).to(DEVICE), q_weight, scale)

        if mode == "map":

            def fn(x, q_weight, scale):
                def body(_, tiles):
                    return None, _fet_step(*tiles)

                return for_each_tile(
                    body,
                    (x, q_weight, scale),
                    dims=(1, 0, None),
                    tile_size=_FET_TILE,
                    out_dim=0,
                )[1]

        else:

            def fn(x, q_weight, scale):
                def body(acc, tiles):
                    return acc + _fet_step(*tiles), None

                init = torch.zeros(m, n, dtype=torch.float16, device=x.device)
                return for_each_tile(
                    body,
                    (x, q_weight, scale),
                    dims=(1, 0, None),
                    tile_size=_FET_TILE,
                    init=init,
                )[0]

        torch._dynamo.reset()
        out = torch.compile(fn, fullgraph=True, dynamic=False)(*operands).cpu()

        if mode == "map":
            for t in range(k // _FET_TILE):
                rows = slice(t * _FET_TILE, (t + 1) * _FET_TILE)
                _assert_fet_within_bound(out[t * m : (t + 1) * m], x[:, rows], w[rows])
        else:
            _assert_fet_within_bound(out, x, w)

    @expects_raise
    def test_step_inside_a_column_group_raises(self):
        """A 64-column step starts inside a 128-column group: no address for it."""
        from torch_spyre._inductor.wsr import for_each_tile

        k, n, m = 256, 512, 32
        x = _fp8_weight_exact((m, k), ("fet_x", k)).float()
        q_weight, _ = _fet_weight(k, n)
        scale = torch.tensor(1.0, dtype=torch.float16).to(DEVICE)

        def fn(x, q_weight, scale):
            def body(_, tiles):
                return None, _fet_step(*tiles)

            return for_each_tile(
                body,
                (x, q_weight, scale),
                dims=(None, 1, None),
                tile_size=64,
                out_dim=1,
            )[1]

        torch._dynamo.reset()
        with pytest.raises(InductorError, match="64 columns inside a 128-column"):
            torch.compile(fn, fullgraph=True, dynamic=False)(
                x.to(torch.float16).to(DEVICE), q_weight, scale
            )
