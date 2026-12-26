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

"""
Unit tests for FP8 quantization operations.

Tests cover:
- qfp8ch: Channel-wise FP8 format conversion
- fp8todl16: FP8→FP16 dtype conversion (tests .to(torch.float16) lowering)
- quantize/dequantize: Comprehensive roundtrip tests with various scales and input ranges
"""

import pytest
import torch
from torch._dynamo.exc import TorchRuntimeError
from torch._inductor.exc import InductorError
from utils_inductor import (
    DEVICE,
    _compile_and_run,
    cached_randn,
    compare_with_pytorch,
    expects_raise,
)

from torch_spyre._inductor import config
from torch_spyre._inductor.constants import (
    FP8_E4M3FN_MAX,
    FP8_E4M3FN_MIN,
    QUANTSCALEPERTOKENFP8_CLIP_MIN,
)

# Maximum spacing between adjacent representable values in FP8 E4M3
FP8_E4M3FN_MAX_SPACING = 32.0


# Additional test constants
FP8_E4M3_HALF_MAX = (
    FP8_E4M3FN_MAX / 2.0
)  # 224.0 - Half of FP8 E4M3 max for testing reduced quantization ranges
FP16_SAFE_LARGE_VALUE = (
    30000.0  # Well below FP16 max (65504) to avoid overflow in edge case tests
)
MIXED_SIGNS_SCALE = 100.0  # Scale factor to test moderate value ranges with mixed positive/negative values

# FVT Section 11: Granite FP8 activation widths, non-stick-multiple widths, ranks 1-4.
PER_TOKEN_MODEL_SHAPES = [
    ("SBPT-01", (1, 64, 4096)),
    ("SBPT-02", (1, 512, 4096)),
    ("SBPT-03", (4, 128, 4096)),
    ("SBPT-04", (1, 1, 4096)),
    ("SBPT-05", (4, 1, 4096)),
    ("SBPT-06", (1, 64, 12800)),
    ("SBPT-07", (1, 1, 12800)),
    ("SBPT-08", (1, 1, 100)),
    ("SBPT-09", (1, 1, 4095)),
    ("SBPT-10", (1, 1, 4097)),
    ("SBPT-11", (4, 16, 4095)),
    ("SBPT-12", (4096,)),
    ("SBPT-13", (8, 4096)),
    ("SBPT-14", (2, 8, 4096)),
    ("SBPT-15", (1, 2, 8, 4096)),
]
SENCORES_BASE = (1, 32)


def _fp8_reference_quantize_dequantize(x, scale):
    """CPU reference for FP8 quantize→dequantize: clamp, cast to FP8, cast back, rescale."""
    return (x / scale).clamp(FP8_E4M3FN_MIN, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn).to(
        torch.float16
    ) * scale


class TestFP8Operations:
    """Test suite for FP8 quantization operations not covered in test_inductor_ops.py."""

    def test_qfp8ch_basic_conversion(self):
        """Test basic FP16→FP8 format conversion with qfp8ch.

        Tests:
        - Basic conversion with shape [1, 2, 128]
        - Roundtrip: FP16 → FP8 → FP16 with scaling
        - Verifies qfp8ch operation is used internally

        Note: We use dequantize_fp8_with_scale for FP8→FP16 conversion
        because direct .to(torch.float16) cannot transfer to CPU.
        """
        x = cached_randn((1, 2, 128), scale=1.0, dtype=torch.float16)
        scale = torch.ones((1, 2, 1), dtype=torch.float16)

        def spyre_fn(x, scale):
            # Test qfp8ch format conversion directly (no pre-scaling)
            # Input x is already in valid FP8 range from cached_randn
            x_fp8 = torch.ops.spyre.qfp8ch(x)
            verify_fp8_dtype(x_fp8)
            # Dequantize with identity scale to verify format conversion
            return torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)

        def pytorch_fn(x, scale):
            # CPU reference: direct format conversion with identity scale
            return _fp8_reference_quantize_dequantize(x, scale)

        device_result = _compile_and_run(spyre_fn, (x, scale), DEVICE)
        compare_with_pytorch(
            spyre_fn,
            pytorch_fn,
            x,
            scale,
            # The device rounds the input to DLFloat16 before FP8, so a value next to
            # the midpoint of two FP8 values can land one E4M3 step (12.5%) away, and
            # it does not match the CPU on FP8 subnormals (below 2**-6).
            atol=2**-6,
            rtol=0.125,
            target=device_result,
        )
        # The tolerance alone accepts a conversion that is one step off everywhere, so
        # also bound how many normal-range values may differ from the CPU (3 of 251
        # today); a wrong rounding mode, or a one-step bias, gets half or more wrong.
        reference = pytorch_fn(x, scale)
        normal = reference.abs() >= 2**-6
        mismatched = (device_result != reference)[normal].float().mean().item()
        assert mismatched <= 0.02, (
            f"{mismatched:.1%} of normal-range values differ from the CPU"
        )

    @pytest.mark.parametrize(
        "in_shape, out_shape",
        [((2, 8, 40), (2, 320)), ((1, 32, 20, 20), (1, 32, 400))],
        ids=["2x8x40_to_2x320", "1x32x20x20_to_1x32x400"],
    )
    def test_qfp8ch_of_a_reshape_that_cuts_the_stick_dim(self, in_shape, out_shape):
        """qfp8ch of a reshape that cuts the stick dim, then dequantize.

        The input's own layout cannot serve the read, so the stick is relocated
        onto the dim the reshape leaves alone (#6557), and the QFP8CH output keeps
        that stick. The values match the CPU as for an unreshaped input; an fp8
        matmul reading such an output is refused by its own layout check.
        """
        x = cached_randn(in_shape, scale=1.0, dtype=torch.float16)
        scale = torch.ones((*out_shape[:-1], 1), dtype=torch.float16)

        def spyre_fn(x, scale):
            x_fp8 = torch.ops.spyre.qfp8ch(x.reshape(out_shape))
            verify_fp8_dtype(x_fp8)
            return torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)

        def pytorch_fn(x, scale):
            return _fp8_reference_quantize_dequantize(x.reshape(out_shape), scale)

        device_result = _compile_and_run(spyre_fn, (x, scale), DEVICE)
        # The tolerance and the mismatch bound of test_qfp8ch_basic_conversion.
        compare_with_pytorch(
            spyre_fn,
            pytorch_fn,
            x,
            scale,
            atol=2**-6,
            rtol=0.125,
            target=device_result,
        )
        reference = pytorch_fn(x, scale)
        normal = reference.abs() >= 2**-6
        mismatched = (device_result != reference)[normal].float().mean().item()
        assert mismatched <= 0.02, (
            f"{mismatched:.1%} of normal-range values differ from the CPU"
        )

    @pytest.mark.parametrize("shape", [(1, 2, 128), (1, 2, 8)])
    def test_fp8todl16_basic_conversion(self, shape):
        """Test FP8→FP16 dtype conversion with fp8todl16.

        Tests:
        - FP8→FP16 conversion using dequantize_fp8_with_scale with identity scale
        - Verifies fp8todl16 operation is triggered by the decomposition
        - Confirms output dtype is FP16
        - Tests the lowering path: x_fp8.to(torch.float16) * scale

        This test validates that the fp8todl16 deeptools operation is correctly
        invoked during dequantization. Note: Direct .to(torch.float16) without
        scaling cannot transfer to CPU, so we use identity scale (ones) to enable
        CPU transfer while still testing the fp8todl16 operation.
        """
        x = cached_randn(shape, scale=1.0, dtype=torch.float16)
        scale = torch.ones((1, 2, 1), dtype=torch.float16)

        def spyre_fn(x, scale):
            # Convert FP16 → FP8 using qfp8ch
            x_fp8 = torch.ops.spyre.qfp8ch(x)
            verify_fp8_dtype(x_fp8)

            # Convert FP8 → FP16 using dequantize_fp8_with_scale with identity scale
            # This triggers fp8todl16 operation and allows CPU transfer
            x_fp8_fp16 = torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)
            verify_fp16_dtype(x_fp8_fp16)

            return x_fp8_fp16

        def pytorch_fn(x, scale):
            # CPU reference: FP16 → FP8 → FP16 conversion with identity scale
            return _fp8_reference_quantize_dequantize(x, scale)

        compare_with_pytorch(
            spyre_fn,
            pytorch_fn,
            x,
            scale,
            atol=0.5,
            rtol=0.1,
        )

    # Tolerance categories:
    # - small_range: low FP8 spacing regions (atol=2)
    # - medium_range: may enter spacing=16 regions (atol=16)
    # - boundary_cases: may enter spacing=32 regions (atol=32 * scale)

    @pytest.mark.parametrize(
        "shape,scale_value,mean,std",
        [
            ((1, 2, 128), 0.01, 0.0, 1.0),
            ((1, 2, 128), 0.01, 0.0, 5.0),
            ((1, 2, 128), 0.1, 0.0, 1.0),
            ((1, 2, 128), 0.1, 0.0, 5.0),
            ((1, 2, 128), 0.5, 0.0, 1.0),
            ((1, 2, 128), 0.5, 0.0, 5.0),
            ((1, 2, 128), 1.0, 0.0, 1.0),
            ((1, 2, 128), 1.0, 0.0, 5.0),
            ((1, 2, 128), 2.0, 0.0, 1.0),
            ((1, 2, 128), 2.0, 0.0, 5.0),
            ((1, 2, 32), 1.0, 0.0, 1.0),
        ],
    )
    def test_quantize_dequantize_fp8_small_range(
        self,
        shape,
        scale_value,
        mean,
        std,
    ):
        """Test quantize/dequantize for typical FP8 value ranges."""
        self._run_quantize_dequantize_fp8_test(
            shape,
            scale_value,
            mean,
            std,
            atol=2.0,
            rtol=0.0,
        )

    @pytest.mark.parametrize(
        "shape,scale_value,mean,std",
        [
            ((1, 2, 128), 0.01, 10.0, 50.0),
            ((1, 2, 128), 0.1, 10.0, 50.0),
            ((1, 2, 128), 0.5, 10.0, 50.0),
            ((1, 2, 128), 1.0, 10.0, 50.0),
            ((1, 2, 128), 2.0, 10.0, 50.0),
        ],
    )
    def test_quantize_dequantize_fp8_medium_range(
        self,
        shape,
        scale_value,
        mean,
        std,
    ):
        """Test quantize/dequantize for moderate input ranges.

        These cases may enter higher FP8 spacing regions but do not
        intentionally target FP8 representation boundaries.
        """
        self._run_quantize_dequantize_fp8_test(
            shape,
            scale_value,
            mean,
            std,
            atol=16.0,
            rtol=0.0,
        )

    @pytest.mark.parametrize(
        "shape,scale_value,mean,std",
        [
            ((1, 2, 128), 0.01, 100.0, 100.0),
            ((1, 2, 128), 0.01, 200.0, 200.0),
            ((1, 2, 128), 0.1, 100.0, 100.0),
            ((1, 2, 128), 0.1, 200.0, 200.0),
            ((1, 2, 128), 0.5, 100.0, 100.0),
            ((1, 2, 128), 0.5, 200.0, 200.0),
            ((1, 2, 128), 1.0, 100.0, 100.0),
            ((1, 2, 128), 1.0, 200.0, 200.0),
            ((1, 2, 128), 2.0, 100.0, 100.0),
            ((1, 2, 128), 2.0, 200.0, 200.0),
        ],
    )
    def test_quantize_dequantize_fp8_boundary_cases(
        self,
        shape,
        scale_value,
        mean,
        std,
    ):
        """Test FP8 E4M3 representation boundary cases."""
        self._run_quantize_dequantize_fp8_test(
            shape,
            scale_value,
            mean,
            std,
            atol=FP8_E4M3FN_MAX_SPACING * scale_value,
            # One FP8 step plus the fp16 rounding of the rescaled value
            rtol=0.005,
        )

    @pytest.mark.parametrize(
        "shape",
        [
            (1, 128, 512),
            (4, 128, 512),
            (1, 128, 1024),
            (1, 128, 2048),
            (1, 128, 4096),
        ],
    )
    def test_quantize_dequantize_fp8_production_shapes(self, shape):
        """Test FP8 quantize/dequantize with production-scale tensor shapes.

        Uses standard tolerance values (atol=0.5, rtol=0.1) with typical
        input distributions (mean=1.0, std=2.0, scale=1.0) that don't trigger
        edge cases in FP8 representation.
        """
        # Generate deterministic input with typical distribution
        x = cached_randn(shape, dtype=torch.float16, scale=1.0) * 2.0 + 1.0
        scale = torch.tensor([1.0], dtype=torch.float16)

        def spyre_fn(x, scale):
            x_fp8 = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
            return torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)

        def pytorch_fn(x, scale):
            return _fp8_reference_quantize_dequantize(x, scale)

        compare_with_pytorch(spyre_fn, pytorch_fn, x, scale, atol=0.5, rtol=0.1)

    def test_quantize_dequantize_fp8_4d_shape(self):
        """Test FP8 quantize/dequantize (qfp8ch path) with a 4D input tensor.

        Exercises the general 4D compilation path for quantize_fp8_with_scale
        (qfp8ch / activation quantization).
        """
        shape = (2, 4, 128, 512)
        x = cached_randn(shape, dtype=torch.float16, scale=1.0) * 2.0 + 1.0
        scale = torch.tensor([1.0], dtype=torch.float16)

        def spyre_fn(x, scale):
            x_fp8 = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
            return torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)

        def pytorch_fn(x, scale):
            return _fp8_reference_quantize_dequantize(x, scale)

        compare_with_pytorch(spyre_fn, pytorch_fn, x, scale, atol=0.5, rtol=0.1)

    @pytest.mark.parametrize(
        "shape",
        [
            (2, 12, 384, 128),
            (1, 12, 384, 128),
            (1, 12, 384, 384),
            (2, 12, 128, 128),
            (1, 12, 128, 128),
        ],
        ids=lambda s: "x".join(str(d) for d in s),
    )
    def test_quantize_dequantize_fp8_attention_shapes(self, shape):
        """Test FP8 quantize/dequantize at the 4D attention activation shapes.

        These are mat1 of the test_fp8_scaled_bmm shapes in test_inductor_ops.py,
        so the activation quantizer can be checked without a matmul in the graph.
        """
        x = cached_randn(shape, dtype=torch.float16, scale=1.0) * 2.0 + 1.0
        scale = torch.tensor([1.0], dtype=torch.float16)

        def spyre_fn(x, scale):
            x_fp8 = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
            return torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)

        def pytorch_fn(x, scale):
            return _fp8_reference_quantize_dequantize(x, scale)

        compare_with_pytorch(spyre_fn, pytorch_fn, x, scale, atol=0.5, rtol=0.1)

    def test_fp8_scaled_mm_separate_compilation(self):
        """Regression test for FP8 batchmatmulfp8 SDSC crash under separate compilation.

        Pre-quantizing the weight in one torch.compile call and running _scaled_mm
        in a second torch.compile call crosses the compile boundary: the QFP8WT
        kernel tensor arrives at the batchmatmulfp8 SDSC codegen with a
        flat stick_size=[128] (instead of the canonical [2, 64]) because the
        SpyreTensorLayout crossing the compile boundary loses the 2D-stick structure.
        Without _layout_info_for_tensor restoring it, batchmatmulfp8 codegen
        produced:

            loc("bmm.ddl":22:24): error: Fixed layout with too many dimensions
            DtException: Impossible to match for sdsc0_batchmatmulfp8

        The fix lives in _layout_info_for_tensor (compute_ops.py): it detects the
        flat stick_size=[128] at the compile boundary and restores stick_size=[2, 64].
        """
        M, K, N = 128, 128, 128
        mat_a = cached_randn((M, K), dtype=torch.float16, scale=1.0)
        mat_b = cached_randn((K, N), dtype=torch.float16, scale=1.0)
        scale_a = torch.tensor([1.0], dtype=torch.float16)
        scale_b = torch.max(torch.abs(mat_b)).reshape(1).to(torch.float16)

        mat_a_d = mat_a.to(DEVICE)
        mat_b_d = mat_b.to(DEVICE)
        scale_a_d = scale_a.to(DEVICE)
        scale_b_d = scale_b.to(DEVICE)

        # Quantize activation and weight in separate compiled calls.
        quantize_a = torch.compile(
            lambda x, s: torch.ops.spyre.quantize_fp8_with_scale(x, s)
        )
        quantize_b = torch.compile(
            lambda x, s: torch.ops.spyre.quantize_weight_fp8_with_scale(x, s)
        )
        q_a = quantize_a(mat_a_d, scale_a_d)
        q_b = quantize_b(mat_b_d, scale_b_d)

        # Run _scaled_mm in a third separate compiled call — this is the case
        # that triggered the "Fixed layout with too many dimensions" crash.
        scaled_mm = torch.compile(
            lambda a, b: torch.ops.aten._scaled_mm(
                a,
                b,
                scale_a=None,
                scale_b=None,
                bias=None,
                out_dtype=torch.float16,
            )
        )
        result = scaled_mm(q_a, q_b)

        assert result.dtype == torch.float16, (
            f"Expected torch.float16, got {result.dtype}"
        )
        assert result.shape == (M, N), f"Expected shape ({M}, {N}), got {result.shape}"

    def test_quantize_weight_fp8_with_scale_eager_mode_dtype_only(self):
        """Regression guard: quantize_weight_fp8_with_scale returns a valid FP8 tensor in eager mode.

        A duplicate custom op registration with an empty body can silently overwrite
        the real implementation at import time, causing the op to return None in eager
        mode. A None return fails verify_fp8_dtype immediately.

        This test intentionally checks dtype and shape only — not numerical correctness.
        The qfp8wt op produces a QFP8WT 2D-stick physical layout that is opaque to
        fp8todl16 (dequantize uses a 1D flat read), so a naive quantize→dequantize
        roundtrip will not match a CPU reference. Numerical correctness of the
        qfp8wt → batchmatmulfp8 path is covered by test_fp8_scaled_mm in
        test_inductor_ops.py and by fp8/test_fp8_scaled_mm.py.
        """
        weight = cached_randn((128, 128), dtype=torch.float16, scale=1.0)
        scale = torch.max(torch.abs(weight)).reshape(1)
        weight_d = weight.to(DEVICE)
        scale_d = scale.to(DEVICE)

        # Call directly without torch.compile — exercises the compile_once eager path.
        quantized = torch.ops.spyre.quantize_weight_fp8_with_scale(weight_d, scale_d)

        verify_fp8_dtype(quantized)
        assert quantized.shape == weight_d.shape, (
            f"Expected shape {weight_d.shape}, got {quantized.shape}"
        )

    def test_dequantize_fp8_with_scale_eager_mode(self):
        """Test dequantize_fp8_with_scale in eager mode.

        Validates that dequantize_fp8_with_scale now works in eager mode via
        the compile_once decorator (previously required torch.compile and
        returned None when called directly).

        Uses quantize_fp8_with_scale (qfp8ch path) to produce the FP8 input
        since that path produces a flat QFP8CH layout compatible with
        fp8todl16. Verifies numerical correctness via a compiled roundtrip.
        """
        x = cached_randn((1, 2, 128), dtype=torch.float16, scale=1.0)
        scale = torch.tensor([1.0], dtype=torch.float16)

        def spyre_fn(inp, s):
            q = torch.ops.spyre.quantize_fp8_with_scale(inp, s)
            return torch.ops.spyre.dequantize_fp8_with_scale(q, s)

        def pytorch_fn(inp, s):
            return _fp8_reference_quantize_dequantize(inp, s)

        compare_with_pytorch(spyre_fn, pytorch_fn, x, scale, atol=0.5, rtol=0.1)

    def test_quantscalepertokenfp8_eager_mode(self):
        """Test quantscalepertokenfp8 in eager mode via compile_once.

        Validates that quantscalepertokenfp8 can be called directly without
        torch.compile and returns a numerically correct per-token scale tensor.

        The CPU reference is ``amax(|x|, dim=-1, keepdim=True) / FP8_E4M3FN_MAX``,
        clipped from below by ``QUANTSCALEPERTOKENFP8_CLIP_MIN`` to match the
        hardware's clipMin guard.  FP16 encoding of ``mulConst = 1 / 448.0``
        introduces up to one ULP of rounding (≈ 9.8e-4 relative), so atol=1e-3
        is sufficient.
        """
        x = cached_randn((2, 4, 128), dtype=torch.float16, scale=1.0)
        x_d = x.to(DEVICE)

        # Call directly without torch.compile — exercises the compile_once eager path.
        scale_d = torch.ops.spyre.quantscalepertokenfp8(x_d)

        # Shape: last dim collapsed to 1.
        assert scale_d.shape == (2, 4, 1), (
            f"Expected shape (2, 4, 1), got {scale_d.shape}"
        )
        assert scale_d.dtype == torch.float16, (
            f"Expected dtype torch.float16, got {scale_d.dtype}"
        )

        # Numerical reference: amax / FP8_E4M3FN_MAX, clipped at QUANTSCALEPERTOKENFP8_CLIP_MIN.
        scale_ref = (
            x.abs().amax(dim=-1, keepdim=True).to(torch.float16) / FP8_E4M3FN_MAX
        ).clamp(min=QUANTSCALEPERTOKENFP8_CLIP_MIN)

        torch.testing.assert_close(
            scale_d.cpu(),
            scale_ref,
            atol=1e-3,
            rtol=0.0,
            msg="quantscalepertokenfp8 eager mode: scale mismatch vs CPU reference",
        )

    def _run_quantize_dequantize_fp8_test(
        self,
        shape,
        scale_value,
        mean,
        std,
        atol,
        rtol=0.0,
    ):
        x = cached_randn(shape, dtype=torch.float16, scale=1.0) * std + mean
        scale = torch.tensor([scale_value], dtype=torch.float16)

        def spyre_fn(x, scale):
            x_fp8 = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
            return torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)

        def pytorch_fn(x, scale):
            return _fp8_reference_quantize_dequantize(x, scale)

        compare_with_pytorch(
            spyre_fn,
            pytorch_fn,
            x,
            scale,
            atol=atol,
            rtol=rtol,
        )

    # ========================================================================
    # quantscalepertokenfp8 Tests
    # ========================================================================

    def test_quantscalepertokenfp8_basic(self):
        """Test basic quantscalepertokenfp8 functionality.

        Validates:
        - Correct output shape: [batch, seq, hidden] → [batch, seq, 1]
        - Correct output dtype: torch.float16
        - Numerical correctness against CPU reference
        """
        x = cached_randn((2, 4, 8), dtype=torch.float16, scale=1.0)

        def spyre_fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x)

        def pytorch_fn(x):
            return torch.amax(torch.abs(x), dim=-1, keepdim=True) / FP8_E4M3FN_MAX

        # rtol=2e-3: FP16 encoding of mulConst + device multiply each contribute up to
        # ~4.9e-4 relative error; 2e-3 gives a safe margin over the ~9.8e-4 worst case.
        compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=1e-3, rtol=2e-3)

    @pytest.mark.parametrize(
        "shape,mean,std",
        [
            # Small values - typical activation ranges
            ((2, 4, 32), 0.0, 1.0),
            ((2, 4, 32), 0.0, 5.0),
            # Medium values - moderate activation ranges
            ((2, 4, 32), 10.0, 50.0),
            ((2, 4, 32), 50.0, 100.0),
            # Large values - near FP8 boundaries
            ((2, 4, 32), 100.0, 100.0),
            ((2, 4, 32), 200.0, 200.0),
        ],
    )
    def test_quantscalepertokenfp8_numerical_correctness(self, shape, mean, std):
        """Test quantscalepertokenfp8 numerical correctness across value ranges.

        Validates the scale computation:
        scale = clamp(amax(abs(input), dim=-1) * mulConst, clipMin, clipMax)
        where mulConst = 1/scale_ub FP16-encoded.

        Tests various input distributions to ensure correctness across
        typical activation ranges, moderate ranges, and boundary cases.
        """
        x = cached_randn(shape, dtype=torch.float16, scale=1.0) * std + mean

        def spyre_fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x)

        def pytorch_fn(x):
            return torch.amax(torch.abs(x), dim=-1, keepdim=True) / FP8_E4M3FN_MAX

        compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=1e-3, rtol=2e-3)

    @pytest.mark.parametrize(
        "shape,scale_ub",
        [
            ((2, 4, 8), FP8_E4M3FN_MAX),  # Default FP8_E4M3FN_MAX
            ((2, 4, 8), FP8_E4M3_HALF_MAX),  # Half of default
            ((2, 4, 8), 100.0),  # Custom value to test non-standard quantization range
            ((2, 4, 32), FP8_E4M3FN_MAX),  # Larger hidden dim
            ((1, 128, 512), FP8_E4M3FN_MAX),  # Production-like shape
            ((1, 128, 512), FP8_E4M3_HALF_MAX),  # Production-like with custom scale_ub
        ],
    )
    def test_quantscalepertokenfp8_custom_scale_ub(self, shape, scale_ub):
        """Test quantscalepertokenfp8 with custom scale_ub parameter.

        Validates that the scale_ub parameter correctly adjusts the
        scale computation for different quantization ranges.
        """
        x = cached_randn(shape, dtype=torch.float16, scale=1.0)

        def spyre_fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x, scale_ub=scale_ub)

        def pytorch_fn(x):
            return torch.amax(torch.abs(x), dim=-1, keepdim=True) / scale_ub

        compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=1e-3, rtol=2e-3)

    @pytest.mark.parametrize(
        "shape",
        [
            (1, 128, 512),  # Small batch, medium hidden
            (4, 128, 512),  # Medium batch, medium hidden
            (1, 128, 1024),  # Small batch, large hidden
            (1, 128, 2048),  # Small batch, very large hidden
            (1, 128, 4096),  # Small batch, production hidden
            (8, 2048, 4096),  # Production scale
        ],
    )
    def test_quantscalepertokenfp8_production_shapes(self, shape):
        """Test quantscalepertokenfp8 with production-scale tensor shapes.

        Validates correctness and performance with realistic tensor sizes
        used in production LLM inference and training workloads.
        """
        x = cached_randn(shape, dtype=torch.float16, scale=1.0) * 2.0 + 1.0

        def spyre_fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x)

        def pytorch_fn(x):
            return torch.amax(torch.abs(x), dim=-1, keepdim=True) / FP8_E4M3FN_MAX

        compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=1e-3, rtol=2e-3)

    def test_quantscalepertokenfp8_zero_input_handling(self):
        """Verify quantscalepertokenfp8 handles zero input without crashing.

        Tests that the operation gracefully handles all-zero input tensors.
        Per the hardware contract, the scale is clamped to clipMin
        (QUANTSCALEPERTOKENFP8_CLIP_MIN) to prevent division by zero in
        subsequent quantization steps.
        """
        x = cached_randn((2, 4, 8), dtype=torch.float16, scale=1.0) * 0.0

        def spyre_fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x)

        def pytorch_fn(x):
            amax = torch.amax(torch.abs(x), dim=-1, keepdim=True)
            scale = amax / FP8_E4M3FN_MAX
            return scale.clamp(min=QUANTSCALEPERTOKENFP8_CLIP_MIN)

        compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=1e-3, rtol=2e-3)

    @pytest.mark.parametrize(
        "shape,scale_ub",
        [
            ((2, 4, 128), FP8_E4M3FN_MAX),
            ((1, 128, 512), FP8_E4M3FN_MAX),
        ],
    )
    def test_quantscalepertokenfp8_with_quantize_integration(self, shape, scale_ub):
        """Test quantscalepertokenfp8 integrated with quantize/dequantize pipeline.

        Validates the complete FP8 quantization workflow:
        1. Compute per-token scale using quantscalepertokenfp8
        2. Quantize to FP8 using quantize_fp8_with_scale
        3. Dequantize back to FP16 using dequantize_fp8_with_scale
        4. Verify roundtrip accuracy

        This tests the primary use case of quantscalepertokenfp8 in
        production FP8 quantization pipelines.
        """
        x = cached_randn(shape, dtype=torch.float16, scale=1.0) * 2.0 + 1.0

        def spyre_fn(x):
            # Compute per-token scale
            scale = torch.ops.spyre.quantscalepertokenfp8(x, scale_ub=scale_ub)
            # Quantize to FP8
            x_fp8 = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
            # Dequantize back to FP16
            return torch.ops.spyre.dequantize_fp8_with_scale(x_fp8, scale)

        def pytorch_fn(x):
            # CPU reference implementation
            scale = torch.amax(torch.abs(x), dim=-1, keepdim=True) / scale_ub
            x_scaled = x / scale
            x_fp8 = x_scaled.clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX).to(
                torch.float8_e4m3fn
            )
            return x_fp8.to(torch.float16) * scale

        # Use tolerance appropriate for FP8 quantization roundtrip
        compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=2.0, rtol=0.0)

    @pytest.mark.parametrize(
        "input_type,shape",
        [
            ("zeros", (2, 4, 8)),
            ("near_zero", (2, 4, 8)),
            ("large", (2, 4, 8)),
            ("mixed_signs", (2, 4, 32)),
            ("large_hidden", (1, 1, 8192)),
            ("sub_stick_token", (1, 1, 8)),
        ],
    )
    def test_quantscalepertokenfp8_edge_cases(self, input_type, shape):
        """Test quantscalepertokenfp8 with edge case inputs.

        Validates behavior with boundary conditions:
        - zeros: All zero tensor (scale clamped to clipMin, not zero)
        - near_zero: Very small values (scale clamped to clipMin)
        - large: Values near FP16 max (65504)
        - mixed_signs: Positive and negative values
        - large_hidden: Very large hidden dimension
        - sub_stick_token: A single token shorter than one stick
        """
        if input_type == "zeros":
            x = cached_randn(shape, dtype=torch.float16, scale=1.0) * 0.0
        elif input_type == "near_zero":
            x = cached_randn(shape, dtype=torch.float16, scale=1.0) * 0.0 + 1e-6
        elif input_type == "large":
            # Near FP16 max (65504), but within safe range
            x = (
                cached_randn(shape, dtype=torch.float16, scale=1.0) * 0.0
                + FP16_SAFE_LARGE_VALUE
            )
        elif input_type == "mixed_signs":
            x = cached_randn(shape, dtype=torch.float16, scale=1.0) * MIXED_SIGNS_SCALE
        elif input_type in ("large_hidden", "sub_stick_token"):
            x = cached_randn(shape, dtype=torch.float16, scale=1.0)
        else:
            raise ValueError(f"Unknown input_type: {input_type}")

        def spyre_fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x)

        def pytorch_fn(x):
            amax = torch.amax(torch.abs(x), dim=-1, keepdim=True)
            scale = amax / FP8_E4M3FN_MAX
            # Reflect hardware clipMin clamp: scale never collapses to zero.
            # rtol=2e-3 accounts for FP16 encoding of mulConst (up to ~9.8e-4 rel error).
            return scale.clamp(min=QUANTSCALEPERTOKENFP8_CLIP_MIN)

        compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=1e-3, rtol=2e-3)

    @pytest.mark.parametrize(
        "scale_ub,should_fail,match",
        [
            (0.0, True, "scale_ub must be positive"),  # Zero
            (-1.0, True, "scale_ub must be positive"),  # Negative
            (float("nan"), True, "scale_ub must be a finite number"),  # NaN
            (float("inf"), True, "scale_ub must be a finite number"),  # +inf
            (float("-inf"), True, "scale_ub must be a finite number"),  # -inf
            (1e-6, True, "overflows FP16"),  # mulConst=1e6 overflows FP16
            (1e5, True, "underflows FP16"),  # mulConst=1e-5 < FP16 tiny, underflows
            (448.0, False, None),  # Valid default
            (224.0, False, None),  # Valid half range
        ],
    )
    def test_quantscalepertokenfp8_scale_ub_validation(
        self, scale_ub, should_fail, match
    ):
        """Test that invalid scale_ub values raise appropriate errors.

        Validates:
        - scale_ub=0.0 raises ValueError
        - scale_ub<0 raises ValueError
        - NaN and ±inf raise ValueError (non-finite)
        - scale_ub too small raises ValueError (mulConst overflows FP16)
        - scale_ub too large raises ValueError (mulConst underflows FP16)
        - Valid positive values in FP16 reciprocal range work correctly
        """
        x = cached_randn((2, 4, 8), dtype=torch.float16, scale=1.0)

        def spyre_fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x, scale_ub=scale_ub)

        def pytorch_fn(x):
            return torch.amax(torch.abs(x), dim=-1, keepdim=True) / scale_ub

        if should_fail:
            with pytest.raises(InductorError, match=match):
                compare_with_pytorch(spyre_fn, pytorch_fn, x)
        else:
            compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=1e-3, rtol=2e-3)

    @pytest.mark.parametrize(
        "shape,sencores",
        [
            pytest.param(shape, n, id=f"{'x'.join(map(str, shape))}-cores{n}")
            for _, shape in PER_TOKEN_MODEL_SHAPES
            for n in SENCORES_BASE
        ],
    )
    def test_quantscalepertokenfp8_model_shapes(self, shape, sencores):
        """SBPT-01..SBPT-15: the per-token scale matches the CPU result."""
        x = cached_randn(shape, dtype=torch.float16, scale=1.0) * 2.0 + 1.0

        def spyre_fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x)

        def pytorch_fn(x):
            scale = torch.amax(torch.abs(x), dim=-1, keepdim=True) / FP8_E4M3FN_MAX
            return scale.clamp(min=QUANTSCALEPERTOKENFP8_CLIP_MIN)

        with config.patch({"sencores": sencores}):
            compare_with_pytorch(spyre_fn, pytorch_fn, x, atol=1e-3, rtol=2e-3)

    @expects_raise
    @pytest.mark.parametrize("sencores", SENCORES_BASE, ids=lambda n: f"cores{n}")
    def test_quantscalepertokenfp8_rejects_scalar(self, sencores):
        """SBPT-16: a scalar (0-dim) input is rejected."""

        def fn(x):
            return torch.ops.spyre.quantscalepertokenfp8(x)

        x = torch.tensor(1.0, dtype=torch.float16)
        with (
            config.patch({"sencores": sencores}),
            pytest.raises(TorchRuntimeError, match="at least 1 dimension"),
        ):
            _compile_and_run(fn, (x,), DEVICE)

    # Sliced FP16 -> FP8 reads (#6239). qfp8ch writes sticks of 128 elements, so a
    # slice's output stick pairs two FP16 sticks.
    @staticmethod
    def _sliced_qfp8ch(row, col):
        """``dq(qfp8ch(a[slice])) + dq(qfp8ch(b[slice])).t()`` and its CPU reference.

        The transpose makes the consumer want the other operand's stick on another
        dim, so the FP16 input has to be restickified before the conversion.
        """
        x = cached_randn((128, 128), differentiation=f"qfp8ch_slice_x_{row}_{col}")
        y = cached_randn((128, 128), differentiation=f"qfp8ch_slice_y_{row}_{col}")
        scale = torch.ones((64, 1), dtype=torch.float16)

        def window(t):
            return t[row : row + 64, col : col + 64]

        def spyre_fn(a, b, scale):
            qa = torch.ops.spyre.qfp8ch(window(a))
            qb = torch.ops.spyre.qfp8ch(window(b))
            return (
                torch.ops.spyre.dequantize_fp8_with_scale(qa, scale)
                + torch.ops.spyre.dequantize_fp8_with_scale(qb, scale).t()
            )

        def pytorch_fn(a, b, scale):
            return (
                _fp8_reference_quantize_dequantize(window(a), scale)
                + _fp8_reference_quantize_dequantize(window(b), scale).t()
            )

        return spyre_fn, pytorch_fn, (x, y, scale)

    def test_qfp8ch_sliced_mid_stick_offset(self):
        """Both slices start mid-stick on the columns and one is transposed.

        Slicing must not change the answer, so the result is compared exactly with
        the same window copied into a tensor of its own. The CPU reference only
        bounds it: the device rounds the input to DLFloat16 before FP8, so a value
        next to a midpoint can land one E4M3 step off, and the sum of two such
        values can be off by a step of either (0.25 for |v| in [2, 4))."""
        spyre_fn, pytorch_fn, args = self._sliced_qfp8ch(0, 32)
        x, y, scale = args
        sliced = _compile_and_run(spyre_fn, args, DEVICE)

        def whole_fn(a, b, scale):
            qa = torch.ops.spyre.qfp8ch(a)
            qb = torch.ops.spyre.qfp8ch(b)
            return (
                torch.ops.spyre.dequantize_fp8_with_scale(qa, scale)
                + torch.ops.spyre.dequantize_fp8_with_scale(qb, scale).t()
            )

        whole = _compile_and_run(
            whole_fn,
            (x[:64, 32:96].contiguous(), y[:64, 32:96].contiguous(), scale),
            DEVICE,
        )
        assert torch.equal(sliced, whole), "slicing changed the converted values"
        compare_with_pytorch(
            spyre_fn, pytorch_fn, *args, atol=0.5, rtol=0.125, target=sliced
        )

    @expects_raise
    def test_qfp8ch_sliced_stick_aligned_offset_rejected(self):
        """A slice that starts on the second stick of a pair is rejected, with or
        without a consumer that moves the stick: the FP8 stick pair cannot start
        inside a stick pair of the input.

        See #7299. When this is supported the test must become a positive one,
        like test_qfp8ch_sliced_mid_stick_offset.
        """
        spyre_fn, _, args = self._sliced_qfp8ch(0, 64)
        with pytest.raises(InductorError, match="staggered read starting at stick"):
            _compile_and_run(spyre_fn, args, DEVICE)


# Test utilities for FP8 operations
def verify_fp8_dtype(tensor):
    """Verify tensor has FP8 E4M3 dtype."""
    assert tensor.dtype == torch.float8_e4m3fn, (
        f"Expected dtype torch.float8_e4m3fn, got {tensor.dtype}"
    )


def verify_fp16_dtype(tensor):
    """Verify tensor has FP16 dtype."""
    assert tensor.dtype == torch.float16, (
        f"Expected dtype torch.float16, got {tensor.dtype}"
    )
