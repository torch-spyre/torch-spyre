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

"""EPIC-39 Flexible Data Types — dtype conversion tests.

Organized by coverage area:
  TestExplicitConversion — explicit .to(dtype), shortcuts, non-contiguous layouts
  TestImplicitPromotion  — mixed-dtype tensor ops, reductions, workarounds
  TestDataTransfer       — compiled roundtrips, H2D, D2H, eager cross-device copy
  TestUnsupportedGates   — compiled and eager rejection gates, int64 downcast
  TestModelIntegration   — compiled model-layer integration
"""

import functools
import unittest
import unittest.mock
import warnings

import pytest
import torch
from torch.testing._internal.common_utils import set_warn_always_context

import utils_inductor
from utils_inductor import cached_randn


def _rejected(match, issue):
    """Assert that the test body is rejected with a message matching ``match``.

    For a case that is not supported yet (tracked by ``issue``) or is rejected on
    purpose. The test fails if the body stops raising or raises something else, so
    when the rejection is lifted the test has to become a positive one.
    """

    def decorate(test):
        @functools.wraps(test)
        def rejected(*args, **kwargs):
            with pytest.raises(Exception, match=match):
                test(*args, **kwargs)

        rejected.tracking_issue = issue
        return utils_inductor.expects_raise(rejected)

    return decorate


class TestExplicitConversion(unittest.TestCase):
    """Bucket B: explicit .to(dtype), shortcut methods, non-contiguous layouts."""

    def compare_with_cpu(self, *args, **kwargs):
        return utils_inductor.compare_with_cpu(*args, **kwargs)

    def test_to_dtype_fp16_to_fp32_2d_stick_aligned(self):
        """(4,64) fp16->fp32 roundtrip, 2D stick-aligned shape."""
        x = cached_randn((4, 64), differentiation="sa02_fp16fp32")

        def fn(t):
            return t.to(torch.float32).to(torch.float16)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_to_dtype_fp16_to_fp32_unaligned_4x16(self):
        """(4,16) fp16->fp32, unaligned last dim."""
        x = cached_randn((4, 16), differentiation="sa03_4x16")

        def fn(t):
            return t.to(torch.float32).to(torch.float16)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_to_dtype_fp16_to_fp32_unaligned_4x68(self):
        """(4,68) fp16->fp32, unaligned last dim."""
        x = cached_randn((4, 68), differentiation="sa04_4x68")

        def fn(t):
            return t.to(torch.float32).to(torch.float16)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_to_dtype_fp16_to_fp32_fp32_stick_aligned(self):
        """(4,32) fp16->fp32, fp32-stick-aligned (last dim multiple of 32)."""
        x = cached_randn((4, 32), differentiation="sa05_4x32")

        def fn(t):
            return t.to(torch.float32).to(torch.float16)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_to_dtype_bf16_to_fp32_2d_stick_aligned(self):
        """(4,64) bf16->fp32 roundtrip, 2D stick-aligned shape."""
        x = cached_randn((4, 64), dtype=torch.bfloat16, differentiation="sa08_bf16fp32")

        def fn(t):
            return t.to(torch.float32).to(torch.bfloat16)

        self.assertEqual(fn(x).dtype, torch.bfloat16)
        self.compare_with_cpu(fn, x, run_eager=False)

    def test_to_dtype_chain_fp16_fp32_bf16(self):
        """chain fp16->fp32->bf16."""
        x = cached_randn((4, 64), differentiation="sa12_chain")

        def fn(t):
            return t.to(torch.float32).to(torch.bfloat16)

        self.assertEqual(fn(x).dtype, torch.bfloat16)
        self.compare_with_cpu(fn, x, run_eager=False)

    def test_neg_fp16_dtype_preserved_after_explicit_cast(self):
        """neg on fp32-cast of fp16 tensor."""
        x = cached_randn((4, 64), differentiation="sa13_neg")

        def fn(t):
            y = t.to(torch.float32)
            return torch.neg(y).to(torch.float16)

        self.assertEqual(fn(x).dtype, torch.float16)
        self.compare_with_cpu(fn, x, run_eager=False)

    def test_abs_fp16_dtype_preserved(self):
        """abs on fp16 preserves fp16 dtype."""
        x = cached_randn((4, 64), differentiation="sa14_abs")

        def fn(t):
            return torch.abs(t)

        self.compare_with_cpu(fn, x, run_eager=False)

    @pytest.mark.filterwarnings("ignore::torch_spyre.ops.fallbacks.FallbackWarning")
    def test_eager_to_dtype_fp32_to_fp16(self):
        """Eager fp32→fp16 cast on a Spyre tensor."""
        x = torch.randn((4, 64), dtype=torch.float32).to("spyre")
        result = x.to(torch.float16)
        assert result.dtype == torch.float16
        assert result.device.type == "spyre"
        expected = x.cpu().to(torch.float16)
        assert torch.allclose(result.cpu(), expected, atol=1e-2, rtol=1e-2)

    def _check_eager_cast(self, x, fn):
        """Run ``fn`` eagerly on ``x`` moved to Spyre and compare with the CPU."""
        result = fn(x.to("spyre"))
        expected = fn(x)
        self.assertEqual(result.dtype, expected.dtype)
        self.assertEqual(result.device.type, "spyre")
        torch.testing.assert_close(
            result.cpu().float(), expected.float(), atol=1e-2, rtol=1e-2
        )

    def test_eager_cast_of_a_view_that_cuts_the_stick_dim(self):
        """An eager cast of a reshaped view whose reshape cuts the stick dim (#6659).

        The view shares its base's device layout, which cannot express a read of
        the new shape (stick expression ``Mod(160*d1 + d2, 64)``, ``Mod(d1, 40)``,
        ...), so it is copied before the conversion, as for every other eager op.
        It raised "Unexpected stick expression". The ``(2,8,40)`` copy keeps its
        stick on the 2 rows, one fp32 stick after ``.float()``, so it is
        restickified to the canonical layout first ("requires whole stick pairs"
        otherwise); the 64-row one is not.
        """
        f16, bf16, f32 = torch.float16, torch.bfloat16, torch.float32
        cases = {
            "fp16 (64,8,40) to (64,320), 64 rows": (
                torch.randn(64, 8, 40, dtype=f16),
                lambda t: t.reshape(64, 320).float(),
            ),
            "bf16 (2,8,40) to (2,320)": (
                torch.randn(2, 8, 40, dtype=bf16),
                lambda t: t.reshape(2, 320).float(),
            ),
            "int32 (2,8,40) to (2,320) .half()": (
                torch.randint(-50, 50, (2, 8, 40), dtype=torch.int32),
                lambda t: t.reshape(2, 320).half(),
            ),
            "int64 (2,8,40) to (2,320) .half()": (
                torch.randint(-50, 50, (2, 8, 40), dtype=torch.int64),
                lambda t: t.reshape(2, 320).half(),
            ),
            "fp16 (1,64,25600) to (1,64,160,160) .float()": (
                torch.randn(1, 64, 25600, dtype=f16),
                lambda t: t.reshape(1, 64, 160, 160).float(),
            ),
            "fp16 (1,64,25600) to (1,64,160,160) .to(fp32)": (
                torch.randn(1, 64, 25600, dtype=f16),
                lambda t: t.reshape(1, 64, 160, 160).to(f32),
            ),
            "fp16 (2,8,40) to (2,320)": (
                torch.randn(2, 8, 40, dtype=f16),
                lambda t: t.reshape(2, 320).float(),
            ),
            "fp16 (1,2,4,8,7) to (1,8,56), no free dim": (
                torch.randn(1, 2, 4, 8, 7, dtype=f16),
                lambda t: t.reshape(1, 8, 56).float(),
            ),
            "bool (64,) to (8,8)": (
                torch.rand(64) > 0.5,
                lambda t: t.reshape(8, 8).float(),
            ),
            # A bool view is rebuilt as float16 with one conversion; its
            # logical_not rebuild reads these two views wrong.
            "bool (2,320) to (2,8,40) .half()": (
                torch.rand(2, 320) > 0.5,
                lambda t: t.reshape(2, 8, 40).half(),
            ),
            "bool (2,320) to (2,8,40) .float()": (
                torch.rand(2, 320) > 0.5,
                lambda t: t.reshape(2, 8, 40).float(),
            ),
            "bool (2,3,4,50) to (2,3,200) .half()": (
                torch.rand(2, 3, 4, 50) > 0.5,
                lambda t: t.reshape(2, 3, 200).half(),
            ),
            "bool (2,3,4,50) to (2,3,200) .float()": (
                torch.rand(2, 3, 4, 50) > 0.5,
                lambda t: t.reshape(2, 3, 200).float(),
            ),
            "bool (1,64,25600) to (1,64,160,160) .float()": (
                torch.rand(1, 64, 25600) > 0.5,
                lambda t: t.reshape(1, 64, 160, 160).float(),
            ),
            "bf16 (1,64,25600) to (1,64,160,160)": (
                torch.randn(1, 64, 25600, dtype=bf16),
                lambda t: t.reshape(1, 64, 160, 160).float(),
            ),
            "fp32 (2,8,40) to (2,320) .half()": (
                torch.randn(2, 8, 40, dtype=f32),
                lambda t: t.reshape(2, 320).half(),
            ),
            "fp16 (8,65) flatten": (
                torch.randn(8, 65, dtype=f16),
                lambda t: t.flatten().float(),
            ),
        }
        for name, (x, fn) in cases.items():
            with self.subTest(name):
                self._check_eager_cast(x, fn)

    def test_eager_cast_entry_points_of_a_view_that_cuts_the_stick_dim(self):
        """Every eager cast entry point copies such a view first (#6659):
        ``.float()`` / ``.bfloat16()`` / ``.type()`` reach ``aten::_to_copy``,
        ``.to(...)`` the patched ``Tensor.to``; both run ``spyre::to_dtype_d2d``."""
        f32 = torch.float32
        x = torch.randn(2, 8, 40, dtype=torch.float16)
        cases = {
            ".float()": lambda t: t.reshape(2, 320).float(),
            ".to(dtype)": lambda t: t.reshape(2, 320).to(f32),
            ".to(dtype=)": lambda t: t.reshape(2, 320).to(dtype=f32),
            ".to(device, dtype)": lambda t: t.reshape(2, 320).to(t.device, f32),
            ".type(dtype)": lambda t: t.reshape(2, 320).type(f32),
            ".bfloat16()": lambda t: t.reshape(2, 320).bfloat16(),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                self._check_eager_cast(x, fn)

    def test_eager_cast_copies_only_a_view_its_layout_cannot_serve(self):
        """The copy is made once for a view whose layout cannot serve its shape,
        and never for a view it can serve or a plain tensor (#6659)."""
        import torch_spyre.ops.eager as eager

        f16 = torch.float16
        cases = {
            "reshape that cuts the stick dim": (
                torch.randn(2, 8, 40, dtype=f16),
                lambda t: t.reshape(2, 320).float(),
                1,
            ),
            "stick-aligned reshape": (
                torch.randn(4, 128, dtype=f16),
                lambda t: t.reshape(4, 2, 64).float(),
                0,
            ),
            "stick-aligned slice": (
                torch.randn(4, 128, dtype=f16),
                lambda t: t[:, 64:].float(),
                0,
            ),
            "bool view, rebuilt as float16": (
                torch.rand(2, 320) > 0.5,
                lambda t: t.reshape(2, 8, 40).float(),
                1,
            ),
            "plain tensor": (torch.randn(2, 320, dtype=f16), lambda t: t.float(), 0),
        }
        rebuild = eager._rebuild_view_on_device
        for name, (x, fn, copies) in cases.items():
            with self.subTest(name):
                calls = []

                def counting(view, *args, calls=calls, **kwargs):
                    calls.append(view)
                    return rebuild(view, *args, **kwargs)

                with unittest.mock.patch.object(
                    eager, "_rebuild_view_on_device", counting
                ):
                    self._check_eager_cast(x, fn)
                self.assertEqual(len(calls), copies)

    @_rejected("Unexpected stick expression", 6795)
    def test_eager_cast_of_a_row_slice_of_a_view_that_cuts_the_stick_dim(self):
        """A view at a storage offset whose layout cannot serve it is cloned first,
        as for every other eager op, and the clone reads it through its base's
        layout, which is rejected; ``* 2`` raises the same. The offset (640) is a
        whole number of sticks. TODO(#6795): a positive test once such a view can
        be rebuilt on the device (its compiled read is wrong today)."""
        x = torch.randn(4, 8, 40, dtype=torch.float16)
        self._check_eager_cast(x, lambda t: t.reshape(4, 320)[2:].float())

    @_rejected("Unexpected stick expression", 6795)
    def test_eager_cast_of_a_stick_slice_of_a_view_that_cuts_the_stick_dim(self):
        """As above, for a slice along the stick dim of the reshape (offset 64).
        TODO(#6795): a positive test when it is fixed."""
        x = torch.randn(2, 8, 40, dtype=torch.float16)
        self._check_eager_cast(x, lambda t: t.reshape(2, 320)[:, 64:].float())

    @_rejected("Unable to determine the stick dimension for DL16_TO_FP32", 6797)
    def test_eager_cast_of_a_stick_aligned_reshape_with_a_size1_dim(self):
        """The reshape does not cut the stick dim, so the view is not copied; the
        fp32 result's stick dim is found twice by the read-back. Without the size-1
        dim, or compiled, it is right. TODO(#6797): a positive test when fixed."""
        x = torch.randn(1, 64, 128, dtype=torch.float16)
        self._check_eager_cast(x, lambda t: t.reshape(1, 64, 2, 64).float())

    def test_to_dtype_transposed_fp16_to_fp32(self):
        """fp16->fp32 on a transposed (non-contiguous) tensor."""
        x = cached_randn((64, 4), differentiation="ncex01_transpose")

        def fn(t):
            return t.t().to(torch.float32).to(torch.float16)

        self.assertEqual(fn(x).dtype, torch.float16)
        self.compare_with_cpu(fn, x, run_eager=False)

    def test_to_dtype_strided_slice_fp16_to_fp32(self):
        """fp16->fp32 on a stride-2 sliced non-contiguous tensor."""
        x = cached_randn((4, 128), differentiation="ncex02_stride")

        def fn(t):
            return t[:, ::2].to(torch.float32).to(torch.float16)

        self.compare_with_cpu(fn, x, run_eager=False)

    # A conversion of a slice whose consumer moves the stick (a slice added to the
    # transpose of another) needs the input restickified before the cast, as the
    # cast's own output cannot be (#6239). The sums are of fp16 inputs in fp32, so
    # the tolerance is far tighter than the 0.1 default: a wrong element is off by
    # a whole input value, not by rounding.
    _SLICED_RESTICK_TOL = dict(atol=1e-2, rtol=1e-2)

    def _sliced_restickify_case(self, tag, row, col, dtype=torch.float16):
        """``a[row:row+64, col:col+64].float() + b[...].float().t()`` on [128, 128]."""
        x = cached_randn((128, 128), differentiation=f"sliced_restick_x_{tag}")
        y = cached_randn((128, 128), differentiation=f"sliced_restick_y_{tag}")
        x, y = x.to(dtype), y.to(dtype)

        def fn(a, b):
            return (
                a[row : row + 64, col : col + 64].to(torch.float32)
                + b[row : row + 64, col : col + 64].to(torch.float32).t()
            )

        self.compare_with_cpu(fn, x, y, run_eager=False, **self._SLICED_RESTICK_TOL)

    def test_to_dtype_sliced_read_restickify_aligned_col_offset(self):
        """A slice at a stick-aligned column offset: its num-sticks dim holds the
        constant 1, which the restickify target must still find."""
        self._sliced_restickify_case("aligned", 64, 64)

    def test_to_dtype_sliced_read_restickify_mid_stick_offset(self):
        """Both slices start mid-stick on the columns. Neither has a dense layout
        the other can pair with, so the conversions read their inputs in a sparse
        layout."""
        self._sliced_restickify_case("mid_col", 0, 32)

    def test_to_dtype_sliced_read_restickify_mid_stick_row_offset(self):
        """Both slices start mid-stick on the rows, so the restickified source is
        the one with the offset stick."""
        self._sliced_restickify_case("mid_row", 32, 0)

    def test_to_dtype_sliced_read_restickify_mid_stick_both_offsets(self):
        """Both offsets mid-stick at once, with a row offset on top."""
        self._sliced_restickify_case("mid_both", 64, 32)

    def test_to_dtype_sliced_read_restickify_bf16(self):
        """The same pairing for bf16, which shares fp16's device format
        (SEN169_FP16), so takes the same restickify sources."""
        self._sliced_restickify_case("bf16", 0, 32, dtype=torch.bfloat16)

    # A reshape together with a slice (#6239): a slice of a reshaped view, and a
    # reshape around a single sliced operand, so the consumer is not a multi-arg
    # pointwise with mixed element arrangements.
    def _sliced_reshape_inputs(self, tag):
        x = cached_randn((128, 128), differentiation=f"sliced_reshape_x_{tag}")
        y = cached_randn((128, 128), differentiation=f"sliced_reshape_y_{tag}")
        return x, y

    def test_to_dtype_sliced_read_restickify_of_reshaped_view_aligned(self):
        """A slice of a reshaped view, so the host coordinates carry a reshape and
        an offset (column 64), added to the transpose of another."""
        x, y = self._sliced_reshape_inputs("view_aligned")

        def fn(a, b):
            return (
                a.view(128, 2, 64)[0:64, 1, :].to(torch.float32)
                + b.view(128, 2, 64)[0:64, 1, :].to(torch.float32).t()
            )

        self.compare_with_cpu(fn, x, y, run_eager=False, **self._SLICED_RESTICK_TOL)

    def test_to_dtype_sliced_read_restickify_of_reshaped_view_mid_stick(self):
        """The same with the offset mid-stick (column 32)."""
        x, y = self._sliced_reshape_inputs("view_mid")

        def fn(a, b):
            return (
                a.view(128, 4, 32)[0:32, 1, :].to(torch.float32)
                + b.view(128, 4, 32)[0:32, 1, :].to(torch.float32).t()
            )

        self.compare_with_cpu(fn, x, y, run_eager=False, **self._SLICED_RESTICK_TOL)

    def test_to_dtype_sliced_read_reshape_then_cast_reduction(self):
        """A mid-stick slice reshaped, converted, then reduced over the dim the
        reshape split off."""
        x, _ = self._sliced_reshape_inputs("reshape_cast")

        def fn(a):
            return a[0:64, 32:96].reshape(32, 2, 64).to(torch.float32).sum(1)

        self.compare_with_cpu(fn, x, run_eager=False, **self._SLICED_RESTICK_TOL)

    def test_to_dtype_sliced_read_cast_then_reshape_reduction(self):
        """A mid-stick slice converted, reshaped, then reduced over the leading
        dim the reshape split off."""
        x, _ = self._sliced_reshape_inputs("cast_reshape")

        def fn(a):
            return a[0:64, 32:96].to(torch.float32).reshape(32, 2, 64).sum(0)

        self.compare_with_cpu(fn, x, run_eager=False, **self._SLICED_RESTICK_TOL)

    def test_to_dtype_expanded_view_fp16_to_fp32(self):
        """fp16->fp32 on an expand()ed zero-stride tensor."""
        x = cached_randn((1, 64), differentiation="ncex03_expand")

        def fn(t):
            return t.expand(4, 64).to(torch.float32).to(torch.float16)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_float_shortcut_value_correctness(self):
        """fp16.float() then .half() — compiled roundtrip correctness."""
        x = cached_randn((4, 64), differentiation="sc01_float")

        def fn(t):
            y = t.float()
            return y.half()

        self.assertEqual(fn(x).dtype, torch.float16)
        self.compare_with_cpu(fn, x, run_eager=False)

    def test_half_shortcut_value_correctness(self):
        """fp32.half() shortcut — FP32TODL16_OP path, SKIP #2205."""
        x = cached_randn((4, 64), dtype=torch.float32, differentiation="sc02_half")

        def fn(t):
            return t.half()

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_bfloat16_shortcut_from_fp16_value_correctness(self):
        """fp16.bfloat16() uses IDENTITY_OP (same physical storage)."""
        x = cached_randn((4, 64), differentiation="sc03_bf16_from_fp16")

        def fn(t):
            return t.bfloat16()

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_bfloat16_shortcut_from_fp32_value_correctness(self):
        """fp32.bfloat16() uses FP32TODL16_OP, SKIP #2205."""
        x = cached_randn(
            (4, 64), dtype=torch.float32, differentiation="sc04_bf16_from_fp32"
        )

        def fn(t):
            return t.bfloat16()

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_special_values_nan_inf_preserved_through_fp16_fp32_conversion(self):
        """NaN and Inf must survive fp16->fp32 roundtrip."""
        x = torch.tensor(
            [float("nan"), float("inf"), float("-inf"), 1.0],
            dtype=torch.float16,
        )

        def fn(t):
            return t.to(torch.float32).to(torch.float16)

        self.assertEqual(fn(x).dtype, torch.float16)
        self.compare_with_cpu(fn, x, run_eager=False)

    def test_same_dtype_cast_is_noop_in_compiled_graph(self):
        """same-dtype cast (fp16->fp16) is a no-op; regression guard."""
        x = cached_randn((4, 64), differentiation="noop01_fp16")

        def fn(t):
            return t.to(torch.float16)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_fp32_to_bool_compiled(self):
        """compiled fp32→bool conversion and D2H — both work correctly."""
        x = cached_randn((4, 64), dtype=torch.float32, differentiation="sen05_fp32bool")

        def fn(t):
            return t.to(torch.bool)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_wa_exp_add_3d_stick_aligned(self):
        """both-fp16 add via explicit fp32 cast — 3D (2,4,64) aligned."""
        x = cached_randn((2, 4, 64), differentiation="exp3d_x")
        y = cached_randn((2, 4, 64), differentiation="exp3d_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            b_fp32 = b.to(torch.float32)
            z = torch.add(a_fp32, b_fp32)
            return z.to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_exp_sub_3d_stick_aligned(self):
        """both-fp16 sub via explicit fp32 cast — 3D (2,4,64) aligned."""
        x = cached_randn((2, 4, 64), differentiation="expsub3d_x")
        y = cached_randn((2, 4, 64), differentiation="expsub3d_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            b_fp32 = b.to(torch.float32)
            z = torch.sub(a_fp32, b_fp32)
            return z.to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_exp_mul_4d_stick_aligned(self):
        """both-fp16 mul via explicit fp32 cast — 4D (2,2,4,64) aligned."""
        x = cached_randn((2, 2, 4, 64), differentiation="expmul4d_x")
        y = cached_randn((2, 2, 4, 64), differentiation="expmul4d_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            b_fp32 = b.to(torch.float32)
            z = torch.mul(a_fp32, b_fp32)
            return z.to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_exp_add_non_contiguous_2d(self):
        """both-fp16 add via explicit fp32 cast — non-contiguous slice (4,128)→(4,64)."""
        x = cached_randn((4, 128), differentiation="expnc_x")
        y = cached_randn((4, 128), differentiation="expnc_y")

        def fn(a, b):
            a_nc = a[:, :64]
            b_nc = b[:, :64]
            a_fp32 = a_nc.to(torch.float32)
            b_fp32 = b_nc.to(torch.float32)
            return torch.add(a_fp32, b_fp32).to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_explicit_fp16_to_fp32_chained_add_mul_3d(self):
        """chained add→mul with all-fp16 explicit-cast, 3D aligned."""
        x = cached_randn((2, 4, 64), differentiation="expch_x")
        y = cached_randn((2, 4, 64), differentiation="expch_y")
        z = cached_randn((2, 4, 64), differentiation="expch_z")

        def fn(a, b, c):
            a_fp32 = a.to(torch.float32)
            b_fp32 = b.to(torch.float32)
            c_fp32 = c.to(torch.float32)
            out = torch.mul(torch.add(a_fp32, b_fp32), c_fp32)
            return out.to(torch.float16)

        self.compare_with_cpu(fn, x, y, z, run_eager=False)

    def test_explicit_fp16_to_fp32_add_3d_unaligned(self):
        """explicit cast — 3D unaligned (2,4,16)."""
        x = cached_randn((2, 4, 16), differentiation="exp3du_x")
        y = cached_randn((2, 4, 16), differentiation="exp3du_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            b_fp32 = b.to(torch.float32)
            z = torch.add(a_fp32, b_fp32)
            return z.to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_explicit_fp16_to_fp32_add_4d_unaligned(self):
        """explicit cast — 4D unaligned (2,2,4,16)."""
        x = cached_randn((2, 2, 4, 16), differentiation="exp4du_x")
        y = cached_randn((2, 2, 4, 16), differentiation="exp4du_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            b_fp32 = b.to(torch.float32)
            z = torch.add(a_fp32, b_fp32)
            return z.to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)


class TestImplicitPromotion(unittest.TestCase):
    """Bucket C: mixed-dtype tensor ops, reductions with dtype=, scalar promotion."""

    def compare_with_cpu(self, *args, **kwargs):
        return utils_inductor.compare_with_cpu(*args, **kwargs)

    def test_implicit_add_fp16_3d_stick_aligned(self):
        """fp16 + fp16 implicit promotion — 3D (2,4,64) stick-aligned."""
        x = cached_randn((2, 4, 64), differentiation="imp3d_x")
        y = cached_randn((2, 4, 64), differentiation="imp3d_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            z = torch.add(a_fp32, b)
            return z.to(a.dtype)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_working_implicit_add_fp16_to_fp32(self):
        """explicit fp16->fp32 cast still hits #2252 arrangement mismatch."""
        x = cached_randn((4, 64), differentiation="newim01_x")
        y = cached_randn((4, 64), dtype=torch.float32, differentiation="newim01_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            return torch.add(a_fp32, b)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_direct_mixed_dtype_add_arrangement_error(self):
        """direct add of H2D fp32 + on-device fp16 hits arrangement mismatch."""
        x = cached_randn((4, 64), differentiation="newim02_fp16")
        y = cached_randn((4, 64), dtype=torch.float32, differentiation="newim02_fp32")

        def fn(a, b):
            return a + b

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_direct_mixed_dtype_add_4d_stick_aligned(self):
        """direct fp16+fp32 add on 4D (2,2,4,64) without workaround."""
        x = cached_randn((2, 2, 4, 64), differentiation="dir4d_fp16")
        y = cached_randn(
            (2, 2, 4, 64), dtype=torch.float32, differentiation="dir4d_fp32"
        )

        def fn(a, b):
            return torch.add(a, b)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_direct_mixed_dtype_add_5d_stick_aligned(self):
        """direct fp16+fp32 add on 5D (2,2,2,4,64) without workaround."""
        x = cached_randn((2, 2, 2, 4, 64), differentiation="dir5d_fp16")
        y = cached_randn(
            (2, 2, 2, 4, 64), dtype=torch.float32, differentiation="dir5d_fp32"
        )

        def fn(a, b):
            return torch.add(a, b)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_direct_mixed_dtype_add_large_values(self):
        """direct fp16+fp32 add with large values (scale=100)."""
        x = cached_randn((4, 64), differentiation="dirlrg_fp16", scale=100.0)
        y = cached_randn(
            (4, 64), dtype=torch.float32, differentiation="dirlrg_fp32", scale=100.0
        )

        def fn(a, b):
            return torch.add(a, b)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_direct_mixed_dtype_add_small_values(self):
        """direct fp16+fp32 add with small values (scale=1e-3)."""
        x = cached_randn((4, 64), differentiation="dirsml_fp16", scale=1e-3)
        y = cached_randn(
            (4, 64), dtype=torch.float32, differentiation="dirsml_fp32", scale=1e-3
        )

        def fn(a, b):
            return torch.add(a, b)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_add_4d_both_fp16(self):
        """both-fp16 add workaround — 4D (2,2,4,64) aligned."""
        x = cached_randn((2, 2, 4, 64), differentiation="wa4d_x")
        y = cached_randn((2, 2, 4, 64), differentiation="wa4d_y")

        def fn(a, b):
            return torch.add(a.to(torch.float32), b.to(torch.float32)).to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_add_5d_both_fp16(self):
        """both-fp16 add workaround — 5D (2,2,2,4,64) aligned."""
        x = cached_randn((2, 2, 2, 4, 64), differentiation="wa5d_x")
        y = cached_randn((2, 2, 2, 4, 64), differentiation="wa5d_y")

        def fn(a, b):
            return torch.add(a.to(torch.float32), b.to(torch.float32)).to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_add_large_values_both_fp16(self):
        """both-fp16 add workaround — large values (scale=100)."""
        x = cached_randn((4, 64), differentiation="walrg_x", scale=100.0)
        y = cached_randn((4, 64), differentiation="walrg_y", scale=100.0)

        def fn(a, b):
            return torch.add(a.to(torch.float32), b.to(torch.float32)).to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_add_small_values_both_fp16(self):
        """both-fp16 add workaround — small values (scale=1e-3)."""
        x = cached_randn((4, 64), differentiation="wasml_x", scale=1e-3)
        y = cached_randn((4, 64), differentiation="wasml_y", scale=1e-3)

        def fn(a, b):
            return torch.add(a.to(torch.float32), b.to(torch.float32)).to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_implicit_add_fp16_2d_unaligned(self):
        """implicit add workaround — 2D unaligned (4,32)."""
        x = cached_randn((4, 32), differentiation="imp2du_x")
        y = cached_randn((4, 32), differentiation="imp2du_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            z = torch.add(a_fp32, b)
            return z.to(a.dtype)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_implicit_add_fp16_3d_unaligned(self):
        """implicit add workaround — 3D unaligned (2,4,16)."""
        x = cached_randn((2, 4, 16), differentiation="imp3du_x")
        y = cached_randn((2, 4, 16), differentiation="imp3du_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            z = torch.add(a_fp32, b)
            return z.to(a.dtype)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_implicit_add_fp16_4d_unaligned(self):
        """implicit add workaround — 4D unaligned (2,2,4,16)."""
        x = cached_randn((2, 2, 4, 16), differentiation="imp4du_x")
        y = cached_randn((2, 2, 4, 16), differentiation="imp4du_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            z = torch.add(a_fp32, b)
            return z.to(a.dtype)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_sub_fp16_fp32_via_explicit_cast_roundtrip(self):
        """sub with explicit fp16->fp32 cast, then fp32->fp16 readback."""
        x = cached_randn((4, 64), differentiation="spe09_x")
        y = cached_randn((4, 64), dtype=torch.float32, differentiation="spe09_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            return torch.sub(a_fp32, b).to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_mul_fp16_fp32_via_explicit_cast_roundtrip(self):
        """mul with explicit fp16->fp32 cast, then fp32->fp16 readback."""
        x = cached_randn((4, 64), differentiation="spe10_x")
        y = cached_randn((4, 64), dtype=torch.float32, differentiation="spe10_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            return torch.mul(a_fp32, b).to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_div_fp16_by_fp32_via_explicit_cast_workaround(self):
        """div with explicit fp16->fp32 cast, then fp32->fp16 readback."""
        x = cached_randn((4, 64), differentiation="spe12_x")
        y = cached_randn((4, 64), dtype=torch.float32, differentiation="spe12_y")

        def fn(a, b):
            a_fp32 = a.to(torch.float32)
            return torch.div(a_fp32, b).to(torch.float16)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_true_divide_fp16_fp16_stays_fp16(self):
        """true_divide(fp16, fp16) stays fp16 — PyTorch promotes integers to float, not float→float."""
        x = cached_randn((4, 64), differentiation="tp01_x")
        y = cached_randn((4, 64), differentiation="tp01_y")

        def fn(a, b):
            return torch.true_divide(a, b)

        self.assertEqual(fn(x, y).dtype, torch.float16)
        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_direct_sub_fp32_tensor_fp16_tensor(self):
        """fp32_tensor - fp16_tensor (reversed operand order)."""
        x = cached_randn((4, 64), dtype=torch.float32, differentiation="tp02_fp32")
        y = cached_randn((4, 64), differentiation="tp02_fp16")

        def fn(a, b):
            return torch.sub(a, b)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_stack_fp16_fp32_implicit_promotion(self):
        """stack([fp16, fp32]) implicit promotion."""
        x = cached_randn((4, 64), differentiation="tp04_fp16")
        y = cached_randn((4, 64), dtype=torch.float32, differentiation="tp04_fp32")

        def fn(a, b):
            return torch.stack([a.to(torch.float32), b])

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_cat_fp16_fp32_implicit_promotion(self):
        """cat([fp16, fp32]) implicit promotion."""
        x = cached_randn((4, 64), differentiation="spe06_fp16")
        y = cached_randn((4, 64), dtype=torch.float32, differentiation="spe06_fp32")

        def fn(a, b):
            return torch.cat([a.to(torch.float32), b], dim=0)

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_div_both_fp16(self):
        """div workaround with compatible DL16_TO_FP32 inputs."""
        x = cached_randn((4, 64), differentiation="wadiv_x")
        # Keep divisors away from zero so FP16 rounding is not artificially amplified.
        y = cached_randn((4, 64), differentiation="wadiv_y", abs=True) + 1.0

        def fn(a, b):
            return torch.div(a.to(torch.float32), b.to(torch.float32)).to(torch.float16)

        self.compare_with_cpu(fn, x, y, atol=1e-2, rtol=1e-2, run_eager=False)

    def test_wa_stack_both_fp16(self):
        """both-fp16 stack workaround."""
        x = cached_randn((4, 64), differentiation="wastack_x")
        y = cached_randn((4, 64), differentiation="wastack_y")

        def fn(a, b):
            return torch.stack([a.to(torch.float32), b.to(torch.float32)]).to(
                torch.float16
            )

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_wa_cat_both_fp16(self):
        """both-fp16 cat workaround, dim=0."""
        x = cached_randn((4, 64), differentiation="wacat_x")
        y = cached_randn((4, 64), differentiation="wacat_y")

        def fn(a, b):
            return torch.cat([a.to(torch.float32), b.to(torch.float32)], dim=0).to(
                torch.float16
            )

        self.compare_with_cpu(fn, x, y, run_eager=False)

    def test_sum_fp16_with_dtype_fp32(self):
        """torch.sum(fp16, dtype=fp32) — implicit cast fused into reduction."""
        x = cached_randn((4, 64), differentiation="spe03_sum")

        def fn(t):
            return torch.sum(t, dtype=torch.float32)

        self.compare_with_cpu(fn, x, run_eager=False)

    # bool and integer inputs sum in fp32 (_lower_sum_impl), so dtype=float32 skips the
    # cast back. Aligned shapes and sums far below 2**24, so the result is an exact
    # count: compare with no tolerance. (Unaligned bools are in test_inductor_ops.py.)
    def test_sum_bool_with_dtype_fp32(self):
        """torch.sum(bool, dtype=fp32) — exact count."""
        x = (
            utils_inductor.cached_randint(
                (67, 256), differentiation="spe05_bool", high=2, dtype=torch.int32
            )
            > 0
        )

        def fn(t):
            return torch.sum(t, dtype=torch.float32)

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    def test_sum_bool_dim_with_dtype_fp32(self):
        """torch.sum(bool, dim=1, dtype=fp32) — exact per-row count."""
        x = (
            utils_inductor.cached_randint(
                (67, 256), differentiation="spe05_bool_dim", high=2, dtype=torch.int32
            )
            > 0
        )

        def fn(t):
            return torch.sum(t, dim=1, dtype=torch.float32)

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    def test_sum_int32_with_dtype_fp32(self):
        """torch.sum(int32, dtype=fp32) — exact below 2**24."""
        x = utils_inductor.cached_randint(
            (67, 256), differentiation="spe05_i32", dtype=torch.int32
        )

        def fn(t):
            return torch.sum(t, dtype=torch.float32)

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    def test_sum_int64_with_dtype_fp32(self):
        """torch.sum(int64, dtype=fp32) — exact below 2**24."""
        x = utils_inductor.cached_randint(
            (67, 256), differentiation="spe05_i64", dtype=torch.int64
        )

        def fn(t):
            return torch.sum(t, dtype=torch.float32)

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    # TODO(#6683): becomes a positive test when integer sums are exact above 2**24.
    # Integer sums accumulate in fp32 (_lower_sum_impl), so 2**24 + 1 rounds to
    # 2**24 + 2 (CPU 16777217, device 16777218). 64 elements keep the input
    # aligned, so the #4014 guard is not involved.
    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "int32 sum accumulates in fp32, so a sum above 2**24 that fp32 cannot "
            "represent is rounded: [2**24, 1, 0...] gives 16777218, not 16777217 "
            "(#6683)"
        ),
    )
    def test_sum_int32_above_2p24_exact(self):
        """torch.sum(int32) with a sum above 2**24 must match CPU exactly."""
        x = torch.zeros(64, dtype=torch.int32)
        x[0] = 2**24
        x[1] = 1

        def fn(t):
            return torch.sum(t)

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    # The fp32 -> fp16 cast gives an FP32_TO_DL16 input, so this covers the other
    # staggered arrangement than the DL16_TO_FP32 bool sums in test_inductor_ops.py.
    # Integer-valued and below 1024, so the sum is exact.
    def test_sum_unaligned_fp32_to_fp16_1d(self):
        """sum of an unaligned fp32 -> fp16 cast, (100,): FP32_TO_DL16."""
        x = utils_inductor.cached_randint(
            (100,), differentiation="fp32dl16_1d", low=1, high=5, dtype=torch.float32
        )

        def fn(t):
            return torch.sum(t.to(torch.float16))

        self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    # (4, 100) has two reduction variables, one of them along the stick.
    def test_sum_unaligned_fp32_to_fp16_2d(self):
        """sum of an unaligned fp32 -> fp16 cast, (4, 100): two reduction vars."""
        x = utils_inductor.cached_randint(
            (4, 100), differentiation="fp32dl16_2d", low=1, high=5, dtype=torch.float32
        )

        def fn(t):
            return torch.sum(t.to(torch.float16))

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_sum_unaligned_fp32_to_fp16_tail_run_sizes(self):
        """sum of fp32 -> fp16 casts with tail-run sizes (60, 63, 68): FP32_TO_DL16."""
        for n in (60, 63, 68):
            x = utils_inductor.cached_randint(
                (n,),
                differentiation=f"fp32dl16_1d_{n}",
                low=1,
                high=5,
                dtype=torch.float32,
            )

            def fn(t):
                return torch.sum(t.to(torch.float16))

            self.compare_with_cpu(fn, x, atol=0, rtol=0, run_eager=False)

    def test_sum_bf16_dtype_fp32(self):
        """torch.sum(bf16, dtype=fp32) — same issue as fp16 variant."""
        x = cached_randn((4, 64), dtype=torch.bfloat16, differentiation="spe03bf16_sum")

        def fn(t):
            return torch.sum(t, dtype=torch.float32)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_wa_sum_fp16_explicit_fp32(self):
        """explicit fp32 cast before sum — workaround for #2849."""
        x = cached_randn((4, 64), differentiation="spe03wa_sum")

        def fn(t):
            return torch.sum(t.to(torch.float32))

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_wa_sum_bf16_explicit_fp32(self):
        """bf16 sum workaround — explicit fp32 cast before summing."""
        x = cached_randn(
            (4, 64), dtype=torch.bfloat16, differentiation="wa_spe03bf16_sum"
        )

        def fn(t):
            return torch.sum(t.to(torch.float32))

        self.compare_with_cpu(fn, x, run_eager=False)

    @pytest.mark.skip(
        reason=(
            "SKIP #2205 — mean(fp16, dtype=fp32) decomposes as "
            "to_dtype(fp16→fp32)→sum(fp32)→divide_by_N; fp32 result has "
            "DL16_TO_FP32 arrangement; D2H reads wrong bytes; "
            "https://github.com/torch-spyre/torch-spyre/issues/2205"
        )
    )
    def test_mean_fp16_with_dtype_fp32(self):
        """SKIP #2205 — mean(fp16, dtype=fp32) D2H arrangement mismatch."""
        x = cached_randn((4, 64), differentiation="spe04_mean")

        def fn(t):
            return torch.mean(t, dtype=torch.float32)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_implicit_tensor_add_non_contiguous_fp16_fp32(self):
        """non-contiguous fp16 + fp32: the transposed fp32 operand has a stick dim
        (4) narrower than a whole stick pair."""
        x = cached_randn((64, 4), differentiation="ncim02_fp16")
        y = cached_randn((64, 4), dtype=torch.float32, differentiation="ncim02_fp32")

        def fn(a, b):
            a_fp32 = a.t().to(torch.float32)
            return torch.add(a_fp32, b.t())

        self.compare_with_cpu(fn, x, y, run_eager=False)

    @pytest.mark.skip(
        reason=(
            "SKIP #2845 — fp16 + 0-dim fp32 tensor triggers IndexError in codegen; "
            "https://github.com/torch-spyre/torch-spyre/issues/2845"
        )
    )
    def test_fp16_plus_0dim_fp32_tensor_implicit_promotion(self):
        """fp16 tensor + 0-dim fp32 tensor implicit promotion."""
        x = cached_randn((4, 64), differentiation="nc_im03_x")

        def fn(a):
            scalar_fp32 = torch.tensor(1.0, dtype=torch.float32, device=a.device)
            return a + scalar_fp32

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_fp16_with_0dim_fp32_tensor_keeps_fp16(self):
        """fp16 tensor (op) 0-dim fp32 tensor gives eager's dtype and values (#6061).

        Torch keeps the result fp16 because a 0-dim tensor does not promote a
        dimensioned one of the same category. The lowerings used to broadcast
        first and return fp32, which was also read back permuted (#4393).
        ``compare_with_cpu`` does not check dtype, so it is checked here.
        """
        ops = {
            "add": torch.add,
            "sub": torch.sub,
            "mul": torch.mul,
            "div": torch.div,
            "floor_divide": torch.floor_divide,
            "maximum": torch.maximum,
            "minimum": torch.minimum,
            "eq": torch.eq,
            "ne": torch.ne,
            "lt": torch.lt,
            "le": torch.le,
            "gt": torch.gt,
            "ge": torch.ge,
        }
        # Whole numbers >= 1: exact in fp16 and never zero, so division is safe
        # in either operand order and comparisons have no rounding edge cases.
        x = (torch.ceil(cached_randn((4, 64), abs=True, scale=10.0)) + 1).to(
            torch.float16
        )
        s = torch.tensor(3.0, dtype=torch.float32)
        for name, op in ops.items():
            for order in ("tensor_first", "scalar_first"):

                def fn(a, b, op=op, order=order):
                    return op(a, b) if order == "tensor_first" else op(b, a)

                expected = fn(x, s)
                for mode in ("compiled", "eager"):
                    with self.subTest(op=name, order=order, mode=mode):
                        run = torch.compile(fn) if mode == "compiled" else fn
                        got = run(x.to("spyre"), s.to("spyre")).cpu()
                        self.assertEqual(got.dtype, expected.dtype)
                        # Device fp16 division can be 1 ulp off; every other op is
                        # exact. A permuted readback would be off by whole numbers.
                        tol = 1e-2 if name == "div" else 0
                        torch.testing.assert_close(got, expected, atol=tol, rtol=tol)


class TestDataTransfer(unittest.TestCase):
    """Bucket D (compiled): roundtrip and H2D dtype conversion via Inductor."""

    def compare_with_cpu(self, *args, **kwargs):
        return utils_inductor.compare_with_cpu(*args, **kwargs)

    def test_bf16_compiled_round_trip(self):
        """bf16->fp32->bf16 compiled roundtrip."""
        x = cached_randn((4, 64), dtype=torch.bfloat16, differentiation="sen04_bf16rt")

        def fn(t):
            return t.to(torch.float32).to(torch.bfloat16)

        self.assertEqual(fn(x).dtype, torch.bfloat16)
        self.compare_with_cpu(fn, x, run_eager=False)

    def test_roundtrip_cpu_fp32_spyre_fp16_cpu(self):
        """CPU fp32 -> Spyre fp16 compute -> CPU fp32."""
        x = cached_randn((4, 64), dtype=torch.float32, differentiation="ddt05_fp32")

        def fn(t):
            return t.to(torch.float16).to(torch.float32)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_roundtrip_cpu_fp16_spyre_fp32_cpu(self):
        """CPU fp16 -> Spyre fp32 compute -> CPU fp16."""
        x = cached_randn((4, 64), differentiation="ddt06_fp16")

        def fn(t):
            return t.to(torch.float32).to(torch.float16)

        self.compare_with_cpu(fn, x, run_eager=False)

    def test_roundtrip_cpu_bf16_spyre_fp32_cpu(self):
        """CPU bf16 -> Spyre fp32 compute -> CPU bf16."""
        x = cached_randn((4, 64), dtype=torch.bfloat16, differentiation="ddt07_bf16")

        def fn(t):
            return t.to(torch.float32).to(torch.bfloat16)

        self.assertEqual(fn(x).dtype, torch.bfloat16)
        self.compare_with_cpu(fn, x, run_eager=False)

    def test_h2d_with_simultaneous_dtype_conversion(self):
        """tensor.to('spyre', dtype=fp16) in a single call."""
        x_cpu = torch.randn((4, 64), dtype=torch.float32)
        x_spyre = x_cpu.to("spyre", dtype=torch.float16)
        assert x_spyre.device.type == "spyre"
        assert x_spyre.dtype == torch.float16
        expected = x_cpu.to(torch.float16)
        assert torch.allclose(x_spyre.cpu(), expected, atol=1e-2, rtol=1e-2)

    def test_compiled_copy_inplace_fp16(self):
        """compiled same-dtype fp16 copy_() — smoke test."""
        src = cached_randn((4, 64), differentiation="cop01_src")

        def fn(t):
            dst = torch.empty_like(t)
            dst.copy_(t)
            return dst

        self.compare_with_cpu(fn, src, run_eager=False)

    def test_compiled_copy_fp16_workaround(self):
        """.to(t.dtype) identity cast avoids the sdsc_fused_copy backend crash."""
        src = cached_randn((4, 64), differentiation="cop01wa_src")

        def fn(t):
            return t.to(t.dtype)

        self.compare_with_cpu(fn, src, run_eager=False)

    def test_compiled_d2h_fp32_to_fp16(self):
        """compiled D2H fp32 → fp16 in one .to('cpu', dtype=fp16) call."""
        x_cpu = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32
        )
        x_spyre = x_cpu.to("spyre")

        def fn(t):
            return t.to("cpu", dtype=torch.float16)

        compiled = torch.compile(fn, backend="inductor")
        result = compiled(x_spyre)
        expected = x_cpu.to(torch.float16)
        self.assertEqual(result.device.type, "cpu")
        self.assertEqual(result.dtype, torch.float16)
        self.assertTrue(
            torch.allclose(result, expected, atol=1e-2, rtol=1e-2),
            msg=f"D2H fp32→fp16 value mismatch: got {result}, expected {expected}",
        )

    def test_compiled_copy_cross_dtype_fp32_to_fp16(self):
        """Compiled copy_() from fp32 into fp16 Spyre tensor."""
        src_fp32 = cached_randn(
            (4, 64), dtype=torch.float32, differentiation="cop02_src"
        )
        dst_fp16 = torch.zeros(4, 64, dtype=torch.float16)

        def fn(d, s):
            d.copy_(s)
            return d

        self.compare_with_cpu(fn, dst_fp16, src_fp32, run_eager=False)

    def test_cross_device_copy_with_dtype_coercion_value_check(self):
        """copy_() from fp32 CPU into fp16 Spyre tensor with value check."""
        src_cpu = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
        dst_spyre = torch.empty(1, 4, dtype=torch.float16, device="spyre")
        dst_spyre.copy_(src_cpu)
        expected = src_cpu.to(torch.float16)
        self.assertTrue(
            torch.allclose(dst_spyre.cpu(), expected, atol=1e-2, rtol=1e-2),
            msg=f"copy_ value mismatch: got {dst_spyre.cpu()}, expected {expected}",
        )

    def test_float_half_methods_on_spyre_tensor(self):
        """.float() and .half() shortcut methods on Spyre tensors."""
        x_cpu = torch.randn(4, 64, dtype=torch.float16)
        x_spyre = x_cpu.to("spyre")
        x_float = x_spyre.float()
        self.assertEqual(x_float.dtype, torch.float32)
        x_back = x_float.half()
        self.assertEqual(x_back.dtype, torch.float16)
        self.assertTrue(
            torch.allclose(x_back.cpu(), x_cpu, atol=1e-2, rtol=1e-2),
            msg="float/half roundtrip values mismatch",
        )

    def test_h2d_fp32_to_bool_dtype_conversion(self):
        """fp32→bool H2D: PyTorch converts on CPU then transfers; no RuntimeError."""
        fp32_cpu = torch.tensor([[1.5, 0.0], [-0.3, 0.0]], dtype=torch.float32)
        result = fp32_cpu.to("spyre", dtype=torch.bool)
        self.assertEqual(result.device.type, "spyre")
        self.assertEqual(result.dtype, torch.bool)
        expected = fp32_cpu.to(torch.bool)
        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_int64_in_range_value_preserved(self):
        """int64 value 42 round-trips correctly after silent downcast to int32."""
        import torch_spyre  # noqa: F401

        t = torch.tensor([42], dtype=torch.int64)
        spyre_t = t.to("spyre")
        cpu_t = spyre_t.cpu()
        self.assertEqual(cpu_t.dtype, torch.int64)
        self.assertEqual(cpu_t[0].item(), 42)

    def test_int64_out_of_range_truncates_no_exception(self):
        """int64 value 2^40 silently truncates to int32 range without crash."""
        import torch_spyre  # noqa: F401

        large_val = 2**40
        t = torch.tensor([large_val], dtype=torch.int64)
        spyre_t = t.to("spyre")
        cpu_t = spyre_t.cpu()
        self.assertEqual(cpu_t.dtype, torch.int64)
        # 2^40 = 256 * 2^32: lower 32 bits are 0, so int64→int32 downcast yields 0.
        self.assertEqual(cpu_t[0].item(), 0, msg="2^40 truncated to int32 must be 0")

    def test_int64_warning_fires_once_per_session(self):
        """int64 downcast warning fires when downcast_warning is enabled.

        Uses set_warn_always_context(True) to ensure the warning fires even if the
        TORCH_WARN_ONCE flag was already set by an earlier test in the same process.
        """
        import torch_spyre  # noqa: F401

        torch.spyre.set_downcast_warning(True)
        t = torch.randint(-32768, 32767, (4, 4), dtype=torch.int64)
        with set_warn_always_context(True):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                t.to(device="spyre")
        int64_warnings = [w for w in rec if "int64" in str(w.message)]
        self.assertGreaterEqual(
            len(int64_warnings),
            1,
            msg=f"Expected at least 1 int64 warning, got {len(int64_warnings)}",
        )


class TestUnsupportedGates(unittest.TestCase):
    """Compiled and eager rejection-gate tests for unsupported dtype paths."""

    def test_h2d_copy_fp64_raises_error(self):
        """fp64 H2D transfer raises RuntimeError (fp64 unsupported on Spyre)."""
        x = torch.randn(2, 2, dtype=torch.float64)
        with self.assertRaises(RuntimeError):
            x.to("spyre")

    def test_kernel_to_dtype_without_src_dtype_raises_unsupported(self):
        """A kernel cast without src_dtype is rejected with Unsupported (#5783).

        OpsHandler.to_dtype declares src_dtype optional, and some upstream
        Inductor lowerings omit it. Spyre picks the hardware op from the
        (src_dtype, dtype) pair, so it must reject the cast with a clear
        message instead of failing with TypeError.
        """
        from torch_spyre._inductor.errors import Unsupported
        from torch_spyre._inductor.spyre_kernel import SpyreOpFuncs

        for kwargs in ({}, {"use_compute_types": False}, {"src_dtype": None}):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(Unsupported, "without a source dtype"):
                    SpyreOpFuncs.to_dtype(object(), torch.float16, **kwargs)

    def test_compiled_conversion_of_multi_output_op_does_not_crash(self):
        """A dtype conversion of a multi-output op's result compiles (#5831).

        argsort lowers through aten.sort, whose FX node carries a (values,
        indices) tuple as meta["val"]. split_multi_ops called .to() on it and
        crashed with "'tuple' object has no attribute 'to'". The graph now
        compiles and the result is compared with the CPU.

        The input is unique along the sorted dim and its values are well apart,
        so neither a tie nor two nearly equal fp16 values can reorder the
        indices.

        Caches are off: a cached graph would skip split_multi_ops and hide the
        bug.
        """
        x = utils_inductor.unique_randn_along_dim((64, 64), dim=1)

        def fn(a):
            return torch.argsort(a, dim=1).to(torch.float16)

        with torch._inductor.config.patch(force_disable_caches=True):
            out = torch.compile(fn, dynamic=False)(x.to("spyre")).cpu()
        torch.testing.assert_close(out, fn(x))


class TestModelIntegration(unittest.TestCase):
    """Compiled model integration tests: dtype behavior through realistic compute patterns."""

    def compare_with_cpu(self, *args, **kwargs):
        return utils_inductor.compare_with_cpu(*args, **kwargs)

    def test_compiled_linear_fp16(self):
        """compiled fp16 matmul — linear-layer forward pass equivalent."""
        w = cached_randn((32, 64), differentiation="mi01_w")
        x = cached_randn((4, 64), differentiation="mi01_x")

        def forward(inp, weight):
            return torch.mm(inp, weight.t())

        self.compare_with_cpu(forward, x, w, run_eager=False)


if __name__ == "__main__":
    unittest.main()
