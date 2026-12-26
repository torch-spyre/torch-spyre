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

"""Bitwise ops and shifts on the bits of float32 data, through int32 views, and
float32 ops on int32 data, through float32 views.

float32 is IEEE on the device too, so bitwise results match the CPU bit for bit;
float32 arithmetic and conversions to float16 round as the device does.
"""

import pytest
import torch

from utils_inductor import expects_raise

DEVICE = "spyre"
I16, I32 = torch.int16, torch.int32
F16, F32 = torch.float16, torch.float32
SHAPE = (64, 256)


def _compile(fn):
    torch._dynamo.reset()
    return torch.compile(fn, dynamic=False)


def _run(fn, *args):
    out = _compile(fn)(*[a.to(DEVICE) for a in args])
    return tuple(o.cpu() for o in out) if isinstance(out, tuple) else out.cpu()


def _fp32(seed):
    return torch.randn(SHAPE, generator=torch.Generator().manual_seed(seed))


class TestBitwiseOnFloat32Bits:
    """fp32 data seen as int32, against the CPU."""

    @pytest.mark.parametrize(
        "name, fn, nargs",
        [
            ("and", lambda a, b: a.view(I32) & b.view(I32), 2),
            ("or", lambda a, b: a.view(I32) | b.view(I32), 2),
            ("xor", lambda a, b: a.view(I32) ^ b.view(I32), 2),
            ("not", lambda a: ~a.view(I32), 1),
            ("abs_mask", lambda a: a.view(I32) & 0x7FFFFFFF, 1),
            ("mask_then_add", lambda a: (a.view(I32) & 0x7FFFFFFF) + 1, 1),
            ("two_views_masked", lambda a, b: (a.view(I32) ^ b.view(I32)) & 0xFFFF, 2),
            ("sign_and_exponent", lambda a: a.view(I32) >> 23, 1),
            ("mantissa", lambda a: (a.view(I32) << 9) >> 9, 1),
        ],
    )
    def test_matches_cpu(self, name, fn, nargs):
        args = [_fp32(s) for s in range(nargs)]
        assert torch.equal(_run(fn, *args), fn(*args))

    def test_view_feeds_an_int32_add(self):
        # A same-width view in a buffer split_multi_ops splits: the view and a constant.
        x = _fp32(5)
        assert torch.equal(_run(lambda a: a.view(I32) + 1, x), x.view(I32) + 1)


class TestFloat32ViewsOfInt32Bits:
    """Ops reading int32 data through a float32 view, against the CPU."""

    @pytest.mark.parametrize(
        "fn",
        [
            lambda a, x: a.view(F32).to(F16),
            lambda a, x: (a & 0x7FFFFFFF).view(F32).to(F16),
            lambda a, x: ((a & 0x7FFFFFFF).view(F32) * 2.0).to(F16),
            lambda a, x: (a & 0x7FFFFFFF).view(F32).to(I32),
            lambda a, x: a.view(F32) > x,
            lambda a, x: a.view(F32) > 0.5,
            lambda a, x: torch.where(x > 0, (a & 0x7FFFFFFF).view(F32), x),
            lambda a, x: (a & 0x7FFFFFFF).view(F32) + x,
        ],
        ids=[
            "to_float16",
            "masked_to_float16",
            "mul_to_float16",
            "to_int32",
            "gt_tensor",
            "gt_scalar",
            "where",
            "add",
        ],
    )
    def test_matches_cpu(self, fn):
        x = _fp32(7)
        a = _fp32(8).view(I32)
        got, ref = _run(fn, a, x), fn(a, x)
        if ref.dtype == F16:
            # One DLFloat16 rounding of a float32 value.
            torch.testing.assert_close(got, ref, atol=5e-3, rtol=5e-3)
        else:
            # float32 add may differ from the CPU by one ULP.
            torch.testing.assert_close(got, ref, atol=0, rtol=2**-23)


class TestSixteenBitLanesRaise:
    """Bitwise ops and shifts on 16-bit lanes, not supported yet."""

    # TODO: 16-bit lanes need the backend compiler's SENINT16 restickify and
    # identity; when they land these must match the device's own bits.
    @expects_raise
    @pytest.mark.parametrize(
        "fn, match",
        [
            (lambda a, b: a.view(I16) ^ b.view(I16), "bitwise_xor on operands"),
            (lambda a, b: a.view(I16) << 3, "bitwise_left_shift on torch.int16"),
        ],
        ids=["xor_of_fp16_bits", "lshift_of_fp16_bits"],
    )
    def test_raises(self, fn, match):
        a = torch.ones(SHAPE, dtype=torch.float16)
        with pytest.raises(Exception, match=match):
            _compile(fn)(a.to(DEVICE), a.to(DEVICE))


class TestFloat32HeldIndexRaises:
    """Bitwise ops on an int32 index that the device holds as fp32."""

    # TODO: when a caller needs these, convert the index to int32 on the device
    # (exact below 2**24) and compare against the CPU instead.
    @expects_raise
    @pytest.mark.parametrize(
        "fn",
        [
            lambda i, j: i & 1,
            lambda i, j: i >> 1,
            lambda i, j: i ^ j,
        ],
        ids=["and_scalar", "rshift", "xor_of_two_indices"],
    )
    def test_raises(self, fn):
        # Distinct integer keys, so each topk value is an exact index.
        keys = torch.randperm(4096, generator=torch.Generator().manual_seed(0))
        keys = keys[: 4 * 256].reshape(4, 256).to(torch.float32)

        def f(a, b):
            top = torch.ops.spyre.topkvalue
            return fn(top(a, 64, -1, True), top(b, 64, -1, True))

        with pytest.raises(Exception, match="fp32-held int32 index"):
            _compile(f)(keys.to(DEVICE), keys.flip(-1).to(DEVICE))


class TestUnsoundViewsRaise:
    """Views between dtypes the device does not hold at PyTorch's element size,
    and of bfloat16."""

    @expects_raise
    @pytest.mark.parametrize(
        "fn, x",
        [
            (lambda t: t.view(I32) + 1, torch.arange(1024, dtype=torch.int64)),
            (lambda t: t.view(torch.int64) + 1, torch.arange(1024, dtype=I32)),
            (lambda t: t.view(torch.int8), torch.ones(1024, dtype=torch.bool)),
            (lambda t: t.view(I16) & 1, torch.ones(1024, dtype=torch.bfloat16)),
        ],
        ids=["int64_as_int32", "int32_as_int64", "bool_as_int8", "bfloat16_as_int16"],
    )
    def test_raises(self, fn, x):
        with pytest.raises(
            Exception, match="same-width view is supported only between"
        ):
            _compile(fn)(x.to(DEVICE))
