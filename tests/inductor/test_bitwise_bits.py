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

"""Bitwise ops and shifts on int16 tensors and on the bits of float32 and float16 data.

float32 is IEEE on the device too, so its results match the CPU bit for bit, as do
int16 tensors. float16 is held as DLFloat16, whose bits differ from IEEE fp16: those
results are checked against the device's own bits of the input, read through the
same views.
"""

import pytest
import torch

from utils_inductor import expects_raise

DEVICE = "spyre"
I16, I32 = torch.int16, torch.int32
SHAPE = (64, 256)


def _compile(fn):
    torch._dynamo.reset()
    return torch.compile(fn, dynamic=False)


def _run(fn, *args):
    out = _compile(fn)(*[a.to(DEVICE) for a in args])
    return tuple(o.cpu() for o in out) if isinstance(out, tuple) else out.cpu()


def _fp32(seed):
    return torch.randn(SHAPE, generator=torch.Generator().manual_seed(seed))


def _fp16(seed):
    # Halves of small integers: exact in DLFloat16, both signs.
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(-1024, 1024, SHAPE, generator=g) / 2).to(torch.float16)


def _int32(seed):
    g = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2**32, SHAPE, generator=g)
    return torch.where(bits >= 2**31, bits - 2**32, bits).to(I32)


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


class TestBitwiseOnFloat16Bits:
    """fp16 data seen as int16, against the device's own (DLFloat16) bits."""

    @staticmethod
    def _lanes(t16):
        return t16.view(I32)

    def _device_bits(self, *xs):
        z = torch.zeros(SHAPE[0], SHAPE[1] // 2, dtype=I32)
        return _run(
            lambda *a: tuple(self._lanes(t.view(I16)) + a[-1] for t in a[:-1]), *xs, z
        )

    @pytest.mark.parametrize(
        "name, dev_op, host_op, nargs",
        [
            ("and", lambda a, b: a & b, lambda p, q: p & q, 2),
            ("or", lambda a, b: a | b, lambda p, q: p | q, 2),
            ("xor", lambda a, b: a ^ b, lambda p, q: p ^ q, 2),
            ("not", lambda a: ~a, lambda p: ~p, 1),
            ("mask", lambda a: a & 0x7FFF, lambda p: p & 0x7FFF7FFF, 1),
            ("lshift", lambda a: a << 6, lambda p: (p.view(I16) << 6).view(I32), 1),
            ("rshift", lambda a: a >> 9, lambda p: (p.view(I16) >> 9).view(I32), 1),
        ],
    )
    def test_matches_device_bits(self, name, dev_op, host_op, nargs):
        xs = [_fp16(s) for s in range(nargs)]
        bits = self._device_bits(*xs)
        z = torch.zeros(SHAPE[0], SHAPE[1] // 2, dtype=I32)
        got = _run(
            lambda *a: self._lanes(dev_op(*(t.view(I16) for t in a[:-1]))) + a[-1],
            *xs,
            z,
        )
        assert torch.equal(got, host_op(*bits))

    def test_bool_mask(self):
        # A bool is held as fp16 on the device; it reaches the op as int16.
        x, m = _fp16(0), _fp16(1) > 0
        (bits,) = self._device_bits(x)
        z = torch.zeros(SHAPE[0], SHAPE[1] // 2, dtype=I32)
        got = _run(lambda a, b, c: self._lanes(b & a.view(I16)) + c, x, m, z)
        assert torch.equal(got, self._lanes(m.to(I16) & bits.view(I16)))


class TestBitwiseOnInt16Words:
    """int32 lanes seen as pairs of int16 words, against the CPU."""

    def test_xor_of_int32_lanes_as_int16(self):
        a, b = _int32(7), _int32(8)
        z = torch.zeros_like(a)
        fn = lambda x, y, zz: (x.view(I16) ^ y.view(I16)).view(I32) + zz  # noqa: E731
        assert torch.equal(_run(fn, a, b, z), fn(a, b, z))

    # 16 and 20 are outside the 16-bit lane: torch gives 0 for `<<` and the sign
    # fill for `>>`.
    @pytest.mark.parametrize("amount", [0, 1, 7, 15, 16])
    def test_lshift(self, amount):
        x = _int32(9)
        z = torch.zeros_like(x)
        fn = lambda t, zz: (t.view(I16) << amount).view(I32) + zz  # noqa: E731
        assert torch.equal(_run(fn, x, z), fn(x, z))

    @pytest.mark.parametrize("amount", [1, 8, 15, 20])
    def test_rshift(self, amount):
        x = _int32(10)
        z = torch.zeros_like(x)
        fn = lambda t, zz: (t.view(I16) >> amount).view(I32) + zz  # noqa: E731
        assert torch.equal(_run(fn, x, z), fn(x, z))


def _int16(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-(2**15), 2**15, SHAPE, generator=g, dtype=I16)


class TestInt16Tensors:
    """int16 tensors copied to and from the device, against the CPU."""

    def test_round_trip_keeps_every_value(self):
        x = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(I16).reshape(256, 256)
        assert torch.equal(x.to(DEVICE).cpu(), x)

    @pytest.mark.parametrize(
        "name, fn, nargs",
        [
            ("and", lambda a, b: a & b, 2),
            ("or", lambda a, b: a | b, 2),
            ("xor", lambda a, b: a ^ b, 2),
            ("not", lambda a: ~a, 1),
            ("mask", lambda a: a & 0x7FFF, 1),
            ("lshift", lambda a: a << 5, 1),
            ("rshift", lambda a: a >> 11, 1),
        ],
    )
    def test_matches_cpu(self, name, fn, nargs):
        xs = [_int16(20 + s) for s in range(nargs)]
        assert torch.equal(_run(fn, *xs), fn(*xs))

    @pytest.mark.parametrize("value", [5, -1, -(2**15)])
    def test_full(self, value):
        def fn(x):
            return torch.full(SHAPE, value, dtype=I16, device=x.device)

        got = _run(fn, torch.zeros(SHAPE, dtype=I16))
        assert torch.equal(got, torch.full(SHAPE, value, dtype=I16))

    def test_full_eager(self):
        got = torch.full(SHAPE, -2, dtype=I16, device=DEVICE).cpu()
        assert torch.equal(got, torch.full(SHAPE, -2, dtype=I16))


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
