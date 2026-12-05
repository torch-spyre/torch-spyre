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

"""Device RNG (torch_spyre.ops._threefry): its ops and the uniforms, bit for bit.

Every check compares against plain integer arithmetic on the host. The uniforms
are compared with a model that runs Threefry-4x16 per cipher instance, without
the int32-lane packing the device code uses.
"""

import pytest
import torch

from torch_spyre.ops import _threefry as tf
from utils_inductor import expects_raise

DEVICE = "spyre"
M16 = 0xFFFF
SEED = 0x0123456789ABCDEF


def _compile(fn):
    torch._dynamo.reset()
    return torch.compile(fn, dynamic=False)


def _random_lanes(rows, seed):
    g = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2**32, (rows, tf.LANES_PER_STICK), generator=g)
    return torch.where(bits >= 2**31, bits - 2**32, bits).to(torch.int32)


def _halves(lanes):
    u = lanes.to(torch.int64) & 0xFFFFFFFF
    return u & M16, u >> 16


def _join(lo, hi):
    u = (lo & M16) | ((hi & M16) << 16)
    return torch.where(u >= 2**31, u - 2**32, u).to(torch.int32)


def _rotl(v, r):
    return ((v << r) | (v >> (16 - r))) & M16


def _uniform24(s):
    return ((s + 1).double() * 2.0**-24).float()


def _model_uniforms(n, seed, offset):
    """Threefry-4x16-8 per instance, then the five uniforms of each lane."""
    lanes = tf.lanes_for(n)
    j = torch.arange(2 * lanes, dtype=torch.int64)
    k, p = j // 2, j % 2
    (c2_lo, c2_hi), (c3_lo, c3_hi) = tf.counter_offset_words(offset)
    x = [
        torch.where(p == 0, k & M16, k >> 16),
        torch.where(p == 0, k >> 16, k & M16),
        torch.where(p == 0, torch.tensor(c2_lo), torch.tensor(c2_hi)),
        torch.where(p == 0, torch.tensor(c3_lo), torch.tensor(c3_hi)),
    ]
    ks = tf.key_schedule(seed)
    x = [(x[w] + ks[w]) & M16 for w in range(4)]
    for d in range(tf.ROUNDS):
        r0, r1 = tf._ROT16[d % 8]
        a, b = (1, 3) if d % 2 == 0 else (3, 1)
        x[0] = (x[0] + x[a]) & M16
        x[2] = (x[2] + x[b]) & M16
        x[a] = _rotl(x[a], r0) ^ x[0]
        x[b] = _rotl(x[b], r1) ^ x[2]
        if (d + 1) % 4 == 0:
            s = (d + 1) // 4
            for w in range(4):
                x[w] = (x[w] + ks[(s + w) % 5] + (s if w == 3 else 0)) & M16
    lane = [y[0::2] | (y[1::2] << 16) for y in x]
    u = [_uniform24(v & 0xFFFFFF) for v in lane]
    u.append(
        _uniform24(((lane[0] >> 24) << 16) | ((lane[1] >> 24) << 8) | (lane[2] >> 24))
    )
    return torch.cat(u)[:n]


class TestThreefryOps:
    """Each op on int32 lanes with random bits, against the 16-bit-half formula."""

    ROWS = 32

    def _run(self, fn, *lanes):
        dev = [x.to(DEVICE) for x in lanes]
        zero = torch.zeros_like(lanes[0]).to(DEVICE)

        # The int32 add makes a plain result buffer to read back.
        def graph(*xs):
            return fn(*xs) + zero

        return _compile(graph)(*dev).cpu()

    def test_addi16(self):
        a, b = _random_lanes(self.ROWS, 1), _random_lanes(self.ROWS, 2)
        got = self._run(
            lambda x, y: torch.ops.spyre.addi16(
                x.view(torch.int16), y.view(torch.int16)
            ).view(torch.int32),
            a,
            b,
        )
        (al, ah), (bl, bh) = _halves(a), _halves(b)
        assert torch.equal(got, _join(al + bl, ah + bh))

    def test_addi16_broadcast_row(self):
        a, b = _random_lanes(self.ROWS, 3), _random_lanes(1, 4)
        got = self._run(
            lambda x, y: torch.ops.spyre.addi16(
                x.view(torch.int16), y.view(torch.int16)
            ).view(torch.int32),
            a,
            b,
        )
        (al, ah), (bl, bh) = _halves(a), _halves(b.expand_as(a))
        assert torch.equal(got, _join(al + bl, ah + bh))

    @pytest.mark.parametrize("r", [1, 5, 13, 15])
    def test_rotlxori16(self, r):
        a, b = _random_lanes(self.ROWS, 5), _random_lanes(self.ROWS, 6)
        got = self._run(
            lambda x, y: torch.ops.spyre.rotlxori16(
                x.view(torch.int16), y.view(torch.int16), r
            ).view(torch.int32),
            a,
            b,
        )
        (al, ah), (bl, bh) = _halves(a), _halves(b)
        assert torch.equal(got, _join(_rotl(al, r) ^ bl, _rotl(ah, r) ^ bh))

    def test_i16_low24_to_fp32(self):
        a = _random_lanes(self.ROWS, 7)
        dev = _compile(torch.ops.spyre.i16_low24_to_fp32)(a.to(DEVICE)).cpu()
        assert torch.equal(dev, _uniform24((a.to(torch.int64) & 0xFFFFFF)))

    def test_i16_top3_to_fp32(self):
        a, b, c = (_random_lanes(self.ROWS, s) for s in (8, 9, 10))
        dev = _compile(torch.ops.spyre.i16_top3_to_fp32)(
            a.to(DEVICE), b.to(DEVICE), c.to(DEVICE)
        ).cpu()
        top = [(x.to(torch.int64) & 0xFFFFFFFF) >> 24 for x in (a, b, c)]
        assert torch.equal(dev, _uniform24((top[0] << 16) | (top[1] << 8) | top[2]))

    @expects_raise
    def test_aten_add_on_int16_is_unsupported(self):
        # Only spyre::addi16 may use the back end's int16 add.
        a = _random_lanes(self.ROWS, 11).to(DEVICE)
        fn = _compile(
            lambda x: (x.view(torch.int16) + x.view(torch.int16)).view(torch.int32) + 0
        )
        with pytest.raises(Exception, match="add on"):
            fn(a)


class TestThreefryUniform:
    @pytest.mark.parametrize(
        "n, seed, offset",
        [(8192, SEED, 12345), (100_000, 2**63 + 1, 0), (5 * 32 * 32 + 3, 7, 2**31 - 1)],
    )
    def test_matches_model(self, n, seed, offset):
        keys = tf.threefry_keys(seed, offset, DEVICE)
        got = _compile(lambda *k: tf.threefry_uniform(n, k))(*keys).cpu()
        assert got.shape == (n,)
        assert torch.equal(got, _model_uniforms(n, seed, offset))

    def test_offsets_give_different_streams(self):
        n = 8192
        f = _compile(lambda *k: tf.threefry_uniform(n, k))
        u0 = f(*tf.threefry_keys(SEED, 0, DEVICE)).cpu()
        u1 = f(*tf.threefry_keys(SEED, 1, DEVICE)).cpu()
        assert (u0 == u1).float().mean() < 0.01

    def test_range_and_moments(self):
        n = 1 << 20
        keys = tf.threefry_keys(SEED, 99, DEVICE)
        u = _compile(lambda *k: tf.threefry_uniform(n, k))(*keys).cpu().double()
        assert 0.0 < float(u.min()) and float(u.max()) <= 1.0
        # A uniform's mean is 1/2, its std sqrt(1/12); 5 sigma of the estimate each.
        assert abs(float(u.mean()) - 0.5) < 5 * (1 / 12) ** 0.5 / n**0.5
        assert abs(float(u.std()) - (1 / 12) ** 0.5) < 5e-3

    def test_offset_out_of_range_raises(self):
        with pytest.raises(ValueError, match="offset"):
            tf.threefry_keys(SEED, 2**31, DEVICE)

    @expects_raise
    def test_too_many_lanes_is_unsupported(self):
        # TODO: lift once swap16 no longer needs the lane index exact in float32.
        n = tf.UNIFORMS_PER_LANE * tf.MAX_LANES + 1
        keys = tf.threefry_keys(SEED, 0, DEVICE)
        with pytest.raises(Exception, match="more than"):
            _compile(lambda *k: tf.threefry_uniform(n, k))(*keys)
