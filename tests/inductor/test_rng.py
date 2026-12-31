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

"""Random numbers on Spyre.

The stateless per-row uniforms (torch_spyre.ops.stateless_*) and their ops.
Every check compares against plain integer arithmetic on the host. The uniforms
are compared with a model that runs Threefry-4x16 per cipher instance of a row,
without the int32-element packing the device code uses.
"""

import numpy as np
import pytest
import torch
from torch._dynamo.exc import TorchRuntimeError
from torch._inductor.exc import InductorError

from torch_spyre._inductor.errors import Unsupported
from torch_spyre.ops import _stateless_rng as rng
from torch_spyre.ops import stateless_rng_keys, stateless_uniform
from utils_inductor import expects_raise

DEVICE = "spyre"
M16 = 0xFFFF
SEED = 0x0123456789ABCDEF
# Row 0 of this seed at offset 0 holds a raw 1.0 within 200,000 columns.
CLAMP_SEED = 41


def _compile(fn):
    torch._dynamo.reset()
    return torch.compile(fn, dynamic=False)


def _signed32(u):
    """int32 with the bits of each uint32 value in ``u`` (int64)."""
    return torch.where(u >= 2**31, u - 2**32, u).to(torch.int32)


def _random_elements(rows, seed):
    g = torch.Generator().manual_seed(seed)
    return _signed32(
        torch.randint(0, 2**32, (rows, rng.ELEMENTS_PER_STICK), generator=g)
    )


def _halves(elements):
    u = elements.to(torch.int64) & 0xFFFFFFFF
    return u & M16, u >> 16


def _join(lo, hi):
    return _signed32((lo & M16) | ((hi & M16) << 16))


def _on_words(op, *consts):
    """``op`` on the int16 words of int32 inputs, with the result viewed as int32."""

    def fn(*xs):
        return op(*(x.view(torch.int16) for x in xs), *consts).view(torch.int32)

    return fn


def _rotl(v, r):
    return ((v << r) | (v >> (16 - r))) & M16


def _uniform24(s):
    return ((s + 1).double() * 2.0**-24).float()


def _uniform32(w):
    """Correctly rounded float32 of ``(w + 0.5) * 2**-32``, ``w`` uint32 in int64."""
    return ((w.double() + 0.5) * 2.0**-32).float()


def _assert_matches_model(got, ref):
    """``stateless_uniform``'s contract against the correctly rounded value.

    Exact outside [2**-9, 2**-8); inside it, a tie rounded away from zero is one
    float32 step up.
    """
    tie_band = (ref >= 2.0**-9) & (ref < 2.0**-8)
    assert torch.equal(got[~tie_band], ref[~tie_band])
    steps = got.view(torch.int32).long() - ref.view(torch.int32).long()
    assert int(steps[tie_band].min()) >= 0 and int(steps[tie_band].max()) <= 1


def _key_schedule(seed):
    """The five 16-bit key words: the seed's four words and their parity word."""
    k = [(seed >> (16 * i)) & M16 for i in range(4)]
    return [*k, k[0] ^ k[1] ^ k[2] ^ k[3] ^ 0x1BDA]


def _counter_offset_words(offset):
    """(lo, hi) halves of counter words 2 and 3 for a row ``offset``."""
    low15, high16 = offset & 0x7FFF, offset >> 15
    return (low15, low15 | 0x8000), (high16, high16)


def _model_row(cols, seed, offset, clamp=True):
    """One row: Threefry-4x16-8 per instance, then one uniform per output word."""
    elements = rng._row_elements(cols)
    j = torch.arange(2 * elements, dtype=torch.int64)
    k, p = j // 2, j % 2
    (c2_lo, c2_hi), (c3_lo, c3_hi) = _counter_offset_words(offset)
    x = [
        torch.where(p == 0, k & M16, k >> 16),
        torch.where(p == 0, k >> 16, k & M16),
        torch.where(p == 0, torch.tensor(c2_lo), torch.tensor(c2_hi)),
        torch.where(p == 0, torch.tensor(c3_lo), torch.tensor(c3_hi)),
    ]
    ks = _key_schedule(seed)
    x = [(x[w] + ks[w]) & M16 for w in range(4)]
    for d in range(rng.ROUNDS):
        r0, r1 = rng._ROT16[d % 8]
        a, b = (1, 3) if d % 2 == 0 else (3, 1)
        x[0] = (x[0] + x[a]) & M16
        x[2] = (x[2] + x[b]) & M16
        x[a] = _rotl(x[a], r0) ^ x[0]
        x[b] = _rotl(x[b], r1) ^ x[2]
        if (d + 1) % 4 == 0:
            s = (d + 1) // 4
            for w in range(4):
                x[w] = (x[w] + ks[(s + w) % 5] + (s if w == 3 else 0)) & M16
    element = [y[0::2] | (y[1::2] << 16) for y in x]
    u = torch.stack([_uniform32(v) for v in element])
    u = u.reshape(rng.UNIFORMS_PER_ELEMENT, -1, rng.ELEMENTS_PER_STICK)
    u = u.transpose(0, 1).reshape(-1)[:cols]
    return u.clamp(max=rng.UNIFORM_MAX) if clamp else u


def _model(cols, seeds, offsets):
    return torch.stack([_model_row(cols, s, o) for s, o in zip(seeds, offsets)])


def _uniform(cols, seeds, offsets):
    keys = stateless_rng_keys(seeds, offsets).to(DEVICE)
    return _compile(lambda k: stateless_uniform(k, cols))(keys).cpu()


class TestStatelessRngOps:
    """Each op on int32 elements with random bits, against the 16-bit-half formula."""

    ROWS = 32

    def _run(self, fn, *elements):
        dev = [x.to(DEVICE) for x in elements]
        zero = torch.zeros_like(elements[0]).to(DEVICE)

        # The int32 add makes a plain result buffer to read back.
        def graph(*xs):
            return fn(*xs) + zero

        return _compile(graph)(*dev).cpu()

    def test_addi16(self):
        a, b = _random_elements(self.ROWS, 1), _random_elements(self.ROWS, 2)
        got = self._run(_on_words(torch.ops.spyre.addi16), a, b)
        (al, ah), (bl, bh) = _halves(a), _halves(b)
        assert torch.equal(got, _join(al + bl, ah + bh))

    def test_addi16_broadcast_row(self):
        a, b = _random_elements(self.ROWS, 3), _random_elements(1, 4)
        got = self._run(_on_words(torch.ops.spyre.addi16), a, b)
        (al, ah), (bl, bh) = _halves(a), _halves(b.expand_as(a))
        assert torch.equal(got, _join(al + bl, ah + bh))

    @pytest.mark.parametrize("r", [1, 5, 13, 15])
    def test_rotlxori16(self, r):
        a, b = _random_elements(self.ROWS, 5), _random_elements(self.ROWS, 6)
        got = self._run(_on_words(torch.ops.spyre.rotlxori16, r), a, b)
        (al, ah), (bl, bh) = _halves(a), _halves(b)
        assert torch.equal(got, _join(_rotl(al, r) ^ bl, _rotl(ah, r) ^ bh))

    def test_i16_low24_to_fp32(self):
        a = _random_elements(self.ROWS, 7)
        dev = _compile(torch.ops.spyre.i16_low24_to_fp32)(a.to(DEVICE)).cpu()
        assert torch.equal(dev, _uniform24((a.to(torch.int64) & 0xFFFFFF)))

    def test_i16_top3_to_fp32(self):
        a, b, c = (_random_elements(self.ROWS, s) for s in (8, 9, 10))
        dev = _compile(torch.ops.spyre.i16_top3_to_fp32)(
            a.to(DEVICE), b.to(DEVICE), c.to(DEVICE)
        ).cpu()
        top = [(x.to(torch.int64) & 0xFFFFFFFF) >> 24 for x in (a, b, c)]
        assert torch.equal(dev, _uniform24((top[0] << 16) | (top[1] << 8) | top[2]))

    @expects_raise
    def test_aten_add_on_int16_is_unsupported(self):
        # Only spyre::addi16 may use the back end's int16 add.
        a = _random_elements(self.ROWS, 11).to(DEVICE)
        fn = _compile(
            lambda x: (x.view(torch.int16) + x.view(torch.int16)).view(torch.int32) + 0
        )
        with pytest.raises(InductorError, match="add on"):
            fn(a)

    @expects_raise
    @pytest.mark.parametrize("name", ["addi16", "rotlxori16"])
    def test_word_ops_on_int32_are_rejected(self, name):
        op = getattr(torch.ops.spyre, name)
        args = (3,) if name == "rotlxori16" else ()
        a = _random_elements(self.ROWS, 13).to(DEVICE)
        with pytest.raises(TorchRuntimeError, match="takes int16 words"):
            _compile(lambda x: op(x, x, *args))(a)

    @expects_raise
    @pytest.mark.parametrize("name", ["i16_low24_to_fp32", "i16_top3_to_fp32"])
    def test_i16_to_fp32_on_fp32_is_unsupported(self, name):
        # Both ops bind 32-bit integer elements only.
        op = getattr(torch.ops.spyre, name)
        a = _random_elements(self.ROWS, 12).view(torch.float32).to(DEVICE)
        args = (a,) if name == "i16_low24_to_fp32" else (a, a, a)
        with pytest.raises(InductorError, match=f"{name} on"):
            _compile(op)(*args)


class TestStatelessUniform:
    @pytest.mark.parametrize(
        "cols, seeds, offsets",
        [
            (8192, [SEED], [12345]),
            (1000, [SEED, 2**63 + 1, 7], [0, 2**31 - 1, 5]),
            (100_000, [11, 42, 7, 99], [3, 3, 0, 1 << 20]),
            # Past 65,536 elements, where swap16's high half is no longer 0.
            (400_000, [SEED], [7]),
        ],
    )
    def test_matches_model(self, cols, seeds, offsets):
        got = _uniform(cols, seeds, offsets)
        assert got.shape == (len(seeds), cols)
        _assert_matches_model(got, _model(cols, seeds, offsets))

    def test_small_values_keep_32_bits(self):
        # Below 2**-9 a uniform is exact, so it keeps the bits that a 24-bit
        # uniform, a multiple of 2**-24, would drop.
        u = _uniform(400_000, [SEED, 3], [1, 2])
        small = u[u < 2.0**-9].double()
        assert small.numel() > 0
        assert bool(((small * 2.0**24) % 1 != 0).all())

    def test_row_does_not_depend_on_the_batch(self):
        cols, seed, offset = 4096, 2**63 + 1, 17
        alone = _uniform(cols, [seed], [offset])[0]
        seeds, offsets = [1, 2, 3, seed, 4], [5, 6, 7, offset, 8]
        assert torch.equal(_uniform(cols, seeds, offsets)[3], alone)

    def test_narrower_draw_is_a_prefix(self):
        seeds, offsets = [SEED, 3], [0, 9]
        wide = _uniform(8192, seeds, offsets)
        assert torch.equal(_uniform(4096, seeds, offsets), wide[:, :4096])

    def test_rows_and_offsets_give_different_streams(self):
        u = _uniform(8192, [SEED, SEED, SEED + 1], [0, 1, 0])
        for a, b in ((0, 1), (0, 2), (1, 2)):
            assert (u[a] == u[b]).float().mean() < 0.01

    def test_one_is_clamped(self):
        # The cipher's 1.0 is clamped, so every uniform is in (0, 1).
        cols, seed = 200_000, CLAMP_SEED
        assert float(_model_row(cols, seed, 0, clamp=False).max()) == 1.0
        u = _uniform(cols, [seed], [0])
        assert float(u.max()) == rng.UNIFORM_MAX
        _assert_matches_model(u[0], _model_row(cols, seed, 0))

    def test_exponential_of_the_clamped_row(self):
        # The documented transform, on the row that reaches the clamp: positive,
        # finite and accurate on the device. The reference is the device's own
        # uniforms: near 1, one float32 step of u moves -log1p(-u) by percents.
        # The docstring's 1.4e-6 relative bound comes from an offline sweep over
        # every float32 value in [2**-33, 1 - 2**-24].
        cols, seed = 200_000, CLAMP_SEED
        keys = stateless_rng_keys([seed], [0]).to(DEVICE)
        e = _compile(lambda k: -torch.log1p(-stateless_uniform(k, cols)))(keys)
        e = e.cpu().double()[0]
        u = _uniform(cols, [seed], [0])[0].double()
        assert bool(torch.isfinite(e).all()) and float(e.min()) > 0.0
        torch.testing.assert_close(e, -torch.log1p(-u), rtol=1e-5, atol=0.0)

    def test_range_and_moments(self):
        u = _uniform(1 << 18, [SEED, 5, 6, 7], [99, 0, 0, 0]).double()
        n = u.numel()
        assert 0.0 < float(u.min()) and float(u.max()) < 1.0
        # A uniform's mean is 1/2, its std sqrt(1/12); 5 sigma of the estimate each.
        assert abs(float(u.mean()) - 0.5) < 5 * (1 / 12) ** 0.5 / n**0.5
        assert abs(float(u.std()) - (1 / 12) ** 0.5) < 5e-3

    def test_offset_out_of_range_raises(self):
        with pytest.raises(ValueError, match="offset"):
            stateless_rng_keys([SEED], [2**31])

    def test_mismatched_seeds_and_offsets_raise(self):
        with pytest.raises(ValueError, match="offsets"):
            stateless_rng_keys([SEED, 1], [0])

    @pytest.mark.parametrize("container", ["numpy", "torch"])
    def test_seed_arrays_match_lists(self, container):
        seeds, offsets = [SEED, -1, 2**62], [0, 1, 2]
        to_array = np.array if container == "numpy" else torch.tensor
        assert torch.equal(
            stateless_rng_keys(to_array(seeds), to_array(offsets)),
            stateless_rng_keys(seeds, offsets),
        )

    def test_bad_keys_and_cols_raise(self):
        keys = stateless_rng_keys([SEED], [0])
        with pytest.raises(ValueError, match="keys must be"):
            stateless_uniform(keys[0], 64)
        with pytest.raises(ValueError, match="cols must be positive"):
            stateless_uniform(keys, 0)

    @expects_raise
    def test_too_many_columns_is_unsupported(self):
        # TODO: lift once the element index no longer comes from a float32 arange.
        cols = rng.MAX_COLS + 1
        keys = stateless_rng_keys([SEED], [0]).to(DEVICE)
        with pytest.raises(Unsupported, match="at most"):
            _compile(lambda k: stateless_uniform(k, cols))(keys)
