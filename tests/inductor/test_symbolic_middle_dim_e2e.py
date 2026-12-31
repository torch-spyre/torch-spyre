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

"""A compiled loop over a declared dimension that is not the outermost (#2434).

``for_each_tile`` over L of ``[B, L, H]``, with L declared. The stride of B is
``L * H``, which the compiler has to build at L's maximum, like the layout it is
matched against. ``test_carry`` is the test that fails if it uses the size of
the first call instead: the sum then mixes rows of different batches, silently.

The declared minimum is two tiles, which the last test class is about.
"""

import unittest

import sympy
import torch
from torch._dynamo.utils import counters

from utils_inductor import expects_raise

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor.narrowing_check import one_tile_minimum_message
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.constants import DEVICE_NAME

B, H, TILE = 4, 128, 64
L_MIN, L_MAX = 2 * TILE, 4 * TILE
SPEC = {"min": L_MIN, "max": L_MAX, "granularity": TILE}
# The compile size first, then the maximum, a size between, and back.
SIZES = [128, 256, 192, 128]

ATOL = 1e-2
RTOL = 1e-2


def _contract(length, low=L_MIN):
    torch._check(length >= low)
    torch._check(length <= L_MAX)
    torch._check(length % TILE == 0)


def map_rows_first(x):
    """[B, L, H] -> gelu, as [L, B, H]."""
    _contract(x.shape[1])

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.nn.functional.gelu(tile).transpose(0, 1)

    _carry, out = for_each_tile(body, (x,), dims=(1,), tile_size=TILE, out_dim=0)
    return out


def carry(x, low=L_MIN):
    """[B, L, H] -> the sum of its L / TILE tiles, as [B, TILE, H]."""
    _contract(x.shape[1], low)

    def body(acc, tiles):
        (tile,) = tiles
        return acc + tile, None

    init = torch.zeros((B, TILE, H), device=x.device, dtype=x.dtype)
    out, _ = for_each_tile(body, (x,), dims=(1,), tile_size=TILE, init=init)
    return out


def carry_heads(x):
    """[B, heads, L, head_dim] -> the sum of its tiles along L."""
    _contract(x.shape[2])

    def body(acc, tiles):
        (tile,) = tiles
        return acc + tile, None

    init = torch.zeros((*x.shape[:2], TILE, x.shape[3]), device=x.device, dtype=x.dtype)
    out, _ = for_each_tile(body, (x,), dims=(2,), tile_size=TILE, init=init)
    return out


def _declared(shape, dim=1, spec=SPEC):
    x = torch.randn(*shape, dtype=torch.float16)
    return x.to(DEVICE_NAME, dynamic={dim: spec})


class TestOneGraphServesTheRange(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)

    def _run(self, fn, reference, shape_at, dim):
        """Every size with fresh data, against the CPU, in one graph."""
        y = _declared(shape_at(L_MAX), dim)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        counters.clear()
        for length in SIZES:
            x = torch.randn(*shape_at(length), dtype=torch.float16)
            y.resize_(x.shape)
            y.copy_(x)
            torch.testing.assert_close(
                compiled(y).cpu().float(),
                reference(x.float()),
                atol=ATOL,
                rtol=RTOL,
                msg=lambda m, length=length: f"L={length}: {m}",
            )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_map_with_rows_first_output(self):
        self._run(
            map_rows_first,
            lambda x: torch.nn.functional.gelu(x).transpose(0, 1),
            lambda length: (B, length, H),
            dim=1,
        )

    def test_carry(self):
        self._run(
            carry,
            lambda x: x.unflatten(1, (-1, TILE)).sum(1),
            lambda length: (B, length, H),
            dim=1,
        )

    def test_carry_over_a_kv_cache_shape(self):
        self._run(
            carry_heads,
            lambda x: x.unflatten(2, (-1, TILE)).sum(2),
            lambda length: (2, 4, length, H),
            dim=2,
        )


class TestOneTileMinimum(unittest.TestCase):
    """A minimum of one tile would split the range, so it is refused."""

    def setUp(self):
        torch._dynamo.reset()

    @expects_raise
    def test_refused_on_a_middle_dim(self):
        spec = {**SPEC, "min": TILE}
        y = _declared((B, 2 * TILE, H), spec=spec)

        def fn(x):
            return carry(x, low=TILE)

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        with self.assertRaisesRegex(Exception, f"Declare min={2 * TILE} or more"):
            compiled(y)

    def test_message(self):
        size = sympy.Symbol("s0", integer=True, positive=True)
        count = sympy.floor(size / TILE)

        def message(low, high=L_MAX):
            return one_tile_minimum_message(count, "s0", (low, high, TILE))

        self.assertIsNone(message(2 * TILE))
        text = message(TILE)
        self.assertIn("gives 1 tile", text)
        self.assertIn(f"Declare min={2 * TILE} or more", text)
        # No legal size has two tiles: there is no minimum to name.
        self.assertIn("at least two tiles", message(TILE, high=TILE))


if __name__ == "__main__":
    unittest.main()
