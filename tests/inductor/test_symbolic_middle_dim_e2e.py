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

The declared minimum is two tiles, which ``TestOneTileMinimum`` is about.
``TestOutputAlongL`` writes the loop's output with L still at dim 1, through
``out=``, so a second block can take it.
"""

import os
import unittest
from unittest import mock

import sympy
import torch
import torch._inductor.config as inductor_config
from torch._dynamo.utils import counters
from torch._inductor.utils import fresh_cache

from utils_inductor import expects_raise

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._C import get_reserved_dims, get_spyre_tensor_layout
from torch_spyre._inductor import _allow_scan_graph_caching, config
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


def gelu_into(x, dest):
    """[B, L, H] -> gelu, written into dest along dim 1 (L stays at dim 1)."""
    _contract(x.shape[1])
    # dest's L is x's L. Each declared tensor gets its own symbol, and
    # without this the compiler can't prove dest holds every tile.
    torch._check(dest.shape[1] == x.shape[1])
    for_each_tile(
        lambda _, t: (None, torch.nn.functional.gelu(t[0])),
        (x,),
        dims=(1,),
        tile_size=TILE,
        out_dim=1,
        out=dest,
    )
    return dest


def double_into(y, dest):
    """A second block: reads gelu_into's output with a loop over L again."""
    _contract(y.shape[1])
    torch._check(dest.shape[1] == y.shape[1])
    for_each_tile(
        lambda _, t: (None, t[0] * 2),
        (y,),
        dims=(1,),
        tile_size=TILE,
        out_dim=1,
        out=dest,
    )
    return dest


def both_blocks(x, dest1, dest2):
    gelu_into(x, dest1)
    return double_into(dest1, dest2)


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


class TestOutputAlongL(unittest.TestCase):
    """A loop over L writes its tiles into a destination declared on dim 1.

    The output keeps L at dim 1 and its reservation, so a second compiled block
    can take it. Before each size every dest is refilled, so a trip that
    writes nothing shows up as a wrong value.
    """

    FILL = 3.0

    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)
        counters.clear()

    def _dest(self):
        return _declared((B, L_MAX, H))

    def _sizes(self, x, *dests):
        """Yield each size's CPU input, with x and every dest at that size."""
        for length in SIZES:
            x_cpu = torch.randn(B, length, H, dtype=torch.float16)
            x.resize_(x_cpu.shape)
            x.copy_(x_cpu)
            for dest in dests:
                dest.resize_(x_cpu.shape)
                dest.copy_(torch.full(x_cpu.shape, self.FILL, dtype=torch.float16))
            yield length, x_cpu.float()

    def _close(self, got, want, length):
        torch.testing.assert_close(
            got.cpu().float(),
            want,
            atol=ATOL,
            rtol=RTOL,
            msg=lambda m: f"L={length}: {m}",
        )

    def _keeps_reservation(self, dest, layout):
        self.assertEqual(get_reserved_dims(dest), {1: SPEC})
        self.assertEqual(str(get_spyre_tensor_layout(dest)), layout)

    def test_one_block(self):
        x, dest = _declared((B, L_MAX, H)), self._dest()
        layout = str(get_spyre_tensor_layout(dest))
        compiled = torch.compile(gelu_into, backend="inductor", fullgraph=True)
        with torch.inference_mode(), config.patch(backend_loop_unroll=False):
            for length, ref in self._sizes(x, dest):
                out = compiled(x, dest)
                self.assertEqual(out.data_ptr(), dest.data_ptr())
                self._close(dest, torch.nn.functional.gelu(ref), length)
        self._keeps_reservation(dest, layout)
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_output_feeds_a_second_compiled_block(self):
        x, dest1, dest2 = _declared((B, L_MAX, H)), self._dest(), self._dest()
        layout = str(get_spyre_tensor_layout(dest1))
        block1 = torch.compile(gelu_into, backend="inductor", fullgraph=True)
        block2 = torch.compile(double_into, backend="inductor", fullgraph=True)
        with torch.inference_mode(), config.patch(backend_loop_unroll=False):
            for length, ref in self._sizes(x, dest1, dest2):
                y = block2(block1(x, dest1), dest2)
                self._close(dest1, torch.nn.functional.gelu(ref), length)
                self._close(y, torch.nn.functional.gelu(ref) * 2, length)
        self._keeps_reservation(dest1, layout)
        self._keeps_reservation(dest2, layout)
        # One graph per block, serving every size.
        self.assertEqual(counters["stats"]["unique_graphs"], 2)

    def test_both_blocks_in_one_graph(self):
        x, dest1, dest2 = _declared((B, L_MAX, H)), self._dest(), self._dest()
        compiled = torch.compile(both_blocks, backend="inductor", fullgraph=True)
        with torch.inference_mode(), config.patch(backend_loop_unroll=False):
            for length, ref in self._sizes(x, dest1, dest2):
                y = compiled(x, dest1, dest2)
                self._close(dest1, torch.nn.functional.gelu(ref), length)
                self._close(y, torch.nn.functional.gelu(ref) * 2, length)
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    @expects_raise
    def test_unstated_length_is_refused_with_a_hint(self):
        # x and dest each get their own symbol for L, so without a
        # torch._check the compiler can't prove dest holds every tile.
        def fn(x, dest):
            _contract(x.shape[1])
            for_each_tile(
                lambda _, t: (None, t[0] * 2),
                (x,),
                dims=(1,),
                tile_size=TILE,
                out_dim=1,
                out=dest,
            )
            return dest

        x = _declared((B, L_MIN, H))
        dest = _declared((B, L_MIN, H))
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        with torch.inference_mode():
            with self.assertRaisesRegex(
                Exception, r"torch\._check\(out\.shape\[1\] == x\.shape\[d\]\)"
            ):
                compiled(x, dest)


def run_blocks_with_the_cache_on():
    """Run block 1 then block 2 at every size, from a cold Dynamo.

    Returns the sizes whose values did not match the CPU. The caller turns
    the FX graph cache on; ``out_along_L.py cache`` runs this in a real second
    process too.
    """
    torch._dynamo.reset()
    torch.manual_seed(0)
    x, dest1, dest2 = (_declared((B, L_MAX, H)) for _ in range(3))
    block1 = torch.compile(gelu_into, backend="inductor", fullgraph=True)
    block2 = torch.compile(double_into, backend="inductor", fullgraph=True)
    bad = []
    with torch.inference_mode(), config.patch(backend_loop_unroll=False):
        for length in SIZES:
            x_cpu = torch.randn(B, length, H, dtype=torch.float16)
            for t in (x, dest1, dest2):
                t.resize_(x_cpu.shape)
            x.copy_(x_cpu)
            y = block2(block1(x, dest1), dest2).cpu().float()
            want = torch.nn.functional.gelu(x_cpu.float()) * 2
            if not torch.allclose(y, want, atol=ATOL, rtol=RTOL):
                bad.append(length)
    return bad


def _fx_counts():
    c = counters["inductor"]
    return c["fxgraph_cache_hit"], c["fxgraph_cache_miss"], c["fxgraph_cache_bypass"]


def _caches_forced_off():
    value = os.environ.get("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "")
    return value.lower() not in ("", "0", "false")


@unittest.skipIf(
    _caches_forced_off(),
    "needs the caches on; run without TORCHINDUCTOR_FORCE_DISABLE_CACHES",
)
class TestOutputAlongLFromTheCache(unittest.TestCase):
    """The two blocks reload from the FX graph cache.

    The first run fills an empty cache. Dynamo is then reset, so nothing
    compiled is left in memory, and the second run must load every graph from
    the cache, compile none, and still give the right values at every size.
    """

    def test_reload_from_the_cache(self):
        with (
            mock.patch.dict("os.environ", {"TORCH_SPYRE_CACHE_SCAN": "1"}),
            inductor_config.patch(
                unsafe_marked_cacheable_functions={},
                fx_graph_cache=True,
                fx_graph_remote_cache=False,
            ),
            fresh_cache(),
        ):
            # for_each_tile graphs are left out of the cache unless allowed.
            _allow_scan_graph_caching()
            counters.clear()

            self.assertEqual(run_blocks_with_the_cache_on(), [], "first run")
            hit0, miss0, bypass0 = _fx_counts()
            # The first run fills the cache; nothing is left out of it.
            self.assertEqual((hit0, bypass0), (0, 0))
            self.assertGreater(miss0, 0)

            self.assertEqual(run_blocks_with_the_cache_on(), [], "second run")
            hit1, miss1, bypass1 = _fx_counts()
            # The second loads every graph and compiles none.
            self.assertGreater(hit1, 0)
            self.assertEqual(miss1, miss0)
            self.assertEqual(bypass1, 0)


if __name__ == "__main__":
    unittest.main()
