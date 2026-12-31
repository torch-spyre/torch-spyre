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

"""for_each_tile(active_count=...) on the Spyre device: the loop runs as many
trips as the count in device memory says, at least one and at most the static
trip count, with one compile for every count.

Each tile adds one to its rows, so a row that is ``x + 1`` was run and a row
left at zero was not: the output itself says how many trips ran.
"""

import os
import tempfile
import unittest
from unittest import mock

import torch
from torch._dynamo.utils import counters
from torch._inductor import config as inductor_config
from torch._inductor.utils import fresh_cache

from for_each_tile_fixtures import (
    nested_forwarded_carry_fn,
    nested_forwarded_carry_old_value_fn,
)

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor import _allow_scan_graph_caching
from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor.wsr.for_each_tile import Gather, Slice, for_each_tile

G, C = 64, 32  # rows per tile, columns (one FP32 stick)


def _tiles(x, cnt):
    def tile(_, t):
        return None, t[0] + 1.0

    return for_each_tile(
        tile, (x,), dims=(0,), tile_size=G, out_dim=0, active_count=cnt
    )[1]


def _flat(x, cnt):
    # The count is written in the same bundle as the loop (abs): a count
    # passed straight from the host is a kernel input, not supported yet.
    return _tiles(x, cnt.abs())


def _nested(trips):
    def fn(x, cnt):
        def outer(_, ops):
            x_o, c_o = ops
            return None, _tiles(x_o, c_o)

        return for_each_tile(
            outer,
            (x, cnt.abs()),
            dims=(0, Slice(0, 1)),
            tile_size=trips * G,
            out_dim=0,
        )[1]

    return fn


def _count_rows(counts):
    rows = torch.tensor(counts, dtype=torch.float32).view(-1, 1)
    return rows.expand(len(counts), C).contiguous()


def _trips_run(out, x, groups, trips):
    """Per group, how many tiles were run (in order from the first)."""
    done = ((out - (x + 1)).abs().amax(1) < 1e-3).view(groups, trips, G).all(2)
    for g in range(groups):
        ran = int(done[g].sum())
        assert done[g, :ran].all(), f"group {g}: the trips run are not the first"
    return done.sum(1).tolist()


class TestActiveCountOnDevice(unittest.TestCase):
    def setUp(self):
        self._cache = tempfile.TemporaryDirectory(prefix="active_count_")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = self._cache.name
        torch._dynamo.reset()

    def tearDown(self):
        self._cache.cleanup()

    def _check(self, fn, counts, trips):
        compiled = torch.compile(fn, fullgraph=True)
        groups = len(counts)
        x = torch.randn(groups * trips * G, C)
        cnt = _count_rows(counts)
        out = compiled(x.to(DEVICE_NAME), cnt.to(DEVICE_NAME)).cpu()
        want = [min(max(c, 1), trips) for c in counts]
        self.assertEqual(_trips_run(out, x, groups, trips), want, f"counts {counts}")

    def test_flat_loop_runs_the_count(self):
        """Clamped to [1, 16]: 17 runs 16 trips and 0 runs one."""
        for count in (1, 3, 16, 17, 0):
            with self.subTest(count=count):
                self._check(_flat, [count], trips=16)

    def test_upcast_origin_reads_changing_counts(self):
        """A contiguous clone does not have to normalize the upcast arrangement."""
        host_values = torch.tensor([1, 2, 4, 8], dtype=torch.float16)
        host_values = host_values[:, None, None].expand(4, 32, 32).contiguous()
        values = host_values.reshape(128, 32).to(DEVICE_NAME)
        for clone in (False, True):
            with self.subTest(clone=clone):

                def fn(x, seed):
                    count = seed.float()
                    if clone:
                        count = count.clone(memory_format=torch.contiguous_format)

                    def body(carry, tiles):
                        return carry + tiles[0], None

                    return for_each_tile(
                        body,
                        (x,),
                        dims=(0,),
                        tile_size=32,
                        init=torch.zeros_like(x[:32]),
                        active_count=count.abs(),
                    )[0]

                compiled = torch.compile(fn, fullgraph=True, dynamic=False)
                graphs = None
                for trips in (3, 1, 4):
                    seed = torch.full((1, 32), trips, dtype=torch.float16)
                    out = compiled(values, seed.to(DEVICE_NAME)).cpu()
                    expected = host_values[:trips].sum(0)
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)
                    current = counters["stats"]["unique_graphs"]
                    if graphs is not None:
                        self.assertEqual(current, graphs)
                    graphs = current

    def test_nested_loop_reads_one_count_per_outer_trip(self):
        self._check(_nested(32), [1, 4, 32], trips=32)

    @staticmethod
    def _forwarded_carry_values():
        values = torch.tensor([1, 4, 16], dtype=torch.float16)
        return values[:, None, None, None].expand(3, 4, 32, 64).contiguous()

    def test_nested_reductions_forward_the_accumulator(self):
        """The inner result advances the outer carry, with one compile per mode."""
        values = self._forwarded_carry_values().to(DEVICE_NAME)
        host_init = torch.full((32, 64), 2.0, dtype=torch.float16)
        for active in (False, True):
            with self.subTest(active=active):
                init = host_init.to(DEVICE_NAME)

                def fn(values, counts, init, active=active):
                    return nested_forwarded_carry_fn(
                        values, counts, init, active=active
                    )

                compiled = torch.compile(fn, fullgraph=True)
                graphs = None
                for trips in ([1, 2, 4], [4, 1, 3]):
                    counts = torch.tensor(trips, dtype=torch.float32)
                    counts = counts[:, None, None].expand(3, 1, 32).contiguous()
                    out = compiled(values, counts.to(DEVICE_NAME), init).cpu()
                    effective = trips if active else [4, 4, 4]
                    increment = sum(v * n for v, n in zip([1, 4, 16], effective))
                    torch.testing.assert_close(
                        out, host_init + increment, rtol=0, atol=0
                    )
                    torch.testing.assert_close(init.cpu(), host_init, rtol=0, atol=0)
                    current = counters["stats"]["unique_graphs"]
                    if graphs is not None:
                        self.assertEqual(current, graphs)
                    graphs = current

    def test_nested_reductions_preserve_the_old_outer_carry(self):
        """A reader after the inner loop still sees the outer carry's old value."""
        values = self._forwarded_carry_values().to(DEVICE_NAME)
        init = torch.full((32, 64), 2.0, dtype=torch.float16).to(DEVICE_NAME)
        compiled = torch.compile(nested_forwarded_carry_old_value_fn, fullgraph=True)
        for trips, total, history in (([1, 2, 4], 75, 16), ([4, 1, 3], 58, 18)):
            counts = torch.tensor(trips, dtype=torch.float32)
            counts = counts[:, None, None].expand(3, 1, 32).contiguous()
            out, old = compiled(values, counts.to(DEVICE_NAME), init)
            torch.testing.assert_close(
                out.cpu(), torch.full_like(init.cpu(), total), rtol=0, atol=0
            )
            torch.testing.assert_close(
                old.cpu(), torch.full_like(init.cpu(), history), rtol=0, atol=0
            )
            torch.testing.assert_close(
                init.cpu(),
                torch.full((32, 64), 2.0, dtype=torch.float16),
                rtol=0,
                atol=0,
            )

    def test_nested_reductions_preserve_a_transposed_caller_init(self):
        """Forward a view-backed carry into a downstream pointwise consumer."""
        values = self._forwarded_carry_values().to(DEVICE_NAME)
        host_init = (torch.arange(2048).reshape(64, 32) % 8).half()
        init = host_init.to(DEVICE_NAME)
        counts = torch.tensor([1, 2, 4], dtype=torch.float32)
        counts = counts[:, None, None].expand(3, 1, 32).contiguous().to(DEVICE_NAME)

        def fn(values, counts, init):
            return nested_forwarded_carry_fn(values, counts, init.t()) * 2

        compiled = torch.compile(fn, fullgraph=True)
        for _ in range(2):
            out = compiled(values, counts, init).cpu()
            torch.testing.assert_close(out, (host_init.t() + 73) * 2, rtol=0, atol=0)
            torch.testing.assert_close(init.cpu(), host_init, rtol=0, atol=0)

    def test_a_warm_cache_reads_its_own_count(self):
        """A kernel loaded from the FX graph cache still reads the count on the
        device: the count of the compile that filled the cache is not kept."""
        x = torch.randn(16 * G, C)
        with (
            mock.patch.dict("os.environ", {"TORCH_SPYRE_CACHE_SCAN": "1"}),
            inductor_config.patch(
                unsafe_marked_cacheable_functions={},
                fx_graph_cache=True,
                fx_graph_remote_cache=False,
            ),
            fresh_cache(),
        ):
            _allow_scan_graph_caching()
            counters.clear()
            for count in (
                3,
                7,
            ):  # the first compile fills the cache, the second loads it
                torch._dynamo.reset()
                compiled = torch.compile(_flat, fullgraph=True)
                cnt = _count_rows([count])
                out = compiled(x.to(DEVICE_NAME), cnt.to(DEVICE_NAME)).cpu()
                self.assertEqual(_trips_run(out, x, 1, 16), [count], f"count {count}")
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)

    def test_a_declared_dynamic_dimension_is_refused(self):
        """The loop walks a dimension declared with dynamic=, so its trip count
        is symbolic: the device-read count has no static maximum."""

        def fn(x, cnt):
            rows = x.shape[0]
            torch._check(rows >= G)
            torch._check(rows <= 8 * G)
            torch._check(rows % G == 0)
            return _flat(x, cnt)

        x = torch.randn(4 * G, C).to(
            DEVICE_NAME, dynamic={0: {"min": G, "max": 8 * G, "granularity": G}}
        )
        cnt = _count_rows([2]).to(DEVICE_NAME)
        with self.assertRaisesRegex(
            Exception, "Unsupported.*active_count needs a static trip count"
        ):
            torch.compile(fn, fullgraph=True)(x, cnt)


class TestTripsPastTheCount(unittest.TestCase):
    """On CPU the loop runs every trip, on Spyre only the count: the trips past
    the count must be harmless on CPU, through a pad row read or a sink row
    written, so that both give the same result (#6504, item 8)."""

    TRIPS = 4

    def setUp(self):
        self._cache = tempfile.TemporaryDirectory(prefix="active_count_")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = self._cache.name
        torch._dynamo.reset()

    def tearDown(self):
        self._cache.cleanup()

    def test_a_running_sum_reads_zero_pad_rows(self):
        """The tiles past the count are zero, so the CPU's extra trips add
        nothing to the sum."""

        def fn(x, cnt, init):
            (acc,), _ = for_each_tile(
                lambda carry, tiles: ((carry[0] + tiles[0],), None),
                (x,),
                dims=(0,),
                tile_size=G,
                init=(init,),
                active_count=cnt.abs(),
            )
            return acc

        for count in (1, 2, self.TRIPS):
            with self.subTest(count=count):
                torch._dynamo.reset()
                x = torch.randn(self.TRIPS * G, C)
                x[count * G :] = 0.0
                cnt, init = _count_rows([count]), torch.zeros(G, C)
                want = x[: count * G].view(count, G, C).sum(0)
                compiled = torch.compile(fn, fullgraph=True)
                cpu = compiled(x, cnt, init)
                out = compiled(
                    x.to(DEVICE_NAME), cnt.to(DEVICE_NAME), init.to(DEVICE_NAME)
                ).cpu()
                torch.testing.assert_close(cpu, want)
                torch.testing.assert_close(out, cpu)

    def test_a_gather_write_sends_them_to_a_sink_row(self):
        """The trips past the count write the sink rows after the real ones,
        so the real rows they would own keep their initial value."""
        from torch_spyre._C import SpyreTensorLayout, get_device_dtype

        trips, rows, width = self.TRIPS, 32, 64
        sink = trips * rows

        def fn(values, index, cnt, pool):
            for_each_tile(
                lambda _, tiles: (None, tiles[0][0] + 1),
                (values,),
                dims=0,
                tile_size=1,
                out_dim=Gather(0, index),
                out=pool,
                active_count=cnt.abs(),
            )

        layout = SpyreTensorLayout(
            device_size=[trips, rows // 32, 32],
            stride_map=[rows, 32, 1],
            device_dtype=get_device_dtype(torch.int32),
            valid_elements={(0,): trips, (1, 2): rows},
        )
        values = torch.randn(trips, rows, width, dtype=torch.float16) * 0.125
        initial = torch.full((sink + rows, width), 3.0, dtype=torch.float16)
        for count in (1, 2, trips):
            with self.subTest(count=count), torch.inference_mode():
                torch._dynamo.reset()
                index = torch.arange(sink, dtype=torch.int32).view(trips, rows)
                index[count:] = torch.arange(sink, sink + rows, dtype=torch.int32)
                cnt = _count_rows([count])
                want = initial[:sink].clone()
                want[: count * rows] = (values[:count] + 1).view(-1, width)
                compiled = torch.compile(fn, fullgraph=True, dynamic=False)
                cpu = initial.clone()
                compiled(values, index, cnt, cpu)
                pool = initial.to(DEVICE_NAME)
                compiled(
                    values.to(DEVICE_NAME),
                    index.contiguous().to(DEVICE_NAME, device_layout=layout),
                    cnt.to(DEVICE_NAME),
                    pool,
                )
                torch.testing.assert_close(cpu[:sink], want, rtol=0, atol=0)
                torch.testing.assert_close(pool.cpu()[:sink], cpu[:sink])


if __name__ == "__main__":
    unittest.main()
