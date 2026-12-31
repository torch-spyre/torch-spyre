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

"""The correction upload of a symbolic-count kernel follows the trip count.

A kernel compiled over a declared dimension carries one program-correction
slot per candidate iteration, ``max / granularity`` of them, and the host
fills the whole table on every launch. The device reads slot k at iteration k
only, so the launch uploads the address table plus the first n slot copies and
leaves the rest of the region as it is (``JobPlanStepHostCompute`` in
``csrc/job_plan.cpp``). What the scatter reads past a copy's own flits goes to
dummy addresses by construction, so the stale bytes beyond slot n never reach
the program.

WHAT THIS ASSERTS. A sequence of launches with a fresh declared tensor per
step (new buffers at new addresses, as a serving plugin allocates its page
tables per step) and trip counts going up and down, the maximum included, gives
exactly the values of the same computation compiled as a static kernel at that
size, and the CPU's values within fp16 tolerance, for a one-op body, a two-op
body, a matmul body and a loop with a static kernel beside it. More sequences
cover a fresh kernel whose first launch is below the maximum, so most of its
correction region has never been written, an attention whose query and key
loops are nested over one declared size, and launches queued without a
read-back in between.

The counters are read around each launch of the declared kernel alone. They
confirm that a launch below the maximum leaves out exactly one copy per
iteration it does not run, and that a launch at the maximum, a static
correction and a loop correction above 1 MiB stay whole.

A static loop around the declared loop (heads around pages) uploads whole:
when the backend keeps it as a loop, one correction holds every head's copies
with the heads outermost, and its first n copies are not the ones n pages
read. What the backend keeps is its own choice, so the compiler marks a loop
dimension only when no loop at all sits above it, and these sequences run with
backend unrolling on and off. A static loop inside the declared loop is cut
either way. A static loop beside the declared loop has the layout the gate
looks for and stays whole,
because its definitions do not read the dimension. Host-only tests cover the
compiler's mark for each loop nest, through generate_bundle and through the
generated-source reload, its round trip through the kernel cache's serializer,
and the gate's input read from canned metadata.

The body's ops share one correction step per loop (a pointwise kernel and an
extern matmul inside one loop give one step), and a kernel beside the loop is
a step of its own that never reads the dimension slot.
"""

import dataclasses
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import sympy
import torch
from torch._inductor.utils import IndentedBuffer
from torch.utils._sympy.functions import FloorDiv

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._C import (
    SymbolicArg,
    SymbolicArgKind,
    _correction_layout_supported,
    _correction_reads_inputs,
    _correction_upload_stats,
)
from torch_spyre._inductor import config as spyre_config
from torch_spyre._inductor.codegen.bundle import _outermost_loop_dims, generate_bundle
from torch_spyre._inductor.codegen.compute_ops import SymbolKind
from torch_spyre._inductor.op_spec import CountSource, LoopSpec, OpSpec
from torch_spyre._inductor.spyre_kernel import _codegen_op_spec_list, _sympy_literal
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.constants import DEVICE_NAME
from torch_spyre.execution.kernel_cache import (
    _SYMBOL_KINDS_FILE,
    load_symbol_kinds,
    save_symbol_kinds,
)
from torch_spyre.execution.kernel_runner import _symbolic_arg

COLS = 64
TILE = 64
MAX_TILES = 32
MAX_ROWS = MAX_TILES * TILE
SPEC = {"min": TILE, "max": MAX_ROWS, "granularity": TILE}
# Trip counts going up and down: the maximum twice, so a launch below it
# follows one that filled every slot, and the minimum in between.
TILES = [32, 4, 1, 9, 2, 32, 3, 1, 16, 5]
BELOW_MAX = sum(1 for c in TILES if c < MAX_TILES)
# A fresh kernel whose first launches run below the maximum, so the copies past
# them have never been written when the program first reads its prefix.
TILES_FIRST_BELOW_MAX = [1, 4, 2, MAX_TILES, 3]
ATOL = 1e-2
RTOL = 1e-2
# A flex VF stream carries a correction inside its compute launch, and one sent
# that way is sent whole, so no upload is cut there (#7080).
WHOLE_WITH_THE_LAUNCH = os.environ.get("FLEX_DEVICE") == "VF"


def _checks(x):
    rows = x.shape[0]
    torch._check(rows >= TILE)
    torch._check(rows <= MAX_ROWS)
    torch._check(rows % TILE == 0)


def tiled_gelu(x):
    _checks(x)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.nn.functional.gelu(tile)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=0)
    return out


def tiled_matmul(x, w):
    _checks(x)

    def body(_carry, tiles):
        tile, w_whole = tiles
        return None, torch.matmul(tile, w_whole)

    _carry, out = for_each_tile(body, (x, w), dims=(0, None), tile_size=TILE, out_dim=0)
    return out


def tiled_gelu_matmul(x, w):
    """Two ops in the body: a pointwise kernel and an extern matmul."""
    _checks(x)

    def body(_carry, tiles):
        tile, w_whole = tiles
        return None, torch.matmul(torch.nn.functional.gelu(tile), w_whole)

    _carry, out = for_each_tile(body, (x, w), dims=(0, None), tile_size=TILE, out_dim=0)
    return out


def tiled_gelu_with_static(x, w):
    """The loop plus a static kernel beside it, whose correction stays whole."""
    return tiled_gelu(x), torch.nn.functional.gelu(w) * 2.0


def tiled_tanh(x):
    """A function no other test compiles, so its kernel and correction region
    are new when the first-launch test starts."""
    _checks(x)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.tanh(tile)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=0)
    return out


# Above 1 MiB a loop correction uploads whole (kMaxPrefixCorrectionBytes in
# csrc/job_plan.h): a partial upload of a larger region measured slower than
# the whole one. The one-op body carries 640 bytes per copy, so 2048 tiles put
# its correction above the bound.
BIG_TILES = 2048
BIG_SPEC = {"min": TILE, "max": BIG_TILES * TILE, "granularity": TILE}


def tiled_tanh_big(x):
    rows = x.shape[0]
    torch._check(rows >= TILE)
    torch._check(rows <= BIG_TILES * TILE)
    torch._check(rows % TILE == 0)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.tanh(tile)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=0)
    return out


# The nested case: an online-softmax attention whose query loop and key loop
# both walk one declared size. Its loop correction is laid out per query
# iteration, each holding every key iteration.
NESTED_MAX_TILES = 8
NESTED_SPEC = {"min": TILE, "max": NESTED_MAX_TILES * TILE, "granularity": TILE}
NESTED_TILES = [NESTED_MAX_TILES, 2, 1, 5, NESTED_MAX_TILES, 3]
SCALE = 1.0 / 8.0


def _online_step(carry, q_t, k_t, v_t):
    m, s, acc = carry
    scores = torch.matmul(q_t, k_t.transpose(0, 1)) * SCALE
    s_max = torch.amax(scores, dim=-1, keepdim=True)
    rescale = torch.exp(-torch.relu(s_max - m))
    m_new = torch.maximum(m, s_max)
    p = torch.exp(scores - m_new)
    return (
        m_new,
        s * rescale + p.sum(dim=-1, keepdim=True),
        acc * rescale + torch.matmul(p, v_t),
    )


def _nested_attention(q, k, v):
    def query_body(_carry, tiles):
        q_t, k_whole, v_whole = tiles

        def key_body(carry, key_tiles):
            k_t, v_t, q_tile = key_tiles
            return _online_step(carry, q_tile, k_t, v_t), None

        init = (
            torch.full((TILE, 1), float("-inf"), dtype=q_t.dtype, device=q_t.device),
            torch.zeros((TILE, 1), dtype=q_t.dtype, device=q_t.device),
            torch.zeros((TILE, COLS), dtype=q_t.dtype, device=q_t.device),
        )
        (m, s, acc), _ = for_each_tile(
            key_body,
            (k_whole, v_whole, q_t),
            dims=(0, 0, None),
            tile_size=TILE,
            init=init,
        )
        return None, acc / s

    return for_each_tile(
        query_body, (q, k, v), dims=(0, None, None), tile_size=TILE, out_dim=0
    )[1]


def tiled_nested_attention(q, k, v):
    rows = q.shape[0]
    torch._check(rows >= TILE)
    torch._check(rows <= NESTED_MAX_TILES * TILE)
    torch._check(rows % TILE == 0)
    torch._check(k.shape[0] == rows)
    torch._check(v.shape[0] == rows)
    return _nested_attention(q, k, v)


def ref_attention(q, k, v):
    scores = torch.matmul(q.float(), k.float().transpose(0, 1)) * SCALE
    return torch.matmul(torch.softmax(scores, dim=-1), v.float())


# A static loop around the declared loop, heads around pages as in a decode
# kernel, and the same two loops the other way round. Each head's weight tile
# multiplies every page tile of the declared tensor.
HEADS = 4
NEST_TILES = [MAX_TILES, 3, 1, 9, MAX_TILES, 2]


def tiled_heads_over_pages(x, w):
    """out[h] = sum over pages k of x[k] * w[h], heads outside, pages inside."""
    _checks(x)

    def head_body(_carry, tiles):
        w_t, x_whole = tiles

        def page_body(acc, page_tiles):
            x_t, w_head = page_tiles
            return acc + x_t * w_head, None

        init = torch.zeros((TILE, COLS), dtype=w_t.dtype, device=w_t.device)
        acc, _ = for_each_tile(
            page_body, (x_whole, w_t), dims=(0, None), tile_size=TILE, init=init
        )
        return None, acc

    _carry, out = for_each_tile(
        head_body, (w, x), dims=(0, None), tile_size=TILE, out_dim=0
    )
    return out


def tiled_pages_over_heads(x, w):
    """out[k] = sum over heads h of x[k] * w[h], pages outside, heads inside."""
    _checks(x)

    def page_body(_carry, tiles):
        x_t, w_whole = tiles

        def head_body(acc, head_tiles):
            w_t, x_page = head_tiles
            return acc + x_page * w_t, None

        init = torch.zeros((TILE, COLS), dtype=x_t.dtype, device=x_t.device)
        acc, _ = for_each_tile(
            head_body, (w_whole, x_t), dims=(0, None), tile_size=TILE, init=init
        )
        return None, acc

    _carry, out = for_each_tile(
        page_body, (x, w), dims=(0, None), tile_size=TILE, out_dim=0
    )
    return out


def tiled_gelu_beside_a_static_loop(x, y):
    """The declared loop and, beside it, a static loop over another tensor of
    as many tiles as the declared loop has candidates."""

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.tanh(tile)

    _carry, beside = for_each_tile(body, (y,), dims=(0,), tile_size=TILE, out_dim=0)
    return tiled_gelu(x), beside


def ref_heads_over_pages(x, w):
    pages = x.view(-1, TILE, COLS).sum(dim=0)
    return (pages.unsqueeze(0) * w.view(HEADS, TILE, COLS)).reshape(-1, COLS)


def ref_pages_over_heads(x, w):
    return (x.view(-1, TILE, COLS) * w.view(HEADS, TILE, COLS).sum(dim=0)).reshape(
        -1, COLS
    )


def static_tanh(x):
    return torch.tanh(x)


def static_gelu(x):
    return torch.nn.functional.gelu(x)


def static_matmul(x, w):
    return torch.matmul(x, w)


def static_gelu_matmul(x, w):
    return torch.matmul(torch.nn.functional.gelu(x), w)


def ref_gelu(host, rows, _w):
    return torch.nn.functional.gelu(host[:rows].float())


def ref_matmul(host, rows, w):
    return torch.matmul(host[:rows].float(), w.float())


def ref_gelu_matmul(host, rows, w):
    return torch.matmul(torch.nn.functional.gelu(host[:rows].float()), w.float())


# An fp16 matmul over 64 terms sits up to about 0.12 from the fp32 reference on
# outputs near 40 (measured), so the CPU comparison is a sanity bound and the
# exact check is against the static device kernel.
MATMUL_ATOL = 0.25
# The head and page nests add up to 32 fp16 products one after the other, which
# drifts from the fp32 reference by about as much.
NEST_ATOL = 0.25
# Launches queued without a read-back in between, the maximum among them.
QUEUED_TILES = [3, 9, 1, MAX_TILES, 2, 5]


def _fresh_declared(rows, seed):
    """A new host tensor, declared at the maximum and resized to ``rows``."""
    generator = torch.Generator().manual_seed(seed)
    host = torch.randn(MAX_ROWS, COLS, dtype=torch.float16, generator=generator)
    on_device = host.to(DEVICE_NAME, dynamic={0: SPEC})
    on_device.resize_((rows, COLS))
    return host, on_device


def _delta(before, after):
    return {key: after[key] - before[key] for key in before}


def _launch_counted(fn, *args):
    """One launch of ``fn`` and the counters' change over that launch alone.

    The counters move inside the launch call, so the change holds the launched
    kernel's correction steps and none of the reference launches around it.
    """
    before = _correction_upload_stats()
    out = fn(*args)
    return out, _delta(before, _correction_upload_stats())


def _total(launches):
    """The counters summed over a sequence of ``(count, change)`` launches."""
    keys = ("launches", "prefixed", "bytes_full", "bytes_sent")
    return {key: sum(delta[key] for _count, delta in launches) for key in keys}


class TestCorrectionUploadFollowsTheCount(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        # The static reference kernel recompiles once per distinct size. Patched
        # for this test only, so nothing that runs next in the process sees it.
        limit = (
            "recompile_limit"
            if hasattr(torch._dynamo.config, "recompile_limit")
            else "cache_size_limit"
        )
        self.enterContext(torch._dynamo.config.patch({limit: 64}))
        self.w = torch.randn(
            COLS, COLS, dtype=torch.float16, generator=torch.Generator().manual_seed(7)
        )

    def _assert_cut_to_the_count(self, launches, max_tiles):
        """Every launch left out one copy per iteration it did not run.

        ``bytes_full - bytes_sent`` of a launch is what its cut corrections did
        not upload. With the address table and the first n copies sent, that is
        the other ``max - n`` copies, so it is a whole number of bytes per idle
        iteration, the same at every count, and nothing at the maximum. A cut
        of one copy more or fewer breaks the proportion.
        """
        per_idle_iteration = set()
        for count, delta in launches:
            left_out = delta["bytes_full"] - delta["bytes_sent"]
            idle = max_tiles - count
            if idle == 0:
                self.assertEqual(
                    (delta["prefixed"], left_out), (0, 0), "cut at the maximum"
                )
                continue
            self.assertGreater(delta["prefixed"], 0, f"no cut at {count} tiles")
            self.assertEqual(
                left_out % idle, 0, f"{left_out} bytes left out at {count} tiles"
            )
            per_idle_iteration.add(left_out // idle)
        self.assertEqual(len(per_idle_iteration), 1, per_idle_iteration)
        (copy_bytes,) = per_idle_iteration
        self.assertGreater(copy_bytes, 0)
        self.assertEqual(copy_bytes % 128, 0, "a copy is a whole number of sticks")

    def _assert_whole(self, launches):
        for count, delta in launches:
            self.assertEqual(delta["prefixed"], 0, f"cut at {count} tiles")
            self.assertEqual(delta["bytes_sent"], delta["bytes_full"])

    def _launch(
        self, fn, static_fn, ref, with_w, static_ref=None, atol=ATOL, tiles=TILES
    ):
        """Run ``fn`` on a fresh declared tensor at each count of ``tiles``.

        Every output is checked against ``static_fn`` compiled static at that
        size (exactly) and against the CPU, and the bytes every launch uploaded
        against its count. Returns the launches as ``(count, counters' change
        over the declared kernel's launch)``.
        """
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        static = torch.compile(
            static_fn, backend="inductor", fullgraph=True, dynamic=False
        )
        w_dev = self.w.to(DEVICE_NAME) if with_w else None
        launches = []
        for step, count in enumerate(tiles):
            rows = count * TILE
            host, on_device = _fresh_declared(rows, seed=1000 + step)
            args = (on_device, w_dev) if with_w else (on_device,)
            out, delta = _launch_counted(compiled, *args)
            launches.append((count, delta))
            if static_ref is not None:
                out, static_out = out
                torch.testing.assert_close(
                    static_out.cpu().float(), static_ref(self.w), atol=ATOL, rtol=RTOL
                )
            plain = host[:rows].to(DEVICE_NAME)
            expected = static(plain, w_dev) if with_w else static(plain)
            if static_ref is not None:
                expected = expected[0]
            # Exactly what the same computation gives as a static kernel at this
            # size: the cut upload changes nothing the device reads.
            self.assertTrue(
                torch.equal(out.cpu(), expected.cpu()),
                f"step {step} at {count} tiles differs from the static kernel",
            )
            torch.testing.assert_close(
                out.cpu().float(),
                ref(host, rows, self.w),
                atol=atol,
                rtol=RTOL,
                msg=f"step {step} at {count} tiles",
            )
        torch.spyre.synchronize()
        self._assert_cut_to_the_count(launches, MAX_TILES)
        return launches

    def test_a_fresh_kernel_launched_first_below_the_maximum(self):
        # The other sequences start at the maximum, so a launch below it always
        # follows one that wrote every copy. Here the first launches leave most
        # of the region as it was before the kernel ever ran.
        self._launch(
            tiled_tanh,
            static_tanh,
            lambda host, rows, _w: torch.tanh(host[:rows].float()),
            with_w=False,
            tiles=TILES_FIRST_BELOW_MAX,
        )

    def test_nested_loops_over_one_declared_size(self):
        # Query and key loops share the one dimension argument, so the gate
        # cuts the upload to the query iterations that run, each with every key
        # iteration it holds.
        compiled = torch.compile(
            tiled_nested_attention, backend="inductor", fullgraph=True
        )
        # The same function compiled for each size. Without fullgraph a static
        # compile of these nested loops fails with DataDependentOutputException.
        static = torch.compile(
            tiled_nested_attention, backend="inductor", fullgraph=True, dynamic=False
        )
        launches = []
        for step, count in enumerate(NESTED_TILES):
            rows = count * TILE
            generator = torch.Generator().manual_seed(2000 + step)
            hosts = [
                torch.randn(
                    NESTED_MAX_TILES * TILE,
                    COLS,
                    dtype=torch.float16,
                    generator=generator,
                )
                for _ in range(3)
            ]
            declared = [h.to(DEVICE_NAME, dynamic={0: NESTED_SPEC}) for h in hosts]
            for t in declared:
                t.resize_((rows, COLS))
            out, delta = _launch_counted(compiled, *declared)
            launches.append((count, delta))
            expected = static(*[h[:rows].to(DEVICE_NAME) for h in hosts])
            self.assertTrue(
                torch.equal(out.cpu(), expected.cpu()),
                f"step {step} at {count} tiles differs from the static kernel",
            )
            torch.testing.assert_close(
                out.cpu().float(),
                ref_attention(*[h[:rows] for h in hosts]),
                atol=2e-2,
                rtol=RTOL,
                msg=f"step {step} at {count} tiles",
            )
        torch.spyre.synchronize()
        self._assert_cut_to_the_count(launches, NESTED_MAX_TILES)

    def test_a_correction_above_the_bound_uploads_whole(self):
        with spyre_config.patch({"max_buckets": BIG_TILES}):
            compiled = torch.compile(tiled_tanh_big, backend="inductor", fullgraph=True)
            before = _correction_upload_stats()
            for step, count in enumerate((2, 5)):
                rows = count * TILE
                host = torch.randn(
                    BIG_TILES * TILE,
                    COLS,
                    dtype=torch.float16,
                    generator=torch.Generator().manual_seed(3000 + step),
                )
                on_device = host.to(DEVICE_NAME, dynamic={0: BIG_SPEC})
                on_device.resize_((rows, COLS))
                out = compiled(on_device)
                torch.testing.assert_close(
                    out.cpu().float(),
                    torch.tanh(host[:rows].float()),
                    atol=ATOL,
                    rtol=RTOL,
                    msg=f"step {step} at {count} tiles",
                )
            torch.spyre.synchronize()
        delta = _delta(before, _correction_upload_stats())
        # The correction really is above the bound, and nothing was cut.
        self.assertGreater(delta["bytes_full"], delta["launches"] * (1 << 20))
        self.assertEqual(delta["prefixed"], 0)
        self.assertEqual(delta["bytes_sent"], delta["bytes_full"])

    def test_one_op_body(self):
        launches = self._launch(tiled_gelu, static_gelu, ref_gelu, with_w=False)
        # One loop has one correction step, cut at every launch below the
        # maximum.
        self.assertEqual(_total(launches)["prefixed"], BELOW_MAX)

    def test_two_op_body_shares_one_cut_loop_step(self):
        launches = self._launch(
            tiled_gelu_matmul,
            static_gelu_matmul,
            ref_gelu_matmul,
            with_w=True,
            atol=MATMUL_ATOL,
        )
        # A pointwise kernel and an extern matmul inside one loop share one
        # correction step, so the launches below the maximum cut as many steps
        # as the one-op body's do.
        self.assertEqual(_total(launches)["prefixed"], BELOW_MAX)

    def test_matmul_body(self):
        self._launch(
            tiled_matmul, static_matmul, ref_matmul, with_w=True, atol=MATMUL_ATOL
        )

    def test_a_static_kernel_beside_the_loop_stays_whole(self):
        launches = self._launch(
            tiled_gelu_with_static,
            lambda x, w: (static_gelu(x), torch.nn.functional.gelu(w) * 2.0),
            ref_gelu,
            with_w=True,
            static_ref=lambda w: torch.nn.functional.gelu(w.float()) * 2.0,
        )
        # Every launch carries the loop's correction step and the static
        # kernel's own, and only the loop's is ever cut.
        for count, delta in launches:
            self.assertGreater(delta["launches"], 1)
            self.assertEqual(delta["prefixed"], int(count < MAX_TILES))

    def test_a_static_loop_beside_the_declared_loop_stays_whole(self):
        # With backend unrolling off the static loop is a loop of its own with
        # one copy per trip, as many as the declared loop has candidates, so
        # its correction has the very layout the gate looks for. Only its
        # symbol definitions tell the two apart: they do not read the dimension.
        launches = []
        with spyre_config.patch({"backend_loop_unroll": False}):
            compiled = torch.compile(
                tiled_gelu_beside_a_static_loop, backend="inductor", fullgraph=True
            )
            static = torch.compile(
                tiled_gelu_beside_a_static_loop,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
            )
            for step, count in enumerate(NEST_TILES):
                rows = count * TILE
                host, on_device = _fresh_declared(rows, seed=7000 + step)
                # A new tensor under the static loop at every launch, so a
                # stale copy of its correction would point at the previous one.
                beside = torch.randn(
                    MAX_ROWS,
                    COLS,
                    dtype=torch.float16,
                    generator=torch.Generator().manual_seed(7500 + step),
                )
                beside_dev = beside.to(DEVICE_NAME)
                (out, beside_out), delta = _launch_counted(
                    compiled, on_device, beside_dev
                )
                launches.append((count, delta))
                expected, beside_expected = static(
                    host[:rows].to(DEVICE_NAME), beside_dev
                )
                self.assertTrue(
                    torch.equal(out.cpu(), expected.cpu()),
                    f"step {step} at {count} tiles differs from the static kernel",
                )
                self.assertTrue(
                    torch.equal(beside_out.cpu(), beside_expected.cpu()),
                    f"step {step}: the static loop differs from the static kernel",
                )
                torch.testing.assert_close(
                    beside_out.cpu().float(),
                    torch.tanh(beside.float()),
                    atol=ATOL,
                    rtol=RTOL,
                    msg=f"step {step}: the static loop",
                )
            torch.spyre.synchronize()
        for count, delta in launches:
            self.assertEqual(delta["prefixed"], int(count < MAX_TILES))
        self._assert_cut_to_the_count(launches, MAX_TILES)

    def test_queued_launches_each_read_their_own_prefix(self):
        # Launches queued one behind the other with no read-back in between:
        # each cut upload is staged in a buffer of its own and ordered before
        # its own compute, so every launch still reads its own copies.
        compiled = torch.compile(tiled_gelu, backend="inductor", fullgraph=True)
        static = torch.compile(
            static_gelu, backend="inductor", fullgraph=True, dynamic=False
        )
        queued = []
        for step, count in enumerate(QUEUED_TILES):
            host, on_device = _fresh_declared(count * TILE, seed=8000 + step)
            queued.append((count, host, on_device, compiled(on_device)))
        for step, (count, host, _on_device, out) in enumerate(queued):
            expected = static(host[: count * TILE].to(DEVICE_NAME))
            self.assertTrue(
                torch.equal(out.cpu(), expected.cpu()),
                f"queued launch {step} at {count} tiles differs from the static kernel",
            )

    def _launch_nest(self, fn, ref, unroll):
        """Launch a nest of a static head loop and the declared page loop
        under the given backend unrolling, check every launch against the same
        function compiled static and against the CPU, and return the
        launches."""
        w = torch.randn(
            HEADS * TILE,
            COLS,
            dtype=torch.float16,
            generator=torch.Generator().manual_seed(11),
        )
        launches = []
        with spyre_config.patch({"backend_loop_unroll": unroll}):
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            static = torch.compile(
                fn, backend="inductor", fullgraph=True, dynamic=False
            )
            w_dev = w.to(DEVICE_NAME)
            for step, count in enumerate(NEST_TILES):
                rows = count * TILE
                host, on_device = _fresh_declared(rows, seed=4000 + step)
                out, delta = _launch_counted(compiled, on_device, w_dev)
                launches.append((count, delta))
                expected = static(host[:rows].to(DEVICE_NAME), w_dev)
                self.assertTrue(
                    torch.equal(out.cpu(), expected.cpu()),
                    f"step {step} at {count} tiles differs from the static kernel",
                )
                torch.testing.assert_close(
                    out.cpu().float(),
                    ref(host[:rows].float(), w.float()),
                    atol=NEST_ATOL,
                    rtol=RTOL,
                    msg=f"step {step} at {count} tiles",
                )
            torch.spyre.synchronize()
        return launches

    def _assert_cut_by_the_layout(self, launches, max_tiles):
        """Every launch below the maximum was cut from the backend's layout."""
        if WHOLE_WITH_THE_LAUNCH:
            self._assert_whole(launches)
            return
        for count, delta in launches:
            if count == max_tiles:
                continue
            self.assertGreater(delta["from_layout"], 0, f"no cut at {count} tiles")
            self.assertEqual(delta["from_layout"], delta["prefixed"])
            self.assertLess(delta["bytes_sent"], delta["bytes_full"])

    def test_a_static_outer_loop_unrolled(self):
        # A static loop around the declared loop. Today the backend unrolls it
        # and every head has a correction of its own, but that is the backend's
        # choice, so the compiler leaves the dimension unmarked. Without the
        # backend's layout nothing is cut. With it each head's correction is
        # cut to its own pages, and the values are those of the static kernel.
        launches = self._launch_nest(
            tiled_heads_over_pages, ref_heads_over_pages, unroll=True
        )
        if _correction_layout_supported():
            self._assert_cut_by_the_layout(launches, MAX_TILES)
        else:
            self._assert_whole(launches)

    def test_a_static_outer_loop_kept(self):
        # With backend unrolling off the head loop stays a loop around the page
        # loop, one correction holds every head's pages with the heads
        # outermost, and its first n copies are not the ones n pages read. A cut
        # to the first n copies gives wrong values, so without the backend's
        # layout this stays whole. The layout says where the last copy read is,
        # (heads - 1) * max pages + n, and the upload stops there.
        launches = self._launch_nest(
            tiled_heads_over_pages, ref_heads_over_pages, unroll=False
        )
        if _correction_layout_supported():
            self._assert_cut_by_the_layout(launches, MAX_TILES)
        else:
            self._assert_whole(launches)

    def test_a_static_inner_loop_kept_is_still_cut(self):
        # A loop below the declared loop only makes each page's copy bigger.
        # Here the head loop is kept as a loop inside the page loop, and the
        # pages stay the outermost index of the copies.
        self._assert_cut_to_the_count(
            self._launch_nest(
                tiled_pages_over_heads, ref_pages_over_heads, unroll=False
            ),
            MAX_TILES,
        )


def tiled_two_dims(x, y):
    """A loop over each of two tensors declared apart, in one kernel."""
    _checks(x)
    _checks(y)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.nn.functional.gelu(tile)

    a = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=0)[1]
    b = for_each_tile(body, (y,), dims=(0,), tile_size=TILE, out_dim=0)[1]
    return a, b


WIDE_TILE = 2 * TILE
WIDE_SPEC = {"min": WIDE_TILE, "max": MAX_ROWS, "granularity": WIDE_TILE}


def tiled_two_tile_sizes(x):
    """Two loops over one declared dimension, tiles of 64 and 128 rows."""
    rows = x.shape[0]
    torch._check(rows >= WIDE_TILE)
    torch._check(rows <= MAX_ROWS)
    torch._check(rows % WIDE_TILE == 0)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.nn.functional.gelu(tile)

    a = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=0)[1]
    b = for_each_tile(body, (x,), dims=(0,), tile_size=WIDE_TILE, out_dim=0)[1]
    return a, b


def tiled_cross_attention(q, k, v):
    """Query tiles of one declared tensor over key tiles of another."""
    for t in (q, k):
        torch._check(t.shape[0] >= TILE)
        torch._check(t.shape[0] <= NESTED_MAX_TILES * TILE)
        torch._check(t.shape[0] % TILE == 0)
    torch._check(v.shape[0] == k.shape[0])
    return _nested_attention(q, k, v)


@unittest.skipUnless(
    _correction_layout_supported(),
    "this DeepTools does not record a loop correction's copy layout (issue 5016)",
)
class TestTheUploadFollowsTheBackendLayout(unittest.TestCase):
    """Loop nests the compiler's own gate leaves whole, cut from the layout.

    The compiler's gate cuts only one declared dimension, enclosed by no other
    loop, with one tile size. The layout the backend records holds the levels
    of any nest, and the upload stops at the last copy the launch's trip counts
    reach, where the host stops filling. Every step is checked against the
    same function compiled static at that size, exactly. Where a correction
    goes with its compute launch nothing is cut, the host still fills only the
    copies read, and the values are checked the same.
    """

    def setUp(self):
        torch._dynamo.reset()
        limit = (
            "recompile_limit"
            if hasattr(torch._dynamo.config, "recompile_limit")
            else "cache_size_limit"
        )
        self.enterContext(torch._dynamo.config.patch({limit: 64}))

    def _run(self, fn, specs, steps):
        """Run ``fn`` on fresh declared tensors at each step's row counts."""
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        static = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
        cut = 0
        for step, rows in enumerate(steps):
            hosts = [
                torch.randn(
                    n,
                    COLS,
                    dtype=torch.float16,
                    generator=torch.Generator().manual_seed(6000 + 10 * step + i),
                )
                for i, n in enumerate(rows)
            ]
            declared = [h.to(DEVICE_NAME, dynamic={0: s}) for h, s in zip(hosts, specs)]
            outs, delta = _launch_counted(compiled, *declared)
            expected = static(*[h.to(DEVICE_NAME) for h in hosts])
            for out, exp in zip(
                outs if isinstance(outs, tuple) else (outs,),
                expected if isinstance(expected, tuple) else (expected,),
            ):
                self.assertTrue(
                    torch.equal(out.cpu(), exp.cpu()),
                    f"step {step} at {rows} rows differs from the static kernel",
                )
            at_max = all(n == s["max"] for n, s in zip(rows, specs))
            if WHOLE_WITH_THE_LAUNCH:
                self.assertEqual(delta["prefixed"], 0, f"cut at {rows} rows")
                self.assertEqual(delta["bytes_sent"], delta["bytes_full"])
            elif not at_max:
                self.assertGreater(delta["from_layout"], 0, f"no cut at {rows} rows")
                self.assertLess(delta["bytes_sent"], delta["bytes_full"])
                cut += 1
        torch.spyre.synchronize()
        if not WHOLE_WITH_THE_LAUNCH:
            self.assertGreater(cut, 0)

    def test_two_declared_dimensions(self):
        # Unequal sizes first: two equal sizes at the first trace would share
        # one symbol.
        steps = [
            (4 * TILE, TILE),
            (MAX_ROWS, MAX_ROWS),
            (TILE, 9 * TILE),
            (2 * TILE, 2 * TILE),
            (MAX_ROWS, 3 * TILE),
            (TILE, TILE),
        ]
        self._run(tiled_two_dims, (SPEC, SPEC), steps)

    def test_two_tile_sizes_on_one_dimension(self):
        steps = [
            (MAX_ROWS,),
            (2 * WIDE_TILE,),
            (WIDE_TILE,),
            (9 * WIDE_TILE,),
            (MAX_ROWS,),
            (WIDE_TILE,),
        ]
        self._run(tiled_two_tile_sizes, (WIDE_SPEC,), steps)

    def test_nested_loops_over_two_declared_dimensions(self):
        nested = {"min": TILE, "max": NESTED_MAX_TILES * TILE, "granularity": TILE}
        top = NESTED_MAX_TILES * TILE
        steps = [
            (2 * TILE, 3 * TILE, 3 * TILE),
            (top, top, top),
            (TILE, TILE, TILE),
            (top, TILE, TILE),
            (TILE, top, top),
        ]
        self._run(tiled_cross_attention, (nested, nested, nested), steps)


class TestTheGateReadsTheMetadata(unittest.TestCase):
    """Host only: which input slots a correction's definitions read."""

    def test_the_loop_step_reads_the_dimension_slot(self):
        # The shape of the loop correction's metadata on a declared kernel:
        # two address slots and the dimension slot, read once by the trip-count
        # definition.
        hcm = {
            "vdci": {
                "inputSym_": [-3, -4, -78],
                "variableDefs_": [
                    ["V-143", -9, "448", "128", "1", "V-3"],
                    ["V-142", -9, "448", "128", "1", "V-4"],
                    ["V-138", -19, "V-78", "256"],
                ],
            }
        }
        self.assertEqual(_correction_reads_inputs(json.dumps(hcm)), [True, True, True])

    def test_a_step_that_reads_addresses_only(self):
        hcm = {
            "vdci": {
                "inputSym_": [-3, -4, -78],
                "variableDefs_": [["V-120", -9, "64", "128", "1", "V-3"]],
            }
        }
        self.assertEqual(
            _correction_reads_inputs(json.dumps(hcm)), [True, False, False]
        )

    def test_metadata_without_the_fields_gives_nothing(self):
        for hcm in ({}, {"vdci": {}}, {"vdci": {"inputSym_": [-3]}}):
            self.assertEqual(_correction_reads_inputs(json.dumps(hcm)), [])

    def test_a_string_symbol_is_matched_as_written(self):
        hcm = {"vdci": {"inputSym_": ["V-5"], "variableDefs_": [["V-9", -5, "V-5"]]}}
        self.assertEqual(_correction_reads_inputs(json.dumps(hcm)), [True])

    def test_a_symbol_is_matched_whole(self):
        # Ids share prefixes (-7 and -78): an operand names one symbol only.
        hcm = {
            "vdci": {
                "inputSym_": [-7, -78],
                "variableDefs_": [["V-90", -19, "V-78", "256"]],
            }
        }
        self.assertEqual(_correction_reads_inputs(json.dumps(hcm)), [False, True])

    def test_the_defined_symbol_is_not_a_read(self):
        # A definition is ["V<sym>", <op>, operands...]: element 0 is the symbol
        # it defines, so only V-3 is read here, not V-4.
        hcm = {
            "vdci": {
                "inputSym_": [-3, -4],
                "variableDefs_": [["V-4", -9, "64", "128", "1", "V-3"]],
            }
        }
        self.assertEqual(_correction_reads_inputs(json.dumps(hcm)), [True, False])


S = sympy.Symbol("s0", integer=True, positive=True)
T = sympy.Symbol("s1", integer=True, positive=True)


def _declared(*body, sym=S):
    return LoopSpec(
        count=FloorDiv(sym, TILE),
        body=list(body),
        count_symbol_bounds={str(sym): (MAX_ROWS, TILE)},
        count_symbol_sources={str(sym): (0, 0)},
    )


def _declared_tile(tile, *body, sym=S):
    return LoopSpec(
        count=FloorDiv(sym, tile),
        body=list(body),
        count_symbol_bounds={str(sym): (MAX_ROWS, tile)},
        count_symbol_sources={str(sym): (0, 0)},
    )


def _static(*body, count=HEADS):
    return LoopSpec(count=sympy.Integer(count), body=list(body))


def _device_read(*body):
    return LoopSpec(
        count=sympy.Integer(8),
        body=list(body),
        count_from_buffer=CountSource(pool_offset=0, max_value=8),
    )


class TestTheMarkFollowsTheLoopNest(unittest.TestCase):
    """Host only: which loop dimensions the compiler marks for the cut."""

    def test_a_loop_with_nothing_around_it(self):
        self.assertEqual(_outermost_loop_dims([_declared()]), {"s0"})

    def test_a_static_loop_around_it(self):
        # Whatever the backend does with the static loop, unroll it or keep it.
        self.assertEqual(_outermost_loop_dims([_static(_declared())]), set())
        self.assertEqual(_outermost_loop_dims([_static(_declared(), count=1)]), set())

    def test_a_static_loop_inside_it(self):
        self.assertEqual(_outermost_loop_dims([_declared(_static())]), {"s0"})

    def test_loops_nested_over_one_dimension(self):
        self.assertEqual(_outermost_loop_dims([_declared(_declared())]), {"s0"})
        # Only the loops above the outermost loop over the dimension count.
        self.assertEqual(
            _outermost_loop_dims([_declared(_static(_declared()))]), {"s0"}
        )
        self.assertEqual(
            _outermost_loop_dims([_static(_declared(_static(_declared())))]), set()
        )

    def test_a_count_read_from_device_memory(self):
        self.assertEqual(_outermost_loop_dims([_device_read(_declared())]), set())
        self.assertEqual(_outermost_loop_dims([_declared(_device_read())]), {"s0"})

    def test_another_declared_loop_around_it(self):
        self.assertEqual(
            _outermost_loop_dims([_declared(_declared(sym=S), sym=T)]), {"s1"}
        )

    def test_one_enclosed_loop_unmarks_the_dimension_everywhere(self):
        # The bundle has one parameter per dimension, so one loop under another
        # loop unmarks every loop over that dimension.
        self.assertEqual(
            _outermost_loop_dims([_declared(), _static(_declared())]), set()
        )
        self.assertEqual(
            _outermost_loop_dims([_declared(), _static(), _declared()]), {"s0"}
        )

    def test_every_loop_above_counts_not_only_the_nearest_or_the_first(self):
        self.assertEqual(
            _outermost_loop_dims([_device_read(_static(_declared()))]), set()
        )
        self.assertEqual(
            _outermost_loop_dims([_static(_device_read(_declared()))]), set()
        )
        self.assertEqual(
            _outermost_loop_dims([_declared(_static(_device_read()))]), {"s0"}
        )

    def test_the_mark_after_the_generated_source_reload(self):
        # Specs reach generate_bundle again through the generated source, where
        # a count comes back in another spelling (floor(s0/64) for s0//64).
        # Through the functions codegen uses, as test_count_symbol_bounds.py.
        namespace = {
            "LoopSpec": LoopSpec,
            "CountSource": CountSource,
            "sympify": sympy.sympify,
        }
        for specs, marked in (
            ([_declared(_static())], {"s0"}),
            ([_declared(_device_read())], {"s0"}),
            ([_static(_declared())], set()),
            ([_device_read(_declared())], set()),
        ):
            buffer = IndentedBuffer()
            _codegen_op_spec_list(specs, buffer, _sympy_literal)
            reloaded = eval(f"[{buffer.getvalue()}]", namespace)  # noqa: S307
            self.assertEqual(_outermost_loop_dims(reloaded), marked, buffer.getvalue())
        # A tile size of 1 leaves the bare symbol as the count.
        self.assertEqual(_outermost_loop_dims([LoopSpec(count=S, body=[])]), {"s0"})


def _op():
    """A stub body op: compile_op_spec is mocked, so its content is unused."""
    return OpSpec(
        op="gelu", is_reduction=False, iteration_space={}, args=[], op_info={}
    )


class TestTheBundleSetsTheMark(unittest.TestCase):
    """Host only: generate_bundle puts the mark on the loop dimension it returns."""

    def _loop_dimension(self, specs, ops):
        # compile_op_spec is mocked as in test_symbolic_loop_bundle.py, and is
        # called twice per OpSpec.
        entry = (
            {
                "0_fused_test": {
                    "numCoresUsed_": 1,
                    "dscs_": [{"op": {"dimToSymbolMapping_": {}, "scheduleTree_": []}}],
                }
            },
            [0],
            [],
            [SymbolKind.kernel(0)],
        )
        with (
            tempfile.TemporaryDirectory() as output_dir,
            patch(
                "torch_spyre._inductor.codegen.bundle.compile_op_spec",
                side_effect=[entry] * (2 * ops),
            ),
        ):
            kinds = generate_bundle("test", output_dir, specs)
        (loop_dimension,) = [kind for kind in kinds if kind.is_loop_dimension]
        return loop_dimension

    def test_a_loop_with_nothing_around_it_is_marked(self):
        self.assertTrue(self._loop_dimension([_declared(_op())], 1).outermost_loop)

    def test_a_loop_inside_a_static_loop_is_not_marked(self):
        nest = [_static(_declared(_op()))]
        # The mark does not follow the backend's unroll setting.
        for unroll in (True, False):
            with spyre_config.patch({"backend_loop_unroll": unroll}):
                self.assertFalse(self._loop_dimension(nest, 1).outermost_loop)

    def test_loops_with_different_tile_sizes_are_not_marked(self):
        # The cut assumes one step per dimension. With two, the parameter
        # declares their lcm, and the correction is uploaded whole.
        larger = 2 * TILE
        for nest in (
            [_declared(_op()), _declared_tile(larger, _op())],
            [_declared_tile(larger, _op(), _declared(_op()))],
            [_declared(_op(), _declared_tile(larger, _op()))],
        ):
            loop_dimension = self._loop_dimension(nest, 2)
            self.assertEqual(loop_dimension.granularity, larger)
            self.assertFalse(loop_dimension.outermost_loop)

    def test_loops_with_one_tile_size_stay_marked(self):
        nest = [_declared(_op(), _declared(_op()))]
        self.assertTrue(self._loop_dimension(nest, 2).outermost_loop)


class TestTheMarkReachesTheLaunch(unittest.TestCase):
    """Host only: the mark survives the kernel cache and reaches the payload."""

    def _loop_dimension(self, marked):
        return SymbolKind.loop_dimension(
            granularity=TILE,
            max_value=MAX_ROWS,
            pytorch_sym="s0",
            arg_index=0,
            dim_index=0,
            outermost_loop=marked,
        )

    def test_the_kernel_cache_round_trip(self):
        kinds = [
            SymbolKind.kernel(0),
            self._loop_dimension(True),
            self._loop_dimension(False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            save_symbol_kinds(tmp, kinds)
            loaded = load_symbol_kinds(tmp)
        self.assertEqual(loaded, kinds)
        self.assertIs(loaded[1].outermost_loop, True)
        self.assertIs(loaded[2].outermost_loop, False)

    def test_an_entry_saved_without_the_mark_loads_unmarked(self):
        entry = dataclasses.asdict(self._loop_dimension(True))
        del entry["outermost_loop"]
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, _SYMBOL_KINDS_FILE), "w") as f:
                json.dump([entry], f)
            (loaded,) = load_symbol_kinds(tmp)
        self.assertFalse(loaded.outermost_loop)

    def test_the_payload_carries_the_mark(self):
        for marked in (True, False):
            arg = _symbolic_arg(self._loop_dimension(marked), 0)
            self.assertEqual(arg.kind, SymbolicArgKind.kDimension)
            self.assertIs(arg.outermost_loop, marked)
        bare = SymbolicArg(kind=SymbolicArgKind.kDimension, tensor_id=0, dim_index=0)
        self.assertFalse(bare.outermost_loop)


if __name__ == "__main__":
    unittest.main()
