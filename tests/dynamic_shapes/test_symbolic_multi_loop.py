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

"""More than one ``for_each_tile`` loop over one declared dimension, on device.

test_symbolic_loop_e2e.py covers ONE symbolic loop. This file covers a graph
or kernel that holds several.

* ``TestMultiLoop``: loops over a declared dimension, with one tile size or
  with different tile sizes (one after the other, in either order, or
  nested), and one compiled graph serves every legal size with correct values.
* ``TestCompileRefusals``: an op over the declared dimension outside a loop, a
  missing
  declaration, an undeclared operand and a tile size that does not divide the
  granularity are refused.
* ``TestHostRefusals``: a refused ``resize_`` leaves the tensor usable.
"""

import os
import unittest

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed, TorchRuntimeError, Unsupported
from torch._dynamo.utils import counters
from torch._inductor.exc import InductorError
from torch._inductor.utils import fresh_cache

import torch_spyre  # noqa: F401  registers the "spyre" device
import torch_spyre._inductor.config as spyre_config
from torch_spyre._C import get_spyre_tensor_layout
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.constants import DEVICE_NAME
from torch_spyre.execution.kernel_cache import get_cache_root_dir

ROWS = 256
COLS = 64
TILE = 64
BIG_TILE = 128
MIN_ROWS = TILE
MAX_ROWS = 512
SPEC = {"min": MIN_ROWS, "max": MAX_ROWS, "granularity": TILE}
# Granularity BIG_TILE: both TILE and BIG_TILE divide it.
BIG_SPEC = {"min": BIG_TILE, "max": MAX_ROWS, "granularity": BIG_TILE}
# Compile size first, then the minimum, the maximum, above and below the
# compile size.
SIZES = [ROWS, MIN_ROWS, MAX_ROWS, 448, 192]
# The same order for BIG_SPEC, whose sizes are multiples of BIG_TILE.
BIG_SIZES = [ROWS, BIG_TILE, MAX_ROWS, 384]

ATOL = 1e-2
RTOL = 1e-2

# Message fragments of the check that raises each refusal, so a test fails if
# the refusal moves to a different check.
OUTSIDE_LOOP_MSG = r"outside any for_each_tile"
NO_DECLARATION_MSG = (
    r"for_each_tile trip count .* depends on .* "
    r"which no tensor\.to\(\"spyre\", dynamic=\.\.\.\) declaration covers"
)
UNDECLARED_OPERAND_MSG = (
    r"symbol\(s\) .* are declared with tensor\.to\(\"spyre\", "
    r"dynamic=\.\.\.\) on one graph input and undeclared on another "
    r"that shares the symbol"
)


def _declare(x, spec=SPEC):
    return x.to(DEVICE_NAME, dynamic={0: spec})


def _check_range(rows, tile=TILE, lo=MIN_ROWS, hi=MAX_ROWS):
    torch._check(rows >= lo)
    torch._check(rows <= hi)
    torch._check(rows % tile == 0)


def _map_loop(x, fn, tile=TILE):
    """One map-mode ``for_each_tile`` over dim 0 of ``x``."""

    def body(_carry, tiles):
        (t,) = tiles
        return None, fn(t)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=tile, out_dim=0)
    return out


def _kernel_cache_entries():
    root = get_cache_root_dir()
    return sum(os.path.isdir(os.path.join(root, d)) for d in os.listdir(root))


# --- functions under test ---------------------------------------------------


def sibling_loops(x):
    """Two loops one after the other over the same declared dim, same G."""
    _check_range(x.shape[0])
    y = _map_loop(x, torch.nn.functional.gelu)
    return _map_loop(y, lambda t: t * 2.0)


def sibling_loops_with_residual(x):
    """The second loop also reads the original tensor: two operands, one dim."""
    _check_range(x.shape[0])
    y = _map_loop(x, torch.nn.functional.gelu)

    def body(_carry, tiles):
        a, b = tiles
        return None, a + b

    _carry, out = for_each_tile(body, (y, x), dims=(0, 0), tile_size=TILE, out_dim=0)
    return out


# The nested test needs two sticks of columns so the inner tile is a whole
# stick. A sub-stick inner tile (e.g. 32 of 64) is a known gap, see
# test_for_each_tile_e2e.py::test_nested_add_outer_row_inner_col_small.
WIDE_COLS = 128
INNER_TILE = 64


def nested_symbolic_outer_static_inner(x):
    """Outer loop over the declared dim, inner loop over the static column dim."""
    _check_range(x.shape[0])
    inner_tile = INNER_TILE

    def outer_body(_carry, tiles):
        (row_tile,) = tiles

        def inner_body(_c, inner):
            (col_tile,) = inner
            return None, torch.nn.functional.gelu(col_tile)

        _c, row_out = for_each_tile(
            inner_body, (row_tile,), dims=(1,), tile_size=inner_tile, out_dim=1
        )
        return None, row_out

    _carry, out = for_each_tile(outer_body, (x,), dims=(0,), tile_size=TILE, out_dim=0)
    return out


def carry_over_declared_dim(x):
    """Reduction mode: accumulate every tile into one (TILE, COLS) carry."""
    _check_range(x.shape[0])

    def body(carry, tiles):
        (t,) = tiles
        return carry + t, None

    init = torch.zeros(TILE, COLS, dtype=x.dtype, device=x.device)
    final, _out = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, init=init)
    return final


def tile_sizes_differ(x):
    """Two loops over one dim with tile sizes TILE, then BIG_TILE."""
    _check_range(x.shape[0], tile=BIG_TILE, lo=BIG_TILE)
    y = _map_loop(x, torch.nn.functional.gelu, tile=TILE)
    return _map_loop(y, lambda t: t * 2.0, tile=BIG_TILE)


def tile_sizes_shrink(x):
    """Two loops over one dim with tile sizes BIG_TILE, then TILE."""
    _check_range(x.shape[0], tile=BIG_TILE, lo=BIG_TILE)
    y = _map_loop(x, torch.nn.functional.gelu, tile=BIG_TILE)
    return _map_loop(y, lambda t: t * 2.0, tile=TILE)


def tile_sizes_shrink_then_grow(x):
    """Three loops over one dim with tile sizes BIG_TILE, TILE, BIG_TILE."""
    _check_range(x.shape[0], tile=BIG_TILE, lo=BIG_TILE)
    y = _map_loop(x, torch.nn.functional.gelu, tile=BIG_TILE)
    z = _map_loop(y, lambda t: t * 2.0, tile=TILE)
    return _map_loop(z, lambda t: t + 1.0, tile=BIG_TILE)


def nested_over_the_declared_dim(outer_tile, inner_tile):
    """An outer loop around an inner loop, both over the declared dim.

    The shape of a query loop around a key loop: each outer tile adds the
    column maximum of the whole tensor, which the inner loop carries.
    """

    def fn(x):
        _check_range(x.shape[0], tile=BIG_TILE, lo=BIG_TILE)

        def outer_body(_carry, tiles):
            x_t, x_whole = tiles

            def inner_body(col_max, inner):
                (k_t,) = inner
                return torch.maximum(
                    col_max, torch.amax(k_t, dim=0, keepdim=True)
                ), None

            init = torch.full(
                (1, COLS), float("-inf"), dtype=x_t.dtype, device=x_t.device
            )
            col_max, _ = for_each_tile(
                inner_body, (x_whole,), dims=(0,), tile_size=inner_tile, init=init
            )
            return None, x_t + col_max

        _carry, out = for_each_tile(
            outer_body, (x, x), dims=(0, None), tile_size=outer_tile, out_dim=0
        )
        return out

    return fn


def op_outside_loop(x):
    """An op over the declared dim before the loop, outside any loop. Refused."""
    _check_range(x.shape[0])
    y = x * 2.0
    return _map_loop(y, torch.nn.functional.gelu)


def tile_does_not_divide_granularity(x):
    """tile_size 48 against a declared granularity of 64."""
    rows = x.shape[0]
    torch._check(rows >= MIN_ROWS)
    torch._check(rows <= MAX_ROWS)
    # No ``rows % 48`` check, so the refusal has to come from the compiler.
    return _map_loop(x, torch.nn.functional.gelu, tile=48)


def _gelu_ref(x, rows):
    return torch.nn.functional.gelu(x[:rows].float())


def _plus_col_max_ref(x, rows):
    rows_x = x[:rows].float()
    return rows_x + rows_x.amax(dim=0, keepdim=True)


class _Base(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)


# --- end to end on the device ----------------------------------------------


class TestMultiLoop(_Base):
    """One graph, one kernel, right values at every size, layout unchanged."""

    def _run_every_size(
        self, fn, reference, *, kernels=1, cols=COLS, spec=SPEC, sizes=SIZES
    ):
        counters.clear()
        x = torch.randn(MAX_ROWS, cols, dtype=torch.float16)
        y = _declare(x, spec)
        layout = str(get_spyre_tensor_layout(y))

        with fresh_cache(), spyre_config.patch({"spyre_kernel_cache": True}):
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            for rows in sizes:
                if y.size(0) != rows:
                    y.resize_((rows, cols))
                out = compiled(y).cpu().float()
                self.assertEqual(
                    str(get_spyre_tensor_layout(y)),
                    layout,
                    f"the device layout changed at {rows} rows",
                )
                torch.testing.assert_close(
                    out,
                    reference(x, rows),
                    atol=ATOL,
                    rtol=RTOL,
                    msg=f"at {rows} rows",
                )
            self.assertEqual(counters["stats"]["unique_graphs"], 1)
            # Sibling loops may fuse into one kernel or form two. The count
            # must not grow with the number of sizes, and must not be 0 (a
            # disabled kernel cache).
            entries = _kernel_cache_entries()
            self.assertGreaterEqual(entries, 1)
            self.assertLessEqual(entries, kernels)

    def test_sibling_loops_same_tile_size(self):
        self._run_every_size(
            sibling_loops, lambda x, rows: _gelu_ref(x, rows) * 2.0, kernels=2
        )

    def test_sibling_loops_different_tile_sizes(self):
        """Tile sizes TILE and BIG_TILE on one dim, granularity BIG_TILE.

        The dimension's parameter declares the lcm of the tile sizes, and each
        loop keeps its own step.
        """
        self._run_every_size(
            tile_sizes_differ,
            lambda x, rows: _gelu_ref(x, rows) * 2.0,
            kernels=2,
            spec=BIG_SPEC,
            sizes=BIG_SIZES,
        )

    def test_nested_loops_larger_outer_tile(self):
        """An outer loop with tile BIG_TILE around an inner loop with tile TILE."""
        self._run_every_size(
            nested_over_the_declared_dim(BIG_TILE, TILE),
            _plus_col_max_ref,
            spec=BIG_SPEC,
            sizes=BIG_SIZES,
        )

    def test_nested_loops_smaller_outer_tile(self):
        """An outer loop with tile TILE around an inner loop with tile BIG_TILE."""
        self._run_every_size(
            nested_over_the_declared_dim(TILE, BIG_TILE),
            _plus_col_max_ref,
            spec=BIG_SPEC,
            sizes=BIG_SIZES,
        )

    def test_a_smaller_tile_after_a_larger_one(self):
        """Tile sizes BIG_TILE, then TILE, on one dim, granularity BIG_TILE.

        The second loop's trip count reaches the bundle as 2 * (s // 128),
        which is read by its value as a step of TILE.
        """
        self._run_every_size(
            tile_sizes_shrink,
            lambda x, rows: _gelu_ref(x, rows) * 2.0,
            kernels=2,
            spec=BIG_SPEC,
            sizes=BIG_SIZES,
        )

    def test_tile_sizes_shrink_then_grow(self):
        """Tile sizes BIG_TILE, TILE, then BIG_TILE again, on one dim."""
        self._run_every_size(
            tile_sizes_shrink_then_grow,
            lambda x, rows: _gelu_ref(x, rows) * 2.0 + 1.0,
            kernels=3,
            spec=BIG_SPEC,
            sizes=BIG_SIZES,
        )

    def test_sibling_loops_second_reads_the_original_too(self):
        self._run_every_size(
            sibling_loops_with_residual,
            lambda x, rows: _gelu_ref(x, rows) + x[:rows].float(),
            kernels=2,
        )

    def test_nested_symbolic_outer_static_inner(self):
        self._run_every_size(
            nested_symbolic_outer_static_inner,
            lambda x, rows: _gelu_ref(x, rows),
            cols=WIDE_COLS,
        )

    def test_carry_over_the_declared_dim(self):
        def reference(x, rows):
            tiles = x[:rows].float().reshape(rows // TILE, TILE, COLS)
            return tiles.sum(0)

        counters.clear()
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        y = _declare(x)
        with fresh_cache(), spyre_config.patch({"spyre_kernel_cache": True}):
            compiled = torch.compile(
                carry_over_declared_dim, backend="inductor", fullgraph=True
            )
            for rows in SIZES:
                if y.size(0) != rows:
                    y.resize_((rows, COLS))
                out = compiled(y).cpu().float()
                # Looser tolerance: fp16 accumulation over up to 8 tiles.
                torch.testing.assert_close(
                    out, reference(x, rows), atol=5e-2, rtol=5e-2, msg=f"at {rows}"
                )
            self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_reserved_rows_above_the_size_are_never_read_by_either_loop(self):
        """NaN in the reserved rows must not reach the output of either loop."""
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        x[ROWS:] = float("nan")
        y = _declare(x)
        y.resize_((ROWS, COLS))

        compiled = torch.compile(sibling_loops, backend="inductor", fullgraph=True)
        out = compiled(y).cpu().float()

        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out, _gelu_ref(x, ROWS) * 2.0, atol=ATOL, rtol=RTOL)


# --- refusals at compile ---------------------------------------------------


class TestCompileRefusals(_Base):
    def _declared_at(self, rows=ROWS, spec=SPEC):
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        y = _declare(x, spec)
        y.resize_((rows, COLS))
        return y

    def test_an_op_over_the_declared_dim_outside_any_loop_is_refused(self):
        y = self._declared_at(ROWS)
        compiled = torch.compile(op_outside_loop, backend="inductor", fullgraph=True)
        with pytest.raises(InductorError, match=OUTSIDE_LOOP_MSG):
            compiled(y)

    def test_two_loops_without_a_declaration_are_refused(self):
        """A bare mark_dynamic declares nothing, so the loops cannot be symbolic."""
        x = torch.randn(ROWS, COLS, dtype=torch.float16)
        y = x.to(DEVICE_NAME)
        torch._dynamo.mark_dynamic(y, 0)
        compiled = torch.compile(sibling_loops, backend="inductor", fullgraph=True)
        with pytest.raises(InductorError, match=NO_DECLARATION_MSG):
            compiled(y)

    def test_undeclared_operand_in_the_second_loop_is_refused(self):
        """The second loop reads an undeclared tensor tied to the declared one."""

        def fn(a, b):
            rows = a.shape[0]
            torch._check(rows == b.shape[0])
            _check_range(rows)
            y = _map_loop(a, torch.nn.functional.gelu)

            def body(_carry, tiles):
                p, q = tiles
                return None, p + q

            _c, out = for_each_tile(
                body, (y, b), dims=(0, 0), tile_size=TILE, out_dim=0
            )
            return out

        y = self._declared_at(ROWS)
        z = torch.randn(ROWS, COLS, dtype=torch.float16).to(DEVICE_NAME)
        torch._dynamo.mark_dynamic(z, 0)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        with pytest.raises(BackendCompilerFailed, match=UNDECLARED_OPERAND_MSG):
            compiled(y, z)

    def test_tile_size_not_dividing_the_granularity_pins_current_behaviour(self):
        """Declared granularity 64, loop tile_size 48.

        Compiled at 192 (a multiple of both), then resized to 64, which the
        declaration allows but 48 does not divide. The call at 64 is refused
        by for_each_tile. If a declare-time check is added, the refusal moves
        to the first compile and this test changes.
        """
        y = self._declared_at(192)
        compiled = torch.compile(
            tile_does_not_divide_granularity, backend="inductor", fullgraph=True
        )
        compiled(y)  # 192 = 4 * 48: fine

        y.resize_((64, COLS))
        with pytest.raises(
            (TorchRuntimeError, Unsupported),
            match=(
                r"for_each_tile\(\) operand 0 has size 64 along dim 0, "
                r"which is not a multiple of tile_size=48"
            ),
        ):
            compiled(y)


# --- refusals at the host, before a bad size reaches the device -------------


class TestHostRefusals(_Base):
    def test_a_refused_resize_leaves_the_tensor_usable_by_both_loops(self):
        """A refused resize_ keeps the previous size, and two loops still run."""
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        y = _declare(x)
        y.resize_((ROWS, COLS))
        with pytest.raises(RuntimeError):
            y.resize_((100, COLS))
        self.assertEqual(tuple(y.shape), (ROWS, COLS))

        compiled = torch.compile(sibling_loops, backend="inductor", fullgraph=True)
        out = compiled(y).cpu().float()
        torch.testing.assert_close(out, _gelu_ref(x, ROWS) * 2.0, atol=ATOL, rtol=RTOL)


if __name__ == "__main__":
    unittest.main()
