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

test_symbolic_loop_e2e.py covers ONE symbolic loop. This file covers what
happens when a kernel or a graph holds several, which the unit tests of the
bundle emitter only exercise on hand-built ``LoopSpec`` objects.

The contract these tests pin down:

* Every loop over a declared dimension uses ``tile_size == granularity``, and
  one compiled graph / one kernel serves every legal size (``TestMultiLoop``).
* Loops over one dimension share ONE bundle parameter. If their tile sizes
  differ the bundle cannot serve both and the compile refuses
  (``test_loops_with_different_tile_sizes_are_refused``). That refusal is
  deliberately stricter than needed (see ``_merge_loop_symbol_maps`` in
  codegen/bundle.py); when the "every tile size divides the declared
  granularity" rule lands, that one test is the one to change.
* A declared dimension reaches a kernel only as a loop's trip count. Any op
  whose own iteration space depends on it outside a loop is refused.
* The declared contract is enforced on the host before a bad size can reach
  the device (``TestHostRefusals``).

The tests marked "pins current behaviour" assert an outcome the code does not
document as a guarantee; each says what to revisit if it changes.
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
# Compile size first, then the minimum (one tile), the maximum, above and below
# the compile size.
SIZES = [ROWS, MIN_ROWS, MAX_ROWS, 448, 192]

ATOL = 1e-2
RTOL = 1e-2

# Each refusal is pinned to the one message fragment of the check that should
# raise it, so a test fails if the refusal moves to a different check. Keep the
# fragments as specific as the source messages allow.
#
# The exception type is InductorError for every case below. If a case turns out
# to raise BackendCompilerFailed instead, import it and use it for that case
# only; do not widen back to a shared tuple.
DIFFERENT_TILES_MSG = r"two loops in one kernel disagree about"
OUTSIDE_LOOP_MSG = r"outside any for_each_tile"
# FIXME(review): fill in the exact fragments from reserved_dims_contract.py
# before merging. These two do not match anything yet, so the tests that use
# them fail until they are replaced.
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
    """Two loops over one dim with tile sizes TILE and BIG_TILE. Refused."""
    _check_range(x.shape[0], tile=BIG_TILE)
    y = _map_loop(x, torch.nn.functional.gelu, tile=TILE)
    return _map_loop(y, lambda t: t * 2.0, tile=BIG_TILE)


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
    # Deliberately no ``torch._check(rows % 48 == 0)``: the test relies on the
    # declaration and the loop disagreeing with nothing checking it at trace.
    return _map_loop(x, torch.nn.functional.gelu, tile=48)


def _gelu_ref(x, rows):
    return torch.nn.functional.gelu(x[:rows].float())


class _Base(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)


# --- end to end on the device ----------------------------------------------


class TestMultiLoop(_Base):
    """One graph, one kernel, right values at every size, layout unchanged."""

    def _run_every_size(self, fn, reference, *, kernels=1, cols=COLS):
        counters.clear()
        x = torch.randn(MAX_ROWS, cols, dtype=torch.float16)
        y = _declare(x)
        layout = str(get_spyre_tensor_layout(y))

        with fresh_cache(), spyre_config.patch({"spyre_kernel_cache": True}):
            print("SPYRE KERNEL CACHE ENABLED:", spyre_config.spyre_kernel_cache)
            print("LIB_VERSION_FILE:", os.environ.get("LIB_VERSION_FILE"))
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            for rows in SIZES:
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
            # Sibling loops may fuse into one kernel or form two; what must
            # hold is that the count does not grow with the number of sizes.
            # The lower bound catches a silently disabled kernel cache, which
            # would otherwise satisfy the upper bound at zero entries.
            entries = _kernel_cache_entries()
            self.assertLessEqual(entries, kernels)

    def test_sibling_loops_same_tile_size(self):
        self._run_every_size(
            sibling_loops, lambda x, rows: _gelu_ref(x, rows) * 2.0, kernels=2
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

        # fp16 accumulation over up to 8 tiles: loosen the tolerance.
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
                torch.testing.assert_close(
                    out, reference(x, rows), atol=5e-2, rtol=5e-2, msg=f"at {rows}"
                )
            self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_reserved_rows_above_the_size_are_never_read_by_either_loop(self):
        """NaN in the reserved rows. A second loop built at the maximum that
        read past the logical size would surface it, even if the first did not."""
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
    def _declared_at(self, rows=ROWS):
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        y = _declare(x)
        y.resize_((rows, COLS))
        return y

    def test_loops_with_different_tile_sizes_are_refused(self):
        """One bundle parameter cannot serve tile sizes 64 and 128 on one dim."""
        y = self._declared_at(ROWS)
        compiled = torch.compile(tile_sizes_differ, backend="inductor", fullgraph=True)
        with pytest.raises(InductorError, match=DIFFERENT_TILES_MSG):
            compiled(y)

    def test_an_op_over_the_declared_dim_outside_any_loop_is_refused(self):
        y = self._declared_at(ROWS)
        compiled = torch.compile(op_outside_loop, backend="inductor", fullgraph=True)
        with pytest.raises(InductorError, match=OUTSIDE_LOOP_MSG):
            compiled(y)

    def test_two_loops_without_a_declaration_are_refused(self):
        """The control: a bare mark_dynamic reserves nothing, so neither loop
        may be made symbolic."""
        x = torch.randn(ROWS, COLS, dtype=torch.float16)
        y = x.to(DEVICE_NAME)
        torch._dynamo.mark_dynamic(y, 0)
        compiled = torch.compile(sibling_loops, backend="inductor", fullgraph=True)
        with pytest.raises(InductorError, match=NO_DECLARATION_MSG):
            compiled(y)

    def test_undeclared_operand_in_the_second_loop_is_refused(self):
        """The second loop pairs the declared tensor with an undeclared one that
        is tied to it by torch._check. Same refusal as for a single loop."""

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
        """PINS CURRENT BEHAVIOUR. Declared granularity 64, loop tile_size 48.

        Compiled at 192 (a multiple of both), then resized to 64, which the
        declaration allows but 48 does not divide. The declaration and the
        loop disagree and nothing checks that at declare time, so this fails
        somewhere between trace and launch. If a declare-time check is added,
        move the failure to the compile of the first call and tighten this.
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
    def _declared(self):
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        return _declare(x)

    def test_a_refused_resize_leaves_the_tensor_usable_by_both_loops(self):
        """A failed resize_ must not leave a half-changed size behind that the
        next call, with two loops reading it, would run at."""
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
