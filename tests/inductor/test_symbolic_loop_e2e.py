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

"""A symbolic loop count through the whole Spyre pipeline, on device.

Every other test of this feature stops somewhere: at a helper, at a synthetic
cond graph, at ``generate_bundle`` with a mocked SDSC. This one compiles a
``for_each_tile`` region over a declared dimension and runs it.

WHAT THIS ASSERTS. The headline claim is one binary serving a range of sizes.
The tensor is declared with ``tensor.to("spyre", dynamic={0: {min, max,
granularity}})`` (#5179), which reserves its HBM buffer at the declared maximum
and keeps its ``SpyreTensorLayout`` fixed across resizes, so Dynamo sees one
layout and does not recompile. The compiler builds the region's geometry at that
maximum and the launch binds the logical size into the loop's dimension slot, so
the trip count follows the size. ``TestOneBinaryServesTheRange`` resizes one
declared tensor through the minimum, the maximum, a size above the one it was
compiled at and a size below it, and asserts one graph, one kernel, right values
at every size, and that the reserved rows above the logical size are never
read.

The range is declared with ``torch._check`` inside the traced function, and it
stays there. The transfer call cannot carry it: passing ``min=``/``max=`` to
``mark_dynamic`` installs a ``StrictMinMaxConstraint``, which promises every
size in the range is valid, and the ``size % granularity == 0`` check the
compiler adds later then reads as breaking that promise and raises
``ConstraintViolationError`` instead of an ordinary guard miss. So #5179 marks
the dim bare and the range is declared from inside the region. What a later
bridge changes is who writes these three lines, not where they go.

THE MINIMUM IS ONE TILE. ``for_each_tile`` views the operand as ``(count, G,
...)``, so the tile count is a dimension of a traced tensor, and PyTorch's
contiguity check asks ``count == 1`` before it looks at the stride. The answer
would become a guard, ``Ne(rows // G, 1)``, and a one-tile call would recompile
(#6018, upstream pytorch/pytorch#203781). ``enable_spyre_context`` installs a
stride-first check (#6060), so the headline test below declares ``min == G``
and calls at one tile. tests/inductor/test_contiguity_patch.py checks the
patch against upstream's function.

VERIFIED EMITTED BUNDLE, 6 Oct 2026, for the region below at 64 columns fp16::

    #map_0 = affine_map<(d0)[s0] -> (s0 + 128*d0)>
    func.func @sdsc_bundle(
        %arg_0_base_addr: !sdscbundle.input_arg<index>,
        %arg_1_base_addr: !sdscbundle.input_arg<index>,
        %dim_s77_base: !sdscbundle.input_arg<index, granularity=64, max_value=512>) {
      %dim_s77 = sdscbundle.input_arg_extract value from %dim_s77_base : ... -> index
      %c0 = arith.constant 0 : index
      %step_0 = arith.constant 64 : index
      scf.for %i_0 = %c0 to %dim_s77 step %step_0 {
        %addr_0 = affine.apply #map_0(%i_0)[%arg_0]
        sdscbundle.sdsc_execute (%addr_0) {sdsc_filename="sdsc_0.json", ...}
      }
    }

Every load-bearing detail of the design's bundle section is in that listing.
The dimension parameter is last and is the only one carrying granularity and
max_value. Its extract precedes the loop constants. The bound is the dimension
and the step is a constant 64, with a lower bound of zero, so the trip count is
derived at dispatch and no division is authored anywhere. And the affine stride
is 128, the PER-ROW stride: 64 columns of fp16 is 128 bytes, the tile stride is
8192, and 8192 / 64 = 128 because the loop variable counts rows rather than
tiles.
"""

import os
import unittest

import pytest
import regex as re
import torch
from torch._dynamo.exc import BackendCompilerFailed
from torch._dynamo.utils import counters
from torch._inductor.exc import InductorError
from torch._inductor.utils import fresh_cache, run_and_get_code

from utils_inductor import expects_raise

import torch_spyre  # noqa: F401  registers the "spyre" device
import torch_spyre._inductor.config as spyre_config
from torch_spyre._C import get_spyre_tensor_layout
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre._inductor.wsr.propagate_named_dims import (
    declare_tensor_dim,
    name_tensor_dims,
)
from torch_spyre.constants import DEVICE_NAME
from torch_spyre.execution.kernel_cache import get_cache_root_dir

ROWS = 256
COLS = 64
TILE = 64
MIN_ROWS = TILE  # one tile, see the module docstring
MAX_ROWS = 512
SPEC = {"min": MIN_ROWS, "max": MAX_ROWS, "granularity": TILE}
# The compile size first, then every kind of other size: the minimum (one
# tile), the maximum, above the compile size (where hint-sized geometry was
# measured wrong), and below it.
SIZES = [ROWS, MIN_ROWS, MAX_ROWS, 448, 192]

ATOL = 1e-2
RTOL = 1e-2


def tiled_gelu(x):
    """One tiled pointwise region over a dimension declared dynamic.

    The three ``torch._check`` calls are the contract: a range so the ShapeEnv
    has a finite ceiling for the geometry, and the divisibility so the tile
    count is exact. ``for_each_tile`` re-states the divisibility itself, but
    the range has to come from here because nothing else puts it in scope.
    """
    rows = x.shape[0]
    torch._check(rows >= MIN_ROWS)
    torch._check(rows <= MAX_ROWS)
    torch._check(rows % TILE == 0)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.nn.functional.gelu(tile)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=0)
    return out


def _declare(x):
    """Move a MAX_ROWS-row host tensor to the device with the declared range.

    The transfer marks dim 0 dynamic itself (#5179), so no ``mark_dynamic`` here.
    """
    return x.to(DEVICE_NAME, dynamic={0: SPEC})


def _kernel_cache_entries():
    root = get_cache_root_dir()
    return sum(os.path.isdir(os.path.join(root, d)) for d in os.listdir(root))


class TestSymbolicLoopOnDevice(unittest.TestCase):
    def setUp(self):
        # Every test here compiles ``tiled_gelu`` and counts what happens, so
        # none may inherit another's Dynamo cache entry, in any run order.
        torch._dynamo.reset()
        torch.manual_seed(0)

    @staticmethod
    def _compile_and_run(rows=ROWS):
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        reference = torch.nn.functional.gelu(x[:rows].float())

        on_device = _declare(x)
        on_device.resize_((rows, COLS))

        compiled = torch.compile(tiled_gelu, backend="inductor", fullgraph=True)
        out, code = run_and_get_code(compiled, on_device)
        return out, reference, code

    def test_the_numbers_are_right(self):
        out, reference, _code = self._compile_and_run()

        torch.testing.assert_close(out.cpu().float(), reference, atol=ATOL, rtol=RTOL)

    def test_the_count_reaches_the_kernel_as_a_symbol(self):
        """Not specialised to 256 somewhere along the way.

        If the count arrived concrete, every assertion about the loop form
        below would still pass while the feature was entirely absent, which is
        the false green this whole area is prone to.
        """
        _out, _reference, code = self._compile_and_run()
        source = "\n".join(code)

        self.assertIn("LoopSpec(", source)
        self.assertIn("count_symbol_bounds", source)
        self.assertNotIn(
            f"count=sympify('{ROWS // TILE}')",
            source,
            "the trip count was specialised to this call's size, so the kernel "
            "is size-specific and nothing here is measuring a symbolic loop",
        )

    def test_the_declared_maximum_is_what_was_carried(self):
        """Not the warm-up size. This is the one that catches hint-sized
        geometry, which is correct at the compiled size and wrong above it.

        Asserted as the whole carried pair rather than "512 appears somewhere",
        because 512 and 64 are both common enough numbers to appear by accident
        in a kernel of this shape.
        """
        _out, _reference, code = self._compile_and_run()
        source = "\n".join(code)

        carried = re.search(
            r"count_symbol_bounds=\{'(s\d+)': \((\d+), (\d+)\)\}", source
        )
        self.assertIsNotNone(
            carried,
            "no count_symbol_bounds reached the kernel, so nothing carries the "
            f"range to the bundle. Source was:\n{source[:2000]}",
        )
        self.assertEqual(
            (int(carried.group(2)), int(carried.group(3))), (MAX_ROWS, TILE)
        )


class TestOneBinaryServesTheRange(unittest.TestCase):
    """The headline: one compiled graph and one kernel, right at every size.

    One declared tensor, one compiled function, the sizes in SIZES in that
    order. The compile happens at the first size. Every later size must be
    served by the same graph (Dynamo counts graphs) and the same kernel (the
    kernel cache holds one entry), with the right values, and the tensor's
    device layout must not move, since a moved layout is what would make Dynamo
    recompile and hide a size-specific kernel behind a green run.
    """

    def setUp(self):
        # A warm cache entry for ``tiled_gelu`` from an earlier test would make
        # the graph count below read 0 or 1 by accident. Cold every time.
        torch._dynamo.reset()
        torch.manual_seed(0)

    def test_one_graph_one_kernel_right_at_every_size(self):
        counters.clear()
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        y = _declare(x)
        layout = str(get_spyre_tensor_layout(y))

        with fresh_cache(), spyre_config.patch({"spyre_kernel_cache": True}):
            compiled = torch.compile(tiled_gelu, backend="inductor", fullgraph=True)
            for rows in SIZES:
                if y.size(0) != rows:
                    y.resize_((rows, COLS))
                out = compiled(y).cpu().float()
                self.assertEqual(
                    str(get_spyre_tensor_layout(y)),
                    layout,
                    f"the device layout changed at {rows} rows",
                )
                torch.testing.assert_close(
                    out,
                    torch.nn.functional.gelu(x[:rows].float()),
                    atol=ATOL,
                    rtol=RTOL,
                    msg=f"at {rows} rows",
                )
            self.assertEqual(counters["stats"]["unique_graphs"], 1)
            self.assertEqual(_kernel_cache_entries(), 1)

    @expects_raise
    def test_without_a_declaration_the_loop_is_refused(self):
        """The control. A bare ``mark_dynamic`` reserves nothing: a new size is
        a new allocation with its own device layout, the layout guard carries
        the exact row count and every size recompiles (measured: four sizes,
        four graphs). A symbolic loop over such a dimension would be a per-size
        kernel whose extent is sized from a ShapeEnv bound no reservation backs,
        so it is refused at compile with the declaration named as the fix. The
        declaration is what buys the one binary.
        """
        x = torch.randn(ROWS, COLS, dtype=torch.float16)
        y = x.to(DEVICE_NAME)
        torch._dynamo.mark_dynamic(y, 0)
        compiled = torch.compile(tiled_gelu, backend="inductor", fullgraph=True)

        with pytest.raises(InductorError, match="no tensor.to.*declaration covers"):
            compiled(y)

    @expects_raise
    def test_an_undeclared_operand_riding_the_declared_symbol_is_refused(self):
        """Two loop operands tiled on the same axis must carry one symbol, and
        ``torch._check(a.shape[0] == b.shape[0])`` (or Dynamo's duck shaping of
        two equal dynamic sizes) gives them one. If only one of them is
        declared, the other's buffer was never reserved at the maximum the
        declared symbol builds for, so the compile refuses and names the symbol.
        Raised in the compile_fx wrapper, before Inductor, so Dynamo reports it
        as a backend failure. Without the check this would compile: the loop's
        count is over a declared symbol.
        """

        def both(a, b):
            rows = a.shape[0]
            torch._check(rows == b.shape[0])
            torch._check(rows >= MIN_ROWS)
            torch._check(rows <= MAX_ROWS)
            torch._check(rows % TILE == 0)

            def body(_carry, tiles):
                ta, tb = tiles
                return None, torch.nn.functional.gelu(ta) + tb

            _carry, out = for_each_tile(
                body, (a, b), dims=(0, 0), tile_size=TILE, out_dim=0
            )
            return out

        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        y = _declare(x)
        y.resize_((ROWS, COLS))
        z = torch.randn(ROWS, COLS, dtype=torch.float16).to(DEVICE_NAME)
        torch._dynamo.mark_dynamic(z, 0)

        compiled = torch.compile(both, backend="inductor", fullgraph=True)
        with pytest.raises(
            (InductorError, BackendCompilerFailed), match="undeclared on another"
        ):
            compiled(y, z)

    def test_the_reserved_rows_above_the_size_are_never_read(self):
        """NaN in the reserved rows, moved at the maximum then shrunk, so the
        device really holds NaN above the logical size. Geometry built at the
        maximum that read past the logical size would surface it. A trip count
        bound at launch stops before it.
        """
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        x[ROWS:] = float("nan")
        y = _declare(x)
        y.resize_((ROWS, COLS))

        compiled = torch.compile(tiled_gelu, backend="inductor", fullgraph=True)
        out = compiled(y).cpu().float()

        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(
            out, torch.nn.functional.gelu(x[:ROWS].float()), atol=ATOL, rtol=RTOL
        )


def _bounded(rows):
    torch._check(rows >= MIN_ROWS)
    torch._check(rows <= MAX_ROWS)
    torch._check(rows % TILE == 0)


def _add_last_tile(q_host, x_host, rows):
    """Every tile of ``q`` plus the last ``TILE`` rows of ``x``, on the host."""
    last = x_host[rows - TILE : rows]
    return torch.cat(
        [q_host[i : i + TILE] + last for i in range(0, rows, TILE)]
    ).float()


class TestAStartOffsetOnTheDeclaredDim(unittest.TestCase):
    """A read whose start is computed from the declared size.

    A declared size may only set a loop's trip count, so ``x.narrow(0, n - TILE,
    TILE)`` has no one-binary build. Before the refusal it compiled at the
    warm-up size's start and read those rows at every other size: compiled at
    256 rows, the read at 128 and 192 rows returned rows 192 to 255, with one
    graph and no error. The refusal is in ``concretize_index``, so it holds with
    or without a ``for_each_tile`` around the read.
    """

    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)

    @expects_raise
    def test_a_tail_read_in_a_loop_body_is_refused(self):
        """The issue's reproducer: the whole operand read at its own extent.

        TODO: this becomes a positive test if a start that follows a declared
        size is ever supported. That capability is deferred by design, so the
        refusal is the decided behaviour until then.
        """

        def tail(q, x):
            rows = q.shape[0]
            _bounded(rows)
            torch._check(x.shape[0] == rows)

            def body(_carry, tiles):
                tq, whole = tiles
                return None, tq + whole.narrow(0, whole.shape[0] - TILE, TILE)

            return for_each_tile(
                body, (q, x), dims=(0, None), tile_size=TILE, out_dim=0
            )[1]

        q = _declare(torch.randn(MAX_ROWS, COLS, dtype=torch.float16))
        x = _declare(torch.randn(MAX_ROWS, COLS, dtype=torch.float16))
        q.resize_((ROWS, COLS))
        x.resize_((ROWS, COLS))

        compiled = torch.compile(tail, backend="inductor", fullgraph=True)
        with pytest.raises(
            (InductorError, BackendCompilerFailed),
            match="depends on the declared dimension",
        ):
            compiled(q, x)

    @expects_raise
    def test_a_tail_slice_without_a_loop_is_refused(self):
        """The same start with no loop at all was stale the same way."""

        def tail(x):
            rows = x.shape[0]
            _bounded(rows)
            return x.narrow(0, rows - TILE, TILE) * 2

        x = _declare(torch.randn(MAX_ROWS, COLS, dtype=torch.float16))
        x.resize_((ROWS, COLS))

        compiled = torch.compile(tail, backend="inductor", fullgraph=True)
        with pytest.raises(
            (InductorError, BackendCompilerFailed),
            match="depends on the declared dimension",
        ):
            compiled(x)

    @expects_raise
    def test_the_last_row_by_negative_index_is_refused(self):
        """``x[-1]`` starts at row ``n - 1``, a start that follows the size."""

        def last_row(x):
            _bounded(x.shape[0])
            return x[-1] * 2

        x = _declare(torch.randn(MAX_ROWS, COLS, dtype=torch.float16))
        x.resize_((ROWS, COLS))

        compiled = torch.compile(last_row, backend="inductor", fullgraph=True)
        with pytest.raises(
            (InductorError, BackendCompilerFailed),
            match="depends on the declared dimension",
        ):
            compiled(x)

    def test_the_last_tile_carried_out_of_a_loop_serves_the_range(self):
        """The way to read the last tile without a start offset: a loop over
        ``x`` whose carry is each tile in turn ends holding the last one, and
        only the trip count followed the size. ``carry * 0 + tile`` rather than
        ``tile.clone()``, which does not lower today."""

        def carried(q, x, init):
            rows = q.shape[0]
            _bounded(rows)
            torch._check(x.shape[0] == rows)

            def keep_last(carry, tiles):
                return carry * 0 + tiles[0], None

            def add(_carry, tiles):
                tq, last = tiles
                return None, tq + last

            last, _ = for_each_tile(
                keep_last, (x,), dims=(0,), tile_size=TILE, init=init
            )
            return for_each_tile(
                add, (q, last), dims=(0, None), tile_size=TILE, out_dim=0
            )[1]

        counters.clear()
        q_host = torch.randn(MAX_ROWS, COLS, dtype=torch.float16) / 8
        x_host = torch.randn(MAX_ROWS, COLS, dtype=torch.float16) / 8
        q, x = _declare(q_host), _declare(x_host)
        init = torch.zeros(TILE, COLS, dtype=torch.float16).to(DEVICE_NAME)

        compiled = torch.compile(carried, backend="inductor", fullgraph=True)
        for rows in SIZES:
            q.resize_((rows, COLS))
            x.resize_((rows, COLS))
            torch.testing.assert_close(
                compiled(q, x, init).cpu().float(),
                _add_last_tile(q_host, x_host, rows),
                atol=ATOL,
                rtol=RTOL,
                msg=f"at {rows} rows",
            )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)


def _gram(x):
    """``x.T @ x`` summed tile by tile, with ``x`` passed as both operands."""
    _bounded(x.shape[0])

    def body(acc, tiles):
        left, right = tiles
        return acc + left.transpose(0, 1) @ right, None

    acc, _ = for_each_tile(
        body, (x, x), dims=(0, 0), tile_size=TILE, init=x.new_zeros((COLS, COLS))
    )
    return acc


# Column slices of one declared tensor run from two tiles up. At one tile a
# column slice adds a guard that splits the declared range, and the second
# compile is refused, the same for one slice alone: a gap of its own.
VIEW_SPEC = {"min": 2 * TILE, "max": MAX_ROWS, "granularity": TILE}
VIEW_SIZES = [ROWS, 2 * TILE, MAX_ROWS, 448, 192]


def _bounded_from_two_tiles(rows):
    torch._check(rows >= VIEW_SPEC["min"])
    torch._check(rows <= MAX_ROWS)
    torch._check(rows % TILE == 0)


def _square(x):
    """``x * x`` tile by tile, with ``x`` passed as both operands."""
    _bounded(x.shape[0])

    def body(_carry, tiles):
        return None, tiles[0] * tiles[1]

    _carry, out = for_each_tile(body, (x, x), dims=(0, 0), tile_size=TILE, out_dim=0)
    return out


def _halves(kv):
    """``k.T @ v`` for the two column halves of one tensor."""
    _bounded_from_two_tiles(kv.shape[0])
    k, v = kv[:, :COLS], kv[:, COLS:]

    def body(acc, tiles):
        k_tile, v_tile = tiles
        return acc + k_tile.transpose(0, 1) @ v_tile, None

    acc, _ = for_each_tile(
        body, (k, v), dims=(0, 0), tile_size=TILE, init=kv.new_zeros((COLS, COLS))
    )
    return acc


def _chunks(qkv):
    """``(q * k).T @ v`` for the three column chunks of one tensor."""
    _bounded_from_two_tiles(qkv.shape[0])
    q, k, v = qkv.chunk(3, dim=-1)

    def body(acc, tiles):
        q_tile, k_tile, v_tile = tiles
        return acc + (q_tile * k_tile).transpose(0, 1) @ v_tile, None

    acc, _ = for_each_tile(
        body,
        (q, k, v),
        dims=(0, 0, 0),
        tile_size=TILE,
        init=qkv.new_zeros((COLS, COLS)),
    )
    return acc


class TestOperandsOnOneBuffer(unittest.TestCase):
    """Two sliced operands of one loop that sit on one declared buffer (#7198).

    torch copies the second of two loop inputs on one buffer, in full, before
    the loop. Under a declared size that copy runs over the declared size
    outside any loop. ``for_each_tile`` passes the same tensor to the loop
    once, and the Spyre compile leaves different views of one buffer uncopied
    (``patches._share_read_only_loop_inputs``). The data is 0/1, so every sum
    is an integer of at most MAX_ROWS and the comparison is exact.
    """

    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)

    def _serves_the_range(self, fn, width, reference, spec=SPEC, sizes=SIZES):
        counters.clear()
        host = torch.randint(0, 2, (MAX_ROWS, width)).to(torch.float16)
        x = host.to(DEVICE_NAME, dynamic={0: spec})

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        for rows in sizes:
            x.resize_((rows, width))
            torch.testing.assert_close(
                compiled(x).cpu().float(),
                reference(host[:rows].float()),
                msg=f"at {rows} rows",
            )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_the_same_tensor_as_two_operands(self):
        self._serves_the_range(_gram, COLS, lambda a: a.T @ a)

    def test_the_same_tensor_read_at_one_position(self):
        """A pointwise body: both operands read the same element."""
        self._serves_the_range(_square, COLS, lambda a: a * a)

    def test_two_halves_of_one_tensor(self):
        self._serves_the_range(
            _halves,
            2 * COLS,
            lambda a: a[:, :COLS].T @ a[:, COLS:],
            VIEW_SPEC,
            VIEW_SIZES,
        )

    def test_three_chunks_of_one_tensor(self):
        def reference(a):
            q, k, v = a.chunk(3, dim=-1)
            return (q * k).T @ v

        self._serves_the_range(_chunks, 3 * COLS, reference, VIEW_SPEC, VIEW_SIZES)


def _tiled_gelu_rows_last(x, out_dim):
    _bounded(x.shape[0])

    def body(_carry, tiles):
        (tile,) = tiles
        y = torch.nn.functional.gelu(tile)
        return None, (y.t() if out_dim == 1 else y)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=out_dim)
    return out if out_dim == 1 else out.movedim(0, 1)


class TestNonZeroOutDim(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)

    @expects_raise
    def test_a_non_zero_out_dim_is_refused(self):
        y = _declare(torch.randn(MAX_ROWS, COLS, dtype=torch.float16))
        y.resize_((ROWS, COLS))
        compiled = torch.compile(
            lambda x: _tiled_gelu_rows_last(x, 1), backend="inductor", fullgraph=True
        )

        with pytest.raises(Exception, match="not supported with a symbolic trip"):
            compiled(y)

    def test_out_dim_zero_then_movedim_is_right_at_every_size(self):
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        y = _declare(x)
        compiled = torch.compile(
            lambda x: _tiled_gelu_rows_last(x, 0), backend="inductor", fullgraph=True
        )
        for rows in SIZES:
            if y.size(0) != rows:
                y.resize_((rows, COLS))
            torch.testing.assert_close(
                compiled(y).cpu().float(),
                torch.nn.functional.gelu(x[:rows].float()).t(),
                atol=ATOL,
                rtol=RTOL,
                msg=f"at {rows} rows",
            )


def _tiled_gelu_scaled(x, scale):
    rows = x.shape[0]
    torch._check(rows >= MIN_ROWS)
    torch._check(rows <= MAX_ROWS)
    torch._check(rows % TILE == 0)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, torch.nn.functional.gelu(tile) * scale

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=0)
    return out


class TestNamedInputWithASymbolicTripCount(unittest.TestCase):
    """A named input turns on named-dim propagation, which must accept the
    walk's symbolic trip count as the size of its unnamed loop variable."""

    def setUp(self):
        torch._dynamo.reset()
        torch.manual_seed(0)

    def test_the_numbers_are_right_at_every_size(self):
        x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
        scale = torch.rand(COLS, dtype=torch.float16) + 0.5
        y = _declare(x)
        s = scale.to(DEVICE_NAME)
        declare_tensor_dim("C", COLS)
        name_tensor_dims(s, ["C"])
        compiled = torch.compile(_tiled_gelu_scaled, backend="inductor", fullgraph=True)
        for rows in SIZES:
            if y.size(0) != rows:
                y.resize_((rows, COLS))
            torch.testing.assert_close(
                compiled(y, s).cpu().float(),
                torch.nn.functional.gelu(x[:rows].float()) * scale.float(),
                atol=ATOL,
                rtol=RTOL,
                msg=f"at {rows} rows",
            )


if __name__ == "__main__":
    unittest.main()
