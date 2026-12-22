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

"""IR-level / mocked-IR unit tests for WhileLoop -> for_each_tile lowering.

No Spyre device or backend compiler is required. Covers five areas, each
in its own class group:
  1. Eager-mode sanity checks for fixture reference implementations: the
     nested for_each_tile fixture against plain matmul
     (TestNestedForEachTileFixture), and paged_gather_reference's row-count
     handling for Q-tiles shorter than the full sequence
     (TestPagedGatherReference).
  2. while_loop_bridge's generic while_loop -> coarse-tile-group bridge:
     CarryBinding/carry_bindings_for and splice_while_loop's buffer
     transplant, carry/xs-leaf read redirection, and mutated-carry
     re-read guard, exercised against hand-built mocks
     (TestCarryBindingsFor, TestSpliceWhileLoop).
  3. Per-trip indirect-index safety: SpyreKernel's sub-stick advance
     refusal (TestIndirectIndexStepGuard) and pass_utils.per_trip_index's
     splice trip-counter pin (TestPerTripIndex), both against hand-built
     synthetic inputs.
  4. for_each_tile_lowering's splice_while_loops pass and try_prove_
     for_each_tile shape prover, exercised against real ir.WhileLoop
     nodes built by lowering the vendored fixtures through GraphLowering
     (TestSpliceWhileLoops, TestTryProveForEachTile).
  5. Pass-pipeline registration: splice_while_loops runs first, ahead of
     every other pre-scheduling pass (TestPassPipelineRegistration).

For end-to-end compilation + numerical correctness against a CPU
reference, see test_for_each_tile_e2e.py.
"""

import operator
import unittest
from unittest import mock

import pytest
import torch
from torch._inductor.virtualized import V

from utils_inductor import EditRecordingList, expects_raise, loop_member_view

from for_each_tile_fixtures import (
    PAGE_HS,
    PAGE_LQ,
    capture_post_grad_while_loop,
    matmul_inputs,
    nested_forwarded_carry_fn,
    nested_forwarded_carry_old_value_fn,
    nested_split_m_then_k_fn,
    nested_split_m_then_k_reference,
    nested_two_inner_loops_shared_init_fn,
    paged_gather_inputs,
    paged_gather_reference,
    split_k_caller_init_fn,
    split_k_fn,
    split_k_private_transposed_init_fn,
    split_k_transposed_caller_init_fn,
    split_k_transposed_caller_init_two_carries_fn,
    split_m_elementwise_fn,
    split_m_fn,
    two_loops_shared_init_fn,
)
from torch_spyre._inductor.loop_carries import apply_loop_carries
from torch_spyre._inductor.loop_facts import (
    counted_loop_path,
    output_advance,
    read_advance,
)
from torch_spyre._inductor.loop_node import OpsView, all_ops, expand
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.wsr.for_each_tile_lowering import (
    try_prove_for_each_tile,
)


class TestNestedForEachTileFixture(unittest.TestCase):
    """Eager-mode sanity check for the nested for_each_tile fixture's reference."""

    # matmul_inputs() is fp32 at M,K,N=256,256,64: chunking K into 4 tiles
    # of 64 and summing the partial products reorders fp32 accumulation
    # relative to a single whole matmul, producing rounding noise beyond
    # assert_close's tight fp32 defaults (atol=1e-05, rtol=1.3e-06) -- not a
    # logic bug. Loosened explicitly rather than left at the default.
    ATOL = 2e-4
    RTOL = 1e-3

    def test_reference_matches_plain_matmul(self):
        (X, Y), expected = matmul_inputs()
        actual = nested_split_m_then_k_reference(X, Y)
        torch.testing.assert_close(actual, expected, atol=self.ATOL, rtol=self.RTOL)

    def test_eager_fn_matches_plain_matmul(self):
        (X, Y), expected = matmul_inputs()
        actual = nested_split_m_then_k_fn(X, Y)
        torch.testing.assert_close(actual, expected, atol=self.ATOL, rtol=self.RTOL)


class TestPagedGatherReference(unittest.TestCase):
    """Regression test for paged_gather_reference's row-count fix.

    paged_gather_reference used to hardcode PAGE_LQ as the accumulator's row
    count instead of deriving it from q.shape[0], so it crashed (rather than
    silently mismatching) as soon as a caller -- e.g. paged_gather_nested_
    reference, tiling Q into narrower row-tiles -- passed a Q shorter than
    the full sequence.
    """

    def test_accepts_q_tile_shorter_than_page_lq(self):
        pages, _, q = paged_gather_inputs()
        q_tile = q[: PAGE_LQ // 2]
        out = paged_gather_reference(pages, q_tile)
        self.assertEqual(out.shape, (PAGE_LQ // 2, PAGE_HS))


class TestCarryBindingsFor(unittest.TestCase):
    def test_fx_identity_detects_stride_repaired_passthrough_carry(self):
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            _body_fx_carry_is_passthrough,
        )

        fx_graph = torch.fx.Graph()
        carry = fx_graph.placeholder("carry")
        xs = fx_graph.placeholder("xs")
        updated = fx_graph.call_function(operator.add, (carry, 1))
        fx_graph.output((updated, xs))

        while_op = mock.Mock()
        while_op.body_subgraph.graph.module = torch.fx.GraphModule({}, fx_graph)

        self.assertFalse(_body_fx_carry_is_passthrough(while_op, 0))
        self.assertTrue(_body_fx_carry_is_passthrough(while_op, 1))

    def test_one_carry_positional_match(self):
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            CarryBinding,
            carry_bindings_for,
        )

        while_op = mock.Mock()
        while_op.carried_inputs = ["init0"]
        while_op.body_subgraph.graph.graph_outputs = ["out0"]

        bindings = carry_bindings_for(while_op)

        self.assertEqual(len(bindings), 1)
        self.assertIsInstance(bindings[0], CarryBinding)
        self.assertEqual(bindings[0].carry_index, 0)
        self.assertEqual(bindings[0].initial, "init0")
        self.assertEqual(bindings[0].body_output, "out0")
        self.assertTrue(bindings[0].scratch_name)

    def test_multiple_carries_preserve_order(self):
        from torch_spyre._inductor.wsr.while_loop_bridge import carry_bindings_for

        while_op = mock.Mock()
        while_op.carried_inputs = ["init0", "init1", "init2"]
        while_op.body_subgraph.graph.graph_outputs = ["out0", "out1", "out2"]

        bindings = carry_bindings_for(while_op)

        self.assertEqual([b.carry_index for b in bindings], [0, 1, 2])
        self.assertEqual([b.initial for b in bindings], ["init0", "init1", "init2"])
        self.assertEqual([b.body_output for b in bindings], ["out0", "out1", "out2"])
        # Every binding gets a distinct scratch name.
        names = [b.scratch_name for b in bindings]
        self.assertEqual(len(names), len(set(names)))

    def test_no_carries(self):
        from torch_spyre._inductor.wsr.while_loop_bridge import carry_bindings_for

        while_op = mock.Mock()
        while_op.carried_inputs = []
        while_op.body_subgraph.graph.graph_outputs = []

        bindings = carry_bindings_for(while_op)

        self.assertEqual(bindings, [])


class TestDelinearizeIndex(unittest.TestCase):
    """_delinearize_index: recovering per-dim coordinates from a flat index.

    Regression coverage for issue #5311: a dim whose own coordinate is a
    compile-time literal (an unrolled ``t[j]`` select) used to always
    recover coordinate 0 for ``j >= 2``, aliasing every such read onto
    whatever consumed coordinate 0 instead of raising or reading the right
    data.
    """

    def _delinearize(self, index, size, stride, offset, **kwargs):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _delinearize_index,
        )

        return _delinearize_index(index, size, stride, offset, **kwargs)

    def test_recovers_symbolic_coordinate_per_dim(self):
        import sympy

        i0, i1 = sympy.symbols("i0 i1")
        coords = self._delinearize(i0 * 8 + i1, size=[4, 8], stride=[8, 1], offset=0)
        self.assertEqual(coords, [i0, i1])

    def test_recovers_literal_coordinate_for_every_value_in_range(self):
        """Core #5311 repro: an all-literal index for j in 0..3, not just j < 2."""
        import sympy

        for j in range(4):
            index = sympy.Integer(1 * 4 + j)
            coords = self._delinearize(index, size=[2, 4], stride=[4, 1], offset=0)
            self.assertEqual(coords, [sympy.Integer(1), sympy.Integer(j)])

    def test_mixed_symbolic_and_literal_dims(self):
        import sympy

        i0 = sympy.Symbol("i0")
        index = i0 * 12 + 2 * 4 + 3 * 1
        coords = self._delinearize(index, size=[2, 3, 4], stride=[12, 4, 1], offset=0)
        self.assertEqual(coords, [i0, sympy.Integer(2), sympy.Integer(3)])

    def test_broadcast_dim_with_zero_stride_is_always_zero(self):
        import sympy

        i1 = sympy.Symbol("i1")
        coords = self._delinearize(i1, size=[4, 5], stride=[0, 1], offset=0)
        self.assertEqual(coords, [sympy.Integer(0), i1])

    def test_offset_is_subtracted_before_delinearizing(self):
        import sympy

        index = sympy.Integer(10 + 1 * 2 + 1)
        coords = self._delinearize(index, size=[2, 2], stride=[2, 1], offset=10)
        self.assertEqual(coords, [sympy.Integer(1), sympy.Integer(1)])

    def test_collision_on_shared_nonzero_stride_raises(self):
        import sympy

        i0 = sympy.Symbol("i0")
        with self.assertRaises(AssertionError):
            self._delinearize(i0 * 4, size=[4, 4], stride=[4, 4], offset=0)

    def test_out_of_range_literal_digit_raises(self):
        import sympy

        with self.assertRaises(AssertionError):
            self._delinearize(sympy.Integer(5), size=[3], stride=[1], offset=0)

    def test_leftover_constant_residual_raises(self):
        import sympy

        # 7 does not decompose evenly across a single size-2, stride-4 dim.
        with self.assertRaises(AssertionError):
            self._delinearize(sympy.Integer(7), size=[2], stride=[4], offset=0)

    def test_symbol_at_multiple_of_dim_stride_is_folded_into_that_dim(self):
        """Core #6407 repro: a reduction symbol flattened through a contiguous
        reshape enters as 512*d2 where the marker's dim stride is 64; .coeff(64)
        cannot see it, so it used to vanish from every coordinate, dropping the
        reduce axis from the composed read."""
        import sympy

        d0, d1, d2 = sympy.symbols("d0 d1 d2")
        coords = self._delinearize(
            64 * d0 + d1 + 512 * d2, size=[72, 64], stride=[64, 1], offset=0
        )
        self.assertEqual(coords, [8 * d2 + d0, d1])

    def test_stride_multiple_folds_into_a_constant_coordinate(self):
        """reshape(9, 8, 64)[:, 3, :].sum(0): the fold lands on a dim whose
        coordinate came from the constant part of the index."""
        import sympy

        d1, d2 = sympy.symbols("d1 d2")
        coords = self._delinearize(
            512 * d2 + d1 + 192, size=[72, 64], stride=[64, 1], offset=0
        )
        self.assertEqual(coords, [8 * d2 + 3, d1])

    def test_symbol_plus_constant_within_the_same_dim_recovers_both(self):
        """Core #6329 repro: the upper half of a tile's own
        ``t.chunk(2, dim=-1)`` reads column ``d1 + 12800`` from the full,
        unsliced tile -- a loop symbol AND a same-dim compile-time offset
        together. The symbol used to claim the whole dimension on its own,
        leaving the chunk-boundary constant with no dim left to peel into
        and raising instead of recovering ``d1 + 12800``.

        ``fold_into_any_dim=True`` matches the real call site for this
        case (``_InlineMarkerHandler.load`` with a marker that reads its
        upstream at its own strides, confirmed for the Granite
        silu(gate)*up fixture this issue was filed against) -- see
        ``test_symbol_plus_constant_without_fold_into_any_dim_raises``
        below for what happens without it."""
        import sympy

        d0, d1 = sympy.symbols("d0 d1")
        coords = self._delinearize(
            25600 * d0 + d1 + 12800,
            size=[64, 25600],
            stride=[25600, 1],
            offset=0,
            fold_into_any_dim=True,
        )
        self.assertEqual(coords, [d0, d1 + 12800])

    def test_symbol_plus_constant_without_fold_into_any_dim_raises(self):
        """The same index as above, but for a caller that does NOT compose
        coordinates through the marker's own strides (``fold_into_any_dim``
        defaults to False): combining the chunk-boundary digit with ``d1``'s
        symbol is only in-bounds once recomposed through those strides, so
        this must refuse rather than hand back a coordinate whose range
        nothing here can vouch for."""
        import sympy

        d0, d1 = sympy.symbols("d0 d1")
        with self.assertRaises(AssertionError):
            self._delinearize(
                25600 * d0 + d1 + 12800, size=[64, 25600], stride=[25600, 1], offset=0
            )

    def test_constant_carries_from_an_inner_dim_into_an_outer_symbol_dim(self):
        """A constant big enough to spill past the inner dim's own stride
        lands partly on the outer dim's symbol, the same carry a dense
        mixed-radix index already relies on (digit 2 of 37 in base 10
        carries into digit 1): 37450 over dim1's stride-1 width (size
        25600) leaves 1 full unit of dim0's stride 25600 behind, so dim0's
        symbol ``d0`` picks up that extra 1 on top of itself. Needs
        ``fold_into_any_dim=True`` for the same reason as the test above --
        both digits land on already-symbol-matched dims."""
        import sympy

        d0, d1 = sympy.symbols("d0 d1")
        coords = self._delinearize(
            25600 * d0 + d1 + 37450,
            size=[64, 25600],
            stride=[25600, 1],
            offset=0,
            fold_into_any_dim=True,
        )
        self.assertEqual(coords, [d0 + 1, d1 + 11850])

    def test_constant_spans_a_symbol_free_dim_and_a_symbol_bearing_dim(self):
        """A 3-dim constant that decomposes across a plain symbol-free
        middle dim (a bare digit, as before #6329) AND a symbol-bearing
        inner dim (a digit added onto its symbol, the new #6329 path) in
        the same index -- pinning that the two kinds of dim can both
        appear in one decomposition, not only in isolation. The inner dim's
        nonzero digit landing on ``d2`` needs ``fold_into_any_dim=True``;
        the symbol-free middle dim and dim0's own zero digit need no gate."""
        import sympy

        d0, d2 = sympy.symbols("d0 d2")
        coords = self._delinearize(
            800 * d0 + d2 + 250,
            size=[4, 8, 100],
            stride=[800, 100, 1],
            offset=0,
            fold_into_any_dim=True,
        )
        self.assertEqual(coords, [d0, sympy.Integer(2), d2 + 50])

    def test_symbol_plus_out_of_range_digit_still_raises(self):
        """A symbol on the dim does not relax the digit bound check: the
        constant's own digit (30000, independent of ``d1``'s value) still
        has to fit the dim's size (25600) on its own, same as a
        symbol-free dim's out-of-range digit always has. Passes
        ``fold_into_any_dim=True`` so the bound check -- not the
        fold_into_any_dim gate -- is what's under test."""
        import sympy

        d1 = sympy.Symbol("d1")
        with self.assertRaises(AssertionError):
            self._delinearize(
                d1 + 30000,
                size=[25600],
                stride=[1],
                offset=0,
                fold_into_any_dim=True,
            )

    def test_layout_without_foldable_dim_recovers_zero(self):
        """A [1, 1] tile (tile_size=1 over an [N, 1] operand) or a broadcast
        dim loads at index 0; with nothing left to fold, nothing must raise."""
        import sympy

        zero = sympy.Integer(0)
        for size, stride in (([1, 1], [1, 1]), ([4], [0])):
            with self.subTest(size=size, stride=stride):
                coords = self._delinearize(zero, size=size, stride=stride, offset=0)
                self.assertEqual(coords, [zero] * len(size))

    def test_leftover_term_indivisible_by_every_stride_raises(self):
        import sympy

        d0 = sympy.Symbol("d0")
        with self.assertRaises(AssertionError):
            self._delinearize(4 * d0, size=[4], stride=[8], offset=0)

    def test_symbolic_multiplier_leftover_term_raises(self):
        """512*s0*d2 is a row coordinate only if s0 is a size, which
        _delinearize_index cannot tell, so it raises instead of folding
        8*s0*d2. (s0*d2 itself never folds: with a unit-stride dim .coeff(1)
        takes it, and without one no stride divides its coefficient 1.)"""
        import sympy

        d0, d1, d2, s0 = sympy.symbols("d0 d1 d2 s0")
        with self.assertRaises(AssertionError):
            self._delinearize(
                64 * d0 + d1 + 512 * s0 * d2, size=[72, 64], stride=[64, 1], offset=0
            )

    def test_term_only_an_inner_stride_divides_raises(self):
        """tile.reshape(4, 2, 64) of a [2, 4, 64] tile reads 128*r + 64*b + c:
        only the inner stride 64 divides 128*r, and folding it there would
        give b + 2*r, out of bounds for size 4 once r >= 2."""
        import sympy

        r, b, c = sympy.symbols("r b c")
        with self.assertRaises(AssertionError):
            self._delinearize(
                128 * r + 64 * b + c, size=[2, 4, 64], stride=[256, 64, 1], offset=0
            )

    def test_inner_fold_allowed_when_composed_through_own_strides(self):
        """The same index with fold_into_any_dim: b + 2*r is out of range, but
        a caller composing through these strides reads the same element."""
        import sympy

        r, b, c = sympy.symbols("r b c")
        coords = self._delinearize(
            128 * r + 64 * b + c,
            size=[2, 4, 64],
            stride=[256, 64, 1],
            offset=0,
            fold_into_any_dim=True,
        )
        self.assertEqual(coords, [sympy.Integer(0), b + 2 * r, c])

    def test_reads_at_own_strides_tells_row_from_column_tiles(self):
        """A row tile of [4, 4, 64] reads its input at its own strides plus a
        per-trip offset; a column tile of [256, 128] reads at row stride 128
        against its own 64."""
        import sympy

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _reads_at_own_strides,
        )

        d0, d1, d2, u0 = sympy.symbols("d0 d1 d2 u0")
        row = 256 * d0 + 64 * d1 + d2 + 512 * u0
        self.assertTrue(
            _reads_at_own_strides(row, (d0, d1, d2), (2, 4, 64), (256, 64, 1))
        )
        column = 128 * d0 + d1 + 64 * u0
        self.assertFalse(_reads_at_own_strides(column, (d0, d1), (256, 64), (64, 1)))


class TestIndirectIndexStepGuard(unittest.TestCase):
    """_check_indirect_index_step refuses a sub-stick per-trip index advance."""

    def _arg(self, expr):
        from torch_spyre._C import DataFormats
        from torch_spyre._inductor.op_spec import TensorArg

        return TensorArg(
            is_input=True,
            arg_index=1,
            device_dtype=DataFormats.SENUINT32,
            device_size=[4],
            device_coordinates=[],
            allocation={},
            device_tile_advance_expr=expr,
        )

    def test_sub_stick_step_is_refused(self):
        import sympy
        from torch_spyre._inductor.spyre_kernel import SpyreKernel
        from torch_spyre._inductor.views import UnalignedStickSplit

        level = sympy.Symbol("L0")
        with self.assertRaises(UnalignedStickSplit):
            SpyreKernel._check_indirect_index_step(None, self._arg(2 * level))

    def test_whole_stick_step_is_allowed(self):
        import sympy
        from torch_spyre._inductor.spyre_kernel import SpyreKernel

        level = sympy.Symbol("L0")
        # B's [trips, 32] rows: one int32 stick; C's one-stick-per-entry: 32*E.
        SpyreKernel._check_indirect_index_step(None, self._arg(32 * level))
        SpyreKernel._check_indirect_index_step(None, self._arg(96 * level))

    def test_no_advance_is_allowed(self):
        from torch_spyre._inductor.spyre_kernel import SpyreKernel

        SpyreKernel._check_indirect_index_step(None, self._arg(None))

    @expects_raise
    def test_interleaved_multi_stick_index_row_is_refused(self):
        import sympy

        from torch_spyre._inductor.errors import Unsupported
        from torch_spyre._inductor.spyre_kernel import SpyreKernel

        row, level = sympy.symbols("row L0", integer=True)
        arg = self._arg(32 * level)
        arg.device_size = [2, 4, 32]
        arg.device_coordinates = [
            sympy.floor(row / 32),
            sympy.S.Zero,
            sympy.Mod(row, 32),
        ]
        with self.assertRaisesRegex(
            Unsupported, "index rows require adjacent physical sticks"
        ):
            SpyreKernel._check_indirect_index_step(None, arg)

    def test_adjacent_multi_stick_index_row_is_allowed(self):
        import sympy

        from torch_spyre._inductor.spyre_kernel import SpyreKernel

        row, level = sympy.symbols("row L0", integer=True)
        for sizes, coordinates in (
            ([4, 2, 32], [0, sympy.floor(row / 32), sympy.Mod(row, 32)]),
            ([2, 1, 32], [sympy.floor(row / 32), 0, sympy.Mod(row, 32)]),
            (
                [2, 2, 32],
                [
                    sympy.floor(row / 64),
                    sympy.Mod(sympy.floor(row / 32), 2),
                    sympy.Mod(row, 32),
                ],
            ),
        ):
            with self.subTest(sizes=sizes):
                arg = self._arg(64 * level)
                arg.device_size = sizes
                arg.device_coordinates = [sympy.sympify(c) for c in coordinates]
                SpyreKernel._check_indirect_index_step(None, arg)


class TestIndexRowAdjacentOrder(unittest.TestCase):
    """The rule shared by _check_indirect_index_step and the layout pass (#6545).

    ``interleaved_index_row_axes`` names the axes between a row's sticks;
    ``_index_row_adjacent_order`` moves them out, or gives up when no order
    makes the row adjacent.
    """

    def setUp(self):
        import sympy

        self.sympy = sympy
        self.row, self.batch = sympy.symbols("c1 c0", integer=True)

    def _sticks(self, sym, blocks=32):
        return self.sympy.floor(sym / blocks), self.sympy.Mod(sym, blocks)

    def test_batch_between_row_sticks_moves_outside(self):
        from torch_spyre._inductor.nonstick_dim_order import _index_row_adjacent_order
        from torch_spyre._inductor.pass_utils import interleaved_index_row_axes

        block, lane = self._sticks(self.row)
        coords = [block, self.batch, lane]
        self.assertEqual(interleaved_index_row_axes([2, 64, 32], coords), [1])
        self.assertEqual(_index_row_adjacent_order([2, 64, 32], coords), [1, 0, 2])

    def test_outermost_dims_stay_in_place(self):
        """A held dim another constraint put outermost is not moved."""
        from torch_spyre._inductor.nonstick_dim_order import _index_row_adjacent_order

        block, lane = self._sticks(self.row)
        coords = [self.sympy.S.Zero, block, self.batch, lane]
        self.assertEqual(
            _index_row_adjacent_order([3, 2, 64, 32], coords), [0, 2, 1, 3]
        )

    def test_adjacent_row_is_left_alone(self):
        from torch_spyre._inductor.nonstick_dim_order import _index_row_adjacent_order
        from torch_spyre._inductor.pass_utils import interleaved_index_row_axes

        block, lane = self._sticks(self.row)
        for sizes, coords in (
            ([64, 2, 32], [self.batch, block, lane]),
            ([2, 1, 32], [block, self.batch, lane]),  # an extent-1 axis is no gap
            ([64, 32], [self.batch, self.row]),  # a row within one stick
        ):
            with self.subTest(sizes=sizes):
                self.assertEqual(interleaved_index_row_axes(sizes, coords), [])
                self.assertIsNone(_index_row_adjacent_order(sizes, coords))

    def test_rows_that_split_each_other_are_not_reordered(self):
        """Moving one row's gap out would interleave the other: give up."""
        from torch_spyre._inductor.nonstick_dim_order import _index_row_adjacent_order

        a, b = self.row, self.batch
        coords = [self.sympy.floor(a / 32), self.sympy.floor(b / 32), (a + b) % 32]
        self.assertIsNone(_index_row_adjacent_order([2, 2, 32], coords))


class TestPerTripIndex(unittest.TestCase):
    """``per_trip_index`` pins a spliced loop's trip counter to zero.

    A spliced ``for_each_tile`` loop writes its trip counter ``u0`` into
    addresses (e.g. ``d0 + 32*u0``). It describes the address advance from
    one trip to the next, not an in-tile iteration axis; codegen already
    applies the advance once and pins ``u0`` to zero in the base
    coordinates. ``per_trip_index`` is that pin, shared with the layout
    passes. The device-level regression (a real multi-trip vector page
    gather) lives in ``test_for_each_tile_e2e.py::TestForEachTileTripRangesE2E``.
    """

    class _Hint:
        def __init__(self, loop_var, loop_var_range):
            self.loop_var = loop_var
            self.loop_var_range = loop_var_range

    class _FakeOp:
        def __init__(self, hints):
            self.dim_hints = hints

    def _u0(self):
        import sympy

        return sympy.Symbol("u0", integer=True)

    def test_no_hints_returns_index_unchanged(self):
        import sympy

        from torch_spyre._inductor.pass_utils import per_trip_index

        d0 = sympy.Symbol("d0")
        self.assertEqual(per_trip_index(self._FakeOp([]), d0), d0)
        self.assertEqual(per_trip_index(None, d0), d0)

    def test_pins_splice_var_to_zero(self):
        import sympy

        from torch_spyre._inductor.pass_utils import per_trip_index

        u0, d0 = self._u0(), sympy.Symbol("d0")
        out = per_trip_index(self._FakeOp([self._Hint(u0, 4)]), d0 + 32 * u0)
        self.assertEqual(out, d0)
        self.assertEqual(out.free_symbols, {d0})

    def test_input_expression_not_mutated(self):
        import sympy

        from torch_spyre._inductor.pass_utils import per_trip_index

        u0, d0 = self._u0(), sympy.Symbol("d0")
        idx = d0 + 32 * u0
        per_trip_index(self._FakeOp([self._Hint(u0, 4)]), idx)
        self.assertEqual(idx, d0 + 32 * u0)

    def test_hint_without_range_is_ignored(self):
        import sympy

        from torch_spyre._inductor.pass_utils import per_trip_index

        u0, d0 = self._u0(), sympy.Symbol("d0")
        idx = d0 + 32 * u0
        self.assertEqual(per_trip_index(self._FakeOp([self._Hint(u0, None)]), idx), idx)


class TestSpliceWhileLoop(unittest.TestCase):
    def test_scatter_clone_elision_requires_identity_and_exclusive_reader(self):
        from torch._inductor import ir
        from torch._inductor.sizevars import SizeVarAllocator

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        for case in (
            "identity",
            "computed_value",
            "other_input",
            "ranges",
            "clone_size",
            "update_size",
            "clone_stride",
            "update_stride",
            "clone_offset",
            "update_offset",
            "dtype",
            "update_dtype",
            "indexer",
            "extra_reader",
            "unknown_reader",
            "two_updates",
        ):
            with self.subTest(case=case):

                def layout():
                    return ir.FixedLayout(
                        torch.device("cpu"), torch.float32, [4, 8], [8, 1]
                    )

                placeholder = ir.InputBuffer(name="carry", layout=layout())
                storage = ir.InputBuffer(name="storage", layout=layout())
                clone_layout = layout()
                update_layout = layout()
                if case.startswith("clone_") or (
                    case.startswith("update_") and case != "update_dtype"
                ):
                    which, field = case.split("_")
                    changed = clone_layout if which == "clone" else update_layout
                    setattr(
                        changed,
                        field,
                        {"size": [8, 4], "stride": [1, 4], "offset": 1}[field],
                    )
                if case == "dtype":
                    clone_layout.dtype = torch.float16
                if case == "update_dtype":
                    update_layout.dtype = torch.float16

                def load(index):
                    value = V.ops.load(
                        "other" if case == "other_input" else "carry",
                        8 * index[0] + index[1] + int(case == "indexer"),
                    )
                    return V.ops.neg(value) if case == "computed_value" else value

                clone = ir.ComputedBuffer(
                    name="clone",
                    layout=clone_layout,
                    data=ir.Pointwise(
                        device=torch.device("cpu"),
                        dtype=clone_layout.dtype,
                        inner_fn=load,
                        ranges=[2, 8] if case == "ranges" else [4, 8],
                    ),
                )
                clone.operation_name = "clone_op"
                graph = mock.Mock()
                graph.sizevars = SizeVarAllocator()
                graph.operations = []
                graph.graph_outputs = []
                graph.name_to_buffer = {
                    "carry": placeholder,
                    "storage": storage,
                    "clone": clone,
                }
                graph.name_to_op = {"clone_op": clone}
                graph.get_dtype = lambda name: graph.name_to_buffer[name].get_dtype()
                while_op = mock.Mock()
                while_op.body_subgraph.graph.graph_inputs = {"carry": placeholder}

                with V.set_graph_handler(graph):
                    update = ir.ComputedBuffer(
                        name="scatter",
                        layout=ir.MutationLayoutSHOULDREMOVE(
                            ir.ReinterpretView(
                                data=ir.StorageBox(clone), layout=update_layout
                            )
                        ),
                        data=ir.Scatter(
                            device=torch.device("cpu"),
                            dtype=torch.float32,
                            ranges=[2, 8],
                            inner_fn=lambda index: V.ops.load(
                                "values", 8 * index[0] + index[1]
                            ),
                            output_indexer=lambda index: [
                                V.ops.indirect_indexing(
                                    V.ops.load("ids", index[0]), 4, check=False
                                ),
                                index[1],
                            ],
                        ),
                    )
                    update.operation_name = "scatter_op"
                    body = [clone, update]
                    if case in ("extra_reader", "unknown_reader"):
                        reader = ir.ComputedBuffer(
                            name="reader",
                            layout=layout(),
                            data=ir.Pointwise(
                                device=torch.device("cpu"),
                                dtype=torch.float32,
                                inner_fn=lambda index: V.ops.load(
                                    "carry", 8 * index[0] + index[1]
                                ),
                                ranges=[4, 8],
                            ),
                        )
                        reader.operation_name = "reader_op"
                        if case == "unknown_reader":
                            reader = mock.Mock(spec=["get_read_writes", "inputs"])
                            reader.inputs = []
                            reader.get_read_writes = mock.Mock(
                                side_effect=NotImplementedError
                            )
                        body.append(reader)
                    if case == "two_updates":
                        body.append(update)
                    binding = bridge.CarryBinding(0, storage, clone, "scratch")
                    result = bridge._rewire_accumulator_output(
                        graph, while_op, binding, body, storage
                    )

                if case == "identity":
                    # The scatter is the update: it stays a mutation, now of
                    # the storage, and declares no carry.
                    self.assertEqual(result, [update])
                    self.assertIs(update.layout.get_buffer(), storage)
                    self.assertFalse(hasattr(storage, "_loop_carry_record"))
                else:
                    # The clone is the update: it is declared and stays pure
                    # until apply_loop_carries.
                    self.assertIs(result[0], clone)
                    self.assertIs(clone.layout, clone_layout)
                    self.assertEqual(storage._loop_carry_record.update_name, "clone")
                    self.assertIs(clone._loop_carry_record, storage._loop_carry_record)

    def test_accumulator_view_tags_backing_storage(self):
        """A view-backed carry records ownership on its mutable Buffer."""
        from torch._inductor import ir

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        def computed_buffer(name, size, stride):
            data = mock.MagicMock(spec=ir.Pointwise)
            data.ranges = list(size)
            op = ir.ComputedBuffer(
                name=name,
                layout=ir.FixedLayout(
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                    size=list(size),
                    stride=list(stride),
                ),
                data=data,
            )
            op.operation_name = name
            return op

        storage = computed_buffer("carry_storage", (2, 3), (3, 1))
        target = ir.ReinterpretView(
            data=ir.StorageBox(storage),
            layout=ir.FixedLayout(
                device=torch.device("cpu"),
                dtype=torch.float32,
                size=[3, 2],
                stride=[1, 3],
            ),
        )
        real_input = ir.TensorBox(target)
        producer = computed_buffer("carry_update", (3, 2), (2, 1))
        binding = bridge.CarryBinding(
            carry_index=0,
            initial=real_input,
            body_output=producer,
            scratch_name="unused_scratch",
        )
        graph = mock.Mock()
        graph.operations = []
        graph.mark_buffer_mutated = mock.Mock()

        with V.set_graph_handler(graph):
            body_ops = bridge._rewire_accumulator_output(
                graph,
                mock.Mock(),
                binding,
                [producer],
                real_input,
            )

        self.assertEqual(body_ops, [producer])
        # The splice declares the carry and leaves the update pure; the view
        # is what apply_loop_carries will make it write through.
        self.assertIsInstance(producer.layout, ir.FixedLayout)
        record = storage._loop_carry_record
        self.assertEqual(record.storage_name, "carry_storage")
        self.assertEqual(record.update_name, "carry_update")
        self.assertIs(record.storage_view, target)
        self.assertIs(producer._loop_carry_record, record)
        self.assertFalse(hasattr(target, "_loop_carry_record"))

    def test_removes_while_op_and_inserts_body_ops(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        body_op_a = mock.Mock(name="body_op_a", spec=["get_operation_name"])
        body_op_b = mock.Mock(name="body_op_b", spec=["get_operation_name"])
        multi_output = mock.Mock(name="multi_output")
        multi_output.inputs = []

        before = mock.Mock(name="before")
        before.inputs = []

        while_op = mock.Mock()
        # Not in a loop node: a bare Mock would invent a _loop_chain.
        while_op._loop_chain = ()
        while_op.mutation_outputs = []
        while_op.carried_inputs = []
        while_op.inputs = []
        while_op.body_subgraph.graph.graph_outputs = []
        while_op.body_subgraph.graph.graph_inputs = {}
        while_op.body_subgraph.graph.operations = [body_op_a, body_op_b]
        while_op.body_subgraph.graph.name_to_op = {}
        while_op.body_subgraph.graph.name_to_buffer = {}

        graph = mock.Mock()
        graph.operations = [before, while_op, multi_output]
        graph.name_to_op = {}
        graph.name_to_buffer = {}
        graph.buffers = []

        spliced = bridge.splice_while_loop(graph, while_op, carries=[])

        self.assertEqual(spliced, [body_op_a, body_op_b])
        self.assertNotIn(while_op, graph.operations)
        self.assertIn(body_op_a, graph.operations)
        self.assertIn(body_op_b, graph.operations)

    def test_drops_the_while_ops_mutation_outputs(self):
        """A MutationOutput naming the removed while_op as producer is unregistered.

        It declares the body's write to an additional input, e.g.
        for_each_tile(out=...)'s destination; after the splice the body's own write
        declares it, and a buffer whose producer is gone must not stay behind.
        """
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        body_op = mock.Mock(name="body_op", spec=["get_operation_name"])
        mutation = mock.Mock(name="mutation")
        kept = mock.Mock(name="kept")

        while_op = mock.Mock()
        # Not in a loop node: a bare Mock would invent a _loop_chain.
        while_op._loop_chain = ()
        while_op.mutation_outputs = [mutation]
        while_op.carried_inputs = []
        while_op.inputs = []
        while_op.body_subgraph.graph.graph_outputs = []
        while_op.body_subgraph.graph.graph_inputs = {}
        while_op.body_subgraph.graph.operations = [body_op]
        while_op.body_subgraph.graph.name_to_op = {}
        while_op.body_subgraph.graph.name_to_buffer = {}

        graph = mock.Mock()
        graph.operations = [while_op]
        graph.name_to_op = {}
        graph.name_to_buffer = {"buf9": mutation, "buf1": kept}
        graph.buffers = [kept, mutation]

        bridge.splice_while_loop(graph, while_op, carries=[])

        self.assertEqual(graph.name_to_buffer, {"buf1": kept})
        self.assertEqual(graph.buffers, [kept])

    def test_splices_at_while_op_position(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        body_op = mock.Mock(name="body_op", spec=["get_operation_name"])
        before = mock.Mock(name="before")
        before.inputs = []
        after = mock.Mock(name="after")
        after.inputs = []

        while_op = mock.Mock()
        # Not in a loop node: a bare Mock would invent a _loop_chain.
        while_op._loop_chain = ()
        while_op.mutation_outputs = []
        while_op.carried_inputs = []
        while_op.inputs = []
        while_op.body_subgraph.graph.graph_outputs = []
        while_op.body_subgraph.graph.graph_inputs = {}
        while_op.body_subgraph.graph.operations = [body_op]
        while_op.body_subgraph.graph.name_to_op = {}
        while_op.body_subgraph.graph.name_to_buffer = {}

        graph = mock.Mock()
        graph.operations = [before, while_op, after]
        graph.name_to_op = {}
        graph.name_to_buffer = {}
        graph.buffers = []

        bridge.splice_while_loop(graph, while_op, carries=[])

        self.assertEqual(graph.operations, [before, body_op, after])

    def test_direct_input_ref_and_buffer_transplant_with_real_carry(self):
        """Regression coverage for Bug A (buffer transplant) and Bug B
        (carry/xs-leaf read-side redirection), using mocks that exercise the
        actual code paths rather than just silencing AttributeErrors.

        Shape: one carry (index 0, a pass-through: body_output IS the
        placeholder) plus one non-carry xs leaf (index 1). consumer_op has
        no `.data` (so it is not routed through redirect_computed_buffer_
        reads/ComputedBuffer reconstruction -- that machinery needs a real
        frozen ComputedBuffer and is exercised end-to-end against real
        compiled graphs in test_for_each_tile_e2e.py instead); it
        holds direct .inputs references to both placeholders, mirroring
        DynamicScalar/ExternKernelOut's real read shape. producer_op is a
        distinct op that "produces" the carry's own buffer, standing in for
        an op whose output must become visible to the outer graph
        (Bug A's regression surface).
        """
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        carry_placeholder = mock.Mock(name="carry_placeholder", spec=["get_name"])
        carry_placeholder.get_name.return_value = "while_loop_body_graph_0_0_arg0_1"

        xs_placeholder = mock.Mock(name="xs_placeholder", spec=["get_name"])
        xs_placeholder.get_name.return_value = "while_loop_body_graph_0_0_arg1_1"

        real_carry_init = mock.Mock(name="real_carry_init", spec=["get_name"])
        real_carry_init.get_name.return_value = "outer_carry_buf"

        real_xs_input = mock.Mock(name="real_xs_input", spec=["get_name"])
        real_xs_input.get_name.return_value = "outer_xs_buf"

        # consumer_op has no `.data` -- direct-object-reference read shape
        # (DynamicScalar/ExternKernelOut), routed through
        # _substitute_direct_input_refs, not redirect_computed_buffer_reads.
        consumer_op = mock.Mock(
            name="consumer_op", spec=["get_operation_name", "inputs"]
        )
        consumer_op.get_operation_name.return_value = "consumer_op"
        consumer_op.inputs = [carry_placeholder, xs_placeholder]

        produced_buf = mock.Mock(name="produced_buf", spec=["get_name"])
        produced_buf.get_name.return_value = "while_loop_body_graph_0_0_buf5"

        producer_op = mock.Mock(
            name="producer_op",
            spec=["get_operation_name", "get_outputs", "inputs"],
        )
        producer_op.get_operation_name.return_value = "producer_op"
        producer_op.get_outputs.return_value = [produced_buf]
        producer_op.inputs = []

        while_op = mock.Mock()
        # Not in a loop node: a bare Mock would invent a _loop_chain.
        while_op._loop_chain = ()
        while_op.mutation_outputs = []
        while_op.carried_inputs = [real_carry_init]
        while_op.inputs = [real_carry_init, real_xs_input]
        while_op.body_subgraph.graph.graph_outputs = [carry_placeholder]
        while_op.body_subgraph.graph.graph_inputs = {
            "while_loop_body_graph_0_0_arg0_1": carry_placeholder,
            "while_loop_body_graph_0_0_arg1_1": xs_placeholder,
        }
        while_op.body_subgraph.graph.operations = [producer_op, consumer_op]
        while_op.body_subgraph.graph.name_to_op = {"producer_op": producer_op}
        while_op.body_subgraph.graph.name_to_buffer = {
            "while_loop_body_graph_0_0_buf5": produced_buf
        }
        while_op.body_subgraph.graph.mutated_buffers = {
            "while_loop_body_graph_0_0_buf5"
        }

        graph = mock.Mock()
        graph.operations = [while_op]
        graph.name_to_op = {}
        graph.name_to_buffer = {}
        graph.buffers = []
        graph.mutated_buffers = set()

        carries = bridge.carry_bindings_for(while_op)
        self.assertEqual(len(carries), 1)

        bridge.splice_while_loop(graph, while_op, carries)

        # Bug B: consumer_op's direct .inputs references to both
        # placeholders must be rewritten to the real outer-graph objects --
        # the carry (pass-through: body_output IS the placeholder) to
        # while_op.carried_inputs[0], the xs leaf to while_op.inputs[1].
        self.assertEqual(consumer_op.inputs, [real_carry_init, real_xs_input])

        # Bug A: producer_op's own output buffer must become visible to the
        # OUTER graph's registries, not just the (mocked) inner body_graph's.
        self.assertIn("while_loop_body_graph_0_0_buf5", graph.name_to_buffer)
        self.assertIs(
            graph.name_to_buffer["while_loop_body_graph_0_0_buf5"], produced_buf
        )
        self.assertIn(produced_buf, graph.buffers)
        self.assertEqual(graph.name_to_op.get("producer_op"), producer_op)
        self.assertIn("while_loop_body_graph_0_0_buf5", graph.mutated_buffers)

    def test_mutated_carry_read_elsewhere_detected_as_extra_reader(self):
        """A read of a mutated carry's placeholder AFTER its own producer
        is a write-after-read hazard: ``_extra_readers_of_placeholder`` is
        what ``splice_while_loop`` now consults to find it (see
        ``_snapshot_carry_placeholder``'s docstring) -- rather than the
        earlier design this test used to cover, where any such read raised
        ``RuntimeError`` outright. That guard was superseded by commit
        75058820's snapshot mechanism: a hazardous read is now redirected
        to a pre-write snapshot of the carry's old value instead of being
        rejected, since online-softmax's own `correction = exp(m - m_new)`
        legitimately needs both m's old and new values in the same pass
        (see test_carry_mode_online_softmax). This test covers the
        detection step in isolation, at the mock level; the fixture above
        is the end-to-end proof the resulting snapshot is numerically
        correct.
        """
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        # A second, unrelated op that reads the mutated carry's own
        # per-iteration output after its producer has already run.
        rogue_reader = mock.Mock(
            name="rogue_reader",
            spec=["get_operation_name", "get_name", "get_read_writes"],
        )
        rogue_reader.get_operation_name.return_value = "rogue_reader"
        rogue_reader.get_name.return_value = None
        rogue_dep = mock.Mock(name="rogue_dep", spec=["name"])
        rogue_dep.name = "while_loop_body_graph_0_0_arg0_1"
        rogue_reader.get_read_writes.return_value = mock.Mock(reads=[rogue_dep])

        producer = mock.Mock(name="producer", spec=["get_operation_name", "get_name"])
        producer.get_operation_name.return_value = "producer"
        producer.get_name.return_value = "while_loop_body_graph_0_0_buf7"

        extra_readers = bridge._extra_readers_of_placeholder(
            "while_loop_body_graph_0_0_arg0_1",
            "while_loop_body_graph_0_0_buf7",
            [producer, rogue_reader],
        )

        self.assertEqual(extra_readers, [rogue_reader])

    def test_read_before_producer_is_not_an_extra_reader(self):
        """A read of the placeholder that happens at-or-before the
        producer's own position is safe by program order (it sees the OLD
        value, same as the producer computing the new one from it) -- only
        reads AFTER the producer are write-after-read hazards.
        """
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        producer = mock.Mock(name="producer", spec=["get_operation_name", "get_name"])
        producer.get_operation_name.return_value = "producer"
        producer.get_name.return_value = "while_loop_body_graph_0_0_buf7"

        safe_reader = mock.Mock(
            name="safe_reader",
            spec=["get_operation_name", "get_name", "get_read_writes"],
        )
        safe_reader.get_operation_name.return_value = "safe_reader"
        safe_reader.get_name.return_value = None
        safe_dep = mock.Mock(name="safe_dep", spec=["name"])
        safe_dep.name = "while_loop_body_graph_0_0_arg0_1"
        safe_reader.get_read_writes.return_value = mock.Mock(reads=[safe_dep])

        extra_readers = bridge._extra_readers_of_placeholder(
            "while_loop_body_graph_0_0_arg0_1",
            "while_loop_body_graph_0_0_buf7",
            [safe_reader, producer],
        )

        self.assertEqual(extra_readers, [])

    def test_get_read_writes_failure_raises_unsupported(self):
        """A post-producer op whose get_read_writes() raises must not be
        silently treated as "doesn't read the placeholder" -- that could
        mask a real write-after-read hazard. See Unsupported's use here.
        """
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch_spyre._inductor.errors import Unsupported

        producer = mock.Mock(name="producer", spec=["get_operation_name", "get_name"])
        producer.get_operation_name.return_value = "producer"
        producer.get_name.return_value = "while_loop_body_graph_0_0_buf7"

        broken_reader = mock.Mock(
            name="broken_reader",
            spec=["get_operation_name", "get_name", "get_read_writes"],
        )
        broken_reader.get_operation_name.return_value = "broken_reader"
        broken_reader.get_name.return_value = None
        broken_reader.get_read_writes.side_effect = RuntimeError("boom")

        with self.assertRaises(Unsupported):
            bridge._extra_readers_of_placeholder(
                "while_loop_body_graph_0_0_arg0_1",
                "while_loop_body_graph_0_0_buf7",
                [producer, broken_reader],
            )


def _find_while_loop_ir_op(fn, args):
    """Compile fn(*args) under GraphLowering and return the WhileLoop ir.Operation.

    Uses the same capture_post_grad_while_loop entry point the fixture
    module offers, then re-lowers the returned FX graph module through a
    fresh GraphLowering to reach the ir.Operation level this prover
    operates on (mirrors how CustomPreSchedulingPasses receives graph.operations).

    GraphLowering.run() requires an active V.fake_mode with a real
    ShapeEnv (WhileLoop.create's unbacked-symbol renaming touches
    V.fake_mode.shape_env.unbacked_renamings unconditionally) -- the
    fake_mode/shape_env the original torch.compile trace already attached
    to this graph module's own node.meta["val"] fake tensors is reused here,
    since any unbacked symbols the graph already refers to only exist in
    that original shape_env.
    """
    from torch._inductor.graph import GraphLowering
    from torch._inductor import ir

    _out, gm = capture_post_grad_while_loop(fn, args)

    fake_mode = None
    for node in gm.graph.nodes:
        val = node.meta.get("val") if hasattr(node, "meta") else None
        candidate = getattr(val, "fake_mode", None)
        if candidate is not None:
            fake_mode = candidate
            break
    assert fake_mode is not None, "could not recover a fake_mode from gm node.meta"

    graph = GraphLowering(gm, example_inputs=list(args), shape_env=fake_mode.shape_env)
    with V.set_graph_handler(graph), V.set_fake_mode(fake_mode):
        graph.run(*args)
    while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
    assert len(while_ops) == 1, f"expected exactly one WhileLoop, got {len(while_ops)}"
    return while_ops[0]


def _find_while_loop_ir_op_with_spyre_cmp_lowerings(fn, args):
    """Like _find_while_loop_ir_op, but patches only the Spyre comparison
    lowerings into lowering.lowerings for the duration of graph.run().

    Only cmp overloads (eq/ne/lt/le/gt/ge) are injected -- NOT the full
    enable_spyre_lowerings() CM -- because that CM also activates Spyre's
    batchmatmul lowering, which the CPU GraphLowering codegen cannot handle.
    The body subgraph contains a matmul and would fail with
    ``unknown reduction_type=batchmatmul`` if any matmul lowering were live.
    """
    import contextlib
    from torch._inductor.graph import GraphLowering
    from torch._inductor import ir
    import torch._inductor.lowering as ind_lowering
    from torch_spyre._inductor.lowering import spyre_lowerings

    _out, gm = capture_post_grad_while_loop(fn, args)

    fake_mode = None
    for node in gm.graph.nodes:
        val = node.meta.get("val") if hasattr(node, "meta") else None
        candidate = getattr(val, "fake_mode", None)
        if candidate is not None:
            fake_mode = candidate
            break
    assert fake_mode is not None, "could not recover a fake_mode from gm node.meta"

    # Identify the cmp overloads registered in spyre_lowerings.
    _CMP_OPS = {
        torch.ops.aten.eq,
        torch.ops.aten.ne,
        torch.ops.aten.lt,
        torch.ops.aten.le,
        torch.ops.aten.gt,
        torch.ops.aten.ge,
    }
    cmp_patch = {}
    for overload, fn_impl in spyre_lowerings.items():
        try:
            packet = overload.overloadpacket
        except AttributeError:
            continue
        if packet in _CMP_OPS:
            cmp_patch[overload] = fn_impl

    @contextlib.contextmanager
    def _patch_cmp():
        saved = {}
        for ov, fn_impl in cmp_patch.items():
            saved[ov] = ind_lowering.lowerings.get(ov)
            ind_lowering.lowerings[ov] = fn_impl
        try:
            yield
        finally:
            for ov, prev in saved.items():
                if prev is None:
                    ind_lowering.lowerings.pop(ov, None)
                else:
                    ind_lowering.lowerings[ov] = prev

    graph = GraphLowering(gm, example_inputs=list(args), shape_env=fake_mode.shape_env)
    with V.set_graph_handler(graph), V.set_fake_mode(fake_mode):
        with _patch_cmp():
            graph.run(*args)
    while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
    assert len(while_ops) == 1, f"expected exactly one WhileLoop, got {len(while_ops)}"
    return while_ops[0]


class TestCarryRealInputOwnership(unittest.TestCase):
    """The in-place-guard predicate on real IR buffers (no device)."""

    def _computed(self, name, size=(2, 3), stride=(3, 1)):
        from torch._inductor import ir

        data = mock.MagicMock(spec=ir.Pointwise)
        data.ranges = list(size)
        op = ir.ComputedBuffer(
            name=name,
            layout=ir.FixedLayout(
                torch.device("cpu"), torch.float32, list(size), list(stride)
            ),
            data=data,
        )
        op.operation_name = name
        return op

    def _graph(self, ops, inputs=(), outputs=(), never_reuse=()):
        class _G:
            def __init__(self):
                self.operations = list(ops)
                self.graph_inputs = {n: None for n in inputs}
                self.never_reuse_buffers = set(never_reuse)

            def get_output_names(self):
                return list(outputs)

        return _G()

    def test_private_in_graph_buffer_is_owned(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        buf = self._computed("carry_buf")
        self.assertTrue(
            bridge._carry_real_input_is_private(self._graph([buf]), object(), buf, 0)
        )

    def test_graph_input_is_not_owned(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        buf = self._computed("carry_buf")
        self.assertFalse(
            bridge._carry_real_input_is_private(
                self._graph([buf], inputs=["carry_buf"]), object(), buf, 0
            )
        )

    def _view(self, storage, size, stride, offset=0):
        from torch._inductor import ir

        return ir.ReinterpretView(
            data=ir.StorageBox(storage),
            layout=ir.FixedLayout(
                torch.device("cpu"), torch.float32, list(size), list(stride), offset
            ),
        )

    def test_aliased_view_of_graph_input_is_not_owned(self):
        """Ownership resolves the storage; a view of a graph input is not."""
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        storage = self._computed("carry_storage")
        view = self._view(storage, [3, 2], [1, 3])
        self.assertFalse(
            bridge._carry_real_input_is_private(
                self._graph([storage], inputs=["carry_storage"]),
                object(),
                ir.TensorBox(view),
                0,
            )
        )

    def test_view_of_private_storage_is_owned(self):
        """A view of compiler-created scratch is owned (zero-copy), not copied
        (the #4838 SDPA case)."""
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        storage = self._computed("carry_storage")
        view = self._view(storage, [3, 2], [1, 3])
        self.assertTrue(
            bridge._carry_real_input_is_private(
                self._graph([storage]), object(), ir.TensorBox(view), 0
            )
        )

    def test_storage_shared_with_loop_operand_is_not_owned(self):
        """This loop may use the storage only through this carry's own slot."""
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_buf")

        class _While:
            carried_inputs = [storage]
            additional_inputs = [storage]

        self.assertFalse(
            bridge._carry_real_input_is_private(
                self._graph([storage]), _While(), storage, 0
            )
        )

    def test_full_span_relayout_accepts_dense_permutation(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 3), stride=(3, 1))
        view = self._view(storage, [3, 2], [1, 3])
        self.assertTrue(bridge._is_full_span_relayout(view.layout, storage.layout))

    def test_full_span_relayout_accepts_sympy_integer_layouts(self):
        """Real Inductor layouts use sympy.Integer; the predicate needs Python
        ints, so the proof must concretize before calling it."""
        import sympy

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        storage = ir.FixedLayout(
            torch.device("cpu"),
            torch.float32,
            [sympy.Integer(64), sympy.Integer(256)],
            [sympy.Integer(256), sympy.Integer(1)],
            sympy.Integer(0),
        )
        view = ir.FixedLayout(
            torch.device("cpu"),
            torch.float32,
            [sympy.Integer(256), sympy.Integer(64)],
            [sympy.Integer(1), sympy.Integer(256)],
            sympy.Integer(0),
        )
        self.assertTrue(bridge._is_full_span_relayout(view, storage))

    def test_symbolic_layout_values_are_not_full_span(self):
        import sympy

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 3), stride=(3, 1))
        symbol = sympy.Symbol("s0", integer=True, positive=True)
        for field, value in (
            ("size", [symbol, 2]),
            ("stride", [1, symbol]),
            ("offset", 64 * symbol),
        ):
            with self.subTest(field=field):
                view = self._view(storage, [3, 2], [1, 3])
                setattr(view.layout, field, value)
                self.assertFalse(
                    bridge._is_full_span_relayout(view.layout, storage.layout)
                )

    def test_non_integer_layout_values_are_not_full_span(self):
        import sympy

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 3), stride=(3, 1))
        for value in (sympy.Rational(13, 4), sympy.oo, sympy.nan):
            with self.subTest(value=value):
                view = self._view(storage, [3, 2], [1, 3])
                view.layout.size[0] = value
                self.assertFalse(
                    bridge._is_full_span_relayout(view.layout, storage.layout)
                )

    def test_malformed_layout_raises(self):
        import sympy

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 3), stride=(3, 1))
        with self.assertRaises(AttributeError):
            bridge._is_full_span_relayout(object(), storage.layout)
        view = self._view(storage, [3, 2], [1, 3])
        view.layout.offset = object()
        with self.assertRaises(sympy.SympifyError):
            bridge._is_full_span_relayout(view.layout, storage.layout)

    def test_full_span_relayout_surfaces_density_check_errors(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 3), stride=(3, 1))
        view = self._view(storage, [3, 2], [1, 3])
        for error in (AssertionError, RuntimeError, TypeError, ValueError):
            with (
                self.subTest(error=error),
                mock.patch(
                    "torch._prims_common._is_non_overlapping_and_dense_or_false",
                    side_effect=error("density proof defect"),
                ),
            ):
                with self.assertRaisesRegex(error, "density proof defect"):
                    bridge._is_full_span_relayout(view.layout, storage.layout)

    def test_offset_view_is_not_full_span(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 4), stride=(4, 1))
        view = self._view(storage, [2, 4], [4, 1], offset=1)
        self.assertFalse(bridge._is_full_span_relayout(view.layout, storage.layout))

    def test_overlapping_view_is_not_full_span(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 2), stride=(2, 1))
        view = self._view(storage, [2, 2], [1, 1])
        self.assertFalse(bridge._is_full_span_relayout(view.layout, storage.layout))

    def test_zero_stride_view_is_not_full_span(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 4), stride=(4, 1))
        view = self._view(storage, [2, 4], [1, 0])
        self.assertFalse(bridge._is_full_span_relayout(view.layout, storage.layout))

    def test_holed_backing_is_not_full_span(self):
        """A dense view over a holed/overlapping backing must not qualify:
        the logical element copy never writes the hole addresses the view
        would read."""
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 2), stride=(3, 1))
        view = self._view(storage, [2, 2], [2, 1])
        self.assertFalse(bridge._is_full_span_relayout(view.layout, storage.layout))

    def test_offset_backing_is_not_full_span(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(2, 2), stride=(2, 1))
        storage.layout.offset = 1
        view = self._view(storage, [2, 2], [2, 1])
        self.assertFalse(bridge._is_full_span_relayout(view.layout, storage.layout))

    def test_rank_changing_view_is_not_full_span(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        storage = self._computed("carry_storage", size=(6,), stride=(1,))
        view = self._view(storage, [2, 3], [3, 1])
        self.assertFalse(bridge._is_full_span_relayout(view.layout, storage.layout))

    def test_copy_source_resolves_full_span_view_and_plain_buffer(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        storage = self._computed("carry_storage", size=(2, 3), stride=(3, 1))
        view = self._view(storage, [3, 2], [1, 3])
        got_storage, got_layout = bridge._copy_source_and_view(ir.TensorBox(view))
        self.assertIs(got_storage, storage)
        self.assertEqual(list(got_layout.size), [3, 2])
        got_storage2, got_layout2 = bridge._copy_source_and_view(storage)
        self.assertIs(got_storage2, storage)
        self.assertIsNone(got_layout2)

    def test_materialize_carry_copy_of_view_is_identity_plus_view(self):
        """The caller-view copy is one identity copy of the storage, the carry
        target a view over it, with empty origins and the input untouched."""
        import types

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        storage = self._computed("carry_storage", size=(2, 3), stride=(3, 1))
        view = self._view(storage, [3, 2], [1, 3])
        while_op = types.SimpleNamespace(get_name=lambda: "while_op")
        graph = self._graph([while_op])
        graph.name_to_op = {}
        graph.name_to_buffer = {}
        graph.buffers = []
        graph.qualify_name = lambda n: n
        binding = types.SimpleNamespace(scratch_name="carry0", carry_index=0)

        class _SizeVars:
            def statically_known_true(self, expr):
                return False

            def statically_known_equals(self, a, b):
                return a == b

            def guard_or_false(self, expr):
                return False

        class _Graph:
            sizevars = _SizeVars()

        with V.set_graph_handler(_Graph()):
            target = bridge._materialize_carry_copy(
                graph, while_op, ir.TensorBox(view), binding
            )
        self.assertIsInstance(target, ir.ReinterpretView)
        self.assertEqual(list(target.layout.size), [3, 2])
        self.assertEqual(list(target.layout.stride), [1, 3])
        copies = [
            op
            for op in graph.operations
            if "while_loop_carry_copy_" in (op.get_name() or "")
        ]
        self.assertEqual(len(copies), 1)
        # identity copy of the backing storage (nonsquare, same size/stride),
        # empty origins
        self.assertEqual(list(copies[0].layout.size), [2, 3])
        self.assertEqual(list(copies[0].layout.stride), [3, 1])
        self.assertEqual(list(copies[0].data.ranges), [2, 3])
        self.assertFalse(copies[0].origins)

    def test_copy_source_refuses_unprovable_view(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        storage = self._computed("carry_storage", size=(2, 4), stride=(4, 1))
        view = self._view(storage, [2, 2], [4, 1], offset=1)
        with self.assertRaises(bridge.Unsupported):
            bridge._copy_source_and_view(ir.TensorBox(view))

    def test_snapshot_of_view_copies_storage_and_preserves_direct_view(self):
        import types

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        storage = self._computed("carry_storage", size=(2, 3), stride=(3, 1))
        view = self._view(storage, [3, 2], [1, 3])
        placeholder = ir.InputBuffer(name="carry_placeholder", layout=view.layout)
        producer = self._computed("carry_update", size=(3, 2), stride=(1, 3))
        reader = types.SimpleNamespace(inputs=[placeholder])
        graph = self._graph([])
        graph.name_to_op = {}
        graph.name_to_buffer = {}
        graph.buffers = []
        graph.qualify_name = lambda name: name
        graph.sizevars = types.SimpleNamespace(
            statically_known_true=lambda expr: False,
            statically_known_equals=lambda a, b: a == b,
            guard_or_false=lambda expr: False,
        )
        with V.set_graph_handler(graph):
            body = bridge._snapshot_carry_placeholder(
                graph,
                "carry_placeholder",
                "carry_update",
                ir.TensorBox(view),
                [reader],
                [producer, reader],
            )

        snapshot = body[0]
        self.assertEqual(body[1:], [producer, reader])
        self.assertEqual(list(snapshot.layout.size), [2, 3])
        self.assertEqual(list(snapshot.layout.stride), [3, 1])
        self.assertFalse(snapshot.origins)
        target = reader.inputs[0]
        self.assertIsInstance(target, ir.ReinterpretView)
        self.assertEqual(list(target.layout.size), [3, 2])
        self.assertEqual(list(target.layout.stride), [1, 3])
        self.assertIs(bridge._storage_buffer(target), snapshot)

    def test_copy_source_refuses_lazy_view(self):
        """A lazy PermuteView/SliceView reports the BACKING layout from
        get_layout(), so accepting it as backing identity would drop the
        transform; only a ReinterpretView is accepted."""
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        lazy = mock.MagicMock(spec=ir.BaseView)
        self.assertFalse(isinstance(lazy, ir.ReinterpretView))
        with self.assertRaises(bridge.Unsupported):
            bridge._copy_source_and_view(lazy)

    def test_storage_name_of_scalar_constant_is_none(self):
        """ShapeAsConstantBuffer/NoneAsConstantBuffer are IRNodes, not Buffers,
        and their get_name() raises; scalars must yield None, not crash."""
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        self.assertIsNone(bridge._storage_name(ir.NoneAsConstantBuffer()))
        self.assertIsNone(bridge._storage_name(ir.ShapeAsConstantBuffer(expr=1)))

    def test_scalar_additional_input_does_not_crash_scan(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor import ir

        storage = self._computed("carry_buf")

        class _While:
            carried_inputs = [storage]
            additional_inputs = [ir.NoneAsConstantBuffer()]

        self.assertTrue(
            bridge._carry_real_input_is_private(
                self._graph([storage]), _While(), storage, 0
            )
        )

    def test_unknown_reader_is_not_owned(self):
        import torch_spyre._inductor.wsr.while_loop_bridge as bridge

        buf = self._computed("carry_buf")

        class _BadReader:
            def get_read_writes(self):
                raise RuntimeError("cannot statically read this op")

        self.assertFalse(
            bridge._carry_real_input_is_private(
                self._graph([buf, _BadReader()]), object(), buf, 0
            )
        )

    def test_other_reader_is_not_owned(self):
        import sympy

        import torch_spyre._inductor.wsr.while_loop_bridge as bridge
        from torch._inductor.dependencies import MemoryDep

        buf = self._computed("carry_buf")

        class _Reader:
            def __init__(self, dep):
                self._dep = dep

            def get_read_writes(self):
                return mock.Mock(reads=[self._dep], writes=set())

        dep = MemoryDep("carry_buf", sympy.Symbol("d0"), (2,), ())
        self.assertFalse(
            bridge._carry_real_input_is_private(
                self._graph([buf, _Reader(dep)]), object(), buf, 0
            )
        )


class TestSpliceWhileLoops(unittest.TestCase):
    def tearDown(self):
        # Every graph _run_graph lowered records the raw edits splicing made: a
        # pass edits graph.operations only through the loop_node helpers.
        for recorded in getattr(self, "_recorded", []):
            self.assertEqual(recorded.edits, [], "raw edits of graph.operations")

    def test_nested_reduction_result_survives_splicing_and_deadcode(self):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import splice_while_loops

        values = torch.ones(3, 4, 32, 64)
        counts = torch.ones(3, 1, 32)
        init = torch.zeros(32, 64)
        graph = self._run_graph(nested_forwarded_carry_fn, (values, counts, init))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            operations = list(all_ops(graph.operations))
            names = {op.get_name() for op in operations} | set(graph.graph_inputs)
            self.assertTrue(set(graph.get_output_names()) <= names)
            self.assertFalse(
                any(getattr(op, "_nested_carry_forward", False) for op in operations),
                "a shared-storage carry needs no outer handoff copy",
            )
            self.assertTrue(
                any(
                    getattr(op, "_loop_carry_record", None) is not None
                    and (member := loop_member_view(op)) is not None
                    and member.loop_group_id == (0, 1)
                    for op in operations
                )
            )

    def test_nested_reduction_private_copy_handoff_stays_in_outer_loop(self):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import splice_while_loops

        graph = self._run_graph(
            nested_forwarded_carry_old_value_fn,
            (torch.ones(3, 4, 32, 64), torch.ones(3, 1, 32), torch.zeros(32, 64)),
        )
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            copies = [
                op
                for op in all_ops(graph.operations)
                if getattr(op, "_nested_carry_forward", False)
            ]
            self.assertEqual(len(copies), 1)
            self.assertEqual(loop_member_view(copies[0]).loop_group_id, (0,))
            names = {op.get_name() for op in all_ops(graph.operations)}
            self.assertTrue(set(graph.get_output_names()) <= names)

    @staticmethod
    def _advances(reader, record, source_name, copy_name):
        """Per-level advance (in elements) of the consumer's read of the staged copy,
        and of the direct read of the source that replaces it."""
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.loop_facts import read_advance
        from torch_spyre._inductor.loop_node import inherit_loop_membership
        from torch_spyre._inductor.read_copy_elision import _clone_direct_consumer

        def read_of(op, name):
            (dep,) = [
                d
                for d in op.get_read_writes().reads
                if isinstance(d, MemoryDep) and d.name == name
            ]
            return read_advance(op, dep)

        direct = _clone_direct_consumer(reader, record)
        # As ``_prove_matmul_direct_read`` does: the probe stands in for the consumer.
        inherit_loop_membership(reader, direct)
        return read_of(reader, copy_name), read_of(direct, source_name)

    def _run_graph(self, fn, args):
        """Lower fn(*args) through a fresh GraphLowering and return it.

        Mirrors _find_while_loop_ir_op's fake_mode/shape_env recovery above:
        GraphLowering.run() requires an active V.fake_mode with a real
        ShapeEnv (WhileLoop.create's unbacked-symbol renaming touches
        V.fake_mode.shape_env.unbacked_renamings unconditionally), so the
        fake_mode the original torch.compile trace attached to this graph
        module's own node.meta["val"] fake tensors is reused here.
        """
        from torch._inductor.graph import GraphLowering

        _out, gm = capture_post_grad_while_loop(fn, args)

        fake_mode = None
        for node in gm.graph.nodes:
            val = node.meta.get("val") if hasattr(node, "meta") else None
            candidate = getattr(val, "fake_mode", None)
            if candidate is not None:
                fake_mode = candidate
                break
        assert fake_mode is not None, "could not recover a fake_mode from gm node.meta"

        # Lowered on the captured graph's OWN placeholders, not on `args`:
        # dynamo/AOT order the post-grad graph's placeholders by nothing the
        # caller controls (e.g. a fixture that visits acc0.t() before the tiled
        # operands gets arg0=acc0), so feeding `args` positionally binds inputs
        # to the wrong placeholders and blows up in lowering on a shape
        # mismatch. Fake tensors are what the real Inductor pipeline runs
        # GraphLowering on anyway (same pattern as TestConsumeTileDimMarkers).
        placeholders = [
            node.meta["val"] for node in gm.graph.nodes if node.op == "placeholder"
        ]
        graph = GraphLowering(
            gm, example_inputs=placeholders, shape_env=fake_mode.shape_env
        )
        with V.set_graph_handler(graph), V.set_fake_mode(fake_mode):
            graph.run(*placeholders)
        graph.operations = EditRecordingList(graph.operations)
        self._recorded = [*getattr(self, "_recorded", []), graph.operations]
        return graph

    def _rewrite_counter_constant(self, while_op, which, mapping, carry=0):
        """Rewrite constants in a counter carry's init ('init') or step ('step')."""
        from torch._inductor.ops_handler import WrapperHandler

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _unwrap_to_buffer,
        )

        class _Rewrite(WrapperHandler):
            def constant(self, value, dtype):
                return super().constant(mapping.get(value, value), dtype)

        buf = _unwrap_to_buffer(
            while_op.carried_inputs[carry]
            if which == "init"
            else while_op.body_subgraph.graph.graph_outputs[carry]
        )
        data = buf.data
        original = data.inner_fn

        def inner_fn(*args, **kwargs):
            with V.set_ops_handler(_Rewrite(V.ops)):
                return original(*args, **kwargs)

        object.__setattr__(data, "inner_fn", inner_fn)
        self.addCleanup(object.__setattr__, data, "inner_fn", original)

    def test_unprovable_counter_raises_unsupported_and_names_the_reason(self):
        from torch._inductor import ir

        from torch_spyre._inductor.errors import Unsupported
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        cases = (
            ("init", {0: 1}, "fill value is 1, not 0"),
            ("step", {1: 2}, "advances the counter by 2, not 1"),
        )
        for which, mapping, expected in cases:
            with self.subTest(which=which):
                (X, Y), _ref = matmul_inputs()
                graph = self._run_graph(split_k_fn, (X, Y))
                (while_op,) = [
                    op for op in graph.operations if isinstance(op, ir.WhileLoop)
                ]
                self._rewrite_counter_constant(while_op, which, mapping)

                with V.set_graph_handler(graph):
                    with self.assertRaisesRegex(Unsupported, expected):
                        splice_while_loops(graph)

    def test_loop_without_a_counter_read_raises_unsupported(self):
        # The prover accepts, but the body has no scalar read of its counter to
        # take the loop variable from. That used to leave the WhileLoop in the
        # graph (which compiles to wrong results); it must raise instead.
        from torch._inductor import ir

        from torch_spyre._inductor.errors import Unsupported
        from torch_spyre._inductor.wsr import for_each_tile_lowering as lowering

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_k_fn, (X, Y))
        self.assertTrue(any(isinstance(op, ir.WhileLoop) for op in graph.operations))

        with V.set_graph_handler(graph):
            with mock.patch.object(lowering, "_body_loop_var", return_value=None):
                with self.assertRaisesRegex(
                    Unsupported, "no scalar read of its counter"
                ):
                    lowering.splice_while_loops(graph)

    def test_a_symint_operand_the_body_reads_splices(self):
        # The SymInt operand drops out of while_op.inputs, so the bridge rebuilds
        # the operand list. The body names the same symbol as the parent, so
        # the spliced body stays bound and no WhileLoop is left behind.
        from torch._inductor import ir

        from torch_spyre._inductor.wsr import for_each_tile_lowering as lowering

        x = torch.randn(128, 64)
        torch._dynamo.mark_dynamic(x, 0)
        graph = self._run_graph(_length_scaled_fn, (x,))
        (loop,) = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertLess(
            len(loop.inputs), len(loop.body_subgraph.graph.graph_inputs), loop.inputs
        )

        with V.set_graph_handler(graph):
            lowering.splice_while_loops(graph)

        self.assertFalse(any(isinstance(op, ir.WhileLoop) for op in graph.operations))

    @expects_raise
    def test_a_symint_operand_the_body_names_differently_is_refused(self):
        # If the body's placeholder were a symbol other than the operand's own,
        # the spliced reads would name a symbol the parent never binds. Refuse
        # that at the splice instead of failing later on a missing symbol.
        import sympy
        from torch._inductor import ir

        from torch_spyre._inductor.errors import Unsupported
        from torch_spyre._inductor.wsr import for_each_tile_lowering as lowering

        x = torch.randn(128, 64)
        torch._dynamo.mark_dynamic(x, 0)
        graph = self._run_graph(_length_scaled_fn, (x,))
        (loop,) = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        body_inputs = loop.body_subgraph.graph.graph_inputs
        (name,) = [k for k, v in body_inputs.items() if isinstance(v, sympy.Expr)]
        body_inputs[name] = sympy.Symbol("s_unbound", integer=True, positive=True)

        with V.set_graph_handler(graph):
            with self.assertRaisesRegex(Unsupported, "does not bind"):
                lowering.splice_while_loops(graph)

    def test_every_nested_level_is_checked(self):
        # Break only the INNER loop's step: the outer loop splices fine, then the
        # inner loop is found and must still be refused.
        from torch._inductor import ir

        from torch_spyre._inductor.errors import Unsupported
        from torch_spyre._inductor.wsr import for_each_tile_lowering as lowering

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(nested_split_m_then_k_fn, (X, Y))
        outer_loops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(outer_loops), 1)

        real_prove = lowering.try_prove_for_each_tile
        calls = []

        def prove(while_op):
            calls.append(while_op.get_name())
            if len(calls) == 2:  # the inner loop, found after the outer is spliced
                return lowering.ProverResult(accepted=False, reason="inner broken")
            return real_prove(while_op)

        with V.set_graph_handler(graph):
            with mock.patch.object(lowering, "try_prove_for_each_tile", prove):
                with self.assertRaisesRegex(Unsupported, "inner broken"):
                    lowering.splice_while_loops(graph)
        self.assertEqual(len(calls), 2)

    def test_map_mode_group_gets_loop_info(self):
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_m_fn, (X, Y))
        with V.set_graph_handler(graph):
            self.assertTrue(
                any(isinstance(op, ir.WhileLoop) for op in graph.operations)
            )

            splice_while_loops(graph)
            expand(graph)

            self.assertFalse(
                any(isinstance(op, ir.WhileLoop) for op in graph.operations)
            )
            tiled_ops = [op for op in graph.operations if loop_member_view(op)]
            self.assertTrue(
                tiled_ops, "expected at least one op with loop_member stamped"
            )
            for op in tiled_ops:
                info = loop_member_view(op)
                self.assertEqual(info.loop_group_id, (0,))

    # The tile extent ``_into_caller_tensor`` uses for each out_dim.
    INTO_EXTENT = {0: 64, 1: 32}

    def _into_caller_tensor(self, out_dim=0, reverse=False):
        """``X @ Y`` tiled along ``out_dim`` with ``out=dest``, lowered to IR."""
        from torch_spyre._inductor.wsr.for_each_tile import for_each_tile

        def fn(X, Y, dest):
            def body(_, ops):
                x, y = ops
                return None, x @ y

            for_each_tile(
                body,
                (X, Y),
                dims=(0, None) if out_dim == 0 else (None, 1),
                tile_size=self.INTO_EXTENT[out_dim],
                out_dim=out_dim,
                out=dest,
                reverse=reverse,
            )

        (X, Y), _ref = matmul_inputs()
        with torch.no_grad():
            return self._run_graph(fn, (X, Y, torch.zeros(X.shape[0], Y.shape[1])))

    def test_out_dim_int_write_advances_one_tile_per_trip(self):
        """``out_dim=int`` writes at the step counter, which equals the loop variable.

        The counter starts at 0 and steps by 1, so the spliced write is no Scatter but
        a Pointwise whose index moves by one 64-row tile of the destination per trip.
        """
        from torch._inductor import ir

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        graph = self._into_caller_tensor()
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)
            writes = [
                op
                for op in graph.operations
                if isinstance(
                    getattr(op, "layout", None), ir.MutationLayoutSHOULDREMOVE
                )
            ]
            self.assertEqual(len(writes), 1, writes)
            (write,) = writes
            self.assertIsInstance(write.data, ir.Pointwise)
            self.assertIn(write.layout.get_buffer().get_name(), graph.graph_inputs)
            (dep,) = write.get_read_writes().writes
        (loop_var,) = [s for s in dep.index.free_symbols if s.name.startswith("u")]
        columns = write.layout.real_layout().size[-1]
        self.assertEqual(dep.index.coeff(loop_var), 64 * columns)

    def test_out_dim_int_with_reverse_is_refused(self):
        """Under ``reverse=True`` the position is computed from the counter: refused."""
        from torch_spyre._inductor.errors import Unsupported
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        graph = self._into_caller_tensor(reverse=True)
        with (
            V.set_graph_handler(graph),
            self.assertRaisesRegex(
                Unsupported, r"reverse=True, which is not supported"
            ),
        ):
            splice_while_loops(graph)

    @staticmethod
    def _counter_write(graph):
        """The loop, its ``out_dim=int`` write, and the carry that write reads."""
        from torch._inductor import ir

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _counter_indexed_writes,
        )

        (while_op,) = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        ((op, (carry,)),) = _counter_indexed_writes(while_op)
        return while_op, op, carry

    def test_out_dim_int_write_position_is_extent_times_counter(self):
        """Tile ``i`` is written at ``extent * counter + row`` along ``out_dim``.

        The frontend computes those rows in separate body buffers, which the
        evaluation follows back to the counter. Every other dim is written in place.
        """
        import sympy

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _index_buffers,
            _scatter_position,
        )

        for out_dim, extent in self.INTO_EXTENT.items():
            with self.subTest(out_dim=out_dim):
                graph = self._into_caller_tensor(out_dim=out_dim)
                with V.set_graph_handler(graph):
                    while_op, op, _ = self._counter_write(graph)
                    buffers = _index_buffers(while_op.body_subgraph.graph)
                    index, position, recorder = _scatter_position(op.data, buffers)
                self.assertEqual(recorder.unexpected, [])
                ((_, _, counter),) = recorder.loads
                expected = list(index)
                expected[out_dim] = extent * counter + index[out_dim]
                self.assertEqual([sympy.expand(e) for e in position], expected)

    def test_out_dim_int_write_that_may_not_fit_is_refused(self):
        """A write the destination does not provably hold for every trip is refused.

        Spyre does not bounds-check the write. Told it runs one trip more than the
        destination has tiles for, the loop's write is no longer lowered.
        """
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _counter_write_dim,
            try_prove_for_each_tile,
        )

        graph = self._into_caller_tensor()
        with V.set_graph_handler(graph):
            while_op, op, carry = self._counter_write(graph)
            trips = try_prove_for_each_tile(while_op).trip_count
            self.assertEqual(_counter_write_dim(while_op, op, carry, trips), (0, None))
            dim, why = _counter_write_dim(while_op, op, carry, trips + 1)
        self.assertIsNone(dim)
        self.assertIn("less than the", why)

    def test_counter_proofs_cover_the_step_counter_carry(self):
        """The init and step proofs hold for the frontend's own counter carry too.

        The ``out_dim=int`` write reads that counter, not the loop's. Stepped by 2
        it no longer equals the loop variable, and the step proof says so.
        """
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _counter_init_failure,
            _counter_step_failure,
        )

        graph = self._into_caller_tensor()
        with V.set_graph_handler(graph):
            while_op, _, carry = self._counter_write(graph)
            self.assertNotEqual(carry, 0)
            self.assertIsNone(_counter_init_failure(while_op, carry))
            self.assertIsNone(_counter_step_failure(while_op, carry))
            self._rewrite_counter_constant(while_op, "step", {1: 2}, carry=carry)
            self.assertIn("by 2, not 1", _counter_step_failure(while_op, carry))

    def test_private_in_graph_fill_keeps_single_buffer(self):
        """A compiler-owned in-graph `torch.zeros` fill is not copied."""
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_k_fn, (X, Y))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)
        copies = [
            op
            for op in graph.operations
            if "while_loop_carry_copy_" in (op.get_name() or "")
        ]
        self.assertFalse(
            copies, "a private in-graph fill must keep the single-buffer path"
        )

    def test_caller_init_gets_private_pre_loop_copy(self):
        """A caller tensor used as init gets one private pre-loop copy, and no
        graph input is left as an in-place mutation target."""
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), ref = matmul_inputs()
        acc0 = torch.zeros_like(ref)
        graph = self._run_graph(split_k_caller_init_fn, (X, Y, acc0))
        input_names = set(graph.graph_inputs.keys())
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            apply_loop_carries(graph)
            expand(graph)
        copies = [
            op
            for op in graph.operations
            if "while_loop_carry_copy_" in (op.get_name() or "")
        ]
        self.assertEqual(
            len(copies), 1, "caller-owned init must get exactly one pre-loop copy"
        )
        mutators = [
            op
            for op in graph.operations
            if isinstance(getattr(op, "layout", None), ir.MutationLayoutSHOULDREMOVE)
        ]
        self.assertTrue(mutators, "expected an in-place accumulator")
        copy_idx = graph.operations.index(copies[0])
        for op in mutators:
            self.assertLess(
                copy_idx,
                graph.operations.index(op),
                "the pre-loop copy must precede the in-place accumulator",
            )
            self.assertNotIn(
                op.layout.get_buffer().get_name(),
                input_names,
                "no graph input may be used as an in-place mutation target",
            )

    def test_private_transposed_init_keeps_single_buffer(self):
        """A permuted view of compiler-created scratch must not be copied
        (#4838: private storage stays zero-copy)."""
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_k_private_transposed_init_fn, (X, Y))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)
        copies = [
            op
            for op in graph.operations
            if "while_loop_carry_copy_" in (op.get_name() or "")
        ]
        self.assertFalse(
            copies, "a private permuted-view init must keep the single-buffer path"
        )

    def test_transposed_caller_init_gets_private_view_copy(self):
        """A transposed view init must splice via one identity storage copy and
        leave the caller's graph input unmutated (regression: #4838)."""
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), ref = matmul_inputs()
        acc0 = torch.randn(ref.shape[1], ref.shape[0])  # [N, M], nonzero
        graph = self._run_graph(split_k_transposed_caller_init_fn, (X, Y, acc0))
        input_names = set(graph.graph_inputs.keys())
        with V.set_graph_handler(graph):
            splice_while_loops(graph)  # must not raise
            apply_loop_carries(graph)
            expand(graph)
        copies = [
            op
            for op in graph.operations
            if "while_loop_carry_copy_" in (op.get_name() or "")
        ]
        self.assertEqual(
            len(copies), 1, "transposed caller init must get one pre-loop copy"
        )
        # the copy is an identity copy of the backing storage (acc0 [N, M]),
        # with empty origins
        self.assertEqual(list(copies[0].layout.size), [64, 256])
        self.assertEqual(list(copies[0].layout.stride), [256, 1])
        self.assertFalse(copies[0].origins)
        mutators = [
            op
            for op in graph.operations
            if isinstance(getattr(op, "layout", None), ir.MutationLayoutSHOULDREMOVE)
        ]
        self.assertTrue(mutators, "expected an in-place accumulator")
        for op in mutators:
            self.assertNotIn(
                op.layout.get_buffer().get_name(),
                input_names,
                "no graph input may be used as an in-place mutation target",
            )

    def test_every_sibling_loops_markers_are_found_through_the_live_list(self):
        """Each loop's marker map is keyed by the list lookup_marker_dim reads.

        splice_while_loops edits graph.operations in place, so the map of the
        first of two sibling loops is not left under the id of a list a later
        splice replaced.
        """
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr import for_each_tile_lowering as lowering

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(two_loops_shared_init_fn, (X, Y))
        lowering.clear_marker_maps()
        with V.set_graph_handler(graph):
            lowering.splice_while_loops(graph)
            live = lowering._MARKER_MAPS.get(id(graph.operations), {})
            by_name = {op.get_name(): op for op in all_ops(graph.operations)}
            groups = {
                loop_member_view(by_name[name]).loop_group_id
                for name, _dep in live
                if name in by_name
            }
        self.assertEqual(list(lowering._MARKER_MAPS), [id(graph.operations)])
        self.assertEqual(groups, {(0,), (1,)})

    def test_every_nested_loops_markers_are_found_through_the_live_list(self):
        """Two inner loops in one outer loop: each splice edits graph.operations in
        place, so both inner loops' maps share the one key lookup_marker_dim reads.

        A map holds only the consumers of its own loop's group, so merging them
        cannot let one loop's marker answer for another loop's op.
        """
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr import for_each_tile_lowering as lowering

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(nested_two_inner_loops_shared_init_fn, (X, Y))
        lowering.clear_marker_maps()
        with V.set_graph_handler(graph):
            lowering.splice_while_loops(graph)
            live = lowering._MARKER_MAPS.get(id(graph.operations), {})
            by_name = {op.get_name(): op for op in all_ops(graph.operations)}
            groups = {
                loop_member_view(by_name[name]).loop_group_id
                for name, _dep in live
                if name in by_name
            }
        self.assertEqual(list(lowering._MARKER_MAPS), [id(graph.operations)])
        self.assertEqual(groups, {(0, 1), (0, 2)})

    def test_two_loops_sharing_init_get_independent_buffers(self):
        """Two loops sharing one in-graph init must not write the same buffer."""
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(two_loops_shared_init_fn, (X, Y))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            apply_loop_carries(graph)
            expand(graph)
        copies = [
            op
            for op in graph.operations
            if "while_loop_carry_copy_" in (op.get_name() or "")
        ]
        self.assertGreaterEqual(
            len(copies), 1, "a shared init must be copied for the second loop"
        )
        targets = {
            op.layout.get_buffer().get_name()
            for op in graph.operations
            if isinstance(getattr(op, "layout", None), ir.MutationLayoutSHOULDREMOVE)
        }
        self.assertGreaterEqual(
            len(targets),
            2,
            "the two loops must accumulate into distinct buffers (independent init)",
        )

    def test_carry_mode_group_gets_loop_info(self):
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.loop_node import LoopCarryRecord
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_k_fn, (X, Y))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)

            self.assertFalse(
                any(isinstance(op, ir.WhileLoop) for op in graph.operations)
            )
            tiled_ops = [op for op in graph.operations if loop_member_view(op)]
            self.assertTrue(
                tiled_ops, "expected at least one op with loop_member stamped"
            )
            for op in tiled_ops:
                info = loop_member_view(op)
                self.assertEqual(info.loop_group_id, (0,))

            records_by_name = {
                op.get_name(): record
                for op in graph.operations
                if isinstance(
                    record := getattr(op, "_loop_carry_record", None),
                    LoopCarryRecord,
                )
            }
            storage_records = {
                name: record
                for name, record in records_by_name.items()
                if record.storage_name == name
            }
            self.assertTrue(storage_records, "expected loop-carry storage metadata")
            for storage_name, record in storage_records.items():
                self.assertIn(record.update_name, records_by_name)
                self.assertIs(records_by_name[record.update_name], record)
                self.assertEqual(records_by_name[storage_name], record)

    def test_nested_late_created_ops_inherit_ancestor_loop_info(self):
        """Inner splice-created markers and snapshots belong to both loops."""
        from torch._inductor import ir
        from torch._inductor.virtualized import V

        from for_each_tile_fixtures import (
            attention_inputs,
            nested_online_softmax_fn,
        )
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        graph = self._run_graph(nested_online_softmax_fn, attention_inputs())
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)

        self.assertFalse(any(isinstance(op, ir.WhileLoop) for op in graph.operations))

        markers = [
            op
            for op in graph.operations
            if getattr(op, "tile_marker_dim", None) is not None
        ]
        self.assertTrue(markers, "expected surviving STAR_DEP_KEPT markers")
        self.assertIn(
            (0, 1),
            {loop_member_view(op).loop_group_id for op in markers},
            "an inner marker synthesized during its splice lost the outer level",
        )

        snapshots = [
            op
            for op in graph.operations
            if "while_loop_carry_snapshot" in op.get_name()
        ]
        self.assertTrue(snapshots, "expected the online-softmax carry snapshot")
        for op in snapshots:
            self.assertEqual(loop_member_view(op).loop_group_id, (0, 1))

    def test_noncontiguous_input_materialization_streams_one_tile(self):
        """A prefix view is staged one tile at a time after loop splicing."""
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.wsr import for_each_tile
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            identity_load,
            splice_while_loops,
        )

        def tile_sequence(x):
            def body(_, operands):
                (x_tile,) = operands
                return None, x_tile * 2

            _, out = for_each_tile(
                body,
                (x,),
                dims=(2,),
                tile_size=64,
                out_dim=2,
            )
            return out

        # A KV-cache prefix has a gap after every head: the physical sequence
        # extent is 320 while the logical prefix passed to attention is 256.
        backing = torch.randn(1, 8, 320, 128)
        prefix = backing[:, :, :256, :]
        self.assertEqual(prefix.stride(), (327680, 40960, 128, 1))

        graph = self._run_graph(tile_sequence, (prefix,))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)

            identities = [
                (op, identity)
                for op in graph.operations
                if isinstance(op, ir.ComputedBuffer)
                and (identity := identity_load(op)) is not None
            ]
            input_copies = [
                (op, identity)
                for op, identity in identities
                if identity[0] in graph.graph_input_names
            ]
            self.assertEqual(len(input_copies), 1)
            input_copy, (source_name, source_index, identity_indices) = input_copies[0]

            # WhileLoop.create originally materializes [4, 64, 1, 8, 128].
            # Once spliced into a four-trip counted loop, retaining that shape
            # would copy the complete prefix on every trip.  The compiler must
            # instead reuse one compact [Lk_tile, H, D] staging buffer.
            self.assertEqual(list(input_copy.data.ranges), [1, 64, 1, 8, 128])
            self.assertEqual(list(input_copy.layout.size), [1, 64, 1, 8, 128])
            self.assertEqual(list(input_copy.layout.stride), [0, 128, 0, 8192, 1])
            self.assertEqual(source_index.coeff(identity_indices[0]), 8192)
            self.assertEqual(source_index.coeff(identity_indices[3]), 40960)

            loop_var = input_copy.dim_hints[0].loop_var
            self.assertIsNotNone(loop_var)
            direct_readers = []
            for consumer in graph.operations:
                reads = [
                    dep
                    for dep in consumer.get_read_writes().reads
                    if isinstance(dep, MemoryDep) and dep.name == input_copy.get_name()
                ]
                if reads:
                    direct_readers.append(consumer)
                for dep in reads:
                    self.assertEqual(dep.index.coeff(loop_var), 0)

            non_identity_readers = [
                reader for reader in direct_readers if identity_load(reader) is None
            ]
            self.assertEqual(
                len(non_identity_readers),
                1,
                [
                    (reader.get_name(), identity_load(reader))
                    for reader in direct_readers
                ],
            )
            direct_record = non_identity_readers[0]._read_copy_elision_record
            self.assertEqual(direct_record.copy_name, input_copy.get_name())
            self.assertEqual(direct_record.source_name, source_name)

            self.assertFalse(
                any(
                    loop_member_view(op) and list(op.data.ranges) == [4, 64, 1, 8, 128]
                    for op, _identity in identities
                ),
                "the full-cache exact-stride copy remained inside the loop",
            )

    def test_nested_noncontiguous_input_materialization_streams_one_tile(self):
        """Nested head/Lk maps compose into one direct graph-input read."""
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep
        from torch._inductor.virtualized import V

        from torch_spyre._inductor.wsr import for_each_tile
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            identity_load,
            splice_while_loops,
        )

        def nested_tile_sequence(x):
            x = x.contiguous()

            def head_body(_, head_operands):
                (x_head,) = head_operands

                def sequence_body(_, sequence_operands):
                    (x_tile,) = sequence_operands
                    return None, x_tile * 2

                _, head_out = for_each_tile(
                    sequence_body,
                    (x_head,),
                    dims=(3,),
                    tile_size=64,
                    out_dim=3,
                )
                return None, head_out

            _, out = for_each_tile(
                head_body,
                (x,),
                dims=(0,),
                tile_size=1,
                out_dim=0,
            )
            return out

        backing = torch.randn(4, 2, 1, 320, 128)
        prefix = backing[:, :, :, :256, :]
        graph = self._run_graph(nested_tile_sequence, (prefix,))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)

            identities = [
                (op, identity)
                for op in graph.operations
                if isinstance(op, ir.ComputedBuffer)
                and (identity := identity_load(op)) is not None
            ]
            input_copies = [
                (op, identity)
                for op, identity in identities
                if identity[0] in graph.graph_input_names
            ]
            self.assertEqual(len(input_copies), 1)
            input_copy, (source_name, _source_index, _identity_indices) = input_copies[
                0
            ]

            direct_readers = [
                op
                for op in graph.operations
                if isinstance(op, ir.ComputedBuffer)
                and hasattr(op, "_read_copy_elision_record")
                and op._read_copy_elision_record.copy_name == input_copy.get_name()
            ]
            self.assertEqual(len(direct_readers), 1)
            direct_reader = direct_readers[0]
            direct_record = direct_reader._read_copy_elision_record
            self.assertTrue(
                direct_reader.data.origins,
                "rewriting the nested identity erased its FX provenance",
            )
            self.assertEqual(direct_record.copy_name, input_copy.get_name())
            self.assertEqual(direct_record.source_name, source_name)

            self.assertEqual(loop_member_view(direct_reader).loop_group_id, (0, 1))
            # Per level, outermost first: the consumer reads the staged copy one
            # head tile further each outer trip, and the direct read of the source
            # (what replaces the copy) moves by its own source stride.
            self.assertEqual(
                self._advances(
                    direct_reader, direct_record, source_name, input_copy.get_name()
                ),
                ((65536, 8192), (81920, 8192)),
            )

            self.assertFalse(
                any(
                    op is not input_copy and identity[0] == input_copy.get_name()
                    for op, identity in identities
                ),
                "an intermediate head-tile identity survived chain contraction",
            )

            direct_reads = [
                dep
                for dep in direct_reader.get_read_writes().reads
                if isinstance(dep, MemoryDep) and dep.name == input_copy.get_name()
            ]
            self.assertEqual(len(direct_reads), 1)

    def test_nested_invariant_input_materialization_streams_one_tile(self):
        """An outer-invariant input can still advance in the inner loop."""
        from torch._inductor import ir

        from torch_spyre._inductor.wsr import for_each_tile
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            identity_load,
            splice_while_loops,
        )

        def nested_tile_sequence(q, x):
            x = x.contiguous()

            def query_body(_, query_operands):
                _q_tile, x_whole = query_operands

                def sequence_body(_, sequence_operands):
                    (x_tile,) = sequence_operands
                    return None, x_tile * 2

                _, sequence_out = for_each_tile(
                    sequence_body,
                    (x_whole,),
                    dims=(3,),
                    tile_size=64,
                    out_dim=3,
                )
                return None, sequence_out + _q_tile

            _, out = for_each_tile(
                query_body,
                (q, x),
                dims=(0, None),
                tile_size=1,
                out_dim=0,
            )
            return out

        backing = torch.randn(2, 1, 1, 320, 128)
        prefix = backing[:, :, :, :256, :]
        query = torch.randn(prefix.shape)
        graph = self._run_graph(nested_tile_sequence, (query, prefix))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)

            identities = [
                (op, identity)
                for op in graph.operations
                if isinstance(op, ir.ComputedBuffer)
                and (identity := identity_load(op)) is not None
            ]
            input_copies = [
                (op, identity)
                for op, identity in identities
                if identity[0] in graph.graph_input_names
                and list(op.layout.size) == [2, 1, 1, 256, 128]
            ]
            self.assertEqual(len(input_copies), 1)
            input_copy, (source_name, _source_index, _identity_indices) = input_copies[
                0
            ]

            direct_readers = [
                op
                for op in graph.operations
                if isinstance(op, ir.ComputedBuffer)
                and hasattr(op, "_read_copy_elision_record")
                and op._read_copy_elision_record.copy_name == input_copy.get_name()
            ]
            self.assertEqual(len(direct_readers), 1)
            direct_reader = direct_readers[0]
            direct_record = direct_reader._read_copy_elision_record
            self.assertEqual(direct_record.copy_name, input_copy.get_name())
            self.assertEqual(direct_record.source_name, source_name)
            self.assertEqual(loop_member_view(direct_reader).loop_group_id, (0, 1))
            # Invariant in the outer loop, one sequence tile per inner trip.
            self.assertEqual(
                self._advances(
                    direct_reader, direct_record, source_name, input_copy.get_name()
                ),
                ((0, 8192), (0, 8192)),
            )

            self.assertFalse(
                any(
                    op is not input_copy and identity[0] == input_copy.get_name()
                    for op, identity in identities
                ),
                "an intermediate sequence-tile identity survived chain contraction",
            )

    def test_identity_chain_loop_advance_proof_handles_outer_invariant(self):
        import sympy
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.loop_node import LoopMember
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _identity_chain_has_valid_loop_advances,
        )

        outer, inner, element = sympy.symbols(
            "outer inner element", integer=True, nonnegative=True
        )
        producer = mock.Mock(
            layout=ir.FixedLayout(
                torch.device("cpu"),
                torch.float32,
                size=[2, 256],
                stride=[256, 1],
            )
        )
        reader = mock.Mock()
        reader.get_name.return_value = "reader"
        reader.loop_member = LoopMember(
            loop_group_id=(0, 1),
            loop_count=[2, 4],
            loop_tiled_dims=[[], [0]],
        )
        graph = mock.Mock()
        graph.try_get_buffer.side_effect = {"root": producer}.get
        loop_by_group = {0: (outer, sympy.Integer(2)), 1: (inner, sympy.Integer(4))}

        reader.get_read_writes.return_value = mock.Mock(
            reads=[
                MemoryDep(
                    "root",
                    64 * inner + element,
                    (element,),
                    (256,),
                )
            ]
        )
        self.assertTrue(
            _identity_chain_has_valid_loop_advances(
                graph, ["root"], reader, loop_by_group
            )
        )

        reader.get_read_writes.return_value = mock.Mock(
            reads=[
                MemoryDep(
                    "root",
                    100 * outer + 64 * inner + element,
                    (element,),
                    (256,),
                )
            ]
        )
        # The outer step selects no whole producer slice (an axis stride times
        # its tile), so the edge is not valid.
        self.assertFalse(
            _identity_chain_has_valid_loop_advances(
                graph, ["root"], reader, loop_by_group
            )
        )

    def test_identity_recognition_declines_an_untraceable_pointwise(self):
        from torch._inductor import ir

        from torch_spyre._inductor.wsr.for_each_tile_lowering import identity_load

        def unsupported_inner(_index):
            raise RuntimeError("not executable by the identity recorder")

        op = ir.ComputedBuffer(
            name="not_an_identity",
            layout=ir.FixedLayout(
                torch.device("cpu"), torch.float32, size=[4], stride=[1]
            ),
            data=ir.Pointwise(
                device=torch.device("cpu"),
                dtype=torch.float32,
                inner_fn=unsupported_inner,
                ranges=[4],
            ),
        )

        self.assertIsNone(identity_load(op))

    def test_identity_chain_declines_a_flat_slice_offset(self):
        import sympy

        from torch_spyre._inductor.wsr.coarse_tile import _rescale_index
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _IdentityChainLoadHandler,
        )

        class LoadRecorder:
            def load(self, name, index):
                return name, index

        i, j = sympy.symbols("i j", integer=True, nonnegative=True)
        handler = _IdentityChainLoadHandler(
            LoadRecorder(),
            {
                "staged": (
                    "source",
                    [4, 4],
                    [4, 1],
                    [8, 1],
                    sympy.S.Zero,
                )
            },
            (),
            _rescale_index,
            {i, j},
        )

        with self.assertRaisesRegex(RuntimeError, "constant offset"):
            handler.load("staged", 4 * i + j + 1)

    def test_identity_chain_declines_a_symbolic_flat_slice_offset(self):
        import sympy

        from torch_spyre._inductor.wsr.coarse_tile import _rescale_index
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _IdentityChainLoadHandler,
        )

        class LoadRecorder:
            def load(self, name, index):
                return name, index

        i, j, width = sympy.symbols("i j width", integer=True, nonnegative=True)
        handler = _IdentityChainLoadHandler(
            LoadRecorder(),
            {
                "staged": (
                    "source",
                    [4, width],
                    [width, 1],
                    [2 * width, 1],
                    sympy.S.Zero,
                )
            },
            (),
            _rescale_index,
            {i, j},
        )

        with self.assertRaisesRegex(RuntimeError, "constant offset"):
            handler.load("staged", width * i + j + width)

    def test_identity_chain_declines_ambiguous_stride_mapping(self):
        import sympy

        from torch_spyre._inductor.wsr.coarse_tile import _rescale_index
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _IdentityChainLoadHandler,
        )

        class LoadRecorder:
            def load(self, name, index):
                return name, index

        i, j = sympy.symbols("i j", integer=True, nonnegative=True)
        handler = _IdentityChainLoadHandler(
            LoadRecorder(),
            {
                "staged": (
                    "source",
                    [4, 4],
                    [4, 4],
                    [8, 4],
                    sympy.S.Zero,
                )
            },
            (),
            _rescale_index,
            {i, j},
        )

        with self.assertRaisesRegex(RuntimeError, "ambiguous full_stride"):
            handler.load("staged", 4 * i)

    def test_identity_contraction_requires_every_reader_to_be_covered(self):
        import sympy

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _prune_unsafe_identity_selections,
        )

        selection = (0, sympy.Integer(64), True)
        descendant = (0, sympy.S.Zero, False)
        identity_sources = {"root": "input", "pass_through": "root"}
        advancing_reads = {
            "root": {("advancing_consumer", "advancing_read")},
            "pass_through": {("terminal_consumer", "terminal_read")},
        }
        covered_readers = {
            "root": {
                ("advancing_consumer", "advancing_read"),
                ("pass_through", "identity_read"),
            },
            "pass_through": {("terminal_consumer", "terminal_read")},
        }

        self.assertEqual(
            _prune_unsafe_identity_selections(
                {"root": selection, "pass_through": descendant},
                identity_sources,
                covered_readers,
                advancing_reads,
            ),
            {"root": selection, "pass_through": descendant},
        )

        readers_with_uncovered_use = {
            name: set(readers) for name, readers in covered_readers.items()
        }
        readers_with_uncovered_use["root"].add(
            ("advancing_consumer", "second_uncovered_read")
        )
        self.assertEqual(
            _prune_unsafe_identity_selections(
                {"root": selection, "pass_through": descendant},
                identity_sources,
                readers_with_uncovered_use,
                advancing_reads,
            ),
            {},
        )

    def test_inner_pre_loop_copy_belongs_to_enclosing_loop_only(self):
        """Reset the inner carry once per enclosing trip, outside the inner loop."""
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(nested_two_inner_loops_shared_init_fn, (X, Y))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            expand(graph)

        copies = [
            op for op in graph.operations if "while_loop_carry_copy_" in op.get_name()
        ]
        # The first inner loop spliced copies the shared fill. The second may
        # then own the fill outright: a copy of a pure fill inlines the fill
        # rather than reading it, so the copy is not a second reader.
        self.assertTrue(
            [op for op in copies if len(op.get_size()) == 2],
            "the shared fill must be copied before an inner loop",
        )
        for op in copies:
            info = loop_member_view(op)
            self.assertIsNotNone(
                info, f"{op.get_name()} is not a member of the enclosing loop"
            )
            self.assertEqual(
                info.loop_group_id,
                (0,),
                f"{op.get_name()} must run once per outer trip, "
                "not inside the inner loop",
            )


class TestDrainMaterialization(unittest.TestCase):
    """Post-loop drain: FX-origin capture, plan validation, scheduler order.

    Everything here runs on real captured ``split_k_fn`` graphs lowered through
    ``GraphLowering`` and spliced by the production ``splice_while_loops``
    entry point.  ``capture_post_grad_while_loop`` is torch.compile on CPU
    input tensors, and ``GraphLowering.run`` only builds IR: no Spyre tensor is
    allocated and no kernel is executed by these tests.
    """

    _run_graph = TestSpliceWhileLoops._run_graph

    @staticmethod
    def _program(graph):
        """The program the allocator would build for the spliced graph.

        The fixture expands its LoopNodes (``expand``) for the flat-list editors
        these tests drive, but each member keeps the nodes it sits in
        (``_loop_chain``). The allocator sees the nodes, so the program is built
        from the top-level entries: each member's outermost node, once.
        """
        entries = []
        for op in graph.operations:
            chain = getattr(op, "_loop_chain", ())
            entry = chain[0] if chain else op
            if not any(e is entry for e in entries):
                entries.append(entry)
        return LoopProgram(entries, input_names=graph.graph_input_names)

    @classmethod
    def _validate(cls, graph, program=None):
        from torch_spyre._inductor.scratchpad import allocator as allocator_module

        # The validator reads op read/writes, which need an active graph
        # handler (op.get_read_writes -> V.graph.sizevars), exactly as in the
        # production call site inside _prepare_buffers.
        with V.set_graph_handler(graph):
            return allocator_module.validated_drain_plans(
                graph,
                division_is_fixed=False,
                program=cls._program(graph) if program is None else program,
            )

    @staticmethod
    def _carry_parts(graph):
        """The (storage, update, record) of the carry that is the graph output.

        ``split_k_fn`` carries three accumulators through its loop (all three
        records are captured); only the returned one is a graph-output carry
        and therefore the only one the drain plan can apply to.
        """
        from torch_spyre._inductor.loop_node import LoopCarryRecord

        output_names = set(graph.get_output_names())
        storages = []
        for op in graph.operations:
            record = getattr(op, "_loop_carry_record", None)
            if (
                isinstance(record, LoopCarryRecord)
                and record.storage_name == op.get_name()
                and op.get_name() in output_names
            ):
                storages.append((op, record))
        if len(storages) != 1:
            raise AssertionError(
                f"expected exactly one graph-output carry storage, got {len(storages)}"
            )
        storage, record = storages[0]
        update = next(
            op for op in graph.operations if op.get_name() == record.update_name
        )
        return storage, update, record

    @staticmethod
    def _all_carry_records(graph):
        from torch_spyre._inductor.loop_node import LoopCarryRecord

        records = []
        for op in graph.operations:
            record = getattr(op, "_loop_carry_record", None)
            if (
                isinstance(record, LoopCarryRecord)
                and record.storage_name == op.get_name()
            ):
                records.append(record)
        return records

    def _spliced_graph(self):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_k_fn, (X, Y))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            apply_loop_carries(graph)
            expand(graph)
        return graph

    # ------------------------------------------------------------------
    # Capture validator
    # ------------------------------------------------------------------

    def test_validated_loop_origin_accepts_only_the_exact_first_hop(self):
        import torch.fx as fx

        from torch_spyre._inductor.wsr.while_loop_bridge import (
            _validated_loop_origin,
        )

        class _FakeWhileOp:
            def __init__(self, origins):
                self.origins = origins

        class _FakeGraph:
            def __init__(self, fx_graph):
                self.graph = fx_graph

        hop = getattr(torch.ops.higher_order, "while_loop", None)
        if hop is None:  # pragma: no cover - fork-only HOP
            self.skipTest("torch fork does not register higher_order.while_loop")
        fx_graph = fx.Graph()
        accepted = fx_graph.create_node("call_function", hop, ())
        wrong_target = fx_graph.create_node(
            "call_function", torch.ops.aten.add.Tensor, ()
        )
        foreign_graph = fx.Graph()
        foreign_hop = foreign_graph.create_node("call_function", hop, ())
        graph = _FakeGraph(fx_graph)

        self.assertIsNone(_validated_loop_origin(graph, _FakeWhileOp([])))
        # Wrong target.
        self.assertIsNone(_validated_loop_origin(graph, _FakeWhileOp([wrong_target])))
        # First origin is foreign, even if a graph-local HOP follows.
        self.assertIsNone(
            _validated_loop_origin(graph, _FakeWhileOp([foreign_hop, accepted]))
        )
        # First origin is the graph-local HOP but the target is foreign.
        self.assertIsNone(
            _validated_loop_origin(graph, _FakeWhileOp([wrong_target, accepted]))
        )
        # Chained-loop false negative: two graph-local while_loop origins.
        accepted_two = fx_graph.create_node("call_function", hop, ())
        self.assertIsNone(
            _validated_loop_origin(graph, _FakeWhileOp([accepted, accepted_two]))
        )
        # The exact single first origin is accepted by identity.
        self.assertIs(_validated_loop_origin(graph, _FakeWhileOp([accepted])), accepted)
        # A foreign origin alone declines.
        self.assertIsNone(_validated_loop_origin(graph, _FakeWhileOp([foreign_hop])))

    def test_real_splice_captures_the_hop_origin_on_the_record(self):
        graph = self._spliced_graph()
        _storage, _update, record = self._carry_parts(graph)
        origin = record.loop_origin
        self.assertIsNotNone(
            origin, "the production splice must retain a validated loop origin"
        )
        self.assertIs(origin.graph, graph.graph)
        hops = tuple(
            target
            for name in ("while_loop", "while_loop_stack_output")
            if (target := getattr(torch.ops.higher_order, name, None)) is not None
        )
        self.assertIn(origin.target, hops)
        # Every accumulator carry of this loop captured the same HOP node.
        records = self._all_carry_records(graph)
        self.assertGreaterEqual(len(records), 1)
        self.assertTrue(all(r.loop_origin is not None for r in records))
        self.assertEqual({id(r.loop_origin) for r in records}, {id(origin)})

    # ------------------------------------------------------------------
    # Plan validation matrix on the real graph
    # ------------------------------------------------------------------

    def test_plan_accepts_the_real_carry_graph(self):
        from torch_spyre._inductor.scratchpad.allocator import DrainPlan

        graph = self._spliced_graph()
        storage, update, record = self._carry_parts(graph)
        plans = self._validate(graph)
        self.assertEqual(len(plans), 1, "the split_k carry must validate")
        plan = plans[storage.get_name()]
        self.assertIsInstance(plan, DrainPlan)
        self.assertEqual(plan.update_name, update.get_name())
        self.assertIs(plan.loop_origin, record.loop_origin)
        # The anchor is the last operation of the update's loop span.
        expected_anchor = None
        for op in graph.operations:
            loop_member = loop_member_view(op)
            if loop_member is not None and loop_member.loop_group_id[:1] == (0,):
                expected_anchor = op
        self.assertIsNotNone(expected_anchor)
        self.assertIs(plan.anchor_op, expected_anchor)

    def test_drain_plan_anchor_is_the_last_op_of_the_update_s_loop(self):
        from types import SimpleNamespace

        from torch._inductor.dependencies import ReadWrites
        from torch.utils._ordered_set import OrderedSet

        graph = self._spliced_graph()
        storage, update, _record = self._carry_parts(graph)
        # In the real graph the update is the loop's last op, so a plan that
        # anchored on the update would pass. Put an op after it, in the update's
        # loop body and in the flat list, so the two differ.
        node = update._loop_chain[-1]
        self.assertIs(node.body[-1], update, "fixture: the update closes the loop")
        trailing = SimpleNamespace(
            name="trailing_stub",
            get_name=lambda: "trailing_stub",
            get_read_writes=lambda: ReadWrites(
                OrderedSet(), OrderedSet(), OrderedSet()
            ),
            get_origins=lambda: OrderedSet(),
            origins=OrderedSet(),
            _loop_chain=update._loop_chain,
        )
        node.body.append(trailing)
        graph.operations.insert(graph.operations.index(update) + 1, trailing)
        program = self._program(graph)
        (loop,) = program.loops_of(update)
        self.assertIs(program.ops()[program.span(loop)[1]], trailing)
        plan = self._validate(graph, program)[storage.get_name()]
        self.assertIs(plan.anchor_op, trailing)
        self.assertIsNot(plan.anchor_op, update)

    def test_no_drain_plan_for_an_update_two_levels_deep(self):
        graph = self._spliced_graph()
        storage, update, _record = self._carry_parts(graph)
        program = self._program(graph)
        self.assertIn(storage.get_name(), self._validate(graph, program))
        real_loops_of = program.loops_of

        # The update's loop nested in another. (The nodes own the loop facts, so
        # the variant is made at the program the plan asks, not on the op.)
        def nested(op):
            loops = real_loops_of(op)
            return loops + loops if op is update else loops

        with mock.patch.object(program, "loops_of", nested):
            self.assertEqual(self._validate(graph, program), {})

    def test_plan_declines_every_unproven_variant(self):
        import dataclasses

        import sympy
        import torch.fx as fx

        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep, ReadWrites
        from torch.utils._ordered_set import OrderedSet

        from torch_spyre._inductor.scratchpad import allocator as allocator_module

        graph = self._spliced_graph()
        storage, update, record = self._carry_parts(graph)
        self.assertTrue(self._validate(graph), "baseline graph must validate")

        with self.subTest("no record"):
            with mock.patch.object(storage, "_loop_carry_record", None):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("loop_origin missing"):
            broken = dataclasses.replace(record, loop_origin=None)
            with mock.patch.object(storage, "_loop_carry_record", broken):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("loop_origin foreign graph"):
            foreign = fx.Graph().create_node(
                "call_function", torch.ops.aten.add.Tensor, ()
            )
            broken = dataclasses.replace(record, loop_origin=foreign)
            with mock.patch.object(storage, "_loop_carry_record", broken):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("update unresolvable"):
            broken = dataclasses.replace(record, update_name="not_an_op")
            with mock.patch.object(storage, "_loop_carry_record", broken):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("storage name mismatch"):
            broken = dataclasses.replace(record, storage_name="not_the_storage")
            with mock.patch.object(storage, "_loop_carry_record", broken):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("scatter update"):
            # A partial-write update (what elide_loop_carry_self_copies leaves)
            # is not proven safe LX-resident, so it keeps the HBM carry.
            self.assertIsInstance(update, ir.ComputedBuffer)
            with mock.patch.object(update, "data", mock.Mock(spec=ir.Scatter)):
                self.assertEqual(self._validate(graph), {})
        # An update two loops deep: test_no_drain_plan_for_an_update_two_levels_deep.
        with self.subTest("storage is itself a loop member"):
            from torch_spyre._inductor.loop_node import LoopMember

            tagged = LoopMember(
                loop_group_id=(0,),
                loop_count=[sympy.Integer(4)],
                loop_tiled_dims=[[]],
            )
            with mock.patch.object(storage, "loop_member", tagged, create=True):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("second writer into the storage"):
            other = next(
                op for op in graph.operations if op is not storage and op is not update
            )
            original_layout = other.layout
            with V.set_graph_handler(graph):
                other.layout = ir.MutationLayoutSHOULDREMOVE(storage)
            try:
                self.assertEqual(self._validate(graph), {})
            finally:
                other.layout = original_layout
        with self.subTest("multiple graph output slots"):
            extra = ir.TensorBox(ir.StorageBox(storage))
            graph.graph_outputs.append(extra)
            try:
                self.assertEqual(self._validate(graph), {})
            finally:
                graph.graph_outputs.pop()
        with self.subTest("reinterpret output entry"):
            with mock.patch.object(
                allocator_module, "_is_reinterpret_output_entry", return_value=True
            ):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("boundary cloning off"):
            with mock.patch.object(
                allocator_module, "clone_at_graph_boundaries", return_value=False
            ):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("fixed division"):
            self.assertEqual(
                allocator_module.validated_drain_plans(
                    graph, division_is_fixed=True, program=self._program(graph)
                ),
                {},
            )
        with self.subTest("extra in-loop reader of the storage"):
            victim = next(
                op
                for op in graph.operations
                if op is not storage
                and op is not update
                and getattr(loop_member_view(op), "loop_group_id", None)
            )
            real_read_writes = allocator_module.op_read_writes
            injected = MemoryDep(storage.get_name(), sympy.Integer(0), (), ())

            def _forged(op):
                rw = real_read_writes(op)
                if op is victim:
                    return ReadWrites(
                        reads=rw.reads | OrderedSet([injected]),
                        writes=rw.writes,
                        index_exprs=rw.index_exprs,
                    )
                return rw

            with mock.patch.object(
                allocator_module, "op_read_writes", side_effect=_forged
            ):
                self.assertEqual(self._validate(graph), {})
        with self.subTest("storage has no FX origin in this graph"):
            with mock.patch.object(storage, "origins", OrderedSet()):
                self.assertEqual(self._validate(graph), {})

    def test_plan_declines_a_caller_init_carry(self):
        """A caller-owned init is copied before the loop into an origin-less buffer.

        That copy is the carry's storage, so the drain's FX clone would have no
        node to read: the plan must decline and the carry keep today's HBM
        behavior, instead of failing in the push.
        """
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), ref = matmul_inputs()
        graph = self._run_graph(split_k_caller_init_fn, (X, Y, torch.zeros_like(ref)))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            apply_loop_carries(graph)
            expand(graph)
        storage, _update, record = self._carry_parts(graph)
        self.assertIn("while_loop_carry_copy_", storage.get_name())
        self.assertIsNotNone(record.loop_origin)
        self.assertEqual(len(storage.origins), 0)
        self.assertEqual(self._validate(graph), {})

    def test_plan_declines_a_carry_whose_output_is_a_view(self):
        """An init that is a view reaches the output wrapped around that view.

        ``b``'s init is ``zeros_like`` of a transposed tensor, so its graph
        output is ``TensorBox(StorageBox(view))`` and the same view is its
        update's mutation target. Repointing that view to a drain clone would
        redirect the in-loop update, so the plan must decline.
        """
        from torch._inductor import ir

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), ref = matmul_inputs()
        acc0 = torch.zeros_like(ref).t().contiguous()
        graph = self._run_graph(
            split_k_transposed_caller_init_two_carries_fn, (X, Y, acc0)
        )
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            apply_loop_carries(graph)
            expand(graph)

        def nested_view(entry):
            node = entry.data if isinstance(entry, ir.TensorBox) else None
            return isinstance(node, ir.StorageBox) and isinstance(
                node.data, ir.ReinterpretView
            )

        self.assertTrue(any(nested_view(e) for e in graph.graph_outputs))
        self.assertEqual(self._validate(graph), {})

    # ------------------------------------------------------------------
    # Real captured scheduler nodes and loop ordering
    # ------------------------------------------------------------------

    def test_drain_is_scheduled_after_the_whole_loop(self):
        from types import SimpleNamespace

        from torch._inductor.scheduler import Scheduler, SchedulerNode
        from torch_spyre._inductor.loop_facts import counted_loop_path
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor

        graph = self._spliced_graph()
        plans = self._validate(graph)
        self.assertEqual(len(plans), 1)
        storage_name, plan = next(iter(plans.items()))
        storage = graph.get_buffer(storage_name)

        # The CPU-captured fixture lowers the carry to a host ``FixedLayout``;
        # the real push path requires a device layout.  Replace it with a
        # Spyre FixedTiledLayout over the same logical shape (fp16 because the
        # fixture's fp32 row of 64 elements exceeds one 128-byte stick) --
        # buffer names and dependencies, the only inputs to the ordering
        # claim, are unchanged.
        from torch._inductor.ir import FlexibleLayout
        from torch_spyre._C import SpyreTensorLayout

        from torch_spyre._inductor.ir import FixedTiledLayout

        host_layout = storage.get_layout()
        size = list(host_layout.size)
        dtype = torch.float16
        stride = [int(s) for s in FlexibleLayout.contiguous_strides(size)]
        stick_dim = len(size) - 1
        dim_order = [i for i in range(len(size)) if i != stick_dim] + [stick_dim]
        storage.layout = FixedTiledLayout(
            torch.device("spyre:0"),
            dtype,
            size,
            stride,
            SpyreTensorLayout(size, stride, dtype, dim_order),
        )

        with V.set_graph_handler(graph):
            drain = GraphEditor(graph).push_allocation_with_clone(
                storage,
                [],
                input=False,
                private=True,
                after_fx=plan.loop_origin,
                lower_anchor=plan.anchor_op,
            )
        allocator_module._clear_loop_membership_metadata(drain)

        # Lowered order: immediately after the loop's last member.
        anchor_index = graph.operations.index(plan.anchor_op)
        self.assertIs(graph.operations[anchor_index + 1], drain)
        # FX structure: after the retained loop node, and the loop's carried
        # input was not rewired (the fill's FX users are unchanged).
        self.assertIn(drain.origin_node, graph.graph.nodes)
        self.assertIn(plan.loop_origin, graph.graph.nodes)

        # Real scheduler nodes, built by the real dispatch on the real ops.
        # The dispatch, the node constructor and the grouping all query
        # ``V.graph`` (sizevars / groups), so the graph handler stays active
        # for this whole block, exactly as it is during a real schedule.
        stub = SimpleNamespace(
            available_buffer_names=set(),
            name_to_fused_node={},
            removed_ops=set(),
            get_backend=lambda device: SimpleNamespace(
                group_fn=lambda sizes: tuple(sizes)
            ),
        )
        with V.set_graph_handler(graph):
            snodes = [
                Scheduler.create_scheduler_node(stub, op) for op in graph.operations
            ]
            # The real Scheduler assigns these over its node list at the end of
            # compute_dependencies; FusedSchedulerNode reads them.
            for order, snode in enumerate(snodes):
                snode.min_order = order
                snode.max_order = order

            # Mutation-rename propagation, mirroring Scheduler.__init__'s own
            # loop (torch/_inductor/scheduler.py, frozen serving venv): each
            # node renames its reads of a mutated buffer to the latest
            # in-place writer before dependencies are consumed.
            mutation_renames: dict[str, str] = {}

            def resolve(name):
                seen = set()
                while name in mutation_renames and name not in seen:
                    seen.add(name)
                    name = mutation_renames[name]
                return name

            for snode in snodes:
                snode.update_mutated_names(mutation_renames)
                for buf in snode.get_outputs():
                    for alt_name in buf.get_mutations():
                        mutation_renames[resolve(alt_name)] = buf.get_name()
                        mutation_renames[alt_name] = buf.get_name()

        drain_node = next(n for n in snodes if getattr(n, "node", None) is drain)
        # The drain carries no loop membership.
        self.assertEqual(counted_loop_path(drain), ())

        # Its unresolved dependency names the loop's tagged update, not
        # the pre-loop initializer.  Compared by node identity because
        # SchedulerNode.get_name() returns the operation name, which is a
        # different field from the buffer name the dependencies carry.
        update_op = graph.get_buffer(plan.update_name)
        update_node = next(n for n in snodes if getattr(n, "node", None) is update_op)
        name_to_node = {
            buffer_name: snode
            for snode in snodes
            for buffer_name in snode.get_buffer_names()
        }
        producers = {
            name_to_node[dep.name]
            for dep in drain_node.unmet_dependencies
            if dep.name in name_to_node
        }
        self.assertIn(
            update_node,
            producers,
            "the drain must depend on the in-loop mutator; a missing "
            "dependency means the scheduler rewrite would be required",
        )

        # After every loop member in lowered order, so a node wrapping the
        # loop's members ends before it and leaves it outside.
        drain_index = next(i for i, n in enumerate(snodes) if n is drain_node)
        last_loop_member_index = max(
            i
            for i, n in enumerate(snodes)
            if isinstance(n, SchedulerNode) and loop_member_view(n.node) is not None
        )
        self.assertLess(last_loop_member_index, drain_index)


class TestTryProveForEachTile(unittest.TestCase):
    def _fallback_counter_init(self, fill=0, size=(), dtype=torch.int64, wrapped=False):
        from torch._inductor import ir
        from torch._inductor.graph import GraphLowering
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        from torch_spyre._inductor.lowering import enable_spyre_lowerings
        from torch_spyre._inductor.wsr.for_each_tile_lowering import _unwrap_to_buffer

        # Use the real Spyre full lowering: CPU re-lowering alone emits a
        # Pointwise and cannot exercise the fallback representation from CI.
        with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
            gm = make_fx(lambda: (torch.full(size, fill, dtype=dtype),))()
            graph = GraphLowering(gm, example_inputs=[], shape_env=fake_mode.shape_env)
            with (
                V.set_graph_handler(graph),
                V.set_fake_mode(fake_mode),
                enable_spyre_lowerings(),
            ):
                graph.run()
                init = _unwrap_to_buffer(graph.graph_outputs[0])
                self.assertIsInstance(init, ir.FallbackKernel)
                if wrapped:
                    # Recreate the pre-2.14 single-output representation.
                    layout = init.layout
                    init.layout = ir.MultiOutputLayout(device=init.get_device())
                    init = ir.MultiOutput(layout, init, [])
                return init

    def test_fallback_counter_zero_is_proven(self):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _counter_init_failure,
        )

        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                init = self._fallback_counter_init(wrapped=wrapped)
                self.assertIsNone(
                    _counter_init_failure(mock.Mock(carried_inputs=[init]))
                )

    def test_fallback_counter_requires_scalar_int64_zero(self):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _counter_init_failure,
        )

        cases = (
            ({"fill": 1}, "fill value is 1, not 0"),
            ({"size": (1,)}, "not a scalar fill"),
            ({"dtype": torch.int16}, "not the int64"),
        )
        for wrapped in (False, True):
            for kwargs, reason in cases:
                with self.subTest(wrapped=wrapped, kwargs=kwargs):
                    init = self._fallback_counter_init(wrapped=wrapped, **kwargs)
                    failure = _counter_init_failure(mock.Mock(carried_inputs=[init]))
                    self.assertIsNotNone(failure)
                    self.assertIn(reason, failure)

    def test_host_counter_stays_integer_under_spyre_comparison_lowering(self):
        from torch._inductor import ir
        from torch._inductor.graph import GraphLowering
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        from torch_spyre._inductor.lowering import enable_spyre_lowerings
        from torch_spyre._inductor.wsr.for_each_tile_lowering import _extract_trip_count

        with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
            counter = torch.empty((), dtype=torch.int64, device="cpu")
            gm = make_fx(lambda i: (i < 16,))(counter)
            graph = GraphLowering(
                gm, example_inputs=[counter], shape_env=fake_mode.shape_env
            )
            with (
                V.set_graph_handler(graph),
                V.set_fake_mode(fake_mode),
                enable_spyre_lowerings(),
            ):
                graph.run(counter)
                result = _extract_trip_count(graph)
                self.assertTrue(result.accepted, result.reason)
                self.assertEqual(result.trip_count, 16)
                self.assertEqual(len(graph.operations), 1)
                self.assertIsInstance(graph.operations[0], ir.ComputedBuffer)

    def test_map_mode_accepted_with_trip_count(self):
        (X, Y), _ref = matmul_inputs()
        while_op = _find_while_loop_ir_op(split_m_fn, (X, Y))

        result = try_prove_for_each_tile(while_op)

        self.assertTrue(result.accepted, result.reason)
        self.assertIsNotNone(result.trip_count)

    def test_carry_mode_accepted_with_trip_count(self):
        (X, Y), _ref = matmul_inputs()
        while_op = _find_while_loop_ir_op(split_k_fn, (X, Y))

        result = try_prove_for_each_tile(while_op)

        self.assertTrue(result.accepted, result.reason)
        self.assertIsNotNone(result.trip_count)

    def test_declines_non_matching_shape(self):
        while_op = mock.Mock()
        while_op.cond_subgraph.graph.operations = []
        while_op.cond_subgraph.graph.graph_outputs = []

        result = try_prove_for_each_tile(while_op)

        self.assertFalse(result.accepted)
        self.assertTrue(result.reason)

    def test_map_mode_trip_count_survives_spyre_cmp_lowerings(self):
        # Regression: the int-compare lowering (_lower_cmp_impl) must not
        # insert a to_dtype cast for 0-dim integer predicates compared against
        # an int.  If it does, the cond graph grows a second op (n_ops == 2)
        # and the bound becomes float(N) instead of int(N), both of which make
        # _extract_trip_count decline, and splice_while_loops then refuses the
        # loop.
        while_op = _find_while_loop_ir_op_with_spyre_cmp_lowerings(
            split_m_fn, matmul_inputs()[0]
        )

        result = try_prove_for_each_tile(while_op)

        self.assertTrue(result.accepted, result.reason)
        self.assertIsNotNone(result.trip_count)

    def test_carry_mode_trip_count_survives_spyre_cmp_lowerings(self):
        # Same regression check for the carry / split-K variant.
        while_op = _find_while_loop_ir_op_with_spyre_cmp_lowerings(
            split_k_fn, matmul_inputs()[0]
        )

        result = try_prove_for_each_tile(while_op)

        self.assertTrue(result.accepted, result.reason)
        self.assertIsNotNone(result.trip_count)

    # The prover must prove the trip count N is the iteration count: the counter
    # starts at 0 and the body advances it by exactly 1. Each test below changes
    # one property of a real loop's IR and expects a rejection that names it.

    @staticmethod
    def _constant_rewriter(mapping):
        from torch._inductor.ops_handler import WrapperHandler

        class _Rewrite(WrapperHandler):
            def constant(self, value, dtype):
                return super().constant(mapping.get(value, value), dtype)

        return _Rewrite

    def _with_rewritten_constant(self, buf, mapping):
        """Make buf's inner_fn see constants rewritten per mapping; return undo."""
        data = buf.data
        original = data.inner_fn
        rewrite = self._constant_rewriter(mapping)

        def inner_fn(*args, **kwargs):
            with V.set_ops_handler(rewrite(V.ops)):
                return original(*args, **kwargs)

        object.__setattr__(data, "inner_fn", inner_fn)
        self.addCleanup(object.__setattr__, data, "inner_fn", original)

    def _counter_init_buffer(self, while_op):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _unwrap_to_buffer,
        )

        return _unwrap_to_buffer(while_op.carried_inputs[0])

    def _counter_step_buffer(self, while_op):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _unwrap_to_buffer,
        )

        return _unwrap_to_buffer(while_op.body_subgraph.graph.graph_outputs[0])

    def test_declines_counter_that_does_not_start_at_zero(self):
        for start in (1, 3):
            with self.subTest(start=start):
                (X, Y), _ref = matmul_inputs()
                while_op = _find_while_loop_ir_op(split_k_fn, (X, Y))
                self._with_rewritten_constant(
                    self._counter_init_buffer(while_op), {0: start}
                )

                result = try_prove_for_each_tile(while_op)

                self.assertFalse(result.accepted)
                self.assertIn(f"fill value is {start}, not 0", result.reason)

    def test_declines_counter_that_does_not_step_by_one(self):
        for step in (2, 0, -1):
            with self.subTest(step=step):
                (X, Y), _ref = matmul_inputs()
                while_op = _find_while_loop_ir_op(split_k_fn, (X, Y))
                self._with_rewritten_constant(
                    self._counter_step_buffer(while_op), {1: step}
                )

                result = try_prove_for_each_tile(while_op)

                self.assertFalse(result.accepted)
                self.assertIn(f"advances the counter by {step}, not 1", result.reason)

    def test_declines_counter_update_that_is_not_an_add(self):
        from torch._inductor.ops_handler import WrapperHandler

        class _AddToSub(WrapperHandler):
            def add(self, a, b):
                return super().sub(a, b)

        (X, Y), _ref = matmul_inputs()
        while_op = _find_while_loop_ir_op(split_k_fn, (X, Y))
        data = self._counter_step_buffer(while_op).data
        original = data.inner_fn

        def inner_fn(*args, **kwargs):
            with V.set_ops_handler(_AddToSub(V.ops)):
                return original(*args, **kwargs)

        object.__setattr__(data, "inner_fn", inner_fn)
        self.addCleanup(object.__setattr__, data, "inner_fn", original)

        result = try_prove_for_each_tile(while_op)

        self.assertFalse(result.accepted)
        self.assertIn("not a single add", result.reason)

    def test_declines_counter_update_that_reads_another_carry(self):
        from torch._inductor.ops_handler import WrapperHandler

        (X, Y), _ref = matmul_inputs()
        while_op = _find_while_loop_ir_op(split_k_fn, (X, Y))
        body_inputs = list(while_op.body_subgraph.graph.graph_inputs)

        class _ReadOther(WrapperHandler):
            def load(self, name, index):
                return super().load(body_inputs[1], index)

        data = self._counter_step_buffer(while_op).data
        original = data.inner_fn

        def inner_fn(*args, **kwargs):
            with V.set_ops_handler(_ReadOther(V.ops)):
                return original(*args, **kwargs)

        object.__setattr__(data, "inner_fn", inner_fn)
        self.addCleanup(object.__setattr__, data, "inner_fn", original)

        result = try_prove_for_each_tile(while_op)

        self.assertFalse(result.accepted)
        self.assertIn("does not read its own counter input", result.reason)

    def test_declines_counter_init_that_is_not_a_constant(self):
        # A counter whose start is a caller tensor has an unknown value. Point
        # carried_inputs[0] at a graph input (the loop's own K operand) instead of
        # the in-graph fill.
        from torch._inductor import ir

        (X, Y), _ref = matmul_inputs()
        while_op = _find_while_loop_ir_op(split_k_fn, (X, Y))
        graph_input = next(
            carried
            for carried in while_op.carried_inputs
            if isinstance(self._unwrap(carried), ir.InputBuffer)
        )
        original = list(while_op.carried_inputs)
        while_op.carried_inputs[0] = graph_input
        self.addCleanup(setattr, while_op, "carried_inputs", original)

        result = try_prove_for_each_tile(while_op)

        self.assertFalse(result.accepted)
        self.assertIn("not the int64", result.reason)

    def test_declines_counter_init_computed_by_a_non_constant_pointwise(self):
        # An int64 scalar that is computed (here: loaded from another buffer), not
        # a constant, must not be taken for a zero fill.
        from torch._inductor.ops_handler import WrapperHandler

        (X, Y), _ref = matmul_inputs()
        while_op = _find_while_loop_ir_op(split_k_fn, (X, Y))
        init = self._counter_init_buffer(while_op)

        class _LoadInstead(WrapperHandler):
            def constant(self, value, dtype):
                return self._inner.load("arg0_1", 0)

        data = init.data
        original = data.inner_fn

        def inner_fn(*args, **kwargs):
            with V.set_ops_handler(_LoadInstead(V.ops)):
                return original(*args, **kwargs)

        object.__setattr__(data, "inner_fn", inner_fn)
        self.addCleanup(object.__setattr__, data, "inner_fn", original)

        result = try_prove_for_each_tile(while_op)

        self.assertFalse(result.accepted)
        self.assertIn("not a single constant", result.reason)

    @staticmethod
    def _unwrap(node):
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _unwrap_to_buffer,
        )

        return _unwrap_to_buffer(node)

    def test_declines_loop_with_no_carried_inputs(self):
        (X, Y), _ref = matmul_inputs()
        while_op = _find_while_loop_ir_op(split_k_fn, (X, Y))
        original = list(while_op.carried_inputs)
        while_op.carried_inputs = []
        self.addCleanup(setattr, while_op, "carried_inputs", original)

        result = try_prove_for_each_tile(while_op)

        self.assertFalse(result.accepted)
        self.assertIn("no carried inputs", result.reason)

    def test_accepts_every_for_each_tile_shape(self):
        # The proofs must not reject a loop the frontend really builds: map mode,
        # carry mode, a caller-provided init, and both levels of a nested pair.
        from torch._inductor import ir

        cases = (
            ("map", split_m_fn),
            ("carry", split_k_fn),
            ("nested", nested_split_m_then_k_fn),
        )
        for name, fn in cases:
            with self.subTest(name=name):
                (X, Y), _ref = matmul_inputs()
                graph_loops = self._all_while_loops(fn, (X, Y))
                self.assertTrue(graph_loops)
                for loop in graph_loops:
                    result = try_prove_for_each_tile(loop)
                    self.assertTrue(result.accepted, result.reason)
                    self.assertIsInstance(loop, ir.WhileLoop)

    def test_a_symint_operand_leaves_the_counter_first(self):
        # A symbolic trip count brings a SymInt into the loop's operands. The
        # counter must still be carried_inputs[0], since every proof above reads
        # it by position.
        x = torch.randn(128, 64)
        torch._dynamo.mark_dynamic(x, 0)

        (loop,) = self._all_while_loops(_length_scaled_fn, (x,))
        result = try_prove_for_each_tile(loop)

        self.assertTrue(result.accepted, result.reason)
        self.assertTrue(result.trip_count.free_symbols, result.trip_count)

    def _all_while_loops(self, fn, args):
        from torch._inductor import ir

        graph = TestSpliceWhileLoops()._run_graph(fn, args)
        return [op for op in graph.operations if isinstance(op, ir.WhileLoop)]


def _length_scaled_fn(x: torch.Tensor) -> torch.Tensor:
    """A symbolic-length loop whose body reads the length, a SymInt operand."""
    from torch_spyre._inductor.wsr import for_each_tile

    rows = x.shape[0]
    torch._check(rows >= 64)
    torch._check(rows <= 512)
    torch._check(rows % 32 == 0)

    def body(_, ops):
        (tile,) = ops
        return None, tile * rows

    _, out = for_each_tile(body, (x,), dims=(0,), tile_size=32, out_dim=0)
    return out


class TestPassPipelineRegistration(unittest.TestCase):
    def test_splice_while_loops_runs_right_after_the_reserved_dims_contract(self):
        from torch_spyre._inductor.passes import CustomPreSchedulingPasses
        from torch_spyre._inductor.reserved_dims_contract import (
            apply_reserved_dims_contract,
        )
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
            split_multi_ops_in_while_loop_bodies,
        )

        pipeline = CustomPreSchedulingPasses()

        # apply_reserved_dims_contract must run before splice_while_loops (and
        # everything else): it writes each declared dim's (min, max) into the
        # ShapeEnv, which splice_while_loops reads when it stamps a loop's
        # trip count / max extent. Reversing the order would make
        # splice_while_loops see Dynamo's loose default range instead of the
        # declared one.
        #
        # split_multi_ops_in_while_loop_bodies runs between the two: it must
        # still see each WhileLoop's own (not yet spliced) body_subgraph.graph,
        # so it has to run before splice_while_loops flattens it away -- see
        # that function's own docstring.
        self.assertIs(pipeline.passes[0], apply_reserved_dims_contract)
        self.assertIs(pipeline.passes[1], split_multi_ops_in_while_loop_bodies)
        self.assertIs(pipeline.passes[2], splice_while_loops)


def test_tile_dim_marker_lowering_produces_distinct_operation():
    """lower_tile_dim_marker must NOT elide -- confirms the Pointwise.create
    fallback (spec Section 7) actually forces a distinct ir.Operation, unlike
    the bare-identity lowering this replaces. Captures the GraphLowering
    directly via a GraphLowering.run monkeypatch (mirroring _post_grad_graphs'
    own monkeypatch-capture style in for_each_tile_fixtures.py) rather than
    TestSpliceWhileLoops._run_graph, which requires an actual scan/while_loop
    shape this bare op call does not have.

    Adaptation from the original spec: wraps the compile in
    `torch._inductor.config.patch("force_disable_caches", True)`. Without
    it, a second run of this exact test (fxgraph cache warm from a prior
    run) hits FxGraphCache and skips GraphLowering.run entirely, making the
    `captured` list empty and the test fail nondeterministically depending
    on cache state -- not a redesign, just the same cache-disable pattern
    already used elsewhere in this test suite (e.g. test_padding.py,
    test_dedup_constants.py, test_inductor_fx_passes.py).
    """
    import torch
    from torch._inductor import config as t_inductor_config

    from torch._inductor.graph import GraphLowering

    import torch_spyre  # noqa: F401  (registers the spyre device + lowerings)
    from torch_spyre.constants import DEVICE_NAME

    captured: list[GraphLowering] = []
    original_run = GraphLowering.run

    def capturing_run(self, *args, **kwargs):
        result = original_run(self, *args, **kwargs)
        captured.append(self)
        return result

    def fn(x):
        return torch.ops.spyre.tile_dim_marker(x, 1)

    X = torch.randn(4, 8, device=DEVICE_NAME)
    with (
        t_inductor_config.patch("force_disable_caches", True),
        mock.patch.object(GraphLowering, "run", capturing_run),
    ):
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        compiled(X)

    assert captured, "GraphLowering.run was never invoked"
    graph = captured[0]
    marker_ops = [
        op
        for op in graph.operations
        if getattr(op, "tile_marker_dim", None) is not None
    ]
    assert len(marker_ops) == 1, (
        f"expected exactly one op carrying tile_marker_dim, found "
        f"{len(marker_ops)} in {[type(o) for o in graph.operations]}"
    )
    assert marker_ops[0].tile_marker_dim == 1


class TestConsumeTileDimMarkers(unittest.TestCase):
    """_consume_tile_dim_markers: marker map + marker erasure."""

    def _run_graph(self, fn, args):
        """Lower fn(*args) through a fresh GraphLowering and return it.

        Same pattern as TestSpliceWhileLoops._run_graph: calling
        GraphLowering.run() directly on a standalone instance (rather than
        driving a full torch.compile) stops short of codegen(), so
        splice_while_loops -- a pre-scheduling pass that only runs from
        _update_scheduler during codegen() -- never fires. That leaves the
        WhileLoop op intact in graph.operations for this test to splice
        itself and inspect the intermediate (post-splice, pre-marker-
        consumption) state, which a full torch.compile capture cannot do:
        by the time such a capture's own GraphLowering.run returns, the
        real pipeline has already spliced AND consumed markers on the same
        graph object, leaving no WhileLoop for the test to find.
        """
        from torch._inductor.graph import GraphLowering

        from for_each_tile_fixtures import capture_post_grad_while_loop

        _out, gm = capture_post_grad_while_loop(fn, args)

        fake_mode = None
        for node in gm.graph.nodes:
            val = node.meta.get("val") if hasattr(node, "meta") else None
            candidate = getattr(val, "fake_mode", None)
            if candidate is not None:
                fake_mode = candidate
                break
        assert fake_mode is not None, "could not recover a fake_mode from gm node.meta"

        # Lowered on the captured graph's OWN placeholders, not on `args`:
        # dynamo/AOT order the post-grad graph's placeholders by nothing the
        # caller controls (paged_gather_kv_fn's q, table, k, v arrive in a
        # different order than they are passed), so feeding `args`
        # positionally binds inputs to the wrong placeholders and blows up in
        # lowering on a shape mismatch. Fake tensors are what the real
        # Inductor pipeline runs GraphLowering on anyway.
        placeholders = [
            node.meta["val"] for node in gm.graph.nodes if node.op == "placeholder"
        ]
        graph = GraphLowering(
            gm, example_inputs=placeholders, shape_env=fake_mode.shape_env
        )
        with V.set_graph_handler(graph), V.set_fake_mode(fake_mode):
            graph.run(*placeholders)
        return graph

    def test_scatter_indexer_preserves_marker_advance_and_read_redirection(self):
        from for_each_tile_fixtures import scatter_carry_fn
        from torch._inductor import config, ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.pass_utils import (
            indirect_info_from_op,
            redirect_computed_buffer_reads,
        )
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _consume_tile_dim_markers,
            _stacking_carry_indices,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        args = (
            torch.randn(4, 32, 64),
            torch.arange(128).reshape(4, 32),
            torch.full((192, 64), 3.0),
        )
        with (
            mock.patch("torch.accelerator.is_available", return_value=False),
            config.patch("force_disable_caches", True),
        ):
            graph = self._run_graph(scatter_carry_fn, args)

        while_op = next(op for op in graph.operations if isinstance(op, ir.WhileLoop))
        proof = try_prove_for_each_tile(while_op)
        self.assertTrue(proof.accepted)
        loop_var = _body_loop_var(while_op)
        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group = splice_while_loop(
                graph, while_op, carries, trip_count=proof.trip_count
            )
            scatter = next(
                op
                for op in group
                if isinstance(op, ir.ComputedBuffer) and isinstance(op.data, ir.Scatter)
            )
            destination = scatter.layout.get_buffer()
            self.assertEqual(destination.get_name(), graph.graph_outputs[0].get_name())
            self.assertNotIn(destination, group)
            self.assertFalse(
                any(
                    isinstance(op, ir.ComputedBuffer)
                    and not isinstance(op.data, ir.Scatter)
                    and list(op.data.ranges) == [192, 64]
                    for op in group
                ),
                "the output carry must not copy all rows on every trip",
            )
            for dep in scatter.get_read_writes().reads:
                if isinstance(dep, MemoryDep):
                    self.assertNotIsInstance(
                        graph.get_buffer(dep.name).get_layout(),
                        ir.MutationLayoutSHOULDREMOVE,
                    )
            (marker_name,) = indirect_info_from_op(scatter).store.names
            marker = graph.name_to_buffer[marker_name]
            self.assertEqual(marker.tile_marker_dim, 0)
            (upstream,) = [
                dep
                for dep in marker.get_read_writes().reads
                if isinstance(dep, MemoryDep)
            ]
            self.assertEqual(upstream.index.coeff(loop_var), 32)

            _consume_tile_dim_markers(group, graph.operations)
            scatter = graph.name_to_buffer[scatter.get_name()]
            self.assertEqual(
                indirect_info_from_op(scatter).store.names, {upstream.name}
            )
            (index_read,) = [
                dep
                for dep in scatter.get_read_writes().reads
                if isinstance(dep, MemoryDep) and dep.name == upstream.name
            ]
            self.assertEqual(index_read.index.coeff(loop_var), 32)
            self.assertNotIn(marker_name, {op.get_name() for op in group})

            # Read renames must also reach the separate destination indexer.
            renamed = "renamed_scatter_indices"
            graph.name_to_buffer[renamed] = graph.get_buffer(upstream.name)
            scatter = redirect_computed_buffer_reads(
                scatter, {upstream.name: renamed}, graph.operations, pass_name="test"
            )
            self.assertEqual(indirect_info_from_op(scatter).store.names, {renamed})
            (index_read,) = [
                dep
                for dep in scatter.get_read_writes().reads
                if isinstance(dep, MemoryDep) and dep.name == renamed
            ]
            self.assertEqual(index_read.index.coeff(loop_var), 32)
            self.assertNotIn(
                upstream.name, {d.name for d in scatter.get_read_writes().reads}
            )

    def test_marker_erased_and_mapped_after_split_m_splice(self):
        """Marker resolution for split_m_fn's StarDep-shaped matmul consumer.

        split_m_fn's marker's sole consumer is a matmul -- an aten-fallback
        ExternKernelOut even on this device-less CPU fixture, i.e. the
        StarDep/_substitute_direct_input_refs branch (see
        test_marker_inlined_preserves_advance_term_on_computed_buffer_
        consumer's docstring below, which pins the *other* branch
        specifically because this test doesn't reach it). Per
        _consume_tile_dim_markers's own docstring, that branch
        deliberately keeps the marker materialized in graph.operations
        (never erased) rather than erasing it the way the ComputedBuffer/
        inline branch does -- a StarDep consumer has no inner_fn to fuse
        the marker's per-iteration transform into, so the marker must
        remain a real, addressable buffer for it to read. This test's name
        predates that fix and is now a slight misnomer (nothing here is
        erased); kept for continuity with its git history rather than
        renamed.
        """
        from torch._inductor import ir

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _consume_tile_dim_markers,
            _stacking_carry_indices,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_m_fn, (X, Y))

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )

            # lower_tile_dim_marker (lowering.py) stamps tile_marker_dim
            # directly on the realized ComputedBuffer -- the exact object
            # that ends up as this `op` in group_ops/graph.operations -- not
            # on `op.data` (that is one level deeper: the Pointwise/
            # Reduction IR expression, which never carries it). Matches the
            # getattr(op, "tile_marker_dim", None) convention
            # TestLowerTileDimMarker already uses above.
            marker_dims_before = [
                op.tile_marker_dim
                for op in group_ops
                if getattr(op, "tile_marker_dim", None) is not None
            ]
            self.assertTrue(
                marker_dims_before, "expected at least one tile_marker_dim-tagged op"
            )

            marker_map = _consume_tile_dim_markers(group_ops, graph.operations)

            self.assertTrue(
                marker_map, "expected a non-empty (consumer_op, dep) -> dim map"
            )
            self.assertTrue(
                all(isinstance(dim, int) for dim in marker_map.values()),
            )

            # split_m_fn's matmul is StarDep-shaped (see this test's own
            # docstring above), so the marker(s) deliberately survive in
            # graph.operations rather than being erased -- assert they are
            # still present, still tagged with their original dims, and
            # (per _validate_contiguous's gapless-contiguity requirement,
            # see _consume_tile_dim_markers's own comment on this) still
            # members of group_ops too.
            remaining_markers = [
                op
                for op in graph.operations
                if getattr(op, "tile_marker_dim", None) is not None
            ]
            self.assertEqual(
                sorted(op.tile_marker_dim for op in remaining_markers),
                sorted(marker_dims_before),
                "StarDep-shaped marker consumers keep their markers "
                "materialized in graph.operations (never erased) -- see "
                "_consume_tile_dim_markers's own docstring",
            )
            self.assertTrue(
                all(op in group_ops for op in remaining_markers),
                "surviving markers must remain members of group_ops too, "
                "or _validate_contiguous's gapless-contiguity check on "
                "this group would fail later",
            )

    def test_marker_inlined_preserves_advance_term_on_computed_buffer_consumer(self):
        """Pins the ComputedBuffer/inliner branch specifically.

        test_marker_erased_and_mapped_after_split_m_splice (above) only
        exercises split_m_fn, whose marker's sole consumer is a matmul --
        an aten-fallback ExternKernelOut even on this device-less CPU
        fixture, i.e. the StarDep/_substitute_direct_input_refs erasure
        branch, NOT the ComputedBuffer/_inline_marker_into_consumer branch.
        Real (device-backed) for_each_tile bodies commonly read a
        marker-tagged tile from a Pointwise/Reduction ComputedBuffer
        instead (e.g. test_carry_mode_online_softmax's ``k_tile.transpose
        (-1, -2)``-fed matmul operand, or any elementwise op on a tile) --
        that branch was, until this test, exercised only by e2e numeric
        assertions on the real Spyre device, with nothing at the unit
        level able to catch a regression to it.

        split_m_elementwise_fn's ``x_tile * 2.0`` gives a genuine Pointwise
        ComputedBuffer consumer of the marker even on CPU (matmul, unlike
        elementwise ops, always aten-falls-back). This test pins the exact
        regression a future "simplify back to a plain rename" would
        reintroduce (see _consume_tile_dim_markers's own docstring): the
        marker's own inner_fn contributes a genuine, non-identity
        per-iteration advance term to its read index (the ``+ 24*u0`` tile-
        slice offset) that a bare NameSwapHandler rename would silently
        drop. Assert that term is actually still present, syntactically, on
        the consumer's post-erasure read -- not just that erasure happened
        at all (which test_marker_erased_and_mapped_after_split_m_splice
        already covers, and which a buggy rename would ALSO satisfy).
        """
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _consume_tile_dim_markers,
            _stacking_carry_indices,
            lookup_marker_dim,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_m_elementwise_fn, (X, Y))

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )

            marker_op = next(
                op
                for op in group_ops
                if getattr(op, "tile_marker_dim", None) is not None
            )
            marker_name = marker_op.get_name()
            self.assertIsInstance(marker_op, ir.ComputedBuffer)

            # The marker's OWN read index (of its real upstream input) is
            # the ground truth this test expects to survive erasure intact.
            marker_reads = [
                d for d in marker_op.get_read_writes().reads if isinstance(d, MemoryDep)
            ]
            self.assertEqual(len(marker_reads), 1)
            marker_input_name = marker_reads[0].name
            marker_own_index = marker_reads[0].index
            self.assertIn(
                loop_var,
                marker_own_index.free_symbols,
                "fixture assumption violated: expected the marker's own "
                "read index to carry the per-iteration advance term "
                f"({loop_var}); got {marker_own_index!r}",
            )

            # The consumer (split_m_elementwise_fn's `x_tile * 2.0`) must
            # be a real ComputedBuffer -- confirming this test actually
            # reaches _inline_marker_into_consumer, not
            # _substitute_direct_input_refs.
            consumer_before = next(
                op
                for op in group_ops
                if isinstance(op, ir.ComputedBuffer)
                and op is not marker_op
                and any(
                    isinstance(d, MemoryDep) and d.name == marker_name
                    for d in op.get_read_writes().reads
                )
            )
            consumer_name = consumer_before.get_name()

            marker_map = _consume_tile_dim_markers(group_ops, graph.operations)

            new_consumer = next(
                op for op in graph.operations if op.get_name() == consumer_name
            )
            self.assertIsInstance(new_consumer, ir.ComputedBuffer)
            post_reads = [
                d
                for d in new_consumer.get_read_writes().reads
                if isinstance(d, MemoryDep) and d.name == marker_input_name
            ]
            self.assertEqual(
                len(post_reads),
                1,
                "expected exactly one post-erasure read of the marker's "
                f"own upstream input {marker_input_name!r}",
            )
            post_index = post_reads[0].index

            # The pin: the composed index must still carry loop_var's
            # coefficient from the marker's OWN index, unchanged -- proof
            # the marker's real per-iteration coordinate transform was
            # composed in, not merely renamed past. A plain
            # NameSwapHandler-style rename would instead reuse the
            # consumer's OWN pre-erasure (marker-relative) index, which
            # never mentioned loop_var at all -- that bug would make this
            # specific assertion fail while still passing
            # test_marker_erased_and_mapped_after_split_m_splice's weaker
            # "marker map is non-empty and erasure happened" checks.
            self.assertIn(
                loop_var,
                post_index.free_symbols,
                "post-erasure consumer read lost the marker's own "
                f"per-iteration advance term ({loop_var}) -- got "
                f"{post_index!r}. This is the exact silent-wrong-answer "
                "regression a plain rename-based marker erasure would "
                "reintroduce.",
            )
            self.assertEqual(
                post_index.coeff(loop_var),
                marker_own_index.coeff(loop_var),
                "post-erasure consumer read's loop_var coefficient must "
                "match the marker's own index's loop_var coefficient "
                "exactly -- the composed index should carry the marker's "
                "real coordinate transform through unchanged, not some "
                "other (e.g. renamed-and-unchanged, or miscomposed) value.",
            )

            # This is a RETAINED-axis consumer, so its post-inline read must
            # still be registered in marker_map -- the simplified classifier
            # must not pass by dropping every inlined read. Its mapped dep is
            # the post-inline read of the marker's own input, and lookup
            # resolves a real retained position (not None).
            mapped_names = {name for name, _dep in marker_map}
            self.assertIn(
                consumer_name,
                mapped_names,
                "a retained-axis consumer's post-inline read must still be "
                "registered in marker_map",
            )
            mapped_dep = next(dep for name, dep in marker_map if name == consumer_name)
            self.assertEqual(mapped_dep.name, marker_input_name)
            self.assertIsNotNone(
                lookup_marker_dim(new_consumer, loop_var),
                "the retained axis must still resolve to a tiled position",
            )

    def test_cached_marker_substitution_invalidates_on_edit(self):
        """_cached_marker_substitution re-extracts once the marker is edited.

        The cache on the marker is reused only while its body, ranges and host
        layouts and its input's host layout are unchanged. A stale hit would
        inline the marker with an old read index, which is wrong code, not a
        crash, so pin each invalidation: patching ``inner_fn`` in place and
        changing the input buffer's host stride must both re-extract.
        """
        from torch._inductor import ir

        from torch_spyre._inductor.wsr import for_each_tile_lowering as lowering
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _cached_marker_substitution,
            _stacking_carry_indices,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_m_elementwise_fn, (X, Y))
        while_op = next(op for op in graph.operations if isinstance(op, ir.WhileLoop))
        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted)
        loop_var = _body_loop_var(while_op)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )
            marker_op = next(
                op
                for op in group_ops
                if getattr(op, "tile_marker_dim", None) is not None
            )
            self.assertIsInstance(marker_op, ir.ComputedBuffer)

            with mock.patch.object(
                lowering, "_marker_substitution", wraps=lowering._marker_substitution
            ) as extract:
                first = _cached_marker_substitution(marker_op)
                self.assertIs(_cached_marker_substitution(marker_op), first)
                self.assertEqual(extract.call_count, 1, "unchanged marker: a hit")

                # A pass patches inner_fn in place on the same body object.
                original_fn = marker_op.data.inner_fn
                object.__setattr__(
                    marker_op.data, "inner_fn", lambda index: original_fn(index)
                )
                self.assertEqual(_cached_marker_substitution(marker_op), first)
                self.assertEqual(extract.call_count, 2, "new inner_fn: a miss")

                # Change the input's host stride.
                input_buf = graph.try_get_buffer(first[0])
                while not isinstance(input_buf, ir.Buffer):
                    input_buf = input_buf.data
                old = input_buf.get_layout()
                self.assertGreater(len(old.size), 1)
                object.__setattr__(
                    input_buf,
                    "layout",
                    ir.FixedLayout(
                        old.device,
                        old.dtype,
                        list(old.size),
                        [stride * 2 for stride in old.stride],
                        old.offset,
                    ),
                )
                _cached_marker_substitution(marker_op)
                self.assertEqual(extract.call_count, 3, "new input stride: a miss")

    def test_marker_with_two_computed_buffer_consumers_retain_advances(self):
        """Paged attention's shape: one marker, two ComputedBuffer consumers,
        BOTH slicing (consuming) the marker's tiled axis.

        paged_gather_kv_fn slices one page index out of the tiled block table
        and hands it to two ``index_select``s (K's page and V's), so the
        table's single dim=0 marker has two consuming reads, both
        inline-branch shaped. A consumed axis is not entered into marker_map,
        so the map holds neither consumer -- the two consumers are found
        directly in the replaced group_ops instead. The contract this pins is
        that BOTH replaced consumers keep the marker's own per-trip advance
        term composed into their post-inline read (the silent-wrong-numerics
        regression test_marker_inlined_preserves_advance_term_on_computed_
        buffer_consumer pins for one consumer), and that the marker ends up
        erased, since every consumer took the inline branch.
        """
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            MarkerResolution,
            _body_loop_var,
            _consume_tile_dim_markers,
            _marker_resolution,
            _stacking_carry_indices,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        from for_each_tile_fixtures import (
            paged_gather_kv_fn,
            paged_gather_kv_inputs,
        )

        args = paged_gather_kv_inputs()
        graph = self._run_graph(paged_gather_kv_fn, args)

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )

            markers = [
                op
                for op in group_ops
                if getattr(op, "tile_marker_dim", None) is not None
            ]
            self.assertEqual(
                len(markers),
                1,
                "fixture assumption violated: only the block table is "
                f"tiled here, so exactly one marker is expected; got {markers!r}",
            )
            marker_op = markers[0]
            marker_name = marker_op.get_name()

            marker_reads = [
                d for d in marker_op.get_read_writes().reads if isinstance(d, MemoryDep)
            ]
            self.assertEqual(len(marker_reads), 1)
            marker_input_name = marker_reads[0].name
            marker_own_index = marker_reads[0].index
            self.assertIn(
                loop_var,
                marker_own_index.free_symbols,
                "fixture assumption violated: expected the marker's own "
                f"read index to carry the per-trip advance ({loop_var}); "
                f"got {marker_own_index!r}",
            )

            consumer_names = {
                op.get_name()
                for op in group_ops
                if isinstance(op, ir.ComputedBuffer)
                and op is not marker_op
                and any(
                    isinstance(d, MemoryDep) and d.name == marker_name
                    for d in op.get_read_writes().reads
                )
            }
            self.assertEqual(
                len(consumer_names),
                2,
                "fixture assumption violated: expected the page index to "
                "be read by two separate ComputedBuffer gathers (K's and "
                f"V's index_select); got {sorted(consumer_names)}",
            )

            marker_map = _consume_tile_dim_markers(group_ops, graph.operations)

            # Each replaced consumer's post-inline read, read while the graph
            # handler is live (get_read_writes needs it).
            consumer_reads = {}
            for name in consumer_names:
                op = next(o for o in group_ops if o.get_name() == name)
                consumer_reads[name] = [
                    d
                    for d in op.get_read_writes().reads
                    if isinstance(d, MemoryDep) and d.name == marker_input_name
                ]

        # Both replaced consumers remain in the group.
        self.assertTrue(
            consumer_names <= {o.get_name() for o in group_ops},
            "both replaced consumers must remain in group_ops",
        )

        # A consumed (sliced) marker axis leaves a pure-constant coordinate, so
        # neither consumer is entered into marker_map.
        mapped_names = {name for name, _dep in marker_map}
        self.assertFalse(
            mapped_names & consumer_names,
            "a consumed (sliced) marker axis must not be entered into "
            f"marker_map; got entries for {sorted(mapped_names & consumer_names)}",
        )

        # Both consumers still exist in the replaced group and each keeps
        # exactly one post-inline read of the marker's input carrying the
        # marker's own per-trip advance coefficient -- composing the transform
        # into the first consumer and merely renaming past the second would
        # satisfy a weaker check.
        for name, reads in consumer_reads.items():
            self.assertEqual(
                len(reads),
                1,
                f"{name} must have exactly one post-inline read of the "
                f"marker's input; got {reads!r}",
            )
            self.assertEqual(
                reads[0].index.coeff(loop_var),
                marker_own_index.coeff(loop_var),
                f"{name}'s post-inline read lost or altered the marker's own "
                f"per-trip advance term ({loop_var}) -- got {reads[0].index!r}, "
                f"marker's own index is {marker_own_index!r}.",
            )

        self.assertEqual(
            _marker_resolution(marker_op),
            MarkerResolution.INLINE_ERASED,
            "with both consumers inlined, the marker no longer needs to be "
            "materialized",
        )
        self.assertNotIn(marker_op, graph.operations)
        self.assertNotIn(marker_op, group_ops)

    def test_marker_with_single_consumer_two_load_sites_retain_advances(self):
        """Issue #6479's shape: one marker, ONE ComputedBuffer consumer that
        reads it from TWO load sites within its own body (``tile +
        tile.T``'s self-transpose add) -- distinct from the two-SEPARATE-
        consumer shape test_marker_with_two_computed_buffer_consumers_
        retain_advances (directly above) pins. Elementwise rather than
        gram_tile_fn's self-matmul (issue #6479's own literal shape,
        exercised end to end on a real device in test_for_each_tile_e2e.py)
        because a matmul lowers as a StarDep-shaped ExternKernelOut on this
        class's CPU-only _run_graph fixture -- see
        symmetric_self_add_tile_fn's own docstring in
        for_each_tile_fixtures.py -- and so cannot reach the
        ComputedBuffer/_inline_marker_into_consumer branch this bug lives
        in without a real Spyre-device compile.

        _consume_tile_dim_markers used to collect one `consumers` entry per
        matching READ rather than per op, so this op's single consumer got
        queued twice; the second pass then handed
        _inline_marker_into_consumer a stale object reference the first
        pass had already swapped out of `operations`, crashing with "is not
        in the operations list". A separate, now-relaxed assertion used to
        reject this shape earlier still, requiring exactly one newly-inlined
        read per consumer. The contract this pins: exactly one consumer op
        is found (not two), and after erasure that one consumer keeps BOTH
        post-inline reads -- each still carrying the marker's own per-trip
        advance term -- with both entered into marker_map.
        """
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            MarkerResolution,
            _body_loop_var,
            _consume_tile_dim_markers,
            _marker_resolution,
            _stacking_carry_indices,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        from for_each_tile_fixtures import symmetric_self_add_tile_fn

        # Square tiles (64x64): tile.transpose(0, 1) must match tile's own
        # shape for the elementwise add to be valid.
        args = (torch.randn(256, 64),)
        graph = self._run_graph(lambda X: symmetric_self_add_tile_fn(X, 64), args)

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )

            markers = [
                op
                for op in group_ops
                if getattr(op, "tile_marker_dim", None) is not None
            ]
            self.assertEqual(
                len(markers),
                1,
                "fixture assumption violated: only the tiled input is "
                f"tiled here, so exactly one marker is expected; got {markers!r}",
            )
            marker_op = markers[0]
            marker_name = marker_op.get_name()

            marker_reads = [
                d for d in marker_op.get_read_writes().reads if isinstance(d, MemoryDep)
            ]
            self.assertEqual(len(marker_reads), 1)
            marker_input_name = marker_reads[0].name
            marker_own_index = marker_reads[0].index
            self.assertIn(
                loop_var,
                marker_own_index.free_symbols,
                "fixture assumption violated: expected the marker's own "
                f"read index to carry the per-trip advance ({loop_var}); "
                f"got {marker_own_index!r}",
            )

            consumer_names = {
                op.get_name()
                for op in group_ops
                if isinstance(op, ir.ComputedBuffer)
                and op is not marker_op
                and any(
                    isinstance(d, MemoryDep) and d.name == marker_name
                    for d in op.get_read_writes().reads
                )
            }
            self.assertEqual(
                len(consumer_names),
                1,
                "fixture assumption violated: the self-matmul must lower "
                "to a single consumer op reading the marker twice, not two "
                f"separate consumer ops; got {sorted(consumer_names)}",
            )
            (consumer_name,) = consumer_names

            # The single consumer reads the marker from two distinct load
            # sites (plain + transposed) BEFORE erasure -- the shape this
            # test exists to pin.
            pre_consumer = next(o for o in group_ops if o.get_name() == consumer_name)
            pre_marker_reads = [
                d
                for d in pre_consumer.get_read_writes().reads
                if isinstance(d, MemoryDep) and d.name == marker_name
            ]
            self.assertEqual(
                len(pre_marker_reads),
                2,
                "fixture assumption violated: expected the self-matmul to "
                f"read the marker from two load sites; got {pre_marker_reads!r}",
            )

            marker_map = _consume_tile_dim_markers(group_ops, graph.operations)

            consumer = next(o for o in group_ops if o.get_name() == consumer_name)
            post_reads = [
                d
                for d in consumer.get_read_writes().reads
                if isinstance(d, MemoryDep) and d.name == marker_input_name
            ]

        self.assertEqual(
            len(post_reads),
            2,
            "both load sites must survive erasure as two distinct "
            f"post-inline reads of the marker's input; got {post_reads!r}",
        )
        for read in post_reads:
            self.assertEqual(
                read.index.coeff(loop_var),
                marker_own_index.coeff(loop_var),
                "a post-inline read lost or altered the marker's own "
                f"per-trip advance term ({loop_var}) -- got {read.index!r}, "
                f"marker's own index is {marker_own_index!r}.",
            )

        mapped_entries = [
            (name, dep) for name, dep in marker_map if name == consumer_name
        ]
        self.assertEqual(
            len(mapped_entries),
            2,
            "marker_map must hold one entry per load site for the single "
            f"consumer; got {mapped_entries!r}",
        )

        self.assertEqual(
            _marker_resolution(marker_op),
            MarkerResolution.INLINE_ERASED,
            "with the marker's sole consumer fully inlined, the marker no "
            "longer needs to be materialized",
        )
        self.assertNotIn(marker_op, graph.operations)
        self.assertNotIn(marker_op, group_ops)

    def test_lookup_marker_dim_picks_first_load_site_on_disagreement(self):
        """A self-contraction's two mapped reads can resolve to DIFFERENT
        positions -- both correct, since the loop advances both of the
        op's own output coordinates (issue #6479) -- so lookup_marker_dim
        must return the first one that resolves, not raise.

        Same fixture/shape as test_marker_with_single_consumer_two_load_
        sites_retain_advances above (symmetric_self_add_tile_fn's ``tile +
        tile.T``, the CPU-reachable stand-in for gram_tile_fn's self-matmul
        -- see that test's docstring for why the real matmul can't be
        unit-tested here). The plain read advances dim 0 (rows); the
        transposed read advances dim 1 (cols) instead. `.reads` is an
        OrderedSet filled in load order, and for this fixture's body
        (``tile + tile.T``) the plain read is the first load site, so
        position 0 is the deterministic answer here -- this pins that, so
        a future change to read order would show up here rather than only
        in the slower e2e suite.
        """
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _consume_tile_dim_markers,
            _stacking_carry_indices,
            lookup_marker_dim,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        from for_each_tile_fixtures import symmetric_self_add_tile_fn

        args = (torch.randn(256, 64),)
        graph = self._run_graph(lambda X: symmetric_self_add_tile_fn(X, 64), args)

        while_op = next(op for op in graph.operations if isinstance(op, ir.WhileLoop))
        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )
            marker_op = next(
                op
                for op in group_ops
                if getattr(op, "tile_marker_dim", None) is not None
            )
            marker_name = marker_op.get_name()
            consumer_name = next(
                op.get_name()
                for op in group_ops
                if isinstance(op, ir.ComputedBuffer)
                and op is not marker_op
                and any(
                    isinstance(d, MemoryDep) and d.name == marker_name
                    for d in op.get_read_writes().reads
                )
            )

            _consume_tile_dim_markers(group_ops, graph.operations)

            consumer = next(o for o in group_ops if o.get_name() == consumer_name)
            result = lookup_marker_dim(consumer, loop_var)

        self.assertEqual(
            result,
            (0, False),
            "lookup_marker_dim must deterministically resolve to the plain "
            "read's position (0), the first load site in .reads' own "
            f"order; got {result!r}",
        )

    def test_marker_with_mixed_consumed_and_retained_load_sites(self):
        """A single consumer reading one marker from two load sites that
        classify DIFFERENTLY: ``tile - tile[:1]`` retains the tiled axis on
        the plain read but consumes it (slices to a constant row) on the
        ``[:1]`` read -- distinct from test_marker_with_single_consumer_
        two_load_sites_retain_advances directly above, where both sites of
        the self-add stay tiled.

        _inline_marker_into_consumer used to return one `consumed` flag for
        the WHOLE op (`all(...)` over every captured load-site coordinate),
        so the op's one non-constant coordinate (the plain read) made
        BOTH newly-inlined reads enter marker_map -- including the `[:1]`
        read, whose own coordinate is a constant and should be omitted the
        same way consumed_row_fn's single-load-site read already is (see
        test_consumed_marker_axis_does_not_resolve_tiled_position). Both
        reads happen to carry the SAME per-trip advance coefficient here,
        so entering the consumed one does not read as obviously wrong
        without checking which read it actually maps to.

        The contract this pins: both load sites still survive erasure as
        two distinct post-inline reads (inlining itself is unaffected), but
        marker_map holds exactly ONE entry for this consumer -- the
        retained (plain) read -- not two.
        """
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            MarkerResolution,
            _body_loop_var,
            _consume_tile_dim_markers,
            _marker_resolution,
            _stacking_carry_indices,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        from for_each_tile_fixtures import mixed_consumed_and_retained_tile_fn

        args = (torch.randn(256, 64),)
        graph = self._run_graph(
            lambda X: mixed_consumed_and_retained_tile_fn(X, 64), args
        )

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )

            markers = [
                op
                for op in group_ops
                if getattr(op, "tile_marker_dim", None) is not None
            ]
            self.assertEqual(
                len(markers),
                1,
                "fixture assumption violated: only the tiled input is "
                f"tiled here, so exactly one marker is expected; got {markers!r}",
            )
            marker_op = markers[0]
            marker_name = marker_op.get_name()

            marker_reads = [
                d for d in marker_op.get_read_writes().reads if isinstance(d, MemoryDep)
            ]
            self.assertEqual(len(marker_reads), 1)
            marker_input_name = marker_reads[0].name
            marker_own_index = marker_reads[0].index
            self.assertIn(
                loop_var,
                marker_own_index.free_symbols,
                "fixture assumption violated: expected the marker's own "
                f"read index to carry the per-trip advance ({loop_var}); "
                f"got {marker_own_index!r}",
            )

            consumer_names = {
                op.get_name()
                for op in group_ops
                if isinstance(op, ir.ComputedBuffer)
                and op is not marker_op
                and any(
                    isinstance(d, MemoryDep) and d.name == marker_name
                    for d in op.get_read_writes().reads
                )
            }
            self.assertEqual(
                len(consumer_names),
                1,
                "fixture assumption violated: tile - tile[:1] must lower "
                "to a single consumer op reading the marker twice, not two "
                f"separate consumer ops; got {sorted(consumer_names)}",
            )
            (consumer_name,) = consumer_names

            # The single consumer reads the marker from two distinct load
            # sites (plain + row-0-broadcast) BEFORE erasure.
            pre_consumer = next(o for o in group_ops if o.get_name() == consumer_name)
            pre_marker_reads = [
                d
                for d in pre_consumer.get_read_writes().reads
                if isinstance(d, MemoryDep) and d.name == marker_name
            ]
            self.assertEqual(
                len(pre_marker_reads),
                2,
                "fixture assumption violated: expected tile - tile[:1] to "
                f"read the marker from two load sites; got {pre_marker_reads!r}",
            )

            marker_map = _consume_tile_dim_markers(group_ops, graph.operations)

            consumer = next(o for o in group_ops if o.get_name() == consumer_name)
            post_reads = [
                d
                for d in consumer.get_read_writes().reads
                if isinstance(d, MemoryDep) and d.name == marker_input_name
            ]

        self.assertEqual(
            len(post_reads),
            2,
            "both load sites must survive erasure as two distinct "
            f"post-inline reads of the marker's input; got {post_reads!r}",
        )
        mapped_entries = [
            (name, dep) for name, dep in marker_map if name == consumer_name
        ]
        self.assertEqual(
            len(mapped_entries),
            1,
            "marker_map must hold exactly one entry for this consumer -- "
            "the retained (plain) read -- not one per load site, since the "
            f"[:1] read's own coordinate is consumed; got {mapped_entries!r}",
        )
        ((_, mapped_dep),) = mapped_entries
        self.assertEqual(
            mapped_dep.index,
            marker_own_index,
            "the one entry marker_map keeps must be the retained (plain) "
            f"read, not the consumed [:1] read; got {mapped_dep.index!r}, "
            f"expected {marker_own_index!r}",
        )

        self.assertEqual(
            _marker_resolution(marker_op),
            MarkerResolution.INLINE_ERASED,
            "with the marker's sole consumer fully inlined, the marker no "
            "longer needs to be materialized",
        )
        self.assertNotIn(marker_op, graph.operations)
        self.assertNotIn(marker_op, group_ops)

    def test_split_k_marker_resolves_reduction_dim(self):
        """IR-level value assertion for split_k_fn's reduction-dim marker.

        Uses self._run_graph (this class's own established pattern, see its
        docstring above) rather than a full torch.compile capture: this
        keeps the test focused on marker resolution alone, independent of
        the full lowering/codegen pipeline (see test_carry_mode_split_k in
        test_for_each_tile_e2e.py, issue #4460, for that pipeline's own
        now-passing end-to-end coverage of this fixture family).

        split_k_fn's matmul lowers on this CPU fixture as an aten-fallback
        ExternKernelOut -- a StarDep-shaped consumer, same as split_m_fn's
        matmul (see test_marker_erased_and_mapped_after_split_m_splice
        above). lookup_marker_dim deliberately returns None for a
        StarDep-mapped entry (see its own docstring: StarDep has no
        .index/.ranges to resolve a consumer-space position from, and its
        only real caller, _hint_ranges_pos, already filters out every
        non-ComputedBuffer op before calling it) -- so the reduction-dim
        value assertion belongs on _consume_tile_dim_markers's own marker
        map, which is what actually records K's position for this op
        shape, not on lookup_marker_dim's consumer-space remapping.
        """
        from torch._inductor import ir
        from torch._inductor.dependencies import StarDep

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _consume_tile_dim_markers,
            _marker_dim,
            _stacking_carry_indices,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        import torch
        from for_each_tile_fixtures import M, K, N

        X, Y = torch.randn(M, K), torch.randn(K, N)
        graph = self._run_graph(split_k_fn, (X, Y))

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )

            # split_k_fn's matmul is a StarDep-shaped consumer (see this
            # test's own docstring above), so _consume_tile_dim_markers
            # keeps both markers materialized rather than erasing them
            # (its own "StarDep-shaped consumer" branch comment) and
            # redirects the matmul's input references to the markers
            # themselves. The marker map is therefore keyed by StarDeps
            # naming the MARKERS (buffers still present in group_ops post-
            # call), not by the raw arg0_1/arg1_1 input names those
            # markers used to be erased down to -- capture the marker names
            # before the call, since group_ops is mutated in place.
            markers_before = {
                op.get_name(): _marker_dim(op)
                for op in group_ops
                if _marker_dim(op) is not None
            }
            self.assertEqual(
                len(markers_before), 2, "expected exactly one marker per matmul input"
            )

            marker_map = _consume_tile_dim_markers(group_ops, graph.operations)

            matmul_op = next(
                op for op in group_ops if isinstance(op, ir.ExternKernelOut)
            )
            matmul_name = matmul_op.get_name()

            x_marker_name, y_marker_name = None, None
            for name, dim in markers_before.items():
                if dim == 1:
                    x_marker_name = name
                elif dim == 0:
                    y_marker_name = name

            x_dim = marker_map.get((matmul_name, StarDep(name=x_marker_name)))
            y_dim = marker_map.get((matmul_name, StarDep(name=y_marker_name)))
            self.assertEqual(
                x_dim,
                1,
                "split_k_fn tiles X along dims=(-1, ...) -- dim 1 of X's "
                "[M, K] shape, the reduction (K) dim",
            )
            self.assertEqual(
                y_dim,
                0,
                "split_k_fn tiles Y along dims=(..., 0) -- dim 0 of Y's "
                "[K, N] shape, the reduction (K) dim",
            )

    def test_lookup_marker_dim_resolves_reduction_dim(self):
        """lookup_marker_dim's is_reduction=True return path (F4.1).

        No existing fixture in this file reaches this path: every CPU
        fixture's marker consumer is either a StarDep-shaped matmul
        (split_m_fn/split_k_fn -- lookup_marker_dim returns None
        immediately for those, see test_split_k_marker_resolves_
        reduction_dim's own docstring) or a Pointwise ComputedBuffer
        (split_m_elementwise_fn), never a Reduction ComputedBuffer.
        Confirmed directly against online_softmax_fn (whose amax/sum
        reductions read tiles derived FROM the marker's consumer, not the
        marker itself): both of its two real markers still resolve to a
        StarDep-shaped matmul consumer on this CPU fixture, same as split_m_
        fn/split_k_fn -- the reduction-dim resolution path genuinely has no
        CPU-fixture-driven route in this file, so this test builds the
        minimal IR directly instead (per the fix-wave brief's own
        guidance), using this class's established mock.Mock(spec=[...])
        convention (see TestSpliceWhileLoop above).

        Mirrors _hint_ranges_pos's own resolution order: op.data is a real
        Reduction (isinstance-checked; mock.Mock(spec=Reduction) passes
        that check), and the marker-identified MemoryDep's index (``r0 +
        3*u0``) is built so u0's (the WhileLoop-splice loop_var) advance
        coefficient (3) coincidentally matches r0's own coefficient (1)
        times r0's range (3) -- the exact coefficient-coincidence equation
        lookup_marker_dim's docstring describes. op_out_coords is
        monkeypatched to a coordinate list that does NOT mention r0, so
        _loop_var_to_ranges_pos misses (r0 is not an output dim) and
        resolution must fall through to the reduction_loop_vars branch --
        which is the one thing this test actually pins: reduction_loop_vars
        derives r0 as op's sole reduction var (it is on the read but not on
        the write), so the candidate's `is_reduction` flag comes out True,
        not from a hint the test injects directly.
        """
        import sympy

        from torch._inductor.dependencies import MemoryDep
        from torch._inductor.ir import Reduction

        import torch_spyre._inductor.pass_utils as pass_utils_mod
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _MARKER_MAPS,
            clear_marker_maps,
            lookup_marker_dim,
        )

        r0, u0 = sympy.symbols("r0 u0")

        # The marker's own read: op's per-iteration advance (u0, coeff 3)
        # coincides with r0's own coefficient (1) times r0's range (3).
        marker_dep = MemoryDep(
            name="marker_buf",
            index=r0 + 3 * u0,
            var_names=(r0,),
            size=(sympy.Integer(3),),
        )
        # op's write does not mention r0 -- r0 is a pure reduction var.
        out_dep = MemoryDep(
            name="reduction_op",
            index=sympy.Symbol("d0"),
            var_names=(sympy.Symbol("d0"),),
            size=(sympy.Integer(1),),
        )

        op = mock.Mock(spec=["get_read_writes", "get_name", "data"])
        op.get_name.return_value = "reduction_op"
        op.data = mock.Mock(spec=Reduction)
        rw = mock.Mock()
        rw.reads = [marker_dep]
        rw.writes = {out_dep}
        op.get_read_writes.return_value = rw

        operations = ["sentinel_operations_list"]
        clear_marker_maps()
        self.addCleanup(clear_marker_maps)
        _MARKER_MAPS[id(operations)] = {("reduction_op", marker_dep): 0}

        graph = mock.Mock(spec=["operations"])
        graph.operations = operations

        with mock.patch.object(
            pass_utils_mod, "op_out_coords", return_value=[sympy.Integer(0)]
        ):
            with V.set_graph_handler(graph):
                result = lookup_marker_dim(op, u0)

        self.assertEqual(
            result,
            (0, True),
            "expected lookup_marker_dim to resolve u0 to reduction "
            "position 0 (is_reduction=True) via r0, the sole var in the "
            "marker-identified dep's ranges that satisfies the "
            "coefficient-coincidence equation",
        )

        # Non-vacuity check: with the marker map entry removed (simulating
        # a marker that was never recorded), lookup_marker_dim must return
        # None instead -- confirming the True-path result above is not
        # returned unconditionally.
        _MARKER_MAPS[id(operations)] = {}
        with mock.patch.object(
            pass_utils_mod, "op_out_coords", return_value=[sympy.Integer(0)]
        ):
            with V.set_graph_handler(graph):
                empty_map_result = lookup_marker_dim(op, u0)
        self.assertIsNone(
            empty_map_result,
            "expected lookup_marker_dim to return None once the marker "
            "map entry is removed -- if this fails, the reduction-dim "
            "resolution above wasn't actually reading from the map",
        )

    def test_hint_ranges_pos_raises_on_unmarked_loop_var_gap(self):
        """_hint_ranges_pos's raise-on-gap guard (F4.2).

        Markers are authoritative and there is no fallback heuristic: an
        op whose read index genuinely mentions a WhileLoop-splice
        loop_var, but which resolves to no output dim, no reduction dim,
        AND no marker-map entry, is an unrecognized shape that must raise
        loudly (coarse_tile.py's _hint_ranges_pos, ~line 2136-2149) rather
        than silently return a guessed/absent position. This safety
        argument -- the entire justification in this branch for deleting
        the old _loop_var_pos_from_reads heuristic with no fallback -- had
        no test coverage anywhere in this file before this test.

        Builds the minimal op/hint directly (this class's established
        mock.Mock(spec=[...]) convention): op's own read index genuinely
        mentions loop_var u0, op.data is not a Reduction (so the reduction-
        ranges branch quickly misses), _loop_var_to_ranges_pos is
        monkeypatched to always miss (op is not tiled along an output dim
        for this hint), and clear_marker_maps() ensures lookup_marker_dim
        has no map entry to resolve against either -- exhausting every
        resolution channel _hint_ranges_pos tries before its final
        raise-on-gap check.
        """
        import sympy

        from torch._inductor.dependencies import MemoryDep

        import torch_spyre._inductor.wsr.loop_tiling_common as loop_tiling_common_mod
        from torch_spyre._inductor.propagate_hints import DimHint
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            clear_marker_maps,
        )

        u0 = sympy.Symbol("u0")
        d0 = sympy.Symbol("d0")

        # op's own read index genuinely mentions loop_var u0 -- the one
        # condition that must be true for a miss to raise rather than
        # return (None, False) as a legitimate loop-invariant op would.
        read_dep = MemoryDep(
            name="some_buf", index=u0 + d0, var_names=(d0,), size=(sympy.Integer(4),)
        )
        op = mock.Mock(spec=["get_read_writes", "get_name", "data"])
        op.get_name.return_value = "gap_op"
        op.data = mock.Mock()  # deliberately not a Reduction instance
        rw = mock.Mock()
        rw.reads = [read_dep]
        rw.writes = {mock.Mock(index=sympy.Integer(0))}
        op.get_read_writes.return_value = rw

        hint = DimHint(
            dim_names=["u0"],
            split_count=1,
            loop_var=u0,
            is_reduction=False,
            loop_var_range=2,
        )

        clear_marker_maps()
        self.addCleanup(clear_marker_maps)

        graph = mock.Mock(spec=["operations"])
        graph.operations = ["sentinel_operations_list"]

        with mock.patch.object(
            loop_tiling_common_mod, "_loop_var_to_ranges_pos", return_value=None
        ):
            with V.set_graph_handler(graph):
                with self.assertRaises(
                    AssertionError,
                    msg="expected _hint_ranges_pos to raise when "
                    "loop_var appears in op's own read index but resolves "
                    "through no channel (output dim, reduction dim, or "
                    "marker map)",
                ):
                    loop_tiling_common_mod._hint_ranges_pos(
                        op, hint, out_coords=[sympy.Integer(0)]
                    )

        # Non-vacuity check: when the read index does NOT mention loop_var
        # at all (a genuinely loop-invariant op), _hint_ranges_pos must NOT
        # raise -- it must return (None, False) instead. This confirms the
        # raise above is conditioned on "loop_var appears in the read
        # index", not unconditional.
        invariant_dep = MemoryDep(
            name="some_buf", index=d0, var_names=(d0,), size=(sympy.Integer(4),)
        )
        invariant_op = mock.Mock(spec=["get_read_writes", "get_name", "data"])
        invariant_op.get_name.return_value = "invariant_op"
        invariant_op.data = mock.Mock()
        invariant_rw = mock.Mock()
        invariant_rw.reads = [invariant_dep]
        invariant_rw.writes = {mock.Mock(index=sympy.Integer(0))}
        invariant_op.get_read_writes.return_value = invariant_rw

        with mock.patch.object(
            loop_tiling_common_mod, "_loop_var_to_ranges_pos", return_value=None
        ):
            with V.set_graph_handler(graph):
                result = loop_tiling_common_mod._hint_ranges_pos(
                    invariant_op, hint, out_coords=[sympy.Integer(0)]
                )
        self.assertEqual(
            result,
            (None, False),
            "expected a genuinely loop-invariant op (whose read index "
            "never mentions loop_var) to resolve to (None, False) without "
            "raising -- if this fails, the raise above isn't actually "
            "conditioned on the mentions_loop_var check",
        )

    def test_consume_tile_dim_markers_raises_on_wrong_consumer_count(self):
        """_consume_tile_dim_markers's consumer-count guards (F4.3).

        A tile_dim_marker op must have at least one consuming read within
        its spliced body, and at most one StarDep-shaped consuming read
        (multiple ComputedBuffer consuming reads ARE supported -- see
        torch.softmax's amax/sub siblings, test_softmax_row_tiled_small).
        Zero consumers and multiple StarDep consumers are both unrecognized/
        unhandled shapes and must raise AssertionError rather than silently
        pick a default or (for the StarDep case) silently produce wrong
        numerics -- untested anywhere in this file before this test. Covers
        both wrong-count shapes in one test (zero, then two StarDep), each
        built directly via this class's established mock.Mock(spec=[...])
        convention (see TestSpliceWhileLoop above) rather than a full
        torch.compile. The zero-consumer shape is believed unreachable
        through the ordinary lowering path, which is why it needs direct
        construction to exercise at all. The two-StarDep-consumer shape is
        NOT unreachable: it is reached for real by
        for_each_tile_fixtures.py's sibling_nested_fn/sibling_nested_
        stardep_fn (two independent WhileLoops both consuming a single
        outer marker on their shared tiled operand via StarDep -- see
        those fixtures' docstrings, issue #4581 territory). It is still
        built directly here too, for a fast, isolated unit test of the
        guard itself rather than a full torch.compile round-trip.
        """
        import sympy

        from torch._inductor.dependencies import MemoryDep
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _consume_tile_dim_markers,
        )

        def make_marker_op():
            marker_op = mock.Mock(
                name="marker_op",
                spec=["get_read_writes", "get_name", "tile_marker_dim"],
            )
            marker_op.get_name.return_value = "marker_buf"
            marker_op.tile_marker_dim = 0
            marker_rw = mock.Mock()
            marker_rw.reads = [
                MemoryDep(
                    name="input_buf", index=sympy.Integer(0), var_names=(), size=()
                )
            ]
            marker_op.get_read_writes.return_value = marker_rw
            return marker_op

        def make_consumer(name):
            consumer_op = mock.Mock(name=name, spec=["get_read_writes", "get_name"])
            consumer_op.get_name.return_value = name
            consumer_rw = mock.Mock()
            consumer_rw.reads = [
                MemoryDep(
                    name="marker_buf", index=sympy.Integer(0), var_names=(), size=()
                )
            ]
            consumer_op.get_read_writes.return_value = consumer_rw
            return consumer_op

        # Zero consumers: the marker op has no consuming read at all.
        zero_marker_op = make_marker_op()
        unrelated_op = mock.Mock(
            name="unrelated_op", spec=["get_read_writes", "get_name"]
        )
        unrelated_op.get_name.return_value = "unrelated_op"
        unrelated_rw = mock.Mock()
        unrelated_rw.reads = []
        unrelated_op.get_read_writes.return_value = unrelated_rw

        zero_group_ops = [zero_marker_op, unrelated_op]
        zero_operations = list(zero_group_ops)
        zero_graph = mock.Mock(spec=["operations"])
        zero_graph.operations = zero_operations

        with V.set_graph_handler(zero_graph):
            with self.assertRaisesRegex(AssertionError, r"has 0 consuming reads"):
                _consume_tile_dim_markers(zero_group_ops, zero_operations)

        # Two consumers: two distinct ops both read the marker's output.
        two_marker_op = make_marker_op()
        consumer_a = make_consumer("consumer_a")
        consumer_b = make_consumer("consumer_b")

        two_group_ops = [two_marker_op, consumer_a, consumer_b]
        two_operations = list(two_group_ops)
        two_graph = mock.Mock(spec=["operations"])
        two_graph.operations = two_operations

        with V.set_graph_handler(two_graph):
            with self.assertRaisesRegex(
                AssertionError, r"has 2 StarDep-shaped consuming reads"
            ):
                _consume_tile_dim_markers(two_group_ops, two_operations)

    def test_consume_tile_dim_markers_stamps_marker_resolution(self):
        """_consume_tile_dim_markers stamps tile_marker_resolution per marker.

        Builds two markers: one whose single consumer is an ordinary
        ComputedBuffer-shaped read (MemoryDep, inline-erase branch) and one
        whose single consumer is StarDep-shaped (kept-materialized branch).
        Confirms each marker ends up stamped with the matching
        MarkerResolution member, and that the inline-erased marker is
        removed from operations/group_ops while the StarDep-kept one
        survives in both -- the pre-existing behavior this task must not
        change, now observable through the new field.

        The StarDep consumer is a bare mock.Mock(spec=[...]), matching
        test_consume_tile_dim_markers_raises_on_wrong_consumer_count's
        convention -- that branch never calls get_read_writes() on
        anything but the mocked reads list. The inline-erase branch is
        different: _inline_marker_into_consumer/replace_computed_buffer_body
        constructs a genuine new ComputedBuffer and _consume_tile_dim_
        markers immediately re-derives its post-inline dep from a REAL
        new_consumer.get_read_writes() call (not a mock return value), which
        recurses into real Inductor tracing (ComputedBuffer.get_read_writes
        -> extract_read_writes -> data.get_pointwise_size()/make_loader())
        that only works against genuine ir.Pointwise/ir.FixedLayout objects
        and a real SizeVarAllocator on V.graph -- a bare mock.Mock() for
        `.data`/`.layout` (confirmed empirically) fails inside that real
        tracing machinery well before reaching this pass's own logic, so
        the inline marker/consumer pair here is built from minimal real IR
        pieces instead.
        """
        import sympy

        from torch._inductor.dependencies import MemoryDep, StarDep
        from torch._inductor.ir import FixedLayout, Pointwise
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import ops
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            MarkerResolution,
            _consume_tile_dim_markers,
            _marker_resolution,
        )

        def make_marker_op(name):
            marker_op = mock.Mock(
                name=name,
                spec=[
                    "get_read_writes",
                    "get_name",
                    "tile_marker_dim",
                    "data",
                    "layout",
                ],
            )
            marker_op.get_name.return_value = name
            marker_op.tile_marker_dim = 0
            marker_op.data = mock.Mock()
            marker_op.layout = mock.Mock(size=(4,), stride=(1,), offset=0)
            marker_rw = mock.Mock()
            d0 = sympy.Symbol("d0")
            marker_rw.reads = [
                MemoryDep(name="input_buf", index=d0, var_names=(d0,), size=(4,))
            ]
            # _marker_substitution (for_each_tile_lowering.py) also reads
            # the marker's own WRITE dep off this same get_read_writes()
            # call, to recover the var_names it substitutes the inline
            # consumer's load-site coordinates into.
            marker_rw.writes = [
                MemoryDep(name=name, index=d0, var_names=(d0,), size=(4,))
            ]
            marker_op.get_read_writes.return_value = marker_rw
            return marker_op

        def make_inline_consumer(name, marker_name):
            consumer_op = mock.Mock(
                name=name,
                spec=[
                    "get_read_writes",
                    "get_name",
                    "get_operation_name",
                    "data",
                    "layout",
                    "operation_name",
                    "_split_size",
                    "_original_inner_fn",
                    "_original_ranges",
                    "_original_reduction_ranges",
                    "origins",
                    "origin_node",
                ],
            )
            consumer_op.get_name.return_value = name
            consumer_op.get_operation_name.return_value = name

            def inner_fn(index):
                return ops.load(marker_name, index[0])

            # A real Pointwise/FixedLayout pair -- required because
            # _consume_tile_dim_markers calls the real
            # ComputedBuffer.get_read_writes() on the reconstructed
            # consumer below (see this test's docstring); a mock.Mock()
            # `.data`/`.layout` cannot satisfy that real tracing path.
            consumer_op.data = Pointwise(
                device=torch.device("cpu"),
                dtype=torch.float32,
                inner_fn=inner_fn,
                ranges=[sympy.Integer(4)],
            )
            consumer_op.layout = FixedLayout(torch.device("cpu"), torch.float32, [4])
            consumer_op.operation_name = name
            consumer_op._split_size = None
            consumer_op._original_inner_fn = None
            consumer_op._original_ranges = None
            consumer_op._original_reduction_ranges = None
            consumer_op.origins = set()
            consumer_op.origin_node = None
            consumer_rw = mock.Mock()
            consumer_rw.reads = [
                MemoryDep(
                    name=marker_name, index=sympy.Integer(0), var_names=(), size=()
                )
            ]
            consumer_op.get_read_writes.return_value = consumer_rw
            return consumer_op

        def make_stardep_consumer(name, marker_name):
            consumer_op = mock.Mock(name=name, spec=["get_read_writes", "get_name"])
            consumer_op.get_name.return_value = name
            consumer_rw = mock.Mock()
            consumer_rw.reads = [StarDep(name=marker_name, mode=None)]
            consumer_op.get_read_writes.return_value = consumer_rw
            return consumer_op

        inline_marker = make_marker_op("inline_marker")
        inline_consumer = make_inline_consumer("inline_consumer", "inline_marker")
        stardep_marker = make_marker_op("stardep_marker")
        stardep_consumer = make_stardep_consumer("stardep_consumer", "stardep_marker")

        group_ops = [inline_marker, inline_consumer, stardep_marker, stardep_consumer]
        operations = list(group_ops)
        # Real SizeVarAllocator: is_zero_elements() (hit while re-tracing
        # the reconstructed inline consumer's get_read_writes(), see this
        # test's docstring) calls V.graph.sizevars.statically_known_true(),
        # which a plain mock.Mock() cannot satisfy.
        graph = mock.Mock(
            spec=["operations", "name_to_buffer", "name_to_op", "sizevars"]
        )
        graph.operations = operations
        graph.name_to_buffer = {}
        graph.name_to_op = {}
        graph.sizevars = SizeVarAllocator()

        with V.set_graph_handler(graph):
            _consume_tile_dim_markers(group_ops, operations)

        self.assertEqual(
            _marker_resolution(inline_marker),
            MarkerResolution.INLINE_ERASED,
            "expected the ComputedBuffer/MemoryDep-consumed marker to be "
            "stamped INLINE_ERASED",
        )
        self.assertEqual(
            _marker_resolution(stardep_marker),
            MarkerResolution.STAR_DEP_KEPT,
            "expected the StarDep-consumed marker to be stamped STAR_DEP_KEPT",
        )
        self.assertNotIn(
            inline_marker,
            operations,
            "inline-erased marker must still be removed from operations "
            "(pre-existing behavior, must not regress)",
        )
        self.assertIn(
            stardep_marker,
            operations,
            "StarDep-kept marker must still remain in operations "
            "(pre-existing behavior, must not regress)",
        )

    def test_nested_for_each_tile_markers_resolve_correctly(self):
        """Two tile_dim_marker-tagged reads at two nesting levels resolve.

        nested_split_m_then_k_fn wraps an outer M-tiling for_each_tile
        around an inner K-tiling for_each_tile -- the exact ambiguity the
        marker mechanism exists to eliminate (this is the case that would
        have been silently wrong under the deleted
        _loop_var_pos_from_reads heuristic). This drives the REAL
        splice_while_loops entry point (registered as this pipeline's
        first CustomPreSchedulingPasses pass) directly, rather than
        manually replaying splice_while_loop twice.

        Requires a real Spyre-device compile, not plain CPU tensors:
        CustomPreSchedulingPasses.__call__ early-returns
        (_operations_have_spyre_device check) for a device-less graph, so
        splice_while_loops -- and therefore marker consumption -- never
        runs at all on CPU tensors. (Confirmed directly: on CPU tensors,
        the top-level graph still has 1 unspliced ir.WhileLoop even after
        the full compile returns, because the whole pipeline was skipped,
        not because splicing failed.)

        splice_while_loops is the pipeline's *first* pass; every later
        pass in the pipeline (propagate_named_dims, assign_dim_hints, ...,
        propagate_spyre_tensor_layouts, codegen) runs after it and is
        irrelevant to what this test checks. Issue #4460's stick-layout/
        read-copy gap (the same gap test_carry_mode_split_k in
        test_for_each_tile_e2e.py now passes against) is fixed for this
        fixture's shape, and issue #4706's OS-5 symbol-consistency gap on
        splice_while_loops's synthetic carry/tile-read redirect `identity`
        op (a distinct follow-up to issue #4581) is fixed too, per
        create_tensor_arg's device_tile_advance_expr handling
        (torch_spyre/_inductor/wsr/for_each_tile_lowering.py). The fixture
        now compiles cleanly all the way through. This test monkeypatches
        splice_while_loops itself (the
        name torch_spyre._inductor.passes imports and calls directly) to
        capture a *snapshot* of graph.operations right as it returns, and
        tolerates the new OS-5 InductorError afterward in a later,
        unrelated pass -- the same structure the original test used for
        the "indirect symbol" error it used to tolerate, updated to the
        new error this fix's guard change causes the pipeline to reach.

        The capture must be a snapshot (``list(graph.operations)``, a new
        list object), not a live reference to ``graph`` or to
        ``graph.operations`` itself. ``graph.operations`` is the SAME list
        object throughout the whole compile -- deadcode_elimination (the
        very next pass after splice_while_loops) and every later pass keep
        mutating it in place. Critically, DCE deletes an unspliced-but-
        still-present WhileLoop op for a completely unrelated reason: with
        no splice, the WhileLoop's output is never wired into anything
        downstream, so DCE treats it as ordinary dead code and removes it
        -- exactly as if splicing had succeeded. That means a *live* read of
        ``graph.operations`` taken after the full compile returns cannot
        tell "the marker/splice mechanism actually ran" apart from "the
        marker/splice mechanism was completely disabled": both leave 0
        WhileLoop ops by the time such a read happens. Only a snapshot
        taken inside the monkeypatch, before DCE or any later pass can
        touch the list again, actually pins down the state right after
        splice_while_loops returns.
        """
        import torch
        import torch_spyre  # noqa: F401  registers the "spyre" device
        from torch_spyre.constants import DEVICE_NAME

        import torch_spyre._inductor.passes as passes_mod
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            nested_split_m_then_k_fn,
        )
        from torch._inductor import ir

        X = torch.randn(256, 256, device=DEVICE_NAME, dtype=torch.float16)
        Y = torch.randn(256, 64, device=DEVICE_NAME, dtype=torch.float16)

        captured = {}
        original_splice_while_loops = passes_mod.splice_while_loops

        def capturing_splice_while_loops(graph):
            result = original_splice_while_loops(graph)
            captured["graph"] = graph
            # Snapshot -- a NEW list object -- taken at the exact instant
            # splice_while_loops returns, before deadcode_elimination (the
            # very next pass) or anything after it can mutate
            # graph.operations further. See this test's docstring for why
            # a live read of graph.operations after the full compile
            # returns cannot distinguish "spliced correctly" from
            # "splicing was a no-op and DCE pruned the orphaned WhileLoop
            # as unrelated dead code."
            captured["operations"] = list(all_ops(graph.operations))
            return result

        passes_mod.splice_while_loops = capturing_splice_while_loops
        try:
            capture_post_grad_while_loop(nested_split_m_then_k_fn, (X, Y))
        finally:
            passes_mod.splice_while_loops = original_splice_while_loops

        self.assertIn("graph", captured, "splice_while_loops was never called/captured")
        self.assertIn(
            "operations", captured, "splice_while_loops was never called/captured"
        )
        operations = captured["operations"]
        # Right after splice_while_loops returns -- read from the snapshot,
        # NOT from graph.operations re-read now (see docstring: DCE and
        # later passes have already mutated that live list further by the
        # time this line runs) -- both the outer and inner WhileLoop must
        # already be spliced and every marker at both nesting levels
        # already consumed.
        remaining_while_ops = [op for op in operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(
            remaining_while_ops,
            [],
            "expected both nesting levels to be fully spliced",
        )
        # nested_split_m_then_k_fn's inner loop is split_k-shaped (matmul
        # consumer -- an aten-fallback ExternKernelOut, a StarDep-shaped
        # read; see this test's own docstring above). Per
        # _consume_tile_dim_markers's docstring, a StarDep-shaped
        # consumer's marker is deliberately kept materialized in
        # graph.operations (never erased) rather than erased the way a
        # ComputedBuffer consumer's marker is -- so unlike the outer
        # M-tiling marker (consumed by a Pointwise/Reduction ComputedBuffer
        # inside the outer body, erased normally), the inner K-tiling
        # marker is expected to still be present here. Exactly one marker
        # should remain: the fixture has exactly one StarDep-shaped
        # (matmul) marker consumer, at the inner nesting level.
        remaining_markers = [
            op for op in operations if getattr(op, "tile_marker_dim", None) is not None
        ]
        self.assertEqual(
            len(remaining_markers),
            1,
            "expected exactly one surviving marker (the inner split_k "
            "matmul's StarDep-shaped consumer -- see "
            "_consume_tile_dim_markers's own docstring on why that branch "
            "keeps its marker materialized rather than erasing it)",
        )

    def test_gather_mode_nested_resolves_correctly(self):
        """Kind.GATHER nested inside another for_each_tile splices cleanly.

        paged_gather_nested_fn wraps an outer map over Q-row-tiles around
        paged_gather_fn's own gather-mode body (tiled block table, invariant
        page pool, one page gathered per trip via a POINT read of the page
        index -- see paged_gather_fn's docstring). Every prior nested
        fixture in this file nests Kind.SLICE loops inside each other; this
        is the first to nest a Kind.GATHER loop, which resolves its own
        tile_dim_marker via a point read rather than a sliced-tensor read.
        Asserts both WhileLoop ops (outer map, inner gather) are fully
        spliced -- same shape, and same snapshot-before-DCE requirement, as
        test_nested_for_each_tile_markers_resolve_correctly's check for the
        Kind.SLICE-in-Kind.SLICE case (see that test's docstring for why a
        live post-compile read of graph.operations cannot distinguish
        "spliced correctly" from "splicing was a no-op and DCE pruned the
        orphaned WhileLoop as unrelated dead code").
        """
        import torch_spyre  # noqa: F401  registers the "spyre" device
        from torch_spyre.constants import DEVICE_NAME
        from torch._inductor import ir

        import torch_spyre._inductor.passes as passes_mod
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            paged_gather_inputs,
            paged_gather_nested_fn,
        )

        pages, table, q = paged_gather_inputs()
        pages = pages.to(DEVICE_NAME)
        table = table.to(DEVICE_NAME)
        q = q.to(DEVICE_NAME)

        captured = {}
        original_splice_while_loops = passes_mod.splice_while_loops

        def capturing_splice_while_loops(graph):
            result = original_splice_while_loops(graph)
            # No captured["graph"] here (unlike the sibling
            # test_nested_for_each_tile_markers_resolve_correctly): this test
            # only checks that both WhileLoops were spliced, not marker
            # survival, so it has no later use for the graph reference.
            captured["operations"] = list(all_ops(graph.operations))
            return result

        passes_mod.splice_while_loops = capturing_splice_while_loops
        try:
            capture_post_grad_while_loop(paged_gather_nested_fn, (pages, table, q))
        finally:
            passes_mod.splice_while_loops = original_splice_while_loops

        self.assertIn(
            "operations", captured, "splice_while_loops was never called/captured"
        )
        remaining_while_ops = [
            op for op in captured["operations"] if isinstance(op, ir.WhileLoop)
        ]
        self.assertEqual(
            remaining_while_ops,
            [],
            "expected both nesting levels (outer map, inner gather) to be "
            "fully spliced",
        )

    def test_triple_nested_stardep_outer_resolves_correctly(self):
        """Three-level nesting, STAR_DEP_KEPT at the outer level: marker
        splicing/resolution completes correctly and the fixture compiles
        cleanly to completion.

        Directly analogous to test_nested_for_each_tile_markers_resolve_
        correctly's finding for the (simpler, 2-level)
        nested_split_m_then_k_fn fixture: splice_while_loops fully splices
        both WhileLoop ops (0 remain) and both outer-level STAR_DEP_KEPT
        markers survive correctly-tagged. Issue #4706's OS-5 symbol-
        consistency gap on a synthetic `identity` op inserted by
        splice_while_loops's carry/tile-read redirect -- the same gap
        documented on test_nested_for_each_tile_markers_resolve_correctly
        and on test_nested_for_each_tile_value_correct -- is fixed for
        depth=3 nesting too (not just depth=2).
        """
        import torch
        import torch_spyre  # noqa: F401
        from torch_spyre.constants import DEVICE_NAME
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            triple_nested_stardep_outer_fn,
        )

        X = torch.randn(2, 256, 256, device=DEVICE_NAME, dtype=torch.float16)
        Y = torch.randn(2, 256, 64, device=DEVICE_NAME, dtype=torch.float16)
        capture_post_grad_while_loop(triple_nested_stardep_outer_fn, (X, Y))

    def test_triple_nested_stardep_middle_resolves_correctly(self):
        """Three-level nesting, STAR_DEP_KEPT at the middle level: marker
        splicing/resolution completes correctly and the fixture compiles
        cleanly to completion.

        Same fix as test_triple_nested_stardep_outer_resolves_correctly --
        see that test's docstring for the full explanation.
        """
        import torch
        import torch_spyre  # noqa: F401
        from torch_spyre.constants import DEVICE_NAME
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            triple_nested_stardep_middle_fn,
        )

        X = torch.randn(2, 256, 256, device=DEVICE_NAME, dtype=torch.float16)
        Y = torch.randn(2, 256, 64, device=DEVICE_NAME, dtype=torch.float16)
        capture_post_grad_while_loop(triple_nested_stardep_middle_fn, (X, Y))

    def test_triple_nested_stardep_inner_resolves_correctly(self):
        """Three-level nesting, STAR_DEP_KEPT at the inner level: marker
        splicing/resolution completes correctly and the fixture compiles
        cleanly to completion.

        Same fix as test_triple_nested_stardep_outer_resolves_correctly --
        see that test's docstring for the full explanation.
        """
        import torch
        import torch_spyre  # noqa: F401
        from torch_spyre.constants import DEVICE_NAME
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            triple_nested_stardep_inner_fn,
        )

        X = torch.randn(2, 256, 256, device=DEVICE_NAME, dtype=torch.float16)
        Y = torch.randn(2, 256, 64, device=DEVICE_NAME, dtype=torch.float16)
        capture_post_grad_while_loop(triple_nested_stardep_inner_fn, (X, Y))

    def test_triple_nested_stardep_multilevel_resolves_correctly(self):
        """Three-level nesting, STAR_DEP_KEPT at two levels at once: marker
        splicing/resolution completes correctly and the fixture compiles
        cleanly to completion.

        Same fix as test_triple_nested_stardep_outer_resolves_correctly --
        see that test's docstring for the full explanation.

        NOTE: independent of that, this fixture currently exercises
        the SAME two outer-level markers as
        test_triple_nested_stardep_outer_resolves_correctly, not independent
        two-marker interaction. Task 3 found that triple_nested_stardep_
        multilevel_fn's inner-level marker is completely absent after
        splicing when the outer level is also STAR_DEP_KEPT (a separate,
        real, independently-confirmed finding -- see that fixture's
        docstring in for_each_tile_fixtures.py). This test does NOT prove
        the intended independent-multi-marker-interaction case pending a
        fix to that inner-marker-loss finding.
        """
        import torch
        import torch_spyre  # noqa: F401
        from torch_spyre.constants import DEVICE_NAME
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            triple_nested_stardep_multilevel_fn,
        )

        X = torch.randn(2, 256, 256, device=DEVICE_NAME, dtype=torch.float16)
        Y = torch.randn(2, 256, 64, device=DEVICE_NAME, dtype=torch.float16)
        capture_post_grad_while_loop(triple_nested_stardep_multilevel_fn, (X, Y))

    def test_sibling_nested_resolves_correctly(self):
        """Two sibling (non-nested) for_each_tile loops sharing one outer
        marker do NOT compile -- a real, already triple-confirmed
        architectural gap, not a fixture bug.

        sibling_nested_fn's outer for_each_tile stamps exactly one dim=0
        marker on x_tile, and hands that same x_tile directly to both
        sibling_a's and sibling_b's inner for_each_tile calls. Each lowers
        to its own WhileLoop op, so the single marker ends up with 2
        consuming reads via StarDep -- but _consume_tile_dim_markers's
        hard assertion requires exactly 1. This is issue #4581 territory
        (out of scope for this plan); see sibling_nested_fn's docstring in
        for_each_tile_fixtures.py for the full mechanism writeup. This test
        asserts (a) the eager reference is correct on its own (no device,
        no compile) and (b) compiling raises the documented assertion,
        matched on a naming-independent substring so it survives unrelated
        upstream op-naming shifts.
        """
        import torch
        import torch_spyre  # noqa: F401
        from torch._inductor.exc import InductorError
        from torch_spyre.constants import DEVICE_NAME
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            sibling_nested_fn,
            sibling_nested_reference,
        )

        X = torch.randn(256, 256, dtype=torch.float16)
        Y = torch.randn(256, 64, dtype=torch.float16)
        expected = sibling_nested_reference(X, Y)
        actual = sibling_nested_fn(X, Y)
        torch.testing.assert_close(actual, expected)

        X_dev = X.to(DEVICE_NAME)
        Y_dev = Y.to(DEVICE_NAME)
        with pytest.raises(
            InductorError, match="consuming reads within its spliced body"
        ):
            capture_post_grad_while_loop(sibling_nested_fn, (X_dev, Y_dev))

    def test_sibling_nested_stardep_resolves_correctly(self):
        """Two sibling for_each_tile loops, one STAR_DEP_KEPT and one
        INLINE_ERASED, sharing one outer marker, do NOT compile -- the same
        real, already triple-confirmed architectural gap as
        test_sibling_nested_resolves_correctly.

        sibling_nested_stardep_fn is structurally identical to
        sibling_nested_fn in the way that matters here: a single outer
        dim=0 marker on x_tile is handed directly to two sibling inner
        for_each_tile calls, each becoming its own WhileLoop consumer of
        that one marker via StarDep -- 2 consuming reads where
        _consume_tile_dim_markers requires exactly 1. See
        sibling_nested_stardep_fn's docstring in for_each_tile_fixtures.py
        for the full mechanism writeup. This test asserts (a) the eager
        reference is correct on its own (no device, no compile) and (b)
        compiling raises the documented assertion, matched on a naming-
        independent substring.
        """
        import torch
        import torch_spyre  # noqa: F401
        from torch._inductor.exc import InductorError
        from torch_spyre.constants import DEVICE_NAME
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            sibling_nested_stardep_fn,
            sibling_nested_stardep_reference,
        )

        X = torch.randn(256, 256, dtype=torch.float16)
        Y = torch.randn(256, 64, dtype=torch.float16)
        expected = sibling_nested_stardep_reference(X, Y)
        actual = sibling_nested_stardep_fn(X, Y)
        torch.testing.assert_close(actual, expected)

        X_dev = X.to(DEVICE_NAME)
        Y_dev = Y.to(DEVICE_NAME)
        with pytest.raises(
            InductorError, match="consuming reads within its spliced body"
        ):
            capture_post_grad_while_loop(sibling_nested_stardep_fn, (X_dev, Y_dev))

    def test_nested_for_each_tile_markers_snapshot_catches_noop_splice_stub(self):
        """Mutation coverage for the snapshot fix above.

        A `splice_while_loops` stub that does nothing but `return None` --
        never calling the real splicer, never mutating graph.operations
        itself -- leaves an unspliced WhileLoop genuinely present at the
        instant it returns. Confirms the fixed (snapshot-based) test body
        actually catches that: the snapshot must show 1 remaining
        WhileLoop op, so the first assertion in
        test_nested_for_each_tile_markers_resolve_correctly's body must
        fail against it.

        This is a DIFFERENT mutation from either of this file's other two
        for-each-tile-marker mutation tests:
          - a try_prove_for_each_tile-rejection mutation (not present in
            this file; see the fix-round-1 commit message) blocks
            splice_while_loops from ever attempting to splice a given
            WhileLoop at all -- a different code path.
          - test_nested_for_each_tile_markers_snapshot_catches_leftover_
            marker_injection (below) targets the SECOND assertion
            (remaining_markers) by injecting a fake marker into the
            snapshot AFTER capture, so it is unaffected by the live-
            reference-vs-snapshot issue this test targets.
        Neither of those exercises "splice_while_loops runs but does no
        real re-wiring work, and DCE prunes the evidence afterward
        regardless" -- the exact gap the snapshot fix above closes. Without
        the snapshot fix (i.e. reading live graph.operations after the
        full compile returns), this exact stub was independently confirmed
        to slip through: DCE deletes the orphaned, unspliced WhileLoop as
        ordinary dead code by the time such a live read happens, so the
        buggy test body would see 0 remaining WhileLoop ops here too --
        indistinguishable from a correct splice.
        """
        import torch
        import torch_spyre  # noqa: F401  registers the "spyre" device
        from torch_spyre.constants import DEVICE_NAME

        import torch_spyre._inductor.passes as passes_mod
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            nested_split_m_then_k_fn,
        )
        from torch._inductor import ir
        from torch._inductor.exc import InductorError

        X = torch.randn(256, 256, device=DEVICE_NAME, dtype=torch.float16)
        Y = torch.randn(256, 64, device=DEVICE_NAME, dtype=torch.float16)

        captured = {}
        original_splice_while_loops = passes_mod.splice_while_loops

        def noop_splice_while_loops(graph):
            # Deliberately broken: never calls the real splicer, never
            # rewires or mutates anything. The WhileLoop op it was handed
            # is still fully intact in graph.operations right now.
            captured["operations"] = list(all_ops(graph.operations))
            return None

        passes_mod.splice_while_loops = noop_splice_while_loops
        try:
            capture_post_grad_while_loop(nested_split_m_then_k_fn, (X, Y))
        except InductorError:
            # With no splice at all, later passes may fail in ways that
            # have nothing to do with issue #4460 -- any InductorError here
            # is fine to swallow; this mutation test only cares about the
            # snapshot taken above.
            pass
        finally:
            passes_mod.splice_while_loops = original_splice_while_loops

        self.assertIn(
            "operations", captured, "noop_splice_while_loops was never called"
        )
        operations = captured["operations"]
        remaining_while_ops = [op for op in operations if isinstance(op, ir.WhileLoop)]
        # This is the mutation catch: the no-op stub leaves the WhileLoop
        # genuinely present in the snapshot. If this assertion ever starts
        # passing (i.e. remaining_while_ops == []), the snapshot fix has
        # regressed back to something DCE can erase before capture.
        self.assertEqual(
            len(remaining_while_ops),
            1,
            "expected the no-op splice_while_loops stub to leave exactly "
            "one unspliced WhileLoop in the snapshot -- if this fails, "
            "the snapshot is no longer catching a disabled splice pass",
        )

    def test_nested_for_each_tile_markers_snapshot_catches_leftover_marker_injection(
        self,
    ):
        """Mutation coverage for the remaining_markers assertion (F1's fix).

        Drives the exact same real capture as
        test_nested_for_each_tile_markers_resolve_correctly (a genuine,
        unmutated splice_while_loops run), then -- AFTER the snapshot is
        taken -- tags one real op already in the snapshot with
        ``tile_marker_dim = 0``, simulating a marker that for some reason
        survived splicing/consumption. The fixed assertion
        (``getattr(op, "tile_marker_dim", None) is not None``) must catch
        this: it is the mutation test for the SECOND assertion in
        test_nested_for_each_tile_markers_resolve_correctly's body
        (remaining_markers), the counterpart to
        test_nested_for_each_tile_markers_snapshot_catches_noop_splice_stub
        (above), which mutates the *splice* to prove the *WhileLoop*
        assertion is non-vacuous -- this test mutates the *marker* state
        instead, to prove the *remaining_markers* assertion is non-vacuous.

        This directly guards against F1's actual bug: the pre-fix check
        (``hasattr(op, "data") and hasattr(op.data, "tile_marker_dim")``)
        looked one level too deep (at ``op.data``, the Pointwise/Reduction
        IR expression, which never carries the attribute) instead of at
        ``op`` itself (the ComputedBuffer, which is what
        ``lower_tile_dim_marker`` actually stamps). That pre-fix check
        would stay vacuously ``[]`` against this exact mutation -- confirmed
        directly while developing this fix, not merely asserted here.
        """
        import torch
        import torch_spyre  # noqa: F401  registers the "spyre" device
        from torch_spyre.constants import DEVICE_NAME

        import torch_spyre._inductor.passes as passes_mod
        from for_each_tile_fixtures import (
            capture_post_grad_while_loop,
            nested_split_m_then_k_fn,
        )
        from torch._inductor.exc import InductorError

        X = torch.randn(256, 256, device=DEVICE_NAME, dtype=torch.float16)
        Y = torch.randn(256, 64, device=DEVICE_NAME, dtype=torch.float16)

        captured = {}
        original_splice_while_loops = passes_mod.splice_while_loops

        def capturing_splice_while_loops(graph):
            result = original_splice_while_loops(graph)
            captured["operations"] = list(all_ops(graph.operations))
            return result

        passes_mod.splice_while_loops = capturing_splice_while_loops
        try:
            capture_post_grad_while_loop(nested_split_m_then_k_fn, (X, Y))
        except InductorError:
            # Same tolerated, unrelated issue #4460 gap as the test this
            # mirrors; irrelevant to this test's own mutation.
            pass
        finally:
            passes_mod.splice_while_loops = original_splice_while_loops

        self.assertIn(
            "operations", captured, "splice_while_loops was never called/captured"
        )
        operations = captured["operations"]

        # Sanity check on the real, unmutated snapshot: exactly the one
        # StarDep-shaped (inner split_k matmul) marker survives here, same
        # as test_nested_for_each_tile_markers_resolve_correctly asserts
        # (see that test's docstring for why -- _consume_tile_dim_markers
        # deliberately keeps a StarDep-shaped consumer's marker
        # materialized rather than erasing it).
        real_markers_before_injection = [
            op for op in operations if getattr(op, "tile_marker_dim", None) is not None
        ]
        self.assertEqual(
            len(real_markers_before_injection),
            1,
            "fixture assumption violated: expected exactly one surviving "
            "(StarDep-branch) marker before this test's own injection",
        )

        # The mutation: tag a real op already in the snapshot -- one that
        # does not already carry tile_marker_dim -- to simulate an EXTRA
        # marker left behind by an incomplete splice/consumption, on top
        # of the one real survivor above.
        victim = next(
            op
            for op in operations
            if not hasattr(op, "tile_marker_dim")
            and op not in real_markers_before_injection
        )
        self.assertFalse(
            hasattr(victim, "tile_marker_dim"),
            "fixture assumption violated: victim op already carries "
            "tile_marker_dim before injection",
        )
        victim.tile_marker_dim = 0
        try:
            remaining_markers = [
                op
                for op in operations
                if getattr(op, "tile_marker_dim", None) is not None
            ]
            # This is the mutation catch: the fixed assertion must see the
            # injected marker IN ADDITION TO the one real survivor. If
            # this assertion ever starts passing with victim missing, the
            # remaining_markers check has regressed back to something that
            # cannot see a real, ComputedBuffer-level tile_marker_dim tag
            # -- e.g. F1's original one-level-too-deep `op.data` bug.
            self.assertEqual(
                sorted(remaining_markers, key=id),
                sorted([*real_markers_before_injection, victim], key=id),
                "expected the injected tile_marker_dim to be caught by the "
                "remaining_markers filter alongside the one real survivor "
                "-- if this fails, the filter is no longer catching a "
                "marker tagged directly on the op",
            )
        finally:
            del victim.tile_marker_dim

    def test_nested_for_each_tile_value_correct(self):
        """Depth=2 nested for_each_tile (outer M-tile, inner split-K carry)
        compiles and produces numerically correct output end to end.

        Issue #4460 (stick-layout/read-copy reconciliation gap in
        propagate_layouts.py) and issue #4706 (OS-5 symbol-consistency gap
        on splice_while_loops's synthetic `identity` op) are both fixed for
        this fixture's shape. Issue #4701 investigated an apparent
        nondeterministic numeric mismatch here; that turned out to be this
        test's reference not matching Spyre's actual dl16 compute precision
        (unit-variance randn inputs at K=256 blow up output magnitude, and
        the reference wasn't rounded to approximate dl16) rather than a
        memory-safety bug -- with methodology matching
        test_nested_split_m_then_k (test_for_each_tile_e2e.py), the result
        is deterministic and correct.
        """
        import torch
        import torch_spyre  # noqa: F401  registers the "spyre" device
        from torch_spyre.constants import DEVICE_NAME

        from for_each_tile_fixtures import (
            nested_split_m_then_k_fn,
            nested_split_m_then_k_reference,
        )
        from utils_inductor import cached_xavier, dl16_round

        torch._dynamo.reset()
        X = cached_xavier((256, 256))
        Y = cached_xavier((256, 64), differentiation=1)
        expected = nested_split_m_then_k_reference(
            dl16_round(X.float()), dl16_round(Y.float())
        )

        compiled = torch.compile(
            nested_split_m_then_k_fn, backend="inductor", fullgraph=True
        )
        actual = compiled(X.to(DEVICE_NAME), Y.to(DEVICE_NAME))
        torch.testing.assert_close(actual.cpu().float(), expected, atol=1e-2, rtol=1e-2)

    def test_nested_online_softmax_value_correct(self):
        """Map-outer/carry-inner nesting with a multi-leaf carry compiles and
        produces numerically correct output end to end.

        nested_online_softmax_fn maps Q-row-tiles around online_softmax_fn's
        own 3-leaf (m, denom, acc) carry over K/V tiles -- previously only
        exercised by test_nested_late_created_ops_inherit_ancestor_loop_info
        (loop_member/marker propagation on mocked IR, no device compile, no
        numerics). This closes that gap: same dl16-rounded-reference,
        xavier-input methodology as test_carry_mode_online_softmax
        (test_for_each_tile_e2e.py), since the inner loop is exactly that
        fixture's carry recurrence, just re-run once per outer Q-tile.
        """
        import torch
        import torch_spyre  # noqa: F401  registers the "spyre" device
        from torch_spyre.constants import DEVICE_NAME

        from for_each_tile_fixtures import (
            D,
            LK,
            LQ,
            nested_online_softmax_fn,
            nested_online_softmax_reference,
        )
        from utils_inductor import cached_xavier, dl16_round

        torch._dynamo.reset()
        Q = cached_xavier((LQ, D))
        K = cached_xavier((LK, D), differentiation=1)
        V = cached_xavier((LK, D), differentiation=2)
        expected = nested_online_softmax_reference(
            dl16_round(Q.float()), dl16_round(K.float()), dl16_round(V.float())
        )

        compiled = torch.compile(
            nested_online_softmax_fn, backend="inductor", fullgraph=True
        )
        actual = compiled(Q.to(DEVICE_NAME), K.to(DEVICE_NAME), V.to(DEVICE_NAME))
        torch.testing.assert_close(actual.cpu().float(), expected, atol=1e-2, rtol=1e-2)

    def test_consumed_marker_axis_does_not_resolve_tiled_position(self):
        """A tile axis consumed at its consumer must not be stamped loop_tiled.

        consumed_row_fn slices the tiled block table's dim 0 to a constant, so the
        inlined flat-table read is ``e + 32*u0`` -- the coefficient coincidence that
        used to make lookup_marker_dim call the entries axis tiled. Real lowering,
        CPU-only: consume the marker, stamp the real group, then assert the entries
        axis is not loop_tiled and the read's own per-trip advance is exactly 32.
        """
        import sympy
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _consume_tile_dim_markers,
            _stacking_carry_indices,
            _stamp_direct_loop_info,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        from for_each_tile_fixtures import consumed_row_fn, consumed_row_inputs

        graph = self._run_graph(consumed_row_fn, consumed_row_inputs())
        while_op = next(op for op in graph.operations if isinstance(op, ir.WhileLoop))
        res = try_prove_for_each_tile(while_op)
        self.assertTrue(res.accepted)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(
                while_op, _stacking_carry_indices(while_op, loop_var)
            )
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=res.trip_count
            )
            _consume_tile_dim_markers(group_ops, graph.operations)
            _stamp_direct_loop_info(group_ops, loop_var, res.trip_count, group_idx=0)

            # The real inlined flat-table read carries the 32*u0 per-trip advance.
            consumers = []
            for op in group_ops:
                reads = [
                    dep
                    for dep in op.get_read_writes().reads
                    if isinstance(dep, MemoryDep)
                ]
                for read_idx, dep in enumerate(reads):
                    if dep.index.coeff(loop_var) == 32:
                        consumers.append((op, read_advance(op, dep)))

        self.assertTrue(consumers, "no read carries the 32*u0 per-trip advance")
        for op, advance in consumers:
            info = loop_member_view(op)
            self.assertIsNotNone(info, "the consumer was not stamped")
            loop_tiled = [pos for level in info.loop_tiled_dims for pos in level]
            self.assertNotIn(
                0,
                loop_tiled,
                "the consumed marker's entries axis must not be stamped loop_tiled",
            )
            self.assertEqual(
                advance,
                (sympy.Integer(32),),
                "the read's own per-trip advance must be exactly 32",
            )

    def test_consumed_read_does_not_hide_a_retained_read(self):
        """A consumed mapped read must not hide a SECOND retained mapped read on the
        same op.

        Minimal IR (this class's established mock-IR convention): one op reads two
        markers -- X consumed (its marker axis was sliced to a constant, so the
        production lowering omits it from marker_map) and Y retained. marker_map
        therefore holds only Y, and lookup_marker_dim must resolve Y (position 1),
        not X's coincidental position. This pins the lookup contract; it is not
        required to fail on pristine main.
        """
        import sympy

        import torch_spyre._inductor.pass_utils as pass_utils_mod
        from torch._inductor.dependencies import MemoryDep
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _MARKER_MAPS,
            clear_marker_maps,
            lookup_marker_dim,
        )

        u0 = sympy.Symbol("u0")
        v0 = sympy.Symbol("v0")
        w0 = sympy.Symbol("w0")

        # X: consumed-first read; coefficient coincidence 3*u0 on v0's axis.
        x_dep = MemoryDep(
            name="x_buf",
            index=v0 + 3 * u0,
            var_names=(v0,),
            size=(sympy.Integer(3),),
        )
        # Y: retained read; advances on w0's own axis.
        y_dep = MemoryDep(
            name="y_buf",
            index=w0 + u0,
            var_names=(w0,),
            size=(sympy.Integer(1),),
        )
        out_dep = MemoryDep(
            name="out_buf",
            index=sympy.Symbol("d0"),
            var_names=(sympy.Symbol("d0"),),
            size=(sympy.Integer(1),),
        )

        op = mock.Mock(spec=["get_read_writes", "get_name", "data"])
        op.get_name.return_value = "mixed_op"
        op.data = mock.Mock(spec=[])  # not a Reduction
        rw = mock.Mock()
        rw.reads = [x_dep, y_dep]
        rw.writes = {out_dep}
        op.get_read_writes.return_value = rw

        operations = ["sentinel_operations_list"]
        clear_marker_maps()
        self.addCleanup(clear_marker_maps)
        # Production omits the consumed X read from marker_map; only Y is present.
        _MARKER_MAPS[id(operations)] = {("mixed_op", y_dep): 0}

        graph = mock.Mock(spec=["operations"])
        graph.operations = operations

        with mock.patch.object(pass_utils_mod, "op_out_coords", return_value=[v0, w0]):
            with V.set_graph_handler(graph):
                result = lookup_marker_dim(op, u0)

        self.assertEqual(
            result,
            (1, False),
            "expected lookup_marker_dim to skip the consumed X read and "
            "resolve the retained Y read (position 1); got the consumed X "
            "position or None instead",
        )


class TestStampDirectLoopInfo(unittest.TestCase):
    """_stamp_direct_loop_info builds loop_group_id/loop_count directly."""

    def _run_graph(self, fn, args):
        """Lower fn(*args) through a fresh GraphLowering and return it.

        Same pattern as TestSpliceWhileLoops._run_graph/TestConsumeTileDim
        Markers._run_graph: a standalone GraphLowering.run() call stops
        short of codegen(), so splice_while_loops (a pre-scheduling pass
        that only fires from _update_scheduler during codegen()) never
        runs -- leaving the WhileLoop op intact in graph.operations for
        this test to splice and stamp itself.
        """
        from torch._inductor.graph import GraphLowering

        from for_each_tile_fixtures import capture_post_grad_while_loop

        _out, gm = capture_post_grad_while_loop(fn, args)

        fake_mode = None
        for node in gm.graph.nodes:
            val = node.meta.get("val") if hasattr(node, "meta") else None
            candidate = getattr(val, "fake_mode", None)
            if candidate is not None:
                fake_mode = candidate
                break
        assert fake_mode is not None, "could not recover a fake_mode from gm node.meta"

        # Lowered on the captured graph's OWN placeholders, not on `args`:
        # dynamo/AOT order the post-grad graph's placeholders by nothing the
        # caller controls, so feeding `args` positionally can bind inputs to
        # the wrong placeholders (see TestConsumeTileDimMarkers._run_graph's
        # docstring for a fixture where this actually happens).
        placeholders = [
            node.meta["val"] for node in gm.graph.nodes if node.op == "placeholder"
        ]
        graph = GraphLowering(
            gm, example_inputs=placeholders, shape_env=fake_mode.shape_env
        )
        with V.set_graph_handler(graph), V.set_fake_mode(fake_mode):
            graph.run(*placeholders)
        return graph

    def test_single_level_stamps_group_id_and_count(self):
        from torch._inductor import ir

        from for_each_tile_fixtures import matmul_inputs, split_k_fn
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _stamp_direct_loop_info,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_k_fn, (X, Y))

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted, result.reason)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(while_op)
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )

            _stamp_direct_loop_info(group_ops, loop_var, result.trip_count, group_idx=0)

        stamped = [op for op in group_ops if loop_member_view(op)]
        self.assertTrue(stamped, "no op received a loop_member stamp")
        for op in stamped:
            info = loop_member_view(op)
            self.assertEqual(info.loop_group_id, (0,))
            self.assertEqual(info.loop_count, [result.trip_count])

    def test_marker_resolved_dim_appears_in_loop_tiled_dims(self):
        """A marker-resolved tile read surfaces in loop_tiled_dims.

        Deviates from the brief's literal snippet in fixture choice:
        split_m_fn's own tile-marker consumer is `x_tile @ y_whole`, a
        matmul that lowers to an aten-fallback ExternKernelOut on this
        CPU-fixture path -- a StarDep-shaped consumer (see
        split_m_elementwise_fn's own docstring in for_each_tile_fixtures.py)
        that lookup_marker_dim deliberately returns None for (no
        index/ranges to resolve a position from). Verified empirically:
        with split_m_fn, no op in group_ops ever gets a non-empty
        loop_tiled_dims, so the assertion below would fail even against a
        correct implementation. split_m_elementwise_fn's intervening
        `x_tile * 2.0` lowers to a genuine Pointwise ComputedBuffer, whose
        MemoryDep read of the marker IS what _consume_tile_dim_markers'
        ComputedBuffer branch (_inline_marker_into_consumer) fuses in and
        maps -- giving lookup_marker_dim a real MemoryDep to resolve.
        """
        from torch._inductor import ir

        from for_each_tile_fixtures import split_m_elementwise_fn
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _consume_tile_dim_markers,
            _stamp_direct_loop_info,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        X = torch.randn(128, 12)
        Y = torch.randn(12, 6)
        graph = self._run_graph(split_m_elementwise_fn, (X, Y))

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted, result.reason)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(while_op)
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )
            _consume_tile_dim_markers(group_ops, graph.operations)

            _stamp_direct_loop_info(group_ops, loop_var, result.trip_count, group_idx=0)

        tiled_ops = [
            op
            for op in group_ops
            if loop_member_view(op) and loop_member_view(op).loop_tiled_dims[-1]
        ]
        self.assertTrue(
            tiled_ops,
            "no op in split_m_elementwise_fn's body has a marker-resolved tiled dim",
        )

    def test_the_stamp_holds_the_loops_own_facts_and_an_advancing_read_has_its_step(
        self,
    ):
        """The stamp is the loop's own facts; an advance is read off the index.

        Deviates from the brief's literal snippet in two ways, both
        verified empirically against the real fixture/API before writing
        this test (see task-4-report.md):

        1. Fixture: split_m_fn's own tile-marker consumer (`x_tile @
           y_whole`) is a StarDep-shaped ExternKernelOut consumer -- same
           reason test_marker_resolved_dim_appears_in_loop_tiled_dims
           (Task 3) switched to split_m_elementwise_fn. Reused here rather
           than reintroducing split_m_fn's dead end.
        2. Read-dep filter: the brief's snippet filters reads/writes with
           `hasattr(d, "index")`, but StarDep.index is a property that
           raises NotImplementedError (not AttributeError) when accessed
           -- hasattr() only swallows AttributeError in Python 3, so that
           filter crashes on any op with a StarDep read/write (confirmed
           via a throwaway probe against this exact fixture, e.g. the
           ExternKernelOut matmul op and every AssertScalar/DynamicScalar
           op in the spliced group). isinstance(dep, MemoryDep) is the
           correct filter and is what the real implementation uses too.
        """
        from torch._inductor import ir
        from torch._inductor.dependencies import MemoryDep

        from for_each_tile_fixtures import split_m_elementwise_fn
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            _body_loop_var,
            _consume_tile_dim_markers,
            _stamp_direct_loop_info,
            try_prove_for_each_tile,
        )
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            carry_bindings_for,
            splice_while_loop,
        )

        X = torch.randn(128, 12)
        Y = torch.randn(12, 6)
        graph = self._run_graph(split_m_elementwise_fn, (X, Y))

        while_ops = [op for op in graph.operations if isinstance(op, ir.WhileLoop)]
        self.assertEqual(len(while_ops), 1)
        while_op = while_ops[0]

        result = try_prove_for_each_tile(while_op)
        self.assertTrue(result.accepted, result.reason)
        loop_var = _body_loop_var(while_op)
        self.assertIsNotNone(loop_var)

        with V.set_graph_handler(graph):
            carries = carry_bindings_for(while_op)
            group_ops = splice_while_loop(
                graph, while_op, carries, trip_count=result.trip_count
            )
            _consume_tile_dim_markers(group_ops, graph.operations)

            _stamp_direct_loop_info(group_ops, loop_var, result.trip_count, group_idx=0)

            # op.get_read_writes() needs the live GraphLowering (V.graph)
            # context, same as the stamping call above.
            saw_advancing_read = False
            for op in group_ops:
                info = loop_member_view(op)
                if not info:
                    continue
                self.assertEqual(info.loop_group_id, (0,))
                self.assertEqual(list(info.loop_count), [result.trip_count])
                self.assertFalse(hasattr(info, "tiled_dims_per_read"))
                rw = op.get_read_writes()
                for dep in (d for d in rw.reads if isinstance(d, MemoryDep)):
                    (step,) = read_advance(op, dep)
                    self.assertEqual(step, dep.index.coeff(loop_var))
                    saw_advancing_read = saw_advancing_read or step != 0
                writes = [dep for dep in rw.writes if isinstance(dep, MemoryDep)]
                if writes:
                    self.assertEqual(
                        output_advance(op), (writes[0].index.coeff(loop_var),)
                    )

        self.assertTrue(
            saw_advancing_read,
            "no op in split_m_elementwise_fn's body has a loop_var-advancing "
            "read -- test would pass vacuously",
        )


class TestHoistedInputCloneOnRealGraph(unittest.TestCase):
    """An LX input clone read inside a counted loop is placed before the loop.

    Real captured ``split_m_fn`` graph (``Y`` invariant, ``X`` sliced), lowered
    through ``GraphLowering`` and spliced by the production
    ``splice_while_loops``; the real ``GraphEditor`` inserts the clone and real
    scheduler nodes are grouped by the real counted-loop regrouping.  No Spyre
    tensor is allocated and no kernel runs.
    """

    _run_graph = TestSpliceWhileLoops._run_graph

    def _spliced_graph(self, *, as_push_sees_it=False):
        """The spliced graph, flattened by ``expand``; or, with
        ``as_push_sees_it``, kept nested and shown as the flat ``OpsView``
        a pre-scheduling pass (the allocator's push among them) works on."""
        from torch_spyre._inductor.wsr.for_each_tile_lowering import (
            splice_while_loops,
        )

        (X, Y), _ref = matmul_inputs()
        graph = self._run_graph(split_m_fn, (X, Y))
        with V.set_graph_handler(graph):
            splice_while_loops(graph)
            if as_push_sees_it:
                graph.operations = OpsView(graph.operations)
            else:
                expand(graph)
        return graph

    @staticmethod
    def _tile_input(graph, name):
        """Give a CPU-captured input the Spyre layout the real push requires."""
        from torch._inductor.ir import FlexibleLayout
        from torch_spyre._C import SpyreTensorLayout
        from torch_spyre._inductor.ir import FixedTiledLayout

        box = graph.get_buffer(name)  # TensorBox(StorageBox(InputBuffer))
        inner = box.data.data
        size = [int(s) for s in inner.get_layout().size]
        dtype = torch.float16
        stride = [int(s) for s in FlexibleLayout.contiguous_strides(size)]
        stick_dim = len(size) - 1
        dim_order = [i for i in range(len(size)) if i != stick_dim] + [stick_dim]
        object.__setattr__(
            inner,
            "layout",
            FixedTiledLayout(
                torch.device("spyre:0"),
                dtype,
                size,
                stride,
                SpyreTensorLayout(size, stride, dtype, dim_order),
            ),
        )
        return box

    def test_invariant_input_clone_runs_once_before_the_loop(self):
        from types import SimpleNamespace

        from torch._inductor.scheduler import Scheduler
        from torch_spyre._inductor.pass_utils import PerCoreView, op_read_writes
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
        from torch_spyre._inductor.scratchpad.utils import (
            get_buffer_users,
            loop_entry,
        )

        # The program sees a loop only in its node: an expanded graph's ops
        # keep their chain but no node holds them.
        graph = self._spliced_graph(as_push_sees_it=True)
        with V.set_graph_handler(graph):
            users = get_buffer_users(graph)
            in_loop_inputs = [
                name
                for name in graph.graph_input_names
                if users.get(name) and counted_loop_path(users[name][0])
            ]
            self.assertTrue(in_loop_inputs, "fixture must read an input in its loop")
            name = in_loop_inputs[0]
            program = LoopProgram(graph)
            entry = loop_entry(program, users[name][0])
            # With no solved child at the input's address the gate returns the
            # loop entry.  Had the solve merged the input's last reader into its
            # slot, the gate declines exactly when that reader runs in a loop
            # (it would overwrite the clone on trip 1).  No solve runs here, so
            # both answers are asked; the placement below is checked at the
            # loop entry either way.
            last = users[name][-1]
            self.assertIs(
                allocator_module._hoisted_input_clone_entry(
                    graph, name, users[name], program=program, handoff_child=None
                ),
                entry,
            )
            self.assertIs(
                allocator_module._hoisted_input_clone_entry(
                    graph,
                    name,
                    users[name],
                    program=program,
                    handoff_child=last.get_name(),
                ),
                None if program.outermost(last) is not None else entry,
            )
            box = self._tile_input(graph, name)
            user_names = {u.get_name() for u in users[name]}
            reads_before = sorted(
                str(d.index)
                for op in users[name]
                for d in op_read_writes(op).reads
                if d.name == name
            )
            clone = GraphEditor(graph).push_allocation_with_clone(
                box,
                users[name],
                input=True,
                lx_view=PerCoreView((), (), num_cores=1),
                lower_before=entry,
            )
            allocator_module._clear_loop_membership_metadata(clone)

            # Lowered order: immediately before the loop entry, outside it.
            self.assertIs(graph.operations[graph.operations.index(entry) - 1], clone)
            self.assertEqual(counted_loop_path(clone), ())
            # Outside every loop, not at the head of the body (where it would run
            # every trip and still sit right before the entry).
            self.assertIsNone(LoopProgram(graph).outermost(clone))
            # The clone reads only the input.
            self.assertEqual({d.name for d in op_read_writes(clone).reads}, {name})
            # Consumers read the clone with exactly the indices they used for
            # the input (a tile-advancing read keeps advancing; only the name
            # changed), and nothing reads the input directly any more.
            clone_name = clone.get_name()
            consumers = [op for op in graph.operations if op.get_name() in user_names]
            reads_after = sorted(
                str(d.index)
                for op in consumers
                for d in op_read_writes(op).reads
                if d.name == clone_name
            )
            self.assertEqual(reads_after, reads_before)
            self.assertFalse(
                any(
                    d.name == name for op in consumers for d in op_read_writes(op).reads
                )
            )

            stub = SimpleNamespace(
                available_buffer_names=set(),
                name_to_fused_node={},
                removed_ops=set(),
                get_backend=lambda device: SimpleNamespace(
                    group_fn=lambda sizes: tuple(sizes)
                ),
            )
            snodes = [
                Scheduler.create_scheduler_node(stub, op) for op in graph.operations
            ]
            for order, snode in enumerate(snodes):
                snode.min_order = order
                snode.max_order = order

        clone_node = next(n for n in snodes if getattr(n, "node", None) is clone)
        self.assertEqual(counted_loop_path(clone), ())
        members = [n for n in snodes if counted_loop_path(n.node)]
        self.assertTrue(members)
        # In lowered order the clone is before every loop member, so a node
        # wrapping the loop's members starts after it and leaves it outside.
        clone_index = next(i for i, n in enumerate(snodes) if n is clone_node)
        self.assertLess(clone_index, min(snodes.index(n) for n in members))
        # Some loop member depends on the clone, so the scheduler cannot sink it.
        readers = [
            n
            for n in members
            if any(dep.name == clone_name for dep in n.unmet_dependencies)
        ]
        self.assertTrue(readers)

    def test_split_input_clone_has_representable_scheduler_transport(self):
        import sympy

        from torch._inductor.dependencies import MemoryDep
        from torch_spyre._inductor.pass_utils import (
            PerCoreView,
            apply_splits_from_index_coeff,
            finalize_work_division_for_scheduler,
            iteration_space_from_op,
            op_read_writes,
            select_work_division_transport_indexes,
        )
        from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
        from torch_spyre._inductor.scratchpad.utils import (
            get_buffer_users,
        )

        graph = self._spliced_graph()
        with V.set_graph_handler(graph):
            users = get_buffer_users(graph)
            name = next(
                name
                for name in graph.graph_input_names
                if users.get(name) and counted_loop_path(users[name][0])
            )
            box = self._tile_input(graph, name)
            core_id = sympy.Symbol("core_id")
            clone = GraphEditor(graph).push_allocation_with_clone(
                box,
                users[name],
                input=True,
                lx_view=PerCoreView(
                    ((1, 2),), ((1, sympy.Mod(core_id, 2)),), num_cores=2
                ),
            )
            expected_splits = dict(clone.iteration_space_ownership.work_slices)
            self.assertEqual(clone.iteration_space_ownership.physical_core_count, 2)
            self.assertEqual(sorted(expected_splits.values()), [1, 2])
            clone_space = iteration_space_from_op(clone)
            clone_writes = [
                dep
                for dep in op_read_writes(clone).writes
                if isinstance(dep, MemoryDep)
            ]
            self.assertEqual(len(clone_writes), 1)

            finalize_work_division_for_scheduler(graph)
            write_index, read_index = select_work_division_transport_indexes(
                clone, op_read_writes(clone), clone_space
            )
            decoded = apply_splits_from_index_coeff(
                clone.op_it_space_splits, write_index, read_index, clone_space
            )
            self.assertEqual(decoded, expected_splits)


class TestRepointRefsToBuffer(unittest.TestCase):
    """An outside consumer of a spliced loop output is repointed at the carry."""

    def test_in_place_collective_mutation_follows_its_operand(self):
        """create_inplace records the mutation on MutationOutputs and
        alias_names, which an .inputs rewrite alone never reaches: left alone
        they name the removed loop output and the scheduler fails on it."""
        import types

        from torch._inductor import ir

        from torch_spyre._inductor.ir import AllReduceKernel
        from torch_spyre._inductor.wsr.while_loop_bridge import (
            _repoint_refs_to_buffer,
        )

        def buffer(name):
            buf = mock.MagicMock(spec=ir.ComputedBuffer)
            buf.get_name.return_value = name
            return buf

        all_reduce = AllReduceKernel.__new__(AllReduceKernel)
        all_reduce.inputs = [ir.TensorBox(ir.StorageBox(buffer("loop_out")))]
        all_reduce.mutation_outputs = [
            types.SimpleNamespace(mutation_names=["loop_out"])
        ]
        all_reduce.alias_names = ["loop_out"]
        graph = types.SimpleNamespace(
            graph_outputs=[], operations=[all_reduce], mutated_buffers=set()
        )

        _repoint_refs_to_buffer(graph, "loop_out", buffer("carry"))

        self.assertEqual(all_reduce.inputs[0].get_name(), "carry")
        self.assertEqual(all_reduce.mutation_outputs[0].mutation_names, ["carry"])
        self.assertEqual(all_reduce.alias_names, ["carry"])
        self.assertIn("carry", graph.mutated_buffers)


class TestRecoverSpyreHints(unittest.TestCase):
    """collect_spyre_hints/recover_spyre_hints: flat-snapshot alignment across
    post-grad insertions, and scan<->while_loop_body hint recovery through
    decompose_scan_to_while_loop's retrace.
    """

    @staticmethod
    def _hinted_names(gm: torch.fx.GraphModule) -> list[str]:
        return [
            n.name
            for n in gm.graph.nodes
            if any(k.startswith("_hint_") for k in n.meta.get("custom") or {})
        ]

    def test_inserted_node_does_not_take_a_later_scopes_hint(self):
        """An op inserted after the snapshot whose target recurs further down
        must not take that later scope's hint, nor shift the nodes after it
        onto it.

        A reduced gpt-oss block graph: mm_to_bmm_pass inserts unsqueeze/expand
        into RoPE after the snapshot, and the in-graph MoE's hinted scope further
        down holds the same targets. On the target-only scan the inserted pair
        consumes the scope's unsqueeze/expand entries, so the unhinted KV-store
        reshape in between (kv_view) matches the scope's reshape and takes its
        work_div={"T": 32}, the "size=8 is not evenly divisible by split=32"
        failure, while the scope's own unsqueeze/expand lose theirs. Asserting
        the exact hinted names covers both.
        """
        import torch_spyre  # noqa: F401  registers the spyre ops
        from torch_spyre._inductor.propagate_hints import (
            collect_spyre_hints,
            recover_spyre_hints,
        )

        aten = torch.ops.aten
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        rope = graph.call_function(aten.clone.default, (x,))
        rotated = graph.call_function(aten.mul.Tensor, (rope, x))
        kv_view = graph.call_function(aten.reshape.default, (rotated, [-1]))
        moe = [graph.call_function(aten.unsqueeze.default, (kv_view, 0))]
        moe.append(graph.call_function(aten.expand.default, (moe[-1], [2, -1])))
        moe.append(graph.call_function(aten.reshape.default, (moe[-1], [-1])))
        graph.output(moe[-1])
        for node in moe:
            node.meta["custom"] = {"_hint_0": {"work_div": {"T": 32}}}
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)

        collect_spyre_hints(gm.graph)
        with gm.graph.inserting_before(rotated):
            unsqueezed = gm.graph.call_function(aten.unsqueeze.default, (rope, 0))
            gm.graph.call_function(aten.expand.default, (unsqueezed, [2, -1]))
        recover_spyre_hints(gm.graph)

        self.assertEqual(self._hinted_names(gm), [n.name for n in moe])

    def test_post_snapshot_copy_of_a_hinted_node_keeps_its_hint(self):
        """A copy made after the snapshot next to its hinted original (#2592's
        add(mm, mm_default)) still inherits the hint now that the next surviving
        node bounds the target scan.
        """
        import torch_spyre  # noqa: F401  registers the spyre ops
        from torch_spyre._inductor.propagate_hints import (
            collect_spyre_hints,
            recover_spyre_hints,
        )

        aten = torch.ops.aten
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        w = graph.placeholder("w")
        mm = graph.call_function(aten.mm.default, (x, w))
        add = graph.call_function(aten.add.Tensor, (mm, mm))
        graph.output(add)
        mm.meta["custom"] = {"_hint_0": {"work_div": {"M": 2}}}
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)

        collect_spyre_hints(gm.graph)
        with gm.graph.inserting_after(mm):
            copy = gm.graph.call_function(aten.mm.default, (x, w))
        add.update_arg(1, copy)
        recover_spyre_hints(gm.graph)

        self.assertEqual(self._hinted_names(gm), [mm.name, copy.name])

    def test_one_unhinted_scan_does_not_block_the_other(self):
        """Two sibling for_each_tile scans (paged_gather_kv_fn's K/V-page
        gather + Q@K^T, P@V shape, matching spyre-inference's real
        page_attn_head_major_prefill_kernel block_body); only the second
        carries a spyre_hint.

        Pins cyang49's PR #5057 review blocker: collect_spyre_hints used to
        skip snapshotting a scan with no hint, which desynced the positional
        pairing recover_spyre_hints relies on against `body_nodes` (always
        one entry per scan) -- so the one unhinted sibling scan here used to
        make recovery skip the *other*, hinted scan's body too, not just its
        own. collect_spyre_hints must snapshot every scan unconditionally for
        this pairing to hold.
        """
        import torch_spyre  # noqa: F401  registers the "spyre" device
        from torch_spyre.constants import DEVICE_NAME

        from for_each_tile_fixtures import (
            paged_gather_kv_inputs,
            paged_gather_kv_one_hinted_fn,
        )

        k_pages, v_pages, table, q = paged_gather_kv_inputs()
        k_pages = k_pages.to(DEVICE_NAME)
        v_pages = v_pages.to(DEVICE_NAME)
        table = table.to(DEVICE_NAME)
        q = q.to(DEVICE_NAME)

        _out, gm = capture_post_grad_while_loop(
            paged_gather_kv_one_hinted_fn, (k_pages, v_pages, table, q)
        )

        body_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "get_attr" and "while_loop_body_graph" in n.target
        ]
        self.assertEqual(len(body_nodes), 2, "expected one body per scan site")

        # body_nodes is in graph.nodes ENCOUNTER order, which is what positional
        # pairing promises -- not the numeric name suffix (verified: the first-
        # encountered body here is actually named "..._0_1", the second
        # "..._0_0", scrambled relative to call order). The fixture's first
        # for_each_tile call (plain_body) is unhinted, its second (hinted_body)
        # carries the hint, so the FIRST body in this list must be the unhinted
        # one and the SECOND must be the hinted one -- asserted in that order,
        # not sorted, so a hint landing on the wrong body would fail this test
        # instead of passing by coincidence (cyang49's review suggestion).
        unhinted_body, hinted_body_node = body_nodes

        def hinted_nodes_of(body_node):
            sub_gm = getattr(gm, body_node.target)
            return [
                n
                for n in sub_gm.graph.nodes
                if n.op == "call_function" and n.meta.get("custom")
            ]

        self.assertEqual(
            hinted_nodes_of(unhinted_body),
            [],
            f"{unhinted_body.target} is the unhinted sibling scan's body and "
            "must recover no hints",
        )

        hinted_nodes = hinted_nodes_of(hinted_body_node)
        self.assertEqual(
            len(hinted_nodes),
            3 + 4,
            f"{hinted_body_node.target} is the hinted scan's body: expected "
            "the gather+squeeze pair x2, the transpose+mm pair, and the final "
            "mm to all recover their hint",
        )
        # Verify actual hint CONTENT, not just a count: hinted_body_fn's three
        # spyre_hint(...) blocks each get their own hint id (_hint_0/1/2), and
        # the gather/squeeze pair's work_div must specifically be {"Lq": 4} --
        # a hint recovered from the wrong snapshot entry could still produce
        # the right count with the wrong content.
        gather_squeeze = [
            n for n in hinted_nodes if n.target in (torch.ops.aten.index.Tensor,)
        ]
        self.assertTrue(gather_squeeze, "expected at least one recovered gather")
        for n in gather_squeeze:
            self.assertEqual(
                n.meta["custom"].get("_hint_0", {}).get("work_div"),
                {"Lq": 4},
                f"{n.target} recovered the wrong hint content",
            )

    def test_nested_scan_hint_recovers(self):
        """A spyre_hint inside a nested for_each_tile's INNER body survives to
        the final compiled graph.

        The inner for_each_tile is compiled as its own unit and embedded as FX
        in the outer combine-fn; its collect_spyre_hints ran but its
        recover_spyre_hints never did (only the outermost compile reaches the
        scheduler where recovery lives), so the outer compile's collect first
        recovers those orphaned snapshots -- before its own
        decompose_scan_to_while_loop retrace, which then copies the recovered
        custom meta into the active replacement bodies.

        Counts hints ONLY inside active replacement bodies (while_loop bodies
        whose call carries the _SCAN_SNAPSHOT_SEQ_KEY stamp, recursively): the
        pre-decomposition combine subgraphs stay behind as dead-but-not-DCE'd
        modules that still carry _hint_* metadata (their own originals, plus
        the dead-side copies the orphan recovery writes), so a graph-wide
        get_attr walk could satisfy the count without the live bodies
        recovering anything. That is not hypothetical -- it is exactly how
        this test passed before the orphan recovery existed (cyang49's PR
        #5057 review inference, confirmed empirically: the graph-wide walk
        found both hinted nodes in the dead inner combine module while the
        active bodies held zero).
        """
        import torch_spyre  # noqa: F401  registers the "spyre" device
        from torch_spyre.constants import DEVICE_NAME
        from torch_spyre._inductor.propagate_hints import _SCAN_SNAPSHOT_SEQ_KEY

        from for_each_tile_fixtures import M, K, N, nested_split_m_then_k_hinted_fn

        X = torch.randn(M, K, dtype=torch.float16, device=DEVICE_NAME)
        Y = torch.randn(K, N, dtype=torch.float16, device=DEVICE_NAME)

        _out, gm = capture_post_grad_while_loop(nested_split_m_then_k_hinted_fn, (X, Y))

        def find_hinted_nodes(graph_module):
            # Walk only ACTIVE replacement bodies: a while_loop call carrying
            # the stamp is scan-derived (the stamp rides replace_by_example's
            # meta["custom"] transfer), so its body is live; recursion goes
            # through stamped bodies only, never through the dead combine
            # modules a graph-wide get_attr walk would also reach.
            #
            # The stamped-body target set must be complete BEFORE the
            # recursion pass: a while_loop's body_fn get_attr precedes its
            # call in FX node order, so building the set and recursing in one
            # pass would skip every stamped body.
            stamped_body_targets = {
                node.args[1].target
                for node in graph_module.graph.nodes
                if node.op == "call_function"
                and node.target is torch.ops.higher_order.while_loop
                and isinstance(node.meta.get("custom"), dict)
                and _SCAN_SNAPSHOT_SEQ_KEY in node.meta["custom"]
                and len(node.args) > 1
                and isinstance(node.args[1], torch.fx.Node)
                and node.args[1].op == "get_attr"
            }
            found = []
            for node in graph_module.graph.nodes:
                # Only _hint_* keys are recovered spyre hints: replacement
                # nodes also carry the _SCAN_SNAPSHOT_SEQ_KEY stamp in their
                # custom dict, so "custom is non-empty" alone would count
                # those too.
                if node.op == "call_function" and any(
                    k.startswith("_hint_") for k in node.meta.get("custom") or {}
                ):
                    found.append(node)
                if node.op == "get_attr" and node.target in stamped_body_targets:
                    body = getattr(graph_module, node.target, None)
                    if isinstance(body, torch.fx.GraphModule):
                        found.extend(find_hinted_nodes(body))
            return found

        hinted_nodes = find_hinted_nodes(gm)
        self.assertEqual(
            len(hinted_nodes),
            2,
            "expected the inner for_each_tile's acc + x @ y to recover its "
            "hint on both aten.mm.default and aten.add.Tensor inside the "
            "active replacement bodies",
        )
        for n in hinted_nodes:
            self.assertEqual(
                n.meta["custom"].get("_hint_0", {}).get("work_div"),
                {"K": 2},
                f"{n.target} recovered the wrong hint content",
            )

    def test_non_scan_hop_subgraph_is_not_collected(self):
        """A torch.cond branch alongside a scan must not be snapshotted as if it
        were a scan combine-fn.

        Pins cyang49's PR #5057 review blocker: the old _is_hop_subgraph_getattr
        matched "any get_attr whose target is a GraphModule", not specifically a
        scan's combine_fn -- so a torch.cond branch (or any other HOP subgraph)
        still present in the graph at collection time would inflate
        collect_spyre_hints's snapshot count past what
        _recover_hop_subgraph_hints's while_loop_body_graph-only count could ever
        match, abandoning recovery for every scan in the graph, not just the
        unrelated cond. Exercised directly against a hand-built FX graph (no
        compile needed) since there is no existing fixture combining
        for_each_tile with a torch.cond left in the graph at collection time.
        """
        from torch_spyre._inductor.propagate_hints import _scan_combine_subgraphs

        root = torch.nn.Module()

        scan_sub_gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        sg = scan_sub_gm.graph
        carry = sg.placeholder("carry")
        x = sg.placeholder("x")
        add = sg.call_function(torch.ops.aten.add.Tensor, (carry, x))
        sg.output((add, None))
        scan_sub_gm.recompile()

        cond_sub_gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        cg = cond_sub_gm.graph
        p = cg.placeholder("x")
        neg = cg.call_function(torch.ops.aten.neg.default, (p,))
        cg.output(neg)
        cond_sub_gm.recompile()

        root.scan_combine_graph_0 = scan_sub_gm
        root.cond_true_graph_0 = cond_sub_gm

        graph = torch.fx.Graph()
        init = graph.placeholder("init")
        xs = graph.placeholder("xs")
        pred = graph.placeholder("pred")
        scan_combine_attr = graph.get_attr("scan_combine_graph_0")
        graph.call_function(
            torch.ops.higher_order.scan,
            (scan_combine_attr, [init], [xs], []),
        )
        cond_true_attr = graph.get_attr("cond_true_graph_0")
        cond_false_attr = graph.get_attr("cond_true_graph_0")
        graph.call_function(
            torch.ops.higher_order.cond,
            (pred, cond_true_attr, cond_false_attr, [init]),
        )
        graph.output(())

        gm = torch.fx.GraphModule(root, graph)

        found = _scan_combine_subgraphs(gm.graph)
        self.assertEqual(
            found,
            [scan_sub_gm],
            "expected only the scan's combine_fn, not the cond branch sharing "
            "the graph",
        )

    def test_unrelated_while_loop_body_name_does_not_block_recovery(self):
        """A GraphModule attribute named like a while_loop body, but with no
        actual while_loop HOP call pointing at it, must not be counted as a
        recovery target.

        Pins cyang49's PR #5057 review blocker: the old discovery walked every
        get_attr node whose *target name* contained "while_loop_body_graph" --
        upstream PyTorch's generic naming for any while_loop body, scan-decomposed
        or not. A get_attr with that name but no corresponding while_loop call (or
        a plain, independently-authored torch.while_loop coexisting with a scan's)
        would inflate body_nodes past subgraph_snapshots and abandon recovery for
        every real scan site, not just the unrelated one. Discovery must instead
        match on the while_loop HOP call's own body_fn arg, the same way
        _scan_combine_subgraphs matches scan calls instead of a name substring.

        The while_loop call carries the _SCAN_SNAPSHOT_SEQ_KEY stamp a real
        scan-derived replacement gets from decompose_scan_to_while_loop's
        meta["custom"] transfer -- without it, recovery (which pairs on that
        stamp) would correctly ignore this loop as not scan-derived.
        """
        from torch_spyre._inductor.propagate_hints import (
            _SCAN_SNAPSHOT_SEQ_KEY,
            _recover_hop_subgraph_hints,
        )

        root = torch.nn.Module()

        # The scan's combine-fn body, with one hinted node to recover.
        body_gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        bg = body_gm.graph
        carry = bg.placeholder("carry")
        x = bg.placeholder("x")
        add = bg.call_function(torch.ops.aten.add.Tensor, (carry, x))
        bg.output((add, None))
        body_gm.recompile()
        root.while_loop_body_graph_0 = body_gm

        # An unrelated GraphModule attribute that merely shares the name
        # fragment "while_loop_body_graph" -- no while_loop HOP call anywhere
        # in the root graph points at it.
        decoy_gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        dg = decoy_gm.graph
        p = dg.placeholder("x")
        neg = dg.call_function(torch.ops.aten.neg.default, (p,))
        dg.output(neg)
        decoy_gm.recompile()
        root.unrelated_while_loop_body_graph_decoy = decoy_gm

        # A trivial cond_fn for the real while_loop call.
        cond_gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        cg = cond_gm.graph
        cp = cg.placeholder("carry")
        cg.placeholder("x")
        lt = cg.call_function(torch.ops.aten.lt.Scalar, (cp, 4))
        cg.output(lt)
        cond_gm.recompile()
        root.while_loop_cond_graph_0 = cond_gm

        graph = torch.fx.Graph()
        init = graph.placeholder("init")
        xs = graph.placeholder("xs")
        cond_attr = graph.get_attr("while_loop_cond_graph_0")
        body_attr = graph.get_attr("while_loop_body_graph_0")
        while_loop_call = graph.call_function(
            torch.ops.higher_order.while_loop,
            (cond_attr, body_attr, (init, xs)),
        )
        # The stamp collect_spyre_hints leaves on the scan node, which
        # decompose_scan_to_while_loop transfers onto this replacement.
        while_loop_call.meta.setdefault("custom", {})[_SCAN_SNAPSHOT_SEQ_KEY] = 0
        # The decoy is still reachable from the root graph (as any
        # not-yet-DCE'd subgraph would be) but nothing calls it.
        graph.get_attr("unrelated_while_loop_body_graph_decoy")
        graph.output(())

        gm = torch.fx.GraphModule(root, graph)

        snapshot = [(add.target, {"_hint_0": {"work_div": {"K": 2}}}, None)]
        _recover_hop_subgraph_hints(gm.graph, [snapshot])

        recovered = [n for n in body_gm.graph.nodes if n.meta.get("custom")]
        self.assertEqual(
            len(recovered),
            1,
            "expected the scan's real while_loop body to recover its hint "
            "despite the decoy attribute sharing its name fragment",
        )
        self.assertEqual(
            recovered[0].meta["custom"], {"_hint_0": {"work_div": {"K": 2}}}
        )

    def test_user_while_loop_does_not_block_scan_hint_recovery(self):
        """A plain, user-authored torch.while_loop coexisting with hinted
        scans must not consume -- or make recovery abandon -- any scan's
        hints.

        Pins the PR #5057 follow-up review finding: a user torch.while_loop
        traces to the same higher_order.while_loop(cond_fn, body_fn,
        carried) call with get_attr subgraphs that decompose_scan_to_
        while_loop builds when replacing a scan, so recovery that pairs by
        position (Nth while_loop in graph.nodes order <-> Nth scan
        snapshot) counts this extra loop's body too, sees more bodies than
        snapshots, and skips hint recovery for every scan in the graph.
        Recovery must instead pair through the spyre_scan_snapshot_seq stamp
        collect_spyre_hints leaves on each scan -- decompose_scan_to_
        while_loop transfers meta["custom"] (a torch.fx.proxy._COPY_META_
        FIELDS entry) from the matched scan node onto the replacement, so
        the stamp survives the retrace -- and ignore unstamped while_loops
        entirely, wherever they sit.

        Exercised directly against a hand-built FX graph (no compile): a
        user torch.while_loop cannot currently compile through the spyre
        backend at all (standalone it dies on unsupported lesserthan on
        IEEE_INT32; alongside a scan it crashes lx_context_switching on a
        buffer with empty origins), so no end-to-end fixture can produce
        this shape. The loops are built in the exact shape dynamo traces
        torch.while_loop to. The scan-derived loops are also placed in
        REVERSED stamp order (seq 1 before seq 0) with different hint
        contents per snapshot, so a pairing that fell back to encounter
        order among the stamped loops would cross-assign the snapshots and
        fail the content asserts below.
        """
        from torch_spyre._inductor.propagate_hints import (
            _SCAN_SNAPSHOT_SEQ_KEY,
            _recover_hop_subgraph_hints,
        )

        root = torch.nn.Module()

        def make_body_gm(name: str, op) -> torch.fx.GraphModule:
            gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
            g = gm.graph
            carry = g.placeholder("carry")
            x = g.placeholder("x")
            out = g.call_function(op, (carry, x))
            g.output((out, None))
            gm.recompile()
            setattr(root, name, gm)
            return gm

        add_body = make_body_gm("scan_body_add", torch.ops.aten.add.Tensor)
        sub_body = make_body_gm("scan_body_sub", torch.ops.aten.sub.Tensor)
        mul_body = make_body_gm("user_body_mul", torch.ops.aten.mul.Tensor)
        stray_bool_body = make_body_gm("stray_bool_body", torch.ops.aten.mul.Tensor)

        # One cond subgraph shared by all three loops; recovery only inspects
        # the body_fn arg's shape, and no cond ever executes here.
        cond_gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        cg = cond_gm.graph
        cp = cg.placeholder("carry")
        cg.placeholder("x")
        lt = cg.call_function(torch.ops.aten.lt.Scalar, (cp, 4))
        cg.output(lt)
        cond_gm.recompile()
        root.shared_cond_graph = cond_gm

        graph = torch.fx.Graph()
        init = graph.placeholder("init")
        xs = graph.placeholder("xs")
        cond_attr = graph.get_attr("shared_cond_graph")

        def add_loop(body_attr_name: str, stamp: int | None) -> None:
            body_attr = graph.get_attr(body_attr_name)
            call = graph.call_function(
                torch.ops.higher_order.while_loop,
                (cond_attr, body_attr, (init, xs)),
            )
            if stamp is not None:
                call.meta.setdefault("custom", {})[_SCAN_SNAPSHOT_SEQ_KEY] = stamp

        # Graph order: the user loop first, then the scan-derived loops in
        # reversed stamp order.
        add_loop("user_body_mul", None)
        add_loop("scan_body_sub", 1)
        add_loop("scan_body_add", 0)
        # A stray boolean stamp: bool is an int subclass and True == 1, so a
        # validation that only checks isinstance(seq, int) would let it
        # alias seq 1 past the coverage check (sorted([0, 1, True]) ==
        # [0, 1]); it must be ignored like an unstamped loop instead.
        add_loop("stray_bool_body", True)
        graph.output(())

        gm = torch.fx.GraphModule(root, graph)

        # subgraph_snapshots[i] pairs with the scan stamped seq i: seq 0 is
        # the add body, seq 1 the sub body.
        snapshot_add = [
            (torch.ops.aten.add.Tensor, {"_hint_0": {"work_div": {"K": 2}}}, None)
        ]
        snapshot_sub = [
            (torch.ops.aten.sub.Tensor, {"_hint_0": {"work_div": {"L": 3}}}, None)
        ]
        _recover_hop_subgraph_hints(gm.graph, [snapshot_add, snapshot_sub])

        def recovered_custom(body: torch.fx.GraphModule) -> list[dict]:
            return [
                n.meta["custom"]
                for n in body.graph.nodes
                if n.op == "call_function"
                and any(k.startswith("_hint_") for k in n.meta.get("custom") or {})
            ]

        self.assertEqual(
            recovered_custom(add_body),
            [{"_hint_0": {"work_div": {"K": 2}}}],
            "the seq-0 scan's body must recover its own hint",
        )
        self.assertEqual(
            recovered_custom(sub_body),
            [{"_hint_0": {"work_div": {"L": 3}}}],
            "the seq-1 scan's body must recover its own hint despite "
            "preceding the seq-0 loop in graph order",
        )
        self.assertEqual(
            recovered_custom(mul_body),
            [],
            "the user while_loop's body must not receive any scan hint",
        )
        self.assertEqual(
            recovered_custom(stray_bool_body),
            [],
            "a stray boolean stamp must be ignored, not aliased to seq 1",
        )


if __name__ == "__main__":
    unittest.main()
