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

"""Tests for padding: insert_bmm_padding at the IR level, and compiled ops on
padded device layouts.

The IR-level classes hook into CustomPreSchedulingPasses after
insert_bmm_padding runs and inspect the operations list directly, without
requiring end-to-end compilation to succeed. The remaining classes compile and
run on the device and compare against CPU.
"""

import dataclasses
import math
import unittest
from unittest.mock import MagicMock, patch
from typing import Any, Callable, Optional, TypeVarTuple, Unpack, override

import sympy
from sympy import FiniteSet, Interval, S, oo
import torch
import torch.fx as fx
from torch._inductor import config as t_inductor_config
from torch._inductor.exc import InductorError
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    FlexibleLayout,
    InputBuffer,
    InputsKernel,
    MutationLayoutSHOULDREMOVE,
    Operation,
    Reduction,
)
from torch._inductor.graph import GraphLowering
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V, ops
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)


from torch_spyre._C import (
    DataFormats,
    encode_constant,
    get_elem_in_stick,
    SpyreTensorLayout,
)
from torch_spyre._inductor import config as ts_inductor_config
from torch_spyre._inductor import nonstick_dim_order, padding, passes
from torch_spyre._inductor.codegen import superdsc
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.wsr.for_each_tile import for_each_tile
from torch_spyre._inductor.constants import BATCH_MATMUL_OP
from torch_spyre._inductor.ir import (
    FixedTiledLayout,
    SpyreConstantFallback,
    SpyreEmptyFallback,
)
from torch_spyre._inductor.passes import CustomPreSchedulingPasses
from torch_spyre._inductor.pass_utils import (
    input_layout_for_operation,
    is_mutation_relayout_copy,
)
from torch_spyre._inductor.padding import (
    ArgNameToIndexTracer,
    DomainRangeSolver,
    InvalidDomain,
    SetDtype,
    SetDtypeTracer,
    _compute_digits,
    _is_dense_flattened_coordinate,
    _is_nonoverlapping_aligned_stick_coordinate,
    _is_one_dense_run,
    _new_stick_device_dims,
    _restickify_input_required_extent,
)
from torch_spyre._inductor.scratchpad import allocator
from torch_spyre._inductor.scratchpad import lx_relayout
from torch_spyre._inductor.scratchpad import utils as scratchpad_utils
from utils_inductor import (
    expects_raise,
    try_reinterpret_host_shape,
    total_core_split,
    cached_randn,
)

Ts = TypeVarTuple("Ts")


def _tiled(size: list[int]) -> FixedTiledLayout:
    """A contiguous fp16 FixedTiledLayout of ``size``, stick on the last dim."""
    stride = [int(s) for s in FlexibleLayout.contiguous_strides(size)]
    return FixedTiledLayout(
        torch.device("spyre:0"),
        torch.float16,
        size,
        stride,
        SpyreTensorLayout(size, torch.float16),
    )


class _FakeMutationLayout(MutationLayoutSHOULDREMOVE):
    """A mutation layout that only records its target.

    Skips Inductor's layout setup, which needs a real IR node for the target.
    """

    def __init__(self, target) -> None:
        self.target = target


class TestMutationRelayoutCopyReadsPaddedTarget(unittest.TestCase):
    """A scatter's copy-in reads its target with the target's current layout.

    ``_insert_mutation_relayout_copy`` (nonstick_dim_order) re-tiles an internal
    scatter destination through a copy-in. It used to record the target's layout
    in the copy-in's ``_input_layout_overrides``. That record named the layout the
    target already had, and went stale once restickify padding gave the target a
    size-64 gap dim: work division and codegen read the record and missed the gap
    (#4404). The copy-in now records no override and is marked instead.

    The end-to-end repro stops at #6730 before codegen, so this runs the relayout
    with its graph edits stubbed and pads the target with the padding pass's own
    helper.
    """

    def _relayout(self):
        layout = _tiled([4, 64])
        target = MagicMock(spec=ComputedBuffer)
        target.layout = layout
        target.get_layout.side_effect = lambda: target.layout
        copy_in = MagicMock(spec=ComputedBuffer)
        copy_in.get_name.return_value = "buf_tmp"
        copy_in.get_layout.return_value = layout
        written_view = MagicMock()
        written_view.get_layout.return_value = layout
        mutation = MagicMock(spec=ComputedBuffer)
        mutation.get_name.return_value = "buf_scatter"
        mutation.layout = _FakeMutationLayout(written_view)
        # GraphLowering sets ``operations`` in __init__, so the spec lacks it.
        graph = MagicMock(spec=GraphLowering)
        graph.operations = []
        module = nonstick_dim_order
        with (
            patch.object(module, "MutationLayoutSHOULDREMOVE", _FakeMutationLayout),
            patch.object(
                module, "_resolve_mutation_target", return_value=("buf0", target)
            ),
            patch.object(
                module,
                "_create_restickify_node",
                side_effect=[(None, copy_in), (None, MagicMock(spec=ComputedBuffer))],
            ),
            patch.object(module, "flat_view"),
            patch.object(module, "move_before"),
            patch.object(module, "move_after"),
            patch.object(module, "join_consumer_loops"),
        ):
            module._insert_mutation_relayout_copy(graph, mutation, layout.device_layout)
        return target, copy_in

    def test_copy_in_is_marked_and_records_no_override(self):
        _, copy_in = self._relayout()

        self.assertTrue(is_mutation_relayout_copy(copy_in))
        self.assertFalse(hasattr(copy_in, "_input_layout_overrides"))

    def test_copy_in_reads_the_padded_target(self):
        target, copy_in = self._relayout()
        unpadded = target.layout
        padding._pad_elided_dim(target)

        self.assertEqual(
            len(target.layout.device_layout.device_size),
            len(unpadded.device_layout.device_size) + 1,
        )
        # Work division and codegen both read a copy-in's input through this.
        self.assertIs(
            input_layout_for_operation(copy_in, "buf0", target.get_layout()),
            target.layout,
        )


class TestRestickifyInputLoop(unittest.TestCase):
    @expects_raise
    def test_padded_input_clone_rejects_flattened_unaligned_sequence(self) -> None:
        """Flattened batch/sequence needs a re-base copy for each stick window."""
        score = (torch.arange(4 * 8 * 8 * 64).reshape(32, 8, 64) % 13).to(
            torch.float16
        ) / 64
        # This view keeps batch and sequence flattened in one physical axis.
        source = score.to("spyre").reshape(4, 8, 8, 64).permute(0, 2, 1, 3)

        query = torch.zeros((4, 8, 1, 64), dtype=torch.float16).to("spyre")

        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4760
        with self.assertRaisesRegex(
            InductorError, "new-stick extent 8 .* requires a re-base copy"
        ):
            torch.nn.functional.scaled_dot_product_attention(query, source, source)

    def test_padded_input_clone_in_dynamic_gather_loop(self) -> None:
        def selected_columns(score, ids, count):
            def body(carry, tiles):
                index, weights = tiles
                return carry + weights.index_select(1, index.squeeze(0)), None

            return for_each_tile(
                body,
                (ids, score),
                dims=(0, None),
                tile_size=1,
                init=torch.zeros(
                    (score.shape[0], 32), device=score.device, dtype=score.dtype
                ),
                active_count=count.abs(),
            )[0]

        ids = torch.tensor([2, 4, 65, 127], dtype=torch.int64)
        for batch in (1, 8, 32):
            with self.subTest(batch=batch):
                torch.compiler.reset()
                # Binary fractions keep every addition exact in DF16.
                score = (torch.arange(batch * 128).reshape(batch, 128) % 13).to(
                    torch.float16
                ) / 64
                score_device = score.to("spyre")
                ids_device = ids[:, None].expand(-1, 32).contiguous().to("spyre")
                compiled = torch.compile(
                    selected_columns, fullgraph=True, dynamic=False
                )
                for trips in (3, 1, 4):
                    count = torch.full((1, 32), float(trips)).to("spyre")
                    actual = compiled(score_device, ids_device, count).cpu()
                    expected = (
                        score.float()
                        .index_select(1, ids[:trips])
                        .sum(1, keepdim=True)
                        .expand(batch, 32)
                    )
                    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=0)


class TestRestickifyInputCatOutput(unittest.TestCase):
    """A restickify reading a ``cat`` output pads that output in place.

    The rows stacked by the ``cat`` fill part of a stick, so the restickify of
    the stacked buffer reads a whole-stick window past its last row.
    """

    def test_cat_of_column_chunks_stacked_as_rows(self) -> None:
        # (input shape, chunks): 8 and 16 stacked rows fill part of a float32
        # stick; 32 fill it whole, which needs no padding.
        for shape, chunks in (((4, 8192), 2), ((1, 65536), 16), ((8, 16384), 4)):
            with self.subTest(shape=shape, chunks=chunks):
                width = shape[1] // chunks

                def fn(x):
                    stacked = torch.cat(
                        [x[:, i * width : (i + 1) * width] for i in range(chunks)], 0
                    )
                    return torch.topk(stacked, 64, dim=1).values

                torch.compiler.reset()
                # Distinct integers below 2**24 are exact in float32.
                x = torch.randperm(math.prod(shape)).float().reshape(shape)
                out = torch.compile(fn, dynamic=False)(x.to("spyre")).cpu()
                torch.testing.assert_close(out, fn(x), atol=0.0, rtol=0.0)


class TestRestickifyInputCoordinate(unittest.TestCase):
    def test_dense_flattened_coordinate(self) -> None:
        head, feature = sympy.symbols("head feature", integer=True)
        ranges = {head: 16, feature: 128}

        digits = _compute_digits(128 * head + feature, ranges)
        self.assertTrue(_is_dense_flattened_coordinate(digits, ranges))
        digits = _compute_digits(128 * head + feature + 7, ranges)
        self.assertTrue(_is_dense_flattened_coordinate(digits, ranges))

    def test_gapped_coordinate_is_not_dense(self) -> None:
        head, feature = sympy.symbols("head feature", integer=True)
        ranges = {head: 16, feature: 128}

        digits = _compute_digits(256 * head + feature, ranges)
        self.assertFalse(_is_dense_flattened_coordinate(digits, ranges))
        digits = _compute_digits(head + 32 * feature, ranges)
        self.assertFalse(_is_dense_flattened_coordinate(digits, ranges))

    def test_dense_flattened_required_extent(self) -> None:
        batch, sequence = sympy.symbols("batch sequence", integer=True)

        self.assertEqual(
            _restickify_input_required_extent(
                64 * batch + sequence,
                {batch: 2, sequence: 64},
                sequence,
                torch.float16,
            ),
            128,
        )
        self.assertEqual(
            _restickify_input_required_extent(
                64 * batch + sequence + 7,
                {batch: 2, sequence: 64},
                sequence,
                torch.float16,
            ),
            135,
        )

        with self.assertRaisesRegex(RuntimeError, "requires a re-base copy"):
            _restickify_input_required_extent(
                63 * batch + sequence,
                {batch: 2, sequence: 63},
                sequence,
                torch.float16,
            )

    def test_gapped_coarse_tile_has_nonoverlapping_stick_windows(self) -> None:
        batch, sequence = sympy.symbols("batch sequence", integer=True)
        coord = 512 * batch + sequence
        ranges = {batch: 4, sequence: 256}

        digits = _compute_digits(coord, ranges)
        self.assertFalse(_is_dense_flattened_coordinate(digits, ranges))
        self.assertTrue(
            _is_nonoverlapping_aligned_stick_coordinate(
                digits, coord, ranges, sequence, torch.float16
            )
        )
        self.assertEqual(
            _restickify_input_required_extent(coord, ranges, sequence, torch.float16),
            1792,
        )

        coord = 510 * batch + sequence
        digits = _compute_digits(coord, ranges)
        self.assertFalse(
            _is_nonoverlapping_aligned_stick_coordinate(
                digits,
                coord,
                {batch: 4, sequence: 255},
                sequence,
                torch.float16,
            )
        )
        coord = 128 * batch + sequence
        digits = _compute_digits(coord, ranges)
        self.assertFalse(
            _is_nonoverlapping_aligned_stick_coordinate(
                digits,
                coord,
                ranges,
                sequence,
                torch.float16,
            )
        )

    def test_single_symbol_required_extent_preserves_split_coordinate(self) -> None:
        sequence = sympy.symbols("sequence", integer=True)

        self.assertEqual(
            _restickify_input_required_extent(
                sympy.floor(sequence / 64),
                {sequence: 128},
                sequence,
                torch.float16,
            ),
            128,
        )


class TestSlicedRestickifyNewStick(unittest.TestCase):
    """The check that a restickify into a cat slice reads its new stick as one
    dense run before it is split into a fresh buffer (#6163)."""

    def test_new_stick_device_dims(self) -> None:
        d0, d1 = sympy.symbols("d0 d1", integer=True)
        in_coords = [d1, sympy.floor(d0 / 4), sympy.Mod(d0, 4)]

        self.assertEqual(_new_stick_device_dims(in_coords, [d1, d0]), (d0, [1, 2]))
        # An elided output stick (no variable) has no new stick dims.
        self.assertIsNone(_new_stick_device_dims(in_coords, [d1, sympy.Integer(0)]))

    def test_adjacent_dims_innermost_digit_last_are_one_run(self) -> None:
        # A cat on the stick dim of a reshape and a plain tensor.
        d0, d1 = sympy.symbols("d0 d1", integer=True)
        in_coords = [d1, sympy.floor(d0 / 4), sympy.Mod(d0, 4)]

        self.assertTrue(_is_one_dense_run(in_coords, d0, [1, 2]))
        self.assertTrue(_is_one_dense_run([d1, d0], d0, [1]))

    def test_non_adjacent_dims_are_not_one_run(self) -> None:
        # A cat off the stick dim of a sparse reshape and a plain tensor.
        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True)
        in_coords = [sympy.Mod(d1, 7), d0, d2, sympy.floor(d1 / 7), sympy.Integer(0)]

        self.assertFalse(_is_one_dense_run(in_coords, d1, [0, 3]))

    def test_innermost_digit_outermost_is_not_one_run(self) -> None:
        d0, d1 = sympy.symbols("d0 d1", integer=True)
        in_coords = [d1, sympy.Mod(d0, 4), sympy.floor(d0 / 4)]

        self.assertFalse(_is_one_dense_run(in_coords, d0, [1, 2]))


# ---------------------------------------------------------------------------
# Padding-value propagation: DomainRangeSolver, SetDtypeTracer,
# ArgNameToIndexTracer. These are pure set computations and need no device.
# ---------------------------------------------------------------------------

_I = sympy.Symbol("i")
_NON_NEG = Interval(0, oo)
_NAN = padding._NAN


def _rationalize(s):
    return s.xreplace({f: sympy.nsimplify(f) for f in s.atoms(sympy.Float)})


class TestDomainRangeSolver(unittest.TestCase):
    """The solver maps the set of possible padding values through each op.

    The image it returns must contain every value the op can produce from the
    input set (soundness); where it can, it is the exact image.
    """

    def setUp(self) -> None:
        self.s = DomainRangeSolver()

    def assertSetEqual(self, actual, expected) -> None:
        # Compare by inclusion: sympy compares sets structurally, so {0.0} and
        # {0}, or Range(1, 4) and {1, 2, 3}, are not ==. Floats become
        # rationals so that inclusion of float and integer bounds is decidable.
        actual, expected = _rationalize(actual), _rationalize(expected)
        self.assertTrue(
            actual.is_subset(expected) and expected.is_subset(actual),
            f"{actual} != {expected}",
        )

    def assertSubset(self, sub, sup) -> None:
        self.assertTrue(sub.is_subset(sup), f"{sub} is not a subset of {sup}")

    def assertRaisesDomain(
        self, fn, *args, func: str, domain=None, arg_index: int = 0
    ) -> InvalidDomain:
        with self.assertRaises(InvalidDomain) as ctx:
            fn(*args)
        self.assertEqual(ctx.exception.func, func)
        self.assertEqual(ctx.exception.arg_index, arg_index)
        if domain is not None:
            self.assertSetEqual(ctx.exception.domain, domain)
        return ctx.exception

    # -- finite sets: evaluated exactly ----------------------------------------

    def test_constant_is_singleton(self) -> None:
        self.assertSetEqual(self.s.constant(2.5, torch.float16), FiniteSet(2.5))

    def test_unary_on_finite_set_maps_each_element(self) -> None:
        self.assertSetEqual(self.s.exp(FiniteSet(0)), FiniteSet(1.0))
        self.assertSetEqual(self.s.relu(FiniteSet(-2, 3)), FiniteSet(0, 3))
        self.assertSetEqual(self.s.neg(FiniteSet(1, -4)), FiniteSet(-1, 4))
        self.assertSetEqual(self.s.abs(FiniteSet(-2, 3)), FiniteSet(2, 3))
        self.assertSetEqual(self.s.square(FiniteSet(-2, 1)), FiniteSet(1, 4))
        self.assertSetEqual(self.s.sigmoid(FiniteSet(0)), FiniteSet(0.5))
        self.assertSetEqual(self.s.tanh(FiniteSet(0)), FiniteSet(0))
        self.assertSetEqual(self.s.silu(FiniteSet(0)), FiniteSet(0))
        self.assertSetEqual(self.s.reciprocal(FiniteSet(2)), FiniteSet(0.5))
        self.assertSetEqual(
            self.s.softplus(FiniteSet(0), 1.0, 20.0), FiniteSet(math.log(2))
        )
        # Above the threshold softplus is the identity, as in torch.
        self.assertSetEqual(self.s.softplus(FiniteSet(100), 1.0, 20.0), FiniteSet(100))

    def test_binary_on_finite_sets_is_cartesian(self) -> None:
        self.assertSetEqual(
            self.s.add(FiniteSet(0, 1), FiniteSet(10)), FiniteSet(10, 11)
        )
        self.assertSetEqual(
            self.s.mul(FiniteSet(0, 2), FiniteSet(3, 4)), FiniteSet(0, 6, 8)
        )
        self.assertSetEqual(
            self.s.sub(FiniteSet(0), FiniteSet(1, 2)), FiniteSet(-1, -2)
        )
        self.assertSetEqual(self.s.truediv(FiniteSet(0), FiniteSet(2)), FiniteSet(0))
        self.assertSetEqual(
            self.s.maximum(FiniteSet(0), FiniteSet(-1, 2)), FiniteSet(0, 2)
        )
        self.assertSetEqual(
            self.s.minimum(FiniteSet(0), FiniteSet(-1, 2)), FiniteSet(-1, 0)
        )

    def test_equal_values_of_different_types_merge(self) -> None:
        # sympy keeps {0, 0.0} as two elements; every result is a float.
        self.assertEqual(len(self.s.add(FiniteSet(0), FiniteSet(0, 0.0))), 1)

    def test_finite_set_values_like_the_device(self) -> None:
        # Overflow and underflow as in floating point.
        self.assertSetEqual(self.s.exp(FiniteSet(1000)), FiniteSet(oo))
        self.assertSetEqual(self.s.exp(FiniteSet(-1e4)), FiniteSet(0))
        self.assertSetEqual(self.s.sigmoid(FiniteSet(-1000)), FiniteSet(0))
        self.assertSetEqual(self.s.square(FiniteSet(1e300)), FiniteSet(oo))
        # Undefined results are NaN, not a crash.
        self.assertSetEqual(self.s.mul(FiniteSet(0), FiniteSet(oo)), FiniteSet(_NAN))
        self.assertSetEqual(self.s.add(FiniteSet(oo), FiniteSet(-oo)), FiniteSet(_NAN))
        self.assertSetEqual(self.s.log(FiniteSet(oo)), FiniteSet(oo))

    def test_comparisons(self) -> None:
        self.assertSetEqual(self.s.eq(FiniteSet(0), FiniteSet(0)), FiniteSet(1))
        self.assertSetEqual(self.s.lt(FiniteSet(1), FiniteSet(0)), FiniteSet(0))
        self.assertSetEqual(self.s.ne(FiniteSet(0, 1), FiniteSet(0)), FiniteSet(0, 1))
        self.assertSetEqual(
            self.s.logical_and(FiniteSet(1), FiniteSet(0)), FiniteSet(0)
        )
        self.assertSetEqual(self.s.logical_or(FiniteSet(1), FiniteSet(0)), FiniteSet(1))
        # Not both finite sets: any boolean.
        self.assertSetEqual(self.s.lt(FiniteSet(0), S.Reals), FiniteSet(0, 1))

    def test_comparisons_compare_by_value(self) -> None:
        # Computed values are sympy Floats and constants are Integers, which
        # sympy does not compare equal.
        zero = self.s.mul(FiniteSet(0), FiniteSet(2))
        self.assertEqual(zero, FiniteSet(sympy.Float(0.0)))
        self.assertSetEqual(self.s.eq(zero, FiniteSet(0)), FiniteSet(1))
        self.assertSetEqual(self.s.ne(zero, FiniteSet(0)), FiniteSet(0))
        self.assertSetEqual(self.s.eq(FiniteSet(1), FiniteSet(1.0)), FiniteSet(1))
        self.assertSetEqual(self.s.ne(FiniteSet(oo), FiniteSet(oo)), FiniteSet(0))

    def test_bool_constant_is_zero_or_one(self) -> None:
        true, false = (
            self.s.constant(True, torch.bool),
            self.s.constant(False, torch.bool),
        )
        self.assertEqual((true, false), (FiniteSet(1), FiniteSet(0)))
        self.assertSetEqual(self.s.eq(true, FiniteSet(1)), FiniteSet(1))
        self.assertSetEqual(self.s.add(true, FiniteSet(1)), FiniteSet(2))

    # -- anything else: the signs of the result, within the op's range --------

    @parametrize(
        "op,image",
        [
            ("abs", Interval(0, oo)),
            ("exp", Interval(0, oo).union(FiniteSet(oo))),
            ("neg", S.Reals),
            ("sigmoid", Interval(0, 1)),
            ("silu", Interval(-0.279, oo)),
            ("square", Interval(0, oo).union(FiniteSet(oo))),
            ("tanh", Interval(-1, 1)),
        ],
    )
    def test_unary_on_unknown_values_is_the_range(self, op, image) -> None:
        self.assertSetEqual(getattr(self.s, op)(S.Reals), image)

    def test_unary_keeps_the_sign(self) -> None:
        pos = Interval.open(0, oo)
        self.assertSetEqual(self.s.abs(pos), pos)
        self.assertSetEqual(self.s.neg(pos), Interval.open(-oo, 0))
        self.assertSetEqual(self.s.tanh(pos), Interval.Lopen(0, 1))
        # exp of a negative underflows to 0 but is not negative.
        self.assertSetEqual(self.s.exp(Interval.open(-oo, 0)), _NON_NEG)
        self.assertSetEqual(self.s.reciprocal(pos), pos.union(FiniteSet(oo)))

    def test_sign_rule_models_underflow_and_overflow(self) -> None:
        pos = Interval.open(0, oo)
        # A sum of positives is at least the larger one: never 0, maybe inf.
        self.assertSetEqual(self.s.add(pos, pos), pos.union(FiniteSet(oo)))
        # A product of positives can underflow to 0.
        self.assertSetEqual(self.s.mul(pos, pos), _NON_NEG.union(FiniteSet(oo)))
        # silu and square of a tiny positive underflow to 0.
        self.assertTrue(self.s.silu(pos).contains(0))
        self.assertTrue(self.s.square(pos).contains(0))
        # Without a sign to go on, overflow makes +-inf possible.
        self.assertSetEqual(
            self.s.add(S.Reals, S.Reals), S.Reals.union(FiniteSet(-oo, oo))
        )
        self.assertSetEqual(self.s.sub(pos, pos), S.Reals)

    def test_sign_rule_finds_undefined_results(self) -> None:
        # 0 * oo is NaN: it is possible when the operands can be 0 and oo.
        extended = _NON_NEG.union(FiniteSet(oo))
        self.assertTrue(self.s.mul(extended, extended).has(_NAN))
        self.assertFalse(self.s.mul(_NON_NEG, _NON_NEG).has(_NAN))

    def test_device_saturates_to_range_bounds(self) -> None:
        # sigmoid(-20) is 0 and tanh(10) is 1 in fp16, so the bounds are closed.
        self.assertTrue(self.s.sigmoid(S.Reals).contains(0))
        self.assertTrue(self.s.sigmoid(S.Reals).contains(1))
        self.assertTrue(self.s.tanh(S.Reals).contains(-1))
        self.assertTrue(self.s.exp(S.Reals).contains(0))
        # silu's fp16 minimum is -0.27856, below the real minimum -0.27846.
        self.assertTrue(self.s.silu(S.Reals).contains(-0.27856))

    def test_positive_denominator_needs_no_mask(self) -> None:
        # 1 / (1 + exp(-x)): a positive plus a non-negative is positive.
        denominator = self.s.add(FiniteSet(1), self.s.exp(self.s.neg(S.Reals)))
        self.assertFalse(denominator.contains(0))
        self.assertTrue(denominator.is_subset(self.s.extended_non_zero_reals))
        self.s.reciprocal(denominator)
        self.s.truediv(FiniteSet(1), denominator)

    def test_epsilon_keeps_rsqrt_in_domain(self) -> None:
        # rsqrt(v + eps) for a non-negative v (a variance or a square).
        variance = _NON_NEG.union(FiniteSet(oo))
        self.s.rsqrt(self.s.add(variance, FiniteSet(1e-5)))
        # x * x of an unknown x is not known to be non-negative: the solver
        # cannot tell x * x from x * y (TODO: track repeated operands).
        with self.assertRaises(InvalidDomain):
            self.s.rsqrt(self.s.add(self.s.mul(S.Reals, S.Reals), FiniteSet(1e-5)))

    def test_log_of_sigmoid_masks(self) -> None:
        # sigmoid saturates to 0 on the device, so log's input may be 0.
        with self.assertRaises(InvalidDomain):
            self.s.log(self.s.sigmoid(S.Reals))

    # -- max, min, relu, clamp: exact set algebra ---------------------------------

    def test_max_min_bound_attained_where_one_argument_dominates(self) -> None:
        # max(x, 0) = 0 for every x <= 0, so 0 is attained.
        self.assertSetEqual(self.s.maximum(S.Reals, Interval(0, 1)), _NON_NEG)
        self.assertSetEqual(self.s.maximum(S.Reals, FiniteSet(0)), _NON_NEG)
        self.assertSetEqual(self.s.minimum(S.Reals, Interval(0, 1)), Interval(-oo, 1))
        # relu is max(x, 0): 0 is attained for every x <= 0.
        self.assertSetEqual(self.s.relu(S.Reals), _NON_NEG)
        self.assertSetEqual(self.s.relu(Interval.open(-1, 1)), Interval.Ropen(0, 1))
        self.assertSetEqual(self.s.relu(Interval.open(-oo, 0)), FiniteSet(0))

    def test_max_min_exact_image(self) -> None:
        # Values of one argument below every value of the other are not in
        # the image of max.
        self.assertSetEqual(
            self.s.maximum(Interval.Lopen(0, 1), Interval.Ropen(0, 1)),
            Interval.Lopen(0, 1),
        )
        self.assertSetEqual(
            self.s.maximum(Interval.open(0, 1), Interval.open(0, 1)),
            Interval.open(0, 1),
        )
        self.assertSetEqual(self.s.maximum(S.EmptySet, S.Reals), S.EmptySet)

    def test_max_min_keep_infinities(self) -> None:
        # max(oo, 1) = oo: an extended set keeps its infinite points.
        extended = _NON_NEG.union(FiniteSet(oo))
        self.assertSetEqual(
            self.s.maximum(extended, FiniteSet(1)),
            Interval(1, oo).union(FiniteSet(oo)),
        )
        self.assertSetEqual(self.s.minimum(extended, FiniteSet(1)), Interval(0, 1))
        neg_extended = Interval(-oo, 0).union(FiniteSet(-oo))
        self.assertSetEqual(self.s.minimum(neg_extended, FiniteSet(1)), neg_extended)

    def test_clamp_floor_where(self) -> None:
        self.assertSetEqual(self.s.clamp(S.Reals, 0, 1), Interval(0, 1))
        self.assertSetEqual(self.s.clamp(S.Reals, min=0), _NON_NEG)
        # Values outside the range move to the nearest bound.
        self.assertSetEqual(self.s.clamp(FiniteSet(5), 0, 1), FiniteSet(1))
        self.assertSetEqual(
            self.s.clamp(FiniteSet(-3, 0.5, 9), 0, 1), FiniteSet(0, 0.5, 1)
        )
        self.assertSetEqual(self.s.clamp(Interval(2, 3), 0, 1), FiniteSet(1))
        # floor(0.5) = 0 is in the image although 0 is not in the input.
        self.assertSetEqual(self.s.floor(Interval(0.5, 3)), FiniteSet(0, 1, 2, 3))
        self.assertSetEqual(self.s.floor(FiniteSet(0.5)), FiniteSet(0))
        self.assertSetEqual(self.s.floor(FiniteSet(-0.5, 2.7)), FiniteSet(-1, 2))
        self.assertSetEqual(self.s.floor(Interval(0.2, 0.7)), FiniteSet(0))
        self.assertSetEqual(self.s.floor(S.Reals), S.Integers)
        self.assertSetEqual(
            self.s.floor(Interval(-oo, 1.5).union(FiniteSet(-oo))),
            S.Integers.intersect(Interval(-oo, 1)).union(FiniteSet(-oo)),
        )
        self.assertSetEqual(self.s.floor(FiniteSet(oo, -oo)), FiniteSet(oo, -oo))
        # The motivating case: sigmoid of zero padding is 0.5, whose floor is
        # 0, so a following reciprocal must see 0 in its input, not EmptySet.
        floored = self.s.floor(self.s.sigmoid(FiniteSet(0)))
        self.assertSetEqual(floored, FiniteSet(0))
        with self.assertRaises(padding.InvalidDomain):
            self.s.reciprocal(floored)
        self.assertSetEqual(
            self.s.where(FiniteSet(1), FiniteSet(0), FiniteSet(2)), FiniteSet(0, 2)
        )

    def test_range_fallbacks_contain_the_range(self) -> None:
        # Ops without an exact image return a superset of their range.
        self.assertSubset(Interval(-0.17, 5), self.s.gelu(S.Reals))
        self.assertSubset(_NON_NEG, self.s.layernormscale(S.Reals, 1e-5))
        self.assertSetEqual(self.s.to_dtype(FiniteSet(3), torch.float32), FiniteSet(3))

    def test_to_dtype_bitcast_reads_known_bits_as_the_new_dtype(self) -> None:
        one_bits = 0x3F800000  # 1.0 in float32
        self.assertSetEqual(
            self.s.to_dtype_bitcast(FiniteSet(0, one_bits), torch.float32, torch.int32),
            FiniteSet(0.0, 1.0),
        )
        with patch("torch_spyre._inductor.config.padding_strict_mode", False):
            self.assertSetEqual(
                self.s.to_dtype_bitcast(S.Reals, torch.float32, torch.int32),
                S.Reals,
            )

    def test_to_dtype_bitcast_of_nan_bits_is_nan(self) -> None:
        self.assertSetEqual(
            self.s.to_dtype_bitcast(FiniteSet(0x7FC00000), torch.float32, torch.int32),
            FiniteSet(_NAN),
        )

    def test_to_dtype_bitcast_of_a_value_int32_cannot_hold_is_unknown(self) -> None:
        # The device result for such a value depends on the op that produced it.
        with patch("torch_spyre._inductor.config.padding_strict_mode", False):
            for value in (2**32 + 5, -(2**31) - 1, 2.5):
                self.assertSetEqual(
                    self.s.to_dtype_bitcast(
                        FiniteSet(value), torch.float32, torch.int32
                    ),
                    S.Reals,
                )
            self.assertSetEqual(
                self.s.to_dtype_bitcast(FiniteSet(0.1), torch.int32, torch.float32),
                S.Reals,
            )

    def test_to_dtype_bitcast_reads_float16_bits_as_dlfloat16(self) -> None:
        # The device holds float16 as DLFloat16, whose 1.0 is not IEEE 0x3C00.
        one_bits = encode_constant(1.0, DataFormats.SEN169_FP16)
        self.assertNotEqual(one_bits, 0x3C00)
        self.assertSetEqual(
            self.s.to_dtype_bitcast(FiniteSet(0, one_bits), torch.float16, torch.int16),
            FiniteSet(0.0, 1.0),
        )
        self.assertSetEqual(
            self.s.to_dtype_bitcast(FiniteSet(1.0), torch.int16, torch.float16),
            FiniteSet(one_bits),
        )

    def test_unknown_op_returns_user_values(self) -> None:
        with patch("torch_spyre._inductor.config.padding_strict_mode", False):
            self.assertSetEqual(self.s._default("foo", (FiniteSet(0),), {}), S.Reals)
        with patch("torch_spyre._inductor.config.padding_strict_mode", True):
            self.assertTrue(self.s._default("foo", (FiniteSet(0),), {}).has(_NAN))

    # -- domain checks ----------------------------------------------------------

    def test_domain_violations_raise(self) -> None:
        zero = FiniteSet(0)
        self.assertRaisesDomain(self.s.log, zero, func="log")
        self.assertRaisesDomain(self.s.log, FiniteSet(-1), func="log")
        self.assertRaisesDomain(self.s.rsqrt, zero, func="rsqrt")
        self.assertRaisesDomain(self.s.reciprocal, zero, func="reciprocal")
        self.assertRaisesDomain(
            self.s.sqrt, FiniteSet(-1), func="sqrt", domain=_NON_NEG
        )
        # truediv blames the divisor and uses the realdiv mask key.
        self.assertRaisesDomain(
            self.s.truediv, FiniteSet(1), zero, func="realdiv", arg_index=1
        )

    def test_domain_satisfied_does_not_raise(self) -> None:
        self.assertSetEqual(self.s.log(FiniteSet(1)), FiniteSet(0))
        self.assertSetEqual(self.s.rsqrt(FiniteSet(4)), FiniteSet(0.5))
        self.assertSetEqual(self.s.sqrt(FiniteSet(0)), FiniteSet(0))
        # The mask values for these ops (inf, see _PADDING_MASK_VALUES) are
        # in the extended domain.
        self.assertSetEqual(self.s.reciprocal(FiniteSet(oo)), FiniteSet(0))
        self.assertSetEqual(self.s.rsqrt(FiniteSet(oo)), FiniteSet(0))
        self.assertSetEqual(self.s.truediv(FiniteSet(1), FiniteSet(oo)), FiniteSet(0))

    def test_indirect_indexing_requires_zero_padding(self) -> None:
        self.assertEqual(
            self.s.indirect_indexing(FiniteSet(0), 4), padding._INDIRECT_INDEX_SYM
        )
        # The second indirect_indexing call: arg_index is the call's ordinal.
        self.assertRaisesDomain(
            self.s.indirect_indexing,
            FiniteSet(0, 1),
            4,
            func="indirect_indexing",
            domain=FiniteSet(0),
            arg_index=1,
        )

    def test_indirect_indexing_blames_its_call_ordinal(self) -> None:
        # index_put with several index tensors: the third call is the one
        # whose operand is rejected, so arg_index names it, not operand 0.
        self.s.indirect_calls = 0
        self.s.indirect_indexing(FiniteSet(0), 4)
        self.s.indirect_indexing(FiniteSet(0), 4)
        with self.assertRaises(padding.InvalidDomain) as ctx:
            self.s.indirect_indexing(FiniteSet(0, 1), 4)
        self.assertEqual(ctx.exception.func, "indirect_indexing")
        self.assertEqual(ctx.exception.arg_index, 2)

    def test_indirect_indexing_admits_a_computed_zero(self) -> None:
        # A zero computed by _evaluate is a sympy Float, not Integer(0).
        zero = self.s.mul(FiniteSet(0), FiniteSet(2))
        self.assertEqual(self.s.indirect_indexing(zero, 4), padding._INDIRECT_INDEX_SYM)
        self.assertEqual(
            self.s.indirect_indexing(zero.union(FiniteSet(0)), 4),
            padding._INDIRECT_INDEX_SYM,
        )

    # -- reductions -------------------------------------------------------------

    def test_sum_reduction(self) -> None:
        self.assertSetEqual(
            self.s.reduction(torch.float16, torch.float16, "sum", FiniteSet(0)),
            S.Reals,
        )
        self.assertRaisesDomain(
            self.s.reduction,
            torch.float16,
            torch.float16,
            "sum",
            FiniteSet(0, 1),
            func="sum",
            domain=FiniteSet(0),
        )

    @parametrize(
        "reduction_type,dtype,pad",
        [
            ("max", torch.float16, padding._FP16_MIN),
            ("min", torch.float16, padding._FP16_MAX),
            ("max", torch.float32, padding._FP32_MIN),
            ("min", torch.float32, padding._FP32_MAX),
        ],
    )
    def test_max_min_reduction_requires_identity(
        self, reduction_type, dtype, pad
    ) -> None:
        self.assertRaisesDomain(
            self.s.reduction,
            dtype,
            dtype,
            reduction_type,
            FiniteSet(0),
            func=reduction_type,
            domain=FiniteSet(pad),
        )
        self.assertSetEqual(
            self.s.reduction(dtype, dtype, reduction_type, FiniteSet(pad)), S.Reals
        )

    def test_batchmatmul_needs_one_zero_padded_operand(self) -> None:
        for value in [
            (FiniteSet(0), S.Reals),
            (S.Reals, FiniteSet(0)),
            (FiniteSet(0), FiniteSet(0)),
        ]:
            self.assertSetEqual(
                self.s.reduction(torch.float16, torch.float16, BATCH_MATMUL_OP, value),
                FiniteSet(0),
            )
        self.assertRaisesDomain(
            self.s.reduction,
            torch.float16,
            torch.float16,
            BATCH_MATMUL_OP,
            (S.Reals, S.Reals),
            func=BATCH_MATMUL_OP,
            domain=FiniteSet(0),
        )


instantiate_parametrized_tests(TestDomainRangeSolver)


_NAN_SET = FiniteSet(_NAN)


class TestDomainRangeSolverNaN(unittest.TestCase):
    """In strict mode the padding of unknown memory may hold NaN.

    NaN is a set element (padding._NAN) that pointwise ops propagate, that
    comparisons turn into either boolean, and that no domain admits.
    """

    def setUp(self) -> None:
        self.s = DomainRangeSolver()

    def assertSetEqual(self, actual, expected) -> None:  # noqa: N802
        TestDomainRangeSolver.assertSetEqual(self, actual, expected)

    def test_strict_mode_user_values_hold_nan(self) -> None:
        with patch("torch_spyre._inductor.config.padding_strict_mode", True):
            values = padding._user_values()
        self.assertTrue(values.has(_NAN))
        self.assertTrue(values.is_superset(S.Reals))

    def test_unlisted_input_kernel_holds_any_value(self) -> None:
        # An extern kernel with no _ASSUMED_PADDING entry must not crash the
        # compile; its padding is unknown.
        class UnlistedKernel(InputsKernel):
            pass

        op = UnlistedKernel.__new__(UnlistedKernel)
        op.name = "buf0"
        tracer = padding.DomainRangeTracer(None)  # type: ignore[arg-type]
        for strict in (False, True):
            with patch("torch_spyre._inductor.config.padding_strict_mode", strict):
                with self.assertLogs(padding.logger, "WARNING"):
                    tracer.handle_graph_input(op, padded=True)
                self.assertSetEqual(tracer.buffer_range["buf0"], padding._user_values())

    def test_strict_mode_applies_to_assumed_padding(self) -> None:
        # The assumed padding of a fallback output follows the flag at trace
        # time, not at import time.
        op = SpyreEmptyFallback.__new__(SpyreEmptyFallback)
        op.name = "buf0"
        tracer = padding.DomainRangeTracer(None)  # type: ignore[arg-type]
        with patch("torch_spyre._inductor.config.padding_strict_mode", True):
            tracer.handle_graph_input(op, padded=True)
        self.assertTrue(tracer.buffer_range["buf0"].has(_NAN))
        with patch("torch_spyre._inductor.config.padding_strict_mode", False):
            tracer.handle_graph_input(op, padded=True)
        self.assertSetEqual(tracer.buffer_range["buf0"], S.Reals)

    def test_nan_mixes_with_numbers(self) -> None:
        # S.NaN cannot share a set with numbers; the marker can.
        self.assertEqual(len(FiniteSet(0, _NAN)), 2)
        self.assertEqual(
            padding._without_nan(Interval(0, oo).union(FiniteSet(oo, _NAN))),
            (Interval(0, oo).union(FiniteSet(oo)), True),
        )
        self.assertEqual(padding._without_nan(S.Reals), (S.Reals, False))

    @parametrize(
        "op",
        [
            "abs",
            "exp",
            "floor",
            "neg",
            "relu",
            "sigmoid",
            "silu",
            "square",
            "tanh",
            "gelu",
        ],
    )
    def test_unary_propagates_nan(self, op) -> None:
        for x in (_NAN_SET, S.Reals.union(_NAN_SET), FiniteSet(0, _NAN)):
            result = getattr(self.s, op)(x)
            self.assertTrue(result.has(_NAN), f"{op}({x}) = {result}")
            real, _ = padding._without_nan(result)
            self.assertSetEqual(real, getattr(self.s, op)(padding._without_nan(x)[0]))

    @parametrize("op", ["add", "sub", "mul", "truediv", "maximum", "minimum"])
    def test_binary_propagates_nan(self, op) -> None:
        # NaN from either argument; the real values still combine. A NaN
        # divisor is outside truediv's domain (test_nan_is_in_no_domain).
        fn = getattr(self.s, op)
        self.assertSetEqual(fn(_NAN_SET, FiniteSet(1)), _NAN_SET)
        if op != "truediv":
            self.assertSetEqual(fn(FiniteSet(1), _NAN_SET), _NAN_SET)
        result = fn(FiniteSet(2, _NAN), FiniteSet(1))
        self.assertSetEqual(result, fn(FiniteSet(2), FiniteSet(1)).union(_NAN_SET))

    def test_other_pointwise_propagate_nan(self) -> None:
        self.assertSetEqual(self.s.clamp(FiniteSet(5, _NAN), 0, 1), FiniteSet(1, _NAN))
        self.assertSetEqual(
            self.s.where(FiniteSet(1), FiniteSet(0, _NAN), FiniteSet(2)),
            FiniteSet(0, 2, _NAN),
        )
        self.assertSetEqual(self.s.softplus(_NAN_SET, 1.0, 20.0), _NAN_SET)

    def test_where_keeps_the_other_branch_of_a_nan_only_branch(self) -> None:
        # where selects a branch, so a NaN-only branch or condition does not
        # make the result NaN-only.
        self.assertSetEqual(
            self.s.where(FiniteSet(1), _NAN_SET, Interval(0, 1)),
            Interval(0, 1).union(_NAN_SET),
        )
        self.assertSetEqual(
            self.s.where(FiniteSet(1), FiniteSet(2), _NAN_SET),
            FiniteSet(2, _NAN),
        )
        self.assertSetEqual(
            self.s.where(_NAN_SET, FiniteSet(0), FiniteSet(2)), FiniteSet(0, 2)
        )

    @parametrize(
        "op", ["eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or"]
    )
    def test_comparison_with_nan_gives_any_boolean(self, op) -> None:
        fn = getattr(self.s, op)
        self.assertSetEqual(fn(_NAN_SET, FiniteSet(1)), FiniteSet(0, 1))
        self.assertSetEqual(fn(FiniteSet(1), FiniteSet(0, _NAN)), FiniteSet(0, 1))

    @parametrize("op", ["log", "rsqrt", "reciprocal", "sqrt"])
    def test_nan_is_in_no_domain(self, op) -> None:
        # The domain check sees NaN, not just the real values beside it: a
        # padding the op is masked for when negative must be masked for NaN.
        fn = getattr(self.s, op)
        for x in (_NAN_SET, FiniteSet(1, _NAN), FiniteSet(0, _NAN)):
            with self.assertRaises(InvalidDomain, msg=f"{op}({x})"):
                fn(x)
        self.assertFalse(fn(FiniteSet(1)).has(_NAN))

    def test_nan_divisor_is_in_no_domain(self) -> None:
        for divisor in (_NAN_SET, FiniteSet(1, _NAN)):
            with self.assertRaises(InvalidDomain) as ctx:
                self.s.truediv(FiniteSet(1), divisor)
            self.assertEqual(ctx.exception.arg_index, 1)
            self.assertEqual(ctx.exception.func, "realdiv")
        # A NaN dividend is fine: the result is NaN.
        self.assertTrue(self.s.truediv(_NAN_SET, FiniteSet(2)).has(_NAN))

    def test_norm_and_quant_ops_propagate_nan(self) -> None:
        reals = FiniteSet(1)
        cases = {
            "exx2": lambda x: self.s.exx2(x, 1.0, False),
            "layernormnorm": lambda x: self.s.layernormnorm(
                x, reals, reals, reals, reals
            ),
            "layernormnorm(mean)": lambda x: self.s.layernormnorm(
                reals, x, reals, reals, reals
            ),
            "layernormscale": lambda x: self.s.layernormscale(x, 1e-5),
            "quantscalepertokenfp8": lambda x: self.s.quantscalepertokenfp8(x, 1.0),
        }
        for name, fn in cases.items():
            self.assertTrue(fn(FiniteSet(1, _NAN)).has(_NAN), name)
            self.assertFalse(fn(FiniteSet(1)).has(_NAN), name)

    def test_layernormscale_of_a_negative_variance_is_nan(self) -> None:
        # 1 / sqrt(x + eps) of a padding that can be negative.
        self.assertTrue(self.s.layernormscale(S.Reals, 1e-5).has(_NAN))

    def test_strict_mode_reduction_output_padding_holds_nan(self) -> None:
        # A non-matmul reduction leaves unknown values in its output padding.
        for strict in (False, True):
            with patch("torch_spyre._inductor.config.padding_strict_mode", strict):
                result = self.s.reduction(
                    torch.float16, torch.float16, "sum", FiniteSet(0)
                )
                self.assertSetEqual(result, padding._user_values())

    def test_nan_reaching_valid_data_raises(self) -> None:
        # Reductions, matmul and gathers would mix NaN into valid lanes.
        nan_padding = FiniteSet(0, _NAN)
        with self.assertRaises(InvalidDomain):
            self.s.reduction(torch.float16, torch.float16, "sum", nan_padding)
        with self.assertRaises(InvalidDomain):
            self.s.reduction(
                torch.float16,
                torch.float16,
                BATCH_MATMUL_OP,
                (nan_padding, nan_padding),
            )
        with self.assertRaises(InvalidDomain):
            self.s.indirect_indexing(nan_padding, 4)
        # A zero-padded (or unpadded) operand does not save the products:
        # 0 * NaN is NaN. The operand that holds NaN is the one to mask.
        for zero in (FiniteSet(0), S.EmptySet):
            for nan_index in (0, 1):
                operands = [zero, zero]
                operands[nan_index] = nan_padding
                with self.subTest(zero=zero, nan_index=nan_index):
                    with self.assertRaises(InvalidDomain) as caught:
                        self.s.reduction(
                            torch.float16,
                            torch.float16,
                            BATCH_MATMUL_OP,
                            tuple(operands),
                        )
                    self.assertEqual(caught.exception.arg_index, nan_index)
        # Against finite padding, one zero-padded operand zeroes the products.
        self.assertSetEqual(
            self.s.reduction(
                torch.float16,
                torch.float16,
                BATCH_MATMUL_OP,
                (S.Reals, FiniteSet(0)),
            ),
            FiniteSet(0),
        )

    def test_pick_element_never_picks_nan(self) -> None:
        self.assertEqual(padding.pick_element(FiniteSet(2, _NAN)), 2)
        self.assertEqual(padding.pick_element(S.Reals.union(_NAN_SET)), 0)
        with self.assertRaises(ValueError):
            padding.pick_element(_NAN_SET)


instantiate_parametrized_tests(TestDomainRangeSolverNaN)


class _FixedLoadSolver(DomainRangeSolver):
    """A DomainRangeSolver whose loads return a fixed set per buffer."""

    def __init__(self, ranges: dict[str, Any]) -> None:
        super().__init__()
        self.ranges = ranges

    def load(self, name, index):
        return self.ranges[name]


class _DtypeGraph:
    """Stands in for V.graph: SetDtypeTracer.load only calls get_dtype."""

    def __init__(self, dtypes: dict[str, torch.dtype]) -> None:
        self.dtypes = dtypes

    def get_dtype(self, name: str) -> torch.dtype:
        return self.dtypes[name]


class TestSetDtypeTracer(unittest.TestCase):
    """SetDtypeTracer pairs each set with the value's dtype."""

    def _run(self, fn, inputs: dict[str, tuple[Any, torch.dtype]]):
        ranges = {name: s for name, (s, _) in inputs.items()}
        dtypes = {name: d for name, (_, d) in inputs.items()}
        tracer = SetDtypeTracer(_FixedLoadSolver(ranges))
        with V.set_graph_handler(_DtypeGraph(dtypes)), V.set_ops_handler(tracer):
            r = fn()
        # ops.* wraps the handler's result in an OpsValue.
        return getattr(r, "value", r)

    def _load(self, name: str):
        return ops.load(name, _I)

    def test_load_carries_buffer_dtype(self) -> None:
        r = self._run(lambda: self._load("x"), {"x": (FiniteSet(0), torch.float16)})
        self.assertEqual(r, SetDtype(FiniteSet(0), torch.float16))

    def test_constant_carries_its_dtype(self) -> None:
        r = self._run(lambda: ops.constant(2.0, torch.float32), {})
        self.assertEqual(r, SetDtype(FiniteSet(2.0), torch.float32))

    def test_pointwise_propagates_set_and_dtype(self) -> None:
        r = self._run(
            lambda: ops.mul(self._load("x"), ops.constant(2.0, torch.float16)),
            {"x": (FiniteSet(3), torch.float16)},
        )
        self.assertEqual(r, SetDtype(FiniteSet(6.0), torch.float16))

    def test_binary_promotes_dtype(self) -> None:
        r = self._run(
            lambda: ops.add(self._load("x"), self._load("y")),
            {"x": (FiniteSet(1), torch.float16), "y": (FiniteSet(2), torch.float32)},
        )
        self.assertEqual(r, SetDtype(FiniteSet(3.0), torch.float32))

    def test_comparison_is_bool(self) -> None:
        r = self._run(
            lambda: ops.lt(self._load("x"), self._load("y")),
            {"x": (FiniteSet(1), torch.float16), "y": (FiniteSet(2), torch.float16)},
        )
        self.assertEqual(r, SetDtype(FiniteSet(1), torch.bool))

    def test_to_dtype_changes_dtype_keeps_set(self) -> None:
        r = self._run(
            lambda: ops.to_dtype(self._load("x"), torch.float32),
            {"x": (FiniteSet(50), torch.float16)},
        )
        self.assertEqual(r, SetDtype(FiniteSet(50), torch.float32))

    def test_reduction_dtype(self) -> None:
        r = self._run(
            lambda: ops.reduction(torch.float32, torch.float16, "sum", self._load("x")),
            {"x": (FiniteSet(0), torch.float16)},
        )
        self.assertEqual(r, SetDtype(S.Reals, torch.float32))

    def test_unknown_input_dtype_stays_unknown(self) -> None:
        tracer = SetDtypeTracer(_FixedLoadSolver({}))
        with V.set_ops_handler(tracer):
            r = ops.add(SetDtype(FiniteSet(1), None), SetDtype(FiniteSet(2), None))
        self.assertEqual(r, SetDtype(FiniteSet(3), None))

    def test_wrapped_domain_checks_still_raise(self) -> None:
        with self.assertRaises(InvalidDomain) as ctx:
            self._run(
                lambda: ops.log(self._load("x")),
                {"x": (FiniteSet(0), torch.float16)},
            )
        self.assertEqual(ctx.exception.func, "log")

    @parametrize(
        "dtype,value,overflows",
        [
            (torch.float16, 11.0, False),
            (torch.float16, 12.0, True),
            (torch.bfloat16, 12.0, True),
            (torch.float32, 50.0, False),
            (torch.float32, 89.0, True),
        ],
    )
    def test_exp_domain_depends_on_dtype(self, dtype, value, overflows) -> None:
        def fn():
            return ops.exp(self._load("x"))

        inputs = {"x": (FiniteSet(value), dtype)}
        if overflows:
            with self.assertRaises(InvalidDomain) as ctx:
                self._run(fn, inputs)
            self.assertEqual(ctx.exception.func, "exp")
            self.assertFalse(ctx.exception.domain.contains(value))
        else:
            r = self._run(fn, inputs)
            self.assertEqual(r.dtype, dtype)
            self.assertAlmostEqual(float(next(iter(r.set))), math.exp(value), 2)

    def test_exp_uses_dtype_after_upcast(self) -> None:
        # 50 overflows exp in fp16 but not after an upcast to fp32.
        r = self._run(
            lambda: ops.exp(ops.to_dtype(self._load("x"), torch.float32)),
            {"x": (FiniteSet(50), torch.float16)},
        )
        self.assertEqual(r.dtype, torch.float32)

    def test_exp_mask_value_is_in_domain(self) -> None:
        # The fp16 exp mask value must pass the fp16 exp domain check.
        pad = padding.get_pad_value("exp", torch.float16)
        r = self._run(
            lambda: ops.exp(self._load("x")), {"x": (FiniteSet(pad), torch.float16)}
        )
        self.assertEqual(r.set, FiniteSet(0.0))


instantiate_parametrized_tests(TestSetDtypeTracer)


class TestArgNameToIndexTracer(unittest.TestCase):
    """inx2arg maps InvalidDomain.arg_index back to the buffer it blames."""

    def _trace(self, fn) -> list[str]:
        tracer = ArgNameToIndexTracer()
        with V.set_ops_handler(tracer):
            fn()
        return tracer.get_inx2arg()

    def _load(self, name: str):
        return ops.load(name, _I)

    def test_binary_op(self) -> None:
        self.assertEqual(
            self._trace(lambda: ops.mul(self._load("x"), self._load("y"))), ["x", "y"]
        )

    def test_operand_order_is_argument_order(self) -> None:
        # truediv(y, x): arg_index=1 (the divisor) must resolve to x.
        self.assertEqual(
            self._trace(lambda: ops.truediv(self._load("y"), self._load("x"))),
            ["y", "x"],
        )

    def test_same_buffer_twice(self) -> None:
        self.assertEqual(
            self._trace(lambda: ops.mul(self._load("x"), self._load("x"))), ["x", "x"]
        )

    def test_constant_takes_a_slot(self) -> None:
        inx = self._trace(
            lambda: ops.truediv(ops.constant(1.0, torch.float16), self._load("x"))
        )
        self.assertEqual(len(inx), 2)
        self.assertTrue(inx[0].startswith("__const_"))
        self.assertEqual(inx[1], "x")

    def test_ternary_op(self) -> None:
        self.assertEqual(
            self._trace(
                lambda: ops.where(self._load("c"), self._load("a"), self._load("b"))
            ),
            ["c", "a", "b"],
        )

    def test_store_is_ignored(self) -> None:
        self.assertEqual(
            self._trace(lambda: ops.store("out", _I, ops.exp(self._load("x")))), ["x"]
        )

    def test_reduction(self) -> None:
        self.assertEqual(
            self._trace(
                lambda: ops.store_reduction(
                    "out",
                    _I,
                    ops.reduction(
                        torch.float16,
                        torch.float16,
                        BATCH_MATMUL_OP,
                        (self._load("x"), self._load("y")),
                    ),
                )
            ),
            ["x", "y"],
        )

    def test_reduction_same_buffer_twice(self) -> None:
        # batchmatmul(x, x): arg_index=1 must resolve to x too.
        self.assertEqual(
            self._trace(
                lambda: ops.reduction(
                    torch.float16,
                    torch.float16,
                    BATCH_MATMUL_OP,
                    (self._load("x"), self._load("x")),
                )
            ),
            ["x", "x"],
        )

    def test_skipped_argument_is_detected(self) -> None:
        # The check covers the first pair of entries too.
        tracer = ArgNameToIndexTracer()
        tracer.name2inx = {"a": [0], "b": [2]}
        with self.assertRaisesRegex(AssertionError, "Skipped argument"):
            tracer.get_inx2arg()

    def test_indirect_indexing(self) -> None:
        # The index is an indirect operand, not an operand of the body's op.
        tracer = ArgNameToIndexTracer()
        with V.set_ops_handler(tracer):
            idx = ops.indirect_indexing(self._load("idx"), 4)
            self.assertEqual(idx, padding._INDIRECT_INDEX_SYM)
        self.assertEqual(tracer.get_inx2arg(), [])
        self.assertEqual(tracer.indirect_operands, ["idx"])

    def test_several_index_tensors_are_mapped_in_call_order(self) -> None:
        # index_put with three index tensors: each indirect_indexing call has
        # its own ordinal, so none of them counts as an op taking operands.
        tracer = ArgNameToIndexTracer()
        with V.set_ops_handler(tracer):
            for name in ("i0", "i1", "i2"):
                ops.indirect_indexing(self._load(name), 8)
            ops.store("out", _I, self._load("v"))
        self.assertEqual(tracer.get_inx2arg(), [])
        self.assertEqual(tracer.indirect_operands, ["i0", "i1", "i2"])

    def test_gather_feeding_an_op_keeps_its_operand_positions(self) -> None:
        # exp(x[idx]): the index does not take exp's operand slot 0.
        tracer = ArgNameToIndexTracer()
        with V.set_ops_handler(tracer):
            ops.indirect_indexing(self._load("idx"), 4)
            ops.exp(self._load("x"))
        self.assertEqual(tracer.get_inx2arg(), ["x"])
        self.assertEqual(tracer.indirect_operands, ["idx"])

    def test_indirect_index_computed_by_an_op_is_refused(self) -> None:
        with self.assertRaisesRegex(Unsupported, "reads the result of another op"):
            self._trace(
                lambda: ops.indirect_indexing(
                    ops.add(self._load("a"), self._load("b")), 4
                )
            )

    def test_buffer_passed_as_kwarg_is_rejected(self) -> None:
        with self.assertRaisesRegex(AssertionError, "kwargs"):
            self._trace(lambda: ops.clamp(self._load("x"), min=self._load("y")))

    def test_nested_operand_is_refused(self) -> None:
        # truediv(a, to_dtype(b)): b is not truediv's operand, to_dtype's
        # result is, so arg_index=1 cannot name a buffer. split_multi_ops
        # leaves no such body; a fused one must not blame a.
        with self.assertRaisesRegex(Unsupported, "reads the result of another op"):
            self._trace(
                lambda: ops.truediv(
                    self._load("a"), ops.to_dtype(self._load("b"), torch.float16)
                )
            )

    def test_view_of_a_load_is_that_operand(self) -> None:
        # A same-width view reads the buffer's bits as another dtype: max
        # still blames the viewed buffer.
        self.assertEqual(
            self._trace(
                lambda: ops.reduction(
                    torch.float32,
                    torch.float32,
                    "max",
                    ops.to_dtype_bitcast(self._load("a"), torch.float32, torch.int32),
                )
            ),
            ["a"],
        )

    def test_view_between_widths_is_refused(self) -> None:
        # TODO: remove when _device_bits models views between widths.
        with self.assertRaisesRegex(Unsupported, "padding inference through a view"):
            self._trace(
                lambda: ops.reduction(
                    torch.float16,
                    torch.float16,
                    "max",
                    ops.to_dtype_bitcast(self._load("a"), torch.float16, torch.int32),
                )
            )

    def test_reduction_over_an_op_is_refused(self) -> None:
        # An int or bool sum lowers to reduction(to_dtype(load)).
        with self.assertRaisesRegex(Unsupported, "reads the result of another op"):
            self._trace(
                lambda: ops.reduction(
                    torch.int64,
                    torch.int64,
                    "sum",
                    ops.to_dtype(self._load("b"), torch.int64),
                )
            )

    def test_two_ops_taking_operands_are_refused(self) -> None:
        # exp(a) and truediv(b, c) both number their operands from 0, so
        # arg_index=1 would resolve to b, not to the divisor c.
        with self.assertRaisesRegex(Unsupported, "more than one op"):
            self._trace(
                lambda: (
                    ops.exp(self._load("a")),
                    ops.truediv(self._load("b"), self._load("c")),
                )
            )

    def test_index_expr_takes_a_slot(self) -> None:
        # truediv(index_expr, x): arg_index=1 must still resolve to x.
        inx = self._trace(
            lambda: ops.truediv(ops.index_expr(_I, torch.int32), self._load("x"))
        )
        self.assertEqual(len(inx), 2)
        self.assertTrue(inx[0].startswith("__leaf_"))
        self.assertEqual(inx[1], "x")


class TestArgIndexResolvedOnViolationOnly(unittest.TestCase):
    """trace_op maps operands to buffers only for an op that violates a domain."""

    def _compiled_ops_mapped(self, fn) -> list[str]:
        torch.compiler.reset()
        x = torch.rand(4, 100, dtype=torch.float16, device="spyre")
        y = torch.rand(4, 100, dtype=torch.float16, device="spyre") + 1
        with patch.object(padding, "inx2arg", wraps=padding.inx2arg) as mapped:
            torch.compile(fn, fullgraph=True, dynamic=False)(x, y)
        return [call.args[0].get_name() for call in mapped.call_args_list]

    def test_no_violation_maps_nothing(self) -> None:
        self.assertEqual(self._compiled_ops_mapped(lambda x, y: x + y), [])

    def test_violation_maps_its_op(self) -> None:
        # The divisor's padding is unknown, so realdiv rejects it.
        self.assertEqual(len(self._compiled_ops_mapped(lambda x, y: x / y)), 1)


# ---------------------------------------------------------------------------
# Hooks into CustomPreSchedulingPasses
# ---------------------------------------------------------------------------


class CustomPreSchedulingPassesWithCapture(CustomPreSchedulingPasses):
    """Subclass of CustomPreSchedulingPasses that captures the operations list
    after all built-in passes (including insert_bmm_padding) have run."""

    test_instance: Optional["TestInsertPaddingIR"] = None

    @classmethod
    def initialize(cls, test_instance: "TestInsertPaddingIR") -> None:
        cls.test_instance = test_instance

    @override
    def __call__(self, graph: GraphLowering) -> None:
        assert self.test_instance is not None
        super().__call__(graph)
        self.test_instance.captured_operations = list(graph.operations)
        self.test_instance.captured_name_to_buffer = dict(graph.name_to_buffer)
        # Reads must be traced while V.graph is live; record them per op here.
        self.test_instance.captured_read_names = {
            op.get_name(): {
                d.name for d in op.get_read_writes().reads if hasattr(d, "name")
            }
            for op in graph.operations
            if isinstance(op, ComputedBuffer)
        }


# ---------------------------------------------------------------------------
# Base test class
# ---------------------------------------------------------------------------


class TestInsertPaddingIR(unittest.TestCase):
    """IR-level structural tests for insert_bmm_padding.

    Each test compiles a small matmul function, captures the operations list
    after CustomPreSchedulingPasses finishes (which includes insert_bmm_padding),
    and asserts structural properties of the resulting operation sequence.
    """

    captured_operations: list[Operation] = []
    captured_name_to_buffer: dict[str, Any] = {}
    captured_read_names: dict[str, set[str]] = {}

    def setUp(self) -> None:
        torch.manual_seed(0xAFFE)
        self.patchers: list[Any] = []

        self.patchers.append(t_inductor_config.patch("force_disable_caches", True))
        self.patchers.append(ts_inductor_config.patch("sencores", 1))
        # These tests assert the exact op sequence insert_bmm_padding produces.
        # Clone-at-boundaries runs later in the same pass pipeline and can
        # insert an unrelated aten.clone ComputedBuffer for a graph input read
        # by both the padding copy op and the matmul -- disable it here (in
        # both the allocator and utils bindings) so the captured ops reflect
        # only insert_bmm_padding's own output. tearDown's loop restores both
        # via the same patchers list as everything else here.
        self.patchers.extend(
            patch.object(mod, "clone_at_graph_boundaries", lambda: False)
            for mod in (allocator, scratchpad_utils)
        )

        CustomPreSchedulingPassesWithCapture.initialize(self)
        self.patchers.append(
            patch.object(
                passes,
                "CustomPreSchedulingPasses",
                CustomPreSchedulingPassesWithCapture,
            )
        )

        for p in self.patchers:
            p.__enter__()

        torch.compiler.reset()

    def tearDown(self) -> None:
        for p in self.patchers:
            p.__exit__(None, None, None)
        torch.compiler.reset()

    def compile_and_capture(
        self,
        fn: Callable[[Unpack[Ts]], torch.Tensor],
        args: tuple[Unpack[Ts]],
    ) -> list[Operation]:
        """Compile ``fn`` with the given Spyre-device args and return the
        captured operations list after CustomPreSchedulingPasses."""
        self.captured_operations = []
        compiled = torch.compile(fn, fullgraph=True)
        compiled(*args)
        return self.captured_operations

    def compile_and_run(
        self,
        fn: Callable[[Unpack[Ts]], torch.Tensor],
        args: tuple[Unpack[Ts]],
    ) -> tuple[list[Operation], torch.Tensor]:
        """Compile ``fn`` once, capture IR operations, and return (ops, result)."""
        self.captured_operations = []
        compiled = torch.compile(fn, fullgraph=True)
        result = compiled(*args)
        return self.captured_operations, result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _matmul_ops(operations: list[Operation]) -> list[ComputedBuffer]:
        """Return all ComputedBuffer operations with BATCH_MATMUL_OP reduction type."""
        result = []
        for op in operations:
            if not isinstance(op, ComputedBuffer):
                continue
            data = op.data
            if isinstance(data, Reduction) and data.reduction_type == BATCH_MATMUL_OP:
                result.append(op)
        return result

    @staticmethod
    def _ops_before(
        operations: list[Operation], target: ComputedBuffer
    ) -> list[Operation]:
        """Return all operations that appear before ``target`` in the list."""
        idx = operations.index(target)
        return operations[:idx]

    @staticmethod
    def _padded_buf_ops(operations: list[Operation]) -> list[ComputedBuffer]:
        """Return ComputedBuffer operations whose origin_node.target is aten.constant_pad_nd."""
        padded_buf_ops = []
        aten_op = torch.ops.aten.constant_pad_nd.default
        for op in operations:
            if isinstance(op, ComputedBuffer):
                if getattr(getattr(op, "origin_node", None), "target", None) == aten_op:
                    padded_buf_ops.append(op)
        return padded_buf_ops

    @staticmethod
    def _restickify_ops(operations: list[Operation]) -> list[ComputedBuffer]:
        """Return ComputedBuffer operations whose origin_node.target is spyre.restickify."""
        restickify_op = torch.ops.spyre.restickify.default
        return [
            op
            for op in operations
            if isinstance(op, ComputedBuffer)
            and getattr(getattr(op, "origin_node", None), "target", None)
            == restickify_op
        ]

    @staticmethod
    def _constant_ops(ops: list[Operation]) -> list[SpyreConstantFallback]:
        """Return SpyreConstantFallback ops (fill-value constants for padding)."""
        return [op for op in ops if isinstance(op, SpyreConstantFallback)]

    def _assert_constant_pad_nd_ops(self, ops: list[Operation]) -> None:
        """Assert the constant_pad_nd 4-op pattern."""

        # Expected 4 operations (all with FixedTiledLayout):
        # 1. ComputedBuffer: output buffer allocation
        # 2. SpyreConstantFallback: padding fill constant
        # 3. ComputedBuffer: fill padding region (reads constant, writes output)
        # 4. ComputedBuffer: copy input data (reads input, writes output)

        self.assertEqual(len(ops), 4, f"Expected 4 ops, got {len(ops)}")

        for op in ops:
            self.assertTrue(
                isinstance(op.get_layout(), FixedTiledLayout),
                f"{type(op).__name__} should have FixedTiledLayout",
            )

        computed_buffer_ops = [op for op in ops if isinstance(op, ComputedBuffer)]
        self.assertEqual(len(computed_buffer_ops), 3, "Expected 3 computed buffers")

        padded_buf_ops = next(iter(self._padded_buf_ops(computed_buffer_ops)), None)
        self.assertIsNotNone(padded_buf_ops, "Expected 1 output buffer")

        constant_op = next(iter(self._constant_ops(ops)), None)
        self.assertIsNotNone(constant_op, "Expected 1 constant buffer")

        mutation_ops = [op for op in computed_buffer_ops if op is not padded_buf_ops]
        self.assertEqual(len(mutation_ops), 2, "Expected 2 mutation ops")

        # Verify dependencies (mutation ops write to output buffer):
        # - Fill padding region: reads constant, writes output
        # - Copy input data: reads input, writes output

        for op in ops:
            self.assertTrue(
                padded_buf_ops.origin_node in op.origins,
                f"{op.name} origins should contain {padded_buf_ops.origin_node}",
            )
        for op in mutation_ops:
            self.assertTrue(
                op.get_layout() == padded_buf_ops.get_layout(),
                f"Mutation op {op.name} should have same layout as output buffer {padded_buf_ops.name}",
            )
        self.assertTrue(
            any(constant_op.name in op.get_read_names() for op in mutation_ops),
            "One mutation op should read from constant buffer",
        )
        self.assertTrue(
            any("arg" in name for op in mutation_ops for name in op.get_read_names()),
            "One mutation op should read from input buffer",
        )

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    def test_mm_unaligned_k_pads(self) -> None:
        """2D mm with K=67 (unaligned) — only y is padded before the matmul.

        x is untouched; reduction_ranges stays at K=67.
        y gets 2 overwrites (fill + copy).
        """
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        # 67 is not a multiple of stick_size (64), so padding should occur.
        assert 67 % stick_size != 0

        x_cpu = torch.randn(55, 67, dtype=dtype)
        w_cpu = torch.randn(67, 128, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return x @ w

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1, "Expected exactly one matmul op")
        mm = matmuls[0]

        # reduction_ranges stays at K (not K_padded): the K→K_padded extension
        # happens at SDSC codegen time, not in the IR.
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        k_actual = int(reduction.reduction_ranges[0])
        self.assertEqual(
            k_actual,
            67,
            f"reduction_ranges should stay at K=67, got {k_actual}",
        )

        # 2 overwrite ops before the matmul: fill + copy for y only (x untouched).
        ops_before = self._ops_before(ops, mm)
        self._assert_constant_pad_nd_ops(ops_before)

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_mm_aligned_k_no_padding(self) -> None:
        """2D mm with K=128 (aligned) — no padding ops inserted."""
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 128 % stick_size == 0

        x_cpu = torch.randn(55, 128, dtype=dtype)
        w_cpu = torch.randn(128, 64, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return x @ w

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1, "Expected exactly one matmul op")
        mm = matmuls[0]

        # reduction_ranges should remain K=128.
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        k_actual = int(reduction.reduction_ranges[0])
        self.assertEqual(k_actual, 128, f"K should stay 128, got {k_actual}")

        # No overwrite ops should appear before the matmul.
        ops_before = self._ops_before(ops, mm)
        self.assertEqual(len(ops_before), 0, "Expected no padding ops for aligned K")

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_bmm_3d_unaligned_k_pads(self) -> None:
        """3D bmm (B,M,K)×(B,K,N) with K=67 — only y is padded before bmm."""
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 67 % stick_size != 0

        x_cpu = torch.randn(2, 55, 67, dtype=dtype)
        w_cpu = torch.randn(2, 67, 128, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return torch.bmm(x, w)

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1, "Expected exactly one batched matmul op")
        mm = matmuls[0]

        # reduction_ranges stays at K.
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        self.assertEqual(int(reduction.reduction_ranges[0]), 67)

        ops_before = self._ops_before(ops, mm)
        self._assert_constant_pad_nd_ops(ops_before)

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_bmm_3d_2d_unaligned_k_pads(self) -> None:
        """3D×2D bmm: (B,M,K)×(K,N) with K=67 — only y is padded."""
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 67 % stick_size != 0

        x_cpu = torch.randn(2, 55, 67, dtype=dtype)
        w_cpu = torch.randn(67, 128, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return x @ w

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1)
        mm = matmuls[0]

        # reduction_ranges stays at K.
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        self.assertEqual(int(reduction.reduction_ranges[0]), 67)

        ops_before = self._ops_before(ops, mm)
        self._assert_constant_pad_nd_ops(ops_before)

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_matmul_4d_unaligned_k_pads(self) -> None:
        """4D matmul (B,H,M,K)×(B,H,K,N) with K=67 — only y is padded."""
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 67 % stick_size != 0

        x_cpu = torch.randn(2, 3, 55, 67, dtype=dtype)
        w_cpu = torch.randn(2, 3, 67, 128, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return x @ w

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1)
        mm = matmuls[0]

        # reduction_ranges stays at K.
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        self.assertEqual(int(reduction.reduction_ranges[0]), 67)

        ops_before = self._ops_before(ops, mm)
        self._assert_constant_pad_nd_ops(ops_before)

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_einsum_mk_kn_mn_pads(self) -> None:
        """einsum('mk,kn->mn') with K=67 — y is padded; reduction_ranges stays at K."""
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 67 % stick_size != 0

        x_cpu = torch.randn(55, 67, dtype=dtype)
        w_cpu = torch.randn(67, 128, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return torch.einsum("mk,kn->mn", x, w)

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1)
        mm = matmuls[0]

        # reduction_ranges stays at K=67.
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        self.assertEqual(int(reduction.reduction_ranges[0]), 67)

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_padding_constants_deduped(self) -> None:
        """Two matmuls with the same shapes yield exactly one spyre.constant after dedup.

        Both matmuls pad only y with fill_value=0.0 at the same dtype, so two
        spyre.constant FX nodes are created (one per pad sequence) and lowered to two
        SpyreConstantFallback IR ops.  dedup_and_promote_constants then merges them into
        one canonical constant and moves it to the head of operations.
        """
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 67 % stick_size != 0

        x_cpu = torch.randn(2, 55, 67, dtype=dtype)
        w1_cpu = torch.randn(2, 67, 128, dtype=dtype)
        w2_cpu = torch.randn(2, 67, 128, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w1 = w1_cpu.to(device="spyre")
        w2 = w2_cpu.to(device="spyre")

        def fn(x, w1, w2):
            return torch.bmm(x, w1) + torch.bmm(x, w2)

        ops, result = self.compile_and_run(fn, (x, w1, w2))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 2, "Expected 2 matmul ops")

        # dedup_and_promote_constants merges all (0.0, fp16, spyre) constants into one.
        constant_ops = self._constant_ops(ops)
        self.assertEqual(
            len(constant_ops),
            1,
            f"Expected 1 spyre.constant after IR dedup, got {len(constant_ops)}",
        )

        # The surviving constant must be at the head of operations.
        self.assertIs(
            ops[0],
            constant_ops[0],
            "Expected the surviving spyre.constant to be the first operation",
        )

        torch.testing.assert_close(
            fn(x_cpu, w1_cpu, w2_cpu), result.cpu(), atol=0.1, rtol=0.1
        )

    def test_origin_node_set_on_rebuilt_matmul(self) -> None:
        """Rebuilt matmul ComputedBuffer retains origin_node from the original.

        This is required by LX planning (scratchpad.py:298) which accesses
        op.origin_node.target._opname directly.
        """
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 67 % stick_size != 0

        x_cpu = torch.randn(55, 67, dtype=dtype)
        w_cpu = torch.randn(67, 128, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return x @ w

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1)
        mm = matmuls[0]

        self.assertIsNotNone(
            mm.origin_node,
            "origin_node should not be None after _rebuild_matmul",
        )

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_padded_buffer_sizes_y_only(self) -> None:
        """Only y is padded; x is untouched.  y_padded has host size [B, K_padded, N].

        For the 3D bmm shape [B=2, K=67, N=128]: SpyreTensorLayout for
        [B, K_padded, N] sticked on N lays out device dims as
        [K_padded, N_sticks, B, stick_size], so device_size[-4] == K_padded.

        Exactly one padded buffer op appears before the matmul.
        """

        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 67 % stick_size != 0

        B, M, K, N = 2, 55, 67, 128
        k_padded = ((K + stick_size - 1) // stick_size) * stick_size

        x_cpu = torch.randn(B, M, K, dtype=dtype)
        w_cpu = torch.randn(B, K, N, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return torch.bmm(x, w)

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1)
        mm = matmuls[0]

        ops_before = self._ops_before(ops, mm)

        padded_buf_ops = self._padded_buf_ops(ops_before)
        # Only y is padded — exactly one padded buffer.
        self.assertEqual(
            len(padded_buf_ops),
            1,
            f"Expected 1 padded buffer (y only), found {len(padded_buf_ops)}: "
            f"{[[int(s) for s in op.get_size()] for op in padded_buf_ops]}",
        )

        y_padded_buf_ops = padded_buf_ops[0]

        # y_padded's host size is [B, K_padded, N]: lower_pad_sequence builds it at the
        # padded shape and no host-downgrade is applied.  The IR iteration space (via
        # reduction_ranges) stays at K; only the buffer allocation is K_padded.
        host_size = [int(s) for s in y_padded_buf_ops.get_size()]
        self.assertEqual(
            host_size,
            [B, k_padded, N],
            f"y_padded host size should be [B,k_padded,N]=[{B},{k_padded},{N}], "
            f"got {host_size}",
        )

        # y's device_layout.device_size must reflect K_padded in the K-row device dim.
        # For [B, K_padded, N] sticked on N: device_size = [K_padded, N_sticks, B, stick_size].
        # K_padded sits at device_size[-4] (index -stride_idx-2 with stride_idx=2 for K).
        layout = y_padded_buf_ops.get_layout()
        self.assertIsInstance(layout, FixedTiledLayout)
        assert isinstance(layout, FixedTiledLayout)
        dev_size = list(layout.device_layout.device_size)
        self.assertEqual(
            dev_size[-4],
            k_padded,
            f"y device_size[-4] should be K_padded={k_padded}, "
            f"got {dev_size[-4]}; full device_size={dev_size}",
        )

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_padded_buffer_preserves_stick_dimension(self) -> None:
        """y's padded buffer preserves the original within-stick stride.

        ``lower_pad_sequence`` constructs the padded buffer's ``SpyreTensorLayout``
        from the padded host size/stride so that ``device_coordinates[-1]`` (the
        stick coordinate expression) is identical for both the original and padded
        buffers.  Concretely, ``stride_map[-1]`` must be 1 for the padded buffer.

        y is sticked on N (the output dim), which is contiguous, so
        ``stride_map[-1] == 1``.  The test catches a regression that confused the
        stick dim (e.g. producing ``stride_map[-1] == K_padded`` from a default
        layout with the wrong dim_order).
        """

        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        assert 67 % stick_size != 0

        def make_args(*shapes):
            cpu = tuple(torch.randn(*s, dtype=dtype) for s in shapes)
            dev = tuple(t.to(device="spyre") for t in cpu)
            return cpu, dev

        cpu0, dev0 = make_args((55, 67), (67, 128))
        cpu1, dev1 = make_args((2, 55, 67), (2, 67, 128))
        cpu2, dev2 = make_args((55, 67), (67, 128))

        cases: list[tuple[str, Callable[..., torch.Tensor], tuple, tuple]] = [
            ("mm [55,67]x[67,128]", lambda x, w: x @ w, dev0, cpu0),
            ("bmm [2,55,67]x[2,67,128]", lambda x, w: torch.bmm(x, w), dev1, cpu1),
            (
                "einsum mk,kn->mn [55,67]x[67,128]",
                lambda x, w: torch.einsum("mk,kn->mn", x, w),
                dev2,
                cpu2,
            ),
        ]

        for name, fn, args, cpu_args in cases:
            with self.subTest(case=name):
                ops, result = self.compile_and_run(fn, args)
                matmuls = self._matmul_ops(ops)
                self.assertEqual(len(matmuls), 1, f"{name}: expected 1 matmul")
                mm = matmuls[0]
                ops_before = self._ops_before(ops, mm)

                padded_buf_ops = self._padded_buf_ops(ops_before)
                self.assertEqual(
                    len(padded_buf_ops),
                    1,
                    f"{name}: expected exactly 1 padded buffer (y only)",
                )

                for op in padded_buf_ops:
                    layout = op.get_layout()
                    self.assertIsInstance(
                        layout,
                        FixedTiledLayout,
                        f"{name}: padded buffer has wrong layout type {type(layout)}",
                    )
                    sm_last = int(list(layout.device_layout.stride_map)[-1])
                    self.assertEqual(
                        sm_last,
                        1,
                        f"{name}: padded buffer stride_map[-1]={sm_last}, "
                        f"expected 1 (within-stick dim is contiguous); "
                        f"size={[int(s) for s in op.get_size()]}",
                    )

                torch.testing.assert_close(
                    fn(*cpu_args), result.cpu(), atol=0.1, rtol=0.1
                )

    def test_mm_square_unaligned_k_pads_y_only(self) -> None:
        """Square mm (M==K==N) with unaligned K — only y is padded, not x.

        Verifies that x/y identification works correctly when both inputs
        have the same shape (M==K==N).
        """
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        K = 67
        assert K % stick_size != 0

        x_cpu = torch.randn(K, K, dtype=dtype)
        w_cpu = torch.randn(K, K, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return x @ w

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1)
        mm = matmuls[0]
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        self.assertEqual(int(reduction.reduction_ranges[0]), K)
        ops_before = self._ops_before(ops, mm)
        self._assert_constant_pad_nd_ops(ops_before)
        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_4d_matmul_xt_restickify_pads_y(self) -> None:
        """4D matmul where x is transposed (forcing restickify) and K is unaligned.

        x is stored as [B, H, K, M] and transposed to [B, H, M, K] for the
        matmul.  Restickify reorders x's device dims; insert_bmm_padding must
        preserve the original inner_fn's x loader unchanged so work_division
        sees valid device coordinates.  Regression test for that fix.
        """
        dtype = torch.float16
        B, H, M, K, N = 12, 32, 256, 4, 128

        x_cpu = torch.randn(B, H, K, M, dtype=dtype) * 0.01
        y_cpu = torch.randn(B, H, K, N, dtype=dtype) * 0.01
        x = x_cpu.to(device="spyre")
        y = y_cpu.to(device="spyre")

        def fn(x, y):
            return torch.matmul(x.transpose(-1, -2), y)

        ops, result = self.compile_and_run(fn, (x, y))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1, "Expected exactly one matmul op")
        mm = matmuls[0]
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        self.assertEqual(int(reduction.reduction_ranges[0]), K)
        # ops_before contains a restickify op for x in addition to the 4-op
        # padding sequence for y, so _assert_constant_pad_nd_ops (which expects
        # exactly 4 ops) cannot be used here.  Correctness is verified by assert_close.
        torch.testing.assert_close(fn(x_cpu, y_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_bmm_invariant_y_unaligned_k_pads_for_each_tile(self) -> None:
        """A loop-invariant weight with unaligned K inside a for_each_tile body.

        x is [E, M, K=67] tiled over E and w is a loop-invariant [K, N].  The
        padding ops for w join the loop group, but must not inherit the
        matmul's per-trip read advance: that record is positional in the
        matmul's reads (the tiled x), so on the pad ops it advanced the read of
        the invariant w and corrupted the padded copy on every trip after the
        first, leaving ~64% of the result wrong (#5440).
        """
        dtype = torch.float16
        E, M, K, N = 3, 64, 67, 128
        assert K % get_elem_in_stick(dtype) != 0

        x_cpu = torch.randn(E, M, K, dtype=dtype)
        w_cpu = torch.randn(K, N, dtype=dtype)

        def fn(x, w):
            def body(_, ops):
                x_tile, w_whole = ops
                return None, torch.matmul(x_tile, w_whole)

            return for_each_tile(body, (x, w), dims=(0, None), tile_size=1, out_dim=0)[
                1
            ]

        _, result = self.compile_and_run(fn, (x_cpu.to("spyre"), w_cpu.to("spyre")))
        torch.testing.assert_close(
            torch.matmul(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1
        )

    def test_linear_invariant_weight_unaligned_k_pads_for_each_tile(self) -> None:
        """An ``nn.Linear`` weight ``[N, K]`` with unaligned K, loop-invariant.

        The same padding-op bug as the ``x @ w`` case above, on the most common
        weight pattern: the weight is stored ``[N, K]``, padded, and restickified
        for the matmul, all inside the loop group.  Over 70% of the result was
        wrong before the padding ops stopped inheriting the matmul's read advance
        (#5440).
        """
        import torch.nn.functional as F

        dtype = torch.float16
        E, M, K, N = 3, 64, 67, 128
        assert K % get_elem_in_stick(dtype) != 0

        generator = torch.Generator().manual_seed(0)
        x_cpu = torch.randn(E, M, K, dtype=dtype, generator=generator)
        w_cpu = torch.randn(N, K, dtype=dtype, generator=generator)

        def fn(x, w):
            def body(_, ops):
                x_tile, w_whole = ops
                return None, F.linear(x_tile, w_whole)

            return for_each_tile(body, (x, w), dims=(0, None), tile_size=1, out_dim=0)[
                1
            ]

        _, result = self.compile_and_run(fn, (x_cpu.to("spyre"), w_cpu.to("spyre")))
        torch.testing.assert_close(
            F.linear(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1
        )

    def test_tiled_expert_weight_unaligned_k_pads_for_each_tile(self) -> None:
        """A per-expert weight ``[E, K, N]`` tiled with x, with unaligned K.

        Padding K to the stick boundary grows the per-expert stride of the weight
        (67 * 128 to 128 * 128).  The per-trip step ``splice_while_loops`` stamped
        before padding still held the unpadded stride, so every trip after the
        first read the wrong place and the device faulted (#5573).  At K=64 there
        is no padding and it was always correct.
        """
        dtype = torch.float16
        E, M, K, N = 4, 64, 67, 128
        assert K % get_elem_in_stick(dtype) != 0

        generator = torch.Generator().manual_seed(0)
        x_cpu = torch.randn(E, M, K, dtype=dtype, generator=generator)
        w_cpu = torch.randn(E, K, N, dtype=dtype, generator=generator)

        def fn(x, w):
            def body(_, ops):
                return None, torch.matmul(ops[0], ops[1])

            return for_each_tile(body, (x, w), dims=(0, 0), tile_size=1, out_dim=0)[1]

        _, result = self.compile_and_run(fn, (x_cpu.to("spyre"), w_cpu.to("spyre")))
        torch.testing.assert_close(
            torch.matmul(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1
        )

    def test_tiled_transposed_expert_weight_unaligned_k_pads_for_each_tile(
        self,
    ) -> None:
        """A per-expert weight stored ``[E, N, K]`` and used transposed, K unaligned.

        The same stale per-trip step as the ``[E, K, N]`` case, on a weight whose K
        is its innermost dim, so the padded buffer's per-expert stride and the
        within-expert strides all differ from the unpadded ones.  It returned NaN
        for about 70% of the result before the step was re-strided (#5573).
        """
        dtype = torch.float16
        E, M, K, N = 4, 64, 67, 128
        assert K % get_elem_in_stick(dtype) != 0

        generator = torch.Generator().manual_seed(0)
        x_cpu = torch.randn(E, M, K, dtype=dtype, generator=generator)
        w_cpu = torch.randn(E, N, K, dtype=dtype, generator=generator)

        def fn(x, w):
            def body(_, ops):
                return None, torch.matmul(ops[0], ops[1].transpose(-1, -2))

            return for_each_tile(body, (x, w), dims=(0, 0), tile_size=1, out_dim=0)[1]

        _, result = self.compile_and_run(fn, (x_cpu.to("spyre"), w_cpu.to("spyre")))
        expected = torch.einsum("emk,enk->emn", x_cpu.float(), w_cpu.float())
        torch.testing.assert_close(expected, result.cpu().float(), atol=0.1, rtol=0.1)

    def test_matmul_transposed_tile_view_restickify_pads_for_each_tile(
        self,
    ) -> None:
        """A matmul on a transposed, batch-collapsed view of a for_each_tile tile.

        ``t.reshape(...).transpose(1, 2)`` makes one matmul operand a restickify
        whose own input resolves to a plain graph-input read (no producer
        ComputedBuffer), so insert_restickify_padding clones it to pad the read
        window.  That clone's value never varies by trip, but it was being placed
        next to its loop-local consumer -- inside the loop body -- with no loop
        membership recorded, and LoopSchedulerNode._check_members correctly
        refused to compile it (#6484).
        """
        dtype = torch.float16
        tiles, tile_size, H, S, D = 2, 4, 32, 11, 256

        x_cpu = torch.randn(tiles * tile_size, H, S * D, dtype=dtype)

        def body(t: torch.Tensor) -> torch.Tensor:
            q = t.reshape(tile_size, H, S, D).transpose(1, 2)
            return torch.matmul(q, q.transpose(-1, -2))

        def fn(x: torch.Tensor) -> torch.Tensor:
            def tile_body(_, ops):
                return None, body(ops[0])

            return for_each_tile(
                tile_body, (x,), dims=(0,), tile_size=tile_size, out_dim=0
            )[1]

        _, result = self.compile_and_run(fn, (x_cpu.to("spyre"),))
        ref = torch.cat(
            [
                body(x_cpu[i : i + tile_size])
                for i in range(0, tiles * tile_size, tile_size)
            ],
            dim=0,
        )
        torch.testing.assert_close(ref, result.cpu(), atol=0.1, rtol=0.1)

    def test_padded_read_step_shared_by_two_dims_is_rejected(self) -> None:
        """A per-trip step that two non-trivial dims of y could own is an error.

        The step is a stride of y's layout; when two dims of size above one share
        it, there is no telling which one the loop walks, and re-striding the
        wrong one would read the wrong place after the first trip.  It must raise
        rather than leave the unpadded step in place (#5573).
        """
        from torch_spyre._inductor.padding import restride_loop_step

        # Two dims of size 2 and 3 share stride 4 (an overlapping view).
        with self.assertRaisesRegex(Unsupported, "cannot tell which dim"):
            restride_loop_step(4, [2, 3, 5], [4, 4, 1], [24, 8, 1], "y")

    def test_transposed_y_unaligned_k_pads_rows_of_a_kn_copy(self) -> None:
        """``x @ w.t()`` with unaligned K -- the ``nn.Linear`` weight pattern.

        The weight is stored ``[N, K]`` with K innermost. Padding it in place
        would pad K inside the stick, and the copy of its K elements rounds up
        to whole sticks, carrying the weight's padding lanes over the zero
        fill. The pass pads a row-major ``[K, N]`` copy of what the matmul
        reads instead: K pads by whole rows, and the matmul reads the padded
        buffer directly, N in the stick, with no restickify of it (issue
        #4208).
        """
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        M, K, N = 64, 784, 512
        assert K % stick_size != 0

        x_cpu = torch.randn(M, K, dtype=dtype)
        w_cpu = torch.randn(N, K, dtype=dtype)
        x = x_cpu.to(device="spyre")
        w = w_cpu.to(device="spyre")

        def fn(x, w):
            return x @ w.t()

        ops, result = self.compile_and_run(fn, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1)
        mm = matmuls[0]
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        self.assertEqual(int(reduction.reduction_ranges[0]), K)

        ops_before = self._ops_before(ops, mm)
        padded = self._padded_buf_ops(ops_before)
        self.assertEqual(len(padded), 1, "expected exactly one padded buffer")
        padded_buf = padded[0]
        self.assertEqual(
            [int(s) for s in padded_buf.get_size()],
            [K + stick_size - K % stick_size, N],
            "y is padded along its K dim, in the matmul's [K, N] order",
        )
        self.assertEqual(
            [int(s) for s in padded_buf.get_stride()],
            [N, 1],
            "the padded copy is row-major, so N is its stick",
        )
        self.assertIn(
            padded_buf.get_name(),
            self.captured_read_names[mm.get_name()],
            "the matmul must read the padded buffer directly",
        )
        self.assertFalse(
            [
                r
                for r in self._restickify_ops(ops_before)
                if padded_buf.get_name() in self.captured_read_names[r.get_name()]
            ],
            "the padded buffer already has N in the stick: no restickify of it",
        )

        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.5, rtol=0.05)

    def _assert_pads_y_operand(
        self, ops: list[Operation], k: int, padded_size: list[int]
    ) -> None:
        """One matmul over K, reading one padded copy of y at ``padded_size``."""
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1, "Expected exactly one matmul op")
        mm = matmuls[0]
        reduction = mm.data
        assert isinstance(reduction, Reduction)
        self.assertEqual(int(reduction.reduction_ranges[0]), k)
        padded = self._padded_buf_ops(self._ops_before(ops, mm))
        self.assertEqual(len(padded), 1, "expected exactly one padded buffer")
        self.assertEqual(
            [int(s) for s in padded[0].get_size()],
            padded_size,
            "y is padded along its K in the operand's own shape",
        )
        self.assertIn(
            padded[0].get_name(),
            self.captured_read_names[mm.get_name()],
            "the matmul must read the padded copy of y",
        )

    def test_y_view_folding_k_into_one_buffer_dim_pads_the_operand(self) -> None:
        """y is ``b.view(B, G, N)`` of a ``[B, G * N]`` buffer, with K = G unaligned.

        The view puts K inside one host dim of the buffer (coordinate ``n + N * k``),
        so that dim is not K and cannot be padded to K_padded in place: it would be
        "padded" from G * N down to K_padded.  The pass pads a copy of the operand
        as the matmul reads it, ``[B, K_padded, N]``.
        """
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        B, H, G, N = 4, 16, 2, 128
        assert G % stick_size != 0

        e_cpu = torch.zeros(H, G, dtype=dtype)
        e_cpu[torch.arange(H), torch.arange(H) // (H // G)] = 1
        b_cpu = torch.randn(B, G * N, dtype=dtype)

        def fn(e, b):
            return torch.matmul(e, torch.nn.functional.silu(b).view(B, G, N))

        ops, result = self.compile_and_run(fn, (e_cpu.to("spyre"), b_cpu.to("spyre")))
        self._assert_pads_y_operand(ops, G, [B, stick_size, N])
        # The one-hot e copies one fp16 SiLU value into each output element.
        expected = fn(e_cpu.float(), b_cpu.float())
        torch.testing.assert_close(result.cpu().float(), expected, atol=1e-2, rtol=1e-2)

    def test_y_view_of_a_slice_folding_k_pads_the_operand(self) -> None:
        """As above, with y a slice of a wider buffer: the ``B`` part of an in_proj's
        ``[x | B | C]`` output.  K's coordinate also carries the slice offset
        (``n + N * k + INNER``).
        """
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        B, H, G, N, INNER = 4, 16, 2, 128, 1024
        e_cpu = torch.zeros(H, G, dtype=dtype)
        e_cpu[torch.arange(H), torch.arange(H) // (H // G)] = 1
        xbc_cpu = torch.randn(B, INNER + 2 * G * N, dtype=dtype)

        def fn(e, xbc):
            _, b, _ = torch.nn.functional.silu(xbc).split([INNER, G * N, G * N], -1)
            return torch.matmul(e, b.view(B, G, N))

        ops, result = self.compile_and_run(fn, (e_cpu.to("spyre"), xbc_cpu.to("spyre")))
        self._assert_pads_y_operand(ops, G, [B, stick_size, N])
        expected = fn(e_cpu.float(), xbc_cpu.float())
        torch.testing.assert_close(result.cpu().float(), expected, atol=1e-2, rtol=1e-2)

    def test_y_slice_along_k_pads_only_the_slice(self) -> None:
        """``x @ w[:K]`` reads K rows of a weight with more than K_padded rows.

        K's coordinate is K's own, but its host dim holds R > K_padded rows, so
        padding that dim to K_padded would shrink it.  The pass pads a copy of the
        ``[K, N]`` slice instead.
        """
        dtype = torch.float16
        stick_size = get_elem_in_stick(dtype)
        M, K, R, N = 55, 67, 200, 128
        k_padded = K + stick_size - K % stick_size
        assert K % stick_size != 0 and R > k_padded

        x_cpu = torch.randn(M, K, dtype=dtype)
        w_cpu = torch.randn(R, N, dtype=dtype)

        def fn(x, w):
            return x @ w[:K]

        ops, result = self.compile_and_run(fn, (x_cpu.to("spyre"), w_cpu.to("spyre")))
        self._assert_pads_y_operand(ops, K, [k_padded, N])
        torch.testing.assert_close(fn(x_cpu, w_cpu), result.cpu(), atol=0.1, rtol=0.1)

    def test_linear_unaligned_in_features(self) -> None:
        """``F.linear`` (bias included) compiles and is correct for unaligned
        ``in_features`` -- e.g. ``nn.Linear(28 * 28, 512)`` (issue #4208)."""
        dtype = torch.float16
        M, K, N = 32, 28 * 28, 512
        x_cpu = torch.randn(M, K, dtype=dtype)
        w_cpu = torch.randn(N, K, dtype=dtype) * 0.05
        b_cpu = torch.randn(N, dtype=dtype)
        args = tuple(t.to(device="spyre") for t in (x_cpu, w_cpu, b_cpu))

        def fn(x, w, b):
            return torch.nn.functional.linear(x, w, b)

        ops, result = self.compile_and_run(fn, args)
        self.assertEqual(len(self._matmul_ops(ops)), 1)
        self.assertEqual(len(self._padded_buf_ops(ops)), 1)
        torch.testing.assert_close(
            fn(x_cpu, w_cpu, b_cpu), result.cpu(), atol=0.5, rtol=0.05
        )

    def test_rebuilt_matmul_is_registered_in_graph(self) -> None:
        """The matmul ``insert_bmm_padding`` rebuilds must be the object the graph
        registry returns for its name.

        Layout selection runs after padding and commits its choice through
        ``V.graph.get_buffer(name)``; a stale registry entry would receive the
        committed layout while the live op in ``operations`` got none.
        """
        dtype = torch.float16
        x = torch.randn(55, 67, dtype=dtype).to(device="spyre")
        w = torch.randn(67, 128, dtype=dtype).to(device="spyre")

        ops = self.compile_and_capture(lambda x, w: x @ w, (x, w))
        matmuls = self._matmul_ops(ops)
        self.assertEqual(len(matmuls), 1)
        mm = matmuls[0]
        self.assertIs(self.captured_name_to_buffer[mm.get_name()], mm)
        for op in ops:
            if isinstance(op, ComputedBuffer):
                self.assertIs(self.captured_name_to_buffer[op.get_name()], op)


class TestLowerPadSequenceBroadcastDim(unittest.TestCase):
    """White-box tests for ``lower_pad_sequence``'s host-stride ranking.

    A buffer can carry a broadcast dim -- stride 0, size > 1 -- alongside a
    dim that needs stick-boundary padding (an uncompacted-rank copy leaves
    absent/broadcast dims at stride 0).  ``lower_pad_sequence`` ranks the padded buffer's host dims
    by the source buffer's raw host stride to preserve fastest/slowest
    ordering; ranking a stride-0 broadcast dim by that raw value put it
    first (0 sorts smallest) and handed it a real nonzero stride, corrupting
    addressing for a dimension that must stay stride 0.

    These tests call ``lower_pad_sequence`` directly against a hand-built
    ``InputBuffer`` (the pre-stickification path used by
    ``insert_bmm_padding``, mirroring ``coarse_tile.py``'s own FX-node-free
    ``arg_buf`` call convention), independent of any end-to-end
    coarse-tiling or SDPA compilation -- exercising the bug's structural
    precondition directly rather than reproducing it through a full
    ``torch.compile`` call.
    """

    def setUp(self) -> None:
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()

    def tearDown(self) -> None:
        self._graph_ctx.__exit__(None, None, None)

    def test_broadcast_dim_kept_at_stride_zero_when_padding_adjacent_dim(
        self,
    ) -> None:
        """A stride-0, size>1 dim must stay stride 0 in the padded buffer.

        arg_buf mirrors a coarse-tile read-copy of V broadcast across 4 head
        tiles (dim 0, stride 0, size 4), with a real row dim (dim 1, size
        64, stride 32) and a K dim (dim 2, size 13, unaligned) padded to 32.
        """
        from torch_spyre._inductor.pass_utils import lower_pad_sequence

        device = torch.device("cpu")
        dtype = torch.float16

        arg_buf = InputBuffer(
            name="arg0",
            layout=FixedLayout(device, dtype, [4, 64, 13], [0, 1, 32]),
        )
        V.graph.name_to_buffer["arg0"] = arg_buf
        V.graph.graph_inputs["arg0"] = arg_buf
        insert_before = next(iter(V.graph.graph.nodes))

        padded_buf, _new_ops = lower_pad_sequence(
            arg_fx_node=None,
            padded_size=[4, 64, 32],
            device=device,
            dtype=dtype,
            dim=2,
            insert_before=insert_before,
            orig_stl=None,
            fill_value=0.0,
            arg_buf=arg_buf,
        )

        size = [int(s) for s in padded_buf.get_size()]
        stride = [int(s) for s in padded_buf.get_stride()]
        self.assertEqual(size, [4, 64, 32])
        self.assertEqual(
            stride[0],
            0,
            f"broadcast dim (size 4) must stay stride 0; got padded stride {stride}",
        )
        # The two real dims must still be assigned distinct, non-overlapping
        # strides consistent with their original relative order (dim 1 was
        # fastest-varying at stride 1, dim 2 was next at stride 32).
        self.assertLess(stride[1], stride[2])
        self.assertNotEqual(stride[1], stride[0])
        self.assertNotEqual(stride[2], stride[0])


def full_half_stick(dtype: torch.dtype):
    elems = get_elem_in_stick(dtype)
    return elems, elems // 2


COORD_MASK_DTYPES = [torch.float32, torch.float16]

# Shapes with stick dimension that doesn't line up with stick size, i.e. requires padding
SHAPES = [
    (64, 8),
    # multiple sticks get split by work division. Coordinate masking in combination with splitting wasn't supported by the backend copmpiler
    (64, 100),
]


def unpad_shape(shape, dtype):
    elems = get_elem_in_stick(dtype)
    stick_dim = shape[-1]
    unpadded = int(math.ceil(stick_dim / elems) * elems)
    return (*shape[:-1], unpadded)


@instantiate_parametrized_tests
class TestCoordinateMasking(unittest.TestCase):
    """Regression tests for operations that can create NaNs in padding.

    The creation of NaNs is suporessed by the coordinate masking
    in `superdsc.py`.
    """

    @parametrize("dtype", COORD_MASK_DTYPES)
    @parametrize("shape", SHAPES)
    def test_division(self, shape, dtype) -> None:
        # Copied from the host, so the padding holds 0: 0 / 0 must be
        # coordinate-masked.
        a_spyre = torch.full(shape, 2, dtype=dtype).to("spyre")
        b_spyre = torch.full(shape, 2, dtype=dtype).to("spyre")

        def fn(x, y):
            return x / y

        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(a_spyre, b_spyre)

        unpadded = unpad_shape(shape, dtype)
        exposed_padding = try_reinterpret_host_shape(result, unpadded).cpu()[
            :, shape[-1] :
        ]
        assert (exposed_padding == 0).all().item()

    @parametrize("reduction", ["amax", "amin", "sum"])
    @parametrize("width", [200, 1000])
    def test_reduction_over_a_same_width_view(self, reduction, width) -> None:
        # int32 data read as float32: the pad is the reduction's identity in
        # float32, held in the int32 buffer as its bits. All-negative values
        # for amax and all-positive for amin make any other pad win.
        values = torch.rand(64, width) + 1
        if reduction == "amax":
            values = -values
        bits = values.view(torch.int32)

        def fn(a):
            return getattr(a.view(torch.float32), reduction)(dim=-1)

        torch.compiler.reset()
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(bits.to("spyre")).cpu()
        if reduction == "sum":
            # float32 accumulation differs from the host's order.
            torch.testing.assert_close(result, fn(bits), rtol=1e-4, atol=1e-3)
        else:
            assert torch.equal(result, fn(bits))

    @parametrize("op", ["log", "reciprocal", "rsqrt", "exp", "div"])
    @parametrize("width", [200, 1000])
    def test_pointwise_over_a_same_width_view(self, op, width) -> None:
        # Each op has a padding domain (log > 0, a nonzero divisor, ...), so its
        # float32 view of int32 data is masked like a float32 input.
        values = torch.rand(64, width) + 1
        dividend = torch.rand(64, width) + 1
        bits = values.view(torch.int32)

        def fn(a, x):
            viewed = a.view(torch.float32)
            return x / viewed if op == "div" else getattr(torch, op)(viewed)

        torch.compiler.reset()
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(bits.to("spyre"), dividend.to("spyre")).cpu()
        # The device's float32 exp is about 1e-3 off the host's, with or
        # without a view.
        rtol = 1e-3 if op == "exp" else 1e-5
        torch.testing.assert_close(result, fn(bits, dividend), rtol=rtol, atol=1e-6)

    @parametrize("reduction", ["amax", "amin", "sum"])
    def test_reduction_over_a_float16_view(self, reduction) -> None:
        # int16 data read as float16: the device reads DLFloat16, so the int16
        # buffer holds each value's DLFloat16 bits, and the pad is held the same
        # way. Small integers are exact in DLFloat16 and in its sums.
        values = torch.randint(0, 4, (64, 200)).to(torch.float32)
        if reduction != "sum":
            values = values + 1
        if reduction == "amax":
            values = -values
        bits = (
            torch.tensor(
                [encode_constant(v, DataFormats.SEN169_FP16) for v in values.flatten()],
                dtype=torch.int32,
            )
            .to(torch.int16)
            .reshape(values.shape)
        )

        def fn(a):
            return getattr(a.view(torch.float16), reduction)(dim=-1)

        torch.compiler.reset()
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(bits.to("spyre")).cpu()
        assert torch.equal(result, getattr(values, reduction)(dim=-1).half())

    @parametrize("dtype", COORD_MASK_DTYPES)
    @parametrize("broadcast", ["divisor", "dividend"])
    @parametrize("half_sticks", [1, 5, 11])
    def test_division_broadcast(self, dtype, broadcast, half_sticks) -> None:
        # An operand broadcast along the padded stick dim (e.g. a reduction
        # result) must not get a coordinate mask: SAMV skips it, so realdiv's
        # inf mask leaks into the padding (inf / y), and at 5.5 sticks the
        # backend also corrupted valid lanes.
        full, half = full_half_stick(dtype)
        width = half * half_sticks
        shapes = {
            "divisor": ((full, width), (full, 1)),
            "dividend": ((full, 1), (full, width)),
        }
        x_shape, y_shape = shapes[broadcast]
        a_spyre = torch.full(x_shape, 3, dtype=dtype, device="spyre")
        b_spyre = torch.full(y_shape, 2, dtype=dtype, device="spyre")

        def fn(x, y):
            return x / y

        # dynamic=False: a recompile with symbolic widths takes another path.
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(a_spyre, b_spyre)

        torch.testing.assert_close(
            result.cpu(), torch.full((full, width), 1.5, dtype=dtype)
        )

    def test_codegen_rejects_a_mask_padding_expects_but_it_drops(self) -> None:
        # padding._drops_pointwise_mask copies the broadcast rule of
        # superdsc._get_coordinate_mask. If they disagree, padding propagates
        # the padding of a mask that codegen never applies, so codegen refuses.
        full, half = full_half_stick(torch.float16)
        x = torch.full((full, half), 3, dtype=torch.float16, device="spyre")
        y = torch.full((full, 1), 2, dtype=torch.float16, device="spyre")
        torch.compiler.reset()
        compiled = torch.compile(lambda a, b: a / b, fullgraph=True, dynamic=False)
        with patch.object(padding, "_drops_pointwise_mask", return_value=False):
            with self.assertRaisesRegex(
                InductorError, "_drops_pointwise_mask disagrees"
            ):
                compiled(x, y)

    @parametrize("dtype", COORD_MASK_DTYPES)
    @parametrize("half_sticks", [1, 5, 11])
    def test_division_by_broadcast_sum(self, dtype, half_sticks) -> None:
        # The sum leaves its padding unknown, so realdiv asks for a mask on the
        # divisor. The divisor is broadcast along the padded stick dim, so
        # codegen drops that mask, and the quotient's padding is whatever
        # x / garbage gives; the valid lanes must still be right.
        full, half = full_half_stick(dtype)
        width = half * half_sticks
        a_spyre = torch.full((full, width), 3, dtype=dtype, device="spyre")

        def fn(x):
            return x / x.sum(-1, keepdim=True)

        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(a_spyre)

        torch.testing.assert_close(
            result.cpu(), torch.full((full, width), 1.0 / width, dtype=dtype)
        )

    @parametrize("dtype", COORD_MASK_DTYPES)
    @parametrize("shape", SHAPES)
    def test_exp(self, shape, dtype) -> None:
        # The analysis cannot know the padding of a graph input, so it must
        # assume the padding (222s from the full allocation) can hold
        # anything.
        unpadded = unpad_shape(shape, dtype)
        a_spyre_full = torch.full(unpadded, 222, dtype=dtype, device="spyre")
        a_spyre = try_reinterpret_host_shape(a_spyre_full, shape)

        def fn(x):
            return torch.exp(x)

        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(a_spyre)

        exposed_padding = try_reinterpret_host_shape(result, unpadded).cpu()[
            :, shape[-1] :
        ]
        assert (exposed_padding == 0).all().item()

    @parametrize("dtype", COORD_MASK_DTYPES)
    @parametrize("shape", SHAPES)
    def test_pow_neg(self, shape, dtype) -> None:
        # Copied from the host, so the padding holds 0, which the op
        # cannot take: the kernel must coordinate-mask it.
        a_spyre = torch.full(shape, 0.5, dtype=dtype).to("spyre")

        def fn(x):
            return torch.pow(x, -1.0)

        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(a_spyre)

        unpadded = unpad_shape(shape, dtype)
        exposed_padding = try_reinterpret_host_shape(result, unpadded).cpu()[
            :, shape[-1] :
        ]
        assert (exposed_padding == 0).all().item()

    @parametrize("dtype", COORD_MASK_DTYPES)
    @parametrize("shape", SHAPES)
    def test_reciprocal(self, shape, dtype) -> None:
        # Copied from the host, so the padding holds 0, which the op
        # cannot take: the kernel must coordinate-mask it.
        a_spyre = torch.full(shape, 0.5, dtype=dtype).to("spyre")

        def fn(x):
            return torch.reciprocal(x)

        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(a_spyre)

        unpadded = unpad_shape(shape, dtype)
        exposed_padding = try_reinterpret_host_shape(result, unpadded).cpu()[
            :, shape[-1] :
        ]
        assert (exposed_padding == 0).all().item()

    @parametrize("dtype", COORD_MASK_DTYPES)
    @parametrize("shape", SHAPES)
    def test_rsqrt(self, shape, dtype) -> None:
        full, half = full_half_stick(dtype)
        # Copied from the host, so the padding holds 0, which the op
        # cannot take: the kernel must coordinate-mask it.
        a_spyre = torch.full(shape, 0.5, dtype=dtype).to("spyre")

        def fn(x):
            return torch.rsqrt(x)

        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(a_spyre)

        unpadded = unpad_shape(shape, dtype)
        exposed_padding = try_reinterpret_host_shape(result, unpadded).cpu()[
            :, shape[-1] :
        ]
        assert (exposed_padding < 1e-4).all().item()

    @parametrize("dtype", COORD_MASK_DTYPES)
    @parametrize("shape", SHAPES)
    def test_log(self, shape, dtype) -> None:
        # Copied from the host, so the padding holds 0, which the op
        # cannot take: the kernel must coordinate-mask it.
        a_spyre = torch.full(shape, 0.5, dtype=dtype).to("spyre")

        def fn(x):
            return torch.log(x)

        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        result = compiled(a_spyre)

        unpadded = unpad_shape(shape, dtype)
        exposed_padding = try_reinterpret_host_shape(result, unpadded).cpu()[
            :, shape[-1] :
        ]
        if dtype == torch.float16:
            assert (exposed_padding == 0).all().item()
        else:
            assert (exposed_padding < 1e-2).all().item()


class TestNonStandardArrangementPadding(unittest.TestCase):
    """Only an input whose live elements end its stick can be masked."""

    def _decisions(self, fn, x) -> tuple[dict[str, Any], torch.Tensor]:
        decisions: dict[str, padding.PaddingDecision] = {}
        track = padding.track_padding_value

        def capture(graph: GraphLowering) -> None:
            tracer_cls = padding.DomainRangeTracer
            orig_run = tracer_cls.run_node

            def run_node(tracer, op):
                decision = orig_run(tracer, op)
                if isinstance(op, ComputedBuffer):
                    decisions[op.get_name()] = decision
                return decision

            with patch.object(tracer_cls, "run_node", run_node):
                track(graph)

        with patch.object(passes, "track_padding_value", capture):
            result = torch.compile(fn, dynamic=False)(x.to("spyre"))
        self.assertTrue(decisions, "no op traced")
        return decisions, result

    def test_staggered_input_in_one_run_is_masked(self) -> None:
        # The fp16 -> fp32 upcast leaves its output in DL16_TO_FP32. Its 3 live
        # elements fit in the first run of the write group, so they are still
        # one interval at the start of the stick and the sum is masked.
        x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float16)
        decisions, result = self._decisions(lambda a: a.float().sum(), x)
        self.assertFalse(any(d.unsafe for d in decisions.values()), decisions)
        self.assertTrue(any(d.do_mask for d in decisions.values()), decisions)
        torch.testing.assert_close(result.cpu(), x.float().sum(), atol=0.05, rtol=0.05)

    def test_staggered_input_across_runs_is_unsafe(self) -> None:
        # 69 elements leave 5 in the last write group of the DL16_TO_FP32
        # upcast, more than one run, so its live and padding lanes alternate:
        # log's input can be neither masked nor overwritten, and is reported.
        x = torch.rand(69, dtype=torch.float16) + 0.5
        with self.assertLogs(padding.logger, "WARNING") as logs:
            decisions, result = self._decisions(lambda a: a.float().log(), x)
        unsafe = [d for d in decisions.values() if d.unsafe]
        self.assertTrue(unsafe, decisions)
        for d in unsafe:
            self.assertFalse(d.do_mask or d.do_overwrite, d)
            self.assertEqual(d.input_vals, {}, d)
        self.assertTrue(
            any("cannot be masked or overwritten" in m for m in logs.output),
            logs.output,
        )
        torch.testing.assert_close(result.cpu(), x.float().log(), atol=0.05, rtol=0.05)


class TestMatmulPaddingNaN(unittest.TestCase):
    """Regression tests for matmul output corruption that surfaces as NaNs.

    When the padding inside the sticks becomes corrupted by the presence of
    NaNs, the result of the matmul in the valid region also becomes corrupted.
    """

    # For now batched matmuls aren't supported with float 32
    DTYPE = torch.float16

    def _assert_matches_cpu_and_has_no_nan(
        self,
        device_result: torch.Tensor,
        cpu_expected: torch.Tensor,
        atol: float = 0.1,
        rtol: float = 0.1,
    ) -> None:
        result_cpu = device_result.cpu()
        self.assertFalse(
            torch.isnan(result_cpu).any().item(),
            f"Compiled Spyre output contains NaN:\n{result_cpu}",
        )
        torch.testing.assert_close(result_cpu, cpu_expected, atol=atol, rtol=rtol)

    def test_division(self) -> None:
        """``(x / z) @ y`` -- division_compiled.py."""
        full, half = full_half_stick(self.DTYPE)
        a_cpu = torch.full((full, half), 2, dtype=self.DTYPE)
        b_cpu = torch.full((half, full), 2, dtype=self.DTYPE)
        c_cpu = torch.full((full, half), 2, dtype=self.DTYPE)
        a_spyre = a_cpu.to(device="spyre")
        b_spyre = b_cpu.to(device="spyre")
        c_spyre = c_cpu.to(device="spyre")

        def fn(x, y, z):
            return (x / z) @ y

        compiled = torch.compile(fn, fullgraph=True)
        result = compiled(a_spyre, b_spyre, c_spyre)
        expected = fn(a_cpu, b_cpu, c_cpu)
        self._assert_matches_cpu_and_has_no_nan(result, expected)

    def test_pow_neg(self) -> None:
        """``torch.pow(x, -1.0) @ y`` -- pow_neg_compiled.py."""
        full, half = full_half_stick(self.DTYPE)
        a_cpu = torch.full((full, half), 0.5, dtype=self.DTYPE)
        b_cpu = torch.full((half, full), 2, dtype=self.DTYPE)
        a_spyre = a_cpu.to(device="spyre")
        b_spyre = b_cpu.to(device="spyre")

        def fn(x, y):
            r = torch.pow(x, -1.0)
            return r @ y

        compiled = torch.compile(fn, fullgraph=True)
        result = compiled(a_spyre, b_spyre)
        expected = fn(a_cpu, b_cpu)
        self._assert_matches_cpu_and_has_no_nan(result, expected)

    def test_reciprocal(self) -> None:
        full, half = full_half_stick(self.DTYPE)
        a_cpu = torch.full((full, half), 0.5, dtype=self.DTYPE)
        b_cpu = torch.full((half, full), 2, dtype=self.DTYPE)
        a_spyre = a_cpu.to(device="spyre")
        b_spyre = b_cpu.to(device="spyre")

        def fn(x, y):
            r = torch.reciprocal(x)
            return r @ y

        compiled = torch.compile(fn, fullgraph=True)
        result = compiled(a_spyre, b_spyre)
        expected = fn(a_cpu, b_cpu)
        self._assert_matches_cpu_and_has_no_nan(result, expected)

    def test_rsqrt(self) -> None:
        full, half = full_half_stick(self.DTYPE)
        a_cpu = torch.full((full, half), 0.5, dtype=self.DTYPE)
        b_cpu = torch.full((half, full), 2, dtype=self.DTYPE)
        a_spyre = a_cpu.to(device="spyre")
        b_spyre = b_cpu.to(device="spyre")

        def fn(x, y):
            r = torch.rsqrt(x)
            return r @ y

        compiled = torch.compile(fn, fullgraph=True)
        result = compiled(a_spyre, b_spyre)
        expected = fn(a_cpu, b_cpu)
        self._assert_matches_cpu_and_has_no_nan(result, expected)

    def test_log(self) -> None:
        full, half = full_half_stick(self.DTYPE)
        a_cpu = torch.full((full, half), 0.5, dtype=self.DTYPE)
        b_cpu = torch.full((half, full), 2, dtype=self.DTYPE)
        a_spyre = a_cpu.to(device="spyre")
        b_spyre = b_cpu.to(device="spyre")

        def fn(x, y):
            r = torch.log(x)
            return r @ y

        compiled = torch.compile(fn, fullgraph=True)
        result = compiled(a_spyre, b_spyre)
        expected = fn(a_cpu, b_cpu)
        self._assert_matches_cpu_and_has_no_nan(result, expected)


@instantiate_parametrized_tests
class TestGraphInputPadding(unittest.TestCase):
    """The padding of a graph input is unknown to the padding analysis.

    A fill, a host copy or an earlier graph may have left any value there, so
    a graph that needs a known padding on an input must mask it.
    """

    # 3 fp16 elements in a 64-element stick: 61 padding elements.
    SIZE = 3

    def setUp(self) -> None:
        # Compile every graph afresh: a cached graph skips track_padding_value,
        # and the dynamic-shape tests would then pass without exercising it.
        torch._dynamo.reset()
        patcher = t_inductor_config.patch("force_disable_caches", True)
        patcher.__enter__()
        self.addCleanup(patcher.__exit__, None, None, None)

    def _filled(self, value: float) -> torch.Tensor:
        t = torch.empty(self.SIZE, dtype=torch.float16, device="spyre")
        t.fill_(value)
        return t

    def test_compiled_inplace_then_sum(self) -> None:
        t = self._filled(5.0)

        def scale(x):
            x.mul_(2)
            return x

        torch.compile(scale, fullgraph=True, dynamic=False)(t)
        # The sum must not count the padding, whatever it now holds.
        result = torch.compile(lambda x: x.sum(), dynamic=False)(t)
        torch.testing.assert_close(result.cpu(), torch.tensor(30.0).half())

    def test_compiled_double_inplace(self) -> None:
        t = self._filled(5.0)

        def scale_shift(x):
            x.mul_(2)
            x.add_(1)
            return x

        torch.compile(scale_shift, fullgraph=True, dynamic=False)(t)
        torch.testing.assert_close(t.cpu(), torch.full((self.SIZE,), 11.0).half())

    def test_dynamic_recompile_of_inplace(self) -> None:
        # The second call recompiles with a symbolic size. The slice check in
        # track_padding_value must not compare it with the concrete
        # valid_elements of the layout ("cannot determine truth value").
        def scale(x):
            x.mul_(2)
            return x

        compiled = torch.compile(scale, fullgraph=True)
        compiled(self._filled(5.0))
        t = torch.empty(64, dtype=torch.float16, device="spyre")
        t.fill_(1.0)
        compiled(t)
        torch.testing.assert_close(t.cpu(), torch.full((64,), 2.0).half())

    def test_dynamic_slice_is_masked(self) -> None:
        # A symbolic slice of the stick dim leaves valid input elements in the
        # output padding; the following sum must still count only the slice.
        def fn(x):
            return (x[:, : x.shape[1] - 3] + 1).sum(dim=1)

        x = torch.ones(4, 64, dtype=torch.float16)
        x_dev = x.to("spyre")
        # Spyre refuses dynamic=True; declare the varying dim on the tensor.
        torch._dynamo.mark_dynamic(x_dev, 1)
        result = torch.compile(fn, fullgraph=True)(x_dev)
        torch.testing.assert_close(result.cpu(), fn(x))

    def test_unmaskable_op_on_unknown_padding_warns(self) -> None:
        # Depthwise conv needs zero padding on both inputs and cannot be
        # coordinate-masked. With the padding of both inputs unknown the
        # analysis must ask for zero padding on each input in turn: the
        # reduction has to name the input it rejects (arg_index), or the retries
        # keep blaming input 0 and end in "Infinite loop". No pass rewrites
        # padding yet, so the result is the "incompatible values" warning.
        from torch_spyre._C import SpyreTensorLayout, get_device_dtype

        dtype = get_device_dtype(torch.float16)
        x = torch.randn(1, 16, 64, dtype=torch.float16)
        w = torch.randn(16, 1, 3, dtype=torch.float16)
        # 16 channels in a 64-wide stick: 48 padding elements per stick.
        x_dev = x.to(
            device_layout=SpyreTensorLayout(
                [64, 1, 1, 64],
                [1, -1, 1024, 64],
                dtype,
                {(0,): 16, (1,): 0, (2, 3): 64},
            )
        )
        w_dev = w.to(
            device_layout=SpyreTensorLayout(
                [3, 1, 1, 64], [1, -1, 3, 3], dtype, {(0,): 3, (1,): 0, (2, 3): 16}
            )
        )

        def conv(x, w):
            return torch.conv1d(x, w, None, stride=1, padding=0, groups=16)

        with self.assertLogs("spyre.inductor.padding", level="WARNING") as logs:
            result = torch.compile(conv, dynamic=False)(x_dev, w_dev)
        self.assertTrue(any("incompatible values" in m for m in logs.output))
        # The padding is in fact still zero here, so the result is correct.
        torch.testing.assert_close(result.cpu(), conv(x, w), atol=0.5, rtol=0.1)

    def test_eager_inplace_then_sum(self) -> None:
        # In-place eager ops write self through a compiled copy_from_d2d.
        t = self._filled(5.0)
        t.add_(1)
        torch.testing.assert_close(t.sum().cpu(), torch.tensor(18.0).half())

    def test_host_copy_input_is_masked(self) -> None:
        # The sum needs zero padding. The H2D copy leaves 0 there, but the
        # analysis cannot know that for a graph input, so the sum is masked.
        from torch_spyre._inductor import padding

        masked: dict[str, bool] = {}
        track = padding.track_padding_value

        def capture(graph: GraphLowering) -> None:
            tracer_cls = padding.DomainRangeTracer
            orig_run = tracer_cls.run_node

            def run_node(tracer, op):
                decision = orig_run(tracer, op)
                if isinstance(op, ComputedBuffer):
                    masked[op.get_name()] = decision.do_mask
                return decision

            with patch.object(tracer_cls, "run_node", run_node):
                track(graph)

        x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float16)
        x_spyre = x.to("spyre")
        with patch.object(passes, "track_padding_value", capture):
            result = torch.compile(lambda a: a.sum(), dynamic=False)(x_spyre)
        self.assertTrue(masked, "no op traced")
        self.assertTrue(any(masked.values()), masked)
        torch.testing.assert_close(result.cpu(), x.sum(), atol=0.05, rtol=0.05)

    def test_allocation_padding_is_unknown_not_nan(self) -> None:
        # insert_bmm_padding pads y's K through constant_pad_nd, whose first op
        # is an empty() allocation. Inductor gives it zero ranges, so tracing
        # it would load nop_loader_fn's NaN constant: sympy's NaN, which no set
        # can hold beside a number. The allocation's padding is unknown memory.
        from torch_spyre._inductor import padding

        ranges: dict[str, Any] = {}
        track = padding.track_padding_value

        def capture(graph: GraphLowering) -> None:
            tracer_cls = padding.DomainRangeTracer
            orig_run = tracer_cls.run_node

            def run_node(tracer, op):
                decision = orig_run(tracer, op)
                ranges[op.get_name()] = tracer.buffer_range.get(op.get_name())
                return decision

            with patch.object(tracer_cls, "run_node", run_node):
                track(graph)

        x = torch.randn(4, 3, dtype=torch.float16)
        w = torch.randn(3, 8, dtype=torch.float16)
        with patch.object(passes, "track_padding_value", capture):
            result = torch.compile(lambda a, b: a @ b, dynamic=False)(
                x.to("spyre"), w.to("spyre")
            )
        allocations = [
            name
            for name, r in ranges.items()
            if r is not None and r.is_superset(S.Reals)
        ]
        self.assertTrue(allocations, f"no unknown-padding buffer in {ranges}")
        for name, r in ranges.items():
            self.assertFalse(
                r is not None and r.has(S.NaN), f"{name} padding range is {r}"
            )
        torch.testing.assert_close(result.cpu(), x @ w, atol=0.05, rtol=0.05)


# (activation shape, kernel shape) for each layout batchmatmul is lowered from.
# N (the kernel's last dim) is never a multiple of the stick (64 elements at
# fp16, 32 at fp32), so the kernel and the output carry padding columns.
MATMUL_NAN_PAD_CASES = {
    "2d": ((64, 128), (128, 100)),
    "decode_m1": ((1, 256), (256, 438)),  # 7 sticks of N, split over cores
    "n_below_stick": ((33, 64), (64, 10)),
    "k_unaligned": ((64, 100), (100, 130)),  # K and N both masked
    "3d": ((3, 64, 128), (3, 128, 100)),
    "3d_shared_weight": ((3, 64, 128), (128, 100)),
    "4d": ((2, 3, 64, 128), (2, 3, 128, 100)),
    "4d_shared_weight": ((2, 3, 64, 128), (128, 100)),
    "broadcast_activation_batch": ((1, 64, 128), (4, 128, 100)),
    "broadcast_weight_batch": ((4, 64, 128), (1, 128, 100)),
    "broadcast_heads": ((2, 1, 64, 128), (2, 3, 128, 100)),
}

# (activation shape, kernel shape) with both K and N not a multiple of the
# stick, so the activation carries K padding and the kernel N padding.
MATMUL_K_AND_N_NAN_PAD_CASES = {
    "2d": ((64, 100), (100, 130)),
    "one_lane_each": ((64, 63), (63, 62)),
    "3d": ((3, 64, 100), (3, 100, 100)),
    "3d_shared_weight": ((3, 64, 100), (100, 130)),
}

MATMUL_NAN_PAD_CORES = [1, 4, 32]

MATMUL_NAN_PAD_DTYPES = [torch.float16]

# Reading back the padding of an M=1 output fails in the copy to the host (out
# of bounds for its storage), so a padding check cannot see the decode case;
# test_chained_matmul covers it through the visible values instead.
# TODO: read back the M=1 padding and drop this exclusion.
MATMUL_NAN_PAD_READBACK_CASES = [
    case for case, (a_shape, _) in MATMUL_NAN_PAD_CASES.items() if a_shape[-2] != 1
]


def _stick_padded(n: int, dtype: torch.dtype) -> int:
    elems = get_elem_in_stick(dtype)
    return math.ceil(n / elems) * elems


def _nan_padded_kernel(
    shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """A spyre kernel of ``shape`` whose padding columns hold NaN.

    The tensor is built on the host at the stick-padded width with NaN past the
    logical N, copied to the device and reinterpreted at ``shape``, so the NaN
    sits in the device padding. Returns the device tensor and its CPU values.
    """
    *lead, k, n = shape
    full = torch.randn(*lead, k, _stick_padded(n, dtype), dtype=dtype)
    full[..., n:] = float("nan")
    device = try_reinterpret_host_shape(full.to("spyre"), [*lead, k, n])
    return device, full[..., :n].clone()


@instantiate_parametrized_tests
class TestMatmulCoordinateMaskingNaN(unittest.TestCase):
    """NaN in a matmul's padding lanes stays out of the valid output.

    The kernel's padding columns only reach the output's padding columns, so a
    lone matmul shows correct values with or without the N mask. Without it the
    output padding is NaN, though, and a consumer that reads it, such as a
    matmul taking the output as its activation (N becomes its K), returns NaN
    unless it masks its own K. The activation's K padding reaches every valid
    output, so ``_get_matmul_coordinate_mask`` masks K and N, both when both
    are padded.
    """

    def setUp(self) -> None:
        # Every parametrization compiles the same code object, and Dynamo's
        # guards do not cover the Spyre config: without a reset, a run with
        # other sencores/lx_planning would reuse the first run's kernels.
        torch._dynamo.reset()

    def _assert_close_to_cpu(self, result: torch.Tensor, expected: torch.Tensor):
        result_cpu = result.cpu()
        self.assertFalse(
            result_cpu.isnan().any().item(), "compiled Spyre output contains NaN"
        )
        # fp16 accumulation on the device against an fp32 reference: the
        # error stays below 0.5% of the output's magnitude on these shapes, so
        # 1% bounds it without hiding a wrong column.
        scale = expected.abs().max().item()
        torch.testing.assert_close(
            result_cpu.float(), expected, rtol=1e-2, atol=1e-2 * scale
        )

    def _assert_padding_is_zero(self, result: torch.Tensor):
        *lead, n = result.shape
        full = try_reinterpret_host_shape(
            result, [*lead, _stick_padded(n, result.dtype)]
        ).cpu()
        padding = full[..., n:]
        self.assertTrue(
            (padding == 0).all().item(),
            f"output padding is not 0 (masked to 0): {padding.unique()}",
        )

    @parametrize("dtype", MATMUL_NAN_PAD_DTYPES)
    @parametrize("cores", MATMUL_NAN_PAD_CORES)
    @parametrize("kernel", ["graph_input", "computed_hbm", "computed_lx"])
    @parametrize("case", MATMUL_NAN_PAD_READBACK_CASES)
    def test_padded_kernel_columns(self, case, kernel, cores, dtype) -> None:
        a_shape, w_shape = MATMUL_NAN_PAD_CASES[case]
        torch.manual_seed(0)
        a_cpu = torch.randn(a_shape, dtype=dtype)
        w_spyre, w_cpu = _nan_padded_kernel(w_shape, dtype)

        if kernel == "graph_input":

            def fn(x, w):
                return x @ w

        else:
            # The kernel and the output are intermediates, which LX planning
            # places in LX; the pointwise ops carry the padding through as is.
            def fn(x, w):
                return (x @ (w * 2)) * 0.5

        placements: list[dict[str, str]] = []
        real_parse_op_spec = superdsc.parse_op_spec

        def record_placements(*args, **kwargs):
            spec, mapping = real_parse_op_spec(*args, **kwargs)
            if spec.opfunc == BATCH_MATMUL_OP:
                placements.append(
                    {
                        role: next(iter(arg.allocation))
                        for role, arg in zip(("kernel", "output"), spec.args[1:])
                    }
                )
            return spec, mapping

        with (
            ts_inductor_config.patch(
                {"sencores": cores, "lx_planning": kernel == "computed_lx"}
            ),
            # A compile served from the FX graph cache skips codegen, so the
            # placements would not be recorded.
            t_inductor_config.patch(force_disable_caches=True),
            patch.object(superdsc, "parse_op_spec", side_effect=record_placements),
        ):
            result = torch.compile(fn, fullgraph=True, dynamic=False)(
                a_cpu.to("spyre"), w_spyre
            )

        self.assertTrue(placements, "no batchmatmul was compiled")
        if kernel == "computed_lx":
            self.assertTrue(
                any("lx" in p.values() for p in placements),
                f"no matmul kernel or output was placed in LX: {placements}",
            )
        else:
            self.assertTrue(
                all("lx" not in p.values() for p in placements),
                f"a matmul kernel or output was placed in LX: {placements}",
            )
        self._assert_close_to_cpu(result, fn(a_cpu.float(), w_cpu.float()))
        self._assert_padding_is_zero(result)

    @parametrize("dtype", MATMUL_NAN_PAD_DTYPES)
    @parametrize("cores", MATMUL_NAN_PAD_CORES)
    @parametrize("n", [62, 100])
    def test_padded_activation_k_with_padded_n(self, n, cores, dtype) -> None:
        """NaN in the activation's K padding stays out when N is padded too."""
        k = 63
        torch.manual_seed(0)
        a_full = torch.randn(64, _stick_padded(k, dtype), dtype=dtype)
        a_full[:, k:] = float("nan")
        a_spyre = try_reinterpret_host_shape(a_full.to("spyre"), [64, k])
        a_cpu = a_full[:, :k].clone()
        w_cpu = torch.randn(k, n, dtype=dtype)

        def fn(x, w):
            return x @ w

        with ts_inductor_config.patch({"sencores": cores}):
            result = torch.compile(fn, fullgraph=True, dynamic=False)(
                a_spyre, w_cpu.to("spyre")
            )
        self._assert_close_to_cpu(result, fn(a_cpu.float(), w_cpu.float()))

    @parametrize("dtype", MATMUL_NAN_PAD_DTYPES)
    @parametrize("cores", MATMUL_NAN_PAD_CORES)
    @parametrize("memory", ["hbm", "lx"])
    @parametrize("case", list(MATMUL_NAN_PAD_CASES))
    def test_chained_matmul(self, case, memory, cores, dtype) -> None:
        """``(x @ w) @ y``: the first output's padding becomes the second K."""
        a_shape, w_shape = MATMUL_NAN_PAD_CASES[case]
        torch.manual_seed(0)
        a_cpu = torch.randn(a_shape, dtype=dtype)
        w_spyre, w_cpu = _nan_padded_kernel(w_shape, dtype)
        y_cpu = torch.randn(w_shape[-1], 64, dtype=dtype)

        def fn(x, w, y):
            return (x @ w) @ y

        with ts_inductor_config.patch(
            {"sencores": cores, "lx_planning": memory == "lx"}
        ):
            result = torch.compile(fn, fullgraph=True, dynamic=False)(
                a_cpu.to("spyre"), w_spyre, y_cpu.to("spyre")
            )
        self._assert_close_to_cpu(
            result, fn(a_cpu.float(), w_cpu.float(), y_cpu.float())
        )

    @parametrize("dtype", MATMUL_NAN_PAD_DTYPES)
    @parametrize("cores", MATMUL_NAN_PAD_CORES)
    @parametrize("case", list(MATMUL_K_AND_N_NAN_PAD_CASES))
    def test_padded_activation_and_kernel(self, case, cores, dtype) -> None:
        """NaN in the activation's K padding and the kernel's N padding.

        Both K and N are padded, so the matmul masks both: the activation's
        padding lanes would otherwise meet the kernel's zero-padded K rows as
        NaN * 0 and turn every valid output NaN.
        """
        a_shape, w_shape = MATMUL_K_AND_N_NAN_PAD_CASES[case]
        a_spyre, a_cpu = _nan_padded_kernel(a_shape, dtype)
        w_spyre, w_cpu = _nan_padded_kernel(w_shape, dtype)

        def fn(x, w):
            return x @ w

        with ts_inductor_config.patch({"sencores": cores}):
            result = torch.compile(fn, fullgraph=True, dynamic=False)(a_spyre, w_spyre)
        self._assert_close_to_cpu(result, fn(a_cpu.float(), w_cpu.float()))
        self._assert_padding_is_zero(result)

    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("cores", MATMUL_NAN_PAD_CORES)
    @parametrize("weight", ["graph_input", "computed"])
    @parametrize("shape", [((4, 64, 528), (128, 528)), ((64, 67), (128, 67))])
    def test_transposed_weight_k_padding(self, shape, weight, cores, dtype) -> None:
        """``F.linear`` with unaligned K, the weight's K padding lanes NaN.

        The ``nn.Linear`` weight is ``[N, K]`` with K in the stick. Padding it
        in place would copy its K elements into a K-stick padded buffer, and a
        copy rounds up to whole sticks, carrying the NaN padding lanes over the
        zero fill: every output is NaN (Gemma 4's TP4 down projection, K=528).
        insert_bmm_padding pads a ``[K, N]`` copy instead, so K pads by rows.
        """
        a_shape, w_shape = shape
        torch.manual_seed(0)
        a_cpu = torch.randn(a_shape, dtype=dtype)
        w_spyre, w_cpu = _nan_padded_kernel(w_shape, dtype)

        if weight == "graph_input":

            def fn(x, w):
                return torch.nn.functional.linear(x, w)

        else:

            def fn(x, w):
                return torch.nn.functional.linear(x, w * 2) * 0.5

        with ts_inductor_config.patch({"sencores": cores}):
            result = torch.compile(fn, fullgraph=True, dynamic=False)(
                a_cpu.to("spyre"), w_spyre
            )
        self._assert_close_to_cpu(result, fn(a_cpu.float(), w_cpu.float()))


@dataclasses.dataclass(frozen=True)
class _BufferRecord:
    """One ``ComputedBuffer``'s layout as pre-scheduling left it.

    The fields are copies, not the layout itself. Kernel preparation can later
    demote a buffer out of LX by clearing its layout's allocation in place, and
    the record has to keep what LX planning chose.

    Attributes:
        is_output: Whether the buffer is a graph output.
        device_size: The buffer's device size.
        allocation: The buffer's allocation as LX planning left it, e.g.
            ``{"lx": 0}``; empty for HBM.
        layout: The live layout, not a copy. Kernel preparation demotes a buffer
            by clearing this layout's allocation in place, so after the compile
            :attr:`final_allocation` shows where the buffer ended up.
    """

    is_output: bool
    device_size: list[int]
    allocation: dict[str, int]
    layout: FixedTiledLayout = dataclasses.field(compare=False, repr=False)

    @property
    def final_allocation(self) -> dict[str, int]:
        """The buffer's allocation after the compile, demotions included."""
        return dict(self.layout.allocation)


class _RecordLayouts(CustomPreSchedulingPasses):
    """Pre-scheduling passes that record every ``ComputedBuffer``'s layout.

    Patch this class over ``passes.CustomPreSchedulingPasses``. After the
    built-in passes, including LX planning, it stores a :class:`_BufferRecord`
    per ``ComputedBuffer``, keyed by buffer name. Constants
    (``SpyreConstantFallback``) are not recorded.

    Records collect on the class across compiles until :meth:`drain` is called,
    so call it before the compile as well as after.
    """

    _seen: dict[str, _BufferRecord] = {}

    @classmethod
    def drain(cls) -> dict[str, _BufferRecord]:
        """Return the records made since the last drain, and clear them."""
        seen = cls._seen
        cls._seen = {}
        return seen

    def __call__(self, graph):
        super().__call__(graph)
        outputs = set(graph.get_output_names())
        for op in graph.operations:
            if not isinstance(op, ComputedBuffer):  # skip the constants
                continue
            layout = op.get_layout()
            if isinstance(layout, MutationLayoutSHOULDREMOVE):
                layout = layout.real_layout()
            type(self)._seen[op.name] = _BufferRecord(
                is_output=op.name in outputs,
                device_size=list(layout.device_layout.device_size),
                allocation=dict(layout.allocation),
                layout=layout,
            )


@t_inductor_config.patch("force_disable_caches", True)
@instantiate_parametrized_tests
class TestPaddedInputCoreDivision(unittest.TestCase):
    """Core division of compiled ops on a graph input with a padded device layout.

    The input's row dim is padded on the device only: the host shape is
    unchanged and ``valid_elements`` records the real row count. The padded
    extent divides evenly across the cores where the host extent does not, so
    work division should split the padded extent (#741).
    """

    @staticmethod
    def _compile_and_run(
        x: torch.Tensor, f: Callable[[torch.Tensor], torch.Tensor] = lambda t: 2 * t
    ) -> tuple[torch.Tensor, list[str]]:
        """Compile ``f`` (default: ``lambda t: 2 * t``) and run it on ``x``;
        return the output and the generated source.

        ``run_and_get_code`` resets Dynamo first, so every call compiles afresh.
        """
        return run_and_get_code(torch.compile(f, dynamic=False), x)

    @staticmethod
    def _quarters(*shape: int, seed: int = 0) -> torch.Tensor:
        """Multiples of 1/4 in [-30, 30], with at most 7 significant bits.

        They are exact in dl16, and so are small multiples and sums of a few of
        them, so a test on them can compare with CPU at ``atol=rtol=0``.
        """
        gen = torch.Generator().manual_seed(seed)
        return (torch.randint(-120, 121, shape, generator=gen) / 4).half()

    @staticmethod
    def _padded_rows_input(
        rows: int, padded_rows: int, x_cpu: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Return a CPU tensor, its device copy with the row dim padded to
        ``padded_rows``, and the padded ``device_size``.

        ``x_cpu``, if given, must be ``(rows, 64)`` and exact in dl16, Spyre's
        on-device format. Otherwise, it is generated and rounded through bf16,
        which dl16 represents exactly.
        """
        if x_cpu is None:
            x_cpu = cached_randn((rows, 64)).bfloat16().half()

        base = SpyreTensorLayout([rows, 64], torch.float16)
        ds = list(base.device_size)
        ds[1] = padded_rows  # device dims are [sticks, rows, 64]
        stl = SpyreTensorLayout(
            ds, base.stride_map, base.device_dtype, base.valid_elements
        )
        x_spyre = x_cpu.to(device="spyre", device_layout=stl)

        return x_cpu, x_spyre, ds

    @parametrize("rows,padded_rows", [(7, 8), (13, 16)])
    def test_pointwise_output_keeps_valid_elements(self, rows, padded_rows) -> None:
        """The compiled output inherits the padded layout, including the real
        row count in ``valid_elements``, not just the padded ``device_size``."""
        x_cpu, x_spyre, ds = self._padded_rows_input(rows, padded_rows)
        out, _ = self._compile_and_run(x_spyre)

        torch.testing.assert_close(out.cpu(), x_cpu * 2, atol=0.0, rtol=0.0)
        self.assertEqual(
            out.device_tensor_layout().valid_elements,
            {(0, 2): 64, (1,): rows},
        )

    @parametrize("rows,padded_rows,sencores", [(61, 64, 4), (251, 256, 8)])
    def test_pointwise_intermediates_land_in_lx(
        self, rows, padded_rows, sencores
    ) -> None:
        """A padded intermediate between two pointwise ops is allocated in LX.

        ``2 * t + 1`` on a row-padded input compiles to two ops. The
        intermediate ``2 * t`` inherits the input's padded ``device_size``,
        and both ops split the padded rows evenly across the cores. Each core
        then covers its whole share of the buffer, with no ``backGap``, so LX
        planning should place the intermediate in LX like an unpadded one.
        Kernel preparation demotes an LX buffer it cannot address back to HBM
        and only logs it, so the test also checks that nothing is demoted.

        The input values are multiples of 1/4 with at most 8 significant bits,
        and so are ``2 * t`` and ``2 * t + 1``. Every value is exact in dl16,
        so the comparison with CPU uses ``atol=rtol=0``.
        """
        _RecordLayouts.drain()
        # The test expects exactly one intermediate. Boundary clones can add an
        # aten.clone ComputedBuffer at a graph input or output, so turn them off.
        with (
            patch.object(passes, "CustomPreSchedulingPasses", _RecordLayouts),
            patch.object(allocator, "clone_at_graph_boundaries", lambda: False),
            patch.object(scratchpad_utils, "clone_at_graph_boundaries", lambda: False),
            ts_inductor_config.patch(sencores=sencores, lx_planning=True),
        ):
            x_cpu, x_spyre, ds = self._padded_rows_input(
                rows, padded_rows, self._quarters(rows, 64)
            )

            def f(t):
                return 2 * t + 1

            with self.assertNoLogs(lx_relayout.logger.name, "INFO"):
                out, _ = self._compile_and_run(x_spyre, f)
            torch.testing.assert_close(out.cpu(), 2 * x_cpu + 1, atol=0.0, rtol=0.0)

        non_outputs = [r for r in _RecordLayouts.drain().values() if not r.is_output]
        self.assertEqual(
            len(non_outputs), 1, "expected one intermediate buffer for 2*t"
        )
        intermediate = non_outputs[0]
        self.assertEqual(intermediate.device_size, ds)
        self.assertIn("lx", intermediate.allocation)  # LX planning chose LX...
        self.assertIn("lx", intermediate.final_allocation)  # ... and it stayed there

    @parametrize(
        "rows,padded_rows,sencores,in_lx", [(61, 64, 4, False), (64, 64, 4, True)]
    )
    def test_row_reduction_reader_keeps_padded_intermediate_out_of_lx(
        self, rows, padded_rows, sencores, in_lx
    ) -> None:
        """A padded intermediate is in LX only if every reader iterates the padding.

        ``y = 2 * t`` is read by ``y + 1``, which iterates the padded rows, and
        by ``y.amax(0)``, which reduces over them. The reduction's row var is
        not a coordinate of its output, so it is not grown and the reduction
        reads only the real rows. That leaves a ``backGap`` in ``y``, which
        keeps it out of LX. On an unpadded input the same graph puts ``y`` in
        LX, which shows that the reduction itself does not keep it out.

        The inputs are those of ``test_pointwise_intermediates_land_in_lx``, and
        ``amax`` is exact, so the comparison with CPU uses ``atol=rtol=0``.
        """
        _RecordLayouts.drain()
        with (
            patch.object(passes, "CustomPreSchedulingPasses", _RecordLayouts),
            patch.object(allocator, "clone_at_graph_boundaries", lambda: False),
            patch.object(scratchpad_utils, "clone_at_graph_boundaries", lambda: False),
            ts_inductor_config.patch(sencores=sencores, lx_planning=True),
        ):
            x_cpu, x_spyre, ds = self._padded_rows_input(
                rows, padded_rows, self._quarters(rows, 64)
            )

            def f(t):
                y = 2 * t
                return y + 1, y.amax(0)

            with self.assertNoLogs(lx_relayout.logger.name, "INFO"):
                out, _ = self._compile_and_run(x_spyre, f)

            out_y1, out_max = out
            out_y1_cpu, out_max_cpu = f(x_cpu)
            torch.testing.assert_close(out_y1.cpu(), out_y1_cpu, atol=0.0, rtol=0.0)
            torch.testing.assert_close(out_max.cpu(), out_max_cpu, atol=0.0, rtol=0.0)

        non_outputs = [r for r in _RecordLayouts.drain().values() if not r.is_output]
        self.assertEqual(len(non_outputs), 1, "expected one intermediate buffer")
        intermediate = non_outputs[0]
        self.assertEqual(intermediate.device_size, ds)
        self.assertEqual("lx" in intermediate.allocation, in_lx, "LX planning")
        self.assertEqual(
            "lx" in intermediate.final_allocation, in_lx, "after the compile"
        )

    @parametrize("rows,padded_rows,sencores", [(61, 64, 4), (251, 256, 8)])
    def test_padded_input_read_twice_is_cloned_into_lx(
        self, rows, padded_rows, sencores
    ) -> None:
        """A row-padded graph input read twice is cloned into LX.

        In ``2 * t + t``, both ops read ``t``, so LX planning clones the input
        into LX. The clone's ownership has to be built over the padded rows,
        which the consumers split across the cores; over the true rows the split
        does not divide and the compile fails (#6673 review). Boundary clones
        stay on, unlike in ``test_pointwise_intermediates_land_in_lx``.

        Both non-output buffers, the input clone and ``2 * t``, should be in LX.
        The input values are multiples of 1/4 that stay exact in dl16 through
        ``3 * t``, so the comparison with CPU uses ``atol=rtol=0``.
        """
        x_cpu, x_spyre, ds = self._padded_rows_input(
            rows, padded_rows, self._quarters(rows, 64)
        )

        _RecordLayouts.drain()
        with (
            patch.object(passes, "CustomPreSchedulingPasses", _RecordLayouts),
            ts_inductor_config.patch(sencores=sencores, lx_planning=True),
        ):
            out, _ = self._compile_and_run(x_spyre, lambda t: 2 * t + t)
        torch.testing.assert_close(out.cpu(), 3 * x_cpu, atol=0.0, rtol=0.0)

        non_outputs = [r for r in _RecordLayouts.drain().values() if not r.is_output]
        self.assertEqual(
            len(non_outputs),
            2,
            f"expected the input clone and 2*t as intermediates, but found "
            f"{non_outputs}",
        )
        for record in non_outputs:
            self.assertEqual(record.device_size, ds)
            self.assertIn("lx", record.allocation)
            self.assertIn("lx", record.final_allocation)

    @parametrize("rows,padded_rows,sencores", [(61, 64, 4), (251, 256, 8)])
    def test_pointwise_splits_padded_rows(self, rows, padded_rows, sencores) -> None:
        """A pointwise op on a row-padded input splits the padded rows across
        all cores.

        ``rows`` is prime with no divisor in 2..``sencores``, so the host extent
        cannot split; ``padded_rows`` is a multiple of ``sencores``. One stick of
        columns leaves the row dim as the only dim that can split, so the total
        split must equal ``sencores``.
        """
        with ts_inductor_config.patch("sencores", sencores):
            x_cpu, x_spyre, ds = self._padded_rows_input(rows, padded_rows)
            out, source_codes = self._compile_and_run(x_spyre)

            # Multiplying by two is exact in fp16.
            torch.testing.assert_close(out.cpu(), x_cpu * 2, atol=0.0, rtol=0.0)
            self.assertEqual(out.device_tensor_layout().device_size, ds)
            self.assertEqual(total_core_split(source_codes[0]), sencores)

    @parametrize("rows,padded_rows,sencores", [(61, 64, 4), (251, 256, 8)])
    def test_broadcast_operand_output_keeps_padding(
        self, rows, padded_rows, sencores
    ) -> None:
        """``t + b``, ``b`` one row of 64 broadcast over ``t``'s padded rows.

        ``b`` is not laid out like the output, so the output's layout is built
        from its host size. It still takes ``t``'s padded rows, which ``b``,
        not reading the rows, does not constrain, and the add splits them as
        ``2 * t`` does (#741 stage 1 item 1).
        """
        with ts_inductor_config.patch("sencores", sencores):
            x_cpu, x_spyre, ds = self._padded_rows_input(
                rows, padded_rows, self._quarters(rows, 64)
            )
            b_cpu = self._quarters(64, seed=1)
            out, source_codes = run_and_get_code(
                torch.compile(torch.add, dynamic=False), x_spyre, b_cpu.to("spyre")
            )

            torch.testing.assert_close(out.cpu(), x_cpu + b_cpu, atol=0.0, rtol=0.0)
            stl = out.device_tensor_layout()
            self.assertEqual(stl.device_size, ds)
            self.assertEqual(stl.valid_elements, {(0, 2): 64, (1,): rows})
            self.assertEqual(total_core_split(source_codes[0]), sencores)

    @parametrize("rows,padded_rows,sencores", [(61, 64, 4), (251, 256, 8)])
    def test_reduction_over_another_dim_keeps_padding(
        self, rows, padded_rows, sencores
    ) -> None:
        """``t.sum(1)`` on ``[rows, 3, 64]`` with the rows padded.

        The sum builds its output layout from its host size, ``[rows, 64]``.
        The rows survive the reduction, so the output takes their padding and
        the sum splits the padded rows, reducing only the 3 (#741 stage 1 item
        1; stage 3's reductions over a non-padded dim).

        Each output is a sum of three multiples of 1/4 no larger than 30 in
        magnitude, exact in dl16, so the comparison uses ``atol=rtol=0``.
        """
        x_cpu = self._quarters(rows, 3, 64)
        base = SpyreTensorLayout([rows, 3, 64], torch.float16)
        ds = list(base.device_size)
        self.assertEqual(ds, [3, 1, rows, 64])  # [k, sticks, rows, 64]
        ds[2] = padded_rows
        stl = SpyreTensorLayout(
            ds, base.stride_map, base.device_dtype, base.valid_elements
        )
        x_spyre = x_cpu.to(device="spyre", device_layout=stl)
        with ts_inductor_config.patch("sencores", sencores):
            out, source_codes = self._compile_and_run(x_spyre, lambda t: t.sum(1))

            torch.testing.assert_close(
                out.cpu(), x_cpu.float().sum(1).half(), atol=0.0, rtol=0.0
            )
            out_stl = out.device_tensor_layout()
            self.assertEqual(out_stl.device_size, [1, padded_rows, 64])
            self.assertEqual(out_stl.valid_elements, {(0, 2): 64, (1,): rows})
            self.assertEqual(total_core_split(source_codes[0]), sencores)

    @parametrize("rows,padded_rows,sencores", [(61, 64, 4), (251, 256, 8)])
    def test_two_padded_operands_keep_padding(
        self, rows, padded_rows, sencores
    ) -> None:
        """``t + u``, both with their rows padded to the same extent: the output
        takes the padding they agree on and the add splits the padded rows."""
        with ts_inductor_config.patch("sencores", sencores):
            t_cpu, t_spyre, ds = self._padded_rows_input(
                rows, padded_rows, self._quarters(rows, 64)
            )
            u_cpu, u_spyre, _ = self._padded_rows_input(
                rows, padded_rows, self._quarters(rows, 64, seed=1)
            )
            out, source_codes = run_and_get_code(
                torch.compile(torch.add, dynamic=False), t_spyre, u_spyre
            )

            torch.testing.assert_close(out.cpu(), t_cpu + u_cpu, atol=0.0, rtol=0.0)
            stl = out.device_tensor_layout()
            self.assertEqual(stl.device_size, ds)
            self.assertEqual(stl.valid_elements, {(0, 2): 64, (1,): rows})
            self.assertEqual(total_core_split(source_codes[0]), sencores)

    def test_reduction_over_a_carried_padded_dim_skips_the_padding(self) -> None:
        """A reduction over the rows of an output that took ``t``'s padding.

        ``y = t + b`` takes ``t``'s padded rows and computes them, so ``y``'s
        padding holds values, unlike a graph input's. ``(y * 0 + 1).sum(0)``
        counts the rows it reduces: it must count the 61 real ones, not the 64
        device rows.
        """

        def f(t, b):
            y = t + b
            return y, (y * 0 + 1).sum(0)

        rows, padded_rows = 61, 64
        with ts_inductor_config.patch("sencores", 4):
            x_cpu, x_spyre, ds = self._padded_rows_input(
                rows, padded_rows, self._quarters(rows, 64)
            )
            b_cpu = self._quarters(64, seed=1)
            (y, count), _ = run_and_get_code(
                torch.compile(f, dynamic=False), x_spyre, b_cpu.to("spyre")
            )

            # The setup holds only if y took the padding.
            self.assertEqual(y.device_tensor_layout().device_size, ds)
            torch.testing.assert_close(y.cpu(), x_cpu + b_cpu, atol=0.0, rtol=0.0)
            torch.testing.assert_close(
                count.cpu(), torch.full((64,), float(rows)).half(), atol=0.0, rtol=0.0
            )

    def test_loop_carry_init_keeps_the_host_extent(self) -> None:
        """A loop carry whose init, ``t + b``, would take ``t``'s padding.

        The loop body updates the carry in place, inside the loop, where
        ``pad_iteration_space`` does not grow it. So the init, which is the
        carry's storage, keeps the host extent rather than holding padding rows
        that no trip writes.

        ``t + b`` and four rows of ``w`` added to it are multiples of 1/4 no
        larger than 180 in magnitude, exact in dl16, so the comparison uses
        ``atol=rtol=0``.
        """

        def f(t, b, w):
            def body(carry, tiles):
                (w_row,) = tiles
                return carry + w_row, None

            return for_each_tile(body, (w,), dims=0, tile_size=1, init=t + b)[0]

        rows, padded_rows = 61, 64
        with ts_inductor_config.patch("sencores", 4):
            x_cpu, x_spyre, _ = self._padded_rows_input(
                rows, padded_rows, self._quarters(rows, 64)
            )
            b_cpu = self._quarters(64, seed=1)
            w_cpu = self._quarters(4, 64, seed=2)
            out, _ = run_and_get_code(
                torch.compile(f, dynamic=False, fullgraph=True),
                x_spyre,
                b_cpu.to("spyre"),
                w_cpu.to("spyre"),
            )

            expected = x_cpu + b_cpu + w_cpu.float().sum(0).half()
            torch.testing.assert_close(out.cpu(), expected, atol=0.0, rtol=0.0)
            stl = out.device_tensor_layout()
            self.assertEqual(stl.device_size, [1, rows, 64])
            self.assertEqual(stl.valid_elements, {(0, 2): 64, (1,): rows})


if __name__ == "__main__":
    unittest.main()
