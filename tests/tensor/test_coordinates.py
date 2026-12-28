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

import contextlib
import itertools
import math
from types import SimpleNamespace
from unittest import mock

import pytest
import sympy

import torch
from torch.testing._internal.common_utils import run_tests, TestCase
from torch._inductor.dependencies import MemoryDep, ReadWrites
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    Reduction,
)
from torch._inductor.virtualized import V
from torch_spyre._C import (
    DataFormats,
    ElementArrangement,
    SpyreTensorLayout,
    get_device_dtype,
)
from torch_spyre._inductor.constants import (
    BATCH_MATMUL_FP8_OP,
    BATCH_MATMUL_OP,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.pass_utils import (
    _check_stick_expr_supported,
    _former_stick_dim_outermost,
    compute_restickify_needed,
    compute_size1_restickify_target,
    dense_relocation_serves_read,
    device_coordinates,
    is_sparse_stl,
    is_stick_expr_offset_free,
    non_stick_reduction_vars,
    output_is_indirectly_mutated,
    restickify_dense_stl_to_sparse,
    sparse_stl_from_host,
    sparse_target_for_unservable_read,
    stick_compatible,
    try_device_coordinates,
)
from torch_spyre._inductor.nonstick_dim_order import _flat_dense_projection_x_layout
from torch_spyre._inductor.propagate_layouts import (
    PropArg,
    _check_supported_input_sticks,
    _find_alt_target_stl,
    _typecast_layouts,
    generate_stl_with_required_stick,
)
from torch_spyre._inductor import views as views_module
from torch_spyre._inductor.views import (
    _compute_coordinates_memo,
    _compute_coordinates_uncached,
    _coordinates_memo_key,
    _decompose_constant_offset,
    align_tensors,
    align_tensors_pure,
    build_alignment_inputs,
    compute_coordinates,
    normalize_coordinates,
    tiling_expr_to_device_expr,
    UnalignedStickSplit,
)
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

p0, p1, p2, p3, p4, p5 = sympy.symbols("p0 p1 p2 p3 p4 p5", integer=True)


class TestCoordinates(TestCase):
    def setUp(self):
        torch.manual_seed(0xAFFE)

    def test_compute_coordinates(self):
        # B, S, E -> B, E/H, S, H
        cx = compute_coordinates(
            [2, 256, 4096],
            [1048576, 4096, 1],
            {p0: 2, p1: 32, p2: 256, p3: 128},
            1048576 * p0 + 128 * p1 + 4096 * p2 + p3,
        )
        self.assertEqual(cx, [p0, p2, 128 * p1 + p3])

        # B, S, E -> B*S, E
        cx = compute_coordinates(
            [2, 256, 4096],
            [1048576, 4096, 1],
            {p0: 512, p1: 4096},
            4096 * p0 + p1,
        )
        self.assertEqual(cx, [p0 // 256, p0 % 256, p1])

        # B, S, E -> B*S, E (explicit Mod in index)
        cx = compute_coordinates(
            [2, 256, 4096],
            [1048576, 4096, 1],
            {p0: 512, p1: 4096},
            4096 * (p0 % 256) + p1,
        )
        self.assertEqual(cx, [0, p0 % 256, p1])

        # B, S, E -> B*S, E (via ModularIndexing)
        cx = compute_coordinates(
            [2, 256, 4096],
            [1048576, 4096, 1],
            {p0: 512, p1: 4096},
            4096 * ModularIndexing(p0, 1, 256) + p1,
        )
        self.assertEqual(cx, [0, p0 % 256, p1])

        # dim of size 1 with stride>0
        cx = compute_coordinates(
            [3, 1, 128],
            [128, 128, 1],
            {p0: 3, p1: 128},
            128 * p0 + p1,
        )
        self.assertEqual(cx, [p0, 0, p1])

        # dim of size 1 with stride<0
        cx = compute_coordinates(
            [3, 1, 128],
            [128, -1, 1],
            {p0: 3, p1: 128},
            128 * p0 + p1,
        )
        self.assertEqual(cx, [p0, 0, p1])

        # dims of size 1
        cx = compute_coordinates(
            [4, 1, 1, 3, 1, 128],
            [384, 384, -1, 128, -1, 1],
            {p0: 4, p1: 1, p2: 1, p3: 3, p4: 1, p5: 128},
            384 * p0 + 128 * p3 + p5,
        )
        self.assertEqual(cx, [p0, 0, 0, p3, 0, p5])

        # dim with stride==0
        cx = compute_coordinates(
            [3, 42, 128],
            [128, 0, 1],
            {p0: 3, p1: 42, p2: 128},
            128 * p0 + p1,
        )
        self.assertEqual(cx, [p0, 0, p1])

        # split(x, dim=0, sections=3)[1]: offset = 5760 * 3 = 17280
        cx = compute_coordinates(
            [9, 15, 384],
            [5760, 384, 1],
            {p0: 3, p1: 15, p2: 384},
            5760 * p0 + 384 * p1 + p2 + 17280,
        )
        self.assertEqual(cx, [p0 + 3, p1, p2])

        # split(x, dim=1, sections=3)[1]: offset = 384 * 5 = 1920
        cx = compute_coordinates(
            [9, 15, 384],
            [5760, 384, 1],
            {p0: 9, p1: 5, p2: 384},
            5760 * p0 + 384 * p1 + p2 + 1920,
        )
        self.assertEqual(cx, [p0, p1 + 5, p2])

        # split(x, dim=2, sections=3)[1]: offset = 1 * 128 = 128
        cx = compute_coordinates(
            [9, 15, 384],
            [5760, 384, 1],
            {p0: 9, p1: 15, p2: 128},
            5760 * p0 + 384 * p1 + p2 + 128,
        )
        self.assertEqual(cx, [p0, p1, p2 + 128])

        # offset spanning dimensions
        cx = compute_coordinates(
            [10, 20, 30],
            [600, 30, 1],
            {p0: 10, p1: 20, p2: 30},
            600 * p0 + 30 * p1 + p2 + 1855,
        )
        # offset 1855 = 3*600 + 1*30 + 25*1
        self.assertEqual(cx, [p0 + 3, p1 + 1, p2 + 25])

        # rows [1:3] of an (A=2, s=2) pair merged into 4 rows: the var fits
        # in the inner dim, but with the offset it carries into the outer one.
        cx = compute_coordinates(
            [2, 2, 9, 64],
            [1152, 576, 64, 1],
            {p0: 2, p1: 576},
            576 * p0 + p1 + 576,
        )
        self.assertEqual(cx, [p0 // 2, p0 % 2 + 1, p1 // 64, p1 % 64])
        # rows [2:4], aligned to the outer dim: no carry.
        cx = compute_coordinates(
            [2, 2, 9, 64],
            [1152, 576, 64, 1],
            {p0: 2, p1: 576},
            576 * p0 + p1 + 1152,
        )
        self.assertEqual(cx, [1, p0, p1 // 64, p1 % 64])
        # A carry must not land on a dim another var walks, including one whose
        # step is a multiple of that dim's stride: p2 (step 2304) walks
        # d0 = [1152, 4608), so carrying p0's rows into d0 would put p0 and p2
        # on one coordinate.  p0 keeps its un-widened term on d1.
        cx = compute_coordinates(
            [4, 2, 9, 64],
            [1152, 576, 64, 1],
            {p0: 2, p1: 576, p2: 2},
            2304 * p2 + 576 * p0 + p1 + 576,
        )
        self.assertEqual(cx[0], 2 * p2)
        self.assertEqual(cx[1], p0 + 1)
        # A padded layout (strides [2048, 100, 1]): the var already runs past
        # the dims it walks without the offset (the padding gap), so the offset
        # needs no carry and nothing is widened (no 25*p0/512 wrap, which
        # asserted in Term.from_coordinate).  Same as before the widening.
        for rows in (20, 21):
            cx = compute_coordinates(
                [6, 2, 100],
                [2048, 100, 1],
                {p0: rows, p1: 100},
                100 * p0 + p1 + 100,
            )
            self.assertEqual(cx, [0, p0 + 1, p1])
        # A row padded to a stick, read with a stick-padded iteration range
        # (d1 over 100 for 99 real columns): the offset reaches the row's tail,
        # not the next row, so there is no carry into the dim d0 walks.  A
        # candidate layout of test_storage_offset_placeholder_stick_dim_padded.
        cx = compute_coordinates(
            [1, 100, 64],
            [6400, 1, 100],
            {p0: 5, p1: 100},
            100 * p0 + p1 + 1,
        )
        self.assertEqual(cx, [0, p1 + 1, p0])
        # A non-linear term (Mod(p2, 4) over 6 positions) makes the in-bounds
        # check inexact, so nothing is widened.
        cx = compute_coordinates(
            [2, 2, 9, 64],
            [1152, 576, 64, 1],
            {p0: 2, p1: 64, p2: 6},
            576 * p0 + 64 * sympy.Mod(p2, 4) + p1 + 576,
        )
        self.assertEqual(cx[0], 0)

    def test_stepped_nonstick_coordinate_bounds(self):
        # A valid ::step slice reaches at most rows - 1, including when
        # rows is not divisible by step. Test both common stick widths.
        for width in (32, 64):
            for rows, step in ((97, 3), (96, 3), (98, 5), (99, 3)):
                with self.subTest(width=width, rows=rows, step=step):
                    count = (rows + step - 1) // step
                    coords = compute_coordinates(
                        [rows, 256 // width, 2, width],
                        [256, width, rows * 256, 1],
                        {p0: 2, p1: count, p2: 256},
                        rows * 256 * p0 + step * 256 * p1 + p2,
                    )
                    self.assertEqual(coords, [step * p1, p2 // width, p0, p2 % width])

    def test_stepped_nonstick_coordinate_preserves_wrap(self):
        # A flattened batch/row axis genuinely crosses the original row
        # boundary. rows=99 exercises landing exactly on the boundary.
        for rows in (97, 99):
            with self.subTest(rows=rows):
                count = (2 * rows + 2) // 3
                coords = compute_coordinates(
                    [rows, 4, 2, 64],
                    [256, 64, rows * 256, 1],
                    {p0: count, p1: 256},
                    3 * 256 * p0 + p1,
                )
                self.assertEqual(
                    coords,
                    [(3 * p0) % rows, p1 // 64, (3 * p0) // rows, p1 % 64],
                )
                # Compare physical addresses at every selected row against
                # the original batch/row coordinates, including the wrap.
                for t in range(count):
                    for c in (0, 63, 64, 255):
                        actual = sum(
                            coord.xreplace({p0: t, p1: c}) * stride
                            for coord, stride in zip(coords, (512, 128, 64, 1))
                        )
                        batch, row = divmod(3 * t, rows)
                        expected = row * 512 + (c // 64) * 128 + batch * 64 + c % 64
                        self.assertEqual(actual, expected)

    def test_stepped_coordinate_last_value_at_boundary(self):
        # max == boundary must retain both the carry and modulo; max ==
        # boundary - 1 may drop them. This catches a strict-comparison error.
        for count in (2, 3):
            coords = compute_coordinates([2, 6], [6, 1], {p0: count}, 3 * p0)
            expected = [0, 3 * p0] if count == 2 else [(3 * p0) // 6, (3 * p0) % 6]
            self.assertEqual(coords, expected)

    def test_flat_read_across_unaligned_rows_wraps_stick_by_row_stride(self):
        # Dense fp16 [8, 65]: device [2, 8, 64], stride_map [64, 65, 1]. Element
        # c0 = 65 is row 1, column 0, so it sits at position 0 of its stick; the
        # stick coordinate must wrap by the row stride 65 first (issue #5872).
        c0 = sympy.Symbol("c0", integer=True, nonnegative=True)
        coords = compute_coordinates([2, 8, 64], [64, 65, 1], {c0: 520}, c0)
        self.assertEqual(coords[-1], sympy.Mod(sympy.Mod(c0, 65), 64))
        for flat in range(520):
            row, col = divmod(flat, 65)
            actual = [int(c.subs({c0: flat})) for c in coords]
            self.assertEqual(actual, [col // 64, row, col % 64], f"c0={flat}")

    def test_wrap_by_every_larger_stride_folds_when_strides_divide(self):
        # Where the larger strides divide each other, the chain folds back to the
        # single wrap, so the coordinates of aligned layouts do not change.
        c0 = sympy.Symbol("c0", integer=True, nonnegative=True)
        coords = compute_coordinates([2, 8, 64], [64, 128, 1], {c0: 1024}, c0)
        self.assertEqual(coords[-1], sympy.Mod(c0, 64))

    def test_wrap_chain_drops_strides_that_a_later_one_divides(self):
        # Device [3, 4, 1, 2, 64], strides [256, 64, 64, 768, 1] (a 4-D aligned
        # tensor): d0 crosses the strides 768 and 256, and 256 divides 768.  The
        # chain Mod(Mod(64*d0, 768), 256) must stay a single wrap.  sympy folds
        # it to 64*Mod(Mod(d0, 12)**2, 4), which is not the same function.
        d0, d2 = sympy.symbols("d0 d2", integer=True, nonnegative=True)
        coords = compute_coordinates(
            [3, 4, 1, 2, 64],
            [256, 64, 64, 768, 1],
            {d0: 24, d2: 64},
            64 * d0 + d2,
        )
        self.assertEqual(coords[1], sympy.Mod(d0, 4))
        self.assertFalse(any(c.has(sympy.Pow) for c in coords))
        for value in range(24):
            actual = [int(c.subs({d0: value, d2: 0})) for c in coords]
            self.assertEqual(actual[:2], [(value % 12) // 4, value % 4], f"d0={value}")
            self.assertEqual(actual[3], value // 12, f"d0={value}")

    def test_compute_coordinates_mixed_radix_flattened_dim(self):
        """A flattened H*D loop maps back to separate H and D coordinates."""
        lq, hd = sympy.symbols("lq hd", integer=True, nonnegative=True)
        with V.set_graph_handler(SimpleNamespace()):
            repeat_info: dict = {}
            cx = compute_coordinates(
                [1, 32, 64, 128],
                [262144, 8192, 128, 1],
                {lq: 64, hd: 4096},
                128 * lq
                + 8192 * ModularIndexing(hd, 128, 32)
                + ModularIndexing(hd, 1, 128),
                repeat_info_out=repeat_info,
            )
            self.assertEqual(
                cx,
                [0, sympy.Mod(FloorDiv(hd, 128), 32), lq, sympy.Mod(hd, 128)],
            )

            terms = normalize_coordinates(
                {lq: 64, hd: 4096},
                [1, 32, 64, 128],
                cx,
                lambda: sympy.Symbol("z0"),
            )
            high_digit = next(
                term for term in terms if term.var == hd and term.dim_size == 32
            )
            self.assertEqual(high_digit.den, 128)
            self.assertEqual(high_digit.mod, 4096)

            iteration_space, tensors, remap = align_tensors(
                {lq: (64, 1), hd: (4096, 1)},
                [{"elems_per_stick": 64, "size": [1, 32, 64, 128], "coordinates": cx}],
                repeat_info=repeat_info,
            )
            self.assertEqual(iteration_space[hd][0], 128)
            self.assertEqual(remap[hd][0], (hd, 1))
            high_var = remap[hd][1][0]
            self.assertEqual(iteration_space[high_var][0], 32)
            self.assertTrue(all(size > 0 for size in tensors[0]["size"]))

    def test_align_tensors_rejects_internal_boundary_inside_stick(self):
        """A peer's factorization must not split an int32 physical stick."""
        entry, head, width = sympy.symbols(
            "entry head width", integer=True, nonnegative=True
        )
        indirect = sympy.Symbol("indirect", integer=True, nonnegative=True)
        tensors = [
            {
                "elems_per_stick": 32,
                "size": [2, 32],
                "coordinates": [
                    sympy.floor(entry / 32),
                    sympy.Mod(entry, 32),
                ],
            },
            {
                "elems_per_stick": 64,
                "size": [128, 8, 4, 1, 64],
                "coordinates": [
                    head + 8 * sympy.Mod(entry, 16),
                    sympy.floor(entry / 16),
                    sympy.floor(width / 64),
                    sympy.S.Zero,
                    sympy.Mod(width, 64),
                ],
            },
            {
                "elems_per_stick": 64,
                "size": [128, 8, 4, 1, 64],
                "coordinates": [
                    indirect,
                    head,
                    sympy.floor(width / 64),
                    sympy.S.Zero,
                    sympy.Mod(width, 64),
                ],
            },
        ]

        with self.assertRaisesRegex(
            UnalignedStickSplit,
            r"boundary 16 for entry cuts tensor 0.*stick of 32",
        ):
            align_tensors(
                {entry: (64, 2), head: (8, 1), width: (256, 1)},
                tensors,
                {indirect: 128},
            )

    def test_align_tensors_rejects_nonzero_truncated_stick_split(self):
        """Reject a sub-stick split even when integer division is nonzero."""
        entry, head, width = sympy.symbols(
            "entry head width", integer=True, nonnegative=True
        )
        tensors = [
            {
                "elems_per_stick": 32,
                "size": [3, 32],
                "coordinates": [
                    sympy.floor(entry / 32),
                    sympy.Mod(entry, 32),
                ],
            },
            {
                "elems_per_stick": 64,
                "size": [384, 2, 4, 1, 64],
                "coordinates": [
                    head + 8 * sympy.Mod(entry, 48),
                    sympy.floor(entry / 48),
                    sympy.floor(width / 64),
                    sympy.S.Zero,
                    sympy.Mod(width, 64),
                ],
            },
        ]

        with self.assertRaisesRegex(
            UnalignedStickSplit,
            r"boundary 48 for entry cuts tensor 0.*stick of 32",
        ):
            align_tensors(
                {entry: (96, 3), head: (8, 1), width: (256, 1)},
                tensors,
            )

    def test_align_tensors_accepts_noncanonical_stick_variable_split(self):
        """A shared variable need not describe canonical outer-stick tiling."""
        entry = sympy.Symbol("entry", integer=True, nonnegative=True)
        _, aligned, _ = align_tensors(
            {entry: (4, 2)},
            [
                {
                    "elems_per_stick": 64,
                    "size": [2, 64],
                    "coordinates": [sympy.floor(entry / 2), entry],
                }
            ],
        )

        self.assertTrue(all(size > 0 for tensor in aligned for size in tensor["size"]))

    def test_align_tensors_rejects_stick_term_with_unsplit_mod(self):
        """A stick-size den and mod on a non-stick dim must raise.

        ``(x % 64) // 64`` has den and mod equal to the tensor's own stick size, so
        neither is a split point.  Decomposing it would turn the term's dim into a
        size-0 device dim, a wrong layout rather than a crash.
        """
        x = sympy.Symbol("x", integer=True, nonnegative=True)
        tensors = [
            {
                "elems_per_stick": 64,
                "size": [2, 64],
                "coordinates": [sympy.floor(sympy.Mod(x, 64) / 64), sympy.Mod(x, 64)],
            }
        ]

        with self.assertRaisesRegex(Unsupported, "not a split point"):
            align_tensors({x: (64, 1)}, tensors)

    def test_align_tensors_accepts_stick_aligned_source(self):
        """A dense scatter source contributes no sub-stick index boundary."""
        entry, head, width = sympy.symbols(
            "entry head width", integer=True, nonnegative=True
        )
        tensors = [
            {
                "elems_per_stick": 32,
                "size": [2, 32],
                "coordinates": [
                    sympy.floor(entry / 32),
                    sympy.Mod(entry, 32),
                ],
            },
            {
                "elems_per_stick": 64,
                "size": [64, 8, 4, 1, 64],
                "coordinates": [
                    entry,
                    head,
                    sympy.floor(width / 64),
                    sympy.S.Zero,
                    sympy.Mod(width, 64),
                ],
            },
        ]

        _, aligned, _ = align_tensors(
            {entry: (64, 2), head: (8, 1), width: (256, 1)}, tensors
        )

        self.assertTrue(all(size > 0 for tensor in aligned for size in tensor["size"]))
        # The int32 tensor has one stick dim (eps 32), so its stick coordinate
        # is the whole in-stick index.
        self.assertEqual(aligned[0]["size"][-1], 32)
        self.assertEqual(aligned[0]["coordinates"][-1].free_symbols, {entry})

    def test_align_tensors_two_dim_stick_coordinates(self):
        """A QFP8WT [.., 64, 2] stick keeps Mod(n, 64) and Mod(k, 2)."""
        n, k = sympy.symbols("n k", integer=True, nonnegative=True)
        _, aligned, _ = align_tensors(
            {n: (256, 1), k: (16, 1)},
            [
                {
                    "elems_per_stick": 128,
                    "size": [4, 8, 64, 2],
                    "coordinates": [
                        sympy.floor(n / 64),
                        sympy.floor(k / 2),
                        sympy.Mod(n, 64),
                        sympy.Mod(k, 2),
                    ],
                }
            ],
        )

        self.assertEqual(aligned[0]["size"][-2:], [64, 2])
        self.assertEqual(aligned[0]["coordinates"][-2:], [n % 64, k % 2])

    def test_align_tensors_rejects_two_dim_stick_with_nonunit_den(self):
        """A partial two-dim run [2, 32] at eps 64 has den 32; reject it."""
        entry = sympy.Symbol("entry", integer=True, nonnegative=True)
        with self.assertRaisesRegex(Unsupported, "den == 1"):
            align_tensors(
                {entry: (64, 1)},
                [
                    {
                        "elems_per_stick": 64,
                        "size": [2, 32],
                        "coordinates": [
                            sympy.floor(entry / 32),
                            sympy.Mod(entry, 32),
                        ],
                    }
                ],
            )

    def test_align_tensors_rejects_non_trailing_stick_run(self):
        """[2, 1, 32] at eps 64 has stick dims [0, 2]; reject it."""
        entry = sympy.Symbol("entry", integer=True, nonnegative=True)
        with self.assertRaisesRegex(Unsupported, "trailing"):
            align_tensors(
                {entry: (64, 1)},
                [
                    {
                        "elems_per_stick": 64,
                        "size": [2, 1, 32],
                        "coordinates": [
                            sympy.floor(entry / 32),
                            sympy.S.Zero,
                            sympy.Mod(entry, 32),
                        ],
                    }
                ],
            )

    def test_align_tensors_accepts_partial_stick_endpoint(self):
        """A short final stick is legal because its endpoint is not a split."""
        entry = sympy.Symbol("entry", integer=True, nonnegative=True)
        _, aligned, _ = align_tensors(
            {entry: (7, 1)},
            [
                {
                    "elems_per_stick": 32,
                    "size": [1, 32],
                    "coordinates": [
                        sympy.floor(entry / 32),
                        sympy.Mod(entry, 32),
                    ],
                },
                {
                    "elems_per_stick": 64,
                    "size": [7, 64],
                    "coordinates": [entry, sympy.S.Zero],
                },
            ],
        )

        self.assertTrue(all(size > 0 for tensor in aligned for size in tensor["size"]))

    def test_compute_coordinates_rejects_overlapping_moduli(self):
        """Multiple Mods remain unsupported unless they form one digit chain."""
        with self.assertRaisesRegex(Unsupported, "multiple Mod"):
            compute_coordinates(
                [4, 6],
                [6, 1],
                {p0: 24},
                6 * (p0 % 4) + p0 % 6,
            )

    def test_compute_coordinates_rejects_fractional_mixed_radix_coefficient(self):
        """An unsupported digit scale is rejected before normalization."""
        with self.assertRaisesRegex(Unsupported, "multiple Mod"):
            compute_coordinates(
                [4, 6],
                [6, 1],
                {p0: 24},
                sympy.Rational(3, 2) * (p0 % 4) + 6 * sympy.Mod(FloorDiv(p0, 4), 6),
            )

    def test_compute_device_coordinates(self):
        # B, S, E -> B, E/H, S, H
        cx = compute_coordinates(
            [256, 64, 2, 64],
            [4096, 64, 1048576, 1],
            {p0: 2, p1: 32, p2: 256, p3: 128},
            1048576 * p0 + 128 * p1 + 4096 * p2 + p3,
        )
        self.assertEqual(cx, [p2, 2 * p1 + p3 // 64, p0, p3 % 64])

        # B, S, E -> B*S, E
        cx = compute_coordinates(
            [256, 64, 2, 64],
            [4096, 64, 1048576, 1],
            {p0: 512, p1: 4096},
            4096 * p0 + p1,
        )
        self.assertEqual(cx, [p0 % 256, p1 // 64, p0 // 256, p1 % 64])

        # split(x, dim=0, sections=3)[1]: offset = 5760 * 3 = 17280
        cx = compute_coordinates(
            [15, 6, 9, 64],
            [384, 64, 5760, 1],
            {p0: 3, p1: 15, p2: 384},
            5760 * p0 + 384 * p1 + p2 + 17280,
        )
        self.assertEqual(cx, [p1, p2 // 64, p0 + 3, p2 % 64])

        # split(x, dim=1, sections=3)[1]: offset = 384 * 5 = 1920
        cx = compute_coordinates(
            [15, 6, 9, 64],
            [384, 64, 5760, 1],
            {p0: 9, p1: 5, p2: 384},
            5760 * p0 + 384 * p1 + p2 + 1920,
        )
        self.assertEqual(cx, [p1 + 5, p2 // 64, p0, p2 % 64])

        # split(x, dim=2, sections=3)[1]: offset = 1 * 128 = 128
        cx = compute_coordinates(
            [15, 6, 9, 64],
            [384, 64, 5760, 1],
            {p0: 9, p1: 15, p2: 128},
            5760 * p0 + 384 * p1 + p2 + 128,
        )
        self.assertEqual(cx, [p1, p2 // 64 + 2, p0, p2 % 64])

        # non-contiguous strides with offset
        cx = compute_coordinates(
            [256, 64, 2, 64],
            [4096, 64, 1048576, 1],
            {p0: 2, p1: 32, p2: 256, p3: 128},
            1048576 * p0 + 128 * p1 + 4096 * p2 + p3 + 200,
        )
        # offset 200 = 0*1048576 + 0*4096 + 3*64 + 8*1
        self.assertEqual(cx, [p2, 2 * p1 + p3 // 64 + 3, p0, p3 % 64 + 8])

        # splitting the stick dimension
        cx = compute_coordinates(
            [15, 6, 9, 64],
            [384, 64, 5760, 1],
            {p0: 9, p1: 15, p2: 128},
            5760 * p0 + 384 * p1 + p2 + 128,
        )
        self.assertEqual(cx, [p1, p2 // 64 + 2, p0, p2 % 64])

    def test_compute_coordinates_accepts_bare_int_index(self):
        # A rank-0 access (``x[i]`` of a 1-D tensor) has no index variables, so
        # a caller building ``offset + sum(stride * var)`` over an empty range
        # hands over a plain Python int. It must be treated as the constant
        # index it is, not fail on the sympy API (issue #4330). int64 lands on
        # the device as int32: 40 elements -> 2 sticks of 32.
        self.assertEqual(compute_coordinates([2, 32], [32, 1], {}, 32), [1, 0])
        self.assertEqual(compute_coordinates([2, 32], [32, 1], {}, 33), [1, 1])
        self.assertEqual(compute_coordinates([2, 32], [32, 1], {}, 0), [0, 0])

    def test_offset_across_padded_row_stays_stick_offset_free(self):
        # Regression: a non-stick offset on a padded row (row width not a
        # multiple of elem_in_stick) must not leak a residual onto the stick
        # coordinate. See _decompose_constant_offset.
        cases = [
            (
                "single_row",  # base=(4,100) fp16 [1:, :], offset=100 == 1 row
                [2, 4, 64],
                [64, 100, 1],
                {p0: 3, p1: 100},
                100 + 100 * p0 + p1,
                [p1 // 64, p0 + 1, p1 % 64],
            ),
            (
                "multi_row",  # base=(5,100)[2:, :], offset=200 == 2 rows
                [2, 5, 64],
                [64, 100, 1],
                {p0: 3, p1: 100},
                200 + 100 * p0 + p1,
                [p1 // 64, p0 + 2, p1 % 64],
            ),
            (
                "wider_padding",  # base=(4,130) pads to 192 (3 sticks), [1:, :]
                [3, 4, 64],
                [64, 130, 1],
                {p0: 3, p1: 130},
                130 + 130 * p0 + p1,
                [p1 // 64, p0 + 1, p1 % 64],
            ),
            (
                "multi_dim",  # base=(3,3,100)[1:, :, :], offset=300 == 1 block
                [2, 3, 3, 64],
                [64, 300, 100, 1],
                {p0: 2, p1: 3, p2: 100},
                300 + 300 * p0 + 100 * p1 + p2,
                [p2 // 64, p0 + 1, p1, p2 % 64],
            ),
            (
                "middle_dim",  # base=(3,5,100)[:, 2:, :], offset=200 == 2 rows
                [2, 3, 5, 64],
                [64, 500, 100, 1],
                {p0: 3, p1: 3, p2: 100},
                200 + 500 * p0 + 100 * p1 + p2,
                [p2 // 64, p0, p1 + 2, p2 % 64],
            ),
        ]
        for label, size, stride, var_ranges, index, expected in cases:
            with self.subTest(label):
                cx = compute_coordinates(size, stride, var_ranges, index)
                self.assertEqual(cx, expected)

    def test_decompose_constant_offset_unpeelable_falls_back(self):
        # remaining != 0 after peeling every dim -> return False, untouched.
        coordinates = [sympy.S.Zero, sympy.S.Zero]
        handled = _decompose_constant_offset(
            sympy.Integer(1), [10, 10], [200, 2], coordinates
        )
        self.assertFalse(handled)
        self.assertEqual(coordinates, [sympy.S.Zero, sympy.S.Zero])

    def test_decompose_constant_offset_rejects_symbolic_offset(self):
        # A genuinely symbolic offset can't be compared against a concrete
        # stride, so this raises rather than silently mis-peeling -- which is
        # why compute_coordinates guards this call with `not offset.free_symbols`.
        s0 = sympy.Symbol("s0", integer=True, nonnegative=True)
        with self.assertRaises(TypeError):
            _decompose_constant_offset(
                s0, [10, 10], [200, 2], [sympy.S.Zero, sympy.S.Zero]
            )


class TestComputeCoordinatesMemo(TestCase):
    """compute_coordinates is memoized on its arguments; a hit must be
    indistinguishable from computing the answer again."""

    def setUp(self):
        _compute_coordinates_memo.cache_clear()

    def _mixed_radix_call(self, repeat_info):
        lq, hd = sympy.symbols("lq hd", integer=True, nonnegative=True)
        return compute_coordinates(
            [1, 32, 64, 128],
            [262144, 8192, 128, 1],
            {lq: 64, hd: 4096},
            128 * lq
            + 8192 * ModularIndexing(hd, 128, 32)
            + ModularIndexing(hd, 1, 128),
            repeat_info_out=repeat_info,
        )

    def test_a_hit_returns_what_the_uncached_call_returns(self):
        lq, hd = sympy.symbols("lq hd", integer=True, nonnegative=True)
        args = (
            [1, 32, 64, 128],
            [262144, 8192, 128, 1],
            {lq: 64, hd: 4096},
            128 * lq
            + 8192 * ModularIndexing(hd, 128, 32)
            + ModularIndexing(hd, 1, 128),
        )
        with V.set_graph_handler(SimpleNamespace()):
            expected_info: dict = {}
            expected = _compute_coordinates_uncached(*args, None, expected_info)
            first_info: dict = {}
            first = self._mixed_radix_call(first_info)
            second_info: dict = {}
            second = self._mixed_radix_call(second_info)
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        self.assertEqual(first_info, expected_info)
        self.assertEqual(second_info, expected_info)
        info = _compute_coordinates_memo.cache_info()
        self.assertEqual((info.misses, info.hits), (1, 1))

    def test_each_caller_gets_its_own_list_and_repeat_info(self):
        with V.set_graph_handler(SimpleNamespace()):
            first_info: dict = {}
            first = self._mixed_radix_call(first_info)
            expected, expected_info = list(first), repr(first_info)
            # Callers edit what they are handed; the memo must not see it.
            first[0] = sympy.Symbol("edited")
            for info in first_info.values():
                info["kind"] = "edited"
                for digit in info.get("digits", ()):
                    digit["coeff"] = -1
            second_info: dict = {}
            second = self._mixed_radix_call(second_info)
        self.assertEqual(second, expected)
        self.assertEqual(repr(second_info), expected_info)

    def test_an_error_is_raised_every_time_and_not_memoized(self):
        for _ in range(2):
            with self.assertRaisesRegex(Unsupported, "runs backwards"):
                compute_coordinates(
                    [4, 64], [64, 1], {p0: 4, p1: 64}, 192 - 64 * p0 + p1
                )
        self.assertEqual(_compute_coordinates_memo.cache_info().currsize, 0)

    def test_graph_dependent_calls_are_not_memoized(self):
        # A symbolic range or a dynamic size symbol is compared through
        # V.graph's size hints, so the arguments alone do not decide the result.
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        self.assertIsNone(
            _coordinates_memo_key(
                [4, 64], [64, 1], {p0: s0, p1: 64}, 64 * p0 + p1, None
            )
        )
        self.assertIsNone(
            _coordinates_memo_key([4, 64], [64, 1], {p1: 64}, 64 * s0 + p1, None)
        )
        self.assertIsNotNone(
            _coordinates_memo_key([4, 64], [64, 1], {p0: 4, p1: 64}, 64 * p0 + p1, None)
        )


class TestAlignTensorsStridedTerm(TestCase):
    """A coordinate that steps over a device dim (``2*d1``) must keep the dim's
    footprint exact (issue #4050).

    ``h.view(B, L, H, D)[..., :64]`` on a ``[B, L, H*D]`` input reads the
    stick-tile dim as ``2*d1``: one head is two sticks and the slice keeps one.
    """

    def _tensors(self, stick_coord):
        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)
        it_space = {d0: (sympy.Integer(8), 1), d1: (sympy.Integer(4), 1), d2: (64, 1)}
        zero = sympy.S.Zero
        inp = {
            "elems_per_stick": 64,
            "size": [8, 8, 1, 64],
            "coordinates": [d0, stick_coord(d1), zero, d2],
        }
        out = {
            "elems_per_stick": 64,
            "size": [4, 1, 1, 8, 64],
            "coordinates": [d1, zero, zero, d0, d2],
        }
        return (d0, d1, d2), it_space, inp, out

    def test_stride_realized_as_gap_keeps_footprint(self):
        (d0, d1, d2), it_space, inp, out = self._tensors(lambda d1: 2 * d1)
        new_it_space, tensors, _ = align_tensors(it_space, [inp, out])
        aligned_in = tensors[0]
        # 8 rows x 8 sticks x 64: a stride-2 walk over 4 heads must not inflate
        # the stick-tile dim to 8 iterations *and* add a gap of 2 (it did, and
        # doubled the row stride so output row l read input row 2*l).
        self.assertEqual(sympy.prod(aligned_in["size"]), 8 * 8 * 64)
        sizes = [int(s) for s in aligned_in["size"]]
        gap_idx = sizes.index(2)
        self.assertEqual(sizes[gap_idx - 1], 4, "stick-tile dim counted in iterations")
        self.assertEqual(aligned_in["coordinates"][gap_idx - 1], d1)
        # Even without a residual offset the gap dim hangs off a synthetic size-1
        # variable: a variable-free gap dim is misaddressed by the backend.
        gap_coord = aligned_in["coordinates"][gap_idx]
        self.assertEqual(len(gap_coord.free_symbols), 1)
        z = next(iter(gap_coord.free_symbols))
        self.assertEqual(gap_coord, z)
        self.assertEqual(new_it_space[z][0], 1)

    def test_stride_with_residual_offset_selects_gap_position(self):
        """``2*d1 + 1`` (e.g. ``[..., 64:]`` or ``[:, 1::2]``) keeps the +1.

        The residual is below the stride, so it cannot live on the variable's
        own coordinate; it hangs off a synthetic size-1 variable in the gap dim,
        the same way an elided dim with an offset is restored.
        """
        (d0, d1, d2), it_space, inp, out = self._tensors(lambda d1: 2 * d1 + 1)
        new_it_space, tensors, _ = align_tensors(it_space, [inp, out])
        aligned_in = tensors[0]
        self.assertEqual(sympy.prod(aligned_in["size"]), 8 * 8 * 64)
        sizes = [int(s) for s in aligned_in["size"]]
        gap_coord = aligned_in["coordinates"][sizes.index(2)]
        synthetic = gap_coord.free_symbols
        self.assertEqual(len(synthetic), 1)
        z = next(iter(synthetic))
        self.assertEqual(gap_coord, z + 1)
        self.assertEqual(new_it_space[z][0], 1)
        # The other tensor gains a size-1 dim for the synthetic variable.
        self.assertIn(z, {s for c in tensors[1]["coordinates"] for s in c.free_symbols})

    def test_outer_stride_partial_group_preserves_addresses(self):
        # The final group need not be physically padded: only the selected
        # coordinates are accessed. Compare the complete address expressions,
        # including offsets, after alignment introduces its synthetic gap.
        r, c = sympy.symbols("r c", integer=True, nonnegative=True)
        for rows, step, start in [(97, 3, 0), (98, 5, 0), (97, 3, 1), (7, 3, 3)]:
            for width in (32, 64):
                for leading_unit in (False, True):
                    with self.subTest(
                        rows=rows,
                        step=step,
                        start=start,
                        width=width,
                        leading_unit=leading_unit,
                    ):
                        count = len(range(start, rows, step))
                        inp = {
                            "elems_per_stick": width,
                            "size": [rows, width],
                            "coordinates": [step * r + start, c],
                        }
                        out = {
                            "elems_per_stick": width,
                            "size": [count, width],
                            "coordinates": [r, c],
                        }
                        if leading_unit:
                            inp["size"].insert(0, 1)
                            inp["coordinates"].insert(0, sympy.S.Zero)
                        space, tensors, _ = align_tensors(
                            {r: (count, 1), c: (width, 1)}, [inp, out]
                        )
                        synthetic = {v: 0 for v in space if v not in (r, c)}
                        for v in synthetic:
                            self.assertEqual(space[v][0], 1)
                        for tensor, expected in zip(
                            tensors, [(step * r + start) * width + c, r * width + c]
                        ):
                            address = sympy.S.Zero
                            for extent, coord in zip(
                                tensor["size"], tensor["coordinates"]
                            ):
                                address = address * extent + coord
                            # Alignment may retain floor(c / width); it is
                            # zero throughout the column iteration range.
                            for column in range(width):
                                substitutions = {**synthetic, c: column}
                                self.assertEqual(
                                    sympy.expand(address.xreplace(substitutions)),
                                    sympy.expand(expected.xreplace(substitutions)),
                                )
                        self.assertLess(
                            (start + step * (count - 1)) * width + width - 1,
                            rows * width,
                        )

    def test_outer_stride_partial_group_rejects_out_of_bounds(self):
        r, c = sympy.symbols("r c", integer=True, nonnegative=True)
        for count, start in [(34, 0), (33, 1), (33, -1)]:
            with self.subTest(count=count, start=start):
                with self.assertRaisesRegex(Unsupported, "does not divide"):
                    align_tensors(
                        {r: (count, 1), c: (64, 1)},
                        [
                            {
                                "elems_per_stick": 64,
                                "size": [97, 64],
                                "coordinates": [3 * r + start, c],
                            },
                            {
                                "elems_per_stick": 64,
                                "size": [count, 64],
                                "coordinates": [r, c],
                            },
                        ],
                    )

    def test_stride_not_dividing_dim_is_rejected(self):
        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)
        it_space = {d0: (8, 1), d1: (3, 1), d2: (64, 1)}
        zero = sympy.S.Zero
        inp = {
            "elems_per_stick": 64,
            "size": [8, 7, 1, 64],
            "coordinates": [d0, 2 * d1, zero, d2],
        }
        out = {
            "elems_per_stick": 64,
            "size": [3, 1, 1, 8, 64],
            "coordinates": [d1, zero, zero, d0, d2],
        }
        with self.assertRaisesRegex(Unsupported, "does not divide"):
            align_tensors(it_space, [inp, out])


class TestUnrepresentableStickCandidates(TestCase):
    """Cover the skip-unrepresentable-candidate behavior added for the
    ``floor(var/N)`` cross-stick crash (transpose feeding a matmul).

    A candidate device layout can have a stick expression the backend cannot
    represent (e.g. ``floor(d2/128)``). ``device_coordinates`` raises
    ``Unsupported`` on such sticks; the enumeration sites use
    ``try_device_coordinates`` to skip them instead of aborting the compile
    when another candidate is valid.
    """

    def _dtype(self):
        # Device data format for fp16 (SEN169_FP16); read off a scratch STL so
        # the test does not hard-code the enum value.
        return SpyreTensorLayout([1, 1], torch.float16).device_dtype

    def _traced_scenario(self):
        """The exact (dep, unrepresentable STL, representable STL) triple from
        the Granite SDPA linear-projection failure.

        dep index ``4096*d0 + d2`` over ranges {d0:512, d1:4096, d2:4096}:
          * bad  STL -> stick expr ``floor(d2/128)`` (cross-stick, unrepresentable)
          * good STL -> stick expr ``d2`` (bare var, representable)
        """
        dev = self._dtype()
        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)
        dep = MemoryDep("buf", 4096 * d0 + d2, (d0, d1, d2), (512, 4096, 4096))
        bad = SpyreTensorLayout(
            [512, 128, 1, 1, 64],
            [4096, 1, 8192, 0, 128],
            dev,
            {(0,): 512, (1,): 128, (3,): 1, (2, 4): 64},
        )
        good = SpyreTensorLayout(
            [512, 1, 1, 64],
            [4096, 0, 0, 1],
            dev,
            {(0,): 512, (1, 3): 1, (2,): 1},
        )
        return dep, bad, good

    def test_device_coordinates_raises_try_returns_none(self):
        dep, bad, good = self._traced_scenario()
        # The strict variant raises on the unrepresentable stick ...
        with self.assertRaises(Unsupported):
            device_coordinates(bad, dep, None)
        # ... while the non-raising variant returns None for it.
        self.assertIsNone(try_device_coordinates(bad, dep, None))
        # A representable candidate still returns coordinates from both.
        self.assertIsNotNone(try_device_coordinates(good, dep, None))
        d2 = sympy.Symbol("d2", integer=True, nonnegative=True)
        self.assertEqual(device_coordinates(good, dep, None)[-1].free_symbols, {d2})

    def test_reversed_dim_rejected(self):
        # prims.rev / Tensor.flip(0) on a (4, 64) tensor reads
        # x[64*(3 - p0) + p1], i.e. p0 carries a negative coefficient.  No
        # device coordinate can walk a dim backwards, and the term used to be
        # dropped silently, leaving coord=3 for every p0 (issue #3558).
        with self.assertRaisesRegex(Unsupported, "runs backwards"):
            compute_coordinates(
                [4, 64],
                [64, 1],
                {p0: 4, p1: 64},
                192 - 64 * p0 + p1,
            )

        # Same for a reversal of the innermost (stick) dim.
        with self.assertRaisesRegex(Unsupported, "runs backwards"):
            compute_coordinates(
                [4, 64],
                [64, 1],
                {p0: 4, p1: 64},
                64 * p0 - p1 + 63,
            )

        # The guard keys off the direction of travel, not the sign of ``step``:
        # an ascending term whose ``step`` is dragged negative by a constant
        # folded into it must still be accepted.
        cx = compute_coordinates(
            [4, 64],
            [64, 1],
            {p0: 4, p1: 64},
            64 * p0 + p1 - 5,
        )
        self.assertEqual(len(cx), 2)

        # The ordinary ascending access is untouched.
        cx = compute_coordinates(
            [4, 64],
            [64, 1],
            {p0: 4, p1: 64},
            64 * p0 + p1,
        )
        self.assertEqual(cx, [p0, p1])

    def test_check_supported_input_sticks_tolerates_mixed_list(self):
        # arg with one unrepresentable candidate and one valid one: the guard
        # must not raise (it previously aborted the whole compile).
        dep, bad, good = self._traced_scenario()
        arg = PropArg(dep, None, [bad, good])
        _check_supported_input_sticks([arg], "batchmatmul")  # must not raise

    def test_check_supported_input_sticks_all_unrepresentable(self):
        # When every candidate is unrepresentable the guard still does not
        # raise here (the hard failure comes later, from layout selection).
        dep, bad, _ = self._traced_scenario()
        arg = PropArg(dep, None, [bad])
        _check_supported_input_sticks([arg], "batchmatmul")  # must not raise


class TestFactorizedMatmulCandidates(TestCase):
    def _scenario(self, layouts):
        lq, generated, contraction = sympy.symbols(
            "lq generated contraction", integer=True, nonnegative=True
        )
        dep = MemoryDep(
            "x",
            4096 * lq + contraction,
            (lq, generated, contraction),
            (8, 4096, 4096),
        )
        host = FixedLayout(
            torch.device("cpu"),
            torch.float16,
            [1, 8, 4096],
            [32768, 4096, 1],
        )
        return PropArg(dep, host, layouts), contraction

    def _same_graph_attention_scenario(
        self,
        host_stride=(262144, 4096, 128, 1),
        contraction_range=4096,
    ):
        """SDPA's BLHD producer viewed as BL(H*D) by a fused o_proj."""
        lq, generated, contraction = sympy.symbols(
            "lq generated contraction", integer=True, nonnegative=True
        )
        dep = MemoryDep(
            "x",
            4096 * lq + contraction,
            (lq, generated, contraction),
            (64, 4096, contraction_range),
        )
        host_size = [1, 64, 32, 128]
        host = FixedLayout(
            torch.device("cpu"),
            torch.float16,
            host_size,
            list(host_stride),
        )
        if tuple(host_stride) == (262144, 4096, 128, 1):
            source = SpyreTensorLayout(
                [64, 2, 32, 64],
                [4096, 64, 128, 1],
                get_device_dtype(torch.float16),
                {(0,): 64, (2,): 32, (1, 3): 128},
            )
        else:
            source = SpyreTensorLayout(
                host_size,
                list(host_stride),
                torch.float16,
                [0, 1, 2, 3],
            )
        return PropArg(dep, host, [source]), contraction, source

    def test_canonicalization_is_independent_of_candidate_order(self):
        """Canonical layout is returned regardless of candidate list order."""
        dtype = get_device_dtype(torch.float16)
        factorized = SpyreTensorLayout(
            [8, 2, 32, 64],
            [4096, 64, 128, 1],
            dtype,
            {(0,): 8, (2,): 32, (1, 3): 128},
        )
        canonical = SpyreTensorLayout(
            [1, 8, 4096], [32768, 4096, 1], torch.float16, [0, 1, 2]
        )

        for layouts in ([factorized, canonical], [canonical, factorized]):
            with self.subTest(first=layouts[0]):
                arg, contraction = self._scenario(layouts)
                result = generate_stl_with_required_stick(
                    arg, contraction, BATCH_MATMUL_OP, "x"
                )
                self.assertEqual(result, canonical)

    def test_canonicalizes_same_graph_attention_flatten(self):
        """Contiguous H,D producer dims become one o_proj contraction dim."""
        arg, contraction, source = self._same_graph_attention_scenario()
        expected = SpyreTensorLayout(
            [1, 64, 4096],
            [262144, 4096, 1],
            torch.float16,
            [0, 1, 2],
        )

        result = generate_stl_with_required_stick(
            arg, contraction, BATCH_MATMUL_OP, "x"
        )

        self.assertEqual(result, expected)
        with V.set_graph_handler(SimpleNamespace()):
            self.assertEqual(
                device_coordinates(result, arg.dep, None),
                [
                    arg.dep.var_names[0],
                    sympy.floor(contraction / 64),
                    0,
                    sympy.Mod(contraction, 64),
                ],
            )

    def test_rejects_noncontiguous_or_partial_factorized_chain(self):
        """Only a gap-free mixed-radix view, windowed on whole inner dims, collapses."""
        scenarios = (
            # Heads stride 256 over a 128-wide D leaves a gap between heads.
            self._same_graph_attention_scenario(host_stride=(262144, 4096, 256, 1)),
            # 2000 elements end in the middle of a head (not a multiple of D).
            self._same_graph_attention_scenario(contraction_range=2000),
        )
        for arg, contraction, source in scenarios:
            with self.subTest(
                stride=arg.layout.stride,
                contraction_range=arg.dep.ranges[contraction],
            ):
                with self.assertRaisesRegex(Unsupported, "contiguous host dimension"):
                    generate_stl_with_required_stick(
                        arg, contraction, BATCH_MATMUL_OP, "x"
                    )

    def test_windowed_factorized_chain_collapses_to_the_full_chain(self):
        """A contraction var covering whole heads of a gap-free view collapses.

        A ``for_each_tile`` over head groups reads one window of the chain
        (here 16 of 32 heads, 2048 of 4096 elements); the window's position
        enters through the loop index, not the host coordinates.  The canonical
        layout must span the whole chain, not just the window.
        """
        arg, contraction, _ = self._same_graph_attention_scenario(
            contraction_range=2048
        )
        result = generate_stl_with_required_stick(
            arg, contraction, BATCH_MATMUL_OP, "x"
        )
        self.assertEqual(list(result.device_size), [64, 64, 1, 64])
        self.assertEqual(list(result.stride_map), [4096, 64, 0, 1])

    def test_outer_loop_var_in_the_head_coordinate_collapses_the_whole_chain(self):
        """An outer variable added to the head coordinate does not block collapse.

        The dep index ``4096*outer + contraction`` makes the head coordinate
        ``32*outer + floor(contraction/128)``: a loop variable selects a group of
        32 heads and the contraction variable walks one group.  Only the part of
        a host coordinate that varies with the contraction variable must depend
        on it alone, so the outer term is allowed (issue #5441).  The canonical
        layout spans the whole 64-head chain.
        """
        outer, contraction = sympy.symbols(
            "outer contraction", integer=True, nonnegative=True
        )
        heads = 64
        host = FixedLayout(
            torch.device("cpu"),
            torch.float16,
            [1, heads, 1, 128],
            [heads * 128, 128, 128, 1],
        )
        source = SpyreTensorLayout(
            [heads, 1, 2, 1, 64],
            [128, 0, 64, 0, 1],
            get_device_dtype(torch.float16),
            {(0,): heads, (1,): 1, (2, 4): 128, (3,): 1},
        )
        dep = MemoryDep(
            "x", 4096 * outer + contraction, (outer, contraction), (heads // 32, 4096)
        )
        result = generate_stl_with_required_stick(
            PropArg(dep, host, [source]), contraction, BATCH_MATMUL_OP, "x"
        )
        self.assertEqual(list(result.device_size), [1, 128, 1, 64])
        self.assertEqual(list(result.stride_map), [0, 64, 0, 1])

    def test_nonstandard_matmul_layout_is_not_canonicalized(self):
        """Non-STANDARD formats are returned unchanged by Pass 3."""
        dtype = get_device_dtype(torch.float16)
        _ds = [8, 2, 32, 64]
        qfp8wt = SpyreTensorLayout(
            _ds,
            [4096, 64, 128, 1],
            dtype,
            {(i,): _ds[i] for i in range(len(_ds))},
            ElementArrangement.QFP8WT,
        )
        arg, contraction = self._scenario([qfp8wt])
        result = generate_stl_with_required_stick(
            arg, contraction, BATCH_MATMUL_FP8_OP, "x"
        )
        self.assertEqual(result, qfp8wt)


class TestFactorizedRestickifyIgnoresValidElements(TestCase):
    """``compute_restickify_needed`` compares a factorized matmul input to its
    target by geometry alone (#6850).

    The comparison only matters for a factorized input to a matmul, so the test
    builds both.  A target with the input's geometry but other
    ``valid_elements`` does not need a restickify; comparing with ``==`` would
    ask for a copy to an identical geometry.
    """

    def setUp(self):
        super().setUp()
        lq, generated, contraction = sympy.symbols(
            "lq generated contraction", integer=True, nonnegative=True
        )
        self.dep = MemoryDep(
            "x",
            4096 * lq + contraction,
            (lq, generated, contraction),
            (8, 4096, 4096),
        )
        self.host = FixedLayout(
            torch.device("cpu"), torch.float16, [1, 8, 4096], [32768, 4096, 1]
        )
        # The factorized layout of TestFactorizedMatmulCandidates: the
        # contraction variable lands on two outer axes as well as the stick.
        self.geometry = (
            [8, 2, 32, 64],
            [4096, 64, 128, 1],
            get_device_dtype(torch.float16),
        )
        self.in_stl = SpyreTensorLayout(
            *self.geometry, {(0,): 8, (2,): 32, (1, 3): 128}
        )
        data = mock.MagicMock(spec=Reduction)
        data.reduction_type = BATCH_MATMUL_OP
        self.matmul = ComputedBuffer(name="mm", layout=self.host, data=data)
        self.matmul.get_read_writes = mock.MagicMock(
            return_value=ReadWrites({self.dep}, set(), set())
        )

    def _needed(self, out_stl, op):
        with V.set_graph_handler(SimpleNamespace()):
            return compute_restickify_needed(
                self.in_stl, self.host, self.dep, out_stl, self.dep, op=op
            )

    def test_target_differing_only_in_valid_elements_needs_no_restickify(self):
        padded = SpyreTensorLayout(*self.geometry, {(0,): 8, (2,): 32, (1, 3): 100})
        # Without this the test would pass with an == comparison too.
        self.assertNotEqual(self.in_stl, padded)
        self.assertEqual(self._needed(padded, self.matmul), (False, None))

    def test_factorized_mismatch_is_reached(self):
        """Control: the setup above reaches the factorized-mismatch branch.

        A target with other geometry asks for a restickify with the matmul op
        and not without it, so the matmul op is what makes the comparison
        count.
        """
        canonical = SpyreTensorLayout(
            [1, 8, 4096], [32768, 4096, 1], torch.float16, [0, 1, 2]
        )
        needed, target = self._needed(canonical, self.matmul)
        self.assertTrue(needed)
        self.assertIsNotNone(target)
        self.assertEqual(self._needed(canonical, None), (False, None))


class TestTilingExprToDeviceExpr(TestCase):
    def test_tiling_expr_row_major(self):
        # [1024, 4096] tensor tiled 2x4 times (generic stick format)
        index = 4096 * 512 * p0 + 1024 * p1
        result = tiling_expr_to_device_expr([64, 1024, 64], [64, 4096, 1], index)
        self.assertEqual(result, 32768 * p0 + 1048576 * p1)

    def test_tiling_expr_column_major(self):
        # [4096, 1024] tensor tiled 4x2 times (generic stick format) transposed before use
        index = 512 * p0 + 1024 * 1024 * p1
        result = tiling_expr_to_device_expr([16, 4096, 64], [64, 1024, 1], index)
        self.assertEqual(result, 2097152 * p0 + 65536 * p1)

    def test_tiling_expr_row_major_transposed_restickified(self):
        # [1024, 4096] tensor tiled 2x4 times (generic stick format) transposed
        # and restickified before use
        index = 512 * p0 + 1024 * 1024 * p1
        result = tiling_expr_to_device_expr([64, 1024, 64], [65536, 1, 1024], index)
        self.assertEqual(result, 32768 * p0 + 1048576 * p1)

    def test_tiling_expr_bare_symbol_degenerate_substitution(self):
        # index == p0 with coefficient 1 and no other additive term: sympy
        # auto-simplifies Mul(1, p0) to the bare Symbol p0, so
        # index.xreplace({p0: 1}) returns a raw Python int 1 (not
        # sympy.Integer(1)) rather than the usual sympy numeric type -- the
        # degenerate case that used to make the function's second .xreplace
        # call crash with AttributeError: 'int' object has no attribute
        # 'xreplace'. This mirrors the real _tile_advance call shape
        # when a tiled dim's extent is 1 and no other term survives
        # substitution.
        index = p0
        result = tiling_expr_to_device_expr([64, 1024, 64], [64, 4096, 1], index)
        self.assertEqual(result, p0)


class TestFindAltTargetStlBoolStickSize(TestCase):
    """_find_alt_target_stl must size a bool mutation target's stick from its
    real physical format (target_stl.device_dtype), not target_layout.dtype's
    hardcoded SEN169_FP16 assumption -- a bool held in IEEE_FP32 has a 32-elem
    stick, not 64. Both cases below write host_size [64, 128] at column
    offset 32 (a ``mask[:, 32:64].copy_(upd)``-style mutation): offset 32 is a
    whole stick for IEEE_FP32 (32) but not for SEN169_FP16 (64), so the same
    logical write must be treated differently depending on physical format.

    This is a pure layout-resolution test: it calls _find_alt_target_stl
    directly with hand-built layout objects, so it never reaches torch.compile
    or the hardware compiler. That matters because an actual compiled
    mutation into an IEEE_FP32-backed bool currently fails end-to-end on two
    unrelated, lower-level gaps (an op that needs a restickify has no feasible
    layout for IEEE_FP32: it fails with "no mechanism to resolve stick
    incompatibility" -- see test_restickify_fp32_unsupported in
    test_inductor_ops.py -- and separately the DL op scheduler finds no
    candidate for a fused copy/slice
    into IEEE_FP32). Neither gap is specific to this stick-size computation,
    so this test isolates the one thing this fix actually changes.
    """

    def _write_dep(self):
        # mask[:, 32:64].copy_(upd) over a [64, 128] host tensor: offset 32
        # into the row-major index 128*d0 + d1.
        d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
        return MemoryDep("mask_buf", 128 * d0 + d1 + 32, (d0, d1), (64, 32))

    def test_fp32_backed_bool_offset_is_stick_aligned(self):
        # Pre-fix, get_elem_in_stick(target_layout.dtype) would use bool's
        # hardcoded SEN169_FP16 stick (64) here regardless of target_stl,
        # wrongly conclude offset 32 is not stick-aligned, and search for an
        # alt layout. The fix resolves the real IEEE_FP32 stick (32), under
        # which offset 32 is already aligned, so no alt is needed.
        target_layout = FixedLayout(
            torch.device("cpu"), torch.bool, [64, 128], [128, 1]
        )
        target_stl = SpyreTensorLayout([64, 128], torch.float32)
        self.assertEqual(target_stl.device_dtype, DataFormats.IEEE_FP32)
        self.assertIsNone(
            _find_alt_target_stl(target_layout, target_stl, self._write_dep())
        )

    def test_fp16_backed_bool_offset_needs_alt(self):
        # Contrast case: for a bool actually backed by SEN169_FP16, stick=64
        # is correct, and offset 32 genuinely is not stick-aligned -- an alt
        # stick dim is required, same as the pre-fix code would have found.
        target_layout = FixedLayout(
            torch.device("cpu"), torch.bool, [64, 128], [128, 1]
        )
        target_stl = SpyreTensorLayout([64, 128], torch.float16)
        self.assertEqual(target_stl.device_dtype, DataFormats.SEN169_FP16)
        self.assertIsNotNone(
            _find_alt_target_stl(target_layout, target_stl, self._write_dep())
        )


class TestNormalizeCoordinatesFusion(TestCase):
    """``normalize_coordinates``' contiguous-device-dim fusion.

    The fusion loop is a single-pass adjacent-pair scan, so an inert placeholder
    term -- a size-1 device dim with a constant-zero coordinate -- used to break a
    fusion run even though the emitted layout discards it anyway. Leaving the run
    broken splits one logical axis across two device dims, and a matmul reading
    such a layout ends up contracting two axes, which the backend cannot schedule
    (deeptools ``getMinParamBmm``'s ``out_reuse_dim`` DT_CHECK).
    """

    def _normalize(self, var_ranges, size, coordinates):
        counter = [0]

        def synthetic_var():
            counter[0] += 1
            return sympy.Symbol(f"z{counter[0] - 1}")

        return normalize_coordinates(dict(var_ranges), size, coordinates, synthetic_var)

    def _addr(self, terms):
        """Flat device address encoded by a dense term list (last term = stick)."""
        stride = sympy.Integer(1)
        addr = sympy.S.Zero
        for term in reversed(terms):
            if term.var is None:
                coord = term.offset
            else:
                coord = (
                    term.num * sympy.floor(sympy.Mod(term.var, term.mod) / term.den)
                    + term.offset
                )
            addr += stride * coord
            stride *= term.dim_size
        return addr

    def test_placeholder_does_not_block_fusion(self):
        """``[B=1, H=16, seq=1, D=128]`` SDPA output read as one flat 2048 axis.

        ``get_generic_stick_layout``'s rank-4 map puts the squeezed ``seq`` dim
        between ``H`` and the non-stick half of ``D``, and the squeezed ``B`` dim
        just before the stick. ``H`` and ``D``'s outer half must still fuse into a
        single 32-wide dim, so the matmul consuming this buffer contracts exactly
        one axis.
        """
        k = sympy.Symbol("c1")
        terms = self._normalize(
            {k: 2048},
            [16, 1, 2, 1, 64],
            [
                sympy.floor(k / 128),
                sympy.S.Zero,
                sympy.floor(sympy.Mod(k, 128) / 64),
                sympy.S.Zero,
                sympy.Mod(k, 64),
            ],
        )
        self.assertEqual([int(t.dim_size) for t in terms], [32, 64])
        # ... and the fused dim addresses exactly what the two dims did.
        addr = self._addr(terms)
        for val in range(2048):
            self.assertEqual(int(addr.xreplace({k: val})), val)

    def test_fusion_across_placeholder_rescales_outer_offset(self):
        """An offset on the outer term counts in units of that term's ``den``.

        Fusing shrinks ``den``, so the offset is rescaled into the inner dim's
        steps (4 heads of 2 sticks = 8 sticks) and the fusion happens across the
        placeholder; every value keeps its address.
        """
        k = sympy.Symbol("c1")
        terms = self._normalize(
            {k: 1024},
            [16, 1, 2, 1, 64],
            [
                4 + sympy.floor(k / 128),
                sympy.S.Zero,
                sympy.floor(sympy.Mod(k, 128) / 64),
                sympy.S.Zero,
                sympy.Mod(k, 64),
            ],
        )
        self.assertEqual([int(t.dim_size) for t in terms], [32, 64])
        self.assertEqual(terms[0].offset, 8)
        addr = self._addr(terms)
        for val in range(1024):
            self.assertEqual(int(addr.xreplace({k: val})), 512 + val)

    def test_fusion_declined_when_pair_is_not_dense(self):
        """A gap between the two dims (3*64 < 256) makes the fusion inexact."""
        k = sympy.Symbol("c1")
        terms = self._normalize(
            {k: 1536},
            [8, 1, 3, 64],
            [
                sympy.floor(k / 256),
                sympy.S.Zero,
                sympy.floor(sympy.Mod(k, 256) / 64),
                sympy.Mod(k, 64),
            ],
        )
        self.assertEqual([int(t.dim_size) for t in terms], [8, 3, 64])

    def test_split_residual_clamped_to_term_range(self):
        """A windowed read with stride > kernel needs the residual raised.

        A pool over a 128-wide axis at k=5 s=10 is the coordinate 10*c0 + c3
        with c0 over 13 output positions.  The split gives the inner (window)
        term the stride basis 10 and floors the outer residual to
        128 // 10 == 12, below c0's range of 13: output position 12, which
        reads columns 120..124 inside the axis, would have no slot.  The clamp
        raises the residual to the positions the term carries.  Exactly-tiling
        and s <= k geometries are untouched: s=9 keeps 14 and s=5 keeps 25.
        Pairs with _pool_spatial_pitch_scale in codegen/superdsc.py, which
        scales the strides spanning the (outer, window) pair.
        """
        c0, c3 = sympy.Symbol("c0"), sympy.Symbol("c3")
        terms = self._normalize({c0: 13, c3: 5}, [128], [10 * c0 + c3])
        self.assertEqual([int(t.dim_size) for t in terms], [13, 10])
        # Floor already sufficient: no change.
        c0, c3 = sympy.Symbol("c0"), sympy.Symbol("c3")
        terms = self._normalize({c0: 14, c3: 5}, [128], [9 * c0 + c3])
        self.assertEqual([int(t.dim_size) for t in terms], [14, 9])
        c0, c3 = sympy.Symbol("c0"), sympy.Symbol("c3")
        terms = self._normalize({c0: 25, c3: 5}, [128], [5 * c0 + c3])
        self.assertEqual([int(t.dim_size) for t in terms], [25, 5])

    def test_split_residual_clamp_capped_at_var_range(self):
        """A Mod digit whose radix exceeds its variable's range carries only the
        range: ``10*Mod(c0, 16) + c3`` with c0 over 13 positions needs 13 slots,
        not 16 (which would declare 160 columns on a 128-wide axis)."""
        c0, c3 = sympy.Symbol("c0"), sympy.Symbol("c3")
        terms = self._normalize({c0: 13, c3: 5}, [128], [10 * sympy.Mod(c0, 16) + c3])
        self.assertEqual([int(t.dim_size) for t in terms], [13, 10])

    def test_adjacent_fusion_unchanged(self):
        """No placeholder: the historical predicate is untouched."""
        k = sympy.Symbol("c1")
        terms = self._normalize(
            {k: 2048},
            [16, 2, 64],
            [
                sympy.floor(k / 128),
                sympy.floor(sympy.Mod(k, 128) / 64),
                sympy.Mod(k, 64),
            ],
        )
        self.assertEqual([int(t.dim_size) for t in terms], [32, 64])

    def test_constant_stick_coordinate_keeps_hbm_base_offset(self):
        """A constant coordinate on the stick dim is an HBM base address, not an error.

        A sub-stick indirect scatter (``index_copy_`` of ``[T, KV, 1]`` rows) has
        no loop variable on its last device dim; the layout engine bakes the
        base offset into that coordinate.  It must survive as the ``offset`` of a
        variable-free term instead of tripping ``assert offset == 0``.
        """
        k = sympy.Symbol("c1")
        terms = self._normalize(
            {k: 4},
            [4, 64],
            [k, sympy.Integer(5)],
        )
        self.assertEqual(len(terms), 2)
        stick = terms[-1]
        self.assertIsNone(stick.var)
        self.assertEqual(stick.dim_size, 64)
        self.assertEqual(stick.offset, 5)
        # The base offset is part of the flat device address.
        addr = self._addr(terms)
        for val in range(4):
            self.assertEqual(int(addr.subs({k: val})), val * 64 + 5)

    def test_constant_offset_on_non_stick_size_one_dim_is_rejected(self):
        """Only the stick dim may carry a constant offset.

        A size-1 non-stick dim without variables is dropped when terms are
        fused, so a nonzero offset on it would silently be lost.
        """
        k = sympy.Symbol("c1")
        with self.assertRaises(AssertionError):
            self._normalize(
                {k: 4},
                [4, 1, 64],
                [k, sympy.Integer(3), sympy.Mod(k, 64)],
            )


class TestAlignScatterIndirectSymbol(TestCase):
    """align_tensors_pure with a scatter's indirect symbol in a destination coord.

    Inputs are the ones enforce_indirect_access_layout builds for
    dst(4, 64).scatter_reduce(1, idx(4, 32), src(4, 32), "sum") in fp16 (#4637):
    the scatter column tmp0 is not a loop var, only in indirect_sizes.  Looking
    it up in the loop ranges raised KeyError: tmp0.
    """

    def test_indirect_symbol_without_split(self):
        d0, d1, tmp0 = (
            sympy.Symbol(n, integer=True, nonnegative=True)
            for n in ("d0", "d1", "tmp0")
        )
        zero = sympy.Integer(0)
        inputs = build_alignment_inputs(
            {d0: (sympy.Integer(4), 1), d1: (sympy.Integer(32), 1)},
            [
                # idx is int32, 32 elements per stick; src and dst are fp16, 64.
                {
                    "elems_per_stick": 32,
                    "size": [1, 4, 32],
                    "coordinates": [zero, d0, d1],
                },
                {
                    "elems_per_stick": 64,
                    "size": [1, 4, 64],
                    "coordinates": [zero, d0, d1],
                },
                {
                    "elems_per_stick": 64,
                    "size": [1, 4, 64],
                    "coordinates": [zero, d0, tmp0],
                },
            ],
            indirect_sizes={tmp0: sympy.Integer(64)},
        )

        space, tensors, _ = align_tensors_pure(inputs)

        # tmp0 addresses dst but is not a loop of the op.
        self.assertEqual(space, {d0: (4, 1), d1: (32, 1)})
        # dst's column dim is its stick dim, so tmp0, the indirect column, splits
        # into a stick index floor(tmp0/64) and an offset in the stick Mod(tmp0, 64).
        self.assertEqual(
            tensors[2]["coordinates"],
            [sympy.floor(tmp0 / 64), d0, sympy.Mod(tmp0, 64)],
        )


class TestFlatDenseProjectionLayout(TestCase):
    """Unit tests for _flat_dense_projection_x_layout in nonstick_dim_order."""

    def test_flat_dense_projection_layout(self):
        """A contiguous BLHD view read as [B*L, H*D] gets a canonical flat-M STL."""
        B, seq, heads, head_dim = 4, 512, 12, 64
        M, K, N = B * seq, heads * head_dim, 768

        m, generated, contraction = sympy.symbols(
            "m generated contraction", integer=True, nonnegative=True
        )
        ranges = (M, N, K)
        x_dep = MemoryDep("x", K * m + contraction, (m, generated, contraction), ranges)
        y_dep = MemoryDep(
            "y", K * generated + contraction, (m, generated, contraction), ranges
        )
        out_dep = MemoryDep(
            "out", N * m + generated, (m, generated, contraction), ranges
        )

        x_host = FixedLayout(
            torch.device("cpu"),
            torch.float16,
            [B, seq, heads, head_dim],
            [seq * K, K, head_dim, 1],
        )
        y_host = FixedLayout(torch.device("cpu"), torch.float16, [K, N], [N, 1])
        output = FixedLayout(torch.device("cpu"), torch.float16, [M, N], [N, 1])
        source = SpyreTensorLayout(
            [seq, heads, 1, B, 64],
            [K, head_dim, head_dim, seq * K, 1],
            get_device_dtype(torch.float16),
            {(0,): seq, (1, 4): K, (2,): 1, (3,): B},
        )
        weight = SpyreTensorLayout(
            [heads, K, 64],
            [head_dim * N, 1, K],
            get_device_dtype(torch.float16),
            {(0,): heads, (1,): K, (2,): 64},
        )
        x = PropArg(x_dep, x_host, [source])
        y = PropArg(y_dep, y_host, [weight])

        result = _flat_dense_projection_x_layout(
            x, y, output, out_dep, contraction, M, N
        )
        self.assertIsNotNone(result)
        # SpyreTensorLayout stickifies [M, K] to [K//64, M, 64].
        self.assertEqual(list(result.device_size), [K // 64, M, 64])
        self.assertEqual(list(result.stride_map), [64, K, 1])

        # A strided (non-contiguous) x must be rejected.
        strided_x = PropArg(
            x_dep,
            FixedLayout(
                torch.device("cpu"),
                torch.float16,
                [B, seq, heads, head_dim],
                [seq * K * 2, K * 2, head_dim, 1],
            ),
            [source],
        )
        self.assertIsNone(
            _flat_dense_projection_x_layout(
                strided_x, y, output, out_dep, contraction, M, N
            )
        )

        # FP32 must be rejected.
        fp32_source = SpyreTensorLayout(
            [seq, heads, 1, B, 32],
            [K, head_dim, head_dim, seq * K, 1],
            get_device_dtype(torch.float32),
            {(0,): seq, (1,): heads, (2,): 1, (3,): B, (4,): 32},
        )
        fp32_x = PropArg(
            x_dep,
            FixedLayout(
                torch.device("cpu"),
                torch.float32,
                [B, seq, heads, head_dim],
                [seq * K, K, head_dim, 1],
            ),
            [fp32_source],
        )
        self.assertIsNone(
            _flat_dense_projection_x_layout(
                fp32_x, y, output, out_dep, contraction, M, N
            )
        )

    def test_flat_dense_projection_rejects_true_bmm(self):
        """A rank-3 output and per-batch weight are not collapsed (genuine BMM)."""
        batch, m_sym, generated, contraction = sympy.symbols(
            "batch m generated contraction", integer=True, nonnegative=True
        )
        B, M, N, K = 4, 512, 768, 768
        ranges = (B, M, N, K)
        x_dep = MemoryDep(
            "x",
            M * K * batch + K * m_sym + contraction,
            (batch, m_sym, generated, contraction),
            ranges,
        )
        y_dep = MemoryDep(
            "y",
            K * N * batch + N * contraction + generated,
            (batch, m_sym, generated, contraction),
            ranges,
        )
        out_dep = MemoryDep(
            "out",
            M * N * batch + N * m_sym + generated,
            (batch, m_sym, generated, contraction),
            ranges,
        )
        x_host = FixedLayout(
            torch.device("cpu"), torch.float16, [B, M, K], [M * K, K, 1]
        )
        y_host = FixedLayout(
            torch.device("cpu"), torch.float16, [B, K, N], [K * N, N, 1]
        )
        output = FixedLayout(
            torch.device("cpu"), torch.float16, [B, M, N], [M * N, N, 1]
        )
        source = SpyreTensorLayout(
            [12, M, B, 64],
            [64, K, M * K, 1],
            get_device_dtype(torch.float16),
            {(0, 3): K, (1,): M, (2,): B},
        )
        weight = SpyreTensorLayout(
            [12, K, B, 64],
            [64, N, K * N, 1],
            get_device_dtype(torch.float16),
            {(0, 3): K, (1,): K, (2,): B},
        )
        x = PropArg(x_dep, x_host, [source])
        y = PropArg(y_dep, y_host, [weight])

        result = _flat_dense_projection_x_layout(
            x, y, output, out_dep, contraction, M, N
        )
        self.assertIsNone(result)


def _contiguous_host(shape, dtype=torch.float16):
    strides = [math.prod(shape[i + 1 :]) for i in range(len(shape))]
    return FixedLayout(torch.device("spyre:0"), dtype, list(shape), strides)


def _non_unit_dims(stl):
    """(size, stride) of every device dim of size other than 1, outermost first."""
    return [
        (size, stride)
        for size, stride in zip(stl.device_size, stl.stride_map)
        if size != 1
    ]


def _flat_read(numel):
    c0 = sympy.Symbol("c0", integer=True, nonnegative=True)
    return c0, MemoryDep("arg0_1", c0, (c0,), (numel,))


class TestHostSparseLayout(TestCase):
    """``sparse_stl_from_host`` keeps the host dims and puts the former stick dim on
    a new size-1 dim.  The former stick dim is padded at its end, so it has to be
    the outermost device dim: only then does the padding sit at the end of the
    buffer, and not between the slices of another dim."""

    def test_2d_layout(self):
        sp = sparse_stl_from_host(_contiguous_host([8, 65]))
        self.assertEqual(list(sp.device_size), [65, 1, 8, 64])
        self.assertEqual(list(sp.stride_map), [1, 0, 65, 0])

    def test_3d_former_stick_dim_is_outermost(self):
        sp = sparse_stl_from_host(_contiguous_host([2, 3, 65]))
        self.assertEqual(list(sp.device_size), [65, 3, 1, 2, 64])
        self.assertEqual(list(sp.stride_map), [1, 65, 0, 195, 0])

    def test_former_stick_dim_outermost_for_every_rank(self):
        for shape in ([8, 65], [2, 3, 65], [4, 2, 100], [2, 3, 4, 65]):
            with self.subTest(shape=shape):
                sp = sparse_stl_from_host(_contiguous_host(shape))
                self.assertEqual(sp.device_size[0], shape[-1])
                self.assertEqual(sp.stride_map[0], 1)

    def test_every_host_dim_and_the_stick_stay_in_the_layout(self):
        sp = sparse_stl_from_host(_contiguous_host([2, 3, 4, 65]))
        self.assertEqual(sorted(sp.device_size), sorted([65, 3, 4, 1, 2, 64]))
        # One device dim per host dim plus the new size-1 dim and the stick; the
        # host strides are kept, the new dims have none.
        self.assertEqual(sorted(sp.stride_map), sorted([1, 260, 65, 0, 780, 0]))

    def test_size_one_dims_do_not_change_the_rule(self):
        for shape in ([1, 65], [2, 1, 65], [1, 3, 65], [1, 1, 65]):
            with self.subTest(shape=shape):
                sp = sparse_stl_from_host(_contiguous_host(shape))
                self.assertEqual(sp.device_size[0], 65)
                self.assertEqual(sp.stride_map[0], 1)

    def test_dtype_override(self):
        host = _contiguous_host([2, 3, 65])
        default = sparse_stl_from_host(host)
        as_bool = sparse_stl_from_host(host, torch.bool)
        self.assertEqual(
            default.device_dtype, SpyreTensorLayout([1, 1], torch.float16).device_dtype
        )
        self.assertEqual(
            as_bool.device_dtype, SpyreTensorLayout([1, 1], torch.bool).device_dtype
        )
        self.assertEqual(list(as_bool.device_size), list(default.device_size))


class TestSparseLayoutServesRead(TestCase):
    """A flat read that splits a stick on the dense layout is served by the input's
    sparse layout.  Whatever form the coordinates take, they have to land on the
    element the read names."""

    def _assert_flat_read_exact(self, sp, numel):
        c0, dep = _flat_read(numel)
        coords = try_device_coordinates(sp, dep, None)
        self.assertIsNotNone(coords)
        strides = list(sp.stride_map)
        for flat in range(numel):
            values = [int(c.subs({c0: flat})) for c in coords]
            # The stick and any size-1 dim sit at coordinate 0.
            for value, stride in zip(values, strides):
                if stride == 0:
                    self.assertEqual(value, 0, f"c0={flat}")
            # Contiguous host: the host offset of the element is the flat index.
            offset = sum(v * st for v, st in zip(values, strides) if st > 0)
            self.assertEqual(offset, flat, f"c0={flat}")

    def test_flat_read_is_served_and_exact(self):
        for shape in (
            [8, 65],
            [3, 65],
            [4, 130],
            [2, 100],
            [2, 3, 65],
            [4, 2, 100],
            # 4D, including size-1 dims in the middle and in the front.
            [2, 3, 4, 65],
            [2, 2, 2, 100],
            [3, 1, 2, 65],
            [1, 2, 3, 65],
        ):
            with self.subTest(shape=shape):
                host = _contiguous_host(shape)
                numel = math.prod(shape)
                dense = SpyreTensorLayout(shape, torch.float16)
                _, dep = _flat_read(numel)
                sparse = sparse_target_for_unservable_read(dense, host, dep)
                self.assertIsNotNone(sparse)
                # Size-1 dims carry no data, so only the non-unit dims must match.
                self.assertEqual(
                    _non_unit_dims(sparse), _non_unit_dims(sparse_stl_from_host(host))
                )
                self._assert_flat_read_exact(sparse, numel)

    def test_flat_read_is_exact_for_fp32(self):
        # fp32: 32 elements per stick, so 33 is the unaligned row length.
        shape = [4, 33]
        host = _contiguous_host(shape, torch.float32)
        dense = SpyreTensorLayout(shape, torch.float32)
        _, dep = _flat_read(math.prod(shape))
        sparse = sparse_target_for_unservable_read(dense, host, dep)
        self.assertIsNotNone(sparse)
        self._assert_flat_read_exact(sparse, math.prod(shape))

    def test_aligned_read_is_not_redirected(self):
        for shape in ([8, 128], [2, 3, 64], [2, 2, 2, 128], [2, 2, 3, 64]):
            with self.subTest(shape=shape):
                host = _contiguous_host(shape)
                dense = SpyreTensorLayout(shape, torch.float16)
                _, dep = _flat_read(math.prod(shape))
                self.assertIsNone(sparse_target_for_unservable_read(dense, host, dep))

    def test_sparse_input_is_not_redirected(self):
        host = _contiguous_host([8, 65])
        _, dep = _flat_read(520)
        self.assertIsNone(
            sparse_target_for_unservable_read(sparse_stl_from_host(host), host, dep)
        )

    def test_restickify_target_for_unserved_read(self):
        # compute_restickify_needed asks for the sparse layout instead of
        # returning "no restickify needed" or "infeasible".
        for shape in ([8, 65], [2, 3, 65], [2, 3, 4, 65], [3, 1, 2, 65]):
            with self.subTest(shape=shape):
                host = _contiguous_host(shape)
                numel = math.prod(shape)
                dense = SpyreTensorLayout(shape, torch.float16)
                _, dep = _flat_read(numel)
                needed, target = compute_restickify_needed(
                    dense, host, dep, SpyreTensorLayout([numel], torch.float16), dep
                )
                self.assertTrue(needed)
                self.assertIsNotNone(target)
                self.assertEqual(
                    _non_unit_dims(target), _non_unit_dims(sparse_stl_from_host(host))
                )


class TestRestickifyDenseStlToSparse(TestCase):
    """The target built from the dense layout keeps its outer dims and matches the
    host-built layout for a contiguous host."""

    def test_matches_host_layout_for_contiguous_hosts(self):
        for shape in ([8, 65], [2, 3, 65], [4, 2, 100], [2, 3, 4, 65]):
            with self.subTest(shape=shape):
                host = _contiguous_host(shape)
                dense = SpyreTensorLayout(shape, torch.float16)
                target = restickify_dense_stl_to_sparse(dense, host)
                self.assertIsNotNone(target)
                self.assertEqual(
                    _non_unit_dims(target), _non_unit_dims(sparse_stl_from_host(host))
                )
                self.assertEqual(
                    list(target.stride_map), list(sparse_stl_from_host(host).stride_map)
                )

    def test_keeps_the_dense_outer_dim_order(self):
        # The dense layout puts host dim 0 outside host dim 1 (dim_order [1, 0, 2]).
        # The target must keep that order, which the host-shape layout does not.
        shape = [2, 3, 65]
        host = _contiguous_host(shape)
        dense = SpyreTensorLayout(shape, host.stride, torch.float16, [1, 0, 2])
        target = restickify_dense_stl_to_sparse(dense, host)
        self.assertIsNotNone(target)
        self.assertEqual(list(target.device_size), [65, 2, 1, 3, 64])
        self.assertEqual(list(target.stride_map), [1, 195, 0, 65, 0])
        self.assertNotEqual(
            list(target.device_size), list(sparse_stl_from_host(host).device_size)
        )
        # The target serves the flat read exactly.
        c0, dep = _flat_read(math.prod(shape))
        coords = try_device_coordinates(target, dep, None)
        self.assertIsNotNone(coords)
        for flat in range(math.prod(shape)):
            values = [int(c.subs({c0: flat})) for c in coords]
            offset = sum(v * st for v, st in zip(values, target.stride_map) if st > 0)
            self.assertEqual(offset, flat, f"c0={flat}")


class TestDenseRelocationServesRead(TestCase):
    """``dense_relocation_serves_read`` moves the stick to a dim the read leaves
    alone, keeping the tensor dense, and puts the former stick dim outermost so
    the restickify's padding lands at the end of the buffer rather than between
    another dim's slices."""

    @staticmethod
    def _split_row_read(outer, row, inner):
        """``[outer, row]`` read as ``[outer, row // inner, inner]``: the row is
        split at a point that cuts the stick, and dim 0 is left alone."""
        d0, d1, d2 = (
            sympy.Symbol(n, integer=True, nonnegative=True) for n in ("d0", "d1", "d2")
        )
        index = row * d0 + inner * d1 + d2
        return MemoryDep("arg0_1", index, (d0, d1, d2), (outer, row // inner, inner))

    def test_former_stick_dim_is_outermost(self):
        # [4, 100] split to [4, 20, 5]. The stick moves to dim 0, and the former
        # stick dim (100, padded to 128) must come first in the device layout.
        host = _contiguous_host([4, 100])
        stl = SpyreTensorLayout([4, 100], torch.float16)
        target = dense_relocation_serves_read(
            stl, host, self._split_row_read(4, 100, 5)
        )
        self.assertIsNotNone(target)
        self.assertEqual(list(target.device_size), [100, 1, 64])
        self.assertEqual(list(target.stride_map), [1, 400, 100])
        # Dense, not sparse: the former stick dim still holds its own elements.
        self.assertEqual(target.device_size[0], 100)

    def test_a_flatten_has_no_dim_to_take_the_stick(self):
        # Every dim is merged, so nothing is left alone and the read falls through
        # to the sparse layout instead (issue #5872's flatten cases).
        for shape in ([8, 65], [4, 100], [2, 3, 65]):
            with self.subTest(shape=shape):
                host = _contiguous_host(shape)
                stl = SpyreTensorLayout(list(shape), torch.float16)
                _, dep = _flat_read(math.prod(shape))
                self.assertIsNone(dense_relocation_serves_read(stl, host, dep))

    @staticmethod
    def _prod_read():
        """``x[8, 32, 20, 20]`` read as ``[8, 32, 400]`` and reduced over dim 1.

        Merging dims 2 and 3 cuts the stick, and dims 0 and 1 are left alone. The
        widest of them is dim 1, the one the ``prod`` reduces, which cannot carry
        the stick (backend #4409). Returns the read, the write, and dim 1's symbol.
        """
        d0, d1, d2 = (
            sympy.Symbol(n, integer=True, nonnegative=True) for n in ("d0", "d1", "d2")
        )
        read = MemoryDep(
            "arg0_1", 12800 * d0 + 400 * d1 + d2, (d0, d1, d2), (8, 32, 400)
        )
        write = MemoryDep("buf0", 400 * d0 + d2, (d0, d2), (8, 400))
        return read, write, d1

    def test_the_reduced_dim_is_skipped_for_the_next_candidate(self):
        # The device half of test_prod_does_not_relocate_onto_the_reduced_dim: on
        # device the shapes without a second real dim only prove the relocation
        # declines, which the sparse fallback would also do. This pins the dim the
        # stick actually lands on.
        read, write, reduced = self._prod_read()
        self.assertEqual(non_stick_reduction_vars("prod", read, write), {reduced})
        # Only REDUCTIONS_NON_STICK_DIM_ONLY reductions constrain the stick.
        self.assertIsNone(non_stick_reduction_vars("sum", read, write))

        host = _contiguous_host([8, 32, 20, 20])
        stl = SpyreTensorLayout([8, 32, 20, 20], torch.float16)
        # Unconstrained, the widest dim left alone wins: dim 1, host stride 400.
        unguarded = dense_relocation_serves_read(stl, host, read)
        self.assertEqual(unguarded.stride_map[-1], 400)
        # Forbidding the reduced variable moves on to the next candidate, dim 0
        # (host stride 12800), and leaves dim 1's 32 elements a real device dim.
        guarded = dense_relocation_serves_read(
            stl, host, read, forbidden_stick_syms={reduced}
        )
        self.assertEqual(guarded.stride_map[-1], 12800)
        self.assertIn((32, 400), _non_unit_dims(guarded))

    def test_a_reduction_over_the_only_candidate_dim_relocates_nowhere(self):
        # [1, 32, 20, 20]: dim 0 is size 1, so skipping dim 1 leaves no candidate
        # and the read falls through to the sparse layout.
        d0, d1, d2 = (
            sympy.Symbol(n, integer=True, nonnegative=True) for n in ("d0", "d1", "d2")
        )
        read = MemoryDep("arg0_1", 400 * d1 + d2, (d0, d1, d2), (1, 32, 400))
        reduced = d1
        host = _contiguous_host([1, 32, 20, 20])
        stl = SpyreTensorLayout([1, 32, 20, 20], torch.float16)
        self.assertIsNotNone(dense_relocation_serves_read(stl, host, read))
        self.assertIsNone(
            dense_relocation_serves_read(
                stl, host, read, forbidden_stick_syms={reduced}
            )
        )

    def test_an_already_relocated_input_keeps_its_own_dims(self):
        # Defensive, by design: this test cannot fail for the wrong reason,
        # because both the stride_map-based pick of the current stick dim and the
        # host-stride one return None here. No input reaching this helper has been
        # found where the two differ, so the stride_map pick is a guard against a
        # caller that hands over an input whose stick has already moved, not a fix
        # for an observed bug. What is pinned is the contract: the stick is a
        # property of the layout, not of the host strides -- this input's stick is
        # on host dim 0, not its smallest-stride dim -- and a read that cannot be
        # served by moving it again gets the sparse layout.
        host = _contiguous_host([4, 100])
        moved = SpyreTensorLayout([4, 100], [100, 1], torch.float16, [1, 0])
        self.assertEqual(list(moved.stride_map), [400, 1, 100])
        self.assertIsNone(
            dense_relocation_serves_read(moved, host, self._split_row_read(4, 100, 5))
        )


class TestTypecastOfUnservableRead(TestCase):
    """A cast that changes the elements per stick, reading a reshape that cuts the
    stick dim off a stick boundary (#6557).

    ``_typecast_layouts`` used to return no candidates for such a read, before the
    dense relocation or the sparse layout was consulted. It now handles the read as
    ``_default_pointwise_layout`` does. Each candidate it returns must be one the
    optimizer can feed: ``compute_restickify_needed`` must plan a feasible
    restickify of the input into it. Needs no device.
    """

    @staticmethod
    def _reshape_read(
        in_shape, out_shape, out_dtype=torch.float32, in_dtype=torch.float16
    ):
        """The ``in_dtype`` input, its read as ``out_shape``, and the cast's output.

        Both shapes are contiguous, so the read and the write index the same flat
        offset; Inductor drops a size-1 dim's loop variable, as here.
        """
        live = [s for s in out_shape if s != 1]
        out_vars = tuple(
            sympy.Symbol(f"d{i}", integer=True, nonnegative=True)
            for i in range(len(live))
        )
        strides = [math.prod(live[i + 1 :]) for i in range(len(live))]
        index = sum((st * v for st, v in zip(strides, out_vars)), sympy.Integer(0))
        host = _contiguous_host(in_shape, in_dtype)
        output = _contiguous_host(out_shape, out_dtype)
        dep = MemoryDep("arg0_1", index, out_vars, tuple(live))
        output_dep = MemoryDep("buf0", index, out_vars, tuple(live))
        stl = SpyreTensorLayout(list(in_shape), in_dtype)
        # The premise of #6557: the input's own layout cannot serve the read.
        assert try_device_coordinates(stl, dep, None) is None, (in_shape, out_shape)
        return stl, host, dep, output, output_dep

    def test_a_read_a_dim_is_left_alone_for_takes_the_dense_relocation(self):
        # The two reproducers of #6557 and the merge, then the other widths the
        # rule converts between: fp32 down to fp16 (32 to 64 per stick; the
        # 25600 split is not used, as 160 is a whole number of fp32 sticks),
        # int32 to fp16, and bf16, which the device holds as fp16. The cases
        # of the test_stick_size_change_after_reshape* tests on the device.
        f16, f32, bf16, i32 = torch.float16, torch.float32, torch.bfloat16, torch.int32
        cases = [
            ((2, 8, 40), (2, 320), f16, f32),
            ((1, 64, 25600), (1, 64, 160, 160), f16, f32),
            ((1, 32, 20, 20), (1, 32, 400), f16, f32),
            ((2, 8, 40), (2, 320), f32, f16),
            ((1, 64, 25000), (1, 64, 250, 100), f32, f16),
            ((1, 32, 20, 20), (1, 32, 400), f32, f16),
            ((2, 8, 40), (2, 320), i32, f16),
            ((1, 64, 25600), (1, 64, 160, 160), bf16, f32),
        ]
        elems_per_stick = {f16: 64, f32: 32}
        for in_shape, out_shape, in_dtype, out_dtype in cases:
            with self.subTest(
                in_shape=in_shape, out_shape=out_shape, cast=(in_dtype, out_dtype)
            ):
                stl, host, dep, output, output_dep = self._reshape_read(
                    in_shape, out_shape, out_dtype, in_dtype
                )
                relocated = dense_relocation_serves_read(stl, host, dep)
                self.assertIsNotNone(relocated)
                relocated_stick = try_device_coordinates(relocated, dep, None)[-1]

                layouts = _typecast_layouts(output, output_dep, dep, host, stl)

                self.assertTrue(layouts, "no candidate for the cast (#6557)")
                for out_stl in layouts:
                    self.assertEqual(out_stl.device_dtype, get_device_dtype(out_dtype))
                    self.assertEqual(
                        out_stl.elems_per_stick(), elems_per_stick[out_dtype]
                    )
                    out_coords = try_device_coordinates(out_stl, output_dep, None)
                    self.assertIsNotNone(out_coords)
                    # Every candidate keeps the relocated stick: the input edge
                    # is restickified to the relocation, so an output with its
                    # stick on any other dim could not be fed.
                    self.assertEqual(
                        out_coords[-1].free_symbols, relocated_stick.free_symbols
                    )
                    self.assertEqual(
                        compute_restickify_needed(stl, host, dep, out_stl, output_dep),
                        (True, relocated),
                    )

    def test_a_reshape_merging_every_dim_takes_the_sparse_layout(self):
        # No dim is left alone, so there is nowhere to relocate the stick. The
        # cases of test_stick_size_change_after_reshape_with_no_free_dim, and
        # the first again from fp32 down to fp16.
        cases = [
            ((1, 2, 4, 8, 7), (1, 8, 56), torch.float16, torch.float32),
            ((8, 65), (520,), torch.float16, torch.float32),
            ((1, 2, 4, 8, 7), (1, 8, 56), torch.float32, torch.float16),
        ]
        for in_shape, out_shape, in_dtype, out_dtype in cases:
            with self.subTest(
                in_shape=in_shape, out_shape=out_shape, cast=(in_dtype, out_dtype)
            ):
                stl, host, dep, output, output_dep = self._reshape_read(
                    in_shape, out_shape, out_dtype, in_dtype
                )
                self.assertIsNone(dense_relocation_serves_read(stl, host, dep))
                self.assertIsNotNone(sparse_target_for_unservable_read(stl, host, dep))

                layouts = _typecast_layouts(output, output_dep, dep, host, stl)

                self.assertEqual(layouts, [sparse_stl_from_host(output, out_dtype)])
                needed, target = compute_restickify_needed(
                    stl, host, dep, layouts[0], output_dep
                )
                self.assertTrue(needed)
                self.assertIsNotNone(target, "the sparse restickify is infeasible")

    def test_an_fp8_output_does_not_take_the_sparse_layout(self):
        # A sparse layout carries the STANDARD arrangement, not QFP8CH, so an fp8
        # cast of such a read is left without a candidate, as before #6557.
        stl, host, dep, output, output_dep = self._reshape_read(
            (1, 2, 4, 8, 7), (1, 8, 56), torch.float8_e4m3fn
        )
        self.assertEqual(_typecast_layouts(output, output_dep, dep, host, stl), [])

    def test_a_read_the_input_serves_never_consults_the_fallbacks(self):
        # The fallbacks run only where the rule used to return no candidates: a
        # cast its input's layout can address, whole or reshaped on a stick
        # boundary, is laid out exactly as before #6557.
        import torch_spyre._inductor.propagate_layouts as propagate_layouts

        cases = [((4, 64), (4, 64)), ((2, 8, 64), (2, 512)), ((4, 128), (4, 2, 64))]
        for in_shape, out_shape in cases:
            with self.subTest(in_shape=in_shape, out_shape=out_shape):
                live = [s for s in out_shape if s != 1]
                out_vars = tuple(
                    sympy.Symbol(f"d{i}", integer=True, nonnegative=True)
                    for i in range(len(live))
                )
                strides = [math.prod(live[i + 1 :]) for i in range(len(live))]
                index = sum(
                    (st * v for st, v in zip(strides, out_vars)), sympy.Integer(0)
                )
                dep = MemoryDep("arg0_1", index, out_vars, tuple(live))
                output_dep = MemoryDep("buf0", index, out_vars, tuple(live))
                stl = SpyreTensorLayout(list(in_shape), torch.float16)
                self.assertIsNotNone(try_device_coordinates(stl, dep, None))
                with (
                    mock.patch.object(
                        propagate_layouts, "dense_relocation_serves_read"
                    ) as relocate,
                    mock.patch.object(
                        propagate_layouts, "sparse_target_for_unservable_read"
                    ) as sparse,
                ):
                    layouts = _typecast_layouts(
                        _contiguous_host(out_shape, torch.float32),
                        output_dep,
                        dep,
                        _contiguous_host(in_shape),
                        stl,
                    )
                self.assertTrue(layouts)
                relocate.assert_not_called()
                sparse.assert_not_called()


class TestFormerStickDimOutermost(TestCase):
    """Where the former stick dim lands, which decides where the padding lands.

    The restickify into the relocated layout pads that dim up to whole sticks.
    Outermost, the padding sits at the end of the buffer; anywhere else it falls
    between another dim's slices, where a merge reads it as data.
    """

    @staticmethod
    def _inner_stick():
        """[4, 100] with the stick on the 100, so the 4 keeps a device dim."""
        return SpyreTensorLayout([4, 100], [100, 1], torch.float16, [0, 1])

    @staticmethod
    def _relocated():
        """[4, 100] with the stick already moved onto the 4."""
        return SpyreTensorLayout([4, 100], [100, 1], torch.float16, [1, 0])

    def test_an_inner_dim_moves_to_the_front(self):
        stl = self._inner_stick()
        self.assertEqual(list(stl.device_size), [2, 4, 64])
        moved = _former_stick_dim_outermost(stl, 4, 100)
        self.assertEqual(list(moved.device_size), [4, 2, 64])
        self.assertEqual(list(moved.stride_map), [100, 64, 1])

    def test_a_dim_already_outermost_is_returned_as_it_is(self):
        """Idempotent, so a second pass cannot rotate the layout again."""
        moved = _former_stick_dim_outermost(self._inner_stick(), 4, 100)
        self.assertIs(_former_stick_dim_outermost(moved, 4, 100), moved)

    def test_a_dim_the_layout_does_not_have_declines(self):
        """Fails closed: the caller skips the candidate and the read goes sparse.

        Returning the layout unchanged would leave the padding wherever it sits,
        which is the wrong-values case this helper exists to prevent, and it would
        do so with no error.
        """
        # The 4 has no device dim of its own once the stick is on it.
        self.assertEqual(list(self._relocated().device_size), [1, 100, 64])
        self.assertIsNone(_former_stick_dim_outermost(self._relocated(), 4, 100))
        # Nor does a size and stride belonging to no dim at all.
        self.assertIsNone(_former_stick_dim_outermost(self._inner_stick(), 7, 999))


class TestSize1RestickifyForBroadcastStick(TestCase):
    """compute_restickify_needed targets a size-1-stick (sparse) layout when the
    input is broadcast along the output's stick.  The target is used only if it is
    stick-compatible with the output."""

    def test_accepts_input_broadcast_along_output_stick(self):
        # out[d0, d1] = in[d1] with the output stick on d0: the input never varies
        # along d0, so no dense layout of it can carry that stick.
        d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
        host = _contiguous_host([128])
        in_stl = SpyreTensorLayout([128], torch.float16)
        out_stl = SpyreTensorLayout([128, 128], [128, 1], torch.float16, [1, 0])
        in_dep = MemoryDep("arg0_1", d1, (d0, d1), (128, 128))
        out_dep = MemoryDep("buf0", 128 * d0 + d1, (d0, d1), (128, 128))
        needed, target = compute_restickify_needed(
            in_stl, host, in_dep, out_stl, out_dep
        )
        self.assertTrue(needed)
        self.assertIsNotNone(target)
        self.assertTrue(is_sparse_stl(target))
        # The target is what makes the pair compatible.
        self.assertTrue(
            stick_compatible(
                [
                    try_device_coordinates(target, in_dep, None),
                    try_device_coordinates(out_stl, out_dep, None),
                ],
                [target, out_stl],
            )
        )

    def test_rejects_when_output_stick_var_is_in_the_input_index(self):
        # in[128*d0 + 64*d1 + d2] with the output stick on d1: d1 is part of the
        # input's own index, so a size-1 stick on the input would carry d1 on a
        # non-stick dim and stay incompatible.  The size-1 target can be built; it is
        # stick_compatible that rejects it.
        d0, d1, d2 = sympy.symbols("d0 d1 d2", integer=True, nonnegative=True)
        host = FixedLayout(
            torch.device("spyre:0"), torch.float16, [4, 2, 64], [128, 64, 1]
        )
        in_stl = SpyreTensorLayout(
            [1, 32, 64], [64, 64, 1], DataFormats.SEN169_FP16, {(0, 2): 64, (1,): 8}
        )
        out_stl = SpyreTensorLayout(
            [64, 1, 4, 64],
            [1, 128, 128, 64],
            DataFormats.SEN169_FP16,
            {(0,): 64, (1, 3): 2, (2,): 4},
        )
        index = 128 * d0 + 64 * d1 + d2
        in_dep = MemoryDep("arg0_1", index, (d0, d1, d2), (4, 2, 64))
        out_dep = MemoryDep("buf0", index, (d0, d1, d2), (4, 2, 64))
        self.assertIsNotNone(
            compute_size1_restickify_target(in_stl, host, in_dep, None)
        )
        self.assertEqual(
            compute_restickify_needed(in_stl, host, in_dep, out_stl, out_dep),
            (True, None),
        )


class TestStickExprOffsetFree(TestCase):
    def test_stick_split_by_a_row_boundary_is_not_a_stick(self):
        c0 = sympy.Symbol("c0", integer=True, nonnegative=True)
        self.assertFalse(
            is_stick_expr_offset_free(sympy.Mod(sympy.Mod(c0, 65), 64), 64)
        )

    def test_plain_stick_expressions_stay_supported(self):
        c0 = sympy.Symbol("c0", integer=True, nonnegative=True)
        self.assertTrue(is_stick_expr_offset_free(sympy.Mod(c0, 64), 64))
        self.assertTrue(is_stick_expr_offset_free(c0, 64))
        self.assertTrue(is_stick_expr_offset_free(sympy.S.Zero, 64))


def _reshape_read(rows, cols, a_n, b_n, stick=64):
    """Dense ``x[rows, cols]`` read as ``reshape(a_n, b_n)`` (``a_n == 1``: flat).

    ``stick`` is the number of elements per stick (64 for fp16, 32 for fp32).
    Returns the device size, the coordinates, the loop ranges, and every point
    where the coordinates differ from the true (tile, row, stick position).
    """
    tiles = math.ceil(cols / stick)
    if tiles > 1:
        size, stride = [tiles, rows, stick], [stick, cols, 1]
    else:
        size, stride = [rows, stick], [cols, 1]
    c0, c1 = sympy.symbols("c0 c1", integer=True, nonnegative=True)
    if a_n == 1:
        var_ranges, index, names = {c0: b_n}, c0, (c0,)
    else:
        var_ranges, index, names = {c0: a_n, c1: b_n}, b_n * c0 + c1, (c0, c1)
    coords = compute_coordinates(size, stride, var_ranges, index)
    wrong = []
    for point in itertools.product(*(range(var_ranges[v]) for v in names)):
        subs = {v: sympy.Integer(p) for v, p in zip(names, point)}
        row, col = divmod(int(index.xreplace(subs)), cols)
        want = (col // stick, row, col % stick) if tiles > 1 else (row, col)
        got = tuple(int(sympy.floor(c.xreplace(subs))) for c in coords)
        if got != want:
            wrong.append((point, got, want))
    return size, coords, var_ranges, wrong


# The reads of ``x[R, C].reshape(-1, K)`` swept below.  Rows and columns include
# unaligned (65, 100), partly aligned (96, 192) and aligned (128) cases; K covers
# a divisor of a stick (32), a whole stick (64), and rows that do not divide it.
_SWEEP_GRID = [
    (rows, cols, k, stick)
    for rows, cols, stick in itertools.product(
        (2, 3, 8), (65, 96, 100, 128, 192), (64, 32)
    )
    for k in (32, 64, 96, 128)
    if (rows * cols) % k == 0 and k < rows * cols
]

# Reads whose coordinates are wrong although ``_check_stick_expr_supported``
# accepts the stick coordinate, so layout selection trusts them (they fail later,
# in codegen).  Several loop variables carry across a row stride that does not
# divide them, which ``_has_misaligned_step`` does not see.
# TODO(#5872): one method that is exact for every read empties these sets.
_WRONG_AND_ACCEPTED = {
    "default": {
        (2, 96, 64, 32),
        (2, 96, 64, 64),
        (2, 192, 128, 32),
        (2, 192, 128, 64),
        (3, 128, 96, 32),
        (8, 96, 64, 32),
        (8, 96, 64, 64),
        (8, 100, 32, 32),
        (8, 192, 128, 32),
        (8, 192, 128, 64),
    },
    "per_variable": {
        (2, 96, 64, 32),
        (2, 96, 64, 64),
        (2, 192, 96, 64),
        (2, 192, 128, 32),
        (2, 192, 128, 64),
        (3, 128, 96, 32),
        (3, 128, 96, 64),
        (3, 192, 96, 64),
        (8, 96, 64, 32),
        (8, 96, 64, 64),
        (8, 96, 128, 32),
        (8, 100, 32, 32),
        (8, 192, 96, 64),
        (8, 192, 128, 32),
        (8, 192, 128, 64),
    },
    "whole_index": set(),
}


class TestReshapeReadCoordinates(TestCase):
    """The coordinates of reshaped reads of an unaligned dense tensor (issue #5872).

    Every point is checked against the true (tile, row, position) of the element.
    The tests below record the scope: exact and accepted, exact but not yet
    expressible by the frontend, and not exact (missing carry).

    The sweep tests at the end compare every read of ``x[R, C].reshape(-1, K)``
    (issue #5872), at both stick sizes, with the true position of each element,
    for each way of building the coordinates:

    - ``default``: ``compute_coordinates`` as it is, which builds the coordinates
      per loop variable and switches to the whole index when
      ``_has_misaligned_step`` fires;
    - ``per_variable``: never switches;
    - ``whole_index``: always decomposes the whole index.

    A read is "accepted" when ``_check_stick_expr_supported`` takes its stick
    coordinate, which is all layout selection checks.  The dangerous reads are
    the wrong ones that are accepted; they are listed in ``_WRONG_AND_ACCEPTED``,
    so a read that becomes exact makes the test fail until it is removed.
    """

    def test_flat_and_reshaped_reads_are_exact(self):
        for rows, cols, a_n, b_n in (
            (8, 65, 1, 520),
            (3, 65, 1, 195),
            (4, 130, 1, 520),
            (2, 100, 1, 200),
            (16, 30, 1, 480),
            (8, 96, 1, 768),
            (8, 65, 4, 130),
            (8, 65, 2, 260),
            (3, 128, 2, 192),
        ):
            with self.subTest(read=(rows, cols, a_n, b_n)):
                self.assertEqual(_reshape_read(rows, cols, a_n, b_n)[3], [])

    def test_misaligned_step_read_is_exact(self):
        # Issue #5872 case 2: [3, 128].reshape(-1, 96), step 96 is not a multiple
        # of the stride 64 it lands on.
        self.assertEqual(_reshape_read(3, 128, 4, 96)[3], [])

    # The reads below are exact, but ``Term.from_coordinate`` cannot express the
    # coordinate, so the frontend rejects them.
    # TODO: when it can, these become positive tests (and join the list above).
    def _assert_frontend_rejects(self, read, error, match):
        size, coords, var_ranges, wrong = _reshape_read(*read)
        self.assertEqual(wrong, [])
        counter = [0]

        def synthetic_var():
            counter[0] += 1
            return sympy.Symbol(f"z{counter[0]}", integer=True, nonnegative=True)

        with self.assertRaisesRegex(error, match):
            normalize_coordinates(dict(var_ranges), size, coords, synthetic_var)

    def test_stepped_modular_coordinate_is_rejected_by_the_frontend(self):
        # [3, 128].reshape(4, 96): the coordinate is Mod(3*c0, 4).
        self._assert_frontend_rejects(
            (3, 128, 4, 96),
            Unsupported,
            r"Unsupported modular coordinate expression Mod\(3\*c0, 4\)",
        )

    def test_non_unit_fraction_is_rejected_by_the_frontend(self):
        # [8, 96].reshape(6, 128): the coordinate has 4*c0/3 (issue #1353).
        self._assert_frontend_rejects(
            (8, 96, 6, 128), AssertionError, "Unsupported coordinate expression"
        )

    def test_non_unit_fraction_with_modulus_is_rejected_by_the_frontend(self):
        # [8, 65].reshape(5, 104): the coordinate has 13*Mod(3*c0, 5)/64.
        self._assert_frontend_rejects(
            (8, 65, 5, 104), AssertionError, "Unsupported coordinate expression"
        )

    # LIMIT: several loop variables add into one device dim and the sum can exceed
    # it, but the carry into the next dim is not computed, so the coordinates are
    # wrong.  The frontend rejects all of them today (no wrong value reaches the
    # device); this will matter once it can express Mod(3*c0, 8).
    # TODO(#5872): a coordinate method that is exact for every read replaces these.
    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="#5872: [3,128].reshape(8,48): stick coordinate c1 + 16*Mod(3*c0, 4) "
        "reaches 95 > 64 and the carry is lost (96 of 384 elements wrong)",
    )
    def test_carry_between_variables_3x128_to_8x48(self):
        self.assertEqual(_reshape_read(3, 128, 8, 48)[3], [])

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="#5872: [8,65].reshape(65,8): stick coordinate "
        "c1 + Mod(Mod(8*c0, 65), 64) lacks the carry (35 of 520 elements wrong)",
    )
    def test_carry_between_variables_8x65_to_65x8(self):
        self.assertEqual(_reshape_read(8, 65, 65, 8)[3], [])

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="#5872: [2,100].reshape(4,50): sympy squares the inner Mod, "
        "Mod(25*Mod(c0, 2)**2, 32) (72 of 200 elements wrong; the device result is "
        "right only because the operator reads the sparse layout)",
    )
    def test_carry_between_variables_2x100_to_4x50(self):
        self.assertEqual(_reshape_read(2, 100, 4, 50)[3], [])

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="#5872: [8,96].reshape(12,64): the row coordinate floor(2*c0/3) and the "
        "carry are wrong (384 of 768 elements wrong)",
    )
    def test_carry_between_variables_8x96_to_12x64(self):
        self.assertEqual(_reshape_read(8, 96, 12, 64)[3], [])

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        forced = {"default": None, "per_variable": False, "whole_index": True}
        cls.reads = {}
        for mode, force in forced.items():
            patch = (
                mock.patch.object(
                    views_module, "_has_misaligned_step", return_value=force
                )
                if force is not None
                else contextlib.nullcontext()
            )
            # compute_coordinates is memoized on its arguments, which do not
            # include the patched helper: drop the memo so each mode recomputes.
            _compute_coordinates_memo.cache_clear()
            with patch:
                cls.reads[mode] = {read: cls._classify(*read) for read in _SWEEP_GRID}
            _compute_coordinates_memo.cache_clear()

    @staticmethod
    def _classify(rows, cols, k, stick):
        _, coords, _, wrong = _reshape_read(rows, cols, rows * cols // k, k, stick)
        try:
            _check_stick_expr_supported(coords[-1], stick)
            accepted = True
        except Unsupported:
            accepted = False
        return not wrong, accepted

    def _wrong_and_accepted(self, mode):
        return {r for r, (exact, ok) in self.reads[mode].items() if ok and not exact}

    def test_default_wrong_reads_accepted_by_the_stick_check_are_known(self):
        self.assertEqual(
            self._wrong_and_accepted("default"), _WRONG_AND_ACCEPTED["default"]
        )

    def test_per_variable_wrong_reads_accepted_by_the_stick_check_are_known(self):
        self.assertEqual(
            self._wrong_and_accepted("per_variable"),
            _WRONG_AND_ACCEPTED["per_variable"],
        )

    def test_whole_index_is_exact_for_every_read(self):
        reads = self.reads["whole_index"]
        inexact = [r for r, (exact, _) in reads.items() if not exact]
        self.assertEqual(inexact, [])

    def test_default_is_never_worse_than_per_variable(self):
        # The switch to the whole index only ever fixes a read.
        worse = [
            r
            for r, (exact, _) in self.reads["default"].items()
            if self.reads["per_variable"][r][0] and not exact
        ]
        self.assertEqual(worse, [])

    def test_whole_index_gives_up_reads_the_stick_check_accepts(self):
        # Exact, but not in a form the stick check recognizes: why it cannot
        # simply replace the per-variable construction.
        default, whole = self.reads["default"], self.reads["whole_index"]
        lost = [
            r for r, (exact, ok) in default.items() if exact and ok and not whole[r][1]
        ]
        self.assertGreater(len(lost), 0)


class TestOutputIsIndirectlyMutated(TestCase):
    """``output_is_indirectly_mutated``: the scatter destination gate.

    A relocation must not put the stick on the dim a scatter indexes: the
    indirect-access pass then re-tiles the destination to one entry per stick,
    and that re-tile cannot be built from a relocated layout -- ``(8, 32, 32)``
    written as ``(8, 1024)`` by ``index_put_`` raised "cannot re-tile buf1: no
    size-1 stick target" where main compiles through the sparse layout
    (``test_index_put_view_n_32_32``). The mutating op is already in the graph
    when its target's layout is chosen, which is what this reads; pinned here
    because a device test cannot tell a declined relocation from a read the
    relocation never served.
    """

    # `d1 + 1024*tmp0` is the write index index_put_ lowers to on an [8, 1024]
    # view: `tmp0` selects the row, so the row dim must stay off the stick.
    _INDIRECT = sympy.Symbol("d1") + 1024 * sympy.Symbol("tmp0")
    _DIRECT = sympy.Symbol("d1") + 1024 * sympy.Symbol("d0")

    def setUp(self):
        # A real GraphLowering, because MutationLayoutSHOULDREMOVE's constructor
        # calls V.graph.mark_buffer_mutated.
        ctx = V.set_graph_handler(GraphLowering(torch.fx.symbolic_trace(lambda: None)))
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        V.graph.operations = []

    @staticmethod
    def _op(name):
        return SimpleNamespace(get_name=lambda: name)

    def _add_mutation(self, target_name, index):
        """Put an op mutating ``target_name`` at ``index`` in the graph."""
        target = InputBuffer(
            name=target_name,
            layout=FixedLayout(
                torch.device("cpu"), torch.float16, [8, 1024], [1024, 1]
            ),
        )
        write = MemoryDep("buf1", index, (sympy.Symbol("d1"),), (sympy.Integer(1024),))
        V.graph.operations.append(
            SimpleNamespace(
                layout=MutationLayoutSHOULDREMOVE(target),
                get_read_writes=lambda: ReadWrites(set(), {write}, set()),
            )
        )

    def test_an_indirect_write_into_the_output_is_seen(self):
        self._add_mutation("buf0", self._INDIRECT)
        self.assertTrue(output_is_indirectly_mutated(self._op("buf0")))

    def test_a_direct_write_into_the_output_is_not(self):
        """Only an indirect index needs the re-tile; a plain view write does not."""
        self._add_mutation("buf0", self._DIRECT)
        self.assertFalse(output_is_indirectly_mutated(self._op("buf0")))

    def test_a_scatter_into_another_buffer_is_not(self):
        """The gate is per output: it must not decline every op in the graph."""
        self._add_mutation("buf7", self._INDIRECT)
        self.assertFalse(output_is_indirectly_mutated(self._op("buf0")))

    def test_no_op_and_no_mutation_decline_nothing(self):
        """The host-only callers pass no op, and must still get a relocation."""
        self.assertFalse(output_is_indirectly_mutated(None))
        self.assertFalse(output_is_indirectly_mutated(self._op("buf0")))


class TestSliceOfMergedDimAlignment(TestCase):
    """A slice of ``[2, 8, 40].reshape(2, 320)`` along the merged dim (#6795).

    The read ``320*c0 + c1 + start`` crosses the 40-wide rows.  Alignment must
    either address it exactly or raise; it used to drop a row offset, fuse
    offsets in the wrong units, cut off a partial last row, and lose a carry.
    """

    c0, c1 = sympy.symbols("c0 c1", integer=True, nonnegative=True)
    # Restickified input: the 40-wide dim outermost and padded to a stick.
    PADDED = ([64, 8, 1, 2, 64], [1, 40, 0, 320, 0])
    # The same dims dense and in host order: [8, 40] is one 320-wide run.
    DENSE = ([2, 8, 40, 64], [320, 40, 1, 0])

    def _coords(self, layout, start, length):
        size, stride = layout
        ranges = {self.c0: 2, self.c1: length}
        index = 320 * self.c0 + self.c1 + start
        return size, compute_coordinates(size, stride, ranges, index), ranges

    def _align(self, start, length):
        size, coords, _ = self._coords(self.PADDED, start, length)
        it_space = {self.c0: (sympy.Integer(2), 1), self.c1: (sympy.Integer(length), 1)}
        out = {
            "elems_per_stick": 64,
            "size": [length, 1, 2, 64],
            "coordinates": [self.c1, sympy.S.Zero, self.c0, sympy.S.Zero],
        }
        return align_tensors(
            it_space,
            [{"size": size, "coordinates": coords, "elems_per_stick": 64}, out],
        )

    def test_fused_offset_counts_inner_elements(self):
        size, coords, ranges = self._coords(self.DENSE, 64, 256)
        terms = normalize_coordinates(
            dict(ranges), size, coords, lambda: sympy.Symbol("z")
        )
        merged = next(t for t in terms if t.var == self.c1)
        # floor(c1/40) + 1 and Mod(c1, 40) + 24 are c1 + 64, not c1 + 25.
        self.assertEqual((merged.dim_size, merged.offset), (320, 64))

    def test_row_offset_on_a_row_coordinate_is_kept(self):
        # [:, 40:]: the row coordinate is floor(c1/40) + 1; 1 // 40 dropped it.
        space, tensors, _ = self._align(40, 280)
        (row_var,) = (v for v, (r, _) in space.items() if int(r) == 7)
        self.assertIn(row_var + 1, tensors[0]["coordinates"])

    def test_partial_last_row_raises(self):
        # [:, :256]: 256 is 6 rows of 40 and 16 more; 40 x 6 loops lose 16.
        with self.assertRaisesRegex(Unsupported, "leaves a partial group"):
            self._align(0, 256)

    def test_offset_needing_a_carry_raises(self):
        # [:, 64:]: Mod(c1, 40) + 24 runs into the padding instead of the next row.
        with self.assertRaisesRegex(Unsupported, "carry"):
            self._align(64, 256)

    def test_offset_on_a_split_dense_dim_is_kept(self):
        # One dense dim read at c1 + 24, split at 16 by another tensor whose
        # two dims cannot fuse (the 16-wide one is outermost): the segments of
        # one dense dim stay dense, so (z + 1, c1 + 8) on sizes [.., 16] is the
        # address 16*z + c1 + 24 and must not be rejected.
        c1, c2 = self.c1, sympy.Symbol("c2", integer=True, nonnegative=True)
        it_space = {c1: (sympy.Integer(256), 1), c2: (sympy.Integer(64), 1)}
        dense = {
            "elems_per_stick": 64,
            "size": [320, 1, 64],
            "coordinates": [c1 + 24, sympy.S.Zero, c2],
        }
        split = {
            "elems_per_stick": 64,
            "size": [16, 16, 64],
            "coordinates": [sympy.Mod(c1, 16), sympy.floor(c1 / 16), c2],
        }
        space, tensors, _ = align_tensors(it_space, [dense, split])
        (outer,) = (v for v, (r, _) in space.items() if int(r) == 16 and v != c1)
        self.assertIn(outer + 1, tensors[0]["coordinates"])
        self.assertIn(c1 + 8, tensors[0]["coordinates"])

    def test_unaligned_stick_split_is_reported_first(self):
        # Both a stick split (16 inside a 64-wide stick) and a partial group
        # (16 x 6 < 100): UnalignedStickSplit must win, so a caller that recovers
        # from it (_materialize_unaligned_scatter_source) still can.
        v = sympy.Symbol("v", integer=True, nonnegative=True)
        it_space = {v: (sympy.Integer(100), 1)}
        stick = {
            "elems_per_stick": 64,
            "size": [2, 64],
            "coordinates": [sympy.floor(v / 64), sympy.Mod(v, 64)],
        }
        split = {
            "elems_per_stick": 64,
            "size": [16, 7, 64],
            "coordinates": [sympy.Mod(v, 16), sympy.floor(v / 16), sympy.S.Zero],
        }
        with self.assertRaises(UnalignedStickSplit):
            align_tensors(it_space, [stick, split])


if __name__ == "__main__":
    run_tests()
