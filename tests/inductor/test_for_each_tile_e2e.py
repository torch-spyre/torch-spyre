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

"""End-to-end Spyre-device tests for WhileLoop -> OpSpec/LoopSpec lowering.

Compiles each fixture, runs it on the Spyre device, and compares against a
CPU reference -- for IR-level / mocked-IR unit tests of the lowering
machinery itself, see test_for_each_tile_lowering.py.

Minimum coverage per docs/superpowers/specs/2026-09-09-while-loop-lowering-design.md:
1. Single carry (this file: test_carry_mode_split_k) -- currently XFAIL on a
   read-copy/stick-layout gap; see that test's own docstring.
2 (carry + Kind.SLICE tile-advancing input): covered implicitly by
   test_carry_mode_split_k, whose X/Y operands are both Kind.SLICE.
3. Kind.GATHER: covered by test_gather_mode_paged_pages, which gathers one
   page per trip from inside the body the way paged attention does.
4. Multiple independent carries: covered by test_carry_mode_online_softmax
   (carry = (m, denom, acc), an online-softmax flash-attention inner loop).
Case 5 (nested for_each_tile) covers pure map/map nesting in
TestForEachTileNestedMapE2E, map/carry nesting in
test_batched_map_over_online_softmax_carry, and carry/carry nesting (depth=2
and depth=3) in TestForEachTileNestedCarryE2E. The map/carry case stages
full K/V buffers in the outer batch map, then slices those staged buffers in
the inner Lk carry, exercising per-level ownership of input advances. Case 6
(deliberate-decline) is still open, tracked as a follow-on item.

test_map_mode_split_m (map mode: Kind.SLICE + Kind.INVARIANT operands, a
stacking carry, no user carry) passes end to end with verified numerics and
is the case that exercises the full splice -> DimHint synthesis ->
coarse-tile -> single scf.for pipeline.

TestForEachTilePointwiseE2E adds simpler single-level pointwise/softmax
coverage (add, abs, a 3-operand abs(a+b)*c chain, row-tiled softmax).
for_each_tile doesn't need an exhaustive combinatorial grid of shapes and tile
counts, but benefits from easy-to-debug cases of its own, including a
multi-stick tile_size variant of each (multi-stick tiling has been a historical
source of bugs: it exercises the per-tile device_size[1] invariant described
on softmax_row_tiled_fn in for_each_tile_fixtures.py).
"""

import contextlib
import functools
import math
import unittest
import warnings
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor import config
from torch_spyre._inductor import passes as ts_passes
from torch_spyre._inductor.constants import RESTICKIFY_OP
from torch_spyre._inductor.loop_facts import counted_loop_path
from torch_spyre._inductor.loop_node import LoopNode, all_ops
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.passes import CustomPreSchedulingPasses
from torch_spyre._inductor.wsr.for_each_tile import Gather, for_each_tile
import torch_spyre._inductor.wsr.propagate_named_dims as _pnd
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    PrescribedRegion,
    prescribed_regions,
)

from for_each_tile_fixtures import (
    add_3d_tiled_fn,
    EXPERT_TOKEN_TILE,
    nested_expert_weight_tile_fn,
    nested_expert_weight_tile_reference,
    routed_expert_scale_fn,
    routed_expert_scale_reference,
    B,
    COLS,
    ROWS,
    D,
    EMBED_TILE,
    EMBED_TOKENS,
    K,
    LK,
    LQ,
    M,
    N,
    PAGE_HS,
    PAGE_LQ,
    PAGE_POOL,
    PAGE_SIZE,
    STICK_COLS,
    STICK_ROWS,
    abs_add_mul_tiled_fn,
    abs_add_mul_tiled_reference,
    abs_tiled_fn,
    abs_tiled_reference,
    mixed_ea_add_tiled_fn,
    mixed_ea_add_tiled_reference,
    upcast_add_tiled_fn,
    upcast_add_tiled_reference,
    upcast_add_chain_tiled_fn,
    upcast_add_chain_tiled_reference,
    upcast_add_fp32_out_tiled_fn,
    upcast_add_fp32_out_tiled_reference,
    add_tiled_fn,
    add_tiled_reference,
    gate_up_silu_tiled_fn,
    gate_up_silu_tiled_reference,
    gram_tile_fn,
    batched_online_softmax_fn,
    carried_expert_sum_fn,
    carried_reduction_fn,
    cast_to_int32_tiled_fn,
    embedding_restickify_inputs,
    embedding_restickify_table_fn,
    fill_add_tiled_fn,
    index_copy_into_cloned_tile_fn,
    kv_cache_write_tiled_fn,
    gather_by_body_index_tiled_fn,
    gather_by_body_index_tiled_reference,
    gather_by_body_packed_index_tiled_fn,
    gather_by_body_packed_index_tiled_reference,
    gather_by_loop_invariant_index_tiled_fn,
    gather_by_loop_invariant_index_tiled_reference,
    layer_norm_row_tiled_fn,
    layer_norm_row_tiled_reference,
    matmul_x_yt_nested_fn,
    matmul_x_yt_tile_m_fn,
    matmul_x_yt_tile_n_fn,
    matmul_xt_y_nested_fn,
    matmul_xt_y_tile_n_fn,
    moe_tile_experts_fn,
    nested_restickify_add_fn,
    outside_consumer_fn,
    restickify_add_fn,
    restickify_matmul_xt_y_fn,
    restickify_transpose12_fn,
    shaped_randn,
    unsqueeze_broadcast_reference,
    unsqueeze_broadcast_tiled_fn,
    view_transpose_head_tiled_fn,
    view_transpose_head_tiled_reference,
    nested_add_outer_row_inner_col_fn,
    nested_add_outer_row_inner_col_reference,
    nested_online_softmax_fn,
    nested_online_softmax_reference,
    nested_split_m_then_k_fn,
    nested_split_m_then_k_reference,
    nested_two_inner_loops_shared_init_fn,
    nested_two_inner_loops_shared_init_reference,
    online_softmax_fn,
    online_softmax_reference,
    paged_gather_fn,
    paged_gather_inputs,
    paged_gather_kv_fn,
    paged_gather_kv_inputs,
    paged_gather_kv_reference,
    paged_gather_nested_fn,
    paged_gather_nested_reference,
    paged_gather_reference,
    reshape_mul_sum_tiled_fn,
    reshape_mul_sum_tiled_reference,
    reshape_sum_tiled_fn,
    reshape_sum_tiled_reference,
    scatter_add_zero_init_fn,
    scatter_carry_fn,
    scatter_carry_old_value_fn,
    softmax_row_tiled_fn,
    softmax_row_tiled_reference,
    split_k_caller_init_fn,
    split_k_fn,
    split_k_transposed_caller_init_fn,
    split_k_transposed_caller_init_two_carries_fn,
    split_k_transposed_caller_init_two_carries_reference,
    split_m_fn,
    triple_nested_stardep_inner_fn,
    triple_nested_stardep_inner_reference,
    triple_nested_stardep_middle_fn,
    triple_nested_stardep_middle_reference,
    triple_nested_stardep_multilevel_fn,
    triple_nested_stardep_multilevel_reference,
    triple_nested_stardep_outer_fn,
    triple_nested_stardep_outer_reference,
)
from utils_inductor import (
    cached_randn,
    cached_xavier,
    dl16_round,
    expects_raise,
    opspec_summaries,
)


def _with_dynamo_reset(test_fn):
    """Wrap a test method to reset Dynamo immediately before it runs."""

    @functools.wraps(test_fn)
    def wrapper(self, *args, **kwargs):
        torch._dynamo.reset()
        return test_fn(self, *args, **kwargs)

    return wrapper


class _DynamoResetTestCase(unittest.TestCase):
    """Resets Dynamo before each test.

    Every test in this file torch.compile()s one of a small set of shared
    fixture functions (e.g. add_tiled_fn is compiled by test_add_tiled_small
    AND test_add_tiled_multi_stick, at different shapes/tile_sizes). Without
    a reset, a later test's compile of the SAME function object can hit
    Dynamo's guard/recompile cache from an earlier test and skip re-entering
    Inductor's codegen entirely -- silently reusing a compiled artifact
    specialized for the wrong shape instead of recompiling for the new one.
    Confirmed: test_add_tiled_small passes in isolation but fails (wrong
    numerics, no new torch_compile_debug artifact) when run immediately
    after test_add_tiled_multi_stick in the same process; torch._dynamo.
    reset() before each test fixes it. This mirrors the reset
    capture_post_grad_while_loop (for_each_tile_fixtures.py) already does
    for the same reason.

    The reset is applied via a per-method decorator (__init_subclass__ below)
    rather than setUp(), because setUp() is not reliable here: the OOT test
    harness's instantiate_device_type_tests() builds each device-specific
    test class as type(name, (DeviceTypeTestBase, YourTestCase), {}), and
    DeviceTypeTestBase's own setUp() -- which never calls super().setUp() --
    wins the MRO over this class's setUp(), silently skipping the reset.
    A method decorator has no such hazard: it wraps the test function object
    itself, which survives instantiate_test()'s copy.deepcopy() untouched.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name, value in list(vars(cls).items()):
            if name.startswith("test") and callable(value):
                setattr(cls, name, _with_dynamo_reset(value))


class TestForEachTileE2E(_DynamoResetTestCase):
    # Spyre's matmul actually runs in dl16 on-device (SEN169_FP16; fp16 <->
    # dl16 conversion happens implicitly at the H2D/D2H transfer boundary),
    # so the reference has to be dl16-faithful: round through (an
    # approximation of) dl16, then accumulate in fp32 on CPU. Comparing
    # against the fp32 product of fp32-precision operands would fail on
    # rounding alone, independently of anything this test is meant to check.
    #
    # Operands are generated directly at fp16 via cached_xavier rather than
    # `torch.randn(fp32).half()`, for two reasons: (1) it avoids a second,
    # independent double-rounding step (fp32 -> fp16) on top of the
    # fp16 -> dl16 conversion already happening at the device boundary, and
    # (2) xavier_uniform_ keeps output magnitude bounded regardless of the
    # contraction (K) dimension, whereas plain unit-variance randn summed
    # over K=256 produces outputs with magnitude ~sqrt(K) (~15-40 here) --
    # exactly where a loose rtol grants the most absolute slack and can mask
    # a real bug (see issue #4701's investigation). This is the same
    # rand_type="xavier" idiom test_inductor_ops.py already uses for its
    # large matmul cases.
    #
    # Tightened from the previous atol=0.1/rtol=0.1 now that both the
    # reference (dl16-rounded) and the operands (bounded-magnitude xavier)
    # remove the two effects that tolerance was compensating for.
    ATOL = 1e-2
    RTOL = 1e-2

    def test_scatter_carry_runtime_indices_and_preserved_initializer(self):
        from torch._dynamo.utils import counters

        from torch_spyre._C import SpyreTensorLayout, get_device_dtype
        from torch_spyre.ops.fallbacks import FallbackWarning

        generator = torch.Generator().manual_seed(930)
        for rows, inner, transpose_source in (
            (32, (64,), False),
            (64, (1, 64), False),
            (64, (4, 64), False),
            (64, (4, 64), True),
        ):
            compiled = torch.compile(
                functools.partial(scatter_carry_fn, transpose_source=transpose_source),
                fullgraph=True,
                dynamic=False,
            )
            with (
                self.subTest(rows=rows, inner=inner, transpose_source=transpose_source),
                config.patch(
                    backend_loop_unroll=False, lx_planning=True, hbm_pool_planning=True
                ),
                warnings.catch_warnings(),
                torch.inference_mode(),
            ):
                warnings.simplefilter("error", FallbackWarning)
                for case in range(2):
                    values = (
                        torch.randn(
                            4, rows, *inner, generator=generator, dtype=torch.float16
                        )
                        * 0.125
                    )
                    if transpose_source:
                        values = values.permute(0, 2, 3, 1).contiguous()
                    indices = torch.stack(
                        [
                            torch.randperm(6 * rows, generator=generator)[:rows]
                            for _ in range(4)
                        ]
                    )
                    initial = torch.full((6 * rows, *inner), 3.0, dtype=torch.float16)
                    expected = initial.float()
                    acc = torch.zeros_like(values[0], dtype=torch.float32)
                    for value, ids in zip(values, indices):
                        acc = acc + value
                        source = acc.permute(2, 0, 1) if transpose_source else acc
                        expected.index_copy_(0, ids, source)
                    # Each visit's int32 sticks must be adjacent. Codegen's
                    # _check_indirect_index_step rejects an interleaved row.
                    index_layout = SpyreTensorLayout(
                        device_size=[4, rows // 32, 32],
                        stride_map=[rows, 32, 1],
                        device_dtype=get_device_dtype(torch.int32),
                        valid_elements={(0,): 4, (1, 2): rows},
                    )
                    inputs = (
                        values.to(DEVICE_NAME),
                        indices.to(dtype=torch.int32).to(
                            DEVICE_NAME, device_layout=index_layout
                        ),
                        initial.to(DEVICE_NAME),
                    )
                    before = counters["stats"]["unique_graphs"]
                    actual = compiled(*inputs).cpu()
                    if case:
                        self.assertEqual(counters["stats"]["unique_graphs"], before)
                    # DL16 has nine fraction bits. Four small inputs accumulate
                    # on device versus fp32 here; the absolute budget covers
                    # input/add rounding near cancellation, with 2% relative
                    # tolerance for nonzero sums. Wrong rows differ by much more.
                    torch.testing.assert_close(
                        actual.float(), expected, atol=0.005, rtol=0.02
                    )
                    torch.testing.assert_close(inputs[2].cpu(), initial, atol=0, rtol=0)

    @expects_raise
    def test_rejects_scan_without_scalar_outputs(self):
        """#6544: torch.compile(fn) with no fullgraph builds a ShapeEnv that never
        sets allow_scalar_outputs, so for_each_tile's loop index can't be read as a
        scalar later. This is now a clear Unsupported naming fullgraph=True instead
        of a raw DataDependentOutputException from deep inside Inductor.
        """
        from torch._inductor.exc import InductorError

        def body(carry, tiles):
            (tile,) = tiles
            return carry, tile * 2

        def fn(x):
            _, out = for_each_tile(body, (x,), dims=0, tile_size=4, out_dim=0)
            return out

        x = torch.randn(8, 4, dtype=torch.float16).to(DEVICE_NAME)
        compiled = torch.compile(fn)  # fullgraph defaults to False
        with self.assertRaisesRegex(InductorError, "fullgraph=True"):
            compiled(x)

    @expects_raise
    def test_scatter_carry_rejects_interleaved_multi_stick_indices(self):
        from torch._inductor.exc import InductorError

        values = torch.zeros(4, 64, 64, dtype=torch.float16).to(DEVICE_NAME)
        indices = torch.arange(256, dtype=torch.int32).reshape(4, 64).to(DEVICE_NAME)
        initial = torch.zeros(256, 64, dtype=torch.float16).to(DEVICE_NAME)
        with config.patch(backend_loop_unroll=False), torch.inference_mode():
            compiled = torch.compile(scatter_carry_fn, fullgraph=True, dynamic=False)
            with self.assertRaisesRegex(
                InductorError, "index rows require adjacent physical sticks"
            ):
                compiled(values, indices, initial)

    def test_scatter_carry_relayout_copies_are_in_the_loop(self):
        """The mutation relayout of a scatter into a carry puts BOTH full-buffer
        copies inside the scatter's loop ("so other carry readers observe the
        preceding iteration's updates"), by node membership and not only by the
        ``loop_group_id`` stamped on them.

        ``reorder_nonstick_dims_mutation`` placed the copy-back by flat index after
        the last body op, which the flat view puts at the top level; the copy then
        claimed the loop without being in it. The pipeline's later ``expanded()``
        round trip rebuilt nodes from ``loop_group_id`` and hid that, until
        ``dedup_and_promote_constants`` stopped needing it. Without the fix the
        compile fails in the scheduler ("Loop group (0,) is not contiguous"), which
        is this test's regression signal; the assertions below say where each
        member sits when it does not.

        The loop's four members are the accumulate (``acc + value``), the copy-in,
        the ``index_copy`` and the copy-back. The loop checker does not flag a
        member outside its node: it checks that an op's index uses enclosing
        variables, not that an op with a ``loop_group_id`` is inside the node."""
        rows = 32  # a shape the runtime-index test compiles: the scatter is legal
        generator = torch.Generator().manual_seed(930)
        values = (torch.randn(4, rows, 64, generator=generator) * 0.125).to(
            torch.float16
        )
        indices = torch.stack(
            [torch.randperm(rows * 4, generator=generator)[:rows] for _ in range(4)]
        ).to(torch.int32)
        initial = (torch.randn(rows * 4, 64, generator=generator) * 0.125).to(
            torch.float16
        )
        result: dict = {}
        with (
            config.patch(
                backend_loop_unroll=False, lx_planning=True, hbm_pool_planning=True
            ),
            torch.inference_mode(),
            # A cache hit would skip the pipeline this test inspects, leaving
            # ``result`` empty.
            torch._inductor.config.patch(force_disable_caches=True),
            patch.object(
                ts_passes, "CustomPreSchedulingPasses", _record_loop_membership(result)
            ),
        ):
            torch.compile(scatter_carry_fn, fullgraph=True, dynamic=False)(
                values.to(DEVICE_NAME), indices.to(DEVICE_NAME), initial.to(DEVICE_NAME)
            )
        self.assertIn("top_level", result, "the pipeline did not run")
        self.assertEqual(result["top_level"], [])
        self.assertEqual(len(result["in_body"]), 4, result["in_body"])

    def test_scatter_add_carry_drops_its_self_copy_and_matches_cpu(self):
        """The clone a functional ``index_add`` makes of its zero accumulator is
        bound to the accumulator by ``apply_loop_carries``, leaving a full-buffer
        copy of the storage into itself on every trip. After
        ``elide_loop_carry_self_copies`` no op in the loop copies the storage
        into itself, and the result still equals CPU exactly.

        This pins the pass to the IR real lowering produces: if the clone's
        form changes, the pass stops firing and the first assertion fails. The
        copy-in/copy-back relayout pair stays: it reads and writes different
        addresses, which the pass leaves alone.
        """
        from torch._inductor import ir

        from torch_spyre._inductor.pass_utils import identity_load
        from torch_spyre.ops.fallbacks import FallbackWarning

        rows, steps, picked, cols = 96, 4, 32, 64
        generator = torch.Generator().manual_seed(7228)
        # Eighths in [-1, 1): every partial sum is exact in fp16 and fp32.
        values = (
            torch.randint(-8, 8, (steps, picked, cols), generator=generator) / 8
        ).to(torch.float16)
        # Unique rows within a step, so index_add has one writer per row.
        indices = torch.stack(
            [torch.randperm(rows, generator=generator)[:picked] for _ in range(steps)]
        )
        expected = torch.zeros(rows, cols)
        for value, ids in zip(values, indices):
            expected.index_add_(0, ids, value.float())

        self_copies: dict = {}

        class _Record(CustomPreSchedulingPasses):
            def __call__(self, graph) -> None:
                super().__call__(graph)
                self_copies["in_loop"] = [
                    op.get_name()
                    for node in graph.operations
                    if isinstance(node, LoopNode)
                    for op in all_ops(node.body)
                    if isinstance(
                        getattr(op, "layout", None), ir.MutationLayoutSHOULDREMOVE
                    )
                    and (load := identity_load(op)) is not None
                    and load[0] == op.layout.get_buffer().get_name()
                ]

        with (
            config.patch(
                backend_loop_unroll=False, lx_planning=True, hbm_pool_planning=True
            ),
            torch.inference_mode(),
            warnings.catch_warnings(),
            # A cache hit would skip the pipeline this test inspects.
            torch._inductor.config.patch(force_disable_caches=True),
            patch.object(ts_passes, "CustomPreSchedulingPasses", _Record),
        ):
            warnings.simplefilter("error", FallbackWarning)
            actual = torch.compile(
                functools.partial(scatter_add_zero_init_fn, rows=rows),
                fullgraph=True,
                dynamic=False,
            )(values.to(DEVICE_NAME), indices.to(torch.int32).to(DEVICE_NAME))
        self.assertIn("in_loop", self_copies, "the pipeline did not run")
        self.assertEqual(self_copies["in_loop"], [])
        torch.testing.assert_close(actual.cpu().float(), expected, atol=0, rtol=0)

    def _check_bool_carry(self, combine, init, x, *init_args, reduce=torch.all):
        """Reduce ``x`` by tiles into a bool accumulator; return the casts and
        shuffles the compiled loop body holds.

        The accumulator starts filled with ``init``, or as ``init(*init_args)``."""

        def fn(x, *init_args):
            if callable(init):
                start = init(*init_args)
            else:
                start = torch.full(
                    (x.shape[1],), init, dtype=torch.bool, device=x.device
                )

            def body(acc, tiles):
                return combine(acc, reduce(tiles[0], dim=0)), None

            return for_each_tile(body, (x,), dims=(0,), tile_size=144, init=start)[0]

        in_loop: dict = {}

        class _Record(CustomPreSchedulingPasses):
            def __call__(self, graph) -> None:
                super().__call__(graph)
                in_loop["conversions"] = [
                    op.get_name()
                    for node in graph.operations
                    if isinstance(node, LoopNode)
                    for op in all_ops(node.body)
                    if getattr(op, "ea_shuffle", False)
                    or any(
                        origin.target == torch.ops.prims.convert_element_type.default
                        and op.get_dtype() == torch.float32
                        for origin in getattr(op.data, "origins", ())
                    )
                ]

        with (
            # A cache hit would skip the pipeline this test inspects.
            torch._inductor.config.patch(force_disable_caches=True),
            patch.object(ts_passes, "CustomPreSchedulingPasses", _Record),
        ):
            args = [arg.to(DEVICE_NAME) for arg in (x, *init_args)]
            actual = torch.compile(fn, fullgraph=True)(*args).cpu()
        torch.testing.assert_close(actual, fn(x, *init_args))
        self.assertIn("conversions", in_loop, "the pipeline did not run")
        return in_loop["conversions"]

    def _bool_carry_input(self, value):
        # 130 columns span several sticks, and the zeros sit at positions a wrong
        # element order would move.
        x = torch.full((1440, 130), value, dtype=torch.float32)
        for col in (0, 3, 65, 128):
            x[(col * 37) % 1440, col] = 0
        return x

    def test_bool_carry_all_of_fp32_tiles(self):
        """The accumulator starts as an fp16-backed bool and each tile gives an
        fp32-backed one (#6514). The initial value is widened before the loop, so
        the body holds no conversion."""
        conversions = self._check_bool_carry(
            torch.logical_and, True, self._bool_carry_input(1.0)
        )
        self.assertEqual(conversions, [])

    def test_bool_carry_all_of_small_values(self):
        """``torch.all`` gives 0/1, so ten tiles of 1e-5 do not underflow when
        ``logical_and`` multiplies them (#6514)."""
        self._check_bool_carry(torch.logical_and, True, self._bool_carry_input(1e-5))

    def test_bool_carry_logical_or_of_fp32_tiles(self):
        conversions = self._check_bool_carry(
            torch.logical_or,
            False,
            1 - self._bool_carry_input(1.0),
            reduce=lambda tile, dim: torch.amax(tile, dim=dim) > 0.5,
        )
        self.assertEqual(conversions, [])

    def test_bool_carry_replaced_by_fp32_tiles(self):
        """The body returns the tile's fp32-backed bool itself, which is stored
        straight into the fp16-backed accumulator (#6515)."""
        x = torch.ones((1440, 130), dtype=torch.float32)
        # Only the last tile's result is kept, so the zero in the first is not seen.
        x[-1, [0, 3, 65, 128]] = 0
        x[0, 5] = 0
        conversions = self._check_bool_carry(lambda acc, tile: tile, True, x)
        self.assertEqual(conversions, [])

    def test_bool_carry_computed_initial_value(self):
        """An initial value computed from fp16-backed bools ends up in the
        accumulator's own storage op. Its operands are widened and put back in
        order, or the result would be read in the wrong element order."""
        a = torch.arange(130) % 5 != 1
        b = torch.arange(130) % 7 != 2
        for name, init, args in (
            ("and", torch.logical_and, (a, b)),
            ("or", torch.logical_or, (a, b)),
            ("not", torch.logical_not, (a,)),
        ):
            with self.subTest(init=name):
                conversions = self._check_bool_carry(
                    torch.logical_and, init, self._bool_carry_input(1.0), *args
                )
                self.assertEqual(conversions, [])

    def test_bool_carry_staggered_initial_value(self):
        """An initial value that is already fp32-backed, in staggered order, is not
        ours to reorder: labelling it as standard gave a wrong answer."""
        # TODO: a missing feature. When a staggered bool can be shuffled into a
        # carry this stops raising, and the test has to become a positive one.
        from torch._inductor.exc import InductorError

        start = (torch.arange(130) % 9 != 0).to(torch.float16)
        with pytest.raises(InductorError, match="Unsupported: .*shuffle iterates"):
            self._check_bool_carry(
                torch.logical_and,
                lambda h: h.to(torch.float32) > 0,
                self._bool_carry_input(1.0),
                start,
            )

    def test_scatter_carry_preserves_old_value_read_after_update(self):
        from torch_spyre._C import SpyreTensorLayout, get_device_dtype
        from torch_spyre.ops.fallbacks import FallbackWarning

        values = (
            torch.arange(4, dtype=torch.float16)
            .view(4, 1, 1)
            .expand(4, 32, 64)
            .contiguous()
            / 8
        )
        indices = torch.stack([torch.arange(32) + 16 * i for i in range(4)])
        initial = torch.full((96, 64), 0.25, dtype=torch.float16)
        expected = initial.float()
        old_sums = []
        for value, ids in zip(values, indices):
            old_sums.append(expected.sum(dim=0))
            expected.index_copy_(0, ids, value.float())

        for lx_planning, row_outermost in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            with (
                self.subTest(lx_planning=lx_planning, row_outermost=row_outermost),
                config.patch(
                    backend_loop_unroll=False,
                    lx_planning=lx_planning,
                    hbm_pool_planning=True,
                ),
                torch.inference_mode(),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("error", FallbackWarning)
                torch._dynamo.reset()
                compiled = torch.compile(
                    scatter_carry_old_value_fn, fullgraph=True, dynamic=False
                )
                # Exercise both a directly indexable destination and the
                # default layout, which needs full-buffer relayout copies.
                layout_kwargs = (
                    {
                        "device_layout": SpyreTensorLayout(
                            device_size=[96, 1, 64],
                            stride_map=[64, 64, 1],
                            device_dtype=get_device_dtype(torch.float16),
                            valid_elements={(0,): 96, (1, 2): 64},
                        )
                    }
                    if row_outermost
                    else {}
                )
                inputs = (
                    values.to(DEVICE_NAME),
                    indices.int().to(DEVICE_NAME),
                    initial.to(DEVICE_NAME, **layout_kwargs),
                )
                actual, sums = compiled(*inputs)
                # Binary fractions keep both the copied rows and the old-value
                # reductions exactly representable in DL16 and fp32.
                torch.testing.assert_close(
                    actual.cpu().float(), expected, atol=0, rtol=0
                )
                torch.testing.assert_close(
                    sums.cpu().float(), torch.stack(old_sums), atol=0, rtol=0
                )
                torch.testing.assert_close(inputs[2].cpu(), initial, atol=0, rtol=0)

    def test_kv_cache_write_tiled_matches_eager_index_copy(self):
        """Regression test for issue #6483.

        `kv_cache_write_tiled_fn`'s `index_copy` destination row is a
        loaded, data-dependent value (`positions`), never an affine
        function of `for_each_tile`'s own WhileLoop-splice loop var --
        see that fixture's docstring. Before the
        `pass_utils.op_out_coords` fix, compiling this raised
        `InductorError: Unsupported: Spyre backend does not support:
        indirect symbol tmp0 not found in indirect_sizes {u0: 8}` (the
        loop var's irrelevant range got folded into `indirect_sizes`
        anyway, turning the Scatter op's "size unknown, skip" `None`
        into a dict still missing the real row symbol). Reverting that
        fix reproduces the crash here. 8 trips (cache_rows=256,
        tile_size=32) is the smallest shape found that both reproduces
        the pre-fix crash and respects codegen's int32-index stick
        alignment (see the tile_size comment below) -- fewer trips
        (checked down to 2) happen to take a different, already-working
        resolution path and would not catch a regression here.

        `positions` is a full permutation of every cache row, so each
        row is written exactly once and there is no "untouched row"
        case to separately check. Row tags are `row / cache_rows` (key)
        and its complement (value): both unique per row, dyadic
        (cache_rows is a power of two), and small in magnitude, so they
        are exactly representable in fp16/dl16/fp32 alike with no
        addition to risk losing precision -- the comparison below needs
        no tolerance at all, same idiom as
        `test_scatter_carry_preserves_old_value_read_after_update`
        above. The cache is pre-filled with an out-of-range negative
        value so a silently-skipped write (as opposed to a crash)
        would also be caught.
        """
        generator = torch.Generator().manual_seed(6483)
        # tile_size must be a multiple of 32: positions downcasts to int32,
        # and codegen's _check_indirect_index_step requires each visit's
        # int32 sticks (32 elements) to stay adjacent, uncut by a tile
        # boundary -- same constraint test_scatter_carry_runtime_indices_
        # and_preserved_initializer's rows above already observes.
        cache_rows, head_dim, tile_size = 256, 64, 32

        positions = torch.randperm(cache_rows, generator=generator).to(torch.int64)
        key = (
            (torch.arange(cache_rows, dtype=torch.float16) / cache_rows)
            .view(-1, 1)
            .expand(-1, head_dim)
            .contiguous()
        )
        value = 1.0 - key

        key_cache = torch.full((cache_rows, head_dim), -1.0, dtype=torch.float16)
        value_cache = torch.full((cache_rows, head_dim), -2.0, dtype=torch.float16)

        expected_key = key_cache.clone().index_copy_(0, positions, key)
        expected_value = value_cache.clone().index_copy_(0, positions, value)

        torch._dynamo.reset()
        compiled = torch.compile(kv_cache_write_tiled_fn, fullgraph=True, dynamic=False)
        with torch.inference_mode():
            actual_key, actual_value = compiled(
                key_cache.to(DEVICE_NAME),
                value_cache.to(DEVICE_NAME),
                key.to(DEVICE_NAME),
                value.to(DEVICE_NAME),
                positions.to(DEVICE_NAME),
                tile_size=tile_size,
            )
        torch.testing.assert_close(
            actual_key.cpu().float(), expected_key.float(), atol=0, rtol=0
        )
        torch.testing.assert_close(
            actual_value.cpu().float(), expected_value.float(), atol=0, rtol=0
        )

    def test_index_copy_into_cloned_tile_matches_eager(self):
        """Regression test for issue #6412.

        `index_copy_into_cloned_tile_fn`'s body has NO user carry (plain
        `out_dim=0` map mode): the per-trip tile's own output (`blk`) is
        stacked into the final result through `scan`'s native `ys`
        mechanism, not a carry the user ever sees. See that fixture's
        docstring for the full mechanism: `blk` is cache's own
        `tile_dim_marker`, mutated in place by `index_copy_`'s `Scatter`
        write, and `_consume_tile_dim_markers` used to inline that
        marker's pre-mutation body into the op that stacks it -- silently
        discarding the scatter with no error at all, rather than crashing.
        Before the fix, this assertion failed with roughly 1/64 of all
        elements wrong (every position of the scattered row, across every
        tile row): some stale at the old `cache` value, the rest corrupted
        by a mismatched row's value.

        `cache` is pre-filled with an out-of-range negative sentinel so a
        silently-skipped write (as opposed to a crash) is caught. `value`'s
        rows are `row / ROWS` -- unique per row, dyadic (ROWS is a power of
        two), small in magnitude, and reach the device through no
        arithmetic at all, so (as in
        `test_scatter_carry_preserves_old_value_read_after_update` and
        `test_kv_cache_write_tiled_matches_eager_index_copy` above) the
        comparison needs no tolerance whatsoever.
        """
        rows, scatter_dim, stick_dim, tile_size, slot_pos = 16, 64, 64, 8, 5

        cache = torch.full((rows, scatter_dim, stick_dim), -1.0, dtype=torch.float16)
        value = (
            (torch.arange(rows, dtype=torch.float16) / rows)
            .view(-1, 1)
            .expand(-1, stick_dim)
            .contiguous()
        )
        slot = torch.tensor([slot_pos], dtype=torch.int64)

        expected = cache.clone()
        expected[:, slot_pos, :] = value

        torch._dynamo.reset()
        compiled = torch.compile(
            index_copy_into_cloned_tile_fn, fullgraph=True, dynamic=False
        )
        with torch.inference_mode():
            actual = compiled(
                cache.to(DEVICE_NAME),
                value.to(DEVICE_NAME),
                slot.to(DEVICE_NAME),
                tile_size=tile_size,
            )
        torch.testing.assert_close(
            actual.cpu().float(), expected.float(), atol=0, rtol=0
        )

    def test_cast_to_int32_in_tile_body_matches_eager(self):
        """`cast_to_int32_tiled_fn` matches a CPU `.to(torch.int32)` reference
        for every floating source dtype, inside a `for_each_tile` body.
        `float16`/`bfloat16` additionally round-trip through an extra
        `float32` conversion fused around the same `lower_trunc` body
        (`to_dtype`'s `float16_format` branch), so this exercises more than
        just the plain `float32` case. `self.subTest` reports each dtype's
        failure independently rather than stopping at the first.

        Input values are quarter-integers (`k / 4` for integer `k`), which
        `float16` holds exactly, so the comparison is exact (`atol=rtol=0`)
        without `float16`'s own device round-trip precision loss
        confounding the result. Includes both positive and negative values
        so the check exercises `trunc`-toward-zero semantics, not just
        rounding.
        """
        torch.manual_seed(6410)
        rows, cols, tile_size = 128, 64, 64

        for src_dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(src_dtype=src_dtype):
                x = (torch.randint(-1000, 1000, (rows, cols)) / 4).to(src_dtype)
                expected = x.to(torch.int32)

                torch._dynamo.reset()
                compiled = torch.compile(
                    cast_to_int32_tiled_fn, fullgraph=True, dynamic=False
                )
                with torch.inference_mode():
                    actual = compiled(x.to(DEVICE_NAME), tile_size=tile_size)

                torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)

    def test_gather_by_body_index_tiled(self):
        """A gathered MoE's per-token step: the body casts its index and gathers.

        Repeated entries within a token are fine for a gather, which only reads.
        Multiples of 1/64 up to 4 survive the device's format (DL16) exactly, so
        every row must come back bit for bit, and no two rows hold the same
        values.
        """
        tokens, k, experts = 4, 8, 16
        picked = torch.randint(
            0, experts, (tokens, k), generator=torch.Generator().manual_seed(0)
        )
        entries = picked.float()[..., None].expand(tokens, k, 32).contiguous()
        pool = (torch.arange(experts * STICK_COLS) % 257 / 64).to(torch.float16)
        pool = pool.reshape(experts, STICK_COLS)
        compiled = torch.compile(
            gather_by_body_index_tiled_fn,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
        out = compiled(entries.to(DEVICE_NAME), pool.to(DEVICE_NAME))

        torch.testing.assert_close(
            out.cpu(),
            gather_by_body_index_tiled_reference(entries, pool),
            atol=0,
            rtol=0,
        )

    def test_gather_by_body_packed_index_tiled_splits_across_cores(self):
        """A packed per-trip index (`K=8` entries sharing a stick, unlike
        `test_gather_by_body_index_tiled`'s `amax`-derived one, which already
        lands one entry per stick without this pass's help) is short enough for
        `_spread_small_gather_index` to spread it one entry per stick, so the
        gather's entry dim splits across cores inside the loop body instead of
        running on one core every trip.
        """
        from torch._inductor.utils import run_and_get_code
        from torch_spyre._inductor import config

        tokens, k, experts = 4, 8, 16
        rows = torch.randint(
            0, experts, (tokens, k), generator=torch.Generator().manual_seed(0)
        ).float()
        pool = (torch.arange(experts * STICK_COLS) % 257 / 64).to(torch.float16)
        pool = pool.reshape(experts, STICK_COLS)

        compiled = torch.compile(
            gather_by_body_packed_index_tiled_fn,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
        dev_rows, dev_pool = rows.to(DEVICE_NAME), pool.to(DEVICE_NAME)
        out, code = run_and_get_code(compiled, dev_rows, dev_pool)

        torch.testing.assert_close(
            out.cpu(),
            gather_by_body_packed_index_tiled_reference(rows, pool),
            atol=0,
            rtol=0,
        )

        if config.sencores > 1:
            expected_split = max(d for d in range(1, config.sencores + 1) if k % d == 0)
            self.assertIn(
                f"sympify('c0'): (sympify('{k}'), {expected_split})",
                code[0],
                f"the per-trip {k}-entry gather index must split by "
                f"{expected_split} at {config.sencores} cores: it should be "
                "spread one entry per stick inside the loop body, not left on "
                "one core",
            )

    def test_gather_by_loop_invariant_index_tiled(self):
        """A loop-invariant gather index inside `for_each_tile` -- not computed
        inside the loop and not sliced per trip -- must keep compiling and stay
        correct. `_spread_small_gather_index` must leave it alone rather than try
        to spread it, or the restickify-padding clone in front of the copy fails
        to join the loop (issue #7037).
        """
        tokens, k, experts = 4, 8, 16
        idx = torch.randint(
            0, experts, (k,), generator=torch.Generator().manual_seed(0)
        ).int()
        pool = (torch.arange(experts * STICK_COLS) % 257 / 64).to(torch.float16)
        pool = pool.reshape(experts, STICK_COLS)
        x = (torch.arange(tokens * k * STICK_COLS) % 101 / 64).to(torch.float16)
        x = x.reshape(tokens, k, STICK_COLS)

        compiled = torch.compile(
            gather_by_loop_invariant_index_tiled_fn,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
        out = compiled(x.to(DEVICE_NAME), pool.to(DEVICE_NAME), idx.to(DEVICE_NAME))

        torch.testing.assert_close(
            out.cpu(),
            gather_by_loop_invariant_index_tiled_reference(x, pool, idx),
            atol=0,
            rtol=0,
        )

    def _plan_a_loop_invariant_gather(self, *, co_optimizing):
        """Compile ``gather_by_loop_invariant_index_tiled_fn`` with LX planning
        and return, for each graph input, the input gate's reasons, the
        ``served_reads`` of the buffer the planner built for it, and whether the
        solve placed it in LX. ``pool`` (``arg1_1``) is read at the same
        addresses on each of the loop's 4 trips."""
        from torch_spyre._inductor.scratchpad.allocator import (
            CoOptimizingAllocator,
            ScratchpadAllocator,
        )

        tokens, k, experts = 4, 8, 16
        idx = torch.randint(
            0, experts, (k,), generator=torch.Generator().manual_seed(0)
        ).int()
        pool = (torch.arange(experts * STICK_COLS) % 257 / 64).to(torch.float16)
        pool = pool.reshape(experts, STICK_COLS)
        x = (torch.arange(tokens * k * STICK_COLS) % 101 / 64).to(torch.float16)
        x = x.reshape(tokens, k, STICK_COLS)

        reasons: dict[str, set] = {}
        built: dict[str, int | None] = {}
        placed: set[str] = set()
        orig_reason = ScratchpadAllocator._input_residency_reason
        orig_cd_build = CoOptimizingAllocator._build_cd_bound_buffers
        orig_build = ScratchpadAllocator._build_bound_buffers
        orig_push = ScratchpadAllocator._push_allocation

        def record_reason(self, graph, name, uses, **kwargs):
            reason = orig_reason(self, graph, name, uses, **kwargs)
            reasons.setdefault(name, set()).add(reason)
            return reason

        def recorder(orig):
            def record_build(self, *args, **kwargs):
                buffers = orig(self, *args, **kwargs)
                built.update(
                    {b.name: getattr(b, "served_reads", None) for b in buffers}
                )
                return buffers

            return record_build

        def record_push(self, graph, buffers, *args, **kwargs):
            placed.update(b.name for b in buffers if b.address is not None)
            return orig_push(self, graph, buffers, *args, **kwargs)

        torch._dynamo.reset()
        with (
            config.patch(lx_planning=True, co_optimizing_lx_planning=co_optimizing),
            # A cache hit would skip the planner this test inspects.
            torch._inductor.config.patch(force_disable_caches=True),
            patch.object(ScratchpadAllocator, "_input_residency_reason", record_reason),
            # The joint planner builds its buffers here, the placement-only
            # ladder in _build_bound_buffers.
            patch.object(
                CoOptimizingAllocator,
                "_build_cd_bound_buffers",
                recorder(orig_cd_build),
            ),
            patch.object(
                ScratchpadAllocator, "_build_bound_buffers", recorder(orig_build)
            ),
            patch.object(ScratchpadAllocator, "_push_allocation", record_push),
        ):
            compiled = torch.compile(
                gather_by_loop_invariant_index_tiled_fn,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
            )
            out = compiled(x.to(DEVICE_NAME), pool.to(DEVICE_NAME), idx.to(DEVICE_NAME))

        torch.testing.assert_close(
            out.cpu(),
            gather_by_loop_invariant_index_tiled_reference(x, pool, idx),
            atol=0,
            rtol=0,
        )
        # arg1_1 is pool (inputs in call order).
        self.assertIn("arg1_1", reasons, "the planner never judged pool")
        return reasons["arg1_1"], built.get("arg1_1"), "arg1_1" in placed

    def test_an_input_read_every_trip_can_reside_in_lx(self):
        """Where the core division is fixed before LX planning (the placement
        path), cloning ``pool`` into LX serves a read on every trip after the
        first. The count gate counts those reads (``served_reads_by_buffer``),
        not the one flat use, so it no longer refuses ``pool`` as "no consumer
        reads it from LX"; the buffer the planner builds carries them, and the
        solve places it in LX (issue #6905)."""
        reasons, served, placed = self._plan_a_loop_invariant_gather(
            co_optimizing=False
        )
        self.assertNotIn("no consumer reads it from LX", reasons)
        # One flat use, read on each of the loop's 4 trips, less the clone-in.
        self.assertEqual(served, 3)
        self.assertTrue(placed, "pool was admitted but not placed in LX")

    def test_the_co_optimizer_counts_an_input_read_every_trip_flat(self):
        """The co-optimizing planner chooses each op's core division together
        with residency, and its cost model under-prices the cores residency can
        cost (on the device, a loop-invariant matmul weight in LX took the
        matmul from 32 cores to 8, and ran 82% slower). Until that is fixed it
        keeps the flat count, so ``pool``'s one use serves no read and stays in
        HBM. When issue #7373 is fixed, this becomes the placement path's
        test."""
        # TODO(#7373): once the co-optimizer prices lost cores, it uses the
        # served count, and this asserts what the placement test does.
        reasons, served, placed = self._plan_a_loop_invariant_gather(co_optimizing=True)
        self.assertIn("no consumer reads it from LX", reasons)
        # A refused input gets no clone, so the planner builds no buffer for it.
        self.assertIsNone(served)
        self.assertFalse(placed)

    def test_cat_in_body_read_through_restickify(self):
        """A cat inside the body whose output a later pass reads in another
        layout (here transposed, for the matmul) must read the slices the cat
        writes, not the empty buffer it fills."""

        def tiled_matmul_with_cat(x, w):
            def body(_, tiles):
                tile, weight = tiles
                halves = torch.cat([weight[:64], weight[64:] + 1], 0)
                return None, tile @ halves.t()

            _, out = for_each_tile(body, (x, w), dims=(0, None), tile_size=2, out_dim=0)
            return out

        # Exact in fp16: every product sum stays within +-384.
        x = (torch.arange(4 * 128 * 128) % 3 - 1).half().reshape(4, 128, 128)
        w = (torch.arange(128 * 128) % 4 - 1).half().reshape(128, 128)
        expected = x.float() @ torch.cat([w[:64], w[64:] + 1], 0).float().t()
        compiled = torch.compile(tiled_matmul_with_cat, fullgraph=True, dynamic=False)
        actual = compiled(x.to(DEVICE_NAME), w.to(DEVICE_NAME)).cpu()
        torch.testing.assert_close(actual.float(), expected, atol=0, rtol=0)

    def test_restickified_input_tiled_within_a_stick(self):
        """A loop input restickified with the tiled dim in the stick, tiled at
        half a stick: each trip must read its own rows, not the first tile's.
        (fp16 cumsum over dim 1 restickifies its input to put the rows in the
        stick.) The cost model must be able to price every access of the
        per-trip copy this builds, which needs its loop variables paired with
        its levels."""
        from torch_spyre._inductor import pass_counters

        def tiled_cumsum(x):
            _, out = for_each_tile(
                lambda _, tiles: (None, torch.cumsum(tiles[0], 1)),
                (x,),
                dims=(0,),
                tile_size=32,
                out_dim=0,
            )
            return out

        # Exact in fp16: every partial sum stays within +-18.
        x = ((torch.arange(128 * 6) % 7) - 3).half().reshape(128, 6)
        compiled = torch.compile(tiled_cumsum, fullgraph=True, dynamic=False)
        with pass_counters.counted_region() as counts:
            actual = compiled(x.to(DEVICE_NAME)).cpu()
        torch.testing.assert_close(
            actual.float(), torch.cumsum(x.float(), 1), atol=0, rtol=0
        )
        # The cost-feature extractor ran (it asks its coordinate memo) and
        # refused no access.
        assert counts.get(pass_counters.DEVICE_COORDINATES_REQUESTS, 0) > 0
        assert counts.get(pass_counters.ACCESS_ADVANCE_REFUSALS, 0) == 0

    def test_computed_where_condition_in_broadcast_tile(self):
        from torch_spyre.ops.fallbacks import FallbackWarning

        def tiled_where(x):
            def body(accum, tiles):
                (tile,) = tiles
                selected = (tile > 0) & (tile < 3)
                values = tile[None, None]
                return accum + torch.where(selected, values, -values), None

            result, _ = for_each_tile(
                body,
                (x,),
                dims=(0,),
                tile_size=64,
                init=x.new_zeros((1, 1, 64, 128)),
            )
            return result

        x = (torch.arange(192 * 128) % 7 - 3).half().reshape(192, 128)
        expected = torch.where((x > 0) & (x < 3), x, -x)
        expected = expected.reshape(3, 1, 1, 64, 128).sum(0)
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.simplefilter("error", FallbackWarning)
            compiled = torch.compile(tiled_where, fullgraph=True, dynamic=False)
            actual = compiled(x.to(DEVICE_NAME)).cpu()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @staticmethod
    def _operands():
        X = cached_xavier((M, K))
        Y = cached_xavier((K, N))
        ref = dl16_round(X.float()) @ dl16_round(Y.float())
        return X.to(DEVICE_NAME), Y.to(DEVICE_NAME), ref

    def test_map_mode_split_m(self):
        X_spyre, Y_spyre, ref = self._operands()

        compiled = torch.compile(split_m_fn, backend="inductor", fullgraph=True)
        out = compiled(X_spyre, Y_spyre)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_carry_mode_split_k(self):
        """Carry mode: accumulate a split-K matmul across tiles.

        Previously XFAIL (issue #4460) on a gap in read-copy layout
        reconciliation: ``for_each_tile``'s ``xs`` leaves for ``dims=(-1,
        0)`` are 3-D, transposed, ``movedim``-derived views of the operands
        (``[4, 3, 8]`` stride ``[3, 1, 12]`` for X, ``[4, 3, 6]`` stride
        ``[18, 6, 1]`` for Y). The K-advancing reads of those leaves route
        through ``coarse_tile.py``'s read-copy machinery, which built tile
        buffers whose own layouts (e.g. ``[8, 6, 3]`` stride ``[0, 1, 6]`` --
        a broadcast leading dim over transposed inner dims) then failed
        stick reconciliation in
        ``optimize_restickify.py``/``propagate_layouts.py`` ("No mechanism
        to scatter elements from one stick to multiple sticks").

        Now passes: confirmed via isolated stash/pop bisection that this is
        fixed by the splice-var/``loop_member`` symbol-consistency work in
        ``spyre_kernel.py``/``for_each_tile_lowering.py`` (the same issue
        #4706 OS-5/``_synthesize_dim_hints_for_group`` fixes described in
        ``test_nested_for_each_tile_value_correct``'s docstring, which
        closed the original stick-reconciliation crash for this fixture
        family) -- not by ``insert_restickify.py``'s unrelated online-
        softmax K-advance fix (see ``test_carry_mode_online_softmax``), which
        this test passes with or without. Without the
        ``spyre_kernel.py``/``for_each_tile_lowering.py``
        fixes, this now fails as a silent-wrong-answer (96% mismatched
        elements) rather than the original compile-time crash, confirming
        the stick-reconciliation gap itself is closed and any remaining
        exposure is in a different, already-covered layer.
        """
        X_spyre, Y_spyre, ref = self._operands()

        compiled = torch.compile(split_k_fn, backend="inductor", fullgraph=True)
        out = compiled(X_spyre, Y_spyre)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_carry_mode_split_k_self_matmul(self):
        """A coarse-tiled self-matmul: one input is both operands of a split-K
        matmul in the loop (issue #4198).

        ``insert_restickify`` once copied a consumer's stored per-read advance to
        each restickify copy, finding the read by buffer name alone and zeroing it
        after the first, so the second read of the same buffer got no advance. The
        stored record is gone (#5863 stage 7); a copy's advance now comes from its
        own read's index, resolved by name and index. The input is passed twice
        because one tile read twice in a body is a separate gap (#6479).
        """
        from torch_spyre._inductor import pass_utils

        X = cached_xavier((M, K))
        ref = dl16_round(X.float()) @ dl16_round(X.float()).T

        def self_split_k(A, B):
            def body(acc, ops):
                a, b = ops
                return acc + a @ b.T, None

            final, _ = for_each_tile(
                body,
                (A, B),
                dims=(-1, -1),
                tile_size=64,
                init=torch.zeros(M, M, device=A.device, dtype=A.dtype),
            )
            return final

        X_spyre = X.to(DEVICE_NAME)
        # Caches off: a cache hit skips the passes, and the call count with them
        # (#6047).
        with (
            torch._inductor.config.patch(force_disable_caches=True),
            patch.object(
                pass_utils, "moved_loop_term", wraps=pass_utils.moved_loop_term
            ) as moved_loop_term,
        ):
            compiled = torch.compile(self_split_k, backend="inductor", fullgraph=True)
            out = compiled(X_spyre, X_spyre)

        # The restickify of a looped consumer ran: the path #4198 was about.
        self.assertGreaterEqual(moved_loop_term.call_count, 1)
        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_map_mode_gram_tile_self_matmul(self):
        """Issue #6479: a tile read twice by the SAME consumer op within one
        for_each_tile body (``tile @ tile.T``), rather than
        test_carry_mode_split_k_self_matmul's workaround immediately above
        (passing the one input as two separate for_each_tile operands,
        which gives each operand its own marker and so never reaches this
        gap). _consume_tile_dim_markers used to crash compiling this shape
        -- see gram_tile_fn's docstring in for_each_tile_fixtures.py and
        test_marker_with_single_consumer_two_load_sites_retain_advances in
        test_for_each_tile_lowering.py for the mechanism -- so this is the
        end-to-end, real-device correctness coverage for the literal shape
        the issue was filed on.
        """
        X = cached_xavier((M, N))
        ref = torch.cat(
            [
                dl16_round(t.float()) @ dl16_round(t.float()).T
                for t in X.split(64, dim=0)
            ],
            dim=0,
        )

        X_spyre = X.to(DEVICE_NAME)
        # Caches off: a cache hit skips the pre-scheduling passes entirely
        # (including the one this test exists to pin), same rationale as
        # test_carry_mode_split_k_self_matmul above (#6047).
        with torch._inductor.config.patch(force_disable_caches=True):
            compiled = torch.compile(gram_tile_fn, backend="inductor", fullgraph=True)
            out = compiled(X_spyre, 64)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    @staticmethod
    def _exact_split_k_operands(acc0_shape):
        """Small-integer operands whose split-K sums stay exact.

        X and Y are 0/1 and acc0 is 0..3, so every partial sum is an integer
        of at most K + 3 = 259: exact in the device's fp16 (SEN169, 10
        significant bits) and across the H2D/D2H round trip. The reference is
        therefore exact, and a wrong or reused accumulator shows up as a
        mismatch rather than as rounding.
        """
        g = torch.Generator().manual_seed(0)
        X = torch.randint(0, 2, (M, K), generator=g).half()
        Y = torch.randint(0, 2, (K, N), generator=g).half()
        acc0 = torch.randint(0, 4, acc0_shape, generator=g).half()
        return X, Y, acc0

    def _assert_exact_twice_inputs_unchanged(self, fn, inputs, refs):
        """Two calls with the same inputs: both exact, every input unchanged.

        If an accumulator wrote into a caller's init (#4838), that input
        changes and the second call starts from the first call's result.
        ``refs`` holds one exact reference per output. Each result is brought
        to the host before the next call, so the second call cannot overwrite
        the first result's memory.
        """
        on_device = [t.to(DEVICE_NAME) for t in inputs]
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        for _ in range(2):
            outs = compiled(*on_device)
            outs = outs if isinstance(outs, tuple) else (outs,)
            self.assertEqual(len(outs), len(refs))
            for out, ref in zip(outs, refs):
                torch.testing.assert_close(out.cpu().float(), ref, atol=0.0, rtol=0.0)
        for before, after in zip(inputs, on_device):
            self.assertTrue(torch.equal(after.cpu(), before), "a caller input changed")

    def test_carry_mode_split_k_caller_init(self):
        """#4838: a caller-owned init is copied, never accumulated into."""
        X, Y, acc0 = self._exact_split_k_operands((M, N))
        ref = acc0.float() + X.float() @ Y.float()
        self._assert_exact_twice_inputs_unchanged(
            split_k_caller_init_fn, (X, Y, acc0), (ref,)
        )

    def test_carry_mode_split_k_transposed_caller_init(self):
        """#4838: a transposed view of a caller init is copied as its storage.

        acc0 is [N, M] and the carry starts from acc0.t() ([M, N], not
        square), so a copy that dropped the transpose, or wrote through to
        the caller's buffer, fails the exact comparison.
        """
        X, Y, acc0 = self._exact_split_k_operands((N, M))
        ref = acc0.t().float() + X.float() @ Y.float()
        self._assert_exact_twice_inputs_unchanged(
            split_k_transposed_caller_init_fn, (X, Y, acc0), (ref,)
        )

    def test_carry_mode_split_k_transposed_caller_init_old_value_reader(self):
        """#4838: the transposed caller init's old value has another reader.

        ``b`` adds ``a``'s pre-trip value, so ``a`` needs an in-loop snapshot
        on top of its pre-loop copy; both must copy the caller's storage and
        keep the transpose. Every sum is an integer of at most 396 (``b``
        adds four values of at most 3 + 64 * trip), so the check is exact.
        """
        X, Y, acc0 = self._exact_split_k_operands((N, M))
        refs = split_k_transposed_caller_init_two_carries_reference(X, Y, acc0)
        self._assert_exact_twice_inputs_unchanged(
            split_k_transposed_caller_init_two_carries_fn, (X, Y, acc0), refs
        )

    def test_nested_inner_loops_share_one_init(self):
        """#4838: an inner loop's pre-loop copy re-runs on every outer trip.

        Both inner loops start from one fill made in the outer loop's body, so
        the first one gets a pre-loop copy. If that copy ran once instead of on
        every outer trip, later outer trips would start from a stale sum.
        """
        X, Y, _ = self._exact_split_k_operands((M, N))
        ref = nested_two_inner_loops_shared_init_reference(X, Y)
        self._assert_exact_twice_inputs_unchanged(
            nested_two_inner_loops_shared_init_fn, (X, Y), (ref,)
        )

    def test_carry_mode_online_softmax(self):
        """Carry mode: 3-leaf carry (m, denom, acc), online-softmax over K/V tiles.

        Case 4 (multiple independent carries) from the design spec's minimum
        coverage list. carry_bindings_for/splice_while_loop's per-binding loop
        is already generic over an arbitrary-length carry list; this is the
        first fixture that actually drives a 3-leaf init= end to end, both to
        confirm the pytree carry survives decompose_scan_to_while_loop's
        scan -> while_loop decomposition intact, and to confirm
        _extra_readers_of_placeholder/_snapshot_carry_placeholder correctly
        handle the write-after-read hazard this body's own m carry hits:
        `correction = exp(m - m_new)` reads m's OLD value a second time,
        after m_new (m's per-iteration output) has already been computed --
        the exact case an in-place-only rewrite would silently corrupt.
        """
        Q = cached_xavier((LQ, D))
        K = cached_xavier((LK, D), differentiation=1)
        V = cached_xavier((LK, D), differentiation=2)
        ref = online_softmax_reference(
            dl16_round(Q.float()), dl16_round(K.float()), dl16_round(V.float())
        )

        Q_spyre = Q.to(DEVICE_NAME)
        K_spyre = K.to(DEVICE_NAME)
        V_spyre = V.to(DEVICE_NAME)

        compiled = torch.compile(online_softmax_fn, backend="inductor", fullgraph=True)
        out = compiled(Q_spyre, K_spyre, V_spyre)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_batched_map_over_online_softmax_carry(self):
        """An inner Lk advance stays on a full outer-staged K buffer."""
        Q = cached_xavier((B, 64, 128))
        K = cached_xavier((B, 256, 128), differentiation=1)
        V = cached_xavier((B, 256, 128), differentiation=2)
        Qb, Kb, Vb = (
            dl16_round(Q.float()),
            dl16_round(K.float()),
            dl16_round(V.float()),
        )
        ref = torch.softmax(Qb @ Kb.transpose(-1, -2), dim=-1)
        ref = ref @ Vb

        compiled = torch.compile(
            batched_online_softmax_fn, backend="inductor", fullgraph=True
        )
        out = compiled(Q.to(DEVICE_NAME), K.to(DEVICE_NAME), V.to(DEVICE_NAME))

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_gather_mode_paged_pages(self):
        """Kind.GATHER: the body gathers its own page, one per trip.

        Case 3 from the design spec's minimum coverage list, and the shape
        paged attention actually wants: tile the block table, keep the page
        pool invariant, and let the body read its page index out of the tile.
        The index is a point read whose address advances with the spliced loop
        and has no iteration dim, so this drives
        the advance read off the index, leave the read direct (never staged
        into scratch),
        keep the loop term in the index (per_trip_index pins it in the base
        coordinates, so the advance is not applied twice), and
        insert_restickify's per-dep advance handover. Numerics, not just compilation: every one of those can be
        got wrong in a way that compiles and re-reads the same page.

        Two matmuls per trip and a distinct page per trip, so an advance
        applied to the wrong operand or dropped entirely shows up as a large
        mismatch rather than rounding.
        """
        _, table, _ = paged_gather_inputs()
        pages = cached_xavier((PAGE_POOL, PAGE_SIZE, PAGE_HS))
        q = cached_xavier((PAGE_LQ, PAGE_HS), differentiation=1)
        ref = paged_gather_reference(dl16_round(pages.float()), dl16_round(q.float()))

        compiled = torch.compile(paged_gather_fn, backend="inductor", fullgraph=True)
        out = compiled(pages.to(DEVICE_NAME), table.to(DEVICE_NAME), q.to(DEVICE_NAME))

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_gather_mode_paged_pages_kv(self):
        """Kind.GATHER with separate K and V pools: one marker, two consumers.

        Numerics for the shape spyre-inference's page_attn_kernel actually
        has (see paged_gather_kv_fn): the page index sliced out of the tiled
        block table feeds an index_select per cache, so the table's single
        tile_dim_marker has two consuming reads. Compilation alone is covered
        device-lessly by TestConsumeTileDimMarkers.test_marker_with_two_
        computed_buffer_consumers_maps_both; what only the device can show is
        whether the marker's per-trip advance was composed into BOTH gathers.
        Getting that wrong for one of them re-reads page PAGE_ORDER[0]'s K
        (or V) on every trip -- a large mismatch here, and invisible on CPU.

        Distinct from test_softmax_row_tiled_small's own multi-consumer
        coverage in the one respect that matters: softmax's two consumers
        read a marker on a whole-row tile, whereas the marker here carries a
        genuine per-trip advance, so a consumer resolved by renaming rather
        than by composition is silent there and loud here.
        """
        _, _, table, _ = paged_gather_kv_inputs()
        k_pages = cached_xavier((PAGE_POOL, PAGE_SIZE, PAGE_HS))
        v_pages = cached_xavier((PAGE_POOL, PAGE_SIZE, PAGE_HS), differentiation=1)
        q = cached_xavier((PAGE_LQ, PAGE_HS), differentiation=2)
        ref = paged_gather_kv_reference(
            dl16_round(k_pages.float()),
            dl16_round(v_pages.float()),
            dl16_round(q.float()),
        )

        compiled = torch.compile(paged_gather_kv_fn, backend="inductor", fullgraph=True)
        out = compiled(
            k_pages.to(DEVICE_NAME),
            v_pages.to(DEVICE_NAME),
            table.to(DEVICE_NAME),
            q.to(DEVICE_NAME),
        )

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_map_mode_high_rank_matmul_every_out_dim(self):
        """A broadcast matmul tile stacked along each non-zero dim: a seven-axis fold.

        The tile is [2, 4, 24, 8, 32, 48], so scan's stacked output has seven axes,
        and any out_dim != 0 makes the fold a copy. Unmerged, that copy has seven
        dimensions, one more than Spyre's identity op takes, and failed with "Not
        enough dimensions" (#6726). Each out_dim merges different groups, and codegen
        may split a merged group back apart, so each one is compiled and checked.
        """
        x = cached_xavier((48, 8, 32, 64))
        b = cached_xavier((2, 4, 1, 8, 64, 48), differentiation=1)
        b_spyre = b.to(DEVICE_NAME)
        tile = 24
        ref_tiles = [
            torch.matmul(dl16_round(x[i : i + tile].float()), dl16_round(b.float()))
            for i in range(0, x.shape[0], tile)
        ]

        for out_dim in range(1, 6):
            with self.subTest(out_dim=out_dim):
                torch._dynamo.reset()

                def fn(x, out_dim=out_dim):
                    def body(_, tiles):
                        (t,) = tiles
                        return None, torch.matmul(t, b_spyre)

                    _, out = for_each_tile(
                        body, (x,), dims=(0,), tile_size=tile, out_dim=out_dim
                    )
                    return out

                compiled = torch.compile(fn, backend="inductor", fullgraph=True)
                out = compiled(x.to(DEVICE_NAME))

                ref = torch.cat(ref_tiles, dim=out_dim)
                self.assertEqual(tuple(out.shape), tuple(ref.shape))
                torch.testing.assert_close(
                    out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
                )


class _CountEAShuffles(CustomPreSchedulingPasses):
    """Pre-scheduling pipeline that records the EA shuffles the pass left.

    ``insert_ea_shuffle`` tags every copy it inserts with ``ea_shuffle``
    (an entry of ``_SPYRE_METADATA_ATTRS`` in pass_utils.py), so counting the
    tagged ops after the pipeline says whether a compiled graph needed any
    element-arrangement reorder at all.
    """

    shuffles: list[str] = []

    def __call__(self, graph) -> None:
        super().__call__(graph)
        type(self).shuffles = [
            op.get_name()
            for op in all_ops(graph.operations)
            if getattr(op, "ea_shuffle", False)
        ]


class TestForEachTilePointwiseE2E(_DynamoResetTestCase):
    """Single-level map-mode pointwise/softmax fixtures, simpler than TestForEachTileE2E.

    for_each_tile doesn't need an exhaustive combinatorial grid of shapes and
    tile counts; these cases exist to give the lowering pipeline easy-to-debug
    pointwise/reduction coverage of its own. Each op is tested at a small,
    single-stick debug size and again at a tile_size that spans multiple
    64-fp16-element sticks -- multi-stick tiling has historically been a source
    of bugs (see the device_size[1] note on softmax_row_tiled_fn in
    for_each_tile_fixtures.py), so both sizes are kept as separate tests
    rather than only covering the large one.

    References here skip dl16_round: unlike TestForEachTileE2E's matmuls,
    these ops don't contract over a dimension, so they don't amplify
    rounding error, and the kept ATOL/RTOL=0.1 tolerance already covers the
    fp16-vs-dl16 gap.
    """

    ATOL = 0.1
    RTOL = 0.1

    def test_add_tiled_small(self):
        A = cached_randn((ROWS, COLS))
        B = cached_randn((ROWS, COLS), differentiation=1)
        A_spyre, B_spyre = A.to(DEVICE_NAME), B.to(DEVICE_NAME)
        ref = add_tiled_reference(A.float(), B.float())

        compiled = torch.compile(add_tiled_fn, backend="inductor", fullgraph=True)
        out = compiled(A_spyre, B_spyre, 2)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_add_tiled_multi_stick(self):
        A = cached_randn((STICK_ROWS, STICK_COLS))
        B = cached_randn((STICK_ROWS, STICK_COLS), differentiation=1)
        A_spyre, B_spyre = A.to(DEVICE_NAME), B.to(DEVICE_NAME)
        ref = add_tiled_reference(A.float(), B.float())

        compiled = torch.compile(add_tiled_fn, backend="inductor", fullgraph=True)
        # tile_size=128 rows, full 128-col width -> 2 sticks/row per tile.
        out = compiled(A_spyre, B_spyre, 128)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_abs_tiled_small(self):
        A = cached_randn((ROWS, COLS))
        A_spyre = A.to(DEVICE_NAME)
        ref = abs_tiled_reference(A.float())

        compiled = torch.compile(abs_tiled_fn, backend="inductor", fullgraph=True)
        out = compiled(A_spyre, 2)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_abs_tiled_multi_stick(self):
        A = cached_randn((STICK_ROWS, STICK_COLS))
        A_spyre = A.to(DEVICE_NAME)
        ref = abs_tiled_reference(A.float())

        compiled = torch.compile(abs_tiled_fn, backend="inductor", fullgraph=True)
        out = compiled(A_spyre, 128)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_gate_up_silu_chunk_tiled_multi_stick(self):
        """#6329: silu(gate) * up, splitting the tile's last dim with `chunk`
        inside the body. The upper half's load index is a loop symbol plus
        the chunk-boundary offset within the same tile dimension, which used
        to fail to delinearize back into per-dim marker coordinates.

        Each half of the chunk is a full 64-element stick wide
        (STICK_COLS=128 // 2): a chunk boundary narrower than one stick hits
        a separate, unrelated restickify-padding limitation (not this bug;
        `LoopStructureError`/`counted loop ... not all members of it`), so
        this fixture is only exercised at the stick-aligned size.
        """
        X = cached_randn((STICK_ROWS, STICK_COLS))
        X_spyre = X.to(DEVICE_NAME)
        ref = gate_up_silu_tiled_reference(X.float())

        compiled = torch.compile(
            gate_up_silu_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, 128)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def _check_upcast_add_tiled(self, downcast_in_body):
        # Multiples of 1/64 below 5 are exact in fp16 and fp32, so a staggered
        # stick read as standard cannot hide inside a tolerance.
        A = (torch.arange(STICK_ROWS * STICK_COLS) % 257 / 64).to(torch.float16)
        A = A.reshape(STICK_ROWS, STICK_COLS)
        compiled = torch.compile(
            upcast_add_tiled_fn, backend="inductor", fullgraph=True, dynamic=False
        )
        out = compiled(A.to(DEVICE_NAME), 64, downcast_in_body)

        torch.testing.assert_close(
            out.cpu(), upcast_add_tiled_reference(A), atol=0, rtol=0
        )

    def _check_upcast_tiled_exact(self, fn, reference, expect_ea_shuffles):
        # Same exactness contract as _check_upcast_add_tiled: the reference
        # stays on multiples of 1/64, exact through fp16 and fp32.
        #
        # The EA-shuffle count is what separates this fix from #5495's
        # compensating shuffle (#6462): a value check alone passes either way,
        # because a shuffle makes a STANDARD-tagged stacked output read back
        # correctly too. With the allocation deferred to its writers the
        # stacked output is tagged with the body's staggered arrangement, so
        # insert_ea_shuffle has nothing to reorder.
        A = (torch.arange(STICK_ROWS * STICK_COLS) % 257 / 64).to(torch.float16)
        A = A.reshape(STICK_ROWS, STICK_COLS)
        _CountEAShuffles.shuffles = []
        with (
            patch.object(ts_passes, "CustomPreSchedulingPasses", _CountEAShuffles),
            # A cache hit would skip the pipeline this test inspects.
            torch._inductor.config.patch(force_disable_caches=True),
        ):
            compiled = torch.compile(
                fn, backend="inductor", fullgraph=True, dynamic=False
            )
            out = compiled(A.to(DEVICE_NAME), 64)

        self.assertEqual(
            len(_CountEAShuffles.shuffles),
            expect_ea_shuffles,
            f"expected {expect_ea_shuffles} EA shuffle(s), got "
            f"{_CountEAShuffles.shuffles}",
        )
        torch.testing.assert_close(out.cpu(), reference(A), atol=0, rtol=0)

    def test_upcast_add_downcast_in_body(self):
        self._check_upcast_add_tiled(downcast_in_body=True)

    def test_upcast_add_in_body_downcast_after_loop(self):
        self._check_upcast_add_tiled(downcast_in_body=False)

    def test_upcast_add_chain_after_loop(self):
        # #6462: fp32 readers between the loop's stacked output and the final
        # downcast must carry the stacked output's staggered arrangement, not
        # only the first reader after the loop. No EA shuffle may compensate
        # for a STANDARD tag on the stacked output.
        self._check_upcast_tiled_exact(
            upcast_add_chain_tiled_fn,
            upcast_add_chain_tiled_reference,
            expect_ea_shuffles=0,
        )

    def test_upcast_add_fp32_out_after_loop(self):
        # #6462: D2H of the loop's staggered fp32 stacked output, read one
        # pointwise op after the loop, restores standard element order without
        # an EA shuffle compensating for a STANDARD tag on the stacked output.
        self._check_upcast_tiled_exact(
            upcast_add_fp32_out_tiled_fn,
            upcast_add_fp32_out_tiled_reference,
            expect_ea_shuffles=0,
        )

    def _check_mixed_ea_add_tiled(self, upcast_in_body):
        """A mixed-EA add in a loop body: the shuffle joins the consumer's loop.

        Multiples of 1/64 below 5 are exact in fp16 and fp32, so a staggered
        stick read as standard cannot hide inside a tolerance.

        The add mixes a staggered upcast with a STANDARD operand, so the body
        needs exactly one EA shuffle for the staggered one. That count is also
        the control for the zero-shuffle assertions above: it shows the
        recorder sees a shuffle when the pass inserts one.
        """
        A = (torch.arange(STICK_ROWS * STICK_COLS) % 257 / 64).to(torch.float16)
        A = A.reshape(STICK_ROWS, STICK_COLS)
        B = (torch.arange(STICK_ROWS * STICK_COLS) % 131 / 64).float()
        B = B.reshape(STICK_ROWS, STICK_COLS)
        _CountEAShuffles.shuffles = []
        with (
            patch.object(ts_passes, "CustomPreSchedulingPasses", _CountEAShuffles),
            # A cache hit would skip the pipeline this test inspects.
            torch._inductor.config.patch(force_disable_caches=True),
        ):
            compiled = torch.compile(
                mixed_ea_add_tiled_fn, backend="inductor", fullgraph=True, dynamic=False
            )
            out = compiled(A.to(DEVICE_NAME), B.to(DEVICE_NAME), 64, upcast_in_body)

        self.assertEqual(
            len(_CountEAShuffles.shuffles),
            1,
            "expected 1 EA shuffle for the staggered operand, got "
            f"{_CountEAShuffles.shuffles}",
        )
        torch.testing.assert_close(
            out.cpu(), mixed_ea_add_tiled_reference(A, B), atol=0, rtol=0
        )

    def test_mixed_ea_add_tiled_upcast_in_body(self):
        self._check_mixed_ea_add_tiled(upcast_in_body=True)

    def test_mixed_ea_add_tiled_upcast_before_loop(self):
        self._check_mixed_ea_add_tiled(upcast_in_body=False)

    def test_abs_add_mul_tiled_small(self):
        A = cached_randn((ROWS, COLS))
        B = cached_randn((ROWS, COLS), differentiation=1)
        C = cached_randn((ROWS, COLS), differentiation=2)
        A_spyre = A.to(DEVICE_NAME)
        B_spyre = B.to(DEVICE_NAME)
        C_spyre = C.to(DEVICE_NAME)
        ref = abs_add_mul_tiled_reference(A.float(), B.float(), C.float())

        compiled = torch.compile(
            abs_add_mul_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(A_spyre, B_spyre, C_spyre, 2)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_abs_add_mul_tiled_multi_stick(self):
        A = cached_randn((STICK_ROWS, STICK_COLS))
        B = cached_randn((STICK_ROWS, STICK_COLS), differentiation=1)
        C = cached_randn((STICK_ROWS, STICK_COLS), differentiation=2)
        A_spyre, B_spyre, C_spyre = (
            A.to(DEVICE_NAME),
            B.to(DEVICE_NAME),
            C.to(DEVICE_NAME),
        )
        ref = abs_add_mul_tiled_reference(A.float(), B.float(), C.float())

        compiled = torch.compile(
            abs_add_mul_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(A_spyre, B_spyre, C_spyre, 128)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_softmax_row_tiled_small(self):
        X = cached_randn((ROWS, COLS))
        X_spyre = X.to(DEVICE_NAME)
        ref = softmax_row_tiled_reference(X.float())

        compiled = torch.compile(
            softmax_row_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, 2)

        torch.testing.assert_close(out.cpu().float(), ref, atol=0.02, rtol=0.1)

    def test_softmax_row_tiled_multi_stick(self):
        """Row-tile size spans 2 sticks/row -- see test_hint_softmax_row_tiling."""
        # abs=True: softmax is invariant to input sign, so this is purely
        # fidelity to the old torch.rand ([0, 1)) input this test used
        # before switching to cached_randn, not a correctness requirement.
        X = cached_randn((STICK_ROWS, STICK_COLS), abs=True)
        X_spyre = X.to(DEVICE_NAME)
        ref = softmax_row_tiled_reference(X.float())

        compiled = torch.compile(
            softmax_row_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, 128)

        # Tight atol, same rationale as test_hint_softmax_row_tiling: a
        # per-tile device_size bug that shrinks the row-stride dim would
        # corrupt stick groups after the first with an error far exceeding
        # fp16 rounding noise on random inputs in [0, 1).
        torch.testing.assert_close(out.cpu().float(), ref, atol=0.02, rtol=0.1)

    def _check_layer_norm_row_tiled(self, rows, cols, tile_size):
        X = cached_randn((rows, cols))
        weight = cached_randn((cols,), differentiation=1) + 1.0
        bias = cached_randn((cols,), differentiation=2) * 0.1
        X_spyre, weight_spyre, bias_spyre = (
            X.to(DEVICE_NAME),
            weight.to(DEVICE_NAME),
            bias.to(DEVICE_NAME),
        )
        ref = layer_norm_row_tiled_reference(X.float(), weight.float(), bias.float())

        compiled = torch.compile(
            layer_norm_row_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, weight_spyre, bias_spyre, tile_size)

        # Uses the class's ATOL=RTOL=0.1 default: layer_norm's output isn't
        # bounded like softmax's, so it keeps that rather than a tighter atol.
        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_layer_norm_row_tiled_small(self):
        """#6612: F.layer_norm inside a for_each_tile body used to fail to
        compile -- see layer_norm_row_tiled_fn's docstring for the mechanism.
        """
        self._check_layer_norm_row_tiled(ROWS, COLS, tile_size=2)

    def test_layer_norm_row_tiled_multi_stick(self):
        """Same as test_layer_norm_row_tiled_small, at a tile_size spanning
        multiple sticks/row -- see test_softmax_row_tiled_multi_stick.
        """
        self._check_layer_norm_row_tiled(STICK_ROWS, STICK_COLS, tile_size=128)

    def test_reshape_sum_tiled_multi_stick(self):
        """Issue #6407 shape class: the reduce axis only exists in a reshaped
        view of the tile, entering the load with a stride that is a multiple
        of the tile's row stride (here 16*128 vs 128)."""
        X = cached_randn((STICK_ROWS, STICK_COLS))
        X_spyre = X.to(DEVICE_NAME)
        ref = reshape_sum_tiled_reference(X.float(), 128, 8)

        compiled = torch.compile(
            reshape_sum_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, 128, 8)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_reshape_sum_column_tiled(self):
        """#6407 on column tiles: the tile reads its input at row stride 128
        but its own layout has row stride 64, so folding the reduce term into
        any dim but the row dim reads the wrong elements."""
        X = cached_randn((STICK_ROWS, STICK_COLS))
        X_spyre = X.to(DEVICE_NAME)
        ref = reshape_sum_tiled_reference(X.float(), 64, 8, dim=1)

        compiled = torch.compile(
            reshape_sum_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, 64, 8, 1)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_reshape_sum_tiled_3d_inner_fold(self):
        """A [2, 4, 64] row tile reshaped to (4, 2, 64): the reduce term 128*r
        only divides the inner stride 64, so the fold leaves that coordinate
        out of range -- harmless, since the tile reads at its own strides."""
        X = cached_randn((4, 4, 64))
        X_spyre = X.to(DEVICE_NAME)
        ref = reshape_sum_tiled_reference(X.float(), 2, 4)

        compiled = torch.compile(
            reshape_sum_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, 2, 4)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_reshape_mul_sum_tiled_whole_operand(self):
        """Wrong-answer form of #6407: a whole operand keeps the reduce axis in
        the kernel, so the bug compiled and read one tile window per step."""
        X = cached_randn((STICK_ROWS, STICK_COLS))
        W = cached_randn((128, STICK_COLS))
        ref = reshape_mul_sum_tiled_reference(X.float(), W.float(), 128, 8)

        compiled = torch.compile(
            reshape_mul_sum_tiled_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X.to(DEVICE_NAME), W.to(DEVICE_NAME), 128, 8)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )


def _attention_core(q, k, v):
    scores = torch.matmul(q, k.transpose(-2, -1)) * 0.125
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def _tiled_attention(q, k, v):
    def body(_, tiles):
        return None, _attention_core(*tiles)

    _, out = for_each_tile(body, (q, k, v), dims=(0, 0, 0), tile_size=2, out_dim=0)
    return out


def _nested_tiled_attention(q, k, v):
    def outer(_, batch_tiles):
        def inner(_, head_tiles):
            return None, _attention_core(*head_tiles)

        _, out = for_each_tile(
            inner, batch_tiles, dims=(1, 1, 1), tile_size=2, out_dim=1
        )
        return None, out

    _, out = for_each_tile(outer, (q, k, v), dims=(0, 0, 0), tile_size=2, out_dim=0)
    return out


class TestForEachTileAttentionFusionE2E(_DynamoResetTestCase):
    """Upstream's attention fusion is off in Spyre compiles (#7185): the fused op is
    an extern kernel, which cannot run in a counted loop and is slower outside one."""

    def _run(self, fn):
        from torch._dynamo.utils import counters

        args = [cached_randn((4, 4, 128, 64), differentiation=i) for i in range(3)]
        ref = _attention_core(*(a.float() for a in args))
        counters.clear()
        # Caches off: a cache hit skips the joint graph passes under test.
        with torch._inductor.config.patch(force_disable_caches=True):
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            out = compiled(*(a.to(DEVICE_NAME) for a in args))
        self.assertEqual(counters["inductor"]["fuse_attention"], 0)
        torch.testing.assert_close(out.cpu().float(), ref, atol=2e-2, rtol=2e-2)

    def test_attention_in_loop_body(self):
        self._run(_tiled_attention)

    def test_attention_in_nested_loop_body(self):
        self._run(_nested_tiled_attention)

    def test_attention_outside_loop(self):
        self._run(_attention_core)


class TestForEachTileNestedMapE2E(_DynamoResetTestCase):
    """Two-level nested for_each_tile, both levels pure map mode (no carry).

    Separate tier from the carry-based nested fixtures in
    for_each_tile_fixtures.py (nested_split_m_then_k_fn,
    triple_nested_stardep_*): here the outer loop tiles one dimension and
    the inner loop tiles a DIFFERENT dimension of the same operands, and
    neither level carries a reduction -- the simplest shape that still
    requires dimension-provenance resolution across two nesting levels.
    """

    ATOL = 0.1
    RTOL = 0.1

    @unittest.expectedFailure
    def test_nested_add_outer_row_inner_col_small(self):
        """Nested tiling with a sub-stick (2-element) inner column tile.

        XFAIL at compile time: ``Unsupported: ... Unexpected stick expression
        Mod(d1, 2): expected Mod(var, 64), a bare variable, 0, or any of
        those with a constant offset``.

        Root cause: the innermost tile add's output is reshaped by
        ``for_each_tile`` lowering into ``[2, 4, 2]`` (splitting the row's
        flat 8-wide column axis into 4 tiles of width 2, matching
        ``inner_tile_size=2``). ``_clone_layout`` in
        ``propagate_layouts.py`` builds that buffer's device layout purely
        from its own reshaped shape, picking the size-2 last dim as the
        stick dim. But the consuming op one level up reads the same buffer
        back with the *flattened* ``8*d0 + d1`` index (ranges ``d0:2,
        d1:8``), expecting one whole 8-wide stick-compatible axis. No
        per-shape STL of ``[2, 4, 2]`` can satisfy that: the inner tile
        (2 elements) is far below ``elems_per_stick`` (64), so stick padding
        breaks the 4x replication needed to reconstruct the flat axis,
        producing the unrepresentable ``Mod(d1, 2)`` coordinate. This is a
        genuine sub-stick tiling gap in ``_clone_layout``'s output-STL
        construction, not specific to add or to this test's shape -- fixing
        it needs ``_clone_layout`` to offer (or inherit) a layout that keeps
        the flattened axis whole, deferred as a separate task.
        """
        A = cached_randn((4, 8))
        B = cached_randn((4, 8), differentiation=1)
        A_spyre, B_spyre = A.to(DEVICE_NAME), B.to(DEVICE_NAME)
        ref = nested_add_outer_row_inner_col_reference(A.float(), B.float())

        compiled = torch.compile(
            nested_add_outer_row_inner_col_fn, backend="inductor", fullgraph=True
        )
        out = compiled(A_spyre, B_spyre, 2, 2)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_nested_add_outer_row_inner_col_multi_stick(self):
        A = cached_randn((STICK_ROWS, STICK_COLS))
        B = cached_randn((STICK_ROWS, STICK_COLS), differentiation=1)
        A_spyre, B_spyre = A.to(DEVICE_NAME), B.to(DEVICE_NAME)
        ref = nested_add_outer_row_inner_col_reference(A.float(), B.float())

        compiled = torch.compile(
            nested_add_outer_row_inner_col_fn, backend="inductor", fullgraph=True
        )
        # Outer tiles 128 rows at a time; inner tiles 128 cols (2 sticks) at
        # a time within each outer row-tile.
        out = compiled(A_spyre, B_spyre, 128, 128)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )


class TestForEachTileNestedCarryE2E(_DynamoResetTestCase):
    """Carry-based nested for_each_tile: nested_split_m_then_k_fn (depth=2)
    and the triple_nested_stardep_* family (depth=3), the fixtures named as
    a separate, not-yet-covered tier in TestForEachTileNestedMapE2E's own
    docstring. Unlike that class, every level here carries a matmul
    accumulation rather than being pure map, and the triple_nested_stardep_*
    variants each place a surviving STAR_DEP_KEPT tile_dim_marker at a
    different nesting level (see for_each_tile_fixtures.py's per-fixture
    docstrings), so a wrong per-level advance shows up as a large numeric
    mismatch rather than a compile-time error.

    Same dl16-rounded-reference, xavier-input tolerance rationale as
    TestForEachTileE2E: every level here carries a matmul accumulation, so
    the K-dimension magnitude blowup and fp16-vs-dl16 mismatch both apply.
    """

    ATOL = 1e-2
    RTOL = 1e-2

    def test_nested_split_m_then_k(self):
        """Depth=2: outer maps M, inner carries K (matmul accumulation)."""
        X = cached_xavier((256, 256))
        Y = cached_xavier((256, 64), differentiation=1)
        X_spyre, Y_spyre = X.to(DEVICE_NAME), Y.to(DEVICE_NAME)
        ref = nested_split_m_then_k_reference(
            dl16_round(X.float()), dl16_round(Y.float())
        )

        compiled = torch.compile(
            nested_split_m_then_k_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, Y_spyre)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_triple_nested_stardep_outer(self):
        """Depth=3: surviving STAR_DEP_KEPT marker at the outer level."""
        X = cached_xavier((2, 256, 256))
        Y = cached_xavier((2, 256, 64), differentiation=1)
        X_spyre, Y_spyre = X.to(DEVICE_NAME), Y.to(DEVICE_NAME)
        ref = triple_nested_stardep_outer_reference(
            dl16_round(X.float()), dl16_round(Y.float())
        )

        compiled = torch.compile(
            triple_nested_stardep_outer_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, Y_spyre)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_triple_nested_stardep_middle(self):
        """Depth=3: surviving STAR_DEP_KEPT markers at outer and middle."""
        X = cached_xavier((2, 256, 256))
        Y = cached_xavier((2, 256, 64), differentiation=1)
        X_spyre, Y_spyre = X.to(DEVICE_NAME), Y.to(DEVICE_NAME)
        ref = triple_nested_stardep_middle_reference(
            dl16_round(X.float()), dl16_round(Y.float())
        )

        compiled = torch.compile(
            triple_nested_stardep_middle_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, Y_spyre)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_triple_nested_stardep_inner(self):
        """Depth=3: same outer STAR_DEP_KEPT marker as outer_fn; inner
        marker is INLINE_ERASED despite the fixture's name (see
        for_each_tile_fixtures.py's docstring)."""
        X = cached_xavier((2, 256, 256))
        Y = cached_xavier((2, 256, 64), differentiation=1)
        X_spyre, Y_spyre = X.to(DEVICE_NAME), Y.to(DEVICE_NAME)
        ref = triple_nested_stardep_inner_reference(
            dl16_round(X.float()), dl16_round(Y.float())
        )

        compiled = torch.compile(
            triple_nested_stardep_inner_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, Y_spyre)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_triple_nested_stardep_multilevel(self):
        """Depth=3: same outer STAR_DEP_KEPT markers as outer_fn plus a
        middle-level `* 1.0`; the inner marker is lost regardless (see
        for_each_tile_fixtures.py's docstring)."""
        X = cached_xavier((2, 256, 256))
        Y = cached_xavier((2, 256, 64), differentiation=1)
        X_spyre, Y_spyre = X.to(DEVICE_NAME), Y.to(DEVICE_NAME)
        ref = triple_nested_stardep_multilevel_reference(
            dl16_round(X.float()), dl16_round(Y.float())
        )

        compiled = torch.compile(
            triple_nested_stardep_multilevel_fn, backend="inductor", fullgraph=True
        )
        out = compiled(X_spyre, Y_spyre)

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )

    def test_nested_online_softmax(self):
        """Map-outer/carry-inner nesting with a multi-leaf carry.

        nested_online_softmax_fn maps Q-row-tiles around online_softmax_fn's
        own 3-leaf (m, denom, acc) carry over K/V tiles -- unlike
        test_batched_map_over_online_softmax_carry (which stages full K/V
        buffers in the outer loop and tiles Lk in the inner one), this
        fixture re-runs the ENTIRE online-softmax recurrence, including its
        own K/V tiling, once per outer Q-tile: the nesting wraps a full
        inner for_each_tile call rather than sharing one carry-tiling level
        across both loops.
        """
        Q = cached_xavier((LQ, D))
        K = cached_xavier((LK, D), differentiation=1)
        V = cached_xavier((LK, D), differentiation=2)
        ref = nested_online_softmax_reference(
            dl16_round(Q.float()), dl16_round(K.float()), dl16_round(V.float())
        )

        compiled = torch.compile(
            nested_online_softmax_fn, backend="inductor", fullgraph=True
        )
        out = compiled(Q.to(DEVICE_NAME), K.to(DEVICE_NAME), V.to(DEVICE_NAME))

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )


class TestForEachTileNestedGatherE2E(_DynamoResetTestCase):
    """Kind.GATHER nested inside another for_each_tile level.

    paged_gather_fn/paged_gather_kv_fn (TestForEachTileE2E) exercise
    Kind.GATHER but only as a single loop level. paged_gather_nested_fn
    wraps an outer map over Q-row-tiles around that same gather-mode body
    (tiled block table, invariant page pool, one page gathered per trip),
    the shape paged attention would want with an outer query tile.
    """

    ATOL = 1e-2
    RTOL = 1e-2

    def test_gather_mode_nested_paged_pages(self):
        _, table, _ = paged_gather_inputs()
        pages = cached_xavier((PAGE_POOL, PAGE_SIZE, PAGE_HS))
        q = cached_xavier((PAGE_LQ, PAGE_HS), differentiation=1)
        ref = paged_gather_nested_reference(
            dl16_round(pages.float()), dl16_round(q.float())
        )

        compiled = torch.compile(
            paged_gather_nested_fn, backend="inductor", fullgraph=True
        )
        out = compiled(pages.to(DEVICE_NAME), table.to(DEVICE_NAME), q.to(DEVICE_NAME))

        torch.testing.assert_close(
            out.cpu().float(), ref, atol=self.ATOL, rtol=self.RTOL
        )


def _record_loop_membership(result: dict):
    """A pre-scheduling pipeline that records, once it is done, where the ops that
    claim a loop (``enclosing_loops``) sit in the node tree.

    An extern constant is exempt: ``dedup_and_promote_constants`` hoists a body
    constant to the head of the graph and it keeps its ``loop_member`` (see
    ``counted_loop_path``), so it claims a loop from the top level by design.
    ``result`` is filled in rather than kept on the class, so tests share no state.
    """
    from torch_spyre._inductor.ir import SpyreConstantFallback
    from torch_spyre._inductor.loop_facts import enclosing_loops
    from torch_spyre._inductor.loop_node import LoopNode

    class _Record(CustomPreSchedulingPasses):
        def __call__(self, graph) -> None:
            super().__call__(graph)

            def claims_a_loop(op):
                return not isinstance(op, SpyreConstantFallback) and bool(
                    enclosing_loops(op)
                )

            result["top_level"] = [
                op.get_operation_name()
                for op in graph.operations
                if not isinstance(op, LoopNode) and claims_a_loop(op)
            ]
            result["in_body"] = [
                op.get_operation_name()
                for node in graph.operations
                if isinstance(node, LoopNode)
                for op in all_ops(node.body)
                if claims_a_loop(op)
            ]

    return _Record


def _record_weight_readers(result: dict, weight_shape: list[int]):
    """A pre-scheduling pipeline that records, once it is done, what reads the
    graph input of ``weight_shape``: each reader's body type (``Reduction`` for a
    matmul, ``Pointwise`` for a staging copy)."""

    class _Record(CustomPreSchedulingPasses):
        def __call__(self, graph) -> None:
            super().__call__(graph)
            (weight,) = [
                name
                for name in graph.graph_input_names
                if [int(s) for s in graph.graph_inputs[name].get_size()] == weight_shape
            ]
            result["weight_readers"] = [
                type(getattr(op, "data", op)).__name__
                for op in all_ops(graph.operations)
                if any(
                    getattr(dep, "name", None) == weight
                    for dep in op.get_read_writes().reads
                )
            ]

    return _Record


class TestNestedTileReadElisionE2E(_DynamoResetTestCase):
    """A nested for_each_tile keeps the outer loop's per-trip tile of a graph
    input as a copy the inner matmul reads every trip. When the post-layout proof
    holds, read-copy elision removes the copy and the matmul reads the input
    directly; ``SPYRE_READ_COPY_ELISION=0`` keeps it.

    Two weight layouts, both expert-major as the sparse-MoE pools lay them out:
    ``[E, N/64, K, 64]`` (the copy's own dim order) and ``[E, K, N/64, 64]``
    (``dma_moe_expert_weight_to_spyre``), from which the copy is a relayout.

    The carry is stored in fp16 between trips, so the reference rounds it after
    every add (``dl16_round``) from dl16-rounded operands, as
    TestForEachTileE2E does; xavier operands keep each product near unit scale.
    """

    E, T, K, N = 2, 512, 256, 256
    ATOL = 1e-2
    RTOL = 1e-2

    def _inputs(self):
        x = cached_xavier((self.T, self.K))
        w = cached_xavier((self.E, self.K, self.N), differentiation=1)
        acc = torch.zeros(EXPERT_TOKEN_TILE, self.N, dtype=torch.float16)
        return x, w, acc

    @staticmethod
    def _dim_order_weight(w):
        from torch_spyre._C import (
            SpyreTensorLayout,
            copy_tensor,
            spyre_empty_with_layout,
        )

        layout = SpyreTensorLayout(list(w.shape), list(w.stride()), w.dtype, [1, 0, 2])
        moved = spyre_empty_with_layout(
            w.size(), w.stride(), w.dtype, layout, device=torch.device(DEVICE_NAME)
        )
        copy_tensor(w, moved, non_blocking=False)
        return moved

    @staticmethod
    def _moe_dma_weight(w):
        from torch_spyre.model_utils import dma_moe_expert_weight_to_spyre

        return dma_moe_expert_weight_to_spyre(w, device=DEVICE_NAME)

    def _run(self, place_weight, *, elide):
        x, w, acc = self._inputs()
        x_dev = x.to(DEVICE_NAME)  # starts the runtime before a layout allocation
        args = (x_dev, place_weight(w), acc.to(DEVICE_NAME))
        result: dict = {}
        with (
            config.patch(read_copy_elision=elide),
            # A cache hit would skip the pipeline this test inspects.
            torch._inductor.config.patch(force_disable_caches=True),
            patch.object(
                ts_passes,
                "CustomPreSchedulingPasses",
                _record_weight_readers(result, [self.E, self.K, self.N]),
            ),
        ):
            got = torch.compile(
                nested_expert_weight_tile_fn, fullgraph=True, dynamic=False
            )(*args)
        expected = nested_expert_weight_tile_reference(
            dl16_round(x.float()),
            dl16_round(w.float()),
            acc.float(),
            round_fn=dl16_round,
        )
        torch.testing.assert_close(
            got.cpu().float(), expected, atol=self.ATOL, rtol=self.RTOL
        )
        self.assertIn("weight_readers", result, "the pipeline did not run")
        return result["weight_readers"]

    def test_tile_copy_is_elided(self):
        self.assertEqual(
            self._run(self._dim_order_weight, elide=True),
            ["Reduction"],
            "the inner matmul should read the expert weight directly",
        )

    def test_relayout_tile_copy_is_elided(self):
        self.assertEqual(
            self._run(self._moe_dma_weight, elide=True),
            ["Reduction"],
            "the inner matmul should read the expert weight directly",
        )

    def test_tile_copy_is_kept_without_read_copy_elision(self):
        self.assertEqual(
            self._run(self._dim_order_weight, elide=False),
            ["Pointwise"],
            "the per-trip tile copy should be the only reader of the weight",
        )


class TestSubStickAdvanceReadElisionE2E(_DynamoResetTestCase):
    """A loop's direct read must not advance inside a stick.

    ``routed_expert_scale_fn`` reads expert ``e``'s column of a ``[T, E]`` route
    each trip. The route's stick holds all ``E`` experts, so a direct read would
    advance one element per trip, which codegen cannot apply: every trip would
    read expert 0 (the Qwen4 dense MoE prefill, hf-adapters#875). The expert-major
    copy must stay, and the result must weight each expert by its own column.

    Expert ``e``'s weight is ``(e + 1) / E``, so reading column 0 every trip
    gives ``x`` instead of ``2.5 * x``.
    """

    T, H, E = 128, 128, 4

    def test_sub_stick_advance_keeps_the_copy(self):
        x = cached_xavier((self.T, self.H))
        route = (
            ((torch.arange(self.E) + 1) / self.E).expand(self.T, -1).to(torch.float16)
        )
        with torch._inductor.config.patch(force_disable_caches=True):
            got = torch.compile(routed_expert_scale_fn, fullgraph=True, dynamic=False)(
                x.to(DEVICE_NAME), route.to(DEVICE_NAME)
            )
        expected = routed_expert_scale_reference(
            dl16_round(x.float()), route.float(), round_fn=dl16_round
        )
        torch.testing.assert_close(got.cpu().float(), expected, atol=1e-2, rtol=1e-2)


class _CollectRegions(CustomPreSchedulingPasses):
    """Pre-scheduling pipeline that records the graph's regions once it is done."""

    operations: list = []
    regions: list[PrescribedRegion] = []

    def __call__(self, graph) -> None:
        super().__call__(graph)
        cls = type(self)
        # The leaf ops in program order: graph.operations now keeps its
        # LoopNodes after the pipeline (they reach the scheduler as nodes),
        # and its leaf ops are exactly the flat list the pipeline used to
        # leave.  The program is built from the tree (graph.operations), as
        # the passes that call prescribed_regions build it; its slots are
        # positions in the flat list, which the slicing assertions index.
        cls.operations = list(all_ops(graph.operations))
        cls.regions = prescribed_regions(LoopProgram(graph.operations))


class TestPrescribedRegionsE2E(_DynamoResetTestCase):
    """``prescribed_regions`` on real spliced graphs.

    A region is the span of one outermost ``for_each_tile`` loop: every op its
    node's body holds, stamped or not.  These tests compile the loop and read the
    regions off the graph at the end of the pre-scheduling pipeline.
    """

    def _compile(self, fn, *args):
        _CollectRegions.operations = []
        _CollectRegions.regions = []
        with (
            patch.object(ts_passes, "CustomPreSchedulingPasses", _CollectRegions),
            torch._inductor.config.patch(force_disable_caches=True),
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(*args)
        return _CollectRegions.operations, _CollectRegions.regions

    def _assert_region_is_whole(self, operations, region) -> None:
        """The region is exactly its loop: every op the loop stamped is inside
        it, and every op inside it is either stamped by that loop or listed as
        unstamped."""
        members = operations[region.start : region.stop]
        self.assertEqual({op.get_operation_name() for op in members}, set(region.names))
        for op in members:
            name = op.get_operation_name()
            if name in region.unstamped:
                continue
            self.assertEqual(
                counted_loop_path(op, include_extern=True)[0],
                region.loop_group_id,
                f"{name} is stamped by another loop than its region's",
            )
        outside = operations[: region.start] + operations[region.stop :]
        strays = [
            op.get_operation_name()
            for op in outside
            if counted_loop_path(op, include_extern=True)[:1] == (region.loop_group_id,)
        ]
        self.assertFalse(strays, f"{strays} belong to the loop but lie outside it")

    def test_single_loop_leaves_later_ops_outside(self):
        """An op after the loop is not in the loop's region."""
        A = cached_randn((STICK_ROWS, STICK_COLS))
        B = cached_randn((STICK_ROWS, STICK_COLS), differentiation=1)

        def fn(a, b):
            return add_tiled_fn(a, b, 128) * 2.0

        operations, regions = self._compile(fn, A.to(DEVICE_NAME), B.to(DEVICE_NAME))

        self.assertEqual(len(regions), 1, regions)
        (region,) = regions
        self._assert_region_is_whole(operations, region)
        after = operations[region.stop :]
        self.assertTrue(after, "the multiply after the loop disappeared")
        self.assertFalse(
            [
                op.get_operation_name()
                for op in after
                if op.get_operation_name() in region.names
            ]
        )

    def test_nested_loops_form_one_region(self):
        """An inner loop is part of its outer loop's region, not a region of its own."""
        X = cached_xavier((256, 256))
        Y = cached_xavier((256, 64), differentiation=1)

        operations, regions = self._compile(
            nested_split_m_then_k_fn, X.to(DEVICE_NAME), Y.to(DEVICE_NAME)
        )

        self.assertEqual(len(regions), 1, regions)
        (region,) = regions
        self._assert_region_is_whole(operations, region)
        depths = {
            len(counted_loop_path(op, include_extern=True))
            for op in operations[region.start : region.stop]
            if op.get_operation_name() not in region.unstamped
        }
        self.assertIn(2, depths, "no op in the region carries both loop levels")

    def test_sibling_loops_form_separate_regions(self):
        """Two loops one after the other give two regions, in order."""
        A = cached_randn((STICK_ROWS, STICK_COLS))
        B = cached_randn((STICK_ROWS, STICK_COLS), differentiation=1)

        def fn(a, b):
            return add_tiled_fn(add_tiled_fn(a, b, 128), b, 128)

        operations, regions = self._compile(fn, A.to(DEVICE_NAME), B.to(DEVICE_NAME))

        self.assertEqual(len(regions), 2, regions)
        first, second = regions
        self.assertLessEqual(first.stop, second.start)
        self.assertNotEqual(first.loop_group_id, second.loop_group_id)
        for region in regions:
            self._assert_region_is_whole(operations, region)


class _CollectNodes(CustomPreSchedulingPasses):
    """Pre-scheduling pipeline that keeps the nested list once it is done."""

    operations: list = []

    def __call__(self, graph) -> None:
        super().__call__(graph)
        type(self).operations = list(graph.operations)


class TestMarkerTilingE2E(_DynamoResetTestCase):
    """The tiled dim each loop's marker gives its ops reaches the loop's node.

    ``splice_while_loops`` stamps each loop's members from the marker map that
    ``lookup_marker_dim`` reads, keyed by the id of ``graph.operations``. A
    splice that rebound the list left the earlier loops' maps under a dead id:
    their lookups missed, and the structural fallback found no tiled dim.
    """

    def _nodes(self, fn, *args):
        _CollectNodes.operations = []
        with (
            patch.object(ts_passes, "CustomPreSchedulingPasses", _CollectNodes),
            torch._inductor.config.patch(force_disable_caches=True),
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(*args)
        return [op for op in _CollectNodes.operations if isinstance(op, LoopNode)]

    def test_twin_sibling_loops_tile_the_same_dims(self):
        """Two loops of the same body: the second's ops tile what the first's do."""
        A = cached_randn((STICK_ROWS, STICK_COLS))
        B = cached_randn((STICK_ROWS, STICK_COLS), differentiation=1)

        def fn(a, b):
            return add_tiled_fn(add_tiled_fn(a, b, 128), b, 128)

        first, second = self._nodes(fn, A.to(DEVICE_NAME), B.to(DEVICE_NAME))
        self.assertTrue(any(dims for dims, _ in first.tiling.values()), first.tiling)
        self.assertEqual(sorted(first.tiling.values()), sorted(second.tiling.values()))

    def test_each_inner_loop_records_its_markers_tiled_dim(self):
        """Two inner loops in one outer loop: each inner node records, for some
        member, the dim its marker tiles."""
        g = torch.Generator().manual_seed(0)
        X = torch.randint(0, 2, (M, K), generator=g).half()
        Y = torch.randint(0, 2, (K, N), generator=g).half()
        (outer,) = self._nodes(
            nested_two_inner_loops_shared_init_fn, X.to(DEVICE_NAME), Y.to(DEVICE_NAME)
        )
        inner = [op for op in outer.body if isinstance(op, LoopNode)]
        self.assertEqual(len(inner), 2)
        for node in inner:
            self.assertTrue(
                any(dims or reduction for dims, reduction in node.tiling.values()),
                node.tiling,
            )


# --- trip-range vector gather (loop-trip ranges reach coordinate queries) -----

TRIP_POOL, TRIP_E, TRIP_SIZE, TRIP_HS, TRIP_LQ = 64, 4, 32, 64, 32


def trip_range_build(trips, e):
    pages = (
        torch.pow(torch.tensor(2.0), (torch.arange(TRIP_POOL) % 8).float()) / 64.0
    ).to(torch.float16)
    pages = (
        pages.reshape(TRIP_POOL, 1, 1)
        .expand(TRIP_POOL, TRIP_SIZE, TRIP_HS)
        .contiguous()
    )
    q = torch.full((TRIP_LQ, TRIP_HS), 1.0 / 64.0, dtype=torch.float16)
    table = torch.zeros(trips, 32, dtype=torch.int32)
    for t in range(trips):
        for j in range(e):
            table[t, j] = (t * e + j) % TRIP_POOL
    return pages, table, q


def trip_range_ref(pages, q, ids):
    pf, qf = pages.float(), q.float()
    acc = torch.zeros(TRIP_LQ, TRIP_HS)
    for p in ids:
        page = pf[int(p)]
        acc = acc + (qf @ page.T) @ page
    return acc


def trip_range_fn(e):
    from torch_spyre._inductor.wsr import for_each_tile

    def fn(pages, table, q):
        def body(acc, tiles):
            table_row, pages_all, q_whole = tiles
            idx = table_row[0, 0:e]
            pages_v = pages_all.index_select(0, idx)
            scores = torch.matmul(q_whole.unsqueeze(0), pages_v.transpose(-2, -1))
            out = torch.matmul(scores, pages_v)
            return acc + out.sum(0), None

        acc0 = torch.zeros(TRIP_LQ, TRIP_HS, dtype=q.dtype, device=q.device)
        final, _ = for_each_tile(
            body, (table, pages, q), dims=(0, None, None), tile_size=1, init=acc0
        )
        return final

    return fn


class TestForEachTileTripRangesE2E(_DynamoResetTestCase):
    """A VECTOR page gather per trip (vs paged_gather_fn's point read).

    On the base this fails at trips >= 2 with ``indirect symbol u0 not found in
    indirect_sizes``; with the fix it passes and the output is neither the first
    group repeated nor the advance applied twice.
    """

    ATOL = 1e-3
    RTOL = 1e-3

    def test_multi_trip_vector_page_gather(self):
        e = TRIP_E
        for trips in (1, 2, 4):
            with self.subTest(trips=trips):
                # Reset per case: without it Dynamo generalizes the fixed trip
                # counts across subtests and the for_each_tile splice is skipped.
                torch._dynamo.reset()
                pages, table, q = trip_range_build(trips, e)
                ids = [int(table[t, j]) for t in range(trips) for j in range(e)]
                want = trip_range_ref(pages, q, ids)
                compiled = torch.compile(
                    trip_range_fn(e), backend="inductor", fullgraph=True
                )
                out = (
                    compiled(
                        pages.to(DEVICE_NAME), table.to(DEVICE_NAME), q.to(DEVICE_NAME)
                    )
                    .cpu()
                    .float()
                )
                assert torch.isfinite(out).all()
                torch.testing.assert_close(out, want, atol=self.ATOL, rtol=self.RTOL)
                if trips >= 2:
                    rep_first = trip_range_ref(
                        pages,
                        q,
                        [int(table[0, j]) for _ in range(trips) for j in range(e)],
                    )
                    adv_twice = trip_range_ref(
                        pages,
                        q,
                        [
                            int(table[(2 * t) % trips, j])
                            for t in range(trips)
                            for j in range(e)
                        ],
                    )
                    assert (out - rep_first).abs().max().item() > 1e-2
                    assert (out - adv_twice).abs().max().item() > 1e-2


# --- sub-stick for_each_tile indirect-index advance (issue #4835) -----------


def substick_gather_fn(pool, ids, init):
    from torch_spyre._inductor.wsr import for_each_tile

    def fn(pool, ids, init):
        def body(carry, tiles):
            tile_ids, whole_pool = tiles
            return (carry[0] + whole_pool[tile_ids],), None

        (acc,), _ = for_each_tile(
            body, (ids, pool), dims=(0, None), tile_size=SUBSTICK_TILE, init=(init,)
        )
        return acc

    return fn(pool, ids, init)


SUBSTICK_POOL, SUBSTICK_WIDTH, SUBSTICK_TRIPS, SUBSTICK_TILE = 256, 128, 4, 2


class TestForEachTileSubStickAdvanceE2E(_DynamoResetTestCase):
    """A ``for_each_tile`` whose per-trip indirect-index advance is narrower
    than one physical stick must be refused at compile time, not silently
    compiled to a wrong answer.

    ``ids`` is an int32 tile-advancing (``Kind.SLICE``) operand tiled with
    ``tile_size=SUBSTICK_TILE=2``; each trip therefore advances the index
    tensor's device stick coordinate by 2 int32 elements, well inside a
    single 32-element stick. Before the ``UnalignedStickSplit`` guard added
    by PR #4829, ``SpyreKernel`` computed this sub-stick advance as if it
    were whole-stick, repeating the first tile's gather on every subsequent
    trip. #4829's own regression coverage of that guard
    (``TestIndirectIndexStepGuard`` in test_for_each_tile_lowering.py) only
    exercises it via a synthetic CPU ``sympy`` expression; no test compiles
    an actual sub-stick advance on device. This test closes that gap: it
    asserts that compiling ``substick_gather_fn`` raises the documented
    ``UnalignedStickSplit`` failure (surfaced through the wrapping
    ``InductorError``) instead of returning a plausible-looking wrong
    answer. See issue #4835 and the parent issue #4828.
    """

    def test_substick_indirect_advance_is_refused(self):
        from torch._inductor.exc import InductorError

        ids = torch.arange(SUBSTICK_TRIPS, dtype=torch.int32).to(DEVICE_NAME)
        pool = torch.randn(SUBSTICK_POOL, SUBSTICK_WIDTH, dtype=torch.float16).to(
            DEVICE_NAME
        )
        init = torch.zeros(SUBSTICK_TILE, SUBSTICK_WIDTH, dtype=torch.float16).to(
            DEVICE_NAME
        )

        compiled = torch.compile(substick_gather_fn, backend="inductor", fullgraph=True)
        with pytest.raises(InductorError, match="cuts tensor.*physical stick"):
            compiled(pool, ids, init)


# --- torch.gather along the stick dim inside a for_each_tile body (#7204) ----

LASTDIM_GATHER_SHAPE = (640, 3, 4)


def lastdim_gather_tiled_fn(x, idx, tile_size):
    """``torch.gather(x_tile, -1, idx_tile)`` for every row tile of ``x``."""

    def body(carry, tiles):
        x_tile, idx_tile = tiles
        return carry, torch.gather(x_tile, -1, idx_tile)

    _, out = for_each_tile(body, (x, idx), dims=(0, 0), tile_size=tile_size, out_dim=0)
    return out


def _lastdim_gather_inputs():
    x = cached_randn(LASTDIM_GATHER_SHAPE, dtype=torch.float16)
    gen = torch.Generator().manual_seed(7204)
    idx = torch.randint(
        0, LASTDIM_GATHER_SHAPE[-1], LASTDIM_GATHER_SHAPE, generator=gen
    )
    return x, idx


class TestForEachTileLastDimGatherE2E(_DynamoResetTestCase):
    """#7204: ``torch.gather`` along the stick dim inside a ``for_each_tile`` body.

    The gathered dim is the stick, so the gather constraint in
    ``reorder_nonstick_dims`` re-tiles the value table to move it off the stick.
    The re-tile read the table's device coordinates without ``op``, so the splice
    trip counter ``u0`` was never pinned to trip zero ("indirect symbol u0 not
    found in indirect_sizes").

    The compile test stops once op specs are generated, so it checks that bug and
    nothing past it. The end-to-end test records what still fails: the gather
    returns wrong values (#4327).
    """

    def _compiles(self, tile_size):
        from torch._inductor.utils import fresh_cache

        x, idx = _lastdim_gather_inputs()
        compiled = torch.compile(
            functools.partial(lastdim_gather_tiled_fn, tile_size=tile_size),
            backend="inductor",
            fullgraph=True,
        )
        # frontend_only stops the compile after layout planning and op-spec
        # generation, where the bug failed; calling the result raises this.
        with fresh_cache(), config.patch(frontend_only=True):
            with pytest.raises(RuntimeError, match="TORCH_SPYRE_FRONTEND_ONLY=1"):
                compiled(x.to(DEVICE_NAME), idx.to(DEVICE_NAME))

    def test_compiles_tile_64(self):
        """Pins the splice trip counter when re-tiling the value table."""
        self._compiles(64)

    def _run_e2e(self, tile_size):
        x, idx = _lastdim_gather_inputs()
        compiled = torch.compile(
            functools.partial(lastdim_gather_tiled_fn, tile_size=tile_size),
            backend="inductor",
            fullgraph=True,
        )
        out = compiled(x.to(DEVICE_NAME), idx.to(DEVICE_NAME))
        # A gather only copies values, but they reach the host through dl16
        # (see dl16_round), whose relative step is about 2**-9: 1e-2 covers that.
        torch.testing.assert_close(
            out.cpu().float(),
            torch.gather(x, -1, idx).float(),
            atol=1e-2,
            rtol=1e-2,
        )

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "#4327: a compiled gather along the last dim returns wrong values, "
            "with or without for_each_tile"
        ),
    )
    def test_e2e_tile_64(self):
        self._run_e2e(64)


# --- Slice(dim, extent) as the for_each_tile#5763 remedy --------------------

SCALE_TRIPS, SCALE_WIDTH = 4, 256


def slice_scale_row_fn(x, scale, init):
    from torch_spyre._inductor.wsr import Slice, for_each_tile

    def fn(x, scale, init):
        def body(carry, tiles):
            x_tile, scale_row = tiles
            return (carry[0] + x_tile * scale_row,), None

        (acc,), _ = for_each_tile(
            body, (x, scale), dims=(0, Slice(0, extent=1)), tile_size=1, init=(init,)
        )
        return acc

    return fn(x, scale, init)


class TestForEachTileSliceScaleTableE2E(_DynamoResetTestCase):
    """Slice(dim, extent) compiled on device at the exact shape issue #5763 reports.

    #5763 ("for_each_tile with a short Gather index fails") gathers one row at a
    time from a [4, 256] fp16 scale table with a 4-long index -- the same
    sub-stick, one-element-per-trip advance ``TestForEachTileSubStickAdvanceE2E``
    above still refuses; Gather itself is unchanged by this PR. ``Slice(0,
    extent=1)`` is the issue's other accepted fix: a per-trip row that is really
    just "the next row" needs no index table at all.
    ``test_slice_extent_differs_from_tile_size`` in test_for_each_tile.py already
    covers this through ``_assert_lowers`` -- the post-grad graph's shape only,
    no device involved. This test compiles the issue's own [4, 256] shape through
    the real Spyre backend, so the fix is exercised where #5763 originally
    failed -- codegen -- and "downstream needs no change" is checked in CI, not
    just asserted in the PR description.
    """

    def test_slice_scale_table_compiles_at_issue_shape(self):
        x = cached_randn((SCALE_TRIPS, SCALE_WIDTH))
        scale = cached_randn((SCALE_TRIPS, SCALE_WIDTH), differentiation=1)
        init = torch.zeros(1, SCALE_WIDTH, dtype=torch.float16)

        ref = torch.zeros(1, SCALE_WIDTH)
        for i in range(SCALE_TRIPS):
            ref = ref + dl16_round(x[i : i + 1].float()) * dl16_round(
                scale[i : i + 1].float()
            )

        compiled = torch.compile(slice_scale_row_fn, backend="inductor", fullgraph=True)
        out = compiled(x.to(DEVICE_NAME), scale.to(DEVICE_NAME), init.to(DEVICE_NAME))

        torch.testing.assert_close(out.cpu().float(), ref, atol=1e-2, rtol=1e-2)


class TestForEachTileGraphShapesE2E(_DynamoResetTestCase):
    """for_each_tile bodies that exercise passes beyond plain tiling.

    Each case is a scenario beyond plain tiling: restickify inside a tile, a
    view feeding a tiled head dim, an outside consumer, expert-tiled matmul,
    carried reductions.  Every test asserts the loop really formed (a
    ``LoopSpec`` with the expected trip count in the generated source) and
    that numerics match CPU, so a silently-untiled compile cannot pass.
    """

    ATOL = 0.1
    RTOL = 0.1

    def _check(self, fn, inputs, ref, trips, atol=None, rtol=None, ops=()):
        import regex as re
        from torch._inductor.utils import run_and_get_code

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        out, code = run_and_get_code(compiled, *[t.to(DEVICE_NAME) for t in inputs])
        src = "\n".join(code)
        counts = [int(c) for c in re.findall(r"count=sympify\('(\d+)'\)", src)]
        self.assertIn("LoopSpec(", src)
        for op in ops:
            self.assertIn(f"op='{op}'", src, f"expected {op} in:\n{src}")
        expected = trips if isinstance(trips, list) else [trips]
        self.assertEqual(
            sorted(counts), sorted(expected), f"unexpected loop trip counts in:\n{src}"
        )
        torch.testing.assert_close(
            out.cpu().float(),
            ref.float(),
            atol=self.ATOL if atol is None else atol,
            rtol=self.RTOL if rtol is None else rtol,
        )

    def test_add_3d_tiled_outer_dim(self):
        a, b = shaped_randn(4, 256, 128), shaped_randn(4, 256, 128, seed=1)
        fn = lambda a, b: add_3d_tiled_fn(a, b, 0, 2)  # noqa: E731
        self._check(fn, (a, b), a.float() + b.float(), trips=2)

    def test_add_3d_tiled_middle_dim(self):
        a, b = shaped_randn(4, 256, 128), shaped_randn(4, 256, 128, seed=1)
        fn = lambda a, b: add_3d_tiled_fn(a, b, 1, 64)  # noqa: E731
        self._check(fn, (a, b), a.float() + b.float(), trips=4)

    def test_restickify_add_tiled(self):
        a, x = shaped_randn(256, 128), shaped_randn(128, 256, seed=1)
        self._check(restickify_add_fn, (a, x), a.float().t() + x.float(), trips=2)

    def test_restickify_transpose12_tiled(self):
        a, x = shaped_randn(8, 128, 64), shaped_randn(8, 64, 128, seed=1)
        ref = a.float().transpose(1, 2) + x.float()
        self._check(restickify_transpose12_fn, (a, x), ref, trips=2)

    def test_restickify_matmul_xt_y_tiled(self):
        x, y = shaped_randn(256, 128), shaped_randn(256, 128, seed=1)
        ref = x.float().t() @ y.float()
        self._check(restickify_matmul_xt_y_fn, (x, y), ref, trips=2, atol=0.5)

    def test_embedding_restickify_table_no_span_overflow(self):
        """Regression test for issue #6277.

        F.embedding(ids, table) inside a for_each_tile loop, with `table` a
        (49216, 4096) fp16 gather source (~403 MB) and only `ids` tiled. The
        indirect-access layout the embedding needs forces insert_restickify
        to build a full, untiled relayout copy of `table` inside the loop
        body -- a copy whose per-core span (403 MB) only clears the 256 MB
        hardware limit if the work-division planner is free to split its row
        dim across cores. Before the fix, place_copy_in_consumer_loops left the
        embedding consumer's own loop_tiled_dims on that copy's deep-copied
        LoopMember, which coarse_tile_local_dim_split_domains misread as
        "the copy's row dim is loop-tiled" and pinned its core split to 1,
        making every split attempt fail with "per-core tensor span 384.500
        MB ... exceeds hardware limit of 256.00 MB" -- reproduced by
        temporarily reverting the two-line fix in insert_restickify.py's
        `elif hasattr(op, "loop_member")` branch. The sibling non-looped case
        (same bug class, no loop involved) is covered by
        test_embedding_large_vocab_table_no_span_overflow in
        test_indirect_access_gather.py.

        atol/rtol are tighter than this class's matmul-oriented 0.1 default:
        embedding is a pure index copy with no arithmetic, so device output
        must match the CPU reference up to fp16 round-trip only, the same
        tolerance indirect_access_common.run_e2e uses by default for the
        gather-op family.

        Written against run_and_get_code directly rather than this class's
        shared ``_check`` helper: ``_check``'s ``ops=`` check looks for a
        literal ``op='ReStickifyOpHBM'`` in the generated SDSC source, which
        is how restickify shows up for the *other* tests in this class (a
        per-trip relayout handled by ``place_copy_in_consumer_loops``'s first
        branch). The copy this test exercises is the *loop-invariant*
        full-table case handled by that function's ``elif hasattr(op,
        "loop_member")`` branch -- the one the fix touches -- which SDSC
        lowers to a plain ``op='identity'`` whose ``debug_handle.ir_chain``
        names the restickify IR node (``'restickify_default'``) instead.
        """
        import regex as re
        from torch._inductor.utils import run_and_get_code

        table, ids = embedding_restickify_inputs()
        ref = F.embedding(ids.flatten().long(), table)

        compiled = torch.compile(
            embedding_restickify_table_fn, backend="inductor", fullgraph=True
        )
        out, code = run_and_get_code(
            compiled, table.to(DEVICE_NAME), ids.to(DEVICE_NAME)
        )
        src = "\n".join(code)

        self.assertIn("LoopSpec(", src)
        counts = [int(c) for c in re.findall(r"count=sympify\('(\d+)'\)", src)]
        self.assertEqual(
            counts,
            [EMBED_TOKENS // EMBED_TILE],
            f"unexpected loop trip counts in:\n{src}",
        )
        self.assertIn(
            "restickify_default",
            src,
            f"expected the gather table's restickify copy in:\n{src}",
        )

        torch.testing.assert_close(out.cpu().float(), ref.float(), atol=0.01, rtol=0.01)

    def test_restickify_add_nested_tiles(self):
        a, x = shaped_randn(256, 128), shaped_randn(128, 256, seed=1)
        ref = a.float().t() + x.float()
        self._check(nested_restickify_add_fn, (a, x), ref, trips=[2, 2])

    def test_matmul_x_yt_tiled_on_m(self):
        """x @ y.t() (the nn.Linear weight pattern): a weight restickify per trip."""
        x, y = shaped_randn(128, 256), shaped_randn(128, 256, seed=1)
        ref = x.float() @ y.float().t()
        self._check(
            matmul_x_yt_tile_m_fn, (x, y), ref, trips=2, atol=0.5, ops=(RESTICKIFY_OP,)
        )

    def test_matmul_x_yt_tiled_on_n(self):
        x, y = shaped_randn(128, 256), shaped_randn(128, 256, seed=1)
        ref = x.float() @ y.float().t()
        self._check(
            matmul_x_yt_tile_n_fn, (x, y), ref, trips=2, atol=0.5, ops=(RESTICKIFY_OP,)
        )

    def test_matmul_x_yt_nested_tiles(self):
        x, y = shaped_randn(128, 256), shaped_randn(128, 256, seed=1)
        ref = x.float() @ y.float().t()
        self._check(
            matmul_x_yt_nested_fn,
            (x, y),
            ref,
            trips=[2, 2],
            atol=0.5,
            ops=(RESTICKIFY_OP,),
        )

    def test_matmul_xt_y_tiled_on_n(self):
        x, y = shaped_randn(128, 256), shaped_randn(128, 256, seed=1)
        ref = x.float().t() @ y.float()
        self._check(
            matmul_xt_y_tile_n_fn, (x, y), ref, trips=2, atol=0.5, ops=(RESTICKIFY_OP,)
        )

    def test_matmul_xt_y_nested_tiles(self):
        x, y = shaped_randn(128, 256), shaped_randn(128, 256, seed=1)
        ref = x.float().t() @ y.float()
        self._check(
            matmul_xt_y_nested_fn,
            (x, y),
            ref,
            trips=[2, 2],
            atol=0.5,
            ops=(RESTICKIFY_OP,),
        )

    def test_loop_invariant_fill_write_does_not_advance(self):
        """A loop-invariant op's own write inside the loop never advances.

        ``torch.full`` lowers to a scalar-fill ComputedBuffer with no tiled
        loop variable, so its output is the same buffer on every trip and its
        TensorArg must carry no ``device_tile_advance_expr``; if it did, the
        compiler would advance the fill's address each trip.  The advancing
        references are the tiled add and the copy-out of its tile; the fill's
        own write is fixed.
        """
        import regex as re
        from torch._inductor.utils import run_and_get_code

        x = shaped_randn(256, 64)
        compiled = torch.compile(
            lambda x: fill_add_tiled_fn(x, 64), backend="inductor", fullgraph=True
        )
        out, code = run_and_get_code(compiled, x.to(DEVICE_NAME))
        src = "\n".join(code)

        advances = {
            m.group(1): m.group(2).count("device_tile_advance_expr=")
            for m in re.finditer(
                r"ir_chain=\('(\w+)'[^)]*\).*?args=\[(.*?)\n\s*\]\n", src, re.DOTALL
            )
        }
        self.assertIn("full", advances, f"no OpSpec for the fill in:\n{src}")
        self.assertEqual(advances["full"], 0, "the fill's own write must not advance")
        self.assertEqual(
            sum(advances.values()),
            2,
            "expected exactly the tiled add and the copy-out to advance; if this "
            f"changes, another reference's fixed/advancing status changed: {advances}",
        )
        torch.testing.assert_close(
            out.cpu().float(), x.float() + 0.5, atol=self.ATOL, rtol=self.RTOL
        )

    def test_outside_consumer_after_loop(self):
        a, b, c = (shaped_randn(256, 128, seed=s) for s in range(3))
        ref = (a.float() + b.float()) * 2.0 + c.float()
        self._check(outside_consumer_fn, (a, b, c), ref, trips=4)

    def test_view_transpose_head_tiled(self):
        heads, head_dim = 4, 64
        x = shaped_randn(1, 128, heads * head_dim)
        y = shaped_randn(1, heads, 128, head_dim, seed=1)
        fn = lambda x, y: view_transpose_head_tiled_fn(x, y, heads, head_dim)  # noqa: E731
        ref = view_transpose_head_tiled_reference(x.float(), y.float(), heads, head_dim)
        self._check(fn, (x, y), ref, trips=2)

    def test_unsqueeze_broadcast_tiled_leading_dim(self):
        a, b = shaped_randn(256, 128), shaped_randn(4, 256, 128, seed=1)
        fn = lambda a, b: unsqueeze_broadcast_tiled_fn(a, b, True)  # noqa: E731
        ref = unsqueeze_broadcast_reference(a.float(), b.float())
        self._check(fn, (a, b), ref, trips=2)

    def test_unsqueeze_broadcast_tiled_shared_dim(self):
        a, b = shaped_randn(256, 128), shaped_randn(4, 256, 128, seed=1)
        fn = lambda a, b: unsqueeze_broadcast_tiled_fn(a, b, False)  # noqa: E731
        ref = unsqueeze_broadcast_reference(a.float(), b.float())
        self._check(fn, (a, b), ref, trips=4)

    def test_moe_matmul_tiled_over_experts(self):
        experts, tokens, hidden, ffn = 4, 64, 128, 64
        x = shaped_randn(1, tokens, hidden)
        w = shaped_randn(experts, hidden, ffn, seed=1) * 0.1
        self._check(
            moe_tile_experts_fn, (x, w), x.float() @ w.float(), trips=4, atol=0.5
        )

    def test_moe_matmul_tiled_over_128_experts(self):
        """128 trips: the last experts' slabs sit far from the first's.

        Scaled identities make every expert's output distinct and exact in
        fp16 (scales 1..128), so an all-zero result, a stale slab, or every
        trip reading expert 0 cannot pass.
        """
        experts, tokens, hidden, ffn = 128, 64, 64, 64
        x = torch.eye(tokens, hidden, dtype=torch.float16).unsqueeze(0)
        w = torch.stack(
            [
                torch.eye(hidden, ffn, dtype=torch.float16) * scale
                for scale in range(1, experts + 1)
            ]
        )
        ref = x.float() @ w.float()
        self._check(moe_tile_experts_fn, (x, w), ref, trips=experts, atol=0, rtol=0)

    def test_moe_matmul_distinguishes_experts_exactly(self):
        """Each trip reads its own weight slab, not expert zero or stale HBM."""
        experts, tokens, hidden, ffn = 3, 64, 64, 64
        x = torch.eye(tokens, hidden, dtype=torch.float16).unsqueeze(0)
        w = torch.stack(
            [
                torch.eye(hidden, ffn, dtype=torch.float16) * scale
                for scale in range(1, experts + 1)
            ]
        )
        ref = x.float() @ w.float()
        self._check(moe_tile_experts_fn, (x, w), ref, trips=experts, atol=0, rtol=0)

    def test_moe_matmul_reads_expert_weights_directly(self):
        """The activation stays fixed while weights advance without staging."""
        import ast

        import regex as re
        from torch._inductor.utils import run_and_get_code

        experts, tokens, hidden, ffn = 3, 64, 64, 64
        x = shaped_randn(1, tokens, hidden).to(DEVICE_NAME)
        w = shaped_randn(experts, hidden, ffn, seed=1).to(DEVICE_NAME)

        compiled = torch.compile(
            moe_tile_experts_fn, backend="inductor", fullgraph=True
        )
        _, code = run_and_get_code(compiled, x, w)
        src = "\n".join(code)

        tensor_args = []
        for node in ast.walk(ast.parse(src)):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "TensorArg"
            ):
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords}
            size_node = keywords.get("device_size")
            if not isinstance(size_node, ast.List):
                continue
            size = [ast.literal_eval(elt) for elt in size_node.elts]
            advance_node = keywords.get("device_tile_advance_expr")
            advance = (
                ast.literal_eval(advance_node.args[0])
                if isinstance(advance_node, ast.Call) and advance_node.args
                else None
            )
            tensor_args.append((ast.literal_eval(keywords["is_input"]), size, advance))

        # Only the expert weights advance; every other input read is fixed.
        #
        # A TensorArg's device_size is the compiler's device layout for that
        # read, and its axis order and padding depend on the shapes (the
        # weights come out as [1, 64, 3, 64] here but [64, 2, 3, 64] for
        # ffn=128), so identify the weight read by its element count, which
        # no layout change affects, rather than by a layout-specific shape.
        weight_elements = experts * hidden * ffn
        is_weight = lambda size: math.prod(size) == weight_elements  # noqa: E731
        weight_reads = [
            advance
            for is_input, size, advance in tensor_args
            if is_input and is_weight(size)
        ]
        self.assertEqual(len(weight_reads), 1)
        self.assertIsInstance(weight_reads[0], str)
        other_advances = [
            advance
            for is_input, size, advance in tensor_args
            if is_input and not is_weight(size)
        ]
        self.assertTrue(other_advances, "expected a fixed activation read")
        self.assertEqual(other_advances, [None] * len(other_advances))
        # The advance is written in the loop's own induction variable (u<n>), which
        # is an integer, so floor(64*u0) simplifies to 64*u0.
        weight_step = re.fullmatch(r"(\d+)\*u\d+", weight_reads[0])
        self.assertIsNotNone(weight_step)
        # TensorArg addresses are in df16 sticks.  64 sticks * 64 elements
        # per stick is one H*F = 4096-element expert slab.
        self.assertEqual(int(weight_step.group(1)) * 64, hidden * ffn)
        self.assertNotIn("read_copy", src)

    def test_split_k_over_head_groups(self):
        """Split the o_proj contraction over groups of heads.

        ``x`` is the decode attention output ``[B, H, 1, D]``; each trip reads
        ``Ht`` heads, so the contraction variable covers one tile (``Ht * D`` of
        ``H * D``) of a head dim that is factorized on the host
        (``[0, floor(d1/D), 0, Mod(d1, D)]``).  The tile position enters through
        the loop index, not the host coordinates.  The weight tile is likewise a
        ``[N, Ht, D]`` view reshaped to ``[N, Ht * D]``.
        """
        import torch.nn.functional as F

        from torch_spyre._inductor.wsr.for_each_tile import for_each_tile

        B, H, D, Ht = 1, 32, 128, 8
        hidden = H * D
        a = shaped_randn(B, H, 1, D)
        w = shaped_randn(hidden, hidden, seed=1) * 0.05

        def fn(a, w):
            w3 = w.view(hidden, H, D)

            def body(acc, ops):
                a_t, w_t = ops
                x = a_t.transpose(1, 2).reshape(B, 1, Ht * D)
                return acc + F.linear(x, w_t.reshape(hidden, Ht * D)), None

            init = torch.zeros(B, 1, hidden, dtype=a.dtype, device=a.device)
            return for_each_tile(body, (a, w3), dims=(1, 1), tile_size=Ht, init=init)[0]

        ref = F.linear(a.transpose(1, 2).reshape(B, 1, hidden).float(), w.float())
        self._check(fn, (a, w), ref, trips=H // Ht)

    def test_carried_sum_over_tiled_dim(self):
        v = shaped_randn(4, 64, 64)
        fn = lambda v: carried_reduction_fn(v, lambda acc, s: acc + s.sum(0), 0.0)  # noqa: E731
        self._check(fn, (v,), v.float().sum(0), trips=4, atol=0.2)

    def test_carried_max_over_tiled_dim(self):
        v = shaped_randn(4, 64, 64)
        fn = lambda v: carried_reduction_fn(  # noqa: E731
            v, lambda acc, s: torch.maximum(acc, s.amax(0)), -65504.0
        )
        self._check(fn, (v,), v.float().amax(0), trips=4)

    def test_carried_min_over_tiled_dim(self):
        v = shaped_randn(4, 64, 64)
        fn = lambda v: carried_reduction_fn(  # noqa: E731
            v, lambda acc, s: torch.minimum(acc, s.amin(0)), 65504.0
        )
        self._check(fn, (v,), v.float().amin(0), trips=4)


class TestForEachTileCarriedSumE2E(_DynamoResetTestCase):
    """A terminal sum over E carried through a ``for_each_tile`` loop.

    The accumulator should stay in LX across the whole loop, with each core
    owning the output rows named by ``work_div``, and be written to HBM once
    after the loop.  The init value is built next to the loop and carries no
    ``work_div`` of its own: the solver has to give it the update's split,
    otherwise the pinned update and the unpinned init cannot share an LX
    buffer and the accumulator silently lands in HBM.  That is why the
    ``work_div`` values here include ones other than the default 32-way split.
    """

    CONFIG = {"sencores": 32, "lx_planning": True}

    def _named(self, values):
        """Device copy of ``values`` named ``["E", "T", "H"]`` for the hint."""
        _pnd.reset()
        for name, size in zip(("E", "T", "H"), values.shape):
            _pnd.declare_tensor_dim(name, size)
        return _pnd.name_tensor_dims(values.to(DEVICE_NAME), ["E", "T", "H"])

    def _compile(self, fn, *inputs, extra_config=None):
        from torch._inductor.utils import run_and_get_code

        torch._inductor.codecache.FxGraphCache.clear()
        compiled = torch.compile(
            fn, dynamic=False, fullgraph=True, options={"epilogue_fusion": False}
        )
        with config.patch({**self.CONFIG, **(extra_config or {})}):
            out, code = run_and_get_code(compiled, *inputs)
        return out.cpu(), "\n".join(code)

    def _assert_lx_resident_carry(self, source):
        """The accumulate runs entirely in LX and one copy writes HBM after it."""
        ops = opspec_summaries(source)
        self.assertIn(
            ["lx", "lx", "lx"],
            [o["allocations"] for o in ops if o["op"] == "add"],
            f"expected an LX-resident accumulate in:\n{source}",
        )
        self.assertIn(
            ["lx", "hbm"],
            [o["allocations"] for o in ops if o["op"] == "identity"],
            f"expected one lx->hbm copy of the finished sum in:\n{source}",
        )

    @staticmethod
    def _linspace_values(experts, lo=-4.0, hi=4.0):
        base = torch.linspace(lo, hi, experts * 64 * 64, dtype=torch.float32)
        return base.reshape(experts, 64, 64).to(torch.float16)

    def test_carried_sum_accumulates_in_lx(self):
        values = self._linspace_values(2)
        out, src = self._compile(
            lambda v: carried_expert_sum_fn(v, 32), self._named(values)
        )

        self.assertEqual(src.count("LoopSpec("), 1)
        self.assertIn("count=sympify('2')", src)
        self._assert_lx_resident_carry(src)
        torch.testing.assert_close(
            out.float(), values.float().sum(0), atol=0.05, rtol=0.05
        )

    def test_carried_sum_row_split_follows_work_div(self):
        """Every stage takes the requested split and the carry stays in LX."""
        values = self._linspace_values(2)
        for split in (8, 16, 32):
            with self.subTest(work_div=split):
                out, src = self._compile(
                    lambda v: carried_expert_sum_fn(v, split), self._named(values)
                )
                self._assert_lx_resident_carry(src)
                row_splits = {o["splits"][0] for o in opspec_summaries(src)}
                self.assertEqual(row_splits, {split}, src)
                torch.testing.assert_close(
                    out.float(), values.float().sum(0), atol=0.05, rtol=0.05
                )

    def test_carried_sum_e128_matches_ordinary_and_cpu(self):
        """128 trips: the carried sum agrees with the untiled device sum."""
        values = self._linspace_values(128, lo=-3.0, hi=4.0)
        named = self._named(values)
        ordinary, _ = self._compile(lambda v: v.sum(dim=0), named)
        carried, src = self._compile(lambda v: carried_expert_sum_fn(v, 32), named)

        self.assertIn("count=sympify('128')", src)
        self._assert_lx_resident_carry(src)
        torch.testing.assert_close(carried, ordinary, atol=1.0, rtol=0.05)
        torch.testing.assert_close(
            carried.float(), values.float().sum(0), atol=1.0, rtol=0.05
        )

    def test_carried_sum_spills_to_hbm_correctly(self):
        """With no LX to spare the accumulator stays in HBM and is still right."""
        torch.manual_seed(0)
        values = torch.randn(2, 64, 64, dtype=torch.float16) * 0.1
        out, src = self._compile(
            lambda v: carried_expert_sum_fn(v, 32),
            self._named(values),
            extra_config={"dxp_lx_frac_avail": 1.0},
        )

        self.assertNotIn("'lx'", src)
        torch.testing.assert_close(
            out.float(), values.float().sum(0), atol=0.05, rtol=0.05
        )

    def test_carried_sum_allows_outside_pointwise_consumer(self):
        """An op after the loop reads the finished sum."""
        torch.manual_seed(0)
        values = torch.randn(4, 64, 64, dtype=torch.float16) * 0.1
        out, src = self._compile(
            lambda v: carried_expert_sum_fn(v, 32) + 1, self._named(values)
        )

        self.assertEqual(src.count("LoopSpec("), 1)
        self.assertIn(
            ["lx", "lx", "lx"],
            [o["allocations"] for o in opspec_summaries(src) if o["op"] == "add"],
        )
        torch.testing.assert_close(
            out.float(), values.float().sum(0) + 1, atol=0.05, rtol=0.05
        )

    @expects_raise
    def test_carried_sum_rejects_a_split_that_does_not_divide_the_rows(self):
        """A ``work_div`` that does not divide the output rows is an error.

        The hint-driven carried reduction raised here; the ``for_each_tile``
        carry must not quietly pick another split, which would leave the
        accumulator's init and update on different row splits.
        """
        from torch._inductor.exc import InductorError

        values = self._linspace_values(2)
        for split in (3, 7):
            with self.subTest(work_div=split):
                with self.assertRaisesRegex(
                    InductorError, "work_division_hint:.*dim d0 size=64"
                ):
                    self._compile(
                        lambda v: carried_expert_sum_fn(v, split), self._named(values)
                    )


class _RecordCarries(CustomPreSchedulingPasses):
    """Pre-scheduling pipeline that records the loop carries twice: right after
    the first ``deadcode_elimination`` (the pure window, before
    ``apply_loop_carries``) and at the end."""

    window: list = []
    final: dict = {}

    def __init__(self):
        super().__init__()
        cls = type(self)
        out = []
        for p in self.passes:
            out.append(p)
            if p is ts_passes.deadcode_elimination and not any(
                getattr(q, "__name__", "") == "record_window" for q in out
            ):

                def record_window(graph):
                    cls.window = [
                        (
                            op.get_name(),
                            getattr(op, "_loop_carry_record", None),
                            type(op.layout).__name__,
                        )
                        for op in all_ops(graph.operations)
                    ]

                out.append(record_window)
        self.passes = out

    def __call__(self, graph) -> None:
        super().__call__(graph)
        cls = type(self)
        cls.final = {}
        # After the pipeline the loops are LoopNodes in graph.operations
        # (_hand_off_loop_nodes); the carries live on their leaf ops.
        for op in all_ops(graph.operations):
            record = getattr(op, "_loop_carry_record", None)
            if record is not None and record.update_name == op.get_name():
                storage = graph.get_buffer(record.storage_name)
                cls.final[record.update_name] = (
                    record.storage_name,
                    type(op.layout).__name__,
                    dict(getattr(storage.get_layout(), "allocation", {}) or {}),
                )


class TestForEachTileCarriesInPlaceE2E(_DynamoResetTestCase):
    """Each carry is declared at the splice and put in place by
    ``apply_loop_carries``.

    Numerics alone cannot show that a carry's back edge exists: on online
    softmax a body whose updates were never put in place still compiles, and
    with LX offsets masked its kernel is identical. The back edge is in the
    kernel only as the update writing the address its storage was given, so
    these tests check that address too.
    """

    def _compile(self, fn, *args):
        from torch._inductor.utils import run_and_get_code

        _RecordCarries.window = []
        _RecordCarries.final = {}
        with (
            patch.object(ts_passes, "CustomPreSchedulingPasses", _RecordCarries),
            torch._inductor.config.patch(force_disable_caches=True),
            config.patch(lx_planning=True),
        ):
            compiled = torch.compile(fn, backend="inductor", fullgraph=True)
            out, code = run_and_get_code(compiled, *args)
        return out, "\n".join(code)

    @staticmethod
    def _output_allocations(source):
        """buffer name -> the output allocation of the OpSpec that writes it."""
        import regex as re

        out = {}
        for chunk in source.split("OpSpec(\n")[1:]:
            chain = re.search(r"ir_chain=\(([^)]*)\)", chunk)
            allocs = re.findall(
                r"is_input=False.*?allocation=\{'(\w+)': (\d+)\}", chunk, re.DOTALL
            )
            if chain and allocs:
                names = re.findall(r"'([^']+)'", chain.group(1))
                out.setdefault(names[-1], {allocs[-1][0]: int(allocs[-1][1])})
        return out

    def _assert_carries_in_place(self, source, expected):
        final = _RecordCarries.final
        self.assertEqual(len(final), expected, final)
        written = self._output_allocations(source)
        for update, (storage, layout, allocation) in final.items():
            self.assertEqual(layout, "MutationLayoutSHOULDREMOVE", update)
            self.assertIn("lx", allocation, f"carry {storage} is not in LX")
            self.assertEqual(
                written.get(update),
                allocation,
                f"update {update} does not write its storage {storage}'s address",
            )

    def test_online_softmax_carries_share_their_storage_address(self):
        Q = cached_xavier((LQ, D))
        K = cached_xavier((LK, D), differentiation=1)
        V = cached_xavier((LK, D), differentiation=2)
        ref = online_softmax_reference(
            dl16_round(Q.float()), dl16_round(K.float()), dl16_round(V.float())
        )

        out, src = self._compile(
            online_softmax_fn, Q.to(DEVICE_NAME), K.to(DEVICE_NAME), V.to(DEVICE_NAME)
        )

        torch.testing.assert_close(out.cpu().float(), ref, atol=1e-2, rtol=1e-2)
        # m, denom, acc: all three stay in LX and are updated in place.
        self._assert_carries_in_place(src, 3)

    def test_carries_are_pure_until_applied(self):
        """After the splice and dead-code elimination, each carry is declared
        and its update still writes its own buffer."""
        Q = cached_xavier((LQ, D))
        K = cached_xavier((LK, D), differentiation=1)
        V = cached_xavier((LK, D), differentiation=2)

        self._compile(
            online_softmax_fn, Q.to(DEVICE_NAME), K.to(DEVICE_NAME), V.to(DEVICE_NAME)
        )

        updates = {
            name: layout
            for name, record, layout in _RecordCarries.window
            if record is not None and record.update_name == name
        }
        self.assertEqual(len(updates), 3, _RecordCarries.window)
        self.assertNotIn("MutationLayoutSHOULDREMOVE", updates.values())
        self.assertEqual(set(updates), set(_RecordCarries.final))

    def test_carry_nobody_reads_after_the_loop(self):
        """``c`` is returned by no one; only ``acc`` reads it, inside the loop.
        Its update must survive dead-code elimination and stay in place."""

        def fn(x):
            def body(carry, ops):
                c, acc = carry
                (tile,) = ops
                return (c + tile, acc + c), None

            zeros = torch.zeros(64, 64, device=x.device, dtype=x.dtype)
            (_, acc), _ = for_each_tile(
                body, (x,), dims=(0,), tile_size=64, init=(zeros, zeros.clone())
            )
            return acc

        # Integers 0..3: every partial sum is an integer of at most 18, exact
        # in fp16, so a stale or missing carry shows up as a mismatch.
        x = torch.randint(0, 4, (256, 64), generator=torch.Generator().manual_seed(0))
        x = x.half()
        c = torch.zeros(64, 64)
        ref = torch.zeros(64, 64)
        for tile in x.float().reshape(4, 64, 64):
            ref = ref + c
            c = c + tile

        out, src = self._compile(fn, x.to(DEVICE_NAME))

        torch.testing.assert_close(out.cpu().float(), ref, atol=0, rtol=0)
        self._assert_carries_in_place(src, 2)

    def test_chained_loop_result_that_is_also_returned_is_not_overwritten(self):
        """Loop 2 takes loop 1's result as its init, and both are returned.

        Loop 1's body ignores its old value, so its update is the result. While
        that update is still pure, the result is the update's own buffer, so
        loop 2 may write it in place only if nothing else holds it. Judged on
        the storage alone, loop 2 overwrote ``a`` with its own final value.
        """

        def fn(x):
            def first(carry, ops):
                (tile,) = ops
                return (tile * 2,), None

            def second(carry, ops):
                (acc,) = carry
                (tile,) = ops
                return (acc + tile,), None

            zeros = torch.zeros(64, 64, device=x.device, dtype=x.dtype)
            (a,), _ = for_each_tile(first, (x,), dims=(0,), tile_size=64, init=(zeros,))
            (b,), _ = for_each_tile(second, (x,), dims=(0,), tile_size=64, init=(a,))
            return a, b

        # Small integers keep every value exact in fp16.
        x = torch.randint(0, 4, (128, 64), generator=torch.Generator().manual_seed(0))
        x = x.half()
        t0, t1 = x.float()[:64], x.float()[64:]
        ref_a = t1 * 2  # the last trip's value
        ref_b = ref_a + t0 + t1  # loop 2 starts from a

        a, b = self._compile(fn, x.to(DEVICE_NAME))[0]

        torch.testing.assert_close(a.cpu().float(), ref_a, atol=0, rtol=0)
        torch.testing.assert_close(b.cpu().float(), ref_b, atol=0, rtol=0)


def _length_tiled_double_fn(x: torch.Tensor) -> torch.Tensor:
    """for_each_tile over a varying length, so the trip count is symbolic."""
    from torch_spyre._inductor.wsr import for_each_tile

    rows = x.shape[0]
    torch._check(rows >= 64)
    torch._check(rows <= 512)
    torch._check(rows % 32 == 0)

    def body(_, ops):
        (tile,) = ops
        return None, tile * 2

    _, out = for_each_tile(body, (x,), dims=(0,), tile_size=32, out_dim=0)
    return out


class TestASymbolicTripCountRunsAtEverySize(_DynamoResetTestCase):
    """One compiled graph serves a declared range, at a second tile size.

    A second body op (a plain scale) and a second granularity (32 rows) beside
    ``tests/inductor/test_symbolic_loop_e2e.py``'s gelu at 64. The tensor is
    declared with ``.to(DEVICE_NAME, dynamic=...)`` (#5179), so its buffer is
    reserved at the maximum and the kernel's geometry is built there, and the
    launch binds the logical size into the loop's dimension slot. 96 rows is
    three trips of 32 and not a multiple of 64, so the granularity in use is
    the declared one and not the other test's.
    """

    SPEC = {"min": 64, "max": 512, "granularity": 32}

    def test_one_graph_right_at_every_size(self):
        from torch._dynamo.utils import counters

        counters.clear()
        torch.manual_seed(0)  # a rare tolerance miss must be reproducible
        x = torch.randn(512, 64, dtype=torch.float16)
        y = x.to(DEVICE_NAME, dynamic={0: self.SPEC})
        compiled = torch.compile(_length_tiled_double_fn, fullgraph=True)

        for rows in (128, 64, 512, 96, 256):
            y.resize_((rows, 64))
            out = compiled(y).cpu().float()
            # Not exact: the device rounds fp16 arithmetic its own way, and a
            # plain eager ``y * 2`` on a Spyre tensor is already one fp16 ulp off
            # the host on about half the elements (measured 6 Nov 2026). One
            # ulp of a value below 4 is under 4e-3, so 1e-2 is a real check of
            # the rows and not of the rounding.
            torch.testing.assert_close(
                out, x[:rows].float() * 2, atol=1e-2, rtol=1e-2, msg=f"at {rows} rows"
            )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_softmax_row_tiled_dynamic_sizes(self):
        """Row-tiled softmax with a reduction body spanning two sticks per row."""
        from torch._dynamo.utils import counters

        counters.clear()
        torch.manual_seed(0)
        x = torch.randn(512, 128, dtype=torch.float16)
        y = x.to(DEVICE_NAME, dynamic={0: self.SPEC})
        compiled = torch.compile(
            lambda tensor: softmax_row_tiled_fn(tensor, tile_size=32),
            fullgraph=True,
        )

        for rows in (128, 64, 512, 96, 256):
            y.resize_((rows, 128))
            out = compiled(y).cpu().float()
            ref = torch.softmax(x[:rows].float(), dim=-1)
            # Match the fp16 static suite tolerance bounds (atol=2e-2, rtol=2e-2).
            torch.testing.assert_close(
                out, ref, atol=2e-2, rtol=2e-2, msg=f"at {rows} rows"
            )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)


def _length_tiled_sum_and_mean_fn(x: torch.Tensor):
    """Sum over a varying length, then divide by the length after the loop."""
    from torch_spyre._inductor.wsr import for_each_tile

    rows = x.shape[0]
    torch._check(rows >= 128)
    torch._check(rows <= 512)
    torch._check(rows % 64 == 0)

    def body(acc, tiles):
        (tile,) = tiles
        return acc + tile.sum(dim=0, keepdim=True), None

    acc, _ = for_each_tile(
        body, (x,), dims=(0,), tile_size=64, init=x.new_zeros((1, x.shape[1]))
    )
    return acc, acc / rows


class TestDivideByADeclaredLength(_DynamoResetTestCase):
    """A declared size read as a value (``acc / rows``) is refused at compile."""

    SPEC = {"min": 128, "max": 512, "granularity": 64}

    @expects_raise
    def test_size_used_as_a_value_is_refused(self):
        # TODO: when a declared size can be read as a value, this becomes a
        # positive test: one graph, and ``mean == acc / rows`` at every size.
        from torch._inductor.exc import InductorError

        x = torch.randn(512, 64, dtype=torch.float16)
        y = x.to(DEVICE_NAME, dynamic={0: self.SPEC})
        y.resize_((256, 64))
        compiled = torch.compile(_length_tiled_sum_and_mean_fn, fullgraph=True)
        with self.assertRaisesRegex(
            InductorError, "declared dynamic size used as a value"
        ):
            compiled(y)


# #6496: shapes for a loop whose first reduction is over rows of Q and whose
# body also has ops of other sizes (the K page), with Q built before the loop.
FS_E, FS_KV, FS_QG, FS_D, FS_N, FS_PAGES = 4, 2, 4, 128, 128, 2


def rows_max_scores_fn(query, rows, k_pages):
    """Running max of normalized-Q @ K_page^T scores over the K pages.

    Q comes from an index_select before the loop, a [4, 8, 128] pointwise
    node with as many elements as the loop's first reduction (32 rows x 128).
    """
    q = query.index_select(0, rows).reshape(FS_E, FS_KV, FS_QG, FS_D)

    def body(carry, tiles):
        k_page, q = tiles
        qn = q / q.abs().amax(-1, keepdim=True)
        k = k_page[0] * 0.5
        sc = qn @ k.transpose(-2, -1)
        return torch.maximum(carry, sc.amax(-1, keepdim=True)), None

    init = torch.full(
        (FS_E, FS_KV, FS_QG, 1),
        float("-inf"),
        dtype=torch.float16,
        device=query.device,
    )
    return for_each_tile(body, (k_pages, q), dims=(0, None), tile_size=1, init=init)[0]


def rows_max_scores_reference(query, rows, k_pages):
    q = query.float().index_select(0, rows.long()).reshape(FS_E, FS_KV, FS_QG, FS_D)
    qn = q / q.abs().amax(-1, keepdim=True)
    sc = qn.unsqueeze(0) @ (k_pages.float() * 0.5).transpose(-2, -1)
    return sc.amax(-1, keepdim=True).amax(0)


def fp8_folded_rows_max_fn(q, k_pages):
    """The prefill body of #6496: Q rows folded and FP8-quantized in the loop."""
    rows = 4

    def body(carry, tiles):
        k_page, q = tiles
        folded = q.reshape(FS_KV, FS_QG * rows, FS_D)
        scale = torch.ops.spyre.quantscalepertokenfp8(folded, 1.0)
        q8 = torch.ops.spyre.quantize_fp8_with_scale(folded, scale)
        k8 = torch.ops.spyre.qfp8wt(k_page[0].transpose(-2, -1).contiguous())
        sc = torch.ops.spyre.scaled_bmm(q8, k8, out_dtype=torch.float16) * scale
        sc = sc.reshape(FS_KV, FS_QG, rows, FS_N)
        return torch.maximum(carry, sc.amax(-1, keepdim=True)), None

    init = torch.full(
        (FS_KV, FS_QG, rows, 1), float("-inf"), dtype=torch.float16, device=q.device
    )
    return for_each_tile(body, (k_pages, q), dims=(0, None), tile_size=1, init=init)[0]


class TestForEachTileFusionScoringE2E(_DynamoResetTestCase):
    """A loop next to a node outside it that has the loop's first-reduction size.

    The loop's scheduler node holds ops of several sizes and takes its group
    from its first reduction. Inductor's fusion scoring
    (``_try_reindex_pointwise_for_reduction``) runs before Spyre declines the
    fusion and used to assert on such a loop ("expected pointwise sizes to
    match pointwise_numel * red_numel", #6496). Spyre turns the reindex off.
    """

    def test_reduction_over_rows_of_a_tensor_built_before_the_loop(self):
        torch.manual_seed(0)
        query = torch.randn(2, FS_KV * FS_QG, FS_D, dtype=torch.float16)
        rows = torch.arange(2, dtype=torch.int32).repeat(2)
        k_pages = torch.randn(FS_PAGES, FS_E, FS_KV, FS_N, FS_D, dtype=torch.float16)

        compiled = torch.compile(rows_max_scores_fn, dynamic=False, fullgraph=True)
        out = compiled(*(t.to(DEVICE_NAME) for t in (query, rows, k_pages)))

        torch.testing.assert_close(
            out.cpu().float(),
            rows_max_scores_reference(query, rows, k_pages),
            atol=0.05,
            rtol=0.05,
        )

    def test_fp8_quantize_of_rows_folded_in_the_loop(self):
        """Compiles and runs; numerics of the FP8 block are covered elsewhere."""
        torch.manual_seed(0)
        q = torch.randn(FS_KV, FS_QG, 4, FS_D, dtype=torch.float16)
        k_pages = (
            (torch.randn(FS_PAGES, FS_KV, FS_N, FS_D) * 100)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
            .to(torch.float16)
        )

        compiled = torch.compile(fp8_folded_rows_max_fn, dynamic=False, fullgraph=True)
        out = compiled(q.to(DEVICE_NAME), k_pages.to(DEVICE_NAME)).cpu()

        self.assertEqual(tuple(out.shape), (FS_KV, FS_QG, 4, 1))
        self.assertTrue(torch.isfinite(out).all())


class TestForEachTileCallerOwnedOutputE2E(_DynamoResetTestCase):
    """for_each_tile(out=...) on device: each step writes its tile into the caller's tensor.

    ``TestCallerOwnedOutput`` in test_for_each_tile.py checks the post-grad graph on
    CPU. These compile through the Spyre backend, where the destination reaches the
    loop as a MUTATED ADDITIONAL INPUT of the ``while_loop``, written by an
    ``index_put`` in the body, which ``splice_while_loop`` rebinds to the caller's
    buffer. Each test checks the caller's tensor after the call.
    """

    TRIPS, ROWS = 4, 32

    def _run(self, fn, *args):
        from torch_spyre.ops.fallbacks import FallbackWarning

        with (
            torch.inference_mode(),
            warnings.catch_warnings(),
            config.patch(backend_loop_unroll=False),
        ):
            warnings.simplefilter("error", FallbackWarning)
            return torch.compile(fn, fullgraph=True, dynamic=False)(*args)

    @staticmethod
    def _scatter_rows_fn(read_after=False):
        """Trip ``i`` writes ``values[i] + 1`` into ``pool[index[i]]``."""

        def fn(values, index, pool):
            def body(_, tiles):
                (v,) = tiles
                return None, v[0] + 1

            for_each_tile(
                body,
                (values,),
                dims=0,
                tile_size=1,
                out_dim=Gather(0, index),
                out=pool,
            )
            return pool * 2 if read_after else None

        return fn

    def _scatter_rows_inputs(self, width):
        """Values, the index table on device, the initial pool and the expected pool.

        The index table is ``[trips, rows]`` int32 with each trip's row starting at a
        stick boundary (the layout #5157's scatter carry requires). All rows are
        distinct, and the pool rows nothing writes must keep their initial value.
        """
        from torch_spyre._C import SpyreTensorLayout, get_device_dtype

        trips, rows = self.TRIPS, self.ROWS
        generator = torch.Generator().manual_seed(931)
        values = (
            torch.randn(trips, rows, width, generator=generator, dtype=torch.float16)
            * 0.125
        )
        index = torch.randperm(6 * rows, generator=generator)[: trips * rows]
        index = index.reshape(trips, rows).contiguous()
        initial = torch.full((6 * rows, width), 3.0, dtype=torch.float16)
        expected = initial.float()
        expected[index.reshape(-1)] = values.reshape(-1, width).float() + 1
        index_layout = SpyreTensorLayout(
            device_size=[trips, rows // 32, 32],
            stride_map=[rows, 32, 1],
            device_dtype=get_device_dtype(torch.int32),
            valid_elements={(0,): trips, (1, 2): rows},
        )
        index = index.to(torch.int32).to(DEVICE_NAME, device_layout=index_layout)
        return values.to(DEVICE_NAME), index, initial, expected

    @expects_raise
    def test_eager_out_of_range_index_is_rejected(self):
        """An eager call checks the index on the host, which a Spyre kernel does not."""
        values = torch.zeros(2, self.ROWS, 64, dtype=torch.float16).to(DEVICE_NAME)
        index = torch.arange(2 * self.ROWS, dtype=torch.int32).reshape(2, self.ROWS)
        index[1, -1] = 2 * self.ROWS
        dest = torch.zeros(2 * self.ROWS, 64, dtype=torch.float16).to(DEVICE_NAME)

        def body(_, tiles):
            (v,) = tiles
            return None, v[0] + 1

        with (
            torch.inference_mode(),
            self.assertRaisesRegex(IndexError, "names row 64, outside the 64 rows"),
        ):
            for_each_tile(
                body,
                (values,),
                dims=0,
                tile_size=1,
                out_dim=Gather(0, index.to(DEVICE_NAME)),
                out=dest,
            )

    @staticmethod
    def _split_fn(out_dim, read_after=False):
        """Tile ``i`` of ``x @ y`` along ``out_dim`` is written into ``dest``."""

        def fn(x, y, dest):
            def body(_, ops):
                a, b = ops
                return None, a @ b

            dims = (0, None) if out_dim == 0 else (None, 1)
            for_each_tile(
                body, (x, y), dims=dims, tile_size=64, out_dim=out_dim, out=dest
            )
            return dest * 2 if read_after else None

        return fn

    @staticmethod
    def _split_operands():
        x = cached_xavier((128, 256))
        y = cached_xavier((256, 128), differentiation=1)
        ref = dl16_round(x.float()) @ dl16_round(y.float())
        return x.to(DEVICE_NAME), y.to(DEVICE_NAME), ref

    def _run_recording(self, fn, *args):
        """``_run``, recording where the loop's ops sit (``_record_loop_membership``)."""
        result: dict = {}
        with (
            # A cache hit would skip the pipeline the recorder inspects.
            torch._inductor.config.patch(force_disable_caches=True),
            patch.object(
                ts_passes, "CustomPreSchedulingPasses", _record_loop_membership(result)
            ),
        ):
            out = self._run(fn, *args)
        return out, result

    def test_out_dim_int_writes_each_tile_in_place(self):
        """``out_dim=int`` writes tile ``i`` into the caller's tensor at the loop variable.

        The write position is the step counter, which starts at 0 and steps by 1 like
        the loop variable. The loop body holds only the matmul and the write, with no
        copy of the destination, along dim 0 and along dim 1 (where ``out=None`` folds
        the stacked tiles with a copy).
        """
        x, y, ref = self._split_operands()
        for out_dim in (0, 1):
            with self.subTest(out_dim=out_dim):
                dest = torch.zeros(128, 128, dtype=torch.float16).to(DEVICE_NAME)
                _, result = self._run_recording(self._split_fn(out_dim), x, y, dest)
                self.assertEqual(result["top_level"], [])
                self.assertEqual(len(result["in_body"]), 2, result["in_body"])
                torch.testing.assert_close(
                    dest.cpu().float(), ref, atol=1e-2, rtol=1e-2
                )

    def test_out_dim_int_into_an_indirect_access_destination(self):
        """The indirect-access layout (rows outermost) is written in place as well.

        A read of the destination later in the same graph sees every tile.
        """
        from torch_spyre.model_utils import _dma_to_spyre_indirect_access

        x, y, ref = self._split_operands()
        initial = torch.full((128, 128), 3.0, dtype=torch.float16)
        dest = _dma_to_spyre_indirect_access(initial)
        doubled, result = self._run_recording(
            self._split_fn(0, read_after=True), x, y, dest
        )
        self.assertEqual(result["top_level"], [])
        self.assertEqual(len(result["in_body"]), 2, result["in_body"])
        torch.testing.assert_close(dest.cpu().float(), ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(doubled.cpu().float(), ref * 2, atol=2e-2, rtol=1e-2)

    def test_out_dim_int_with_a_declared_trip_count(self):
        """One graph writes the tiles at every declared size, one trip included.

        ``dest`` is a static scratch sized for the largest ``x``, passed whole, whose
        rows past the tiles keep their value, or a tensor declared like ``x``, passed
        as ``dest.narrow(0, 0, x.shape[0])`` so the splice can prove the tiles fit. A
        second loop reads the rows back.
        """
        from torch._dynamo.utils import counters

        spec = {"min": 64, "max": 512, "granularity": 64}
        x_cpu = cached_xavier((512, 128))
        w_cpu = cached_xavier((128, 128), differentiation=1)
        ref = dl16_round(x_cpu.float()) @ dl16_round(w_cpu.float())
        w = w_cpu.to(DEVICE_NAME)

        def fn(x, w, dest, declared):
            def body(_, ops):
                a, b = ops
                return None, a @ b

            if declared:
                dest = dest.narrow(0, 0, x.shape[0])
            for_each_tile(
                body, (x, w), dims=(0, None), tile_size=64, out_dim=0, out=dest
            )
            _, doubled = for_each_tile(
                lambda _, t: (None, t[0] * 2),
                (dest.narrow(0, 0, x.shape[0]),),
                dims=0,
                tile_size=64,
                out_dim=0,
            )
            return doubled

        for declared in (False, True):
            with self.subTest(declared_destination=declared):
                torch._dynamo.reset()
                counters.clear()
                x = x_cpu.to(DEVICE_NAME, dynamic={0: spec})
                compiled = torch.compile(fn, fullgraph=True)
                with torch.inference_mode(), config.patch(backend_loop_unroll=False):
                    for rows in (128, 64, 512, 192):
                        x.resize_((rows, 128))
                        initial = torch.full((512, 128), 3.0, dtype=torch.float16)
                        expected = initial.float()
                        expected[:rows] = ref[:rows]
                        if declared:
                            dest = initial.to(DEVICE_NAME, dynamic={0: spec})
                            dest.resize_((rows, 128))
                            expected = expected[:rows]
                        else:
                            dest = initial.to(DEVICE_NAME)
                        doubled = compiled(x, w, dest, declared)
                        torch.testing.assert_close(
                            dest.cpu().float(),
                            expected,
                            atol=1e-2,
                            rtol=1e-2,
                            msg=f"at {rows} rows",
                        )
                        torch.testing.assert_close(
                            doubled.cpu().float(),
                            ref[:rows] * 2,
                            atol=2e-2,
                            rtol=1e-2,
                            msg=f"read back at {rows} rows",
                        )
                self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_out_dim_1_with_a_declared_trip_count(self):
        """A loop over a declared dim writes its tiles along dim 1 of ``dest``.

        A stacked output refuses that (#6832); ``out=`` writes each tile in place.
        ``w`` is ``[N, K]`` with ``N`` declared, as a linear layer stores it, and the
        columns of ``dest`` past ``N`` keep their value.
        """
        from torch._dynamo.utils import counters

        spec = {"min": 64, "max": 512, "granularity": 64}
        x_cpu = cached_xavier((128, 128))
        w_cpu = cached_xavier((512, 128), differentiation=1)
        ref = dl16_round(x_cpu.float()) @ dl16_round(w_cpu.float()).T
        x = x_cpu.to(DEVICE_NAME)

        def fn(x, w, dest):
            def body(_, ops):
                a, b = ops
                return None, a @ b.T

            for_each_tile(
                body, (x, w), dims=(None, 0), tile_size=64, out_dim=1, out=dest
            )
            _, doubled = for_each_tile(
                lambda _, t: (None, t[0] * 2), (dest,), dims=0, tile_size=64, out_dim=0
            )
            return doubled

        counters.clear()
        w = w_cpu.to(DEVICE_NAME, dynamic={0: spec})
        compiled = torch.compile(fn, fullgraph=True)
        with torch.inference_mode(), config.patch(backend_loop_unroll=False):
            for rows in (128, 64, 512, 192):
                w.resize_((rows, 128))
                initial = torch.full((128, 512), 3.0, dtype=torch.float16)
                expected = initial.float()
                expected[:, :rows] = ref[:, :rows]
                dest = initial.to(DEVICE_NAME)
                doubled = compiled(x, w, dest)
                torch.testing.assert_close(
                    dest.cpu().float(),
                    expected,
                    atol=1e-2,
                    rtol=1e-2,
                    msg=f"at {rows} rows",
                )
                torch.testing.assert_close(
                    doubled.cpu().float(),
                    expected * 2,
                    atol=2e-2,
                    rtol=1e-2,
                    msg=f"read back at {rows} rows",
                )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    def test_gather_rows_into_caller_pool(self):
        """KV-cache-style write into a pool uploaded with the default layout.

        The scatter wants the indexed dim outermost, so the pool is copied in and
        out around each trip's write; the next test avoids that.
        """
        values, index, initial, expected = self._scatter_rows_inputs(width=64)
        pool = initial.to(DEVICE_NAME)
        self._run(self._scatter_rows_fn(), values, index, pool)
        torch.testing.assert_close(pool.cpu().float(), expected, atol=0.005, rtol=0.02)

    def test_gather_rows_into_indirect_access_pool(self):
        """A pool in the indirect-access layout (indexed dim outermost) is written in place.

        The loop body holds only the tile's ``+ 1`` and the scatter, with no copy of
        the pool around it, and a read of the pool later in the same graph sees every
        trip's rows. Two sticks per row.
        """
        from torch_spyre.model_utils import _dma_to_spyre_indirect_access

        values, index, initial, expected = self._scatter_rows_inputs(width=128)
        pool = _dma_to_spyre_indirect_access(initial)
        result: dict = {}
        with (
            # A cache hit would skip the pipeline the recorder inspects.
            torch._inductor.config.patch(force_disable_caches=True),
            patch.object(
                ts_passes, "CustomPreSchedulingPasses", _record_loop_membership(result)
            ),
        ):
            doubled = self._run(
                self._scatter_rows_fn(read_after=True), values, index, pool
            )
        self.assertEqual(result["top_level"], [])
        self.assertEqual(len(result["in_body"]), 2, result["in_body"])
        torch.testing.assert_close(pool.cpu().float(), expected, atol=0.005, rtol=0.02)
        torch.testing.assert_close(
            doubled.cpu().float(), expected * 2, atol=0.01, rtol=0.02
        )

    def test_gather_index_shared_with_an_operand_under_a_declared_dim(self):
        """One row table feeds the body's gather and scatters its result, at every count.

        The trip count is declared with ``dynamic=``. A second loop input on the same
        table was cloned outside the loop, which a declared dim refuses.
        """
        from torch._dynamo.utils import counters
        from torch_spyre._C import SpyreTensorLayout, get_device_dtype
        from torch_spyre.model_utils import _dma_to_spyre_indirect_access

        trips_max, rows, width, pool_rows = 16, 32, 64, 1024
        spec = {"min": 8, "max": trips_max, "granularity": 1}

        def fn(table, src, dest):
            def body(_, tiles):
                rows_t, src_whole = tiles
                return None, src_whole.index_select(0, rows_t[0]) + 1

            for_each_tile(
                body,
                (table, src),
                dims=(0, None),
                tile_size=1,
                out_dim=Gather(0, table),
                out=dest,
            )

        generator = torch.Generator().manual_seed(7)
        table_cpu = torch.randperm(pool_rows, generator=generator)[: trips_max * rows]
        table_cpu = table_cpu.reshape(trips_max, rows).to(torch.int32).contiguous()
        src_cpu = (
            torch.randn(pool_rows, width, generator=generator, dtype=torch.float16)
            * 0.125
        )
        layout = SpyreTensorLayout(
            device_size=[trips_max, rows // 32, 32],
            stride_map=[rows, 32, 1],
            device_dtype=get_device_dtype(torch.int32),
            valid_elements={(0,): trips_max, (1, 2): rows},
        )
        table = table_cpu.to(DEVICE_NAME, device_layout=layout, dynamic={0: spec})
        src = _dma_to_spyre_indirect_access(src_cpu)
        compiled = torch.compile(fn, fullgraph=True)
        counters.clear()
        with torch.inference_mode(), config.patch(backend_loop_unroll=False):
            for trips in (trips_max, 8, 11):
                if table.size(0) != trips:
                    table.resize_((trips, rows))
                dest_cpu = torch.zeros(pool_rows, width, dtype=torch.float16)
                dest = _dma_to_spyre_indirect_access(dest_cpu)
                compiled(table, src, dest)
                written = table_cpu[:trips].reshape(-1).long()
                expected = dest_cpu.float()
                expected[written] = src_cpu[written].float() + 1
                torch.testing.assert_close(
                    dest.cpu().float(),
                    expected,
                    atol=0.005,
                    rtol=0.02,
                    msg=f"at {trips} trips",
                )
        self.assertEqual(counters["stats"]["unique_graphs"], 1)


class TestForEachTileZeroTilesE2E(_DynamoResetTestCase):
    """A walk of zero tiles on the card: no loop runs, so the carry is init exactly.

    The device loop runs its first trip before it tests its count (a device-read
    ``active_count`` of 0 still runs one), so only a count that is zero at compile
    time can skip the loop, and for_each_tile then emits none.
    """

    def test_static_zero_rows_return_init(self):
        def fn(x, init):
            (acc,), _ = for_each_tile(
                lambda carry, tiles: ((carry[0] + tiles[0],), None),
                (x,),
                dims=0,
                tile_size=1,
                init=(init,),
            )
            return acc

        init = torch.full((1, 64), 100.0, dtype=torch.float16)
        x = torch.ones(0, 64, dtype=torch.float16).to(DEVICE_NAME)
        init_dev = init.to(DEVICE_NAME)
        got = torch.compile(fn, dynamic=False, fullgraph=True)(x, init_dev)
        torch.testing.assert_close(got.cpu(), init, atol=0, rtol=0)
        self.assertNotEqual(
            got.untyped_storage().data_ptr(),
            init_dev.untyped_storage().data_ptr(),
            "the compiled carry aliases init",
        )

    def test_empty_gather_index_returns_init(self):
        def fn(pool, idx, init):
            (acc,), _ = for_each_tile(
                lambda carry, tiles: ((carry[0] + tiles[0],), None),
                (pool,),
                dims=Gather(0, idx),
                tile_size=1,
                init=(init,),
            )
            return acc

        pool = torch.ones(8, 64, dtype=torch.float16).to(DEVICE_NAME)
        idx = torch.zeros(0, dtype=torch.int32).to(DEVICE_NAME)
        init = torch.full((1, 64), 5.0, dtype=torch.float16)
        compiled = torch.compile(fn, dynamic=False, fullgraph=True)
        got = compiled(pool, idx, init.to(DEVICE_NAME))
        torch.testing.assert_close(got.cpu(), init, atol=0, rtol=0)


def _embedding_rows_tiled_fn(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """F.embedding(ids, table) with the rows of ``ids`` tiled four at a time."""

    def body(carry, tiles):
        (tile,) = tiles
        return carry, F.embedding(tile, table)

    _, out = for_each_tile(body, (ids,), dims=(0,), tile_size=4, out_dim=0)
    return out


def _embedding_rows_scaled_tiled_fn(
    ids: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """As _embedding_rows_tiled_fn, with a pointwise op after the gather."""

    def body(carry, tiles):
        (tile,) = tiles
        return carry, F.embedding(tile, table) * 0.5

    _, out = for_each_tile(body, (ids,), dims=(0,), tile_size=4, out_dim=0)
    return out


def _embedding_rows_body_index_tiled_fn(
    ids: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """As _embedding_rows_tiled_fn, gathering by an index the body computes."""

    def body(carry, tiles):
        (tile,) = tiles
        return carry, F.embedding(torch.clamp(tile + 0, 0, table.shape[0] - 1), table)

    _, out = for_each_tile(body, (ids,), dims=(0,), tile_size=4, out_dim=0)
    return out


def _embedding_rows_nested_tiled_fn(
    ids: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """As _embedding_rows_tiled_fn, in an inner loop over an outer loop's tile."""

    def outer(carry, tiles):
        def inner(inner_carry, inner_tiles):
            (tile,) = inner_tiles
            return inner_carry, F.embedding(tile, table)

        (outer_tile,) = tiles
        _, out = for_each_tile(inner, (outer_tile,), dims=(0,), tile_size=4, out_dim=0)
        return carry, out

    _, out = for_each_tile(outer, (ids,), dims=(0,), tile_size=8, out_dim=0)
    return out


def _embedding_held_row_tiled_fn(
    ids: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """F.embedding by row 1 of a ``[K, B, S]`` index, tiling B four at a time."""

    def body(carry, tiles):
        (tile,) = tiles
        return carry, F.embedding(tile[1], table)

    _, out = for_each_tile(body, (ids,), dims=(1,), tile_size=4, out_dim=0)
    return out


def _embedding_loop_invariant_index_fn(
    x: torch.Tensor, ids: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """x tiled four rows at a time, plus F.embedding by the same index each trip."""

    def body(carry, tiles):
        (x_tile,) = tiles
        return carry, x_tile + F.embedding(ids, table)

    _, out = for_each_tile(body, (x,), dims=(0,), tile_size=4, out_dim=0)
    return out


class TestForEachTileMultiStickIndexRowE2E(_DynamoResetTestCase):
    """An embedding whose index rows span several sticks, inside a loop (#6545).

    An int32 ``[B, S]`` index with ``S`` over 32 is stored by default as
    ``[S/32, B, 32]``: the batch axis the loop tiles lies between a row's
    sticks, and a counted-loop indirect read needs them adjacent
    (``SpyreKernel._check_indirect_index_step``). The layout pass lays such an
    index out ``[B, S/32, 32]`` (``_compute_loop_index_row_constraint``).
    Before that, each multi-stick case failed to compile with "counted-loop
    indirect index rows require adjacent physical sticks".

    Each test records the layouts the constraint chooses, so it also fails if
    the constraint stops running. Inductor's caches are off while it compiles:
    a cached graph would skip the layout pass, and nothing would be recorded.

    Embedding moves values without arithmetic, so 1e-2 bounds only the fp16
    round trip through the device format, as in
    test_embedding_restickify_table_no_span_overflow.
    """

    VOCAB, HIDDEN, ROWS, SEQ = 1024, 256, 16, 41

    def _inputs(self, rows: int, seq: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(0)
        table = torch.randn(self.VOCAB, self.HIDDEN, generator=gen).to(torch.float16)
        ids = torch.randint(0, self.VOCAB, (rows, seq), generator=gen).int()
        return table, ids

    @contextlib.contextmanager
    def _recording_layouts(self):
        """Yield the index layouts the constraint chooses, with caches off."""
        from torch._inductor import config as inductor_config
        from torch_spyre._inductor import nonstick_dim_order

        chosen: list[list[int]] = []
        original = nonstick_dim_order._compute_loop_index_row_constraint

        def record(*a, **kw):
            result = original(*a, **kw)
            if result is not None:
                chosen.append([int(s) for s in result[0].device_size])
            return result

        with (
            inductor_config.patch(force_disable_caches=True),
            patch.object(
                nonstick_dim_order, "_compute_loop_index_row_constraint", record
            ),
        ):
            yield chosen

    def _check_static(self, fn, rows, seq, expected_layouts, scale=1.0):
        table, ids = self._inputs(rows, seq)
        with self._recording_layouts() as chosen:
            compiled = torch.compile(fn, dynamic=False, fullgraph=True)
            out = compiled(ids.to(DEVICE_NAME), table.to(DEVICE_NAME))
        self.assertEqual(chosen, expected_layouts)
        ref = F.embedding(ids.long(), table).float() * scale
        torch.testing.assert_close(out.cpu().float(), ref, atol=1e-2, rtol=1e-2)

    def test_embedding_multi_stick_index_row(self):
        # 41 int32 entries take two sticks, one partly filled; 64 fill two.
        for fn, seq, scale in (
            (_embedding_rows_tiled_fn, self.SEQ, 1.0),
            (_embedding_rows_scaled_tiled_fn, self.SEQ, 0.5),
            (_embedding_rows_tiled_fn, 64, 1.0),
        ):
            with self.subTest(fn=fn.__name__, seq=seq):
                torch._dynamo.reset()
                self._check_static(fn, self.ROWS, seq, [[self.ROWS, 2, 32]], scale)

    def test_embedding_multi_stick_body_index_row(self):
        """An index the body computes is rewritten every trip at one address.

        Its read does not advance with the loop, so the walker never steps
        across trips and the interleaved ``[2, 4, 32]`` layout is kept.
        """
        self._check_static(_embedding_rows_body_index_tiled_fn, self.ROWS, self.SEQ, [])

    def test_embedding_multi_stick_index_row_nested_loops(self):
        """The inner gather reads the outer loop's tile of the index, relaid out.

        Read-copy elision would replace that tile with a direct read of the
        input in its default layout; it declines when the direct read would
        interleave the index rows again.
        """
        self._check_static(
            _embedding_rows_nested_tiled_fn, self.ROWS, self.SEQ, [[8, 2, 32]]
        )

    def test_embedding_held_row_of_3d_index(self):
        """Row 1 of a ``[K, B, S]`` index, read one tile of B per trip.

        The default layout ``[B, S/32, K, 32]`` puts the held K axis between a
        row's sticks. The held-row constraint cannot read this index (its read
        carries the trip counter), so the row constraint moves K out alone:
        ``[B, K, S/32, 32]``.
        """
        gen = torch.Generator().manual_seed(0)
        table = torch.randn(self.VOCAB, self.HIDDEN, generator=gen).to(torch.float16)
        ids = torch.randint(0, self.VOCAB, (3, self.ROWS, self.SEQ), generator=gen)
        ids = ids.int()
        with self._recording_layouts() as chosen:
            compiled = torch.compile(
                _embedding_held_row_tiled_fn, dynamic=False, fullgraph=True
            )
            out = compiled(ids.to(DEVICE_NAME), table.to(DEVICE_NAME))
        self.assertEqual(chosen, [[self.ROWS, 3, 2, 32]])
        ref = F.embedding(ids[1].long(), table).float()
        torch.testing.assert_close(out.cpu().float(), ref, atol=1e-2, rtol=1e-2)

    def test_embedding_loop_invariant_index_keeps_layout(self):
        """An index read the same every trip does not advance: no relayout.

        The walker does not step between trips, so its rows may stay
        interleaved (``[2, 4, 32]``) and the index needs no per-trip copy.
        """
        gen = torch.Generator().manual_seed(0)
        table = torch.randn(self.VOCAB, self.HIDDEN, generator=gen).to(torch.float16)
        ids = torch.randint(0, self.VOCAB, (4, self.SEQ), generator=gen).int()
        x = torch.randn(self.ROWS, 4, self.SEQ, self.HIDDEN, generator=gen)
        x = x.to(torch.float16)
        with self._recording_layouts() as chosen:
            compiled = torch.compile(
                _embedding_loop_invariant_index_fn, dynamic=False, fullgraph=True
            )
            out = compiled(
                x.to(DEVICE_NAME), ids.to(DEVICE_NAME), table.to(DEVICE_NAME)
            )
        self.assertEqual(chosen, [])
        # The add runs in DL16 (9 mantissa bits; half-ulp rounding ~1e-3
        # relative). Both operands are rounded on the way in (|v| <= ~4.5) and
        # the sum (|v| <= ~9) once more: worst case ~1.7e-2 absolute.
        ref = x.float() + F.embedding(ids.long(), table).float()
        torch.testing.assert_close(out.cpu().float(), ref, atol=2e-2, rtol=2e-2)

    def test_embedding_single_stick_index_row_keeps_layout(self):
        """A row within one stick has no gap to close: the layout is kept."""
        self._check_static(_embedding_rows_tiled_fn, self.ROWS, 20, [])

    def test_embedding_multi_stick_index_row_declared_batch(self):
        """One graph over a declared batch range runs right at every size."""
        from torch._dynamo.utils import counters

        counters.clear()
        table, ids = self._inputs(64, self.SEQ)
        table_dev = table.to(DEVICE_NAME)
        ids_dev = ids.to(
            DEVICE_NAME, dynamic={0: {"min": 8, "max": 64, "granularity": 4}}
        )
        with self._recording_layouts() as chosen:
            compiled = torch.compile(_embedding_rows_tiled_fn, fullgraph=True)
            for rows in (64, 8, 36):
                ids_dev.resize_((rows, self.SEQ))
                out = compiled(ids_dev, table_dev).cpu().float()
                ref = F.embedding(ids[:rows].long(), table).float()
                torch.testing.assert_close(
                    out, ref, atol=1e-2, rtol=1e-2, msg=f"at {rows} rows"
                )
        # Reserved at the declared maximum of 64 rows.
        self.assertEqual(chosen, [[64, 2, 32]])
        self.assertEqual(counters["stats"]["unique_graphs"], 1)


if __name__ == "__main__":
    unittest.main()
