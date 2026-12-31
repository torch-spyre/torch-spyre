# Copyright 2025-2026 The Torch-Spyre Authors.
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

"""Scatter-family and related indirect writes: scatter / scatter_add /
scatter_reduce, index_reduce, index_fill, masked_fill, and put.

Multi-sencores is compiled-only: dests whose indexed dim can split across cores
request patch_sencores (eager once at default config; compiled at 1 and chip-max).
Small dests stay eager + compiled at default config. Eager is never a SENCORES variant.
"""

import math

import pytest
import torch

from indirect_access_common import (
    arg_has_indirect_access,
    capture_op_specs,
    flatten_op_specs,
    op_spec_has_indirect_output,
)
from torch_spyre._C import SpyreTensorLayout
from utils_inductor import DEVICE, cached_randn
from conftest import (
    gap_one_core,
    _xfail_existing,
    compare_mode,
    expect_dynamic_true_refused,
    rejection,
)

# Tolerances. Pure data movement (scatter, index_copy, index_put, put without
# accumulate, index_select) is bit-exact: _EXACT. The presets below are for ops that
# add, multiply or average, so the result can differ from the CPU reference by
# rounding. They are derived from each dtype's precision, not measured error bounds.
# Tests that are xfailed or rejected today (compiled scatter_add, eager index_add)
# never reach the comparison, so their tolerance is untested until the gap is fixed.
#
# fp16 has 11 significant bits, so one rounding is at most 2**-11 (~4.9e-4) relative.
# 1e-2 allows about 20 such roundings, enough for a few colliding writes to one
# destination (scatter_reduce amax/prod/mean, put_ accumulate). The largest error
# seen for index_reduce_ with unique indices is 2e-3 (see that test).
_TOL_F16 = 1e-2
# fp32 has 24 significant bits (one rounding ~6e-8 relative); 1e-5 leaves a wide
# margin for a short accumulation or a mean of a few values.
_TOL_F32 = 1e-5

# bf16 has 8 significant bits, so one rounding is at most 2**-8 (~3.9e-3) relative.
# _BF16_TIGHT (0.005) allows one rounding step: use it where each output element is
# one add or one reduction of a few values (index_add, scatter_add, mean/amax).
# _BF16_LOOSE (atol 0.01, rtol 0.016) allows about four roundings plus a small
# absolute floor for values near zero: use it only where several writes accumulate
# into one element in a different order than the CPU (the bf16 mean index_reduce, and
# scatter_add on a storage-offset view).
_BF16_TIGHT = {"atol": 0.005, "rtol": 0.005}
_BF16_LOOSE = {"atol": 0.01, "rtol": 0.016}
# Pure data movement: bit-exact.
_EXACT = {"atol": 0, "rtol": 0}


_IR_DUP_EAGER = (
    6638,
    "index_reduce_ with a repeated index returns wrong values: the decomposition "
    "overwrites, so only one source row per destination row is kept (unique indices "
    "are a documented precondition).",
    r"eager spyre <-> cpu\S* mismatch\s+Tensor-likes are not (?:close|equal)!",
)
_IR_DUP_COMPILED = (
    6638,
    "compile index_reduce_ with a repeated index returns wrong values: the "
    "decomposition overwrites, so only one source row per destination row is kept "
    "(unique indices are a documented precondition).",
    r"compiled spyre <-> cpu\S* mismatch\s+Tensor-likes are not (?:close|equal)!",
)
_IR_STICK_DIM = rejection(
    4404,
    "index_reduce along the stick (last) dim is rejected: its gather/scatter along the stick does not lower.",
    r"index_reduce along the stick \(last\) dim",
)
_PUT_EAGER = rejection(
    4540,
    "aten::put_ is not registered on Spyre.",
    r"Could not run 'aten::put_'",
)
_PUT_COMPILED = rejection(
    4636,
    "compile put_: AssertionError restickify op_spec has 3 args.",
    r"restickify op_spec has 3 args",
)
_MUTATING_FALLBACK = r"upstream lowers this form to a mutating fallback"


def _scatter_fallback(issue, what):
    """Compiled scatter forms that upstream lowers to scatter_reduce_.two are rejected."""
    return rejection(
        issue,
        f"compile {what} lowers to aten.scatter_reduce_.two, a mutating fallback with no Spyre kernel.",
        _MUTATING_FALLBACK,
    )


_SR_TWO = rejection(
    4361,
    "aten::scatter_reduce.two_out is not registered on Spyre.",
    r"Could not run 'aten::scatter_reduce.two_out'",
)

_INDEX_FILL_EAGER = rejection(
    4414,
    "aten::index_fill_.int_Scalar is not registered on Spyre.",
    r"Could not run 'aten::index_fill_.int_Scalar'",
)
_SCATTER_SRC_OUT_EAGER = rejection(
    1002,
    "aten::scatter.src_out is not registered on Spyre.",
    r"Could not run 'aten::scatter.src_out'",
)
_SCATTER_VALUE_OUT_EAGER = rejection(
    4473,
    "aten::scatter.value_out is not registered on Spyre.",
    r"Could not run 'aten::scatter.value_out'",
)
_SCATTER_REDUCE_OUT_EAGER = rejection(
    4413,
    "aten::scatter.reduce_out is not registered on Spyre.",
    r"Could not run 'aten::scatter.reduce_out'",
)
_SCATTER_REDUCE_FALLBACK = _scatter_fallback(4413, "scatter_(reduce=)")
# Eager scatter_(value=, reduce=) runs the compiled kernel (#4552), so both modes
# fail the same way.
_SCATTER_VALUE_REDUCE_CONSTANT = rejection(
    4472,
    "scatter_(value=, reduce='add') stores the scalar as a rank-0 Constant.",
    r"store value of unexpected type <class '[\w.]*Constant'>",
)
_SCATTER_VALUE_REDUCE_FALLBACK = _scatter_fallback(4361, "scatter_(value=, reduce=)")


# Eager kernels that are not registered and compile lowerings that are refused:
# stable errors, asserted with rejection() (AGENTS.md "Say exactly what is expected").
_INDEX_ADD_EAGER = rejection(
    3507,
    "aten::index_add.out is not registered on Spyre.",
    r"Could not run 'aten::index_add.out'",
)
_INDEX_PUT_EAGER = rejection(
    692,
    "aten::_index_put_impl_ is not registered on Spyre.",
    r"Could not run 'aten::_index_put_impl_'",
)
_INDEX_PUT_MUTATING_FALLBACK = rejection(
    692,
    "compile index_put_ with a boolean mask lowers to aten.index_put_, a mutating fallback with no Spyre kernel.",
    _MUTATING_FALLBACK,
)
_MASKED_SCATTER = rejection(
    4437,
    "eager masked_scatter is rejected unless the mask broadcasts along the last dim and selects whole rows.",
    r"masked_scatter needs a mask broadcast along the last dim so it selects whole rows",
)
_SLICE_SCATTER_STEP = rejection(
    4927,
    "compile slice_scatter into a strided destination view: only a unit step maps to a SliceView mutation.",
    r"slice_scatter with step=\d+ is not supported on Spyre",
)
_SHARDING_INPUT_COUNT = rejection(
    6707,
    "compile on a view with a non-zero storage offset: the graph has 3 inputs but 4 real inputs.",
    r"graph has 3 inputs but 4 real inputs; cannot resolve sharding",
)
# The dbo-opt backend does not implement index_put with more than one index tensor. The
# error reaches pytest wrapped in a SubprocException; the match is the DtException that
# dbo-opt prints inside it.
_DBO_OPT_INDEX_PUT_MULTI_INDEX = rejection(
    7310,
    "compile index_put with three index tensors on a 4D destination is rejected in dbo-opt: "
    "the backend supports only one index tensor.",
    r"DtException: Support only one index tensor",
)

# Real bugs: strict xfails that must fail with this message (a different failure of
# the same type is reported as FAILED). The dbo-opt crashes reach pytest wrapped in a
# SubprocException; the match is the DtException that dbo-opt prints inside it.
_DBO_OPT_SCATTER = (
    6574,
    "compile 4D scatter / scatter_add fails in dbo-opt with an fmod(dsDim, size) assertion.",
    r"DtException: std::fmod\(dsDim, size\) == 0",
)
_DBO_OPT_SCATTER_REDUCE = (
    4409,
    "compile scatter_reduce(sum) crashes dbo-opt: the scheduler expects the index "
    "stick dim to be innermost in the chunk loop order.",
    r"Expect index stick dim to be innermost in chunk loop order",
)
_SCATTER_KEYERROR = (
    7306,
    "compile 1D scatter of a single element fails in SDSC generation with KeyError: arg1_1.",
    r"KeyError: arg1_1",
)
_OPSPEC_SLICED_VIEW = (
    6210,
    "indirect indexing on a sliced view with a non-zero storage offset fails OpSpec validation.",
    r"OpSpecValidationError",
)
_INDEX_PUT_COLLISION_COMPILED = (
    4411,
    "compile index_put_ accumulate with colliding indices keeps one update instead of accumulating them.",
    r"compiled spyre <-> cpu\S* mismatch\s+Tensor-likes are not (?:close|equal)!",
)
_INDEX_COPY_REENTRY = (
    6587,
    "eager index_copy_ on a non-contiguous 5D destination re-enters the compiled Spyre kernel.",
    r"re-entered itself",
)


# Class decorator shared by every Spyre scatter-family test class.
_IGNORE_FALLBACK_WARNING = pytest.mark.filterwarnings(
    "ignore::torch_spyre.ops.fallbacks.FallbackWarning"
)


@pytest.fixture
def seed0():
    """Seed torch's global RNG with 0 before the test body runs."""
    torch.manual_seed(0)


def _router_index(T, E, K, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.empty(T, K, dtype=torch.int64)
    for t in range(T):
        idx[t] = torch.randperm(E, generator=g)[:K]
    return idx


# ---------------------------------------------------------------------------
# index_reduce
# ---------------------------------------------------------------------------


@_IGNORE_FALLBACK_WARNING
class TestIndexReduceEagerCompile:
    """index_reduce_ standalone: row-level indexed reduction on dim=0 (mean/prod/amax/amin)."""

    def setup_method(self):
        torch.manual_seed(0xBEEF)

    def _xfail_duplicates(self, execution_mode):
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6638
        _xfail_existing(execution_mode, eager=_IR_DUP_EAGER, compiled=_IR_DUP_COMPILED)

    def _run(self, execution_mode, dst, src, idx, reduce_op, tol):
        def fn(dst, src, idx):
            return dst.clone().index_reduce_(
                0, idx, src, reduce=reduce_op, include_self=False
            )

        compare_mode(execution_mode, fn, dst, src, idx, atol=tol, rtol=tol)

    def test_index_reduce_mean_dim0(self, execution_mode):
        """index_reduce_ mean on dim=0; duplicate indices average rows into destination.

        PyTorch index_reduce_ does not accept reduce='sum' (use scatter_add for sum).
        The index repeats row 2, and the decomposition overwrites, so the result is wrong
        in eager and compiled (#6638).
        """
        self._xfail_duplicates(execution_mode)
        dst = cached_randn((4, 8), differentiation="irdc_mean01", dtype=torch.float16)
        src = cached_randn(
            (3, 8), differentiation="irdc_mean01_src", dtype=torch.float16
        )
        idx = torch.tensor([2, 0, 2], dtype=torch.int64)
        self._run(execution_mode, dst, src, idx, "mean", _TOL_F16)

    def test_index_reduce_prod_dim0(self, execution_mode):
        """index_reduce_ prod on dim=0; duplicate indices multiply rows into destination."""
        self._xfail_duplicates(execution_mode)
        dst = cached_randn((4, 8), differentiation="irdc_prod01", dtype=torch.float16)
        src = cached_randn(
            (3, 8), differentiation="irdc_prod01_src", dtype=torch.float16
        )
        idx = torch.tensor([2, 0, 2], dtype=torch.int64)
        self._run(execution_mode, dst, src, idx, "prod", _TOL_F16)

    def test_index_reduce_amax_dim0(self, execution_mode):
        """index_reduce_ amax on dim=0; duplicate indices take element-wise max across rows."""
        self._xfail_duplicates(execution_mode)
        dst = cached_randn((4, 8), differentiation="irdc_amax01", dtype=torch.float16)
        src = cached_randn(
            (3, 8), differentiation="irdc_amax01_src", dtype=torch.float16
        )
        idx = torch.tensor([2, 0, 2], dtype=torch.int64)
        self._run(execution_mode, dst, src, idx, "amax", _TOL_F16)

    def test_index_reduce_amin_dim0(self, execution_mode):
        """index_reduce_ amin on dim=0; duplicate indices take element-wise min across rows."""
        self._xfail_duplicates(execution_mode)
        dst = cached_randn((4, 8), differentiation="irdc_amin01", dtype=torch.float16)
        src = cached_randn(
            (3, 8), differentiation="irdc_amin01_src", dtype=torch.float16
        )
        idx = torch.tensor([2, 0, 2], dtype=torch.int64)
        self._run(execution_mode, dst, src, idx, "amin", _TOL_F16)

    def test_index_reduce_mean_float32(self, execution_mode):
        """index_reduce_ mean in float32; validates 4-byte word path for row accumulation."""
        self._xfail_duplicates(execution_mode)
        dst = cached_randn((4, 8), differentiation="irdc_f32_01", dtype=torch.float32)
        src = cached_randn(
            (3, 8), differentiation="irdc_f32_01_src", dtype=torch.float32
        )
        idx = torch.tensor([2, 0, 2], dtype=torch.int64)
        self._run(execution_mode, dst, src, idx, "mean", _TOL_F32)

    def test_index_reduce_single_index(self, execution_mode):
        """index_reduce_ with a single-element index; boundary case — P=1 row update."""
        dst = cached_randn((8, 16), differentiation="irdc_p1_01", dtype=torch.float16)
        src = cached_randn(
            (1, 16), differentiation="irdc_p1_01_src", dtype=torch.float16
        )
        idx = torch.tensor([3], dtype=torch.int64)
        self._run(execution_mode, dst, src, idx, "amax", _TOL_F16)

    @pytest.mark.parametrize("reduce_op", ["mean", "prod", "amax", "amin"])
    @pytest.mark.parametrize("include_self", [False, True])
    def test_index_reduce_unique_indices(self, execution_mode, reduce_op, include_self):
        """index_reduce_ with unique indices on dim=0: supported (#6187), matches CPU.

        Every destination row receives at most one source row. Measured against CPU
        fp16 the largest error is 2e-3, so _TOL_F16 leaves 5x margin.
        """
        dst = cached_randn((4, 8), differentiation="irdc_uniq", dtype=torch.float16)
        src = cached_randn((3, 8), differentiation="irdc_uniq_src", dtype=torch.float16)
        idx = torch.tensor([2, 0, 3], dtype=torch.int64)

        def fn(dst, src, idx):
            return dst.clone().index_reduce_(
                0, idx, src, reduce=reduce_op, include_self=include_self
            )

        compare_mode(execution_mode, fn, dst, src, idx, atol=_TOL_F16, rtol=_TOL_F16)

    def test_index_reduce_stick_dim_rejected(self, execution_mode):
        """index_reduce_ along the last (stick) dim is rejected with Unsupported (#4404)."""
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4404
        _xfail_existing(execution_mode, eager=_IR_STICK_DIM, compiled=_IR_STICK_DIM)
        dst = cached_randn((4, 64), differentiation="irdc_stick", dtype=torch.float16)
        src = cached_randn(
            (4, 2), differentiation="irdc_stick_src", dtype=torch.float16
        )
        idx = torch.tensor([1, 5], dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda d, s, i: d.clone().index_reduce_(
                1, i, s, reduce="amax", include_self=False
            ),
            dst,
            src,
            idx,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )


# ---------------------------------------------------------------------------
# index_fill
# ---------------------------------------------------------------------------


@_IGNORE_FALLBACK_WARNING
class TestIndexFillEagerCompile:
    """index_fill_ standalone: fills selected rows/columns with a scalar constant."""

    def setup_method(self):
        torch.manual_seed(0xF111)

    def test_index_fill_dim0_float16(self, execution_mode):
        """index_fill_ on dim=0 with float16; fills rows [0, 2] with 3.0."""
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4414
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4472
        _xfail_existing(
            execution_mode,
            eager=_INDEX_FILL_EAGER,
            compiled=rejection(
                4472,
                "compile index_fill_ stores a rank-0 Constant.",
                r"store value of unexpected type <class '[\w.]*Constant'>",
            ),
        )
        x = cached_randn((4, 16), differentiation="ifill_f16_01", dtype=torch.float16)
        idx = torch.tensor([0, 2], dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda x, i: x.clone().index_fill_(0, i, 3.0),
            x,
            idx,
            atol=0,
            rtol=0,
        )

    def test_index_fill_dim1_float16(self, execution_mode):
        """index_fill_ on dim=1 with float16; fills columns [1, 3] with -1.0.

        Compiled: the re-tile (#4399) now succeeds, and the copy-back restickify,
        written into a mutation target, is rejected by insert_restickify_padding
        (#6730).
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4414
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_INDEX_FILL_EAGER,
            compiled=rejection(
                6730,
                "compile index_fill_ on an fp16 dest [8, 16] at dim=1: insert_restickify_padding cannot pad the copy-back restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        x = cached_randn((8, 16), differentiation="ifill_f16_02", dtype=torch.float16)
        idx = torch.tensor([1, 3], dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda x, i: x.clone().index_fill_(1, i, -1.0),
            x,
            idx,
            atol=0,
            rtol=0,
        )

    def test_index_fill_1d_dest_length_8(self, execution_mode):
        """index_fill_ 1-D dest length 8.

        Compiled: the re-tile (#4399) now succeeds, and the copy-back restickify,
        written into a mutation target, is rejected by insert_restickify_padding
        (#6730).
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4414
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_INDEX_FILL_EAGER,
            compiled=rejection(
                6730,
                "compile index_fill_ on a 1-D fp16 dest [8]: insert_restickify_padding cannot pad the copy-back restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        x = torch.zeros(8, dtype=torch.float16)
        idx = torch.tensor([0, 2], dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda t, i: t.clone().index_fill_(0, i, 1.0),
            x,
            idx,
            atol=0,
            rtol=0,
        )


# ---------------------------------------------------------------------------
# masked_fill (standalone)
# ---------------------------------------------------------------------------


@_IGNORE_FALLBACK_WARNING
class TestMaskedFillStandaloneEagerCompile:
    """masked_fill as the primary operation on a plain tensor (not downstream after gather)."""

    def setup_method(self):
        torch.manual_seed(0xA55A)

    def test_masked_fill_float16(self, execution_mode):
        """masked_fill on (8,16) float16; every even position receives -inf sentinel.

        Exact (atol=0): masked_fill copies or overwrites, so on dl16-snapped
        inputs the device result is bit-identical to the CPU result.
        """
        x = cached_randn((8, 16), differentiation="mfill_f16_01", dtype=torch.float16)
        mask = torch.arange(8 * 16).reshape(8, 16) % 2 == 0
        compare_mode(
            execution_mode,
            lambda x, m: x.masked_fill(m, float("-inf")),
            x,
            mask,
            atol=0,
            rtol=0,
        )

    def test_masked_fill_float32(self, execution_mode):
        """masked_fill on (8,16) float32; validates 4-byte word path for mask-based fill."""
        x = cached_randn((8, 16), differentiation="mfill_f32_01", dtype=torch.float32)
        mask = torch.arange(8 * 16).reshape(8, 16) % 2 == 0
        compare_mode(
            execution_mode,
            lambda x, m: x.masked_fill(m, float("-inf")),
            x,
            mask,
            atol=0,
            rtol=0,
        )

    def test_masked_fill_bfloat16(self, execution_mode):
        """masked_fill on (8,16) bfloat16; dtype parity check for bf16 masked writes."""
        x = cached_randn((8, 16), differentiation="mfill_bf16_01", dtype=torch.bfloat16)
        mask = torch.arange(8 * 16).reshape(8, 16) % 3 == 0
        compare_mode(
            execution_mode,
            lambda x, m: x.masked_fill(m, 0.0),
            x,
            mask,
            atol=0,
            rtol=0,
        )

    def test_masked_fill_2d_row_mask(self, execution_mode):
        """masked_fill with a column-broadcast mask (shape [8,1]); fills entire rows."""
        x = cached_randn((8, 32), differentiation="mfill_row_01", dtype=torch.float16)
        mask = torch.tensor(
            [True, False, True, False, True, False, True, False]
        ).unsqueeze(1)
        compare_mode(
            execution_mode,
            lambda x, m: x.masked_fill(m, -1e4),
            x,
            mask,
            atol=0,
            rtol=0,
        )


# ---------------------------------------------------------------------------
# put (flat-indexed write)
# ---------------------------------------------------------------------------


@_IGNORE_FALLBACK_WARNING
class TestPutFlatIndexWriteEagerCompile:
    """torch.Tensor.put_ standalone: flat-indexed write into the flattened tensor view."""

    def setup_method(self):
        torch.manual_seed(0x9876)

    def _xfail_put(self, execution_mode):
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4540
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4636
        _xfail_existing(execution_mode, eager=_PUT_EAGER, compiled=_PUT_COMPILED)

    def test_put_overwrite_float16(self, execution_mode):
        """put_ accumulate=False on float16; flat positions [0, 5, 11] receive values [1, 2, 3]."""
        self._xfail_put(execution_mode)
        x = cached_randn((3, 4), differentiation="put_ow_f16_01", dtype=torch.float16)
        idx = torch.tensor([0, 5, 11], dtype=torch.int64)
        vals = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)
        compare_mode(
            execution_mode,
            lambda x, i, v: x.clone().put_(i, v, accumulate=False),
            x,
            idx,
            vals,
            atol=0,
            rtol=0,
        )

    def test_put_accumulate_float16(self, execution_mode):
        """put_ accumulate=True on float16; duplicate index [0,0] adds twice to flat pos 0."""
        self._xfail_put(execution_mode)
        x = cached_randn((3, 4), differentiation="put_acc_f16_01", dtype=torch.float16)
        idx = torch.tensor([0, 0, 5], dtype=torch.int64)
        vals = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)
        compare_mode(
            execution_mode,
            lambda x, i, v: x.clone().put_(i, v, accumulate=True),
            x,
            idx,
            vals,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )

    def test_put_overwrite_float32(self, execution_mode):
        """put_ accumulate=False on float32; validates 4-byte word path for flat writes."""
        self._xfail_put(execution_mode)
        x = cached_randn((3, 4), differentiation="put_ow_f32_01", dtype=torch.float32)
        idx = torch.tensor([0, 5, 11], dtype=torch.int64)
        vals = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        compare_mode(
            execution_mode,
            lambda x, i, v: x.clone().put_(i, v, accumulate=False),
            x,
            idx,
            vals,
            atol=0,
            rtol=0,
        )

    def test_put_accumulate_float32(self, execution_mode):
        """put_ accumulate=True on float32; duplicate index [0,0] adds twice to flat pos 0."""
        self._xfail_put(execution_mode)
        x = cached_randn((3, 4), differentiation="put_acc_f32_01", dtype=torch.float32)
        idx = torch.tensor([0, 0, 5], dtype=torch.int64)
        vals = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        compare_mode(
            execution_mode,
            lambda x, i, v: x.clone().put_(i, v, accumulate=True),
            x,
            idx,
            vals,
            atol=_TOL_F32,
            rtol=_TOL_F32,
        )

    def test_put_bfloat16(self, execution_mode):
        """put_ accumulate=False on bfloat16; validates 2-byte word flat write."""
        self._xfail_put(execution_mode)
        x = cached_randn((3, 4), differentiation="put_bf16_01", dtype=torch.bfloat16)
        idx = torch.tensor([0, 5, 11], dtype=torch.int64)
        vals = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
        compare_mode(
            execution_mode,
            lambda x, i, v: x.clone().put_(i, v, accumulate=False),
            x,
            idx,
            vals,
            atol=0,
            rtol=0,
        )

    def test_put_single_position(self, execution_mode):
        """put_ with a single flat index; boundary case P=1.

        Eager is missing aten::put_ (#4540). Compiled matches CPU.
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4540
        _xfail_existing(execution_mode, eager=_PUT_EAGER)
        x = cached_randn((4, 8), differentiation="put_p1_01", dtype=torch.float16)
        idx = torch.tensor([7], dtype=torch.int64)
        vals = torch.tensor([-9.0], dtype=torch.float16)
        compare_mode(
            execution_mode,
            lambda x, i, v: x.clone().put_(i, v, accumulate=False),
            x,
            idx,
            vals,
            atol=0,
            rtol=0,
        )


# ---------------------------------------------------------------------------
# scatter_add
# ---------------------------------------------------------------------------


@_IGNORE_FALLBACK_WARNING
class TestScatterAddGroupedMmOffs:
    """Gemma grouped_mm offs — int64 dest [128], T=192. Eager #4396; compiled is rejected (#4396).

    Dest length 128 splits across cores; compiled runs at sencores=1 and chip-max.
    """

    def setup_method(self):
        torch.manual_seed(0)

    @pytest.fixture(autouse=True)
    def env_base(self, patch_sencores):
        yield

    @gap_one_core
    def test_scatter_add_grouped_mm_offs_int64(self, execution_mode):
        """scatter_add dim=0 int64 counts [128], T=192 — Gemma grouped_mm offs (#4396)."""
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4396
        _xfail_existing(
            execution_mode,
            eager=rejection(
                4396,
                "aten::scatter_add.out is not registered on Spyre.",
                r"Could not run 'aten::scatter_add.out'",
            ),
            compiled=_scatter_fallback(4396, "scatter_add int64"),
        )
        G, T = 128, 192
        counts = torch.zeros(G, dtype=torch.int64)
        index = torch.randint(0, G, (T,), dtype=torch.int64)
        src = torch.ones(T, dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda c, i, s: c.scatter_add(0, i, s),
            counts,
            index,
            src,
            atol=0,
            rtol=0,
        )


# ---------------------------------------------------------------------------
# torch.scatter / scatter_(value=)
# ---------------------------------------------------------------------------


@_IGNORE_FALLBACK_WARNING
class TestScatterRouterMaps:
    """Llama 4 K=1 and Qwen3 K=8 densify maps — dest (192, 128). #4403 / #4404 / #4354.

    Dest (192, 128) splits across cores; compiled runs at sencores=1 and chip-max.
    """

    def setup_method(self):
        torch.manual_seed(0)

    @pytest.fixture(autouse=True)
    def env_base(self, patch_sencores):
        yield

    @gap_one_core
    def test_scatter_llama4_router_k1(self, execution_mode):
        """torch.scatter dim=1 K=1 into -inf dest (192, 128) — Llama 4 router (#4403).

        Compiled: the re-tile (#4399) now succeeds, and the copy-back restickify,
        written into a mutation target, is rejected by insert_restickify_padding
        (#6730).
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/1002
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4404
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_SCATTER_SRC_OUT_EAGER,
            compiled=rejection(
                6730,
                "compile torch.scatter dim=1 K=1 on an fp16 dest (192, 128): insert_restickify_padding cannot pad the copy-back restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        T, E, K = 192, 128, 1
        dst = torch.full((T, E), float("-inf"), dtype=torch.float16)
        idx = _router_index(T, E, K)
        src = (
            (torch.arange(T, dtype=torch.float32) / 7.0).to(torch.float16).unsqueeze(1)
        )
        compare_mode(
            execution_mode,
            lambda d, i, s: d.scatter(1, i, s),
            dst,
            idx,
            src,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )

    @gap_one_core
    def test_scatter_qwen3_router_k8(self, execution_mode):
        """torch.scatter dim=1 K=8 into zeros dest (192, 128) — Qwen3 MoE router (#4403).

        Compiled: the re-tile (#4399) now succeeds, and the copy-back restickify,
        written into a mutation target, is rejected by insert_restickify_padding
        (#6730).
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/1002
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4404
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_SCATTER_SRC_OUT_EAGER,
            compiled=rejection(
                6730,
                "compile torch.scatter dim=1 K=8 on an fp16 dest (192, 128): insert_restickify_padding cannot pad the copy-back restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        T, E, K = 192, 128, 8
        dst = torch.zeros(T, E, dtype=torch.float16)
        idx = _router_index(T, E, K)
        src = cached_randn((T, K), differentiation="sc_qwen3", dtype=torch.float16)
        compare_mode(
            execution_mode,
            lambda d, i, s: d.scatter(1, i, s),
            dst,
            idx,
            src,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )


@_IGNORE_FALLBACK_WARNING
class TestScatterValueStamp:
    """Scalar scatter_ extra dest ranks — grouped_mm offs and KV-cache slots. #4436 / #4472."""

    def setup_method(self):
        torch.manual_seed(0)

    @pytest.fixture(autouse=True)
    def env_base(self, patch_sencores):
        yield

    @gap_one_core
    def test_scatter_value_grouped_mm_offs(self, execution_mode):
        """scatter_(0, idx, 1.0) onto fp16 dest [128], T=192 — leftover extra (#4436 Python).

        Eager is aten::scatter.value_out (#4473). Compiled fails in
        insert_restickify_padding (#6730): the indirect write into the
        destination is taken for a restickify into a slice of another buffer.
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4473
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_SCATTER_VALUE_OUT_EAGER,
            compiled=rejection(
                6730,
                "compile scatter_(value=) on an fp16 dest [128]: insert_restickify_padding cannot pad a restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        G, T = 128, 192
        dst = torch.zeros(G, dtype=torch.float16)
        idx = torch.randint(0, G, (T,), dtype=torch.int64)

        def fn(d, i):
            out = d.clone()
            out.scatter_(0, i, 1.0)
            return out

        compare_mode(execution_mode, fn, dst, idx, atol=0, rtol=0)

    @gap_one_core
    def test_scatter_value_kv_cache_slots(self, execution_mode):
        """scatter_ stamp 0.0 into bf16 dest (256, 8, 128) at slots [3, 17] (#4436)."""
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4473
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4472
        _xfail_existing(
            execution_mode,
            eager=_SCATTER_VALUE_OUT_EAGER,
            compiled=rejection(
                4472,
                "compile scatter_(value=) stores a rank-0 Constant.",
                r"store value of unexpected type <class '[\w.]*Constant'>",
            ),
        )
        dst = cached_randn((256, 8, 128), differentiation="sc_kv", dtype=torch.bfloat16)
        idx = torch.zeros(2, 8, 128, dtype=torch.int64)
        idx[0] = 3
        idx[1] = 17

        def fn(d, i):
            out = d.clone()
            out.scatter_(0, i, 0.0)
            return out

        compare_mode(execution_mode, fn, dst, idx, atol=0, rtol=0)


@_IGNORE_FALLBACK_WARNING
class TestScatter1DDestRestickify:
    """1-D dest below stick size / dest [64] — extra, not a YAML unique-abort name."""

    def test_scatter_1d_dest_length_5_fp32(self, execution_mode):
        """scatter_ dest length 5 fp32 — leftover extra (#4474 Python).

        Eager is aten::scatter.src_out (#1002). Compiled: the indexed coordinate
        is the stick, so the dest is re-tiled to one entry per stick (the #4399
        re-tile rejection no longer applies to this case) and the copy-back
        restickify, written into a mutation target, is rejected by
        insert_restickify_padding (#6730).
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/1002
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_SCATTER_SRC_OUT_EAGER,
            compiled=rejection(
                6730,
                "compile scatter_ on a 1-D fp32 dest [5]: insert_restickify_padding cannot pad the copy-back restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        x = torch.zeros(5, dtype=torch.float32)
        index = torch.tensor([1, 3], dtype=torch.int32)
        src = torch.tensor([100.0, 200.0], dtype=torch.float32)

        def fn(d, i, s):
            out = d.clone()
            out.scatter_(0, i, s)
            return out

        compare_mode(execution_mode, fn, x, index, src, atol=0, rtol=0)

    @gap_one_core
    def test_scatter_1d_dest_length_64(self, execution_mode, patch_sencores):
        """scatter_ dest [64] fp16.

        Compiled: the re-tile (#4399) and the KeyError tmp0 (#4637) are fixed, and
        the copy-back restickify, written into a mutation target, is rejected by
        insert_restickify_padding (#6730).
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/1002
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_SCATTER_SRC_OUT_EAGER,
            compiled=rejection(
                6730,
                "compile scatter_ on a 1-D fp16 dest [64]: insert_restickify_padding cannot pad the copy-back restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        x = torch.zeros(64, dtype=torch.float16)
        index = torch.tensor([1, 3], dtype=torch.int64)
        src = torch.tensor([1.0, 2.0], dtype=torch.float16)

        def fn(d, i, s):
            out = d.clone()
            out.scatter_(0, i, s)
            return out

        compare_mode(execution_mode, fn, x, index, src, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# scatter_reduce / scatter_(reduce=)
# ---------------------------------------------------------------------------


@_IGNORE_FALLBACK_WARNING
class TestScatterReduceLegacyGroupedMm:
    """Legacy Tensor.scatter_(reduce=) on grouped_mm dest ranks. Eager and compiled: #4413.

    Dest length 128 splits across cores; compiled runs at sencores=1 and chip-max.
    """

    def setup_method(self):
        torch.manual_seed(0)

    @pytest.fixture(autouse=True)
    def env_base(self, patch_sencores):
        yield

    @gap_one_core
    def test_scatter_reduce_add_grouped_mm_int64(self, execution_mode):
        """scatter_(reduce='add') int64 dest [128], T=192 (#4413)."""
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4413
        _xfail_existing(
            execution_mode,
            eager=_SCATTER_REDUCE_OUT_EAGER,
            compiled=_SCATTER_REDUCE_FALLBACK,
        )
        G, T = 128, 192
        dst = torch.ones(G, dtype=torch.int64)
        idx = torch.randint(0, G, (T,), dtype=torch.int64)
        src = torch.ones(T, dtype=torch.int64)

        def fn(d, i, s):
            out = d.clone()
            out.scatter_(0, i, s, reduce="add")
            return out

        compare_mode(execution_mode, fn, dst, idx, src, atol=0, rtol=0)

    @gap_one_core
    def test_scatter_reduce_multiply_grouped_mm_fp16(self, execution_mode):
        """scatter_(reduce='multiply') fp16 dest [128], T=192; dest starts at ones (#4413)."""
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4413
        _xfail_existing(
            execution_mode,
            eager=_SCATTER_REDUCE_OUT_EAGER,
            compiled=_SCATTER_REDUCE_FALLBACK,
        )
        G, T = 128, 192
        dst = torch.ones(G, dtype=torch.float16)
        idx = torch.randint(0, G, (T,), dtype=torch.int64)
        src = cached_randn((T,), differentiation="sr_mul_src", dtype=torch.float16) + 1

        def fn(d, i, s):
            out = d.clone()
            out.scatter_(0, i, s, reduce="multiply")
            return out

        compare_mode(execution_mode, fn, dst, idx, src, atol=_TOL_F16, rtol=_TOL_F16)


@_IGNORE_FALLBACK_WARNING
class TestScatterValueReduce:
    """Tensor.scatter_(dim, index, <scalar>, reduce=) — aten::scatter.value_reduce.

    Eager routes through the compiled kernel (#4552), so eager and compiled raise
    the same error until the scalar store (#4472) and the scatter_reduce_ kernel
    (#4361) land. Each (row, col) target is hit once, so the result does not
    depend on write order.
    """

    @pytest.mark.parametrize(
        "dtype, reduce, spec",
        [
            pytest.param(
                torch.float16, "add", _SCATTER_VALUE_REDUCE_CONSTANT, id="fp16_add"
            ),
            pytest.param(
                torch.float16,
                "multiply",
                _SCATTER_VALUE_REDUCE_FALLBACK,
                id="fp16_multiply",
            ),
            pytest.param(
                torch.int64, "add", _SCATTER_VALUE_REDUCE_FALLBACK, id="int64_add"
            ),
        ],
    )
    def test_scatter_value_reduce(self, execution_mode, dtype, reduce, spec):
        """scatter_(0, idx, 2.0, reduce=) onto a (4, 64) dest, rows 0 and 2."""
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4472
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4361
        _xfail_existing(execution_mode, eager=spec, compiled=spec)
        dst = (torch.arange(4 * 64) % 7).reshape(4, 64).to(dtype)
        idx = torch.zeros(2, 64, dtype=torch.int64)
        idx[1] = 2

        def fn(d, i):
            out = d.clone()
            out.scatter_(0, i, 2.0, reduce=reduce)
            return out

        compare_mode(execution_mode, fn, dst, idx, atol=0, rtol=0)


@_IGNORE_FALLBACK_WARNING
class TestScatterReduceTwoColliding:
    """aten::scatter_reduce.two_out colliding dest. Eager and compiled: #4361.

    dim=0 dest (32, 64) splits at chip-max; dim=1 dest (4, 64) stays single-config.
    """

    def setup_method(self):
        torch.manual_seed(0)

    def _xfail_colliding_dim0(self, execution_mode):
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4361
        _xfail_existing(
            execution_mode,
            eager=_SR_TWO,
            compiled=_scatter_fallback(4361, "scatter_reduce with colliding indices"),
        )

    @gap_one_core
    def test_scatter_reduce_amax_colliding_dim0(self, execution_mode, patch_sencores):
        """scatter_reduce amax dim=0 dest/src (32, 64) non-unique index (#4361)."""
        self._xfail_colliding_dim0(execution_mode)
        dst = torch.randn(32, 64, dtype=torch.float16)
        src = torch.randn(32, 64, dtype=torch.float16)
        idx = torch.randint(0, 32, (32, 64), dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda d, i, s: d.scatter_reduce(0, i, s, reduce="amax"),
            dst,
            idx,
            src,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )

    @gap_one_core
    def test_scatter_reduce_prod_colliding_dim0(self, execution_mode, patch_sencores):
        """scatter_reduce prod dim=0 dest/src (32, 64) non-unique index (#4361)."""
        self._xfail_colliding_dim0(execution_mode)
        dst = torch.randn(32, 64, dtype=torch.float16).abs() + 0.5
        src = torch.randn(32, 64, dtype=torch.float16).abs() + 0.5
        idx = torch.randint(0, 32, (32, 64), dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda d, i, s: d.scatter_reduce(0, i, s, reduce="prod"),
            dst,
            idx,
            src,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )

    @gap_one_core
    def test_scatter_reduce_mean_colliding_dim0(self, execution_mode, patch_sencores):
        """scatter_reduce mean dim=0 dest/src (32, 64) non-unique index (#4361)."""
        self._xfail_colliding_dim0(execution_mode)
        dst = torch.randn(32, 64, dtype=torch.float16)
        src = torch.randn(32, 64, dtype=torch.float16)
        idx = torch.randint(0, 32, (32, 64), dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda d, i, s: d.scatter_reduce(0, i, s, reduce="mean"),
            dst,
            idx,
            src,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )

    @gap_one_core
    def test_scatter_reduce_amin_must_write_dim0(self, execution_mode, patch_sencores):
        """scatter_reduce amin dim=0 dest=100 so dest is not already the min (#4361)."""
        self._xfail_colliding_dim0(execution_mode)
        dst = torch.full((32, 64), 100.0, dtype=torch.float16)
        src = torch.randn(32, 64, dtype=torch.float16)
        idx = torch.randint(0, 32, (32, 64), dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda d, i, s: d.scatter_reduce(0, i, s, reduce="amin"),
            dst,
            idx,
            src,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )

    def test_scatter_reduce_sum_dim1_fp16(self, execution_mode):
        """scatter_reduce sum dim=1 fp16 dest (4, 64) src (4, 32).

        Eager is aten::scatter_reduce.two_out (#4361). Compiled: the re-tile (#4399)
        and the KeyError tmp0 (#4637) are fixed, and the copy-back restickify,
        written into a mutation target, is rejected by insert_restickify_padding
        (#6730).
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4361
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_SR_TWO,
            compiled=rejection(
                6730,
                "compile scatter_reduce sum dim=1 on an fp16 dest (4, 64): insert_restickify_padding cannot pad the copy-back restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        dst = (
            (torch.arange(4 * 64, dtype=torch.float32) / 7.0)
            .reshape(4, 64)
            .to(torch.float16)
        )
        src = (
            (torch.arange(4 * 32, dtype=torch.float32) / 7.0)
            .reshape(4, 32)
            .to(torch.float16)
        )
        idx = torch.zeros(4, 32, dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda d, i, s: d.scatter_reduce(1, i, s, reduce="sum"),
            dst,
            idx,
            src,
            atol=_TOL_F16,
            rtol=_TOL_F16,
        )

    def test_scatter_reduce_sum_dim1_fp32(self, execution_mode):
        """scatter_reduce sum dim=1 fp32 — ReStickifyOpHBM leftover (#1796).

        Compiled: the re-tile (#4399) now succeeds, and the copy-back restickify,
        written into a mutation target, is rejected by insert_restickify_padding
        (#6730).
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/4361
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/1796
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/6730
        _xfail_existing(
            execution_mode,
            eager=_SR_TWO,
            compiled=rejection(
                6730,
                "compile scatter_reduce sum dim=1 on an fp32 dest (4, 64): insert_restickify_padding cannot pad the copy-back restickify written into a slice of another buffer.",
                r"insert_restickify_padding: restickify written into a slice of another buffer",
            ),
        )
        dst = cached_randn((4, 64), differentiation="sr_f32", dtype=torch.float32)
        src = cached_randn((4, 32), differentiation="sr_f32s", dtype=torch.float32)
        idx = torch.zeros(4, 32, dtype=torch.int64)
        compare_mode(
            execution_mode,
            lambda d, i, s: d.scatter_reduce(1, i, s, reduce="sum"),
            dst,
            idx,
            src,
            atol=_TOL_F32,
            rtol=_TOL_F32,
        )


class TestScatterReduceCompileDynamic:
    """compile(dynamic=True) scatter_reduce sum dim=0 is refused (#5578)."""

    @expect_dynamic_true_refused
    def test_scatter_reduce_sum_dim0_dynamic(self):
        """compile(dynamic=True) scatter_reduce sum dim=0 is refused."""
        dst = (
            (torch.arange(4 * 64, dtype=torch.float32) / 7.0)
            .reshape(4, 64)
            .to(torch.float16)
        )
        src = (
            (torch.arange(2 * 64, dtype=torch.float32) / 3.0)
            .reshape(2, 64)
            .to(torch.float16)
        )
        idx = torch.zeros(2, 64, dtype=torch.int64)
        ref = dst.scatter_reduce(0, idx, src, reduce="sum")
        got = torch.compile(
            lambda d, i, s: d.scatter_reduce(0, i, s, reduce="sum"),
            dynamic=True,
        )(dst.to(DEVICE), idx.to(DEVICE), src.to(DEVICE)).cpu()
        torch.testing.assert_close(got, ref, atol=_TOL_F16, rtol=_TOL_F16)


# ---------------------------------------------------------------------------
# Additional indirect-write coverage
# ---------------------------------------------------------------------------
# Each test earns its place by passing (a regression guard) or by pinning one
# root cause once. Sweeps over rank, dtype or reduce mode that fail identically
# were cut: the canary below stands in for them, and the cases that fail before
# reaching their values (NaN/Inf fills, bf16 subnormals) were dropped with them.
# Compiled-only tests drop the eager row because the eager kernel is already
# pinned by an earlier class (scatter.src_out, scatter.value_out, put_, ...).

_COMPILED_ONLY = pytest.mark.parametrize("execution_mode", ["compiled"])


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestScatterEdgeCasesEagerCompile:
    """Tensor-src scatter edge cases: zero-volume, strided, empty and single-element operands."""

    @_COMPILED_ONLY
    def test_scatter_zero_volume_inner_dim(self, execution_mode):
        """Zero-volume inner dimension scatter — shape (8, 0, 128) must be a safe no-op.

        Model shape: Granite-3.3-8B (kv_heads=8, head_dim=128).
        """
        self_t = torch.zeros(8, 0, 128, dtype=torch.bfloat16)
        src_t = torch.zeros(4, 0, 128, dtype=torch.bfloat16)
        idx_t = torch.zeros(4, 0, 128, dtype=torch.int64)

        def fn(dest, index, source):
            return dest.scatter(0, index, source)

        compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_EXACT)

    @_COMPILED_ONLY
    def test_scatter_transposed_source_strided_index(self, execution_mode):
        """Transposed source + strided index into a step-2 strided destination view.

        Synthetic KV-cache-like shape (8, 128). The compiled path is rejected
        because slice_scatter with a non-unit step has no SliceView mapping
        (#4927). This is the one canary for that root cause: other tests that hit
        the same step-N rejection were cut.
        """
        _xfail_existing(execution_mode, compiled=_SLICE_SCATTER_STEP)
        base_dest = torch.zeros(16, 128, dtype=torch.bfloat16)
        src_t = torch.randn(128, 8, dtype=torch.bfloat16).t()
        idx_base = torch.empty((20, 128), dtype=torch.int64)
        idx_t = idx_base[2:18:2, :]
        for col in range(128):
            idx_t[:, col] = torch.randperm(8)

        def fn(base, index, source):
            out = base.clone()
            out[::2, :].scatter_(0, index, source)
            return out

        compare_mode(execution_mode, fn, base_dest, idx_t, src_t, **_EXACT)

    @_COMPILED_ONLY
    @pytest.mark.parametrize("dim", [0, 1])
    def test_scatter_empty_row_index(self, execution_mode, dim):
        """Zero-element index and source — safe no-op, dest returned unchanged.

        Model shape: Ministral-3-14B (kv_heads=8, head_dim=128).
        dim=0: src/index (0, 128); dim=1: src/index (8, 0).
        """
        self_t = torch.randn(8, 128, dtype=torch.bfloat16)
        shape = (0, 128) if dim == 0 else (8, 0)
        src_t = torch.randn(*shape, dtype=torch.bfloat16)
        idx_t = torch.zeros(*shape, dtype=torch.int64)

        def fn(dest, index, source):
            return dest.scatter(dim, index, source)

        compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_EXACT)

    @_COMPILED_ONLY
    def test_scatter_1d_single_element_source(self, execution_mode):
        """Single-element scatter into a 1D dest — index and source both have shape (1,).

        Model shape: Granite-3.3-8B (head_dim=128). Compile raises
        ``KeyError: arg1_1`` (#7306) while generating the SDSC, after layout
        alignment has passed. This is not #4637 (``KeyError: tmp0``, raised
        earlier in alignment).
        """
        _xfail_existing(execution_mode, compiled=_SCATTER_KEYERROR)
        self_t = torch.zeros(128, dtype=torch.float32)
        src_t = torch.randn(1, dtype=torch.float32)
        idx_t = torch.randint(0, 128, (1,), dtype=torch.int64)

        def fn(dest, index, source):
            return dest.scatter(0, index, source)

        compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_EXACT)


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestScatterHighRankCompile:
    """4D scatter on KV-cache geometry."""

    @_COMPILED_ONLY
    def test_scatter_4d_outofplace_attention_logits(self, execution_mode):
        """4D out-of-place scatter on (batch, kv_heads, seq, head_dim) attention geometry.

        Model shape: Gemma-4-12B (kv_heads=10, head_dim=128). The in-place 4D, 5D and
        6D variants fail the same way and were cut. Compile crashes dbo-opt (#6574).
        """
        _xfail_existing(execution_mode, compiled=_DBO_OPT_SCATTER)
        self_t = torch.zeros(2, 10, 16, 128, dtype=torch.bfloat16)
        src_t = torch.randn(2, 10, 4, 128, dtype=torch.bfloat16)
        seq_idx = torch.randperm(16, dtype=torch.int64)[:4]
        idx_t = seq_idx.view(1, 1, 4, 1).expand(2, 10, 4, 128)

        def fn(dest, index, source):
            return dest.scatter(2, index, source)

        compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_EXACT)


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestScatterAddShapesCompile:
    """scatter_add: a storage-offset view and a 4D KV-cache geometry."""

    @_COMPILED_ONLY
    def test_scatter_add_nonzero_storage_offset(self, execution_mode):
        """Non-zero storage_offset on self, index, and src simultaneously.

        Synthetic KV-cache-like shape (16, 256). Compile is rejected: the graph has
        3 inputs but 4 real inputs (#6707). The same rejection hit index_add_ and
        index_reduce_ on offset views, so those tests were cut.
        """
        _xfail_existing(execution_mode, compiled=_SHARDING_INPUT_COUNT)
        base_self = torch.zeros(32, 256, dtype=torch.bfloat16)
        base_src = torch.randn(32, 256, dtype=torch.bfloat16)
        base_idx = torch.randint(0, 16, (32, 256), dtype=torch.int64)

        def fn(dest_base, index_base, source_base):
            out = dest_base.clone()
            index = index_base.narrow(0, 2, 16)
            source = source_base.narrow(0, 4, 16)
            dest = out.narrow(0, 8, 16)
            assert dest.storage_offset() > 0
            assert index.storage_offset() > 0
            assert source.storage_offset() > 0
            dest.scatter_add_(0, index, source)
            return out

        compare_mode(execution_mode, fn, base_self, base_idx, base_src, **_BF16_LOOSE)

    @_COMPILED_ONLY
    @pytest.mark.parametrize("form", ["out_of_place", "in_place"])
    def test_scatter_add_4d(self, execution_mode, form):
        """4D scatter_add on (batch, kv_heads, seq, head_dim), out-of-place and in-place.

        Model shape: Gemma-4-12B (kv_heads=10, head_dim=128). The 5D and 6D variants
        fail the same way and were cut. Compile crashes dbo-opt (#6574). Each form is
        its own test so a fix that covers only one form is visible.
        """
        _xfail_existing(execution_mode, compiled=_DBO_OPT_SCATTER)
        self_t = torch.zeros(2, 10, 8, 128, dtype=torch.bfloat16)
        src_t = torch.randn(2, 10, 4, 128, dtype=torch.bfloat16)
        idx_t = torch.randint(0, 8, (2, 10, 4, 128), dtype=torch.int64)

        def fn_oop(dest, index, source):
            return torch.scatter_add(dest, 2, index, source)

        def fn_ip(dest, index, source):
            out = dest.clone()
            out.scatter_add_(2, index, source)
            return out

        fn = fn_oop if form == "out_of_place" else fn_ip
        compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_BF16_TIGHT)


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestScatterReduceSumCompile:
    """scatter_reduce(sum) with non-finite values."""

    @_COMPILED_ONLY
    def test_scatter_reduce_sum_nan_inf(self, execution_mode):
        """NaN and Inf propagation through scatter_reduce(sum).

        Model shape: Ministral-3-14B (kv_heads=8, head_dim=128). Compile crashes
        dbo-opt (#4409) before any value is compared, so NaN/Inf propagation is
        untested until that is fixed. The other reduce modes and the dynamic-shape
        variant fail earlier on the mutating fallback and were cut.
        """
        _xfail_existing(execution_mode, compiled=_DBO_OPT_SCATTER_REDUCE)
        self_t = torch.zeros(8, 128, dtype=torch.float32)
        src_t = torch.ones(4, 128, dtype=torch.float32)
        src_t[0, 0] = float("nan")
        src_t[1, 1] = float("inf")
        idx_t = torch.tensor(
            [[0] * 128, [1] * 128, [2] * 128, [3] * 128], dtype=torch.int64
        )

        def fn(dest, index, source):
            return dest.scatter_reduce(
                0, index, source, reduce="sum", include_self=True
            )

        compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_EXACT)


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestIndexAddEagerCompile:
    """index_add / index_add_: high-rank KV-cache geometries and channels-last layout."""

    def test_index_add_5d_both(self, execution_mode):
        """5D index_add on (batch, layers, kv_heads, seq, head_dim) — both OOP and IP.

        Model shape: Granite-3.3-8B (kv_heads=8, head_dim=128). Eager is rejected
        because aten::index_add.out is not registered (#3507); compile matches CPU.
        """
        _xfail_existing(execution_mode, eager=_INDEX_ADD_EAGER)
        self_t = torch.zeros(2, 4, 8, 8, 128, dtype=torch.bfloat16)
        src_t = torch.randn(2, 4, 8, 4, 128, dtype=torch.bfloat16)
        idx_t = torch.randperm(8, dtype=torch.int64)[:4]

        def fn_oop(dest, index, source):
            return torch.index_add(dest, 3, index, source)

        def fn_ip(dest, index, source):
            out = dest.clone()
            out.index_add_(3, index, source)
            return out

        for fn in (fn_oop, fn_ip):
            compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_BF16_TIGHT)

    def test_index_add_6d_both(self, execution_mode):
        """6D index_add on expert-layer-KV-cache geometry — both OOP and IP.

        Model shape: Granite-3.3-8B (kv_heads=8, head_dim=128, bf16 equiv).
        """
        _xfail_existing(execution_mode, eager=_INDEX_ADD_EAGER)
        self_t = torch.zeros(2, 2, 2, 8, 4, 128, dtype=torch.bfloat16)
        src_t = torch.randn(2, 2, 2, 8, 2, 128, dtype=torch.bfloat16)
        idx_t = torch.randperm(4, dtype=torch.int64)[:2]

        def fn_oop(dest, index, source):
            return torch.index_add(dest, 4, index, source)

        def fn_ip(dest, index, source):
            out = dest.clone()
            out.index_add_(4, index, source)
            return out

        for fn in (fn_oop, fn_ip):
            compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_BF16_TIGHT)

    def test_index_add_channels_last_4d(self, execution_mode):
        """channels-last 4D tensor index_add along channel dimension (dim=1).

        Model shape: Gemma-4-12B (kv_heads=10, head_dim=128) — channels=kv_heads=10.
        """
        self_t = torch.zeros(2, 10, 8, 16, dtype=torch.float32).to(
            memory_format=torch.channels_last
        )
        src_shape = list(self_t.shape)
        src_shape[1] = 4
        src_t = torch.randn(*src_shape, dtype=torch.float32).to(
            memory_format=torch.channels_last
        )
        idx_t = torch.randperm(10)[:4]

        def fn(dest, index, source):
            return torch.index_add(dest, 1, index, source)

        compare_mode(
            execution_mode, fn, self_t, idx_t, src_t, atol=_TOL_F32, rtol=_TOL_F32
        )


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestIndexSelectDynamicEagerCompile:
    """index_select with a varying index length."""

    def test_index_select_dynamic_index_length(self, execution_mode):
        """Dynamic index length — correctness of index_select across three index sizes.

        Model shape: Gemma-4-12B (kv_heads=10, head_dim=128).
        Calls the same function with index tensors of different lengths
        (K=2, 5, 10) and checks each result against CPU. index_select moves data,
        so the comparison is bit-exact. It does not check how often the graph is
        recompiled.
        """
        x = torch.randn(10, 128, dtype=torch.bfloat16)

        def fn(source, index):
            return torch.index_select(source, 0, index)

        compiled_fn = torch.compile(fn) if execution_mode == "compiled" else None
        for k in (2, 5, 10):
            idx_t = torch.randperm(10)[:k]
            if compiled_fn is None:
                compare_mode(execution_mode, fn, x, idx_t, **_EXACT)
            else:
                result = compiled_fn(x.to(DEVICE), idx_t.to(DEVICE))
                torch.testing.assert_close(result.cpu(), fn(x, idx_t), **_EXACT)


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestMaskedScatterEagerCompile:
    """masked_scatter / masked_scatter_: the element-level mask rejection and the zero-volume no-op."""

    def test_masked_scatter_4d_inplace(self, execution_mode):
        """4D in-place masked_scatter_ with a random element-level mask.

        Model shape: Granite-3.3-8B (kv_heads=8, head_dim=128). Rejected in eager and
        compiled because the mask does not broadcast along the last dim (#4437). Every
        other rank and every dense, scalar and non-contiguous variant is rejected the
        same way, so this one test is the canary and the rest were cut.
        """
        _xfail_existing(
            execution_mode,
            eager=_MASKED_SCATTER,
            compiled=_MASKED_SCATTER,
        )
        torch.manual_seed(5)
        self_t = torch.zeros(2, 8, 8, 128, dtype=torch.bfloat16)
        mask = torch.rand(2, 8, 8, 128) > 0.75
        src_t = torch.randn(int(mask.sum().item()), dtype=torch.bfloat16)

        def fn(dest, m, source):
            out = dest.clone()
            out.masked_scatter_(m, source)
            return out

        compare_mode(execution_mode, fn, self_t, mask, src_t, **_EXACT)

    def test_masked_scatter_zero_volume(self, execution_mode):
        """Zero-volume destination with an empty source must be a safe no-op.

        An empty mask has zero True positions, so the call should return dest
        unchanged. It is rejected like the element-level case (#4437), which makes
        this a real gap: a no-op that should not need the row-broadcast mask.
        """
        _xfail_existing(
            execution_mode,
            eager=_MASKED_SCATTER,
            compiled=_MASKED_SCATTER,
        )
        dest = torch.randn(5, 0, 5, dtype=torch.float32)
        mask = torch.zeros(5, 0, 5, dtype=torch.bool)
        src = torch.empty(0, dtype=torch.float32)

        def fn(d, m, s):
            return torch.masked_scatter(d, m, s)

        compare_mode(execution_mode, fn, dest, mask, src, **_EXACT)


# Unique-index index_reduce_ cases not covered by TestIndexReduceEagerCompile
# (bf16 / fp32 data, int32 index). Repeated indices are pinned once, with #6638,
# in TestIndexReduceEagerCompile, so they are not repeated here.
_INDEX_REDUCE_UNIQUE_CASES = (
    pytest.param(
        torch.bfloat16, "mean", torch.int32, _BF16_LOOSE, id="bf16-mean-int32"
    ),
    pytest.param(torch.bfloat16, "amax", torch.int64, _EXACT, id="bf16-amax-int64"),
    pytest.param(torch.float32, "amin", torch.int64, _EXACT, id="fp32-amin-int64"),
)
_INDEX_REDUCE_RANK_MODES = ("mean", "amax")


# NOTE: these tests keep explicit per-test seeds instead of a class-wide fixture,
# matching TestIndexReduceEagerCompile.
@_IGNORE_FALLBACK_WARNING
class TestIndexReduceShapesEagerCompile:
    """index_reduce / index_reduce_ with unique indices: dtypes, high-rank geometries, views."""

    @pytest.mark.parametrize(
        "dtype, reduce_mode, index_dtype, tol", _INDEX_REDUCE_UNIQUE_CASES
    )
    def test_index_reduce_dtype_and_index_variants(
        self, execution_mode, dtype, reduce_mode, index_dtype, tol
    ):
        """index_reduce on dim=0 with unique indices across data and index dtypes."""
        torch.manual_seed(0)
        dest = torch.rand(8, 128, dtype=dtype) + 0.5
        source = torch.rand(4, 128, dtype=dtype) + 0.5
        index = torch.tensor([0, 2, 4, 6], dtype=index_dtype)

        def fn(d, i, s):
            return d.index_reduce(0, i, s, reduce=reduce_mode, include_self=True)

        compare_mode(execution_mode, fn, dest, index, source, **tol)

    @pytest.mark.parametrize("reduce_mode", _INDEX_REDUCE_RANK_MODES)
    def test_index_reduce_4d_both(self, execution_mode, reduce_mode):
        """4D index_reduce on (batch, kv_heads, seq, head_dim) — both OOP and IP.

        Model shape: Gemma-4-26B (kv_heads=16, head_dim=256).
        """
        torch.manual_seed(0)
        dest = torch.rand(2, 16, 8, 256, dtype=torch.float32) + 0.5
        src = torch.rand(2, 16, 4, 256, dtype=torch.float32) + 0.5
        idx = torch.randperm(8, dtype=torch.int64)[:4]
        self._check_oop_and_ip(execution_mode, 2, reduce_mode, dest, idx, src)

    @pytest.mark.parametrize("reduce_mode", _INDEX_REDUCE_RANK_MODES)
    def test_index_reduce_5d_both(self, execution_mode, reduce_mode):
        """5D index_reduce on (batch, layers, kv_heads, seq, head_dim) — both OOP and IP.

        Model shape: Gemma-4-12B (kv_heads=10, head_dim=128).
        """
        torch.manual_seed(0)
        dest = torch.rand(2, 4, 10, 8, 128, dtype=torch.float32) + 0.5
        src = torch.rand(2, 4, 10, 4, 128, dtype=torch.float32) + 0.5
        idx = torch.randperm(8, dtype=torch.int64)[:4]
        self._check_oop_and_ip(execution_mode, 3, reduce_mode, dest, idx, src)

    @pytest.mark.parametrize("reduce_mode", _INDEX_REDUCE_RANK_MODES)
    def test_index_reduce_6d_both(self, execution_mode, reduce_mode):
        """6D index_reduce on expert-layer-KV-cache geometry — both OOP and IP.

        Model shape: Ministral-3-14B (kv_heads=8, head_dim=128).
        """
        torch.manual_seed(0)
        dest = torch.rand(2, 2, 2, 8, 4, 128, dtype=torch.float32) + 0.5
        src = torch.rand(2, 2, 2, 8, 2, 128, dtype=torch.float32) + 0.5
        idx = torch.randperm(4, dtype=torch.int64)[:2]
        self._check_oop_and_ip(execution_mode, 4, reduce_mode, dest, idx, src)

    @staticmethod
    def _check_oop_and_ip(execution_mode, dim, reduce_mode, dest, idx, src):
        def fn_oop(d, i, s):
            return d.index_reduce(dim, i, s, reduce=reduce_mode, include_self=True)

        def fn_ip(d, i, s):
            out = d.clone()
            out.index_reduce_(dim, i, s, reduce=reduce_mode, include_self=True)
            return out

        for fn in (fn_oop, fn_ip):
            compare_mode(
                execution_mode, fn, dest, idx, src, atol=_TOL_F32, rtol=_TOL_F32
            )

    def test_index_reduce_noncontig_source(self, execution_mode):
        """Non-contiguous (transposed) source with unique indices matches CPU.

        Model shape: Granite-4.1-20B (kv_heads=8, head_dim=128) — transposed (128, 4) → (4, 128).
        The earlier version also used a repeated index and cited #4932; the wrong
        values it saw come from the repeated index (#6638, pinned in
        TestIndexReduceEagerCompile), not from the strides.
        """
        torch.manual_seed(0)
        dest = torch.rand(8, 128, dtype=torch.bfloat16) + 0.5
        src = (torch.rand(128, 4, dtype=torch.bfloat16) + 0.5).t()
        assert not src.is_contiguous()
        idx = torch.tensor([0, 2, 4, 6], dtype=torch.int64)

        def fn(d, i, s):
            out = d.clone()
            out.index_reduce_(0, i, s, reduce="amax", include_self=True)
            return out

        compare_mode(execution_mode, fn, dest, idx, src, **_EXACT)

    def test_index_reduce_sliced_view_dest(self, execution_mode):
        """index_reduce_ on a sliced view with a non-zero storage offset.

        Model shape: Granite-4.1-20B (kv_heads=8, head_dim=128) — (batch=2, 11, head_dim=128).
        Mirrors the upstream TorchInductor regression (issue #144846): x_base[:, 3:, :].
        Eager and compiled fail OpSpec validation (#6210). The other reduce modes and the
        narrow() variant fail the same way (or hit #6707) and were cut.
        """
        _xfail_existing(
            execution_mode, eager=_OPSPEC_SLICED_VIEW, compiled=_OPSPEC_SLICED_VIEW
        )
        torch.manual_seed(0)
        x_base = torch.rand(2, 11, 128, dtype=torch.bfloat16) + 0.5
        idx = torch.randperm(8, dtype=torch.int64)[:4]
        source = torch.rand(2, 4, 128, dtype=torch.bfloat16) + 0.5

        def fn(base, i, s):
            out = base.clone()
            out[:, 3:, :].index_reduce_(1, i, s, reduce="amax", include_self=True)
            return out

        compare_mode(execution_mode, fn, x_base, idx, source, **_EXACT)


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestIndexPutShapesEagerCompile:
    """index_put / index_put_ and slice assignment."""

    @_COMPILED_ONLY
    def test_index_put_half_format_heavy_collision(self, execution_mode):
        """5000 fp16 accumulate updates collide on 8 rows (625 updates per row).

        Compile keeps one update per row instead of accumulating them (#4411).
        bf16 fails the same way and was cut.
        """
        _xfail_existing(execution_mode, compiled=_INDEX_PUT_COLLISION_COMPILED)
        num_bins, updates_per_bin = (8, 625)
        num_updates = num_bins * updates_per_bin
        self_t = torch.zeros(num_bins, 128, dtype=torch.float16)
        idx_t = torch.arange(num_updates, dtype=torch.int64) % num_bins
        vals = torch.ones(num_updates, 128, dtype=torch.float16)

        def fn(dest, index, values):
            out = dest.clone()
            out.index_put_((index,), values, accumulate=True)
            return out

        compare_mode(execution_mode, fn, self_t, idx_t, vals, **_EXACT)

    def test_full_tensor_slice_assignment(self, execution_mode):
        """Full-tensor slice assignment out[:] = v — broadcasts a filled tensor to all positions.

        Synthetic (16, 256) tensor. This is not an index_put test: index_put_((), v)
        is the semantic equivalent but crashes with an internal assert on CPU in
        PyTorch 2.13 (IndexKernelUtils.h:8). It validates the slice-assignment path.
        """
        self_t = torch.zeros(16, 256, dtype=torch.bfloat16)
        vals = torch.ones(16, 256, dtype=torch.bfloat16) * 7.0

        def fn(dest, v):
            out = dest.clone()
            out[:] = v
            return out

        compare_mode(execution_mode, fn, self_t, vals, **_EXACT)

    @pytest.mark.parametrize("form", ["out_of_place", "in_place"])
    def test_index_put_4d(self, execution_mode, form):
        """4D index_put on (batch, kv_heads, seq, head_dim), out-of-place and in-place.

        Model shape: Granite-4.1-20B (kv_heads=8, head_dim=128). Eager is rejected
        (aten::_index_put_impl_ is not registered, #692); compile fails in dbo-opt
        because three index tensors are not supported (#7310). The 6D variant fails
        the same way and was cut.
        Each form is its own test so a fix that covers only one form is visible.
        """
        # TODO: ISSUE https://github.com/torch-spyre/torch-spyre/issues/7310
        # Multi-index index_put is a missing feature: when it is supported the compiled
        # cases become positive tests and the compiled= rejection is dropped.
        _xfail_existing(
            execution_mode,
            eager=_INDEX_PUT_EAGER,
            compiled=_DBO_OPT_INDEX_PUT_MULTI_INDEX,
        )
        self_t = torch.zeros(2, 8, 8, 128, dtype=torch.bfloat16)
        n = 4
        flat = torch.randperm(2 * 8 * 8, dtype=torch.int64)[:n]
        i0 = flat // (8 * 8)
        i1 = flat // 8 % 8
        i2 = flat % 8
        vals = torch.randn(n, 128, dtype=torch.bfloat16)

        def fn_oop(dest, a, b, c, v):
            return torch.index_put(dest, (a, b, c), v, accumulate=False)

        def fn_ip(dest, a, b, c, v):
            out = dest.clone()
            out.index_put_((a, b, c), v, accumulate=False)
            return out

        fn = fn_oop if form == "out_of_place" else fn_ip
        compare_mode(execution_mode, fn, self_t, i0, i1, i2, vals, **_EXACT)

    @_COMPILED_ONLY
    def test_index_put_sparse_3d_bool_mask_transposed(self, execution_mode):
        """Sparse 3D boolean mask on a transposed (non-contiguous) tensor.

        Model shape: Ministral-3-14B (kv_heads=8, seq=4, head_dim=128). Compile lowers a
        boolean-mask index_put_ to aten.index_put_, a mutating fallback with no Spyre
        kernel (#692).
        """
        _xfail_existing(execution_mode, compiled=_INDEX_PUT_MUTATING_FALLBACK)
        base = torch.zeros(4, 8, 128, dtype=torch.bfloat16)
        dest_t = base.transpose(0, 1)
        mask = torch.rand(8, 4, 128) > 0.85
        vals = torch.randn(int(mask.sum().item()), dtype=torch.bfloat16)

        def fn(dest, m, v):
            out = dest.clone()
            out.index_put_((m,), v, accumulate=False)
            return out

        compare_mode(execution_mode, fn, dest_t, mask, vals, **_EXACT)


@_IGNORE_FALLBACK_WARNING
@pytest.mark.usefixtures("seed0")
class TestIndexCopyEagerCompile:
    """index_copy / index_copy_: non-contiguous 5D destination, zero-volume trailing dim and 6D geometry."""

    def test_index_copy_5d_noncontiguous_strided(self, execution_mode):
        """Non-contiguous 5D transposed destination — strided DMA coordinate correctness.

        Model shape: Granite-3.3-8B (batch=2, kv_heads=8, layers=4, seq=4, head_dim=128).
        Eager re-enters the compiled kernel and fails (#6587); compile matches CPU.
        """
        _xfail_existing(execution_mode, eager=_INDEX_COPY_REENTRY)
        base = torch.zeros(2, 8, 4, 4, 128, dtype=torch.bfloat16)
        dest_t = base.transpose(1, 3)
        src_shape = list(dest_t.shape)
        src_shape[2] = 2
        src_t = torch.randn(*src_shape, dtype=torch.bfloat16)
        idx_t = torch.tensor([0, 3], dtype=torch.int64)

        def fn(dest, index, source):
            out = dest.clone()
            out.index_copy_(2, index, source)
            return out

        compare_mode(execution_mode, fn, dest_t, idx_t, src_t, **_EXACT)

    def test_index_copy_zero_volume_trailing_dim(self, execution_mode):
        """Zero-volume trailing dimension — index_copy must be a safe no-op.

        Model shape: Ministral-3-14B (kv_heads=8, seq=4, head_dim=0 zero-volume).
        """
        self_t = torch.zeros(8, 4, 0, dtype=torch.bfloat16)
        src_t = torch.zeros(8, 2, 0, dtype=torch.bfloat16)
        idx_t = torch.tensor([1, 3], dtype=torch.int64)

        def fn(dest, index, source):
            out = dest.clone()
            out.index_copy_(1, index, source)
            return out

        compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_EXACT)

    def test_index_copy_6d_both(self, execution_mode):
        """6D index_copy on expert-layer-KV-cache geometry — both OOP and IP.

        Model shape: Ministral-3-14B (kv_heads=8, head_dim=128).
        """
        self_t = torch.zeros(2, 2, 2, 8, 4, 128, dtype=torch.bfloat16)
        src_t = torch.randn(2, 2, 2, 8, 2, 128, dtype=torch.bfloat16)
        idx_t = torch.randperm(4, dtype=torch.int64)[:2]

        def fn_oop(dest, index, source):
            return torch.index_copy(dest, 4, index, source)

        def fn_ip(dest, index, source):
            out = dest.clone()
            out.index_copy_(4, index, source)
            return out

        for fn in (fn_oop, fn_ip):
            compare_mode(execution_mode, fn, self_t, idx_t, src_t, **_EXACT)


# int32 elements per stick, from the device layout rather than hardcoded.
_STICK = SpyreTensorLayout([1], torch.int32).elems_per_stick()


def _token_ids(Tq):
    """[Tq, 1, _STICK] int32 value: row t holds t, broadcast over the index's K dim."""
    return (
        torch.arange(Tq, dtype=torch.int32)
        .view(Tq, 1, 1)
        .expand(Tq, 1, _STICK)
        .contiguous()
    )


def _router_dest_rows(Tq, E, K, seed=0):
    """[Tq, K] int32 destination rows, unique: expert e's j-th token is row e*Tq + j.

    The rows must be unique: index_put with repeated indices has no defined
    winner, and the scatter's entry dims are split across cores on that basis.
    """
    g = torch.Generator().manual_seed(seed)
    sel = torch.rand(Tq, E, generator=g).topk(K, dim=1).indices
    picked = torch.zeros(Tq, E, dtype=torch.bool)
    picked.scatter_(1, sel, True)
    slot = (picked.cumsum(0) - 1).gather(1, sel)
    return (sel * Tq + slot).to(torch.int32)


def _assert_one_scatter_unmaterialized_source(fn, src, addr, Tq):
    """Check fn compiles to a single scatter reading the [Tq, 1, _STICK] value
    in place.

    Values alone would not catch a regression that materializes the source
    broadcast over the index's last dim (a [Tq*K, _STICK] copy) before
    scattering it: the result is the same, only slower.

    The kernel also holds the destination's int32 torch.full, which runs on
    the device since #7106 (a broadcast identity plus copies of the filled
    buffer). Those ops have no indirect access, so the scatter is the one op
    with an indirect output.
    """
    torch._dynamo.reset()
    with capture_op_specs() as captured:
        torch.compile(fn, dynamic=False)(src, addr)
    torch._dynamo.reset()
    assert len(captured) == 1, f"expected one kernel, got {len(captured)}"
    specs = flatten_op_specs(captured)
    assert all(s.op == "identity" for s in specs), [s.op for s in specs]
    scatters = [s for s in specs if op_spec_has_indirect_output(s)]
    assert len(scatters) == 1, f"expected one scatter, got {len(scatters)}"
    (spec,) = scatters
    for other in specs:
        if other is not spec:
            assert not any(arg_has_indirect_access(a) for a in other.args), (
                "only the scatter should access memory indirectly"
            )
    # Arg order: index, value, output.
    value = spec.args[1]
    assert value.is_input and not arg_has_indirect_access(value)
    value_elems = math.prod(value.device_size)
    assert value_elems == Tq * _STICK, (
        f"value read as {list(value.device_size)} ({value_elems} elements), "
        f"expected the unbroadcast [Tq, 1, _STICK] ({Tq * _STICK} elements)"
    )


class TestIndexPut2DIndexBroadcastValue:
    """index_put with a 2-D index and a value broadcast over the index's last dim.

    The sparse MoE router's per-expert token lists (RFC #5979, step A17b): one
    scatter writes token t's id to each of its K expert rows, reading a single
    [Tq, 1, 32] value with scale -1 instead of a materialized [Tq*K, 32] source.
    Covers the four failures of issue #6719: the scatter's layout taking the
    rank of its iteration space, the source dropping the broadcast dim in the
    SDSC, only the first stick of an index row wider than one stick being
    converted to addresses, and a work division that splits two index-entry
    dims being rejected as two reduction splits.
    """

    @pytest.mark.parametrize("stick_on_tq", [True, False], ids=["stick_tq", "stick_k"])
    @pytest.mark.parametrize(
        "Tq,E,K", [(64, 4, 2), (512, 16, 8), (1024, 32, 8), (2048, 64, 8)]
    )
    def test_router_token_lists(self, Tq, E, K, stick_on_tq, patch_sencores):
        """[Tq, K] index, stick on Tq (as topk emits it) or on K.

        At the small shapes Tq has fewer index sticks than there are cores, so
        at chip-max work division splits both entry dims, Tq and K; at 1 core
        nothing is split.
        """
        addr = _router_dest_rows(Tq, E, K)
        src = _token_ids(Tq)

        def fn(src, addr):
            dest = torch.full(
                (E * Tq, _STICK), Tq, dtype=torch.int32, device=src.device
            )
            return dest.index_put((addr,), src)

        ref = fn(src, addr)
        layout = (
            SpyreTensorLayout([Tq, K], [K, 1], torch.int32, [1, 0])
            if stick_on_tq
            else None
        )
        addr_dev = addr.to(DEVICE, device_layout=layout) if layout else addr.to(DEVICE)
        got = torch.compile(fn, dynamic=False)(src.to(DEVICE), addr_dev).cpu()
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
        _assert_one_scatter_unmaterialized_source(fn, src.to(DEVICE), addr_dev, Tq)

    def test_work_div_hint_splits_both_entry_dims(self):
        """A work_div hint splitting both entry dims, Tq and K, is accepted.

        Neither appears in the destination's coordinates, but each entry writes
        its own row, so they are not reductions: the hint is not rejected as
        two reduction splits.
        """
        import torch_spyre._inductor.wsr.propagate_named_dims as _pnd
        from torch_spyre._inductor import config, spyre_hint

        Tq, E, K = 512, 16, 8
        addr = _router_dest_rows(Tq, E, K)
        src = _token_ids(Tq)

        def fn(src, addr):
            dest = torch.full(
                (E * Tq, _STICK), Tq, dtype=torch.int32, device=src.device
            )
            with spyre_hint(work_div={"Tq": 16, "K": 2}):
                return dest.index_put((addr,), src)

        ref = fn(src, addr)
        # Stick on Tq: K is not a stick dim, so it can be split.
        layout = SpyreTensorLayout([Tq, K], [K, 1], torch.int32, [1, 0])
        addr_dev = addr.to(DEVICE, device_layout=layout)
        _pnd.reset()
        try:
            _pnd.declare_tensor_dim("Tq", Tq)
            _pnd.declare_tensor_dim("K", K)
            _pnd.name_tensor_dims(addr_dev, ["Tq", "K"])
            torch._dynamo.reset()
            with (
                config.patch({"sencores": 32}),
                torch._inductor.config.patch({"force_disable_caches": True}),
            ):
                got = torch.compile(fn, dynamic=False)(src.to(DEVICE), addr_dev)
        finally:
            _pnd.reset()
            torch._dynamo.reset()
        torch.testing.assert_close(got.cpu(), ref, atol=0, rtol=0)

    @pytest.mark.parametrize("Tq,E", [(512, 16), (256, 64), (512, 64)])
    def test_index_row_spans_sticks(self, Tq, E, patch_sencores):
        """[Tq, E] index, stick on E: E=64 rows span two index sticks."""
        g = torch.Generator().manual_seed(0)
        addr = torch.randperm(Tq * E, generator=g).to(torch.int32).view(Tq, E)
        src = _token_ids(Tq)

        def fn(src, addr):
            dest = torch.full(
                (Tq * E, _STICK), -1, dtype=torch.int32, device=src.device
            )
            return dest.index_put((addr,), src)

        ref = fn(src, addr)
        got = torch.compile(fn, dynamic=False)(src.to(DEVICE), addr.to(DEVICE)).cpu()
        torch.testing.assert_close(got, ref, atol=0, rtol=0)
        _assert_one_scatter_unmaterialized_source(
            fn, src.to(DEVICE), addr.to(DEVICE), Tq
        )
