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

"""Dynamic-batch validation for matmul-family ops inside ``for_each_tile``.

Each op runs inside a ``for_each_tile`` loop over dim 0 (the batch dim), one tile
of ``granularity`` rows per step, stitched along output dim 0. Under
``torch.compile`` the loop is one device loop in one compiled program; its trip
count ``rows // granularity`` is bound at every launch from the tensor's current
size.

Tests 1-26 cover matmul-family ops (matmul, bmm, einsum, linear, baddbmm,
attention) with broadcasting, transposes, chained ops and shape arithmetic. Tests
27-35 cover ``_grouped_mm``, ``_scaled_mm``, the Spyre FP8 ops, ``avg_pool2d``,
``triu`` and ``spyre.sliding_window_attention``. ``torch.cat`` over declared
tensors is covered in ``tests/inductor/test_dynamic_reservation_compile.py``.

Every test follows the same steps:

1. Create the data on the CPU at ``max`` rows.
2. Move it with ``x.to("spyre", dynamic={0: {min, max, granularity}})``, which
   reserves the buffer at ``max`` so ``resize_`` inside the range never
   recompiles. Only dim 0 is declared dynamic.
3. Restate the range in the trace with three ``torch._check`` lines.
4. Run the op in ``for_each_tile`` and compile once (no ``dynamic=False``).
5. For seven sizes (a middle one first, then max, min and four more middle ones):
   ``resize_``, run on Spyre and compare with the CPU result.
6. Assert ``counters["stats"]["unique_graphs"] == 1``.

``ref`` is the op on the whole tensors (what the CPU computes); ``body`` is one
loop step on a tile. They are the same op, except where the op cannot be tiled
as written (tests 13 and 24); those tests say what they do instead.

Range rules (checked at import by ``_validate_all``): ``min`` and ``max`` are
multiples of the granularity; ``min`` is at least two tiles (one tile recompiles
on a PyTorch contiguity guard); ``max <= MAX_LOOP_STEPS * granularity``;
``MIN_ROWS <= min < max <= MAX_ROWS`` and ``max % min == 0``; at least
``MIN_INTERIOR_SIZES`` multiples of the granularity lie strictly between them.

Notes: Only fp16 and bf16 are used. Weights and biases are static and
closed over by the loop body; other batch operands are declared dynamic and tiled
too (``dyn``).

Expected failures: ``xfail(strict=True, raises=...)`` for known bugs;
``@expects_raise`` plus ``pytest.raises(match=...)`` for deliberate refusals.

"""

from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
from torch._dynamo.exc import BackendCompilerFailed
from torch._dynamo.utils import counters
from torch._inductor.exc import InductorError

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor.constants import FP8_E4M3FN_MAX
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.constants import DEVICE_NAME

from inductor.utils_inductor import expects_raise

# Tolerance per dtype (only fp16 and bf16 run on Spyre), against an fp32 CPU
# reference. At 1.0 one fp16 ulp is about 1e-3 and one bf16 ulp about 8e-3, so 2e-2
# is about 20 fp16 ulps and 5e-2 about 6 bf16 ulps. Measured on the card, the worst
# error of every test that reaches a comparison, except the two FP8 matmuls (28 and
# 31), is 0.6 of TOL, so they use ``scale=1``. Tests 19 and 22 are expected failures
# that never reach a comparison; their ``scale=2`` is unmeasured and only matters
# once the bug behind them is fixed (re-measure then).
TOL = {torch.float16: 2e-2, torch.bfloat16: 5e-2}


@pytest.fixture(autouse=True)
def _clean_state():
    """Every test starts with an empty Dynamo cache and empty counters, so the
    graph count means what it says, and with the same random seed."""
    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(0)
    yield


# ---------------------------------------------------------------------------
# Expected refusals, shared by several tests.
# ---------------------------------------------------------------------------


class Refusal(NamedTuple):
    """An exception type and the message the backend refuses with."""

    exc: type
    match: str


def _raises(refusal):
    return pytest.raises(refusal.exc, match=refusal.match)


_EXTERN_READS_LOOP_OUTPUT = r"reads .* which the loop writes, so it cannot be placed"

# TODO(#6779): an extern kernel (baddbmm) reads the per-trip tile copy, which the
# loop writes, and extern kernels run once outside every loop; this loop placement
# refusal is the first error today. Once the loop can place it, the test hits
# #6779 (aten::baddbmm.out not implemented for Spyre backend) next. When both are
# fixed, this becomes a positive test.
BADDBMM_IN_LOOP = Refusal(InductorError, _EXTERN_READS_LOOP_OUTPUT)

# TODO(#7185): the fused attention fallback kernel reads a buffer the loop writes,
# and extern kernels run once outside every loop. When the loop can place it, this
# becomes a positive test.
ATTENTION_IN_LOOP = Refusal(InductorError, _EXTERN_READS_LOOP_OUTPUT)

# TODO(#7304): an identity copy of a declared operand has an iteration space set by
# the declared size and sits outside the loop. When it is supported, this becomes a
# positive test.
IDENTITY_OUTSIDE_LOOP = Refusal(
    InductorError,
    r"does not support: identity .* outside any for_each_tile loop",
)


# ---------------------------------------------------------------------------
# Ranges. A range is the tuple (granularity, min, max); granularity = the tile.
# ---------------------------------------------------------------------------

MIN_ROWS = 8
MAX_ROWS = 32000
MAX_LOOP_STEPS = 32
MIN_INTERIOR_SIZES = 5  # multiples of the granularity strictly between min and max


def _validate(name, rng):
    g, lo, hi = rng
    assert MIN_ROWS <= lo < hi <= MAX_ROWS, name
    assert lo % g == 0 and hi % g == 0, name
    assert lo >= 2 * g, f"{name}: min must be two tiles or more"
    assert hi <= MAX_LOOP_STEPS * g, (
        f"{name}: max exceeds {MAX_LOOP_STEPS} granularities"
    )
    assert hi % lo == 0, f"{name}: max must be divisible by min"
    assert (hi - lo) // g >= MIN_INTERIOR_SIZES + 1, (
        f"{name}: no room for {MIN_INTERIOR_SIZES} values between min and max"
    )


RANGES = {  # row: (granularity, min, max)
    1: (4, 8, 64),
    2: (8, 16, 128),
    3: (6, 12, 96),
    4: (10, 20, 160),
    5: (12, 24, 192),
    6: (14, 28, 224),
    7: (4, 8, 32),
    8: (16, 32, 256),
    9: (18, 36, 288),
    10: (20, 40, 320),
    11: (5, 10, 80),
    12: (22, 44, 352),
    13: (24, 48, 384),
    14: (26, 52, 416),
    15: (4, 12, 48),
    16: (30, 60, 480),
    17: (32, 64, 512),
    18: (7, 14, 112),
    19: (2, 8, 32),
    20: (34, 68, 544),
    21: (2, 8, 40),
    22: (3, 12, 60),
    23: (36, 72, 576),
    24: (42, 84, 672),
    25: (44, 88, 704),
    26: (8, 16, 96),
    # Part 7
    27: (4, 8, 32),
    28: (4, 8, 64),
    29: (8, 16, 128),
    30: (6, 12, 96),
    31: (4, 8, 32),
    32: (4, 8, 32),
    33: (8, 16, 128),
    34: (8, 16, 64),
    35: (4, 8, 32),
}


def _validate_all():
    for row, rng in RANGES.items():
        _validate(f"row {row}", rng)


_validate_all()


def _hi(row):
    """The max rows of a row's range: the size the CPU data is created at."""
    return RANGES[row][2]


def _declaration(rng):
    """The ``dynamic=`` argument of ``.to`` for a range."""
    g, lo, hi = rng
    return {0: {"min": lo, "max": hi, "granularity": g}}


def _sizes(rng):
    """Seven distinct runtime sizes: compile size (a middle one), max, min, then
    the other four middle ones. All are multiples of the granularity."""
    g, lo, hi = rng
    parts = MIN_INTERIOR_SIZES + 1
    mid = [
        lo + g * round(k * ((hi - lo) // g) / parts)
        for k in range(1, MIN_INTERIOR_SIZES + 1)
    ]
    assert len(set(mid)) == MIN_INTERIOR_SIZES and lo < mid[0] and mid[-1] < hi
    sizes = [mid[2], hi, lo, mid[0], mid[4], mid[1], mid[3]]
    assert len(sizes) == 7 and lo in sizes and hi in sizes
    return sizes


def _pin(rows, rng):
    """Restate the declared range inside the trace (three ``torch._check``)."""
    g, lo, hi = rng
    torch._check(rows >= lo)
    torch._check(rows <= hi)
    torch._check(rows % g == 0)


def _t(*shape, dtype, scale=1.0):
    return (torch.randn(*shape) * scale).to(dtype)


# ---------------------------------------------------------------------------
# The loop builder and the shared runner.
# ---------------------------------------------------------------------------


def _build_loop(row, ref, dyn, body=None, post=None):
    """Build the compiled function that runs ``ref``'s op as a tiled loop on Spyre.

    ``ref(*args)``   the op on the whole tensors (only used here as the default
                     ``body``; the CPU side is run by ``_run_dynamic``).
    ``dyn``          indices of the arguments whose dim 0 is declared dynamic.
    ``body(*args)``  the op on one tile: the arguments in ``dyn`` arrive as tiles
                     of ``granularity`` rows, the others as they are (static
                     operands are closed over). Defaults to ``ref``.
    ``post``         shape arithmetic after the loop (tests 13 and 24).

    The tile of step ``i`` is always stitched along output dim 0 (``out_dim=0``).
    The function is compiled once with ``fullgraph=True``.
    """
    rng = RANGES[row]
    g = rng[0]
    body = body or ref

    def loop_fn(*args):
        for i in dyn:
            _pin(args[i].shape[0], rng)

        def step(_carry, tiles):
            full = list(args)
            for i, tile in zip(dyn, tiles):
                full[i] = tile
            return None, body(*full)

        _carry, out = for_each_tile(
            step,
            tuple(args[i] for i in dyn),
            dims=(0,) * len(dyn),
            tile_size=g,
            out_dim=0,
        )
        return post(out, *args) if post else out

    return torch.compile(loop_fn, backend="inductor", fullgraph=True)


def _assert_close(actual, expected, dtype, label, scale=1.0, atol=None):
    """``assert_close`` with the per-dtype tolerance. ``atol`` overrides the
    absolute tolerance (default ``TOL * scale``); ``rtol`` stays ``TOL * scale``."""
    torch.testing.assert_close(
        actual,
        expected,
        atol=(TOL[dtype] * scale if atol is None else atol),
        rtol=TOL[dtype] * scale,
        msg=lambda m: f"spyre <-> cpu mismatch at {label}\n\n{m}\n",
    )


def _run_dynamic(ref, compiled, row, args, dtype, dyn=(0,), scale=1.0, atol=None):
    """Steps 2, 5 and 6 of the header. ``args`` are CPU tensors, the dynamic ones
    created at max rows. ``ref`` runs on the CPU tensors, ``compiled`` on the
    device tensors. The comparison is in fp32: ``ref`` gets the CPU args cast to
    fp32, and the device result is cast to fp32."""
    rng = RANGES[row]
    counters.clear()

    declaration = _declaration(rng)
    dev = [
        a.to(DEVICE_NAME, dynamic=declaration) if i in dyn else a.to(DEVICE_NAME)
        for i, a in enumerate(args)
    ]

    sizes = _sizes(rng)
    for rows in sizes:
        for i in dyn:
            dev[i].resize_((rows, *args[i].shape[1:]))
        cpu_args = [a[: dev[i].shape[0]] if i in dyn else a for i, a in enumerate(args)]
        # fp32 reference: the CPU result in fp16 or bf16 carries its own rounding
        # error, so the tolerance would not measure the device alone.
        expected = ref(*[a.float() for a in cpu_args]).float()
        # Call ``compiled`` on the already-declared device tensors directly, so the
        # one ``fullgraph=True`` compiled loop serves every size. Wrapping it in
        # another ``torch.compile`` or resetting the caches between sizes would
        # recompile each size and ``unique_graphs`` would count 7.
        actual = compiled(*dev).cpu().float()
        _assert_close(actual, expected, dtype, f"{rows} rows", scale=scale, atol=atol)

    assert counters["stats"]["unique_graphs"] == 1, "a size caused a recompile"


def _check(
    row,
    ref,
    args,
    dtype,
    *,
    dyn=(0,),
    body=None,
    post=None,
    scale=1.0,
    atol=None,
):
    """Build the loop for ``row`` and run it over the seven sizes. ``row`` and
    ``dyn`` are given once, so the builder and the runner cannot disagree."""
    compiled = _build_loop(row, ref, dyn, body, post)
    _run_dynamic(ref, compiled, row, args, dtype, dyn, scale, atol)


def matmul_add(a, w, c):
    return torch.matmul(a, w) + c


# ---------------------------------------------------------------------------
# Part 1. Basic matrix multiplication (tests 1-7).
# ---------------------------------------------------------------------------


def test_01_mm_2d_x_2d_fp16():
    """(B,64) @ (64,128) -> (B,128), torch.mm. Each step: (g,64) @ (64,128)."""
    dt = torch.float16
    args = (_t(_hi(1), 64, dtype=dt), _t(64, 128, dtype=dt, scale=0.125))
    _check(1, torch.mm, args, dt)


def test_02_linear_3d_x_2d_bf16():
    """(B,32,64) with weight (128,64) -> (B,32,128), F.linear, bf16."""
    dt = torch.bfloat16
    args = (_t(_hi(2), 32, 64, dtype=dt), _t(128, 64, dtype=dt, scale=0.125))
    _check(2, F.linear, args, dt)


def test_03_matmul_2d_x_3d_fp16():
    """(32,64) static @ (B,64,128) + bias -> (B,32,128); the loop tiles the RIGHT
    operand, and the bias is 1-D (128,)."""
    dt = torch.float16
    args = (
        _t(32, 64, dtype=dt),
        _t(_hi(3), 64, 128, dtype=dt, scale=0.125),
        _t(128, dtype=dt),
    )
    _check(3, matmul_add, args, dt, dyn=(1,))


def test_04_bmm_3d_x_3d_bf16():
    """(B,32,64) bmm (B,64,48) -> (B,32,48); both operands are tiled together."""
    dt = torch.bfloat16
    args = (
        _t(_hi(4), 32, 64, dtype=dt),
        _t(_hi(4), 64, 48, dtype=dt, scale=0.125),
    )
    _check(4, torch.bmm, args, dt, dyn=(0, 1))


def einsum_4d_softmax(a, w):
    return torch.softmax(torch.einsum("bhmk,bhkn->bhmn", a, w), dim=-1)


def test_05_einsum_4d_x_4d_bf16():
    """(B,8,32,64) x (B,8,64,48) -> (B,8,32,48), einsum then softmax, bf16."""
    dt = torch.bfloat16
    args = (
        _t(_hi(5), 8, 32, 64, dtype=dt),
        _t(_hi(5), 8, 64, 48, dtype=dt, scale=0.125),
    )
    _check(5, einsum_4d_softmax, args, dt, dyn=(0, 1))


def matmul_5d_x_4d_ln(a, w):
    return F.layer_norm(a.matmul(w), (48,))


def test_06_matmul_5d_x_4d_fp16():
    """(B,4,8,32,64) @ (4,8,64,48) static -> layer_norm over the last dim."""
    dt = torch.float16
    args = (
        _t(_hi(6), 4, 8, 32, 64, dtype=dt),
        _t(4, 8, 64, 48, dtype=dt, scale=0.125),
    )
    _check(6, matmul_5d_x_4d_ln, args, dt)


def test_07_matmul_6d_x_6d_fp16():
    """(B,2,4,8,32,64) @ (B,2,4,8,64,48) + residual -> (B,2,4,8,32,48)."""
    dt = torch.float16
    hi = _hi(7)
    args = (
        _t(hi, 2, 4, 8, 32, 64, dtype=dt),
        _t(hi, 2, 4, 8, 64, 48, dtype=dt, scale=0.125),
        _t(hi, 2, 4, 8, 32, 48, dtype=dt),
    )
    _check(7, matmul_add, args, dt, dyn=(0, 1, 2))


# ---------------------------------------------------------------------------
# Part 2. Broadcasting coverage (tests 8-13).
# ---------------------------------------------------------------------------


def baddbmm_broadcast(a, w, bias):
    return torch.baddbmm(bias, a, w.expand(a.shape[0], -1, -1))


@expects_raise
def test_08_baddbmm_broadcast_3d_bf16():
    """(B,32,64) with W (1,64,48) expanded to the tile's rows, plus bias ->
    (B,32,48), with a 1-D bias (48,)."""
    dt = torch.bfloat16
    args = (
        _t(_hi(8), 32, 64, dtype=dt),
        _t(1, 64, 48, dtype=dt, scale=0.125),
        _t(48, dtype=dt),
    )
    with _raises(BADDBMM_IN_LOOP):
        _check(8, baddbmm_broadcast, args, dt)


def test_09_broadcast_matmul_4d_x_5d_bf16():
    """(1,8,32,64) static @ (B,4,8,64,48) -> (B,4,8,32,48); loop tiles the right."""
    dt = torch.bfloat16
    args = (
        _t(1, 8, 32, 64, dtype=dt),
        _t(_hi(9), 4, 8, 64, 48, dtype=dt, scale=0.125),
    )
    _check(9, torch.matmul, args, dt, dyn=(1,))


@expects_raise
def test_10_sdpa_broadcast_heads_bf16():
    """Q (B,1,32,64), K=V (B,8,32,64) -> (B,8,32,64), head dim broadcast. The
    backend refuses it on purpose: GQA needs the KV heads to divide the query
    heads, and here there is 1 query head for 8 KV heads.
    TODO(#6717): when broadcast query heads are supported, this becomes a positive
    test."""
    dt = torch.bfloat16
    hi = _hi(10)
    args = (
        _t(hi, 1, 32, 64, dtype=dt),
        _t(hi, 8, 32, 64, dtype=dt),
        _t(hi, 8, 32, 64, dtype=dt),
    )
    with pytest.raises(
        BackendCompilerFailed, match="GQA requires the number of KV heads to divide"
    ):
        _check(10, F.scaled_dot_product_attention, args, dt, dyn=(0, 1, 2))


def test_11_broadcast_matmul_6d_x_3d_fp16():
    """(B,2,4,8,32,64) @ (1,64,48) static -> (B,2,4,8,32,48)."""
    dt = torch.float16
    args = (
        _t(_hi(11), 2, 4, 8, 32, 64, dtype=dt),
        _t(1, 64, 48, dtype=dt, scale=0.125),
    )
    _check(11, torch.matmul, args, dt)


def matmul_5d_mutual_softmax(a, w):
    return torch.softmax(a @ w.transpose(-2, -1), dim=-1)


def test_12_mutual_broadcast_5d_x_5d_bf16():
    """(B,4,1,32,64) @ (1,4,8,48,64)^T -> (B,4,8,32,48), then softmax."""
    dt = torch.bfloat16
    args = (
        _t(_hi(12), 4, 1, 32, 64, dtype=dt),
        _t(1, 4, 8, 48, 64, dtype=dt, scale=0.125),
    )
    _check(12, matmul_5d_mutual_softmax, args, dt)


def matmul_4d_x_6d_batch_first(a, w):
    # one tile: (g,8,32,64) @ (2,4,1,8,64,48) -> (2,4,g,8,32,48); batch axis to the front
    return torch.movedim(a @ w, 2, 0)  # (g,2,4,8,32,48)


def batch_back_to_dim2(out, a, w):
    return torch.movedim(out, 0, 2)  # (B,2,4,8,32,48) -> (2,4,B,8,32,48)


def test_13_matmul_4d_x_6d_dynamic_on_lower_rank_fp16():
    """(B,8,32,64) @ (2,4,1,8,64,48) static -> (2,4,B,8,32,48). B lands in output
    dim 2. ``for_each_tile`` refuses ``out_dim=2`` under a declared size (the strides
    above the varying axis would depend on it), so each tile is returned with the
    batch axis first, the loop stitches along ``out_dim=0``, and the result is moved
    back with ``movedim`` after the loop."""
    dt = torch.float16
    args = (
        _t(_hi(13), 8, 32, 64, dtype=dt),
        _t(2, 4, 1, 8, 64, 48, dtype=dt, scale=0.125),
    )
    _check(
        13,
        torch.matmul,
        args,
        dt,
        body=matmul_4d_x_6d_batch_first,
        post=batch_back_to_dim2,
    )


# ---------------------------------------------------------------------------
# Part 3. Transpose and layout coverage (tests 14-16).
# Tests 14-19 use fp16 (Spyre's native type).
# ---------------------------------------------------------------------------


def matmul_rhs_transposed_3d(a, w):
    return torch.matmul(a, w.transpose(-2, -1))


@expects_raise
def test_14_a_x_bt_3d_fp16():
    """(B,32,64) @ (B,48,64)^T -> (B,32,48), both operands declared. The backend
    refuses it: the transposed operand's whole-tensor clone has an iteration space
    set by the declared size and sits outside the loop.
    TODO(#7304): when it is supported, this becomes a positive test."""
    dt = torch.float16
    args = (
        _t(_hi(14), 32, 64, dtype=dt),
        _t(_hi(14), 48, 64, dtype=dt, scale=0.125),
    )
    with _raises(IDENTITY_OUTSIDE_LOOP):
        _check(14, matmul_rhs_transposed_3d, args, dt, dyn=(0, 1))


def matmul_both_transposed(a, w):
    return torch.matmul(a.transpose(-2, -1), w.transpose(-2, -1))


def test_15_at_x_bt_6d_x_5d_fp16():
    """(B,2,4,8,64,32)^T @ (2,4,8,48,64)^T static -> (B,2,4,8,32,48)."""
    dt = torch.float16
    args = (
        _t(_hi(15), 2, 4, 8, 64, 32, dtype=dt),
        _t(2, 4, 8, 48, 64, dtype=dt, scale=0.125),
    )
    _check(15, matmul_both_transposed, args, dt)


def matmul_noncontiguous_lhs(a, w):
    return torch.matmul(a.transpose(1, 2), w)


def test_16_matmul_non_contiguous_lhs_fp16():
    """(B,64,32)^T (non-unit last stride) @ (B,64,48) -> (B,32,48)."""
    dt = torch.float16
    args = (
        _t(_hi(16), 64, 32, dtype=dt),
        _t(_hi(16), 64, 48, dtype=dt, scale=0.125),
    )
    _check(16, matmul_noncontiguous_lhs, args, dt, dyn=(0, 1))


# ---------------------------------------------------------------------------
# Part 4. Chained matmuls: dynamic propagation (tests 17-19).
# ---------------------------------------------------------------------------


def matmul_chain(a, w1, w2):
    return torch.matmul(torch.matmul(a, w1), w2)


def test_17_matmul_chain_fp16():
    """(A @ W1) @ W2: (B,32,64) -> (B,32,128) -> (B,32,48), both in one body."""
    dt = torch.float16
    args = (
        _t(_hi(17), 32, 64, dtype=dt),
        _t(64, 128, dtype=dt, scale=0.125),
        _t(128, 48, dtype=dt, scale=0.09),
    )
    _check(17, matmul_chain, args, dt)


def matmul_then_view(a, w):
    return torch.matmul(a, w).view(a.shape[0], 256, 48)


def test_18_broadcast_matmul_then_view_fp16():
    """(B,8,32,64) @ (1,8,64,48) -> (B,8,32,48) -> view (B,256,48); the view uses
    the tile's own row count inside the body."""
    dt = torch.float16
    args = (
        _t(_hi(18), 8, 32, 64, dtype=dt),
        _t(1, 8, 64, 48, dtype=dt, scale=0.125),
    )
    _check(18, matmul_then_view, args, dt)


def attention_core(q, k, v):
    scores = torch.matmul(q, k.transpose(-2, -1))
    probs = torch.softmax(torch.mul(scores, 0.125), dim=-1)
    return torch.matmul(probs, v)


@expects_raise
def test_19_attention_core_two_matmuls_fp16():
    """Q x K^T -> mul -> softmax -> x V with BERT shapes (B,12,128,64), all five
    ops in one loop body. A fixed batch of 1 is not a dynamic case, so a (1,12,32,64)
    shape is not used."""
    dt = torch.float16
    args = tuple(_t(_hi(19), 12, 128, 64, dtype=dt) for _ in range(3))
    with _raises(ATTENTION_IN_LOOP):
        _check(19, attention_core, args, dt, dyn=(0, 1, 2), scale=2)


# ---------------------------------------------------------------------------
# Part 5. Mismatched-rank pairs (tests 20-22).
# ---------------------------------------------------------------------------


def test_20_matmul_3d_x_5d_fp16():
    """(8,32,64) static @ (B,4,8,64,48) + bias -> (B,4,8,32,48); loop tiles the
    right, and the bias is 1-D (48,)."""
    dt = torch.float16
    args = (
        _t(8, 32, 64, dtype=dt),
        _t(_hi(20), 4, 8, 64, 48, dtype=dt, scale=0.125),
        _t(48, dtype=dt),
    )
    _check(20, matmul_add, args, dt, dyn=(1,))


def matmul_6d_x_4d_softmax(a, w):
    return torch.softmax(a @ w, dim=-1)


def test_21_matmul_6d_x_4d_bf16():
    """(B,2,4,8,32,64) @ (4,8,64,48) static -> softmax over the last dim."""
    dt = torch.bfloat16
    args = (
        _t(_hi(21), 2, 4, 8, 32, 64, dtype=dt),
        _t(4, 8, 64, 48, dtype=dt, scale=0.125),
    )
    _check(21, matmul_6d_x_4d_softmax, args, dt)


def einsum_6d_x_2d_ln(a, w):
    return F.layer_norm(torch.einsum("bfghmk,kn->bfghmn", a, w), (48,))


@pytest.mark.xfail(
    strict=True,
    raises=InductorError,
    reason="layer_norm on a 6-D bf16 tensor fails in the backend compiler (Not "
    "enough dimensions), #7183",
)
def test_22_einsum_6d_x_2d_bf16():
    """(B,2,4,8,32,64) x (64,48) -> layer_norm over the last dim."""
    dt = torch.bfloat16
    args = (
        _t(_hi(22), 2, 4, 8, 32, 64, dtype=dt),
        _t(64, 48, dtype=dt, scale=0.125),
    )
    _check(22, einsum_6d_x_2d_ln, args, dt, scale=2)


# ---------------------------------------------------------------------------
# Part 6. Shape arithmetic around matmul (tests 23-26).
# ---------------------------------------------------------------------------


def flatten_tensordot_unflatten(a, w):
    flat = a.view(a.shape[0] * 32, 64)  # symbolic expr s0 * 32, here g * 32
    out = torch.tensordot(flat, w, dims=([1], [0]))
    return out.view(a.shape[0], 32, 48)


def test_23_flatten_tensordot_unflatten_fp16():
    """view (B*32,64) -> tensordot with (64,48) -> view (B,32,48), all inside
    the loop body on one tile at a time."""
    dt = torch.float16
    args = (_t(_hi(23), 32, 64, dtype=dt), _t(64, 48, dtype=dt, scale=0.125))
    _check(23, flatten_tensordot_unflatten, args, dt)


def _addmm_softmax(a, w, bias):
    return torch.softmax(torch.addmm(bias, a, w), dim=-1)


def slice_addmm_softmax(a, w, bias):
    return _addmm_softmax(a[1:], w, bias)  # symbolic expr s0 - 1


def drop_first_row(out, a, w, bias):
    return out[1:]


def test_24_matmul_on_slice_bf16():
    """A[1:] (B-1,64) addmm (64,48) + bias -> softmax. B-1 is not a multiple of
    the tile, and a per-tile [1:] would drop the first row of every tile, so the
    loop covers all B rows (addmm and softmax are row-wise) and the first
    output row is dropped after it. The bias is 1-D (48,)."""
    dt = torch.bfloat16
    args = (
        _t(_hi(24), 64, dtype=dt),
        _t(64, 48, dtype=dt, scale=0.125),
        _t(48, dtype=dt),
    )
    _check(24, slice_addmm_softmax, args, dt, body=_addmm_softmax, post=drop_first_row)


def strided_slice_matmul(a, w):
    return a[::2] @ w  # symbolic expr (s0 + 1) // 2, here g // 2 per tile


def test_25_matmul_on_strided_slice_bf16():
    """A[::2] ((B+1)//2,64) @ (64,48). The tile is even, so a tile's [::2] holds
    exactly the even global rows and stitching them in order gives A[::2] @ W."""
    dt = torch.bfloat16
    assert RANGES[25][0] % 2 == 0
    args = (_t(_hi(25), 64, dtype=dt), _t(64, 48, dtype=dt, scale=0.125))
    _check(25, strided_slice_matmul, args, dt)


def unflatten_dim0_matmul(a, w):
    return a.view(a.shape[0] // 4, 4, 64) @ w  # guard: N % 4 == 0


def test_26_unflatten_dim0_matmul_fp16():
    """A (N,64) -> view (N//4,4,64) @ (64,48) -> (N//4,4,48). Each tile of 8 rows
    becomes (2,4,64) and the loop stitches tile outputs along dim 0. Min, max and
    granularity are all multiples of 4, which the guard needs."""
    dt = torch.float16
    assert all(v % 4 == 0 for v in RANGES[26])
    args = (_t(_hi(26), 64, dtype=dt), _t(64, 48, dtype=dt, scale=0.125))
    _check(26, unflatten_dim0_matmul, args, dt)


# ---------------------------------------------------------------------------
# Part 7. Other ops (tests 27-35): _grouped_mm, _scaled_mm, the Spyre FP8
# quantize/dequantize ops, avg_pool2d, triu and spyre.sliding_window_attention.
# Same recipe as tests 1-26.
#
# The FP8 ops cannot be run on the CPU, and an FP8 tensor cannot be copied back
# from the device, so every FP8 test quantizes and consumes the FP8 value inside
# the loop body and returns fp16. ``ref`` is the pure-PyTorch emulation (divide,
# clamp to +-448, cast to float8_e4m3fn and back); ``body`` is the Spyre op.
# The device rounds to DLFloat16 before FP8, so a value next to a rounding
# midpoint can land one E4M3 step (12.5%) away from the host. To keep these tests
# deterministic the FP8 inputs are built ON the FP8 grid (``_fp8_grid``) and the
# scales are powers of two, so quantization is exact on both sides and only the
# matmul accumulation differs.
# ---------------------------------------------------------------------------


def _fp8_ref(x, scale):
    """CPU reference for quantize_*_fp8_with_scale, returned in fp16."""
    return (
        (x / scale)
        .clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX)
        .to(torch.float8_e4m3fn)
        .to(torch.float16)
    )


def _fp8_grid(*shape, scale=1.0, peak=False):
    """fp16 values that are exactly representable in FP8 E4M3 (and not tiny, so
    dividing by 2 stays normal). With ``peak`` the first element of every row along
    the last dim is 448, so a per-token scale is 448/448 = 1."""
    x = _fp8_ref(torch.randn(*shape) * scale, 1.0)
    x = torch.where(x.abs() < 0.25, torch.zeros_like(x), x)
    if peak:
        x[..., 0] = FP8_E4M3FN_MAX
    return x


def test_27_grouped_mm_3d_x_3d_bf16():
    """torch._grouped_mm, (G,32,256) @ (G,256,128) -> (G,32,128). The group dim is
    dim 0 and both operands are tiled together, g groups per step. The 2D @ 3D form
    with ``offs`` is not used: its offsets are row positions, so a tile of the
    batch dim would need its own offsets."""
    dt = torch.bfloat16
    hi = _hi(27)
    args = (_t(hi, 32, 256, dtype=dt), _t(hi, 256, 128, dtype=dt, scale=0.0625))
    _check(27, torch._grouped_mm, args, dt, dyn=(0, 1))


def scaled_emulated(a, w, scale_a, scale_b):
    """Emulation shared by the 2D (_scaled_mm) and batched (scaled_bmm) tests."""
    return (_fp8_ref(a, scale_a) @ _fp8_ref(w, scale_b)) * (scale_a * scale_b)


def _scaled_spyre(op):
    """Body that quantizes both operands on Spyre and runs the FP8 matmul ``op``."""

    def body(a, w, scale_a, scale_b):
        q_a = torch.ops.spyre.quantize_fp8_with_scale(a, scale_a)
        q_w = torch.ops.spyre.quantize_weight_fp8_with_scale(w, scale_b)
        return op(q_a, q_w, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.float16)

    return body


def _spyre_scaled_bmm(*args, **kwargs):
    return torch.ops.spyre.scaled_bmm(*args, **kwargs)


scaled_mm_spyre = _scaled_spyre(torch._scaled_mm)
scaled_bmm_spyre = _scaled_spyre(_spyre_scaled_bmm)


def test_28_scaled_mm_fp16():
    """torch._scaled_mm, (B,128) FP8 @ (128,128) FP8 -> (B,128) fp16, per-tensor
    scales 2.0 and 0.5. Both operands are quantized in the body (the weight with
    quantize_weight_fp8_with_scale, the activation with quantize_fp8_with_scale),
    so the test covers those two ops with a dynamic batch as well. _scaled_mm is
    2D only, so the loop tiles the rows of the left operand."""
    dt = torch.float16
    args = (
        _fp8_grid(_hi(28), 128, scale=4.0),
        _fp8_grid(128, 128, scale=0.5),
        torch.tensor(2.0, dtype=dt),
        torch.tensor(0.5, dtype=dt),
    )
    # atol 0.3 and scale=5 (rtol 0.1): the device accumulates in fp16 over K=128 with
    # partial sums near 100 (fp16 step 0.0625), so a near-zero output can be off by
    # a few steps. Measured worst error against the emulation: 0.41.
    _check(28, scaled_emulated, args, dt, body=scaled_mm_spyre, scale=5, atol=0.3)


def per_token_scale_emulated(x):
    # amax per row. The device scale (amax / 448) is multiplied back by 448 in the
    # body so the values are O(1) and the shared tolerance means something.
    return x.abs().amax(dim=-1, keepdim=True)


def per_token_scale_spyre(x):
    return torch.ops.spyre.quantscalepertokenfp8(x) * FP8_E4M3FN_MAX


def test_29_quantscalepertokenfp8_fp16():
    """spyre.quantscalepertokenfp8, (B,4,128) -> scale (B,4,1): one scale per row,
    amax / 448 clamped from below. The scale is multiplied by 448 in the body, so the
    result is the per-row amax and the tolerance is not swamped by a scale of ~0.01.
    The device encodes 1/448 in fp16, which is about 1e-3 relative; inside the
    tolerance."""
    dt = torch.float16
    args = (_t(_hi(29), 4, 128, dtype=dt),)
    _check(29, per_token_scale_emulated, args, dt, body=per_token_scale_spyre)


def quant_dequant_emulated(x, scale):
    return _fp8_ref(x, scale) * scale


def quant_dequant_spyre(x, scale):
    q = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
    return torch.ops.spyre.dequantize_fp8_with_scale(q, scale)


def test_30_quantize_dequantize_with_scale_fp16():
    """spyre.quantize_fp8_with_scale then spyre.dequantize_fp8_with_scale, with the
    scale given by the caller: x (B,2,128), scale (B,2,1). The scale is a batch
    operand too, so it is declared dynamic and tiled together with x. The output
    is the round trip, compared with the emulated FP8 round trip. x is on the FP8
    grid and the scale is 0.5, 1 or 2, so the round trip is exact."""
    dt = torch.float16
    hi = _hi(30)
    pow2 = 2.0 ** torch.randint(-1, 2, (hi, 2, 1)).float()  # 0.5, 1 or 2
    args = (_fp8_grid(hi, 2, 128, scale=4.0), pow2.to(dt))
    _check(30, quant_dequant_emulated, args, dt, dyn=(0, 1), body=quant_dequant_spyre)


def test_31_quantize_weight_fp8_scaled_bmm_fp16():
    """spyre.quantize_weight_fp8_with_scale on a weight that carries the batch:
    (B,32,128) @ (B,128,64) through spyre.scaled_bmm, both operands tiled together.
    A weight-layout FP8 tensor cannot be dequantized (it cannot be restickified), so
    the weight is consumed by the FP8 matmul, which is how the model uses it."""
    dt = torch.float16
    hi = _hi(31)
    args = (
        _fp8_grid(hi, 32, 128, scale=4.0),
        _fp8_grid(hi, 128, 64, scale=0.5),
        torch.tensor(2.0, dtype=dt),
        torch.tensor(0.5, dtype=dt),
    )
    # atol 0.3 and scale=5: same fp16 accumulation over K=128 as test_28. Measured
    # worst error against the emulation: 0.44.
    _check(
        31,
        scaled_emulated,
        args,
        dt,
        dyn=(0, 1),
        body=scaled_bmm_spyre,
        scale=5,
        atol=0.3,
    )


def avg_pool2d_nhwc(x):
    return F.avg_pool2d(x.permute(0, 3, 1, 2), kernel_size=2, stride=2)


def test_32_avg_pool2d_fp16():
    """F.avg_pool2d, kernel 2, stride 2: (B,8,8,64) NHWC viewed as NCHW -> (B,64,4,4).
    NOTE: Spyre keeps the channel dim innermost (the stick), so the input is passed
    NHWC and the NHWC -> NCHW permute is done inside the body. The batch stays
    dim 0 through the permute."""
    dt = torch.float16
    args = (_t(_hi(32), 8, 8, 64, dtype=dt),)
    _check(32, avg_pool2d_nhwc, args, dt)


def triu_diag1(a):
    return torch.triu(a, 1)


def test_33_triu_fp16():
    """torch.triu with diagonal 1 on (B,64,64): the mask applies to the last two
    dims, so each batch row is independent and a tile of rows gives the same
    answer as the whole tensor."""
    dt = torch.float16
    args = (_t(_hi(33), 64, 64, dtype=dt),)
    _check(33, triu_diag1, args, dt)


def _window_mask(rows, length, window):
    """Additive causal sliding-window mask (rows,1,length,length), fp16, the same
    for every batch row; the diagonal is always allowed (no empty softmax row)."""
    q_pos = torch.arange(length).view(length, 1)
    k_pos = torch.arange(length).view(1, length)
    allowed = (q_pos >= k_pos) & (q_pos - k_pos < window)
    mask = torch.zeros(length, length, dtype=torch.float16)
    mask.masked_fill_(~allowed, float("-inf"))
    return mask.view(1, 1, length, length).expand(rows, -1, -1, -1).contiguous()


def sliding_window_emulated(q, k, v, mask):
    return F.scaled_dot_product_attention(q, k, v, mask, enable_gqa=True)


def sliding_window_spyre(q, k, v, mask):
    return torch.ops.spyre.sliding_window_attention(q, k, v, mask, 64, True, None)


def test_34_sliding_window_attention_fp16():
    """spyre.sliding_window_attention, window 64, causal, grouped-query: Q (B,4,128,64),
    K and V (B,2,128,64), runtime mask (B,1,128,128) -> (B,4,128,64). Q, K, V and the
    mask all carry the batch, so all four are declared dynamic and tiled together.
    Reference: SDPA with the same mask on the CPU."""
    dt = torch.float16
    hi = _hi(34)
    args = (
        _t(hi, 4, 128, 64, dtype=dt),
        _t(hi, 2, 128, 64, dtype=dt),
        _t(hi, 2, 128, 64, dtype=dt),
        _window_mask(hi, 128, 64),
    )
    _check(
        34,
        sliding_window_emulated,
        args,
        dt,
        dyn=(0, 1, 2, 3),
        body=sliding_window_spyre,
    )


def per_token_chain_emulated(x):
    scale = per_token_scale_emulated(x) / FP8_E4M3FN_MAX
    return _fp8_ref(x, scale) * scale


def per_token_chain_spyre(x):
    scale = torch.ops.spyre.quantscalepertokenfp8(x)
    q = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
    return torch.ops.spyre.dequantize_fp8_with_scale(q, scale)


def test_35_per_token_quantize_dequantize_chain_fp16():
    """quantscalepertokenfp8 -> quantize_fp8_with_scale -> dequantize_fp8_with_scale
    on (B,4,128), the way an FP8 linear layer uses them: the scale is computed in the
    body and feeds the other two ops, so a dynamic batch flows through all three.
    Output is the fp16 round trip. Every row holds 448 on the FP8 grid, so its
    scale is 1 (to within the fp16 encoding of 1/448) and the round trip returns x."""
    dt = torch.float16
    args = (_fp8_grid(_hi(35), 4, 128, scale=4.0, peak=True),)
    _check(35, per_token_chain_emulated, args, dt, body=per_token_chain_spyre)
