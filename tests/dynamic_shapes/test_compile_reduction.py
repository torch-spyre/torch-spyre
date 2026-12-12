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

"""Compiled reductions and cumsum over a dynamic batch dimension.

Each case declares dim 0 with ``x.to("spyre", dynamic={0: {...}})``, compiles
a ``for_each_tile`` loop once, runs it at seven row counts and compares every
result with a CPU reference. The graph must compile once, with no CPU fallback.
A second test runs the loop with one input tile removed and requires the result
to differ from the reference of the complete input.
"""

import functools
import hashlib
import math
import os
import subprocess
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest
import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch._inductor.exc import InductorError
from inductor.utils_inductor import (  # type: ignore[attr-defined]
    cached_randn,
    compare_with_cpu,
    expects_raise,
)

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.constants import DEVICE_NAME
from torch_spyre.ops.fallbacks import FallbackWarning

MIN_FLOOR = 8  # minimum reserved dim size
MAX_ROWS = 32000
MAX_BUCKETS = 32  # max <= 32 * granularity

# Tolerance for results that are exact in DL16: the planted extrema (10 + i, ...)
# and the 0 / 1 results of any / all.  Used as atol for the selection ops and as
# atol and rtol for any / all.
TIGHT = 1e-4
# Spyre computes in DL16 (1 sign, 6 exponent, 9 mantissa bits; eps = 2^-9 ≈ 0.002)
# regardless of host dtype.
DL16_EPS = 2**-9

NEG, POS = -30000.0, 30000.0  # stand-ins for -inf / +inf
EPS = 1e-5
CAP_ROWS = 8192  # default ceiling for max
CAP_SMALL = 2048  # keep partial products and norm intermediates in range

FP16, FP32, BF16 = torch.float16, torch.float32, torch.bfloat16
ALL_DTYPES = (FP16, FP32, BF16)
DT_NAME = {FP16: "fp16", FP32: "fp32", BF16: "bf16"}

# Non-batch dims per rank. Rank 1 is (n,), run as (n, 1).
SUFFIX = {
    1: (1,),
    2: (3,),
    3: (3, 4),
    4: (2, 3, 4),
    5: (2, 3, 2, 3),
    6: (2, 3, 2, 3, 2),
}

# ---------------------------------------------------------------------------
# Fold definitions: how one tile's partial result is combined across tiles.
# ``partial(tile, dims)`` applies the op to one tile with keepdim=True;
# ``combine`` merges it into the carry; ``final`` reads the result.
# ``m`` is the number of elements one tile contributes per output element.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    partial: Callable
    init: tuple
    combine: Callable
    final: Callable
    init_shape: Callable | None = None


def _add(c, p):
    out = []
    for a, b in zip(c, p):
        out.append(a + b)
    return tuple(out)


def _first(c, m):
    return c[0]


def _simple(partial, init=0.0, combine=_add, final=_first):
    return Fold(lambda t, d: (partial(t, d),), (init,), combine, final)


def _topk_combine(c, p):
    return (torch.topk(torch.cat([c[0], p[0]], 0), 2, dim=0).values,)


def _prod_reduce(t, dims, keepdim=True):
    """Product over one or more axes (torch.prod accepts only one dim)."""
    axes = [dims] if isinstance(dims, int) else list(dims)
    axes = sorted({axis % t.ndim for axis in axes}, reverse=True)
    for axis in axes:
        t = torch.prod(t, dim=axis, keepdim=keepdim)
    return t


FOLD = {
    "sum": _simple(lambda t, d: torch.sum(t, d, keepdim=True)),
    "mean": Fold(
        lambda t, d: (
            torch.mean(t, d, keepdim=True),
            torch.ones_like(torch.mean(t, d, keepdim=True)),
        ),
        (0.0, 0.0),
        _add,
        lambda c, m: c[0] / c[1],
    ),
    "prod": _simple(
        lambda t, d: _prod_reduce(t, d, keepdim=True),
        1.0,
        lambda c, p: (c[0] * p[0],),
    ),
    "amax": _simple(
        lambda t, d: torch.amax(t, d, keepdim=True),
        NEG,
        lambda c, p: (torch.maximum(c[0], p[0]),),
    ),
    "amin": _simple(
        lambda t, d: torch.amin(t, d, keepdim=True),
        POS,
        lambda c, p: (torch.minimum(c[0], p[0]),),
    ),
    "maxv": _simple(
        lambda t, d: torch.max(t, d, keepdim=True).values,
        NEG,
        lambda c, p: (torch.maximum(c[0], p[0]),),
    ),
    "minv": _simple(
        lambda t, d: torch.min(t, d, keepdim=True).values,
        POS,
        lambda c, p: (torch.minimum(c[0], p[0]),),
    ),
    "norm2": _simple(
        lambda t, d: torch.sum(t * t, d, keepdim=True),
        final=lambda c, m: torch.sqrt(c[0]),
    ),
    # The partial norms combine as sqrt(c^2 + p^2).
    "vnorm2": _simple(
        lambda t, d: torch.linalg.vector_norm(t, 2, d, keepdim=True),
        combine=lambda c, p: (torch.sqrt(c[0] * c[0] + p[0] * p[0]),),
    ),
    # The bool partial is cast to the input dtype and folded as 0/1 with
    # maximum / minimum.
    "any": _simple(
        lambda t, d: torch.any(t, d, keepdim=True).to(t.dtype),
        0.0,
        lambda c, p: (torch.maximum(c[0], p[0]),),
    ),
    "all": _simple(
        lambda t, d: torch.all(t, d, keepdim=True).to(t.dtype),
        1.0,
        lambda c, p: (torch.minimum(c[0], p[0]),),
    ),
    "topk2": Fold(
        lambda t, d: (torch.topk(t, 2, dim=0).values,),
        (NEG,),
        _topk_combine,
        _first,
        init_shape=lambda shape: (2,) + tuple(shape[1:]),
    ),
}

# The op on the whole fp32 tensor, keepdim=True: the CPU reference.
REF = {
    "sum": lambda x, d: torch.sum(x, d, keepdim=True),
    "mean": lambda x, d: torch.mean(x, d, keepdim=True),
    "prod": lambda x, d: _prod_reduce(x, d, keepdim=True),
    "amax": lambda x, d: torch.amax(x, d, keepdim=True),
    "amin": lambda x, d: torch.amin(x, d, keepdim=True),
    "maxv": lambda x, d: torch.max(x, d, keepdim=True).values,
    "minv": lambda x, d: torch.min(x, d, keepdim=True).values,
    "norm2": lambda x, d: torch.linalg.vector_norm(x, 2, d, keepdim=True),
    "vnorm2": lambda x, d: torch.linalg.vector_norm(x, 2, d, keepdim=True),
    "any": lambda x, d: torch.any(x, d, keepdim=True).float(),
    "all": lambda x, d: torch.all(x, d, keepdim=True).float(),
    "cumsum": lambda x, d: torch.cumsum(x, d),
    "topk2": lambda x, d: torch.topk(x, 2, dim=0).values,
}

# Ops a map-mode body calls directly; the rest go through the fold machinery.
DIRECT = {"sum", "mean", "amax", "amin", "cumsum"}
HEAVY = {"prod", "norm2", "vnorm2", "cumsum"}
# Ops that return an input element: no accumulation, so the only device error is
# the DL16 rounding of that element.
SELECTION_OPS = {"amax", "amin", "maxv", "minv", "topk2"}
# Accumulating ops where rounding error grows with the number of tiles folded.
ACCUMULATING = {"sum", "mean", "prod", "norm2", "vnorm2"}


# ---------------------------------------------------------------------------
# Cases.
# ---------------------------------------------------------------------------


def _mul(a, b):  # A5: two dynamic operands sharing one dim-0 symbol
    return a * b


def _linear(x, w, b):  # A8: Linear(6, 3) followed by the reduction
    return F.linear(x, w, b)


def _a8_statics(dtype):
    return [
        cached_randn((3, 6), differentiation="a8_w", dtype=dtype, scale=0.1),
        cached_randn((3,), differentiation="a8_b", dtype=dtype, scale=0.1),
    ]


@dataclass(frozen=True)
class Case:
    name: str
    op: str  # key of FOLD / REF
    suffix: tuple  # non-batch dims of the input
    dims: object  # the reduced axes (int, tuple or list)
    dtype: torch.dtype
    rank: int  # rank of the input the dims refer to
    keepdim: bool = True
    cap: int = CAP_ROWS
    n_dyn: int = 1
    prep: Callable | None = None  # (*tiles, *statics) -> tensor, row-wise
    post_suffix: tuple | None = None  # non-batch dims after prep
    statics: Callable | None = None  # dtype -> CPU static tensors
    fill: float | None = None  # optional constant input
    branch: str | None = None  # A9: "rows" or "product"
    alt_op: str | None = None  # A9: op taken when the branch is false
    tile: int = 0  # granularity, assigned with the range
    lo: int = 0
    hi: int = 0
    salt: int = 0  # bump only to resolve a range collision (_derive_range)

    @property
    def canon(self):
        ds = [self.dims] if isinstance(self.dims, int) else list(self.dims)
        return tuple(sorted({d % self.rank for d in ds}))

    @property
    def out_suffix(self):
        return self.post_suffix if self.post_suffix is not None else self.suffix

    @property
    def m_per_tile(self):
        """Elements one tile contributes per output element."""
        full = (self.tile,) + self.out_suffix
        m = 1
        for i in self.canon:
            m *= full[i]
        return m

    def carry_shape(self, init_shape):
        """Shape of the reduction carry: reduced axes become 1."""
        full = (self.tile,) + self.out_suffix
        canon = self.canon
        shape = []
        for i, s in enumerate(full):
            shape.append(1 if i in canon else s)
        shape = tuple(shape)
        return init_shape(shape) if init_shape else shape

    def atol(self, rows: int) -> float:
        """Absolute tolerance against the fp32 reference at ``rows`` rows.

        TIGHT for any, all and the selection ops, a fixed 0.15 for prod, and
        1e-2 * sqrt(tiles) for the other ops.
        """
        if self.op in ("any", "all") or self.op in SELECTION_OPS:
            return TIGHT
        if self.op == "prod":
            return 0.15
        tiles = rows / self.tile if self.tile else 1.0
        return 1e-2 * math.sqrt(tiles)

    def rtol(self, rows: int) -> float:
        """Relative tolerance against the fp32 reference at ``rows`` rows.

        Spyre computes in DL16 (1 sign, 6 exponent, 9 mantissa bits; eps = 2^-9 ≈ 0.002)
        regardless of host dtype. TIGHT for any and all, DL16_EPS for the
        selection ops, a fixed 0.15 for prod. For the other ops the bound grows
        with the square root of the number of folded tiles.
        """
        if self.op in ("any", "all"):
            return TIGHT
        if self.op in SELECTION_OPS:
            # The result is one input element, so it differs from the reference
            # by at most one DL16 step.  Cases that do not reduce dim 0 return
            # random input values as well as the planted extrema.
            return DL16_EPS
        if self.op == "prod":
            return 0.15
        tiles = rows / self.tile if self.tile else 1.0
        if self.op in ("norm2", "vnorm2"):
            # No 1e-2 floor and no factor 2: dropping one of T tiles moves the
            # norm by about 1 / (2 T), which a looser bound would accept.
            return DL16_EPS * math.sqrt(tiles)
        return 1e-2 + 2.0 * DL16_EPS * math.sqrt(tiles)


def _dims_str(dims):
    ds = [dims] if isinstance(dims, int) else list(dims)
    return "_".join(f"n{-d}" if d < 0 else str(d) for d in ds)


def _dtype_for_key(key):
    """The dtype assigned to a case key."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return ALL_DTYPES[int.from_bytes(digest[:4], "big") % len(ALL_DTYPES)]


def _spec(group, op, rank, dims, dtype=None, suffix=None, **kw):
    if dtype is None:
        # repr(dims) intentionally distinguishes different spellings of axes.
        dtype = _dtype_for_key(f"{group}|{op}|{rank}|{dims!r}")
    suffix = suffix if suffix is not None else SUFFIX[rank]
    cap = kw.pop("cap", CAP_SMALL if op in HEAVY else CAP_ROWS)
    keepdim = kw.pop("keepdim", True)
    keepdim_tag = "" if keepdim else "_kd_false"
    name = f"{group}_{op}_r{rank}_d{_dims_str(dims)}{keepdim_tag}_{DT_NAME[dtype]}"
    return Case(name, op, suffix, dims, dtype, rank, keepdim=keepdim, cap=cap, **kw)


def _one_dtype(group, op, rank, dims, **kw):
    """A one-case list for the given spec."""
    return [_spec(group, op, rank, dims, **kw)]


def _build_specs():
    specs = []

    def add(spec):
        # Skip duplicates: an explicit-dtype A1 variant can equal the
        # hash-chosen one.
        if all(spec.name != s.name for s in specs):
            specs.append(spec)

    # A1: reduction over dim 0 of an (n, 6) tensor, one case per op.
    # norm2 takes the square root after the fold.
    for op in (
        "sum",
        "mean",
        "prod",
        "amax",
        "amin",
        "maxv",
        "minv",
        "norm2",
        "topk2",
    ):
        add(_spec("a1", op, 2, 0, suffix=(6,)))
    # A1 again in all three dtypes for the three core reductions.
    for op in ("sum", "mean", "amax"):
        for dtype in ALL_DTYPES:
            add(_spec("a1", op, 2, 0, dtype=dtype, suffix=(6,)))

    # A2: input (n, 4, 6): dim 0 (reduction mode) and dim 1 (map mode).
    for op, dims in (("sum", 0), ("sum", 1)):
        add(_spec("a2", op, 3, dims, suffix=(4, 6)))

    # A3: all axes and mixed axes (dim 0 plus another) of (n, 4, 6).
    for op, dims in (
        ("sum", (0, 1, 2)),
        ("amax", (0, 1, 2)),
        ("mean", (0, 2)),
        ("amax", (0, 1)),
    ):
        add(_spec("a3", op, 3, dims, suffix=(4, 6)))

    # A5: sum of a * b, two dynamic inputs sharing the batch symbol.
    add(_spec("a5", "sum", 2, 0, suffix=(6,), n_dyn=2, prep=_mul))

    # A8: Linear(6, 3) then mean over the batch (weights are static).
    add(
        _spec(
            "a8",
            "mean",
            2,
            0,
            suffix=(6,),
            post_suffix=(3,),
            prep=_linear,
            statics=_a8_statics,
        )
    )

    # A9: a Python branch on the symbolic size (evaluated at trace time).
    # Because every declared lo >= 32 rows, rows > 4 and rows * cols > 16 are
    # always true at trace time, so alt_op is never selected at runtime.
    add(_spec("a9", "sum", 2, 0, suffix=(6,), branch="rows", alt_op="amax"))
    add(_spec("a9p", "sum", 2, 0, suffix=(6,), branch="product", alt_op="amax"))

    # B1: dim 0 only. Rank 1 is (n,) run as (n, 1); ranks 4 and 6 add static
    # dims behind the dynamic one.
    for rank in (1, 4, 6):
        for op in ("sum", "amax"):
            add(_spec("b1", op, rank, 0))

    # B2: a sample of axis subsets.
    for op, rank, axes in (
        ("sum", 4, (1,)),  # map mode, middle axis
        ("sum", 4, (3,)),  # map mode, last axis
        ("sum", 4, (0, 3)),  # dim 0 plus the last axis
        ("sum", 4, (1, 2)),  # map mode, two static axes
        ("sum", 4, (0, 1, 2, 3)),  # every axis
        ("amax", 4, (0, 3)),
        ("amax", 4, (0, 1, 2, 3)),
        ("sum", 6, (2, 3)),
        ("sum", 6, (0, 1, 2, 3, 4, 5)),
        ("amax", 6, (0, 5)),
        ("amax", 6, (2, 3)),
        ("amax", 6, (0, 1, 2, 3, 4, 5)),
        ("sum", 5, (0, 1)),
        ("sum", 6, (0, 1, 3, 5)),
    ):
        add(_spec("b2", op, rank, axes))

    # B13: multi-axis cases on 4-D and 6-D inputs.
    for op, rank, dims in (
        ("amin", 4, (0, 1)),
        ("mean", 4, (1, 2)),
        ("sum", 6, (0, -1)),
    ):
        add(_spec("b13", op, rank, dims, cap=CAP_SMALL))

    # C1: any / all (folded as 0 / 1) and vnorm2 (torch.linalg.vector_norm).
    # suffix=(8,) gives at least 7 columns so each of the 7 runtime sizes has
    # its own distinct flag column.
    for op in ("any", "all", "vnorm2"):
        add(_spec("c1", op, 2, 0, suffix=(8,)))

    # D1: keepdim=False. Reductions that remove the dynamic dimension, keep it,
    # remove mixed dynamic and static axes, or reduce all axes to a scalar.
    for op, rank, dims, suffix in (
        ("sum", 2, 0, (6,)),  # dynamic dim removed -> (6,)
        ("mean", 2, 1, (6,)),  # dynamic dim preserved -> (n,)
        ("amax", 3, 1, (4, 6)),  # middle static axis -> (n, 6)
        ("amin", 3, (0, 2), (4, 6)),  # dynamic + static axes -> (4,)
        ("prod", 4, (1, 3), SUFFIX[4]),  # map-mode multi-axis reduction
        ("sum", 3, (0, 1, 2), (4, 6)),  # all axes -> scalar
        ("amax", 4, (0, 1, 2, 3), SUFFIX[4]),  # all axes, higher rank
        ("norm2", 3, (0, 2), (4, 6)),  # composed reduction
    ):
        add(
            _spec(
                "d1",
                op,
                rank,
                dims,
                suffix=suffix,
                keepdim=False,
                cap=CAP_SMALL if op in HEAVY else CAP_ROWS,
            )
        )

    # C2: cumsum, same shape in and out. dim 0 is a scan (carry + output tile);
    # axis 1 is a per-tile map.
    for dims in (0, 1):
        for dtype in (FP16, FP32):
            add(_spec("c2", "cumsum", 2, dims, dtype=dtype, suffix=(6,)))
    return specs


# ---------------------------------------------------------------------------
# Ranges: one unique (min, max, granularity) per case, derived from the case.
# ---------------------------------------------------------------------------


def runtime_sizes(lo: int, hi: int, tile: int) -> list[int]:
    """Seven runtime sizes: the minimum, the maximum and five multiples of
    ``tile`` between them. The compile size comes first."""
    steps = (hi - lo) // tile
    assert steps >= 6, f"[{lo}, {hi}] step {tile} has no room for five intermediates"
    mids = [lo + tile * round(steps * k / 6) for k in range(1, 6)]
    assert len(set(mids)) == 5 and lo < mids[0] and mids[-1] < hi, mids
    return [mids[2], lo, hi, mids[0], mids[4], mids[1], mids[3]]


@functools.lru_cache(maxsize=None)
def _range_pool(cap: int) -> list[tuple[int, int, int]]:
    """Every allowed (min, max, granularity) with ``max <= cap``, sorted, one
    per distinct set of runtime sizes."""
    by_sizes: dict[tuple[int, ...], tuple[int, int, int]] = {}
    for tile in range(16, 513, 16):
        for a in range(2, 17):  # min = a tiles (>= 2 tiles)
            for k in range(2, 17):  # max = k * min
                if a * k > MAX_BUCKETS or a * (k - 1) < 6:
                    continue
                lo, hi = a * tile, a * k * tile
                if hi > MAX_ROWS or lo < MIN_FLOOR or hi > cap:
                    continue
                by_sizes.setdefault(tuple(runtime_sizes(lo, hi, tile)), (lo, hi, tile))
    return sorted(by_sizes.values())


def _derive_range(name: str, cap: int, salt: int = 0) -> tuple[int, int, int]:
    """The (min, max, granularity) of a case, derived from its name, ``cap`` and
    ``salt``."""
    pool = _range_pool(cap)
    digest = hashlib.sha256(f"range|{name}|{salt}".encode("utf-8")).digest()
    return pool[int.from_bytes(digest[:8], "big") % len(pool)]


def _assign_ranges(specs):
    out = []
    for s in specs:
        lo, hi, tile = _derive_range(s.name, s.cap, s.salt)
        out.append(replace(s, lo=lo, hi=hi, tile=tile))
    return out


CASES = _assign_ranges(_build_specs())
assert len({c.name for c in CASES}) == len(CASES), "duplicate case names"


# ---------------------------------------------------------------------------
# Inputs, traced function and CPU reference.
# ---------------------------------------------------------------------------


def make_inputs(case: Case, rows: int):
    """``(dynamic, static)`` CPU tensors; the dynamic ones have ``rows`` rows."""
    shape = (rows,) + case.suffix
    sorted_sizes = sorted(runtime_sizes(case.lo, case.hi, case.tile))
    cols = case.suffix[-1] if case.suffix else 1
    # Per-tile gain 4, -2, 4, -2, ...: the sum and mean inputs below add it to
    # every tile, so each tile contributes a share of the total above the
    # tolerance.  The alternating signs keep the total small.
    tile_idx = torch.arange(rows) // case.tile
    gain = (1.0 + 3.0 * (1 - 2 * (tile_idx % 2))).reshape(
        (-1,) + (1,) * len(case.suffix)
    )

    if case.fill is not None:
        x = torch.full(shape, case.fill, dtype=case.dtype)
    elif case.op in ("amax", "maxv"):
        x = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.1)
        for i, r in enumerate(sorted_sizes):
            x[r - 1] = 10.0 + i
        x = x.to(case.dtype)
    elif case.op in ("amin", "minv"):
        x = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.1)
        for i, r in enumerate(sorted_sizes):
            x[r - 1] = -10.0 - i
        x = x.to(case.dtype)
    elif case.op == "topk2":
        x = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.1)
        for i, r in enumerate(sorted_sizes):
            x[r - 2] = 10.0 + 2.0 * i
            x[r - 1] = 10.0 + 2.0 * i + 1.0
        x = x.to(case.dtype)
    elif case.op == "prod":
        # The first row of each tile is 2 or 1/2, alternating by tile; every
        # other element is 1 + 0.001 * randn.
        base = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.001)
        x = 1.0 + base
        x[:: case.tile] = (2.0 ** (1 - 2 * (tile_idx[:: case.tile] % 2))).reshape(
            (-1,) + (1,) * len(case.suffix)
        )
        x = x.to(case.dtype)
    elif case.op == "any":
        x = torch.full(shape, 0.0, dtype=case.dtype)
        for i, r in enumerate(sorted_sizes):
            col_idx = i % cols
            if x.ndim == 1:
                x[r - 1] = 1.0
            elif x.ndim == 2:
                x[r - 1, col_idx] = 1.0
            else:
                x[r - 1, ..., col_idx] = 1.0
    elif case.op == "all":
        x = torch.full(shape, 1.0, dtype=case.dtype)
        for i, r in enumerate(sorted_sizes):
            col_idx = i % cols
            if x.ndim == 1:
                x[r - 1] = 0.0
            elif x.ndim == 2:
                x[r - 1, col_idx] = 0.0
            else:
                x[r - 1, ..., col_idx] = 0.0
    elif case.op == "cumsum":
        # Positive values: the running sums grow monotonically, so a fp16 error
        # stays relative to the value instead of swamping sums near zero.
        base = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.05)
        x = (torch.abs(base) + 0.05).to(case.dtype)
    elif case.op == "mean":
        base = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.1)
        # Mean of about 20 * gain: large against atol, and different in every
        # tile.
        x = (base + 20.0 * gain).to(case.dtype)
    elif case.op in ("norm2", "vnorm2"):
        # The same mean of 1 in every tile, so each tile adds an equal share to
        # the sum of squares.
        base = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.1)
        x = (base + 1.0).to(case.dtype)
    else:  # sum and others
        base = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.1)
        x = (base + 0.2 * gain).to(case.dtype)

    dyn = [x]
    if case.n_dyn == 2:
        # Mean of 0.2 in every tile, so the sign of a * b follows the tile gain
        # of a.
        base_b = (
            cached_randn(shape, differentiation=case.name + "_b", dtype=FP32, scale=0.1)
            + 0.2
        )
        dyn.append(base_b.to(case.dtype))
    static = case.statics(case.dtype) if case.statics else []
    return dyn, static


def _remove_reduced_dims(value, dims):
    """Convert a keepdim=True reduction result to keepdim=False."""
    axes = [dims] if isinstance(dims, int) else list(dims)
    rank = value.ndim
    for axis in sorted({d % rank for d in axes}, reverse=True):
        value = value.squeeze(axis)
    return value


def _map_apply(case, op, tile, dims, m):
    """One tile -> one output tile, for axes that do not contain dim 0."""
    if op in DIRECT:
        if not case.keepdim:
            # Exercise the native keepdim=False reduction in map mode.
            direct_false = {
                "sum": torch.sum,
                "mean": torch.mean,
                "amax": torch.amax,
                "amin": torch.amin,
            }
            return direct_false[op](tile, dim=dims, keepdim=False)
        return REF[op](tile, dims)
    f = FOLD[op]
    part = f.partial(tile, dims)
    start = []
    for p, v in zip(part, f.init):
        start.append(torch.full_like(p, v))
    result = f.final(f.combine(tuple(start), part), m)
    return _remove_reduced_dims(result, dims) if not case.keepdim else result


def _fold_loop(case, op, dyn, static, dims):
    """Reduction mode: fold every tile into a carry and read the result."""
    f, n_dyn, tile = FOLD[op], case.n_dyn, case.tile
    shape = case.carry_shape(f.init_shape)
    ref = dyn[0]
    init = []
    for v in f.init:
        init.append(torch.full(shape, v, dtype=ref.dtype, device=ref.device))
    init = tuple(init)
    m = case.m_per_tile

    def body(carry, tiles):
        t = case.prep(*tiles) if case.prep else tiles[0]
        return f.combine(carry, f.partial(t, dims)), None

    carry, _ = for_each_tile(
        body,
        (*dyn, *static),
        dims=(0,) * n_dyn + (None,) * len(static),
        tile_size=tile,
        init=init,
    )
    result = f.final(carry, m)
    return _remove_reduced_dims(result, dims) if not case.keepdim else result


def _scan_loop(case, dyn, static):
    """cumsum over the dynamic dim: a running-total carry and one output tile
    per step."""
    ref = dyn[0]
    init = (torch.zeros((1,) + tuple(case.suffix), dtype=ref.dtype, device=ref.device),)

    def body(carry, tiles):
        total, tile = carry[0], tiles[0]
        out = torch.cumsum(tile, 0) + total
        return (total + torch.sum(tile, 0, keepdim=True),), out

    _carry, out = for_each_tile(
        body,
        (*dyn, *static),
        dims=(0,) * case.n_dyn + (None,) * len(static),
        tile_size=case.tile,
        init=init,
        out_dim=0,
    )
    return out


def build_traced(case: Case):
    """The function that is compiled: range restated, then the loop(s)."""
    lo, hi, tile, n_dyn = case.lo, case.hi, case.tile, case.n_dyn
    canon, dims = case.canon, case.dims
    m = case.m_per_tile

    def traced(*args):
        dyn, static = args[:n_dyn], args[n_dyn:]
        rows = dyn[0].shape[0]
        for other in dyn[1:]:
            torch._check(other.shape[0] == rows)
        torch._check(rows >= lo)
        torch._check(rows <= hi)
        torch._check(rows % tile == 0)
        loop_dims = (0,) * n_dyn + (None,) * len(static)

        op = case.op
        if case.branch:
            cols = case.suffix[0]
            take_main = rows > 4 if case.branch == "rows" else rows * cols > 16
            op = case.op if take_main else case.alt_op

        if 0 in canon and op == "cumsum":
            return _scan_loop(case, dyn, static)
        if 0 in canon:
            return _fold_loop(case, op, dyn, static, dims)

        def body(_carry, tiles):
            t = case.prep(*tiles) if case.prep else tiles[0]
            return None, _map_apply(case, op, t, dims, m)

        _c, out = for_each_tile(
            body, (*dyn, *static), dims=loop_dims, tile_size=tile, out_dim=0
        )
        return out

    return traced


def build_reference(case: Case):
    """The op on the whole tensor, fp32, keepdim=True."""
    n_dyn = case.n_dyn

    def reference(*args):
        dyn = [a.float() for a in args[:n_dyn]]
        static = [a.float() for a in args[n_dyn:]]
        x = case.prep(*dyn, *static) if case.prep else dyn[0]
        result = REF[case.op](x, case.dims)
        return _remove_reduced_dims(result, case.dims) if not case.keepdim else result

    return reference


def _to_cpu_f32(out):
    """Device result -> fp32 CPU, after checking it was produced on the card."""
    assert out.device.type == DEVICE_NAME, f"result on {out.device}, not Spyre"
    return out.cpu().float()


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    """Empty the Dynamo cache before each test."""
    torch._dynamo.reset()
    yield


def _assert_declared_range_is_valid(case: Case):
    """Validate one case's declared range before its device execution."""
    assert MIN_FLOOR <= case.lo < case.hi <= MAX_ROWS
    assert case.lo % case.tile == 0 and case.hi % case.tile == 0
    assert case.hi % case.lo == 0, "max must be divisible by min"
    assert case.hi <= MAX_BUCKETS * case.tile
    assert case.lo >= 2 * case.tile
    assert case.hi <= case.cap
    sizes = runtime_sizes(case.lo, case.hi, case.tile)
    assert len(set(sizes)) == 7 and min(sizes) == case.lo and max(sizes) == case.hi
    assert all(s % case.tile == 0 for s in sizes)


class CpuMismatch(AssertionError):
    """The Spyre result differs from the CPU reference."""


class LoopStructureCompileError(Exception):
    """Compiling the case failed with ``LoopStructureError``."""


def _mismatch_xfail(issue: int):
    """Strict xfail for a result that differs from the CPU."""
    return pytest.mark.xfail(
        strict=True,
        raises=CpuMismatch,
        reason=(
            f"result mismatch with CPU, #{issue}: "
            f"https://github.com/torch-spyre/torch-spyre/issues/{issue}"
        ),
    )


def _loop_structure_xfail(issue: int):
    """Strict xfail for a ``LoopStructureError`` at compile."""
    return pytest.mark.xfail(
        strict=True,
        raises=LoopStructureCompileError,
        reason=(
            f"compile fails with LoopStructureError, #{issue}: "
            f"https://github.com/torch-spyre/torch-spyre/issues/{issue}"
        ),
    )


# Cases that fail while the issue is open, one strict xfail per issue.
_ISSUE_6497_XFAIL = _mismatch_xfail(6497)
_ISSUE_6497_CASES = {
    "b2_sum_r6_d0_1_2_3_4_5_fp32",
}

_ISSUE_6487_XFAIL = _loop_structure_xfail(6487)
_ISSUE_6487_CASES = {
    "a8_mean_r2_d0_bf16",
    "d1_prod_r4_d1_3_kd_false_fp32",
}

_ISSUE_6898_XFAIL = _mismatch_xfail(6898)
_ISSUE_6898_CASES = {
    "d1_mean_r2_d1_kd_false_fp16",
}

# TODO(#6750): fp16 cumsum lowering is missing on Spyre (raises "store value of
# unexpected type Constant"). Once #6750 lands, convert this assertion into a
# positive test.
CUMSUM_FP16_REJECTED = {
    "c2_cumsum_r2_d0_fp16",
    "c2_cumsum_r2_d1_fp16",
}
CUMSUM_FP16_MISSING = (
    InductorError,
    r"Unsupported.*store value of unexpected type .*Constant",
)


def _dynamic_batch_params():
    return [
        pytest.param(
            c,
            id=c.name,
            marks=[
                mark
                for names, mark in (
                    (_ISSUE_6497_CASES, _ISSUE_6497_XFAIL),
                    (_ISSUE_6487_CASES, _ISSUE_6487_XFAIL),
                    (_ISSUE_6898_CASES, _ISSUE_6898_XFAIL),
                )
                if c.name in names
            ],
        )
        for c in CASES
        if c.name not in CUMSUM_FP16_REJECTED
    ]


@pytest.mark.parametrize("case", _dynamic_batch_params())
def test_dynamic_batch_one_compile_matches_cpu(case: Case):
    """Compile once over a declared dim 0 and match the CPU at seven sizes.

    The run must raise no FallbackWarning and produce one Dynamo graph.
    """
    # #6487: d1_prod_r4_d1_3_kd_false_fp32 only triggers LoopStructureError under
    # specific dictionary/set iteration order produced by PYTHONHASHSEED=1.
    # Re-run in a subprocess with PYTHONHASHSEED=1 to ensure the failure reproduces
    # deterministically for strict xfail.
    if (
        case.name == "d1_prod_r4_d1_3_kd_false_fp32"
        and os.environ.get("PYTHONHASHSEED") != "1"
    ):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "1"
        test_id = f"{__file__}::test_dynamic_batch_one_compile_matches_cpu[{case.name}]"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", test_id, "--runxfail", "-v"],
            env=env,
            capture_output=True,
            text=True,
        )
        if (
            "LoopStructureCompileError" in proc.stdout
            or "LoopStructureError" in proc.stdout
            or "LoopStructureCompileError" in proc.stderr
            or "LoopStructureError" in proc.stderr
        ):
            raise LoopStructureCompileError(
                f"Subprocess under PYTHONHASHSEED=1 failed with LoopStructureError:\n{proc.stdout}"
            )
        if proc.returncode != 0:
            pytest.fail(
                f"Subprocess under PYTHONHASHSEED=1 failed with unexpected error:\n{proc.stdout}\n{proc.stderr}"
            )
        return

    _assert_declared_range_is_valid(case)
    counters.clear()
    dyn_cpu, static_cpu = make_inputs(case, case.hi)
    spec = {"min": case.lo, "max": case.hi, "granularity": case.tile}

    dyn = [t.to(DEVICE_NAME, dynamic={0: spec}) for t in dyn_cpu]
    static = [t.to(DEVICE_NAME) for t in static_cpu]
    compiled = torch.compile(build_traced(case), backend="inductor", fullgraph=True)
    reference = build_reference(case)

    for rows in runtime_sizes(case.lo, case.hi, case.tile):
        for on_device, on_host in zip(dyn, dyn_cpu):
            if on_device.size(0) != rows:
                on_device.resize_((rows, *on_host.shape[1:]))
        with warnings.catch_warnings():
            warnings.simplefilter("error", FallbackWarning)  # no CPU fallback
            try:
                out = _to_cpu_f32(compiled(*dyn, *static))
            except InductorError as err:
                if "LoopStructureError" not in str(err):
                    raise
                raise LoopStructureCompileError(str(err)) from err

        cpu_args = [t[:rows] for t in dyn_cpu] + list(static_cpu)
        try:
            compare_with_cpu(
                reference,
                *cpu_args,
                atol=case.atol(rows),
                rtol=case.rtol(rows),
                target=out,  # the compiled Spyre result, already on the CPU
                run_eager=False,
                cpu_compile=False,  # a CPU recompile resets Dynamo's caches
            )
        except AssertionError as err:
            raise CpuMismatch(str(err)) from err

    assert counters["stats"]["unique_graphs"] == 1, (
        f"{case.name}: a runtime size caused a recompile"
    )


@expects_raise
@pytest.mark.parametrize("name", sorted(CUMSUM_FP16_REJECTED))
def test_cumsum_fp16_is_rejected(name: str):
    """fp16 cumsum over a declared dim is rejected at compile.

    TODO(#6750): fp16 cumsum lowering is missing on Spyre.
    """
    (case,) = [c for c in CASES if c.name == name]
    dyn_cpu, static_cpu = make_inputs(case, case.hi)
    spec = {"min": case.lo, "max": case.hi, "granularity": case.tile}
    dyn = [t.to(DEVICE_NAME, dynamic={0: spec}) for t in dyn_cpu]
    static = [t.to(DEVICE_NAME) for t in static_cpu]
    compiled = torch.compile(build_traced(case), backend="inductor", fullgraph=True)

    error_type, message = CUMSUM_FP16_MISSING
    with pytest.raises(error_type, match=message):
        compiled(*dyn, *static)


def test_resize_outside_the_declared_range_is_refused():
    """A6: ``resize_`` above max, below min or off the granularity is rejected."""
    spec = {"min": 128, "max": 1024, "granularity": 64}
    x = torch.randn(1024, 6, dtype=FP16).to(DEVICE_NAME, dynamic={0: spec})
    for bad in (1088, 64, 200):
        with pytest.raises(RuntimeError, match="reservation|granularity"):
            x.resize_((bad, 6))
    x.resize_((256, 6))  # inside the range it is accepted
    assert x.shape[0] == 256


def test_no_two_cases_share_a_range():
    """Every case has its own unique (min, max, granularity) and runtime sizes.

    Unique ranges prevent the Inductor kernel cache from serving one case's
    compiled kernel to another.
    """
    seen, seen_sizes = {}, {}
    for c in CASES:
        rng = (c.lo, c.hi, c.tile)
        sizes = tuple(runtime_sizes(*rng))
        assert rng not in seen, (
            f"{c.name} and {seen[rng]} share the range {rng}; set salt=1 on one"
        )
        assert sizes not in seen_sizes, (
            f"{c.name} and {seen_sizes[sizes]} share the runtime sizes {sizes}"
        )
        seen[rng], seen_sizes[sizes] = c.name, c.name


def _remove_input_tile(tensors, target_tile: int, tile_size: int):
    """Remove one tile from every dynamic input tensor."""
    start = target_tile * tile_size
    stop = start + tile_size
    return [torch.cat((t[:start], t[stop:]), dim=0) for t in tensors]


# Cases whose device run is an expected failure while their issue is open: a
# dropped-tile check on them would only re-test the known bug.
_XFAIL_CASES = _ISSUE_6497_CASES | _ISSUE_6487_CASES | _ISSUE_6898_CASES


def _dropped_tile_params():
    return [
        pytest.param(c, id=c.name)
        for c in CASES
        if c.op in ACCUMULATING and 0 in c.canon and c.name not in _XFAIL_CASES
    ]


@pytest.mark.parametrize("case", _dropped_tile_params())
def test_dropped_tile_is_detected_on_spyre(case: Case):
    """A result computed without one tile fails the case's tolerance on Spyre.

    For each runtime size above the minimum, the compiled loop runs on the card
    with the first, a middle or the last tile removed from the input.  Its
    result is compared with the CPU reference of the complete input, and the
    comparison must fail.  The minimum size is skipped because removing a tile
    from it leaves the declared range.

    The tile is removed from the input; no trip inside the compiled loop is
    skipped.  Only cases with an accumulating op that reduces dim 0 are run,
    without the cases that are strict xfails.
    """
    counters.clear()
    dyn_cpu, static_cpu = make_inputs(case, case.hi)
    spec = {"min": case.lo, "max": case.hi, "granularity": case.tile}
    static = [t.to(DEVICE_NAME) for t in static_cpu]
    compiled = torch.compile(build_traced(case), backend="inductor", fullgraph=True)
    reference = build_reference(case)

    for rows in runtime_sizes(case.lo, case.hi, case.tile):
        if rows == case.lo:
            continue
        n_tiles = rows // case.tile
        full = [t[:rows] for t in dyn_cpu]
        expected = reference(*full, *static_cpu)
        for target_tile in sorted({0, n_tiles // 2, n_tiles - 1}):
            short = _remove_input_tile(full, target_tile, case.tile)
            short_rows = rows - case.tile
            # Declare the tensor with ``hi`` rows, then resize it to the
            # shortened row count.
            dyn = []
            for t in short:
                pad = torch.zeros((case.hi - short_rows, *t.shape[1:]), dtype=t.dtype)
                on_device = torch.cat((t, pad), dim=0).to(
                    DEVICE_NAME, dynamic={0: spec}
                )
                on_device.resize_((short_rows, *t.shape[1:]))
                dyn.append(on_device)
            with warnings.catch_warnings():
                warnings.simplefilter("error", FallbackWarning)  # no CPU fallback
                out = _to_cpu_f32(compiled(*dyn, *static))
            assert out.shape == expected.shape
            assert not torch.allclose(
                out, expected, atol=case.atol(rows), rtol=case.rtol(rows)
            ), (
                f"{case.name} at rows={rows} did not detect dropped tile "
                f"{target_tile} of {n_tiles} "
                f"(atol={case.atol(rows):.4g}, rtol={case.rtol(rows):.4g})"
            )

    assert counters["stats"]["unique_graphs"] == 1, (
        f"{case.name}: a runtime size caused a recompile"
    )


def test_ranges_depend_only_on_the_case():
    """A case's range does not change when other cases are added, removed or
    reordered."""
    expected = {c.name: (c.lo, c.hi, c.tile) for c in CASES}
    specs = _build_specs()
    variants = (specs[::-1], specs[::2], specs[1::2], specs[:1], specs[-1:])
    for variant in variants:
        for c in _assign_ranges(variant):
            assert (c.lo, c.hi, c.tile) == expected[c.name], c.name
