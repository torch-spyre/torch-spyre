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
"""

import functools
import hashlib
import math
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

TIGHT = 1e-2  # extrema/top-k selections: the device value is exact
LOOSE = 1e-1  # sums/products/means: fp16 on the device, fp32 on CPU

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
    "norm1": _simple(lambda t, d: torch.sum(torch.abs(t), d, keepdim=True)),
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
    "norm1": lambda x, d: torch.linalg.vector_norm(x, 1, d, keepdim=True),
    "norm2": lambda x, d: torch.linalg.vector_norm(x, 2, d, keepdim=True),
    "vnorm2": lambda x, d: torch.linalg.vector_norm(x, 2, d, keepdim=True),
    "any": lambda x, d: torch.any(x, d, keepdim=True).float(),
    "all": lambda x, d: torch.all(x, d, keepdim=True).float(),
    "cumsum": lambda x, d: torch.cumsum(x, d),
    "topk2": lambda x, d: torch.topk(x, 2, dim=0).values,
}

# Ops a map-mode body calls directly; the rest go through the fold machinery.
DIRECT = {"sum", "mean", "amax", "amin", "cumsum"}
HEAVY = {"prod", "norm1", "norm2", "vnorm2", "cumsum"}
# Ops that add or multiply one partial per tile into a bfloat16 carry: every
# step rounds to 8 mantissa bits, so the absolute error grows with the rows.
ACCUMULATING = {"sum", "mean", "prod", "norm1", "norm2", "vnorm2"}
BF16_STEP = 0.05  # extra atol per sqrt(row), bfloat16 accumulating ops only
TOL = {
    "amax": TIGHT,
    "amin": TIGHT,
    "maxv": TIGHT,
    "minv": TIGHT,
    "topk2": TIGHT,
    "any": TIGHT,  # 0 / 1 results: exact
    "all": TIGHT,
}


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

    def tol(self, rows: int) -> float:
        """atol = rtol for ``compare_with_cpu`` at ``rows`` rows."""
        tol = TOL.get(self.op, LOOSE)
        if self.dtype == BF16 and self.op in ACCUMULATING:
            tol += BF16_STEP * math.sqrt(rows)
        return tol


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
    # norm1 is dropped (abs + sum); norm2 keeps the sqrt-after-fold step.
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

    # A9: a Python branch on the symbolic size (taken at trace time).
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
        # Wrong values: #6778 (see _ISSUE_6778_CASES).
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
    for op in ("any", "all", "vnorm2"):
        add(_spec("c1", op, 2, 0, suffix=(6,)))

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
    if case.fill is not None:
        x = torch.full(shape, case.fill, dtype=case.dtype)
    elif case.op == "prod":  # factors near 1, so the product stays in range
        base = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.005)
        x = (1.0 + base).to(case.dtype)
    elif case.op in ("any", "all"):
        x = _flag_input(case.op, shape, case.dtype)
    elif case.op == "cumsum":
        # Positive values: the running sums grow monotonically, so a fp16 error
        # stays relative to the value instead of swamping sums near zero.
        base = cached_randn(shape, differentiation=case.name, dtype=FP32, scale=0.05)
        x = torch.abs(base).to(case.dtype)
    else:
        x = cached_randn(shape, differentiation=case.name, dtype=case.dtype).clone()
    dyn = [x]
    if case.n_dyn == 2:
        dyn.append(
            cached_randn(
                shape, differentiation=case.name + "_b", dtype=case.dtype
            ).clone()
        )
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


def _flag_input(op, shape, dtype):
    """Input for any / all whose expected answer changes with the runtime size."""
    rows, cols = shape[0], shape[1]
    x = torch.full(shape, 0.0 if op == "any" else 1.0, dtype=dtype)
    for j in range(cols):
        if j % 3 != 2:
            x[(j + 1) * rows // (cols + 1), j] = 1.0 if op == "any" else 0.0
    return x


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


def test_every_case_has_its_own_runtime_shapes():
    ranges = [(c.lo, c.hi, c.tile) for c in CASES]
    assert len(set(ranges)) == len(ranges)
    assert len({tuple(runtime_sizes(*r)) for r in ranges}) == len(ranges)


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
_ISSUE_6778_XFAIL = _mismatch_xfail(6778)
_ISSUE_6778_CASES = {
    "a9_sum_r2_d0_fp16",
    "b1_sum_r6_d0_fp16",
    "b2_sum_r5_d0_1_fp16",
}

_ISSUE_6497_XFAIL = _mismatch_xfail(6497)
_ISSUE_6497_CASES = {
    "b2_sum_r6_d0_1_2_3_4_5_fp32",
}

_ISSUE_6487_XFAIL = _loop_structure_xfail(6487)
_ISSUE_6487_CASES = {
    "a8_mean_r2_d0_bf16",
}

_ISSUE_6898_XFAIL = _mismatch_xfail(6898)
_ISSUE_6898_CASES = {
    "d1_mean_r2_d1_kd_false_fp16",
}

# fp16 cumsum is rejected at compile ("store value of unexpected type
# Constant"), asserted in test_cumsum_fp16_is_rejected. See #6750.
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
                    (_ISSUE_6778_CASES, _ISSUE_6778_XFAIL),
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
    """Compile once over a declared dim 0 and match the CPU at seven sizes."""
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
                atol=case.tol(rows),
                rtol=case.tol(rows),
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
    """fp16 cumsum over a declared dim is rejected at compile."""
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
    """Every case has its own (min, max, granularity) and runtime sizes."""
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


def test_ranges_depend_only_on_the_case():
    """A case's range does not change when other cases are added, removed or
    reordered."""
    expected = {c.name: (c.lo, c.hi, c.tile) for c in CASES}
    specs = _build_specs()
    variants = (specs[::-1], specs[::2], specs[1::2], specs[:1], specs[-1:])
    for variant in variants:
        for c in _assign_ranges(variant):
            assert (c.lo, c.hi, c.tile) == expected[c.name], c.name
