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

"""Spyre inductor tests for gather / scatter ops with a dynamic batch dimension,
every one of them run inside ``for_each_tile``.

Sections:

    Section A  gather (basic)
    Section B  scatter / scatter_add / scatter_reduce
    Section C  constraints and bounds
    Section D  index_* / take*
    Section E  dynamic dim only in index / src (segment ops)
    Section F  exact-value pipelines
    Section G  backward
    Section H  strides (non-contiguous operands)

Each test declares operands with a dynamic dim-0 range (granularity, min, max)
and runs the op under test inside ``for_each_tile`` at five distinct batch sizes
between min and max.  A single compiled function must serve all five.  Results
are compared with the CPU reference by ``compare_with_cpu``.

Two test modes:

* Map mode: one output tile per input tile, concatenated along dim 0.
  Index values are tile-local — in [0, tile_size).
* Reduction mode: every tile is folded into a carry (segment ops, histogram,
  cross-entropy).

"""

from collections import namedtuple

import pytest
import torch
import torch.nn.functional as F
from inductor.utils_inductor import (  # type: ignore[attr-defined]
    compare_with_cpu,
    expects_raise,
    strict_xfail,
)
from torch._dynamo.utils import counters
from torch._inductor.exc import InductorError

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.constants import DEVICE_NAME

# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------

_Cfg = namedtuple("_Cfg", "granularity min max sizes")


def _cfg(granularity, min_, max_, sizes):
    """Build and validate a per-test dynamic-range config."""
    assert min_ % granularity == 0, "min must be a multiple of granularity"
    assert max_ % granularity == 0, "max must be a multiple of granularity"
    assert min_ < max_, "max must be greater than min"
    assert max_ < 32 * granularity, "max must be < 32 x granularity"
    assert len(sizes) == 5 and len(set(sizes)) == 5, "need 5 distinct sizes"
    assert sizes[0] == min_ and sizes[-1] == max_
    assert all(min_ <= s <= max_ and s % granularity == 0 for s in sizes)
    return _Cfg(granularity, min_, max_, tuple(sizes))


# Per-test declared dynamic range: (granularity, min, max, 5 run-time sizes).
_CFG = {
    "gather_dim0": _cfg(16, 32, 96, (32, 48, 64, 80, 96)),
    "gather_non_leading_dim": _cfg(128, 384, 3456, (384, 1664, 2176, 2816, 3456)),
    "gather_negative_dim": _cfg(64, 128, 640, (128, 192, 384, 576, 640)),
    "gather_dtypes": _cfg(32, 64, 576, (64, 96, 160, 192, 576)),
    "scatter_dim0_unique": _cfg(32, 96, 288, (96, 192, 224, 256, 288)),
    "scatter_non_leading_dim": _cfg(128, 640, 3840, (640, 896, 1664, 3584, 3840)),
    "scatter_scalar_value": _cfg(128, 1024, 3072, (1024, 2048, 2560, 2688, 3072)),
    "scatter_dtypes": _cfg(16, 80, 320, (80, 224, 256, 272, 320)),
    "scatter_add_duplicates": _cfg(256, 3328, 6656, (3328, 4608, 4864, 5632, 6656)),
    "scatter_reduce_modes": _cfg(256, 2816, 5632, (2816, 3328, 3840, 4096, 5632)),
    "mark_dynamic_bounds_valid_sizes": _cfg(
        256, 768, 2304, (768, 1024, 1280, 2048, 2304)
    ),
    "index_select": _cfg(32, 256, 768, (256, 288, 640, 672, 768)),
    "index_add": _cfg(64, 192, 1344, (192, 640, 1152, 1280, 1344)),
    "index_copy": _cfg(16, 160, 480, (160, 176, 192, 384, 480)),
    "index_fill": _cfg(16, 48, 384, (48, 112, 144, 304, 384)),
    "index_put_set": _cfg(128, 1408, 2816, (1408, 1920, 2048, 2560, 2816)),
    "index_put_acc": _cfg(256, 512, 4608, (512, 768, 2816, 3328, 4608)),
    "getitem_fancy": _cfg(64, 320, 1600, (320, 448, 1216, 1472, 1600)),
    "setitem_fancy": _cfg(16, 16, 224, (16, 64, 128, 192, 224)),
    "take_along_dim0": _cfg(256, 2560, 5120, (2560, 3328, 3840, 4352, 5120)),
    "segment_sum_index_add": _cfg(32, 416, 832, (416, 448, 672, 704, 832)),
    "segment_sum_scatter_add": _cfg(16, 208, 416, (208, 272, 304, 384, 416)),
    "segment_reduce_mean_scatter_reduce": _cfg(
        256, 2048, 6144, (2048, 2560, 4352, 5888, 6144)
    ),
    "segment_index_put_acc": _cfg(16, 176, 352, (176, 224, 240, 256, 352)),
    "histogram_scatter_add_matches_bincount": _cfg(
        16, 144, 432, (144, 160, 224, 272, 432)
    ),
    "one_hot_via_scatter": _cfg(32, 352, 704, (352, 384, 576, 672, 704)),
    "cross_entropy_via_gather": _cfg(128, 1280, 2560, (1280, 1664, 1792, 1920, 2560)),
    "sort_gather_scatter_roundtrip": _cfg(64, 576, 1728, (576, 640, 1472, 1664, 1728)),
    "reverse_with_arange_index_select": _cfg(32, 288, 864, (288, 640, 704, 800, 864)),
    "backward_gather": _cfg(128, 896, 2688, (896, 1024, 1280, 2560, 2688)),
    "backward_scatter": _cfg(32, 224, 672, (224, 256, 288, 640, 672)),
    "backward_scatter_add": _cfg(128, 1664, 3328, (1664, 1792, 1920, 2688, 3328)),
    "backward_scatter_reduce": _cfg(256, 3840, 7680, (3840, 4352, 6912, 7424, 7680)),
    "backward_index_select": _cfg(256, 1792, 3584, (1792, 2816, 3072, 3328, 3584)),
    "backward_take_along_dim0": _cfg(64, 704, 1408, (704, 896, 1088, 1344, 1408)),
    "backward_segment_sum": _cfg(64, 960, 1920, (960, 1088, 1344, 1408, 1920)),
    "noncontiguous_gather0_transposed_x": _cfg(64, 448, 896, (448, 640, 704, 832, 896)),
    "noncontiguous_scatter_add_transposed_self": _cfg(
        64, 832, 1664, (832, 1088, 1152, 1216, 1664)
    ),
}
assert len({c.min for c in _CFG.values()}) == len(_CFG), "min must be unique per test"
assert len({c.max for c in _CFG.values()}) == len(_CFG), "max must be unique per test"

# Non-batch dimensions kept fixed across all tests.
COLS = 3  # second dimension
DEPTH = 4  # third dimension (used in rank-3 tests)

# Tolerances for operations that perform floating-point arithmetic.
ATOL = 1e-2
RTOL = 1e-2
# Match torch.testing.assert_close defaults for float16.
FP16_ATOL = 1e-5
FP16_RTOL = 1e-3
# Pure indexing/data-movement operations should preserve values exactly.
EXACT_ATOL = 0.0
EXACT_RTOL = 0.0
# Wider tolerance for ops that accumulate several fp16 values into one slot.
ACC_ATOL = 5e-2
ACC_RTOL = 2e-2

# Number of classes / segments used in F-section pipeline tests.
NCLS = 7
SEG = 6

F16 = torch.float16

# ---------------------------------------------------------------------------
# Fixtures / markers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    """Reset Dynamo before every test so graph counts are per-test."""
    torch._dynamo.reset()
    counters.clear()
    yield


# ---------------------------------------------------------------------------
# Index builders (all tile-local: every value is a row of ONE tile)
# ---------------------------------------------------------------------------


def _rand_idx(cfg, hi, *tail):
    """int64 indices in [0, hi), shape (cfg.max, *tail); hi <= tile for dim 0."""
    return torch.randint(0, hi, (cfg.max, *tail), dtype=torch.int64)


def _perm_idx(cfg, *tail):
    """Per-tile permutation of [0, tile) along dim 0, one for every trailing slot."""
    tile, slots = cfg.granularity, 1
    for t in tail:
        slots *= t
    blocks = [
        torch.stack([torch.randperm(tile) for _ in range(slots)], dim=1)
        for _ in range(cfg.max // tile)
    ]
    return torch.cat(blocks).reshape(cfg.max, *tail)


def _unique_cols_idx(cfg, k):
    """(max, k, DEPTH) indices into dim 1 (size COLS), distinct along dim 1."""
    order = torch.rand(cfg.max, DEPTH, COLS).argsort(dim=-1)[..., :k]
    return order.permute(0, 2, 1).contiguous()


# ---------------------------------------------------------------------------
# for_each_tile drivers
# ---------------------------------------------------------------------------


def _check_range(rows, cfg):
    """Restate the declared range inside the trace (Part C of the reference)."""
    if cfg is None:
        return
    torch._check(rows >= cfg.min)
    torch._check(rows <= cfg.max)
    torch._check(rows % cfg.granularity == 0)


def _map_fn(tile, op, cfg=None):
    """Function to compile: ``op`` is the body of one map-mode ``for_each_tile``.

    Every operand is sliced along dim 0 in ``tile`` rows; step i's output tile
    is laid at rows [i*tile, (i+1)*tile) of the result.
    """

    def traced(*args):
        rows = args[0].shape[0]
        for other in args[1:]:
            torch._check(other.shape[0] == rows)
        _check_range(rows, cfg)

        def body(_carry, tiles):
            return None, op(*tiles)

        _carry, out = for_each_tile(
            body, args, dims=(0,) * len(args), tile_size=tile, out_dim=0
        )
        return out

    return traced


def _reduce_fn(tile, step, init, finalize=None, cfg=None):
    """Function to compile: ``step(acc, *tiles)`` folds every tile into a carry."""

    def traced(*args):
        rows = args[0].shape[0]
        for other in args[1:]:
            torch._check(other.shape[0] == rows)
        _check_range(rows, cfg)

        def body(acc, tiles):
            return step(acc, *tiles), None

        acc, _out = for_each_tile(
            body, args, dims=(0,) * len(args), tile_size=tile, init=init(args[0])
        )
        return finalize(acc, rows) if finalize is not None else acc

    return traced


def _per_tile(op, tile):
    """CPU reference of a map-mode op: run ``op`` on each tile (fp32), concatenate."""

    def ref(*args):
        args = [a.float() if a.is_floating_point() else a for a in args]
        outs = [
            op(*[a[i : i + tile] for a in args])
            for i in range(0, args[0].shape[0], tile)
        ]
        assert outs, "No tiles were generated"
        if isinstance(outs[0], tuple):
            return tuple(
                torch.cat([o[k] for o in outs]).float() for k in range(len(outs[0]))
            )
        return torch.cat(outs).float()

    return ref


def _to_cpu(out):
    """Check the result is on Spyre and return CPU float32 copies."""
    if isinstance(out, (tuple, list)):
        return tuple(_to_cpu(o) for o in out)
    assert out.device.type == DEVICE_NAME, f"result on {out.device}, not Spyre"
    return out.cpu().float()


def _run_dynamic(cfg, traced, hosts, ref, atol=ATOL, rtol=RTOL):
    """Declare the range, compile once, run at the 5 sizes, check against the CPU.

    ``hosts`` are CPU tensors of ``cfg.max`` rows; each is moved to Spyre with a
    declared range on dim 0 and ``resize_``d to every run-time size.
    """
    counters.clear()
    spec = {"min": cfg.min, "max": cfg.max, "granularity": cfg.granularity}
    dev = [h.to(DEVICE_NAME, dynamic={0: spec}) for h in hosts]
    compiled = torch.compile(traced, backend="inductor", fullgraph=True)

    s = cfg.sizes  # the middle size is compiled first, then min, max, the rest
    for rows in (s[2], s[0], s[4], s[1], s[3]):
        for on_device, on_host in zip(dev, hosts):
            on_device.resize_((rows, *on_host.shape[1:]))
        out = _to_cpu(compiled(*dev))
        compare_with_cpu(
            ref,
            *[h[:rows] for h in hosts],
            atol=atol,
            rtol=rtol,
            target=out,
            run_eager=False,
            cpu_compile=False,
        )

    assert counters["stats"]["unique_graphs"] == 1, (
        f"a runtime size caused a recompile "
        f"(unique_graphs = {counters['stats']['unique_graphs']})"
    )


def _map_test(cfg, op, hosts, atol=ATOL, rtol=RTOL):
    """Map-mode dynamic test: ``op`` per tile on Spyre vs ``op`` per tile on CPU."""
    traced = _map_fn(cfg.granularity, op, cfg)
    _run_dynamic(cfg, traced, hosts, _per_tile(op, cfg.granularity), atol, rtol)


# ---------------------------------------------------------------------------
# Expected failures
# ---------------------------------------------------------------------------


def _gather_index_conversion_reason(what, issue="#6574"):
    """xfail reason for the backend compile crash on a gather/scatter."""
    return (
        f"{what}: GatherIndexConversion assertion "
        f"std::fmod(dsDim, size) == 0 fails in the backend compile, {issue}"
    )


def _xfail_gather_index_conversion(what, issue="#6574"):
    """Strict xfail for the GatherIndexConversion compile crash (#6574)."""
    return pytest.mark.xfail(
        strict=True,
        raises=InductorError,
        reason=_gather_index_conversion_reason(what, issue),
    )


def _xfail_page_size_constraint(what):
    """Strict xfail for the L3DlOpsScheduler page-size compile crash (#6575)."""
    return pytest.mark.xfail(
        strict=True,
        raises=InductorError,
        reason=(
            f"{what}: L3DlOpsScheduler assertion "
            "primaryDimToVal_st(dim) % pageSize == 0 fails in the backend compile, "
            "#6575"
        ),
    )


def _xfail_index_stick_dim(what, issue):
    """Strict xfail for the L3DlOpsScheduler index-stick-dim compile crash."""
    return pytest.mark.xfail(
        strict=True,
        raises=InductorError,
        reason=(
            f"{what}: L3DlOpsScheduler assertion "
            "'Expect index stick dim to be innermost in chunk loop order' "
            f"fails in the backend compile, {issue}"
        ),
    )


# ---------------------------------------------------------------------------
# Section A — gather
# ---------------------------------------------------------------------------


def _gather0(x, idx):
    return torch.gather(x, 0, idx)


@_xfail_gather_index_conversion("gather at dim 0")
def test_gather_dim0():
    """torch.gather(x, 0, i) — dynamic batch dim, tiles (tile, COLS, DEPTH)."""
    cfg = _CFG["gather_dim0"]
    torch.manual_seed(0)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, COLS, DEPTH)
    _map_test(cfg, _gather0, [x, i])


@_xfail_page_size_constraint("gather at a non-leading dim")
def test_gather_non_leading_dim():
    """torch.gather(x, 1, i) — gather on static dim 1, batch on dim 0."""
    cfg = _CFG["gather_non_leading_dim"]
    torch.manual_seed(1)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, COLS, 2, DEPTH)
    _map_test(cfg, lambda a, idx: torch.gather(a, 1, idx), [x, i])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "gather at a negative dim: compiled torch.gather at dim -1 returns wrong "
        "values, also with a static batch, #4327"
    ),
)
def test_gather_negative_dim():
    """torch.gather(x, -1, i) — gather on the last (innermost) static dim."""
    cfg = _CFG["gather_negative_dim"]
    torch.manual_seed(2)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, DEPTH, COLS, DEPTH)
    _map_test(cfg, lambda a, idx: torch.gather(a, -1, idx), [x, i])


@_xfail_gather_index_conversion("gather with a float32 host dtype")
def test_gather_dtypes():
    """torch.gather(x, 0, i) — float32 host dtype (the device stores fp16)."""
    cfg = _CFG["gather_dtypes"]
    torch.manual_seed(3)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=torch.float32)
    i = _rand_idx(cfg, cfg.granularity, COLS, DEPTH)
    _map_test(cfg, _gather0, [x, i])


# ---------------------------------------------------------------------------
# Section B — scatter / scatter_add / scatter_reduce
# ---------------------------------------------------------------------------


@_xfail_gather_index_conversion("scatter at dim 0")
def test_scatter_dim0_unique():
    """torch.scatter(x, 0, i, s) — per-tile permutation index (no repeats)."""
    cfg = _CFG["scatter_dim0_unique"]
    torch.manual_seed(10)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _perm_idx(cfg, COLS, DEPTH)
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    _map_test(cfg, lambda a, idx, src: torch.scatter(a, 0, idx, src), [x, i, s])


@_xfail_page_size_constraint("scatter at a non-leading dim")
def test_scatter_non_leading_dim():
    """torch.scatter(x, 1, i, s) — scatter on static dim 1, distinct columns."""
    cfg = _CFG["scatter_non_leading_dim"]
    torch.manual_seed(11)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _unique_cols_idx(cfg, 2)
    s = torch.randn(cfg.max, 2, DEPTH, dtype=F16)
    _map_test(cfg, lambda a, idx, src: torch.scatter(a, 1, idx, src), [x, i, s])


# TODO(#4472): store value of unexpected type Constant; when fixed remove the
# pytest.raises wrapper and @expects_raise.
@expects_raise
def test_scatter_scalar_value():
    """torch.scatter(x, 0, i, 2.5) — scatter with a scalar fill value."""
    cfg = _CFG["scatter_scalar_value"]
    torch.manual_seed(12)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _perm_idx(cfg, COLS, DEPTH)
    with pytest.raises(InductorError, match="store value of unexpected type"):
        _map_test(cfg, lambda a, idx: torch.scatter(a, 0, idx, 2.5), [x, i])


@_xfail_gather_index_conversion("scatter with a float32 host dtype")
def test_scatter_dtypes():
    """torch.scatter(x, 0, i, s) — float32 host dtype (the device stores fp16)."""
    cfg = _CFG["scatter_dtypes"]
    torch.manual_seed(13)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=torch.float32)
    i = _perm_idx(cfg, COLS, DEPTH)
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=torch.float32)
    _map_test(cfg, lambda a, idx, src: torch.scatter(a, 0, idx, src), [x, i, s])


@_xfail_gather_index_conversion("scatter_add with duplicate indices")
def test_scatter_add_duplicates():
    """torch.scatter_add(x, 0, i, s) — duplicate indices (half the rows repeat)."""
    cfg = _CFG["scatter_add_duplicates"]
    torch.manual_seed(14)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity // 2, COLS, DEPTH)
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    _map_test(
        cfg,
        lambda a, idx, src: torch.scatter_add(a, 0, idx, src),
        [x, i, s],
        ACC_ATOL,
        ACC_RTOL,
    )


# sum: GatherIndexConversion assertion (#6574), declared with strict_xfail.
# TODO(#7207): mean/amax/amin — ScatterFallback in counted loop reads
# loop-carried buffers. When fixed, remove the pytest.raises wrapper and
# @expects_raise.
@expects_raise
@pytest.mark.parametrize("reduce", ["sum", "mean", "amax", "amin"])
def test_scatter_reduce_modes(request, reduce):
    """torch.scatter_reduce(x, 0, i, s, reduce=…) — four reduce modes."""
    if reduce == "sum":
        strict_xfail(
            request,
            InductorError,
            _gather_index_conversion_reason("scatter_reduce(sum)"),
        )
    cfg = _CFG["scatter_reduce_modes"]
    torch.manual_seed(15)
    # Distinct small integers make sum/mean/amax/amin observably different
    # while keeping the values and partial sums exactly representable in fp16.
    values = torch.arange(cfg.max * COLS * DEPTH).reshape(cfg.max, COLS, DEPTH)
    x = (values.remainder(17) - 8).to(F16)
    s = ((values * 3).remainder(13) - 6).to(F16)
    i = _rand_idx(cfg, cfg.granularity // 2, COLS, DEPTH)

    def run():
        # The tolerances are the torch.testing.assert_close defaults for
        # float16 (atol=1e-5, rtol=1e-3); the inputs are small integers, so the
        # results are exact and this is the tolerance the op must meet.
        _map_test(
            cfg,
            lambda a, idx, src: torch.scatter_reduce(
                a, 0, idx, src, reduce=reduce, include_self=True
            ),
            [x, i, s],
            FP16_ATOL,
            FP16_RTOL,
        )

    if reduce == "sum":
        run()
    else:
        with pytest.raises(
            InductorError, match=r"ScatterFallback .* in counted loop .* reads"
        ):
            run()


# ---------------------------------------------------------------------------
# Section C — constraints and bounds
# ---------------------------------------------------------------------------


@_xfail_index_stick_dim("gather with dynamic bounds", "#4321")
def test_mark_dynamic_bounds_valid_sizes():
    """Compile once; run at valid sizes within [cfg.min, cfg.max]."""
    cfg = _CFG["mark_dynamic_bounds_valid_sizes"]
    torch.manual_seed(20)
    x = torch.randn(cfg.max, COLS, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, COLS)
    _map_test(cfg, _gather0, [x, i])


# ---------------------------------------------------------------------------
# Section D — index_* / take*
# ---------------------------------------------------------------------------

# NOTE: 1-D -> 2-D
# index_select, index_fill, index_add, index_copy, index_put and x[i] take a
# 1-D index tensor.  A symbolic dimension is not allowed on a 1-D tensor, so
# the index is declared as (rows, 1) and squeezed to (tile,) inside the body.
# The same rows are selected / filled / written; only the storage is rank 2.


def test_index_select():
    """x.index_select(0, i) — dynamic batch; index promoted to 2-D."""
    cfg = _CFG["index_select"]
    torch.manual_seed(30)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, 1)  # NOTE: 1-D -> 2-D
    _map_test(
        cfg,
        lambda a, idx: a.index_select(0, idx.squeeze(1)),
        [x, i],
        FP16_ATOL,
        FP16_RTOL,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="index_add with duplicate indices keeps last value instead of summing, #4411",
)
def test_index_add():
    """torch.index_add(x, 0, i, s, alpha=2) — accumulates with alpha."""
    cfg = _CFG["index_add"]
    torch.manual_seed(31)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, 1)  # NOTE: 1-D -> 2-D
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    _map_test(
        cfg,
        lambda a, idx, src: torch.index_add(a, 0, idx.squeeze(1), src, alpha=2),
        [x, i, s],
        ACC_ATOL,
        ACC_RTOL,
    )


def test_index_copy():
    """torch.index_copy(x, 0, i, s) — unique indices; overwrites rows."""
    cfg = _CFG["index_copy"]
    torch.manual_seed(32)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _perm_idx(cfg, 1)  # NOTE: 1-D -> 2-D
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    _map_test(
        cfg,
        lambda a, idx, src: torch.index_copy(a, 0, idx.squeeze(1), src),
        [x, i, s],
        FP16_ATOL,
        FP16_RTOL,
    )


# TODO(#4472): store value of unexpected type Constant; when fixed remove the
# pytest.raises wrapper and @expects_raise.
@expects_raise
def test_index_fill():
    """x.index_fill(0, i, -1.0) — fill selected rows with a scalar."""
    cfg = _CFG["index_fill"]
    torch.manual_seed(33)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _perm_idx(cfg, 1)  # NOTE: 1-D -> 2-D
    with pytest.raises(InductorError, match="store value of unexpected type"):
        _map_test(cfg, lambda a, idx: a.index_fill(0, idx.squeeze(1), -1.0), [x, i])


def test_index_put_set():
    """torch.index_put(x, (i,), s) — overwrite rows, unique indices."""
    cfg = _CFG["index_put_set"]
    torch.manual_seed(34)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _perm_idx(cfg, 1)  # NOTE: 1-D -> 2-D
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    _map_test(
        cfg,
        lambda a, idx, src: torch.index_put(a, (idx.squeeze(1),), src),
        [x, i, s],
        FP16_ATOL,
        FP16_RTOL,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="index_put accumulate=True with duplicate indices keeps last value instead of summing, #4411",
)
def test_index_put_acc():
    """torch.index_put(x, (i,), s, accumulate=True) — duplicate indices."""
    cfg = _CFG["index_put_acc"]
    torch.manual_seed(35)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity // 2, 1)  # NOTE: 1-D -> 2-D
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    _map_test(
        cfg,
        lambda a, idx, src: torch.index_put(a, (idx.squeeze(1),), src, accumulate=True),
        [x, i, s],
        ACC_ATOL,
        ACC_RTOL,
    )


def test_getitem_fancy():
    """x[i] — fancy indexing via __getitem__; dynamic batch on dim 0."""
    cfg = _CFG["getitem_fancy"]
    torch.manual_seed(36)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, 1)  # NOTE: 1-D -> 2-D
    _map_test(cfg, lambda a, idx: a[idx.squeeze(1)], [x, i], FP16_ATOL, FP16_RTOL)


def _setitem_fancy(x, idx, src):
    out = x.clone()
    out[idx.squeeze(1)] = src
    return out


def test_setitem_fancy():
    """x[i] = s; return x — fancy index assignment via __setitem__."""
    cfg = _CFG["setitem_fancy"]
    torch.manual_seed(37)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _perm_idx(cfg, 1)  # NOTE: 1-D -> 2-D
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    _map_test(cfg, _setitem_fancy, [x, i, s], FP16_ATOL, FP16_RTOL)


@_xfail_gather_index_conversion("take_along_dim at dim 0")
def test_take_along_dim0():
    """torch.take_along_dim(x, i, 0) — take along the dynamic batch dim."""
    cfg = _CFG["take_along_dim0"]
    torch.manual_seed(38)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, COLS, DEPTH)
    _map_test(cfg, lambda a, idx: torch.take_along_dim(a, idx, 0), [x, i])


# ---------------------------------------------------------------------------
# Section E — dynamic dim only in index / src (segment ops)
# ---------------------------------------------------------------------------
# The destination is static (SEG rows), so these are reduction-mode loops: the
# SEG x COLS partial sums are the carry and every tile of (x, seg) is folded
# into it.  Inputs are small integers, so every fp16 partial sum is exact and
# the result does not depend on the order of accumulation.


def _int_rows(cfg, *tail):
    return torch.randint(-2, 3, (cfg.max, *tail)).to(F16)


def _seg_zeros(x):
    return x.new_zeros((SEG, COLS))


def _segment_test(cfg, step, ref, init=_seg_zeros, finalize=None, atol=ATOL, rtol=RTOL):
    x = _int_rows(cfg, COLS)
    seg = _rand_idx(cfg, SEG, 1)  # NOTE: 1-D -> 2-D
    traced = _reduce_fn(cfg.granularity, step, init, finalize, cfg)
    _run_dynamic(cfg, traced, [x, seg], ref, atol, rtol)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="index_add with duplicate segment indices keeps last value instead of summing, #4411",
)
def test_segment_sum_index_add():
    """zeros(SEG, COLS).index_add_(0, seg, x) — dynamic source, static dest."""
    cfg = _CFG["segment_sum_index_add"]
    torch.manual_seed(40)
    _segment_test(
        cfg,
        lambda acc, x, seg: acc.index_add(0, seg.squeeze(1), x),
        lambda x, seg: torch.zeros(SEG, COLS).index_add_(0, seg[:, 0], x.float()),
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="scatter_add with duplicate segment indices keeps last value instead of summing, #4411",
)
def test_segment_sum_scatter_add():
    """zeros(SEG, COLS).scatter_add_(0, seg_expanded, x) — segment sum via scatter."""
    cfg = _CFG["segment_sum_scatter_add"]
    torch.manual_seed(41)
    _segment_test(
        cfg,
        lambda acc, x, seg: acc.scatter_add(0, seg.expand(-1, COLS), x),
        lambda x, seg: torch.zeros(SEG, COLS).scatter_add_(
            0, seg.expand(-1, COLS), x.float()
        ),
    )


# TODO(#6578): restickify op_spec has 3 args; when fixed remove the
# pytest.raises wrapper and @expects_raise.
@expects_raise
def test_segment_reduce_mean_scatter_reduce():
    """zeros(SEG, COLS).scatter_reduce_(0, …, x, 'mean') — segment mean.

    A mean does not fold tile by tile, so the carry is (sum, count) and the
    division happens once after the loop.
    """
    cfg = _CFG["segment_reduce_mean_scatter_reduce"]
    torch.manual_seed(42)

    def step(acc, x, seg):
        total, count = acc
        total = torch.scatter_reduce(
            total, 0, seg.expand(-1, COLS), x, reduce="sum", include_self=True
        )
        count = count.scatter_add(0, seg, torch.ones_like(seg, dtype=x.dtype))
        return total, count

    with pytest.raises(InductorError, match="restickify op_spec has 3 args"):
        _segment_test(
            cfg,
            step,
            lambda x, seg: torch.zeros(SEG, COLS).scatter_reduce_(
                0, seg.expand(-1, COLS), x.float(), reduce="mean", include_self=False
            ),
            init=lambda x: (x.new_zeros((SEG, COLS)), x.new_zeros((SEG, 1))),
            finalize=lambda acc, rows: acc[0] / acc[1].clamp(min=1),
            atol=ACC_ATOL,
            rtol=ACC_RTOL,
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="index_put accumulate=True with duplicate segment indices keeps last value instead of summing, #4411",
)
def test_segment_index_put_acc():
    """zeros(SEG, COLS).index_put_((seg,), x, accumulate=True) — segment sum."""
    cfg = _CFG["segment_index_put_acc"]
    torch.manual_seed(43)
    _segment_test(
        cfg,
        lambda acc, x, seg: acc.index_put((seg.squeeze(1),), x, accumulate=True),
        lambda x, seg: torch.zeros(SEG, COLS).index_put_(
            (seg[:, 0],), x.float(), accumulate=True
        ),
    )


# ---------------------------------------------------------------------------
# Section F — exact-value pipelines
# ---------------------------------------------------------------------------


# TODO(#6578): restickify op_spec has 3 args; when fixed remove the
# pytest.raises wrapper and @expects_raise.
@expects_raise
def test_histogram_scatter_add_matches_bincount():
    """zeros(NCLS).scatter_add_(0, l, ones_like(l)) matches torch.bincount.

    Reduction mode: the per-class counts are the carry.
    NOTE: 1-D -> 2-D  labels (n,) -> (n, 1); dest is (NCLS, 1).  Labels are
    stored as fp16 (exact for small integers) and cast to int64 in the body.
    """
    cfg = _CFG["histogram_scatter_add_matches_bincount"]
    torch.manual_seed(50)
    labels = _rand_idx(cfg, NCLS, 1).to(F16)

    def step(acc, lab):
        return acc.scatter_add(0, lab.long(), torch.ones_like(lab))

    traced = _reduce_fn(
        cfg.granularity, step, lambda x: x.new_zeros((NCLS, 1)), cfg=cfg
    )
    with pytest.raises(InductorError, match="restickify op_spec has 3 args"):
        _run_dynamic(
            cfg,
            traced,
            [labels],
            lambda lab: torch.bincount(lab[:, 0].long(), minlength=NCLS)
            .float()
            .unsqueeze(1),
        )


# TODO(#4502): Cannot resolve target for 'index_expr'; when fixed remove the
# pytest.raises wrapper and @expects_raise.
@expects_raise
def test_one_hot_via_scatter():
    """zeros(n, NCLS).scatter_(1, l.unsqueeze(1), 1.0) — one-hot encoding."""
    cfg = _CFG["one_hot_via_scatter"]
    torch.manual_seed(51)
    labels = _rand_idx(cfg, NCLS, 1).to(F16)  # NOTE: 1-D -> 2-D

    def op(lab):
        dest = torch.zeros(lab.shape[0], NCLS, dtype=lab.dtype, device=lab.device)
        return dest.scatter(1, lab.long(), 1.0)

    traced = _map_fn(cfg.granularity, op, cfg)
    with pytest.raises(InductorError, match="Cannot resolve target for 'index_expr'"):
        _run_dynamic(
            cfg,
            traced,
            [labels],
            lambda lab: F.one_hot(lab[:, 0].long(), num_classes=NCLS).float(),
        )


def test_cross_entropy_via_gather():
    """-log_softmax(logits, 1).gather(1, labels).mean() — NLL loss.

    Reduction mode: the carry is (nll_sum, row_count) so the final division is
    tensor / tensor.  The original ``acc / rows`` form used ``rows``
    (``args[0].shape[0]``) as an arithmetic operand inside the compiled kernel,
    which is a declared dynamic size symbol that ``split_multi_ops`` refuses
    (see the TODO in that pass).  Tracking the count in the carry avoids the
    issue: ``lg.shape[0]`` inside the body is the static tile size, not the
    symbolic total.
    """
    cfg = _CFG["cross_entropy_via_gather"]
    torch.manual_seed(52)
    logits = torch.randn(cfg.max, NCLS, dtype=F16)
    labels = _rand_idx(cfg, NCLS, 1).to(F16)  # NOTE: 1-D -> 2-D

    def step(acc, lg, lab):
        nll_sum, count = acc
        nll = -F.log_softmax(lg, dim=1).gather(1, lab.long())
        # lg.shape[0] is the tile size — a static constant per compiled tile.
        tile_rows = torch.full_like(count, lg.shape[0])
        return nll_sum + nll.sum(dim=0, keepdim=True), count + tile_rows

    traced = _reduce_fn(
        cfg.granularity,
        step,
        init=lambda x: (x.new_zeros((1, 1)), x.new_zeros((1, 1))),
        finalize=lambda acc, rows: acc[0] / acc[1],
        cfg=cfg,
    )
    _run_dynamic(
        cfg,
        traced,
        [logits, labels],
        lambda lg, lab: F.cross_entropy(lg.float(), lab[:, 0].long()).reshape(1, 1),
        ACC_ATOL,
        ACC_RTOL,
    )


def _sort_roundtrip(x):
    idx = x.argsort(dim=0)  # permutation index, full tile shape
    y = torch.gather(x, 0, idx)  # sorted
    inv_idx = idx.argsort(dim=0)  # inverse permutation
    return torch.gather(y, 0, inv_idx)  # recovers x


@_xfail_gather_index_conversion("argsort/gather roundtrip")
def test_sort_gather_scatter_roundtrip():
    """argsort -> gather -> inverse gather — permute rows then unpermute; z == x."""
    cfg = _CFG["sort_gather_scatter_roundtrip"]
    torch.manual_seed(53)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    traced = _map_fn(cfg.granularity, _sort_roundtrip, cfg)
    _run_dynamic(cfg, traced, [x], lambda a: a.float())


def _reverse_rows(x):
    n = x.shape[0]
    idx = torch.arange(n - 1, -1, -1, dtype=torch.int64, device=x.device)
    return x.index_select(0, idx)


def test_reverse_with_arange_index_select():
    """x.index_select(0, arange(n-1,-1,-1)) — reverse the rows of every tile."""
    cfg = _CFG["reverse_with_arange_index_select"]
    torch.manual_seed(54)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    _map_test(cfg, _reverse_rows, [x], FP16_ATOL, FP16_RTOL)


# ---------------------------------------------------------------------------
# Section G — backward
# ---------------------------------------------------------------------------
# ``.backward()`` cannot run inside a for_each_tile body (the body must be a
# pure tensor computation), so the body is the gradient formula autograd emits
# for ``out.sum()`` (grad_out = ones), written out with the same index ops.
# The CPU reference is real autograd on every tile, in fp32.


def _grad_ref(fwd, wrt):
    """Per-tile CPU autograd of ``fwd(*args).sum()`` w.r.t. the args at ``wrt``."""

    def ref(*args):
        leaves = [
            a.detach().clone().requires_grad_(True) if i in wrt else a
            for i, a in enumerate(args)
        ]
        fwd(*leaves).sum().backward()
        grads = tuple(leaves[i].grad for i in wrt)
        return grads if len(grads) > 1 else grads[0]

    return ref


def _backward_test(cfg, grad_op, fwd, hosts, wrt, atol=ATOL, rtol=RTOL):
    traced = _map_fn(cfg.granularity, grad_op, cfg)
    ref = _per_tile(_grad_ref(fwd, wrt), cfg.granularity)
    _run_dynamic(cfg, traced, hosts, ref, atol, rtol)


@_xfail_gather_index_conversion("backward of gather")
def test_backward_gather():
    """torch.gather(x, 0, i) + backward — grad_x via scatter_add."""
    cfg = _CFG["backward_gather"]
    torch.manual_seed(60)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, COLS, DEPTH)
    _backward_test(
        cfg,
        lambda a, idx: torch.zeros_like(a).scatter_add(0, idx, torch.ones_like(a)),
        _gather0,
        [x, i],
        (0,),
        ACC_ATOL,
        ACC_RTOL,
    )


# TODO(#4472): store value of unexpected type Constant; when fixed remove the
# pytest.raises wrapper and @expects_raise.
@expects_raise
def test_backward_scatter():
    """torch.scatter(x, 0, i, s) + backward — grads w.r.t. x and s."""
    cfg = _CFG["backward_scatter"]
    torch.manual_seed(61)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _perm_idx(cfg, COLS, DEPTH)
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)

    def grad_op(a, idx, src):
        g = torch.ones_like(a)
        return torch.scatter(g, 0, idx, 0.0), torch.gather(g, 0, idx)

    with pytest.raises(InductorError, match="store value of unexpected type"):
        _backward_test(
            cfg,
            grad_op,
            lambda a, idx, src: torch.scatter(a, 0, idx, src),
            [x, i, s],
            (0, 2),
        )


@_xfail_gather_index_conversion("backward of scatter_add")
def test_backward_scatter_add():
    """torch.scatter_add(x, 0, i, s) + backward — duplicate indices."""
    cfg = _CFG["backward_scatter_add"]
    torch.manual_seed(62)
    x = torch.zeros(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity // 2, COLS, DEPTH)
    s = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)

    def grad_op(a, idx, src):
        g = torch.ones_like(a)
        return g, torch.gather(g, 0, idx)

    _backward_test(
        cfg,
        grad_op,
        lambda a, idx, src: torch.scatter_add(a, 0, idx, src),
        [x, i, s],
        (0, 2),
    )


@_xfail_gather_index_conversion("backward of scatter_reduce (sum, mean)")
@pytest.mark.parametrize("reduce", ["sum", "mean"])
def test_backward_scatter_reduce(reduce):
    """torch.scatter_reduce(…, include_self=True) + backward — sum and mean."""
    cfg = _CFG["backward_scatter_reduce"]
    torch.manual_seed(63)
    x = torch.full((cfg.max, COLS, DEPTH), 0.5, dtype=F16)
    s = torch.full((cfg.max, COLS, DEPTH), 0.5, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity // 2, COLS, DEPTH)

    def grad_op(a, idx, src):
        g = torch.ones_like(a)
        if reduce == "mean":  # every slot averages itself plus its sources
            g = g / torch.ones_like(a).scatter_add(0, idx, torch.ones_like(src))
        return g, torch.gather(g, 0, idx)

    _backward_test(
        cfg,
        grad_op,
        lambda a, idx, src: torch.scatter_reduce(
            a, 0, idx, src, reduce=reduce, include_self=True
        ),
        [x, i, s],
        (0, 2),
        ACC_ATOL,
        ACC_RTOL,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="index_add in backward of index_select with duplicate indices keeps last value instead of summing, #4411",
)
def test_backward_index_select():
    """x.index_select(0, i) + backward — grad_x via index_add."""
    cfg = _CFG["backward_index_select"]
    torch.manual_seed(64)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, 1)  # NOTE: 1-D -> 2-D
    _backward_test(
        cfg,
        lambda a, idx: torch.zeros_like(a).index_add(
            0, idx.squeeze(1), torch.ones_like(a)
        ),
        lambda a, idx: a.index_select(0, idx.squeeze(1)),
        [x, i],
        (0,),
        ACC_ATOL,
        ACC_RTOL,
    )


@_xfail_gather_index_conversion("backward of take_along_dim")
def test_backward_take_along_dim0():
    """torch.take_along_dim(x, i, 0) + backward — grad_x is a scatter_add."""
    cfg = _CFG["backward_take_along_dim0"]
    torch.manual_seed(65)
    x = torch.randn(cfg.max, COLS, DEPTH, dtype=F16)
    i = _rand_idx(cfg, cfg.granularity, COLS, DEPTH)
    _backward_test(
        cfg,
        lambda a, idx: torch.zeros_like(a).scatter_add(0, idx, torch.ones_like(a)),
        lambda a, idx: torch.take_along_dim(a, idx, 0),
        [x, i],
        (0,),
        ACC_ATOL,
        ACC_RTOL,
    )


def test_backward_segment_sum():
    """zeros(SEG, COLS).index_add_(0, seg, x) + backward — static output, dyn grad.

    grad_x[r] = grad_out[seg[r]]: a row gather from the (SEG, COLS) ones, so
    each tile of the gradient depends only on that tile of ``seg``.
    """
    cfg = _CFG["backward_segment_sum"]
    torch.manual_seed(66)
    x = torch.randn(cfg.max, COLS, dtype=F16)
    seg = _rand_idx(cfg, SEG, 1)  # NOTE: 1-D -> 2-D

    def grad_op(a, sg):
        grad_out = torch.ones(SEG, COLS, dtype=a.dtype, device=a.device)
        return grad_out.index_select(0, sg.squeeze(1))

    _backward_test(
        cfg,
        grad_op,
        lambda a, sg: torch.zeros(SEG, COLS).index_add(0, sg[:, 0], a),
        [x, seg],
        (0,),
    )


# ---------------------------------------------------------------------------
# Section H — strides (non-contiguous operands)
# ---------------------------------------------------------------------------


@_xfail_index_stick_dim("gather on a non-contiguous operand", "#4321")
def test_noncontiguous_gather0_transposed_x():
    """torch.gather(x, 0, i) — x is built as a transpose of (COLS, n)."""
    cfg = _CFG["noncontiguous_gather0_transposed_x"]
    torch.manual_seed(70)
    base = torch.randn(COLS, cfg.max, dtype=F16)
    x = base.t()  # (max, COLS), strides (1, max)
    assert not x.is_contiguous()
    i = _rand_idx(cfg, cfg.granularity, COLS)
    _map_test(cfg, _gather0, [x, i])


@_xfail_index_stick_dim("scatter_add on a non-contiguous operand", "#4409")
def test_noncontiguous_scatter_add_transposed_self():
    """torch.scatter_add(x, 0, i, s) — x built as a transpose, duplicate indices."""
    cfg = _CFG["noncontiguous_scatter_add_transposed_self"]
    torch.manual_seed(71)
    base = torch.randn(COLS, cfg.max, dtype=F16)
    x = base.t()  # (max, COLS), strides (1, max)
    assert not x.is_contiguous()
    i = _rand_idx(cfg, cfg.granularity // 2, COLS)
    s = torch.randn(cfg.max, COLS, dtype=F16)
    _map_test(
        cfg,
        lambda a, idx, src: torch.scatter_add(a, 0, idx, src),
        [x, i, s],
        ACC_ATOL,
        ACC_RTOL,
    )
