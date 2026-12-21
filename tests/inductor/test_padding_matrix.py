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

"""The buffer-padding test matrix (#7064; #741, milestone 1).

Padding lets a dim of awkward extent (61 rows, 7 sticks) split evenly across
the cores (core division) or into equal sequential tiles (coarse tiling). Each
test is one case of #7064 and names it by ID (CD core division, CT coarse
tiling, X tiled on one dim and split on another, B both on one dim). Cases that
already have a test elsewhere are not repeated here: ``CASE_INDEX`` maps every
case to its tests, in this file or another.

Variants of a case:

- **manual**: the graph input arrives padded on the device (host shape
  unchanged, ``valid_elements`` holding the real extent), and for tiling cases
  every op is forced to one tiling. It passes today, or pins today's
  behaviour with a ``TODO(#741)`` naming the stage that changes it.
- **auto**: the same op on an unpadded input, so padding has to come from the
  compiler. A core-division auto variant compiles but does not split; it is a
  strict xfail that must fail with ``_SplitMismatch``, the error of its kernel
  check, so a wrong value or any other failure still fails it. It checks only
  the kernels that compute the case, which must end the kernel list: the copy
  that pads a graph input may come before them. A coarse-tiling auto variant
  keeps the forced tiling, and is refused today because the last tile would
  read past the input; it asserts that refusal (``@expects_raise``), and
  becomes a positive test when the pad copy lands.
- **control**: the same op on an extent that already divides, unpadded. Both
  solvers must leave it unpadded.

Each kernel is checked as codegen emits it: its op, and the extent and core
split of every dim of its iteration space, written *extent/split* as in
#7064. Comparing every kernel also checks that the compile added no pad or
copy kernels, and no kernel runs outside an OpSpec (an eager fallback or an
extern kernel).

Every setting a case depends on (LX and HBM-pool planning, co-optimization,
coarse tiling, the solver) is set by the test, at its default unless the case
says otherwise, so the environment variables behind them cannot change a
result.

Inputs are multiples of 1/4 in [-1, 1) (``_quarters``) or, for the sums and
matmuls, integers in {-1, 0, 1} (``_signs``). Every value the ops compute is
exact in fp16 and dl16, so outputs are compared with CPU with ``atol=rtol=0``;
for a sum or a matmul, ``_assert_exact_in_dl16`` bounds every partial sum, in
any order of accumulation.
"""

import dataclasses
import importlib
import math
import os
import sys
from collections.abc import Callable, Sequence
from unittest.mock import patch

import pytest
import regex as re
import torch
from torch._inductor import config as t_inductor_config
from torch._inductor.exc import InductorError
from torch._inductor.ir import ComputedBuffer
from torch._inductor.utils import run_and_get_code

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor import config as ts_inductor_config
from torch_spyre._inductor import passes as ts_passes
from torch_spyre._inductor.propagate_hints import spyre_hint
from torch_spyre._inductor.scratchpad import boundary_clones
from torch_spyre._inductor.scratchpad import utils as scratchpad_utils
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec
from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor.loop_node import flat_view
from torch_spyre._inductor.optimizer import residency as residency_module

sys.path.insert(0, os.path.dirname(__file__))
from utils_inductor import expects_raise, strict_xfail  # noqa: E402
from test_padding import _RecordLayouts  # noqa: E402
from test_solver_auto_coarse_tiling import (  # noqa: E402
    _CHOSEN_TILINGS,
    CollectTilingPasses,
    _describe,
    _nest_mismatch,
    _nests,
)

try:
    from ortools.sat.python import cp_model  # noqa: F401

    _HAS_ORTOOLS = True
except ImportError:
    _HAS_ORTOOLS = False

_NEEDS_ORTOOLS = pytest.mark.skipif(not _HAS_ORTOOLS, reason="cpsat needs ortools")
_CPSAT = pytest.param("cpsat", marks=_NEEDS_ORTOOLS)
_SA = "simulated_annealing"
# The environment overlay of #7064: both co-optimizing solvers.
_SOLVERS = [_CPSAT, _SA]

_P = "test_padding.py::TestPaddedInputCoreDivision::"
_T = "test_solver_auto_coarse_tiling.py::PaddedBufferTilingTests::"
_M = "test_padding_matrix.py::"

# Every case of #7064, with the tests that cover it: pytest node ids under
# tests/inductor, without parameters. ``test_case_index`` checks that each
# names a test that exists.
CASE_INDEX: dict[str, tuple[str, ...]] = {
    # Core division: padding from the core split.
    "CD1": (_P + "test_pointwise_splits_padded_rows", _M + "TestCD1PointwiseOverlay"),
    "CD2": (
        _P + "test_pointwise_intermediates_land_in_lx",
        _M + "TestCD2ChainOverlay",
    ),
    "CD3": (_P + "test_pointwise_output_keeps_valid_elements",),
    "CD4": (_P + "test_padded_input_read_twice_is_cloned_into_lx",),
    "CD5": (_M + "TestCoreDivisionCases::test_cd5_sum_over_the_stick_dim",),
    "CD6": (
        _M + "TestCoreDivisionCases::test_cd6_sum_over_the_padded_rows",
        _P + "test_row_reduction_reader_keeps_padded_intermediate_out_of_lx",
    ),
    "CD7": (_M + "TestCoreDivisionCases::test_cd7_matmul_padded_on_m",),
    "CD8": (_M + "TestCoreDivisionCases::test_cd8_matmul_padded_on_n",),
    "CD9": (_M + "TestCoreDivisionCases::test_cd9_matmul_padded_on_k",),
    "CD10": (
        _M + "TestCoreDivisionCases::test_cd10_pointwise_padded_past_the_next_stick",
    ),
    "CD11": (
        _M + "TestCoreDivisionCases::test_cd11_restickify_of_a_padded_input",
        _M + "TestCoreDivisionCases::test_cd11_transposed_read_needs_no_restickify",
    ),
    "CD12": (_M + "TestCoreDivisionCases::test_cd12_too_small_to_split",),
    "CD13": (_M + "TestCoreDivisionCases::test_cd13_no_growth_into_live_rows",),
    "CD14": (_M + "TestCoreDivisionCases::test_cd14_gather_is_not_grown",),
    "CD15": (_M + "TestCoreDivisionCases::test_cd15_columns_divide",),
    "CD16": (_M + "TestCoreDivisionCases::test_cd16_without_lx_planning",),
    # Coarse tiling: padding from the tile count.
    "CT1": (_T + "test_tiles_the_padded_dim",),
    "CT2": (_T + "test_tiles_beside_padded_sticks",),
    "CT3": (_T + "test_tiles_a_padded_dim_unevenly",),
    "CT4": (_T + "test_tiles_a_chain_unevenly", _M + "TestCT4ChainOverlay"),
    "CT5": (_T + "test_tiles_a_padded_middle_dim_unevenly",),
    "CT6": (_T + "test_tiles_a_row_sum_unevenly_into_a_padded_output",),
    "CT7": (_T + "test_tiles_a_row_sum_chain_unevenly",),
    "CT8": (_M + "TestCT8ChainOnCoresOverlay",),
    "CT9": (_T + "test_uneven_tiling_of_an_unpadded_input_is_refused",),
    "CT10": (_T + "test_uneven_tiling_of_the_stick_dim_is_refused",),
    "CT11": (_T + "test_uneven_tiling_of_an_in_place_update_is_refused",),
    "CT12": (_T + "test_uneven_tiling_of_a_gather_is_refused",),
    "CT13": (
        _M + "TestCoarseTilingCases::test_ct13_uneven_reduction_tiling_is_refused",
        _M + "TestCoarseTilingCases::test_ct13_control_even_reduction_tiling",
    ),
    # Tiled on one dim, split on another.
    "X1": (
        _M + "TestTiledBesideASplit::test_x1_padded_dim_beside_the_tiled_one",
        _M + "TestTiledBesideASplit::test_x1_unpadded_operand_keeps_the_extent",
        _M + "TestTiledBesideASplit::test_x1_broadcast_bias",
        _T + "test_tiles_beside_a_padded_dim",
        _T + "test_tiles_beside_a_padded_dim_the_size_of_another",
    ),
    "X2": (
        _M + "TestTiledBesideASplit::test_x2_manual",
        _M + "TestTiledBesideASplit::test_x2_auto_is_refused",
        _M + "TestTiledBesideASplit::test_x2_control",
    ),
    "X3": (
        _M + "TestTiledBesideASplit::test_x3_both_dims_padded",
        _M + "TestTiledBesideASplit::test_x3_untiled",
    ),
    # Tiled and split on one dim.
    "B1": (_M + "TestB1TileNotRoundedToTheSplitOverlay",),
    "B2": (
        _T + "test_tiles_unevenly_under_a_core_split_that_does_not_divide_the_tile",
    ),
    "B3": (_M + "TestBothOnOneDim::test_b3_tile_that_the_split_divides",),
}


def test_case_index():
    """Every node id in ``CASE_INDEX`` names a test class or method that
    exists, so a rename cannot leave the index pointing nowhere.

    ``instantiate_parametrized_tests`` replaces a parametrized method with one
    per parameter set (``test_x`` becomes ``test_x_rows_61_...``), each made
    with ``functools.wraps``, so it keeps ``test_x`` as its ``__name__``. A
    test whose name only starts with ``test_x`` does not count.
    """
    for case, node_ids in CASE_INDEX.items():
        for node_id in node_ids:
            file, *path = node_id.split("::")
            obj = importlib.import_module(file.removesuffix(".py"))
            for name in path:
                if hasattr(obj, name):
                    obj = getattr(obj, name)
                    continue
                instances = [
                    attr
                    for attr in dir(obj)
                    if getattr(getattr(obj, attr), "__name__", None) == name
                ]
                assert instances, f"{case}: {node_id} does not exist"
                obj = None


_NO_SOLVER_PADS = (
    "TODO(#741) stages 6-7: the solvers do not choose padding yet, so the "
    "unpadded rows keep their extent and do not split"
)


def _tile(dim: int, count: int, *, reduction: bool = False) -> TileSpec:
    """Host dim ``dim`` tiled ``count`` ways, as a reduction tile axis if
    ``reduction``."""
    return TileSpec((TileAxis(host_dim=dim, count=count, is_reduction=reduction),))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _quarters(*shape: int, seed: int = 741) -> torch.Tensor:
    """Multiples of 1/4 in [-1, 1): exact in fp16 and dl16 through the adds and
    small multiplies the cases run."""
    gen = torch.Generator().manual_seed(seed)
    return (torch.randint(-4, 4, shape, generator=gen) / 4).half()


def _signs(*shape: int, seed: int = 741) -> torch.Tensor:
    """Integers in {-1, 0, 1}, for the sums and matmuls: see
    ``_assert_exact_in_dl16``."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, shape, generator=gen).half()


# dl16, Spyre's on-device format, has 10 significant bits (fp16 has 11).
_DL16_SIGNIFICANT_BITS = 10


def _assert_exact_in_dl16(a: torch.Tensor, b: torch.Tensor) -> None:
    """Every partial sum of ``a @ b``, in any order of accumulation, is exact in
    dl16.

    ``a`` and ``b`` hold multiples of a step (1 or 1/4), so every product is a
    multiple of the product of their steps, and every partial sum of the K
    products of an output is a multiple of it no larger than K * max|a| *
    max|b|. A multiple of a power of two is exact in dl16 when it is at most
    2**10 steps. A sum over a dim is the case of ``b`` all ones.

    The bound does not depend on the seed or on how the device orders the
    accumulation, so a failure here means the inputs changed, not the padding.
    """

    def step(t):
        for s in (1.0, 0.25):
            if torch.equal(t.float() / s, (t.float() / s).round()):
                return s
        raise AssertionError(f"not a multiple of 1/4: {t}")

    k = a.shape[-1]
    assert b.shape[-2] == k, (a.shape, b.shape)
    bound = k * a.abs().max().item() * b.abs().max().item()
    steps = bound / (step(a) * step(b))
    assert steps <= 2**_DL16_SIGNIFICANT_BITS, (
        f"a partial sum may reach {bound}, {steps} steps: not exact in dl16"
    )


def _on_device(x_cpu: torch.Tensor, pads: dict[int, int] | None = None):
    """``x_cpu`` on the device, with device dims ``pads`` (``{device dim:
    extent}``) padded past the default layout. ``valid_elements`` keeps the
    real extents, so the padding is device-only."""
    if not pads:
        return x_cpu.to(DEVICE_NAME)
    base = SpyreTensorLayout(list(x_cpu.shape), x_cpu.dtype)
    device_size = list(base.device_size)
    for dim, extent in pads.items():
        assert device_size[dim] < extent, (device_size, dim, extent)
        device_size[dim] = extent
    stl = SpyreTensorLayout(
        device_size, base.stride_map, base.device_dtype, base.valid_elements
    )
    return x_cpu.to(device=DEVICE_NAME, device_layout=stl)


# ---------------------------------------------------------------------------
# What the compile did
# ---------------------------------------------------------------------------

# One kernel: its OpSpec's op, then "extent/split" for each dim of its
# iteration space (c0, c1, ...), e.g. ("mul", "64/4", "64/1").
Kernel = tuple[str, ...]

# Fields between op= and iteration_space= (is_reduction=...) hold no braces.
_OP_SPEC = re.compile(r"op='([^']+)',[^{}]*?iteration_space=\{([^}]*)\}")
_DIM = re.compile(r"sympify\('c(\d+)'\): \(sympify\('(\d+)'\),\s*(\d+)\)")
# Ways a compiled graph can run work outside an OpSpec.
_NOT_OP_SPECS = ("_run_compiled_fallback(", "extern_kernels.")


class _SplitMismatch(AssertionError):
    """The kernels differ from the expected ones. The auto variants' strict
    xfails expect this error and no other."""


def _kernels(codes: Sequence[str]) -> list[Kernel]:
    """Every OpSpec in ``codes``, in order, as a ``Kernel``. Fails if any work
    runs outside an OpSpec."""
    for source in codes:
        for marker in _NOT_OP_SPECS:
            assert marker not in source, f"{marker} in the compiled graph"
    kernels = []
    for source in codes:
        specs = _OP_SPEC.findall(source)
        assert len(specs) == source.count("iteration_space="), "unparsed OpSpec"
        for op, space in specs:
            dims = {int(c): f"{e}/{s}" for c, e, s in _DIM.findall(space)}
            assert dims, f"unparsed iteration space {space!r}"
            kernels.append((op, *(dims[c] for c in sorted(dims))))
    return kernels


def _check_kernels(codes: Sequence[str], expected: Sequence[Kernel]) -> None:
    """The compile emitted exactly the kernels ``expected``, in order."""
    kernels = _kernels(codes)
    if kernels != list(expected):
        raise _SplitMismatch(f"kernels {kernels}, expected {list(expected)}")


def _check_kernels_end_with(codes: Sequence[str], expected: Sequence[Kernel]):
    """The compile's last kernels are ``expected``, in order. Kernels before
    them, such as the copy that pads a graph input, are allowed."""
    kernels = _kernels(codes)
    if kernels[len(kernels) - len(expected) :] != list(expected):
        raise _SplitMismatch(f"kernels {kernels}, expected to end with {expected}")


def _check_layout(out: torch.Tensor, device_size, valid_elements) -> None:
    stl = out.device_tensor_layout()
    assert list(stl.device_size) == list(device_size), stl
    assert dict(stl.valid_elements) == dict(valid_elements), stl


def _check_exact(out: torch.Tensor, ref: torch.Tensor) -> None:
    torch.testing.assert_close(out.cpu(), ref, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# Compiling
# ---------------------------------------------------------------------------


# The settings the cases depend on, at their defaults: set here so that the
# environment variables behind them (LX_PLANNING, CO_OPTIMIZING_LX_PLANNING,
# HBM_POOL_PLANNING, AUTO_COARSE_TILING, LAYOUT_SOLVER) cannot change a case.
_SETTINGS = {
    "lx_planning": True,
    "co_optimizing_lx_planning": True,
    "hbm_pool_planning": True,
    "auto_coarse_tiling": False,
    "layout_solver": "cpsat",
}


def _compile(fn: Callable, args: Sequence, cpu_args: Sequence, **config):
    """Compile and run ``fn`` on ``args`` under ``_SETTINGS`` updated with
    ``config``; check it against CPU exactly and return the output and the
    generated source.

    ``run_and_get_code`` resets Dynamo, so every call compiles afresh.
    """
    with (
        torch.no_grad(),
        t_inductor_config.patch(force_disable_caches=True),
        ts_inductor_config.patch({**_SETTINGS, **config}),
    ):
        out, codes = run_and_get_code(torch.compile(fn, dynamic=False), *args)
    # The reference runs in fp32; every value it computes is exact in fp16.
    _check_exact(out, fn(*(a.float() for a in cpu_args)).half())
    return out, codes


def _compile_tiled(
    fn: Callable,
    x_cpu: torch.Tensor,
    pads: dict[int, int] | None,
    spec: TileSpec,
    *,
    others: Sequence[torch.Tensor] = (),
    sencores: int = 4,
    solver: str = "cpsat",
):
    """Compile ``fn`` on ``x_cpu`` (device dims ``pads`` padded), then
    ``others`` in their default, unpadded layouts, with every op forced to
    tiling ``spec``; check it against CPU exactly and return the output, the
    generated source and the tiling applied.

    The forced tiling keeps the core split the solve chose for the untiled op,
    so a tile must still be large enough for that split.
    """
    x = _on_device(x_cpu, pads)

    def chosen(graph, allocation):
        return {
            op.get_operation_name(): spec
            for op in flat_view(graph.operations)
            if isinstance(op, ComputedBuffer)
        }

    CollectTilingPasses.tiling = {}
    with (
        patch.object(ts_passes, "CustomPreSchedulingPasses", CollectTilingPasses),
        patch(_CHOSEN_TILINGS, chosen),
    ):
        out, codes = _compile(
            fn,
            [x, *(_on_device(o) for o in others)],
            [x_cpu, *others],
            sencores=sencores,
            co_optimizing_lx_planning=True,
            auto_coarse_tiling=True,
            layout_solver=solver,
            allow_all_ops_in_lx_planning=True,
        )
    return out, codes, CollectTilingPasses.tiling


def _check_one_nest(tiling, counts: tuple[int, ...]) -> None:
    nests = list(_nests(tiling).values())
    assert len(nests) == 1, _describe(tiling)
    mismatch = _nest_mismatch(nests[0], counts)
    assert mismatch is None, f"{mismatch}\n{_describe(tiling)}"


# Device dims of a 2-D [rows, cols] tensor: [sticks, rows, 64].
_ROWS = 1
_STICKS = 0


def _row_valid(rows: int, cols: int = 64) -> dict:
    return {(0, 2): cols, (1,): rows}


# ===========================================================================
# Core division: padding from the core split
# ===========================================================================


def _double(t):
    """The pointwise op of most cases: one ``mul`` kernel."""
    return 2 * t


# The sizes of CD1 and CD2: (rows, rows padded, cores).
_CD_SIZES = [
    pytest.param((61, 64, 4), id="61_in_64_on_4"),
    pytest.param((251, 256, 8), id="251_in_256_on_8"),
]

# TODO(#741) stage 6: a graph input's layout is fixed, so padding it takes a
# copy. The CD1 and CD2 auto variants allow that copy before the kernels they
# check. For one pointwise op the copy may cost more than the split saves, and
# pricing may then rightly leave the rows unpadded: decide these variants'
# outcome then.


class TestCD1PointwiseOverlay:
    """CD1: ``2 * t`` on 61 rows on 4 cores, or 251 on 8. Padded to 64 (256),
    it splits 64/4 (256/8).

    The manual case at its default solver is
    ``TestPaddedInputCoreDivision.test_pointwise_splits_padded_rows`` in
    ``test_padding.py``; this is its environment overlay.
    """

    @staticmethod
    def _split(padded, cores) -> list[Kernel]:
        return [("mul", f"{padded}/{cores}", "64/1")]

    @pytest.mark.parametrize("size", _CD_SIZES)
    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_manual(self, solver, size):
        rows, padded, cores = size
        x = _quarters(rows, 64)
        out, codes = _compile(
            _double,
            [_on_device(x, {_ROWS: padded})],
            [x],
            sencores=cores,
            layout_solver=solver,
        )
        _check_kernels(codes, self._split(padded, cores))
        _check_layout(out, [1, padded, 64], _row_valid(rows))

    @pytest.mark.parametrize("coarse_tiling", [False, True])
    @pytest.mark.parametrize("size", _CD_SIZES)
    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_auto(self, request, solver, size, coarse_tiling):
        """CD1 on an unpadded input: the solver must choose to pad. See the
        stage 6 TODO above ``TestCD1PointwiseOverlay``."""
        strict_xfail(request, _SplitMismatch, _NO_SOLVER_PADS)
        rows, padded, cores = size
        x = _quarters(rows, 64)
        _, codes = _compile(
            _double,
            [_on_device(x)],
            [x],
            sencores=cores,
            layout_solver=solver,
            auto_coarse_tiling=coarse_tiling,
        )
        _check_kernels_end_with(codes, self._split(padded, cores))

    @pytest.mark.parametrize("size", _CD_SIZES)
    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_control(self, solver, size):
        _, padded, cores = size
        x = _quarters(padded, 64)
        out, codes = _compile(
            _double, [_on_device(x)], [x], sencores=cores, layout_solver=solver
        )
        _check_kernels(codes, self._split(padded, cores))
        _check_layout(out, [1, padded, 64], _row_valid(padded))


class TestCD2ChainOverlay:
    """CD2: ``2 * t + 1`` on 61 rows on 4 cores, or 251 on 8. The intermediate
    ``2 * t`` inherits the padding, both ops split 64/4 (256/8), and the
    intermediate stays in LX.

    The manual case at its default solver is
    ``TestPaddedInputCoreDivision.test_pointwise_intermediates_land_in_lx`` in
    ``test_padding.py``; this is its environment overlay.
    """

    @staticmethod
    def _split(padded, cores) -> list[Kernel]:
        return [(op, f"{padded}/{cores}", "64/1") for op in ("mul", "add")]

    @staticmethod
    def _run(x_cpu, pads, solver, cores, **config):
        _RecordLayouts.drain()
        # One intermediate only: no boundary clones of the input or output.
        with (
            patch.object(ts_passes, "CustomPreSchedulingPasses", _RecordLayouts),
            patch.object(residency_module, "clone_at_graph_boundaries", lambda: False),
            patch.object(boundary_clones, "clone_at_graph_boundaries", lambda: False),
            patch.object(scratchpad_utils, "clone_at_graph_boundaries", lambda: False),
        ):
            out, codes = _compile(
                lambda t: 2 * t + 1,
                [_on_device(x_cpu, pads)],
                [x_cpu],
                sencores=cores,
                layout_solver=solver,
                **config,
            )
        # In program order: a copy that pads the input comes before 2 * t.
        intermediates = [r for r in _RecordLayouts.drain().values() if not r.is_output]
        return out, codes, intermediates

    @staticmethod
    def _only(intermediates):
        assert len(intermediates) == 1, intermediates
        return intermediates[0]

    @staticmethod
    def _check_in_lx(intermediate, device_size):
        assert intermediate.device_size == device_size, intermediate
        assert "lx" in intermediate.allocation, "LX planning left it in HBM"
        assert "lx" in intermediate.final_allocation, "demoted out of LX"

    @pytest.mark.parametrize("size", _CD_SIZES)
    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_manual(self, solver, size):
        rows, padded, cores = size
        _, codes, intermediates = self._run(
            _quarters(rows, 64), {_ROWS: padded}, solver, cores
        )
        _check_kernels(codes, self._split(padded, cores))
        self._check_in_lx(self._only(intermediates), [1, padded, 64])

    @pytest.mark.parametrize("coarse_tiling", [False, True])
    @pytest.mark.parametrize("size", _CD_SIZES)
    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_auto(self, request, solver, size, coarse_tiling):
        """CD2 on an unpadded input: the solver must choose to pad. See the
        stage 6 TODO above ``TestCD1PointwiseOverlay``."""
        strict_xfail(request, _SplitMismatch, _NO_SOLVER_PADS)
        rows, padded, cores = size
        _, codes, intermediates = self._run(
            _quarters(rows, 64), None, solver, cores, auto_coarse_tiling=coarse_tiling
        )
        _check_kernels_end_with(codes, self._split(padded, cores))
        self._check_in_lx(intermediates[-1], [1, padded, 64])

    @pytest.mark.parametrize("size", _CD_SIZES)
    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_control(self, solver, size):
        _, padded, cores = size
        _, codes, intermediates = self._run(_quarters(padded, 64), None, solver, cores)
        _check_kernels(codes, self._split(padded, cores))
        self._check_in_lx(self._only(intermediates), [1, padded, 64])


@_NEEDS_ORTOOLS
class TestCoreDivisionCases:
    """Core-division cases of #7064 without an overlay, on cpsat."""

    def test_cd5_sum_over_the_stick_dim(self):
        """CD5: a row-wise sum on 61 rows padded to 64, 4 cores.

        The sum builds its output layout from its host size, and takes the
        input's padded rows (``carry_input_padding``), so the rows grow and
        split 64/4.
        """
        x = _quarters(61, 128)
        _assert_exact_in_dl16(x, torch.ones(128, 1))
        out, codes = _compile(
            lambda t: t.sum(1, keepdim=True),
            [_on_device(x, {_ROWS: 64})],
            [x],
            sencores=4,
        )
        _check_kernels(codes, [("sum", "64/4", "128/1")])
        _check_layout(out, [1, 1, 64, 64], {(0,): 1, (1, 3): 1, (2,): 61})

    def test_cd6_sum_over_the_padded_rows(self):
        """CD6: a sum over 61 rows padded to 64, 4 cores.

        TODO(#741) stage 4: a reduction never grows into padding, whose
        contents are not the sum's identity (0), so the rows stay 61/1. The 64
        columns are one stick, so the sum runs on one core. Once the padding
        holds 0, the rows may grow and split 64/4.

        The other half of CD6, that such a reader keeps a padded intermediate
        out of LX, is ``test_row_reduction_reader_keeps_padded_intermediate_
        out_of_lx`` in ``test_padding.py``.
        """
        x = _signs(61, 64)
        _assert_exact_in_dl16(x.t(), torch.ones(61, 1))
        out, codes = _compile(
            lambda t: t.sum(0), [_on_device(x, {_ROWS: 64})], [x], sencores=4
        )
        _check_kernels(codes, [("sum", "64/1", "61/1")])
        _check_layout(out, [1, 64], {(0, 1): 64})

    def test_cd7_matmul_padded_on_m(self):
        """CD7: ``a @ b`` with ``a``'s 61 rows (M) padded to 64, 4 cores.

        TODO(#741) stage 3: the matmul's output is fresh and unpadded, so M
        stays 61/1; the cores go to N (128/2). Once M may grow, expect 64/4.
        """
        a, b = _signs(61, 128), _signs(128, 128, seed=742)
        _assert_exact_in_dl16(a, b)
        out, codes = _compile(
            lambda x, y: x @ y,
            [_on_device(a, {_ROWS: 64}), _on_device(b)],
            [a, b],
            sencores=4,
        )
        _check_kernels(codes, [("batchmatmul", "61/1", "128/2", "128/1")])
        _check_layout(out, [2, 61, 64], _row_valid(61, 128))

    def test_cd8_matmul_padded_on_n(self):
        """CD8: ``a @ w`` with ``w``'s 7 sticks of columns (N) padded to 8, on
        8 cores.

        TODO(#741) stage 3: the stick dim is not grown
        (``adjust_it_space_for_sticks``), so N splits 448/7, 7 of 8 cores, and
        the output is unpadded. Once it grows, expect 512/8.
        """
        a, w = _signs(64, 128), _signs(128, 448, seed=742)
        _assert_exact_in_dl16(a, w)
        out, codes = _compile(
            lambda x, y: x @ y,
            [_on_device(a), _on_device(w, {_STICKS: 8})],
            [a, w],
            sencores=8,
        )
        _check_kernels(codes, [("batchmatmul", "64/1", "448/7", "128/1")])
        _check_layout(out, [7, 64, 64], _row_valid(64, 448))

    def test_cd9_matmul_padded_on_k(self):
        """CD9: ``a @ w`` with K, 448 (7 sticks), padded to 512 on both
        operands, 4 cores.

        TODO(#741) stage 4: a reduction never grows into padding, whose
        contents are not zero, so K stays 448/1. N is one stick, so the cores
        go to M (64/4).
        """
        a, w = _signs(64, 448), _signs(448, 64, seed=742)
        _assert_exact_in_dl16(a, w)
        out, codes = _compile(
            lambda x, y: x @ y,
            [_on_device(a, {_STICKS: 8}), _on_device(w, {_ROWS: 512})],
            [a, w],
            sencores=4,
        )
        _check_kernels(codes, [("batchmatmul", "64/4", "64/1", "448/1")])
        _check_layout(out, [1, 64, 64], _row_valid(64, 64))

    def test_cd10_pointwise_padded_past_the_next_stick(self):
        """CD10: ``2 * t`` on 448 elements (7 sticks) padded to 8 sticks, split
        7 ways over 8 cores by a hint: unhinted, the cost model keeps a read
        this small on one core (``test_cost_model_loop_operands``).

        TODO(#741) stage 3: the stick dim is not grown, so it splits 448/7, 7
        of 8 cores; the output keeps the 8 sticks. Once it grows, 512 elements
        do not split 7 ways: change the hint to ``{"S": 8}`` and expect 512/8.
        """

        def hinted_double(t):
            with spyre_hint(named_dims=["S"], work_div={"S": 7}):
                return 2 * t

        x = _quarters(448)
        out, codes = _compile(hinted_double, [_on_device(x, {0: 8})], [x], sencores=8)
        _check_kernels(codes, [("mul", "448/7")])
        _check_layout(out, [8, 64], {(0, 1): 448})

    def test_cd11_restickify_of_a_padded_input(self):
        """CD11: ``u + t.t()``, ``t`` 61 x 128 with its 61 rows padded to 64,
        ``u`` 128 x 61 unpadded, 4 cores.

        The add takes the orientation of its first operand, ``u``, whose
        sticks run along the 61. So ``t``, whose sticks run along the 128, is
        restickified: the restickify reads ``t`` over its 61 real rows (61/1)
        and the cores go to the 128 (128/2), as they do for the add.

        TODO(#741) stage 3: the restickify drops the padding, so the 61 stay
        61 in the restickified copy and the output, both unpadded. Whether
        padding should carry through a restickify is stage 3's question.
        """
        t, u = _quarters(61, 128), _quarters(128, 61, seed=742)
        out, codes = _compile(
            lambda v, s: v + s.t(),
            [_on_device(u), _on_device(t, {_ROWS: 64})],
            [u, t],
            sencores=4,
        )
        _check_kernels(
            codes,
            [("ReStickifyOpHBM", "61/1", "128/2"), ("add", "128/2", "61/1")],
        )
        _check_layout(out, [1, 128, 64], _row_valid(128, 61))

    def test_cd11_transposed_read_needs_no_restickify(self):
        """CD11's neighbour: ``t.t() * 2`` on 61 rows padded to 64, 4 cores.

        A pointwise op can take its input's orientation, so it reads ``t``
        transposed and no restickify runs. The output, ``[128, 61]`` in
        ``t``'s orientation, gets a layout built from its host size, which
        takes ``t``'s padded rows (``carry_input_padding``). The rows grow to
        64, and the cost model splits them and the 128 two ways each.
        """
        x = _quarters(61, 128)
        out, codes = _compile(
            lambda t: t.t() * 2, [_on_device(x, {_ROWS: 64})], [x], sencores=4
        )
        _check_kernels(codes, [("mul", "64/2", "128/2")])
        _check_layout(out, [2, 64, 64], _row_valid(61, 128))

    @expects_raise
    @pytest.mark.parametrize("pads", [None, {0: 64}], ids=["unpadded", "padded"])
    def test_cd11_stick_move_onto_merged_carried_rows_is_refused(self, pads):
        """CD11's neighbour: ``t.sum(2).reshape(244, 64).t() @ w``, ``t``
        ``[4, 61, 3, 64]`` with its 61 rows padded to 64 or not.

        The sum takes ``t``'s padded rows (``carry_input_padding``). The matmul
        contracts over the 244, which the sum's output holds as ``Mod(k, 61)``
        on the rows and ``floor(k/61)`` on the 4, so the stick would have to
        move to the rows. 61 rows are not a whole number of sticks, padded or
        not, so the matmul is refused the same way both times. Sizing the rows
        by their device extent let the padded case through to a later, less
        specific error.

        TODO: restickifying onto a dim that is not a whole number of sticks is
        not supported; when it is, this test must become a positive one.
        """
        x, w = _quarters(4, 61, 3, 64), _quarters(244, 64, seed=1)
        with pytest.raises(
            InductorError,
            match="batchmatmul: cannot restickify any input layout of .* to carry",
        ):
            _compile(
                lambda t, v: t.sum(2).reshape(244, 64).t() @ v,
                [_on_device(x, pads), _on_device(w)],
                [x, w],
                sencores=4,
            )

    def test_cd12_too_small_to_split(self):
        """CD12 (negative): ``2 * t`` on 7 rows padded to 8, 8 cores. The op
        iterates the 8 padded rows but is too small to split: one core."""
        x = _quarters(7, 64)
        out, codes = _compile(_double, [_on_device(x, {_ROWS: 8})], [x], sencores=8)
        _check_kernels(codes, [("mul", "8/1", "64/1")])
        _check_layout(out, [1, 8, 64], _row_valid(7))

    def test_cd13_no_growth_into_live_rows(self):
        """CD13 (negative): an op writing 61 rows into a 64-row buffer whose
        other rows are live.

        Its output and its input both have a 64-row device extent, so only the
        output's ``valid_elements`` (64, not 61) says rows 61-63 are live data,
        not padding. Growing into them would overwrite them with ``2 * t``.
        """

        def write_a_slice(t):
            y = t * 1
            y[:61] = t[:61] * 2
            return y

        x = _quarters(64, 64)
        out, codes = _compile(write_a_slice, [_on_device(x)], [x], sencores=4)
        _check_kernels(
            codes,
            [
                ("mul", "61/1", "64/1"),
                ("identity", "64/4", "64/1"),
                ("identity", "61/1", "64/1"),
            ],
        )
        _check_layout(out, [1, 64, 64], _row_valid(64))

    def test_cd14_gather_is_not_grown(self):
        """CD14 (negative): ``t + t[i]`` on 61 rows padded to 64, ``i`` a
        permutation of the 61 rows, 4 cores.

        The ops reading through ``i`` must not grow into rows 61-63: ``i``
        holds 61 indices, so a grown op would read past its end. They stay at
        61 rows (61/1). Their output is unpadded today, which also stops the
        growth; the indirect-access guard on its own is covered by
        ``test_work_division.py::TestPadIterationSpaceIndirect``. The 64-row
        kernel is the input's LX clone (it is read twice), which may grow.
        """
        index = torch.randperm(61, generator=torch.Generator().manual_seed(741))
        index_on_device = index.to(torch.int32).to(DEVICE_NAME)

        def add_gathered(t):
            on_device = t.device.type == DEVICE_NAME
            return t + t[index_on_device if on_device else index]

        x = _quarters(61, 64)
        out, codes = _compile(
            add_gathered, [_on_device(x, {_ROWS: 64})], [x], sencores=4
        )
        _check_kernels(
            codes,
            [
                ("identity", "64/4", "64/1"),
                ("identity", "61/1", "64/1"),
                ("add", "61/1", "64/1"),
            ],
        )
        _check_layout(out, [1, 61, 64], _row_valid(61))

    @pytest.mark.parametrize(
        "pads,kernels,device_size",
        [
            pytest.param(None, [("mul", "61/1", "256/4")], [4, 61, 64], id="unpadded"),
            pytest.param(
                {_ROWS: 64}, [("mul", "64/4", "256/1")], [4, 64, 64], id="padded"
            ),
        ],
    )
    def test_cd15_columns_divide(self, pads, kernels, device_size):
        """CD15 (negative): ``2 * t`` on ``[61, 256]``, 4 cores. The columns
        divide, so nothing needs padding: unpadded, the columns split 256/4.
        Given rows already padded to 64, it splits those instead (64/4);
        either way it uses all 4 cores."""
        x = _quarters(61, 256)
        out, codes = _compile(_double, [_on_device(x, pads)], [x], sencores=4)
        _check_kernels(codes, kernels)
        _check_layout(out, device_size, _row_valid(61, 256))

    def test_cd16_without_lx_planning(self):
        """CD16: CD1 with LX planning off. No solver runs, and the standalone
        work-division pass splits the padded rows 64/4. Manual only: with no
        solver, nothing can choose to pad."""
        x = _quarters(61, 64)
        out, codes = _compile(
            _double, [_on_device(x, {_ROWS: 64})], [x], sencores=4, lx_planning=False
        )
        _check_kernels(codes, [("mul", "64/4", "64/1")])
        _check_layout(out, [1, 64, 64], _row_valid(61))


# ===========================================================================
# Coarse tiling: padding from the tile count
# ===========================================================================


def _chain(t):
    """Three pointwise ops: ``add``, ``mul``, ``sub``."""
    return ((t + 1) * 2) - 3


def _refused_unpadded(tile: int, rows: int):
    """The refusal of an uneven tiling whose last tile reads past an unpadded
    graph input."""
    return pytest.raises(
        InductorError,
        match=re.escape(
            f"tiles of {tile} do not divide range {rows} of buf0, so the last "
            f"tile reads arg0_1 up to {-(-rows // tile) * tile}, but arg0_1 holds "
            f"{rows} there; it would have to arrive padded on the device"
        ),
    )


@dataclasses.dataclass(frozen=True)
class _TiledCase:
    """A forced-tiling case: ``fn`` on ``[rows, *rest]``, every op tiled
    ``spec``; ``padded_rows`` is the row dim's device extent in the manual
    variant. ``kernels`` maps a solver to the kernels it gives (the manual
    variant's, and the auto variant's once it pads)."""

    fn: Callable
    rows: int
    padded_rows: int
    rest: tuple[int, ...]
    spec: TileSpec
    sencores: int
    kernels: dict[str, list[Kernel]]
    control_rows: int
    control_kernels: dict[str, list[Kernel]]

    @property
    def count(self) -> int:
        return self.spec.axes[0].count

    def run(self, rows, pads, solver):
        """Compile the case on ``rows`` rows with device dims ``pads`` padded,
        under ``solver``."""
        return _compile_tiled(
            self.fn,
            _quarters(rows, *self.rest),
            pads,
            self.spec,
            sencores=self.sencores,
            solver=solver,
        )

    def check_manual(self, solver):
        out, codes, tiling = self.run(self.rows, {_ROWS: self.padded_rows}, solver)
        _check_one_nest(tiling, (self.count,))
        _check_kernels(codes, self.kernels[solver])
        cols = math.prod(self.rest)
        device_size = [-(-cols // 64), self.padded_rows, 64]
        _check_layout(out, device_size, _row_valid(self.rows, cols))

    def check_auto_refused(self, solver):
        # TODO(#741) stage 6: pad the graph input with a copy, then check as
        # check_manual does (one nest), with _check_kernels_end_with in place of
        # _check_kernels, since the copy comes before self.kernels.
        tile = -(-self.rows // self.count)
        with _refused_unpadded(tile, self.rows):
            self.run(self.rows, None, solver)

    def check_control(self, solver):
        out, codes, tiling = self.run(self.control_rows, None, solver)
        _check_one_nest(tiling, (self.count,))
        _check_kernels(codes, self.control_kernels[solver])
        cols = math.prod(self.rest)
        device_size = [-(-cols // 64), self.control_rows, 64]
        _check_layout(out, device_size, _row_valid(self.control_rows, cols))


def _per_tile(rows: str) -> list[Kernel]:
    """The kernels of one tile of ``_chain`` on ``[rows, 64]``: its three
    ops, then the copy-out of the last. ``rows`` is "extent/split"."""
    return [(op, rows, "64/1") for op in ("add", "mul", "sub", "identity")]


def _doubled_tile(*dims: str) -> list[Kernel]:
    """The kernels of one tile of ``_double``: the ``mul`` and its copy-out
    (an ``identity``), over ``dims`` ("extent/split" each)."""
    return [("mul", *dims), ("identity", *dims)]


def _add(t, u):
    """``t + u``: one ``add`` kernel."""
    return t + u


def _added_tile(*dims: str) -> list[Kernel]:
    """The kernels of one tile of ``_add``: the ``add`` and its copy-out."""
    return [("add", *dims), ("identity", *dims)]


# A chain of three ops plus the copy-out of its last.
_CT4 = _TiledCase(
    fn=_chain,
    rows=61,
    padded_rows=64,
    rest=(64,),
    spec=_tile(0, 4),
    sencores=4,
    kernels={"cpsat": _per_tile("16/4"), _SA: _per_tile("16/4")},
    control_rows=64,
    control_kernels={"cpsat": _per_tile("16/4"), _SA: _per_tile("16/4")},
)

_CT8 = _TiledCase(
    fn=_chain,
    rows=7,
    padded_rows=8,
    rest=(64,),
    spec=_tile(0, 2),
    sencores=4,
    kernels={"cpsat": _per_tile("4/4"), _SA: _per_tile("4/1")},
    control_rows=8,
    control_kernels={"cpsat": _per_tile("4/4"), _SA: _per_tile("4/1")},
)

_X2 = {
    sencores: _TiledCase(
        fn=_double,
        rows=7,
        padded_rows=8,
        rest=(256,),
        spec=_tile(0, 2),
        sencores=sencores,
        kernels={
            "cpsat": _doubled_tile("4/2", f"256/{sencores // 2}"),
            _SA: _doubled_tile("4/1", "256/4"),
        },
        control_rows=8,
        control_kernels={
            "cpsat": _doubled_tile("4/2", f"256/{sencores // 2}"),
            _SA: _doubled_tile("4/1", "256/2"),
        },
    )
    for sencores in (4, 8)
}

# TODO(#741) stage 2, rounding a tile up to a multiple of the core split: the
# tile becomes 32 rows, which split 32/4 like the control.
_B1 = _TiledCase(
    fn=_double,
    rows=61,
    padded_rows=64,
    rest=(64,),
    spec=_tile(0, 2),
    sencores=4,
    kernels={
        "cpsat": _doubled_tile("31/1", "64/1"),
        _SA: _doubled_tile("31/1", "64/1"),
    },
    control_rows=64,
    control_kernels={
        "cpsat": _doubled_tile("32/4", "64/1"),
        _SA: _doubled_tile("32/4", "64/1"),
    },
)


class _TiledOverlay:
    """The overlay of one forced-tiling case: manual and control under both
    solvers, and the auto variant's refusal."""

    case: _TiledCase

    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_manual(self, solver):
        self.case.check_manual(solver)

    @expects_raise
    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_auto_is_refused(self, solver):
        self.case.check_auto_refused(solver)

    @pytest.mark.parametrize("solver", _SOLVERS)
    def test_control(self, solver):
        self.case.check_control(solver)


class TestCT4ChainOverlay(_TiledOverlay):
    """CT4: a chain of three pointwise ops on 61 rows padded to 64, tiled 4 x
    16 rows; each tile splits 16/4. The intermediates are tiles of the loop.

    The manual case on cpsat is
    ``PaddedBufferTilingTests.test_tiles_a_chain_unevenly`` in
    ``test_solver_auto_coarse_tiling.py``; this is its environment overlay.
    """

    case = _CT4


class TestCT8ChainOnCoresOverlay(_TiledOverlay):
    """CT8: the chain of CT4 on 7 rows padded to 8, tiled 2 x 4 rows, 4 cores.

    On cpsat each tile splits 4/4. On simulated annealing it does not split
    (4/1), and does not on the unpadded 8-row control either: the solve gives
    the untiled op one core, and the forced tiling keeps that.
    """

    case = _CT8


@_NEEDS_ORTOOLS
class TestCoarseTilingCases:
    """Coarse-tiling cases of #7064 without an overlay, on cpsat."""

    @expects_raise
    def test_ct13_uneven_reduction_tiling_is_refused(self):
        """CT13: a sum over 61 rows padded to 64, the reduction tiled 4 ways.

        TODO(#741) stage 4: tiling a reduction unevenly needs the padding to
        hold the reduction's identity (0); until then it is refused.
        """
        with pytest.raises(
            InductorError,
            match=re.escape(
                "reduction dim 0 range 61 is not divisible by loop_count 4"
            ),
        ):
            _compile_tiled(
                lambda t: t.sum(0),
                _quarters(61, 64),
                {_ROWS: 64},
                _tile(0, 4, reduction=True),
            )

    def test_ct13_control_even_reduction_tiling(self):
        """CT13's control: the same sum over 64 unpadded rows, tiled 2 ways.

        Kernels: the accumulator's fill (an ``identity``), the partial sum of a
        tile (32 rows), and the ``add`` that combines it into the
        accumulator.
        """
        out, codes, tiling = _compile_tiled(
            lambda t: t.sum(0),
            _quarters(64, 64),
            None,
            _tile(0, 2, reduction=True),
        )
        _check_kernels(
            codes,
            [("identity", "64/1"), ("sum", "64/1", "32/1"), ("add", "64/1")],
        )
        _check_layout(out, [1, 64], {(0, 1): 64})

    @_NEEDS_ORTOOLS
    def test_tiled_reduction_keeps_carried_padding(self):
        """A sum over the 4 of ``[4, 61, 64]``, the 61 padded to 64, the
        reduction tiled 2 ways.

        The sum's output, ``[61, 64]``, takes the input's padded rows during
        layout propagation (#741 stage 1 item 1). Coarse tiling runs after
        propagation, and the fill, the partial sum and the combine that write
        its accumulator all take that padded layout. All three grow to the 64
        rows, the sum and the combine inside the tile loop too (#741 stage 2).
        All three split them 4 ways.
        """
        # Device dims [d1, sticks, d0, 64].
        out, codes, tiling = _compile_tiled(
            lambda t: t.sum(0),
            _quarters(4, 61, 64),
            {0: 64},
            _tile(0, 2, reduction=True),
        )
        _check_kernels(
            codes,
            [
                ("identity", "64/4", "64/1"),
                ("sum", "64/4", "64/1", "2/1"),
                ("add", "64/4", "64/1"),
            ],
        )
        _check_layout(out, [1, 64, 64], _row_valid(61))


# ===========================================================================
# Tiled on one dim, split on another
# ===========================================================================


class TestTiledBesideASplit:
    """X cases: one dim tiled, the cores on another. When tiling and division
    are chosen separately, a tiled dim is held to a core split of 1, so this is
    the usual configuration."""

    @_NEEDS_ORTOOLS
    def test_x1_padded_dim_beside_the_tiled_one(self):
        """X1: ``2 * t`` on ``[4, 61, 64]``, the 61 padded to 64, tiled 2 ways
        on the 4, 4 cores.

        Inside the tile loop the padded 61 grows to 64 and splits 64/2 beside
        the tile's 2 rows (2/2), so each tile uses all 4 cores.
        """
        # Device dims [d1, sticks, d0, 64].
        out, codes, tiling = _compile_tiled(
            _double, _quarters(4, 61, 64), {0: 64}, _tile(0, 2)
        )
        _check_one_nest(tiling, (2,))
        _check_kernels(codes, _doubled_tile("2/2", "64/2", "64/1"))
        _check_layout(out, [64, 1, 4, 64], {(0,): 61, (1, 3): 64, (2,): 4})

    @_NEEDS_ORTOOLS
    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((4, 61, 64), id="same_shape"),
            pytest.param((61, 64), id="broadcast_over_the_tiled_dim"),
        ],
    )
    def test_x1_unpadded_operand_keeps_the_extent(self, shape):
        """X1 plus an unpadded operand: ``t + u``, ``u`` holding only the 61
        rows on the device.

        Growing the 61 to 64 inside the tile loop would read past ``u``, so
        each tile keeps its 61 rows, which do not split: 2 cores.
        """
        _, codes, tiling = _compile_tiled(
            _add,
            _quarters(4, 61, 64),
            {0: 64},
            _tile(0, 2),
            others=[_quarters(*shape, seed=742)],
        )
        _check_one_nest(tiling, (2,))
        _check_kernels(codes, _added_tile("2/2", "61/1", "64/1"))

    @_NEEDS_ORTOOLS
    def test_x1_broadcast_bias(self):
        """X1 plus a ``[64]`` bias: ``t + b``. The bias does not read the 61,
        so it does not stop the 61 growing. The add's output, built from its
        host size, takes ``t``'s padded rows (``carry_input_padding``), so each
        tile splits 64/2 beside the tile's 2 rows, as in X1."""
        out, codes, tiling = _compile_tiled(
            _add,
            _quarters(4, 61, 64),
            {0: 64},
            _tile(0, 2),
            others=[_quarters(64, seed=742)],
        )
        _check_one_nest(tiling, (2,))
        _check_kernels(codes, _added_tile("2/2", "64/2", "64/1"))
        _check_layout(out, [64, 1, 4, 64], {(0,): 61, (1, 3): 64, (2,): 4})

    @pytest.mark.parametrize("solver", _SOLVERS)
    @pytest.mark.parametrize("sencores", [4, 8])
    def test_x2_manual(self, sencores, solver):
        """X2: ``2 * t`` on ``[7, 256]``, the 7 padded to 8 and tiled 2 x 4,
        the 256 columns split. Overlay over the solvers and 4 or 8 cores.

        On cpsat every core is used (4/2 x 256/2 on 4 cores, 4/2 x 256/4 on
        8). Simulated annealing splits the columns 256/4 and leaves the rows
        whole, 4 cores either way; on the unpadded 8-row control it uses 2
        (``test_x2_control``), so the shortfall is its choice for an op this
        small, not the padding's.
        """
        _X2[sencores].check_manual(solver)

    @expects_raise
    @pytest.mark.parametrize("solver", _SOLVERS)
    @pytest.mark.parametrize("sencores", [4, 8])
    def test_x2_auto_is_refused(self, sencores, solver):
        """X2 on an unpadded input: the last tile would read past it."""
        _X2[sencores].check_auto_refused(solver)

    @pytest.mark.parametrize("solver", _SOLVERS)
    @pytest.mark.parametrize("sencores", [4, 8])
    def test_x2_control(self, sencores, solver):
        """X2 on 8 unpadded rows."""
        _X2[sencores].check_control(solver)

    @_NEEDS_ORTOOLS
    @pytest.mark.parametrize(
        "spec,kernels",
        [
            pytest.param(
                _tile(0, 2), _doubled_tile("4/2", "64/2", "64/1"), id="tile_the_7"
            ),
            pytest.param(
                _tile(1, 4), _doubled_tile("8/2", "16/2", "64/1"), id="tile_the_61"
            ),
        ],
    )
    def test_x3_both_dims_padded(self, spec, kernels):
        """X3: ``2 * t`` on ``[7, 61, 64]``, padded to ``[8, 64, 64]``, 4
        cores, one padded dim tiled unevenly and the other not.

        Inside the tile loop the untiled padded dim grows and splits with the
        tiled one: tiling the 7 two ways splits the 61's 64 rows 64/2 beside
        4/2; tiling the 61 four ways splits the 7's 8 rows 8/2 beside 16/2.
        Either way each tile uses all 4 cores, as the untiled op does
        (``test_x3_untiled``).
        """
        # Device dims [d1, sticks, d0, 64].
        out, codes, tiling = _compile_tiled(
            _double, _quarters(7, 61, 64), {0: 64, 2: 8}, spec
        )
        _check_one_nest(tiling, (spec.axes[0].count,))
        _check_kernels(codes, kernels)
        _check_layout(out, [64, 1, 8, 64], {(0,): 61, (1, 3): 64, (2,): 7})

    @_NEEDS_ORTOOLS
    def test_x3_untiled(self):
        """X3's reference: untiled, the padded 61 splits 64/4."""
        x = _quarters(7, 61, 64)
        out, codes = _compile(_double, [_on_device(x, {0: 64, 2: 8})], [x], sencores=4)
        _check_kernels(codes, [("mul", "8/1", "64/4", "64/1")])
        _check_layout(out, [64, 1, 8, 64], {(0,): 61, (1, 3): 64, (2,): 7})


# ===========================================================================
# Tiled and split on one dim
# ===========================================================================


class TestB1TileNotRoundedToTheSplitOverlay(_TiledOverlay):
    """B1: ``2 * t`` on 61 rows padded to 64, tiled 2 ways, 4 cores.

    TODO(#741) stage 2, rounding a tile up to a multiple of the core split:
    the tile is ``ceil(61 / 2)`` = 31 rows, which the 4-way split does not
    divide, so codegen narrows it to ``gcd(4, 31)`` = 1 core per tile. Rounding the tile up to 32 would split it 32/4, as the
    64-row control does.
    """

    case = _B1


@_NEEDS_ORTOOLS
class TestBothOnOneDim:
    """B cases of #7064 without an overlay, on cpsat."""

    def test_b3_tile_that_the_split_divides(self):
        """B3: ``2 * t`` on 63 rows padded to 64, tiled 2 x 32, 4 cores: each
        tile splits 32/4."""
        out, codes, tiling = _compile_tiled(
            _double, _quarters(63, 64), {_ROWS: 64}, _tile(0, 2)
        )
        _check_one_nest(tiling, (2,))
        _check_kernels(codes, _doubled_tile("32/4", "64/1"))
        _check_layout(out, [1, 64, 64], _row_valid(63))
