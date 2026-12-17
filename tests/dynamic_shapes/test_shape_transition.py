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

"""Synthetic tests for dynamic/static intermediate shape transitions on Spyre.

Covers dynamic-input -> static-intermediate cases (S-DS1..S-DS10) and
static-input -> dynamic-intermediate cases (S-SD1..S-SD8).

Execution modes:
* eager: invoke the function directly on Spyre tensors;
* compile: use torch.compile(..., backend="inductor", fullgraph=True).

Dynamic-input cases declare, compile, and run as follows:
    x.to(DEVICE_NAME, dynamic={0: {"min": ..., "max": ..., "granularity": ...}})
    compiled = torch.compile(declared_fn, backend="inductor", fullgraph=True)
    x.resize_(...)
    compiled(x)

Tiling rules & hardware constraints:
* Declared dynamic dimensions must be consumed via for_each_tile loops so the
  compiled kernel body executes on static tiles.
* Invariant operands are passed positionally in the operand tuple
  (x, invariant), with dims=(0, None), rather than closed over by the body.
* The last dimension is the hardware stick dimension (64 fp16 elements = 128 bytes)
  and cannot be dynamic / symbolic.
"""

import pytest
import torch
import torch.nn.functional as F
from torch._dynamo.exc import BackendCompilerFailed
from torch._dynamo.utils import counters
from torch._inductor.exc import InductorError

import torch_spyre  # noqa: F401
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.constants import DEVICE_NAME
from inductor.utils_inductor import expects_raise


TILE = 64
COLS = 64
MIN_ROWS = 128
MAX_ROWS = 512
GRANULARITY = TILE
DYNAMIC_SIZES = (256, 128, 512, 448, 192)
ATOL = 1e-2
RTOL = 1e-2
STATIC_INPUT_SHAPE = (512, COLS)
# Cases that reduce over the dynamic rows. They are compared against an fp32 CPU
# reference with atol = rows * 1e-3. That bound comes from simulating DL16
# accumulation (9 fraction bits) of S-DS1, S-DS5 and S-DS10 over 20 random
# inputs at all DYNAMIC_SIZES: even with every partial sum rounded, the worst
# error is 0.78 of the tolerance, while dropping a single 64-row tile still
# pushes at least 89% of the columns past it. Do not loosen it.
REDUCTION_CASE_IDS = ("S-DS1", "S-DS4", "S-DS5", "S-DS10")


class RecompiledError(Exception):
    """Raised when a compiled function recompiles more often than expected.

    xfails for recompilation bugs use this type in ``raises=`` so that a value
    mismatch (``AssertionError`` from ``assert_close``) fails the test instead
    of being absorbed by the expected failure.
    """


def _assert_unique_graphs(expected, msg):
    """Raise RecompiledError unless Dynamo compiled exactly ``expected`` graphs."""
    got = counters["stats"]["unique_graphs"]
    if got != expected:
        raise RecompiledError(f"{msg}: expected {expected} unique graphs, got {got}")


def _clear_marker_maps():
    """Clear for_each_tile lowering state when the helper is available."""
    try:
        from torch_spyre._inductor.wsr.for_each_tile_lowering import clear_marker_maps
    except (ImportError, AttributeError):
        return
    clear_marker_maps()


def _reset_test_state():
    """Reset Dynamo, counters, and Spyre tile-marker state."""
    torch._dynamo.reset()
    counters.clear()
    _clear_marker_maps()


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    """Isolate Dynamo state and enable data-dependent capture for each test."""
    _reset_test_state()

    # Keep data-dependent operations (for example item(), nonzero(), and unique())
    # capturable under fullgraph=True, independent of environment/conftest settings.
    with torch._dynamo.config.patch(
        capture_scalar_outputs=True,
        capture_dynamic_output_shape_ops=True,
    ):
        yield

    # Prevent compiled graphs/counter values from leaking into the next test.
    _reset_test_state()


def _compile(fn, *, dynamic=None):
    """Compile fn with the Inductor backend in fullgraph mode."""
    return torch.compile(
        fn,
        backend="inductor",
        fullgraph=True,
        dynamic=dynamic,
    )


def _make_run_fn(mode, eager_fn, compile_fn=None, dynamic=None):
    """Select the eager or compiled implementation for an execution mode."""
    if mode == "eager":
        return eager_fn
    if mode == "compile":
        fn = compile_fn if compile_fn is not None else eager_fn
        return _compile(fn, dynamic=dynamic)
    raise ValueError(f"Unsupported execution mode: {mode!r}")


def _check_row_bounds(x):
    """Validate the declared dynamic row dimension."""
    rows = x.shape[0]
    torch._check(rows >= MIN_ROWS)
    torch._check(rows <= MAX_ROWS)
    torch._check(rows % TILE == 0)


def _declared_device_input(cpu_x):
    """Copy a CPU tensor to the device with dim 0 declared dynamic."""
    return cpu_x.to(
        DEVICE_NAME,
        dynamic={
            0: {
                "min": MIN_ROWS,
                "max": MAX_ROWS,
                "granularity": GRANULARITY,
            }
        },
    )


def _assert_close(device_out, cpu_out, *, atol=ATOL, rtol=RTOL, msg=""):
    """Compare Spyre output with a CPU reference in FP32 comparison space."""
    torch.testing.assert_close(
        device_out.detach().cpu().float(),
        cpu_out.detach().cpu().float(),
        atol=atol,
        rtol=rtol,
        msg=msg,
    )


def _run_resized_input(run_fn, device_x, cpu_x, rows):
    """Run one declared-dynamic extent using matching CPU/device input data."""
    device_x.resize_((rows, COLS))
    # Refill after resize because growing a previously-shrunk tensor may expose
    # storage that does not contain the matching reference values.
    device_x.copy_(cpu_x[:rows])
    return run_fn(device_x)


# ---------------------------------------------------------------------------
# Dynamic input -> static intermediate (S-DS1 .. S-DS10)
#
# Eager functions execute plain PyTorch operations directly on tensors.
# Compile functions use for_each_tile for declared dynamic-shape compilation.
# ---------------------------------------------------------------------------


# S-DS1: reduce then gelu
def ds1_eager(x):
    return F.gelu(x.sum(dim=0))


def ds1_compile(x):
    acc0 = x.new_zeros((COLS,))

    def body(acc, tiles):
        (tile,) = tiles
        return acc + tile.sum(dim=0), None

    acc, _ = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, init=acc0)
    return F.gelu(acc)


# S-DS2: fixed slice multiply
def ds2_eager(x):
    return x[:16] * 2


def ds2_compile(x):
    return x[:16] * 2


# S-DS3: non-trivial static cosine-table broadcast multiply
def ds3_eager(x):
    positions = torch.arange(COLS, dtype=x.dtype, device=x.device)
    weight = torch.cos(positions)
    return x * weight


def ds3_compile(x):
    positions = torch.arange(COLS, dtype=x.dtype, device=x.device)
    weight = torch.cos(positions)

    def body(_carry, tiles):
        tile, weight_whole = tiles
        return None, tile * weight_whole

    _carry, out = for_each_tile(
        body, (x, weight), dims=(0, None), tile_size=TILE, out_dim=0
    )
    return out


# S-DS4: Gram matrix (X^T @ X)
def ds4_eager(x):
    return x.transpose(0, 1) @ x


def ds4_compile(x):
    """Compute X^T @ X by accumulating one row tile at a time.

    Pass the same input as two explicit operands so each matmul operand has
    its own for_each_tile marker and is consumed once in the body.
    """
    acc0 = x.new_zeros((COLS, COLS))

    def body(acc, tiles):
        tile_l, tile_r = tiles
        gram_tile = tile_l.transpose(0, 1) @ tile_r
        return acc + gram_tile, None

    acc, _ = for_each_tile(
        body,
        (x, x),
        dims=(0, 0),
        tile_size=TILE,
        init=acc0,
    )
    return acc


# S-DS5: reduce column sums then broadcast add
def ds5_eager(x):
    stats = x.sum(dim=0)
    return x + stats


def ds5_compile(x):
    acc0 = x.new_zeros((COLS,))

    def red_body(acc, tiles):
        (tile,) = tiles
        return acc + tile.sum(dim=0), None

    stats, _ = for_each_tile(red_body, (x,), dims=(0,), tile_size=TILE, init=acc0)

    def map_body(_carry, tiles):
        tile, stats_whole = tiles
        return None, tile + stats_whole

    _carry, out = for_each_tile(
        map_body, (x, stats), dims=(0, None), tile_size=TILE, out_dim=0
    )
    return out


# S-DS6: fixed slice
def ds6_eager(x):
    return x[:8]


def ds6_compile(x):
    return x[:8]


# S-DS7: static sine table broadcast add
def ds7_eager(x):
    positions = torch.arange(COLS, dtype=x.dtype, device=x.device)
    table = torch.sin(positions)
    return x + table


def ds7_compile(x):
    positions = torch.arange(COLS, dtype=x.dtype, device=x.device)
    table = torch.sin(positions)

    def body(_carry, tiles):
        tile, table_whole = tiles
        return None, tile + table_whole

    _carry, out = for_each_tile(
        body, (x, table), dims=(0, None), tile_size=TILE, out_dim=0
    )
    return out


# S-DS8: static causal mask
# The lower-triangular mask is built directly with tril, because the broadcasted
# comparison positions[:, None] >= positions[None, :] creates incompatible Spyre
# stick layouts for the two differently-oriented operands.
def ds8_eager(x):
    mask = torch.tril(torch.ones((COLS, COLS), dtype=torch.bool, device=x.device))
    scores = x.unsqueeze(1).expand(-1, COLS, -1)
    return scores.masked_fill(~mask, float("-inf"))


def ds8_compile(x):
    mask = torch.tril(torch.ones((COLS, COLS), dtype=torch.bool, device=x.device))

    def body(_carry, tiles):
        tile, mask_whole = tiles
        scores = tile.unsqueeze(1).expand(-1, COLS, -1)
        return None, scores.masked_fill(~mask_whole, float("-inf"))

    _carry, out = for_each_tile(
        body, (x, mask), dims=(0, None), tile_size=TILE, out_dim=0
    )
    return out


# S-DS9: permute a non-singleton, non-stick dimension with the dynamic rows.
def ds9_eager(x):
    # Create two distinguishable planes so swapping the first two axes is
    # observable in both shape and values (rather than permuting a size-1 dim).
    planes = torch.stack((x, x + 1), dim=1)
    return planes.permute(1, 0, 2)


def ds9_compile(x):
    def body(_carry, tiles):
        (tile,) = tiles
        planes = torch.stack((tile, tile + 1), dim=1)
        # Keep the dynamic row/tile axis first for symbolic-trip-count support.
        return None, planes

    _carry, out = for_each_tile(
        body,
        (x,),
        dims=(0,),
        tile_size=TILE,
        out_dim=0,
    )

    # Convert (rows, 2, COLS) to (2, rows, COLS), performing a real
    # permutation between two non-singleton dimensions.
    return out.movedim(0, 1)


# S-DS10: reduce to (1, COLS) and expand
def ds10_eager(x):
    return x.sum(dim=0, keepdim=True).expand_as(x)


def ds10_compile(x):
    acc0 = x.new_zeros((1, COLS))

    def red_body(acc, tiles):
        (tile,) = tiles
        return acc + tile.sum(dim=0, keepdim=True), None

    stats, _ = for_each_tile(red_body, (x,), dims=(0,), tile_size=TILE, init=acc0)

    def map_body(_carry, tiles):
        tile, stats_whole = tiles
        return None, stats_whole.expand_as(tile).clone()

    _carry, out = for_each_tile(
        map_body, (x, stats), dims=(0, None), tile_size=TILE, out_dim=0
    )
    return out


DS_CASES = (
    ("S-DS1", ds1_eager, ds1_compile),
    ("S-DS2", ds2_eager, ds2_compile),
    ("S-DS3", ds3_eager, ds3_compile),
    ("S-DS4", ds4_eager, ds4_compile),
    ("S-DS5", ds5_eager, ds5_compile),
    ("S-DS6", ds6_eager, ds6_compile),
    ("S-DS7", ds7_eager, ds7_compile),
    ("S-DS8", ds8_eager, ds8_compile),
    ("S-DS9", ds9_eager, ds9_compile),
    ("S-DS10", ds10_eager, ds10_compile),
)


# Compile-mode cases the Spyre backend rejects with a stable error; they are
# asserted in test_dynamic_input_static_intermediate_rejections.
DS_COMPILE_REJECTED_IDS = ("S-DS4",)

COMPILE_XFAILS = {
    "S-DS8": pytest.mark.xfail(
        strict=True,
        raises=RecompiledError,
        reason=(
            "S-DS8 causal mask with 3D expand in for_each_tile recompiles across "
            "declared dynamic sizes (expected 1 unique graph, got 2); #6992"
        ),
    ),
}


@pytest.mark.parametrize(
    "case_id,eager_fn,compile_fn,execution_mode",
    [
        pytest.param(
            case_id,
            eager_fn,
            compile_fn,
            mode,
            marks=COMPILE_XFAILS.get(case_id, ()) if mode == "compile" else (),
            id=f"{mode}-{case_id}",
        )
        for case_id, eager_fn, compile_fn in DS_CASES
        for mode in ("eager", "compile")
        if not (mode == "compile" and case_id in DS_COMPILE_REJECTED_IDS)
    ],
)
def test_dynamic_input_static_intermediate(
    case_id, eager_fn, compile_fn, execution_mode
):
    """A declared symbolic row dimension feeds a static intermediate (DI -> SI)."""
    torch.manual_seed(0xAFFE)
    cpu_x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
    device_x = _declared_device_input(cpu_x)

    def declared_case(x):
        # Constrain the declared dynamic row dimension.
        _check_row_bounds(x)
        return compile_fn(x)

    run_fn = _make_run_fn(execution_mode, eager_fn, declared_case)

    # One compiled program should serve all five extents across the declared range.
    for rows in DYNAMIC_SIZES:
        actual = _run_resized_input(run_fn, device_x, cpu_x, rows)
        reference_x = cpu_x[:rows]
        if case_id in REDUCTION_CASE_IDS:
            reference_x = reference_x.float()
        expected = eager_fn(reference_x)
        atol = rows * 1e-3 if case_id in REDUCTION_CASE_IDS else ATOL
        _assert_close(
            actual,
            expected,
            atol=atol,
            rtol=RTOL,
            msg=f"{case_id}, {execution_mode}, rows={rows}",
        )

    if execution_mode == "compile":
        _assert_unique_graphs(1, f"{case_id}: declared sizes")


# TODO(#6745): support the for_each_tile Gram matrix over a declared dim
#              (identity iteration space sized by the trip count); when it
#              lands this becomes a positive test.
DS_REJECTION_CASES = (
    pytest.param(
        "S-DS4",
        ds4_compile,
        InductorError,
        r"Spyre backend does not support: identity",
        id="compile-S-DS4",
    ),
)


@pytest.mark.parametrize(
    "case_id,compile_fn,exception_type,message_fragment",
    DS_REJECTION_CASES,
)
@expects_raise
def test_dynamic_input_static_intermediate_rejections(
    case_id, compile_fn, exception_type, message_fragment
):
    """Assert the stable Spyre rejection for a compiled declared-dynamic case."""
    torch.manual_seed(0xAFFE)
    cpu_x = torch.randn(MAX_ROWS, COLS, dtype=torch.float16)
    device_x = _declared_device_input(cpu_x)

    def declared_case(x):
        _check_row_bounds(x)
        return compile_fn(x)

    run_fn = _compile(declared_case)

    with pytest.raises(exception_type, match=message_fragment):
        run_fn(device_x)


# ---------------------------------------------------------------------------
# Static input -> dynamic intermediate (S-SD1 .. S-SD8)
# ---------------------------------------------------------------------------


def _static_float_input(seed=0xAFFE):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(STATIC_INPUT_SHAPE, generator=generator, dtype=torch.float16)


def sd1_boolean_mask(x):
    return x[x > 0]


def sd2_nonzero_then_gather(x):
    idx = x.nonzero()
    return x[idx[:, 0]]


def sd3_unique_values(x):
    return torch.unique(x[:, 0].to(torch.int32))


def sd4_item_slice(x):
    mask = x[:, 0] > 0
    count = mask.to(torch.float32).sum().item()
    n = int(count)
    torch._check(n >= 1)
    torch._check(n <= STATIC_INPUT_SHAPE[0])
    return x[:n]


def sd5_item_arange(x):
    mask = x[:, 0] > 0
    count = mask.to(torch.float32).sum().item()
    n = int(count)
    torch._check(n >= 1)
    torch._check(n <= STATIC_INPUT_SHAPE[0])
    return torch.arange(n, device=x.device)


def sd6_eager(x):
    return F.gelu(x)


def sd6_compile(x):
    # S-SD6: declared dynamic leading dimension preserved through tiled GELU.
    _check_row_bounds(x)

    def body(_carry, tiles):
        (tile,) = tiles
        return None, F.gelu(tile)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=TILE, out_dim=0)
    return out


def sd7_automatic_dynamic(x):
    # S-SD7: the second shape triggers automatic dynamic-shape handling.
    return F.gelu(x)


def sd8_data_dependent_topk(x):
    # The fixed seed in _static_float_input keeps this data-dependent k >= 1.
    count = (x[0] > 0).to(torch.float32).sum().item()
    k = int(count)
    torch._check(k >= 1)
    torch._check(k <= COLS)
    return torch.topk(x, k=k, dim=1).values


# Negative cases: ops the Spyre backend currently rejects, with the expected
# exception type and error-message fragment for each.
SD_REJECTION_CASES = (
    # TODO(#6335): advanced-indexing forms in aten::index.Tensor; when they land
    #              S-SD1 becomes a positive test.
    pytest.param(
        "S-SD1",
        sd1_boolean_mask,
        "eager",
        NotImplementedError,
        r"Spyre aten::index\.Tensor supports only",
        id="eager-S-SD1",
    ),
    pytest.param(
        "S-SD1",
        sd1_boolean_mask,
        "compile",
        NotImplementedError,
        r"Spyre aten::index\.Tensor supports only",
        id="compile-S-SD1",
    ),
    # TODO(#4498): eager aten::nonzero; when it lands S-SD2 eager becomes a
    #              positive test.
    pytest.param(
        "S-SD2",
        sd2_nonzero_then_gather,
        "eager",
        NotImplementedError,
        r"aten::nonzero",
        id="eager-S-SD2",
    ),
    # TODO(#6745): data-dependent sizes without a for_each_tile declaration;
    #              when they land S-SD2 compile becomes a positive test.
    pytest.param(
        "S-SD2",
        sd2_nonzero_then_gather,
        "compile",
        InductorError,
        r"Spyre backend does not support: indirect symbol .* not found in "
        r"indirect_sizes",
        id="compile-S-SD2",
    ),
    # TODO(#4645): aten::_unique2; when it lands S-SD3 compile becomes a
    #              positive test.
    pytest.param(
        "S-SD3",
        sd3_unique_values,
        "compile",
        NotImplementedError,
        r"aten::_unique2",
        id="compile-S-SD3",
    ),
    # TODO(#6792): data-dependent symbolic bounds in torch.arange; when they
    #              land S-SD5 compile becomes a positive test.
    pytest.param(
        "S-SD5",
        sd5_item_arange,
        "compile",
        BackendCompilerFailed,
        r"arange with a symbolic bound",
        id="compile-S-SD5",
    ),
    # TODO(#6989): data-dependent k in topk (the decomposition guards on the
    #              symbolic k); when it lands S-SD8 compile becomes a positive
    #              test.
    pytest.param(
        "S-SD8",
        sd8_data_dependent_topk,
        "compile",
        BackendCompilerFailed,
        r"data-dependent expression TruncToInt\(zuf0\) > 128",
        id="compile-S-SD8",
    ),
)


@pytest.mark.parametrize(
    "case_id,fn,execution_mode",
    [
        pytest.param(
            "S-SD3",
            sd3_unique_values,
            "eager",
            marks=pytest.mark.xfail(
                strict=True,
                raises=InductorError,
                reason=(
                    "to_dtype_d2d on a sliced strided view fails dbo-opt memory tracker "
                    "with overlapping LX tensor allocation; #6993"
                ),
            ),
            id="eager-S-SD3",
        ),
        pytest.param(
            "S-SD4",
            sd4_item_slice,
            "eager",
            id="eager-S-SD4",
        ),
        pytest.param(
            "S-SD4",
            sd4_item_slice,
            "compile",
            marks=pytest.mark.xfail(
                strict=True,
                raises=NameError,
                reason=(
                    "Spyre runtime wrapper references the undefined symbolic "
                    "slice dimension u0; #6791"
                ),
            ),
            id="compile-S-SD4",
        ),
        pytest.param(
            "S-SD5",
            sd5_item_arange,
            "eager",
            id="eager-S-SD5",
        ),
    ],
)
def test_static_input_data_dependent_intermediate(case_id, fn, execution_mode):
    """Run data-dependent ops on a static input and compare against CPU."""
    cpu_x = _static_float_input()
    device_x = cpu_x.to(DEVICE_NAME)

    run_fn = _make_run_fn(execution_mode, fn, dynamic=False)
    actual = run_fn(device_x)
    expected = fn(cpu_x)
    _assert_close(actual, expected, msg=f"{case_id}, {execution_mode}")


@pytest.mark.parametrize(
    "case_id,fn,execution_mode,exception_type,message_fragment",
    SD_REJECTION_CASES,
)
@expects_raise
def test_static_input_data_dependent_intermediate_rejections(
    case_id, fn, execution_mode, exception_type, message_fragment
):
    """Assert stable, documented Spyre rejections for data-dependent ops."""
    cpu_x = _static_float_input()
    device_x = cpu_x.to(DEVICE_NAME)
    run_fn = _make_run_fn(execution_mode, fn, dynamic=False)

    with pytest.raises(exception_type, match=message_fragment):
        run_fn(device_x)


@pytest.mark.parametrize("execution_mode", ("eager", "compile"))
def test_static_input_declared_dynamic_intermediate(execution_mode):
    """S-SD6: declare dim 0 dynamic and reuse one tiled compiled graph."""
    cpu_x = _static_float_input()
    device_x = _declared_device_input(cpu_x)

    run_fn = _make_run_fn(execution_mode, sd6_eager, sd6_compile)

    for rows in (MAX_ROWS, 256, MIN_ROWS, 384):
        actual = _run_resized_input(run_fn, device_x, cpu_x, rows)
        expected = sd6_eager(cpu_x[:rows])
        _assert_close(
            actual,
            expected,
            msg=f"S-SD6, {execution_mode}, rows={rows}",
        )
        assert tuple(actual.shape) == (rows, COLS)

    if execution_mode == "compile":
        assert counters["stats"]["unique_graphs"] == 1


@pytest.mark.parametrize(
    "execution_mode",
    [
        "eager",
        pytest.param(
            "compile",
            marks=pytest.mark.xfail(
                strict=True,
                raises=RecompiledError,
                reason=(
                    "Automatic dynamic shape generalization recompiles for unseen "
                    "shapes instead of reusing the generalized graph (got 3 unique "
                    "graphs instead of 2); #6992"
                ),
            ),
        ),
    ],
)
def test_static_input_automatic_dynamic_intermediate(execution_mode):
    """S-SD7: first static call, then a second input shape."""
    cpu_large = _static_float_input()
    cpu_small = cpu_large[:256].clone()
    cpu_medium = cpu_large[:384].clone()
    device_large = cpu_large.to(DEVICE_NAME)
    device_small = cpu_small.to(DEVICE_NAME)
    device_medium = cpu_medium.to(DEVICE_NAME)

    run_fn = _make_run_fn(execution_mode, sd7_automatic_dynamic)

    # The first shape specializes the initial graph. The second shape should
    # trigger one recompilation with a generalized leading dimension.
    out_large = run_fn(device_large)
    out_small = run_fn(device_small)
    _assert_close(out_large, sd7_automatic_dynamic(cpu_large), msg="S-SD7 large")
    _assert_close(out_small, sd7_automatic_dynamic(cpu_small), msg="S-SD7 small")

    if execution_mode == "compile":
        _assert_unique_graphs(
            2, "S-SD7: initial specialization plus one generalized graph"
        )

    # A third, unseen size should reuse the generalized graph rather than
    # compiling a third variant.
    out_medium = run_fn(device_medium)
    _assert_close(out_medium, sd7_automatic_dynamic(cpu_medium), msg="S-SD7 medium")

    if execution_mode == "compile":
        _assert_unique_graphs(2, "S-SD7: 384-row input reuses the generalized graph")


def test_static_input_data_dependent_topk():
    """S-SD8 (eager): data-derived k creates a variable-width top-k intermediate.

    The compile mode is a rejection, asserted in
    test_static_input_data_dependent_intermediate_rejections.
    """
    cpu_x = _static_float_input()
    device_x = cpu_x.to(DEVICE_NAME)

    actual = sd8_data_dependent_topk(device_x)
    expected = sd8_data_dependent_topk(cpu_x)
    _assert_close(actual, expected, msg="S-SD8, eager")

    assert actual.ndim == 2
