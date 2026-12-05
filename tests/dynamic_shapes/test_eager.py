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

"""Eager-mode tests for tensors transferred to Spyre with declared dynamic shapes.

These tests do NOT compile the operations under test. The input tensor is moved
to Spyre with dynamic shape metadata, and each operation is invoked directly.

Each test function is assigned exactly one dtype, distributed across FP16,
BF16, and FP32. Tolerances are selected for the dtype assigned to each test.

Every test declares its own (min, max, granularity) so the suite exercises a
variety of dynamic ranges instead of a single shared one. The ratio
max / granularity (the number of granules the axis spans) is at most 128, and
each test uses a different ratio between 3 and 128. Only one test uses the
full ratio of 128 (with granularity 8, so max is 1024 rows). Larger ratios use
smaller granularities so declared maxima stay at or below 1024 rows.

Every test (except the contract/helper tests marked ``no_size_sweep``) runs at
four runtime batch sizes derived from its own declared range:

* ``min``  - the declared minimum,
* ``low``  - about one third of the way from min to max,
* ``high`` - about two thirds of the way from min to max,
* ``max``  - the declared maximum.

For a ratio-128 range both intermediate sizes lie between 32 * granularity
(the previous ceiling) and 128 * granularity. A ratio-3 range has only one
granule between min and max, so its ``low`` and ``high`` sizes coincide.
"""

import os
from math import lcm

import pytest
import torch
import torch.nn.functional as F
from torch._inductor.exc import InductorError


DEVICE = os.environ.get("SPYRE_DEVICE", "spyre:0")
DTYPE = torch.float16  # Reassigned by the autouse per-test dtype fixture.
FEATURES = 256  # Default static (feature) size; axis 0 is the dynamic batch.

# Maximum number of granularity units a dynamic axis may span.
MAX_GRANULARITY_MULTIPLE = 128

# Match the documented defaults used by torch.testing.assert_close.
# Override only when a measured Spyre-specific numerical tolerance is justified.
PYTORCH_ASSERT_CLOSE_TOLERANCES = {
    torch.float16: (1e-3, 1e-5),
    torch.bfloat16: (1.6e-2, 1e-5),
    torch.float32: (1.3e-6, 1e-5),
    torch.float64: (1e-7, 1e-7),
}

# Optional numerical-tolerance overrides. Exact-operation tests deliberately
# retain zero tolerance even when these environment variables are set.
_rtol_env = os.environ.get("SPYRE_RTOL")
_atol_env = os.environ.get("SPYRE_ATOL")
RTOL_OVERRIDE: float | None = float(_rtol_env) if _rtol_env is not None else None
ATOL_OVERRIDE: float | None = float(_atol_env) if _atol_env is not None else None


def _dtype_from_env():
    """Resolve SPYRE_DTYPE, accepting common PyTorch dtype spellings."""
    value = os.environ.get("SPYRE_DTYPE")
    if value is None:
        return None
    names = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    try:
        return names[value.strip().lower()]
    except KeyError as exc:
        valid = ", ".join(sorted(names))
        raise pytest.UsageError(
            f"Unsupported SPYRE_DTYPE={value!r}; choose one of: {valid}"
        ) from exc


ENV_DTYPE = _dtype_from_env()

# Assign one dtype to each test function (not one test per dtype). The sorted
# test names are cycled deterministically across FP16, BF16, and FP32, so each
# test executes once per size and dtype coverage is spread across the suite.
_TEST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Tests that contain exact comparisons register themselves with the
# ``_uses_exact_comparison`` decorator below. They must not land on FP16.
_EXACT_COMPARISON_TESTS: set[str] = set()


def _uses_exact_comparison(func):
    """Mark a test as containing exact (zero-tolerance) comparisons."""
    _EXACT_COMPARISON_TESTS.add(func.__name__)
    return func


def expects_raise(test):
    """Tag a test that asserts a rejection of the op under test."""
    test._expects_raise = True
    return test


def no_size_sweep(test):
    """Opt a test out of the min/low/high/max runtime-size parametrization."""
    test._no_size_sweep = True
    return test


def strict_xfail(request, raises, reason):
    """Mark the running test as a strict xfail that must fail with ``raises``."""
    request.applymarker(pytest.mark.xfail(raises=raises, strict=True, reason=reason))


# Explicit dtype pins that take precedence over the automatic assignment.
# Reductions over the dynamic axis (and arg-reductions needing distinct
# integers) now run with up to 128 * granularity rows (at most 2048 here).
# Summing that many rows in FP16/BF16 would need a different (unmeasured)
# tolerance, and distinct row indices are only exactly representable in FP32.
_DTYPE_OVERRIDES = {
    "test_view_symbolic_eager": torch.bfloat16,
    "test_permute_symbolic_eager": torch.float32,
    "test_squeeze_symbolic_eager": torch.bfloat16,
    "test_flatten_symbolic_eager": torch.float32,
    "test_cat_dynamic_dimension_eager": torch.bfloat16,
    "test_slice_static_axis_symbolic_eager": torch.float32,
    "test_copy_inplace_symbolic_eager": torch.bfloat16,
    "test_sum_dynamic_axis_eager": torch.float32,
    "test_sum_keepdim_dynamic_axis_eager": torch.float32,
    "test_mean_dynamic_axis_eager": torch.float32,
    "test_argmax_dynamic_axis_eager": torch.float32,
    "test_mul_inplace_symbolic_eager": torch.float32,
    "test_sequence_slice_index_copy_sum_symbolic_eager": torch.float32,
    "test_sum_across_batch_sizes_eager": torch.float32,
    "test_repeated_ops_across_batch_sizes_eager": torch.float32,
    "test_gelu_symbolic_eager": torch.bfloat16,
    "test_exp_symbolic_eager": torch.float32,
    "test_sequence_cat_matmul_reshape_symbolic_eager": torch.bfloat16,
    "test_layer_norm_symbolic_eager": torch.float32,
    # Spyre does not support tanh on IEEE_FP32.
    "test_tanh_symbolic_eager": torch.float16,
    "test_softmax_symbolic_eager": torch.bfloat16,
}


@pytest.fixture(autouse=True)
def _select_dtype_for_test(request):
    """Choose one deterministic dtype per test function.

    SPYRE_DTYPE, when supplied, intentionally overrides the suite distribution.
    Otherwise exact-comparison tests use BF16/FP32 and remaining tests cycle
    through FP16/BF16/FP32 in stable test-name order.
    """
    global DTYPE
    if ENV_DTYPE is not None:
        DTYPE = ENV_DTYPE
        return

    test_name = request.node.originalname or request.node.name.split("[")[0]
    test_names = sorted(
        {
            item.originalname
            for item in request.session.items
            if item.module is request.module and item.originalname
        }
    )
    if test_name in _DTYPE_OVERRIDES:
        DTYPE = _DTYPE_OVERRIDES[test_name]
    elif test_name in _EXACT_COMPARISON_TESTS:
        exact_names = sorted(_EXACT_COMPARISON_TESTS)
        DTYPE = (torch.bfloat16, torch.float32)[exact_names.index(test_name) % 2]
    else:
        DTYPE = _TEST_DTYPES[test_names.index(test_name) % len(_TEST_DTYPES)]


# The four runtime sizes every test is exercised at, relative to its own spec.
SIZE_CASES = ("min", "low", "high", "max")
SIZE_CASE: str | None = None  # Reassigned by the ``size_case`` fixture.


@pytest.fixture(autouse=True)
def size_case(request):
    """Expose which of SIZE_CASES the running test instance should use."""
    global SIZE_CASE
    SIZE_CASE = getattr(request, "param", None)
    return SIZE_CASE


def pytest_generate_tests(metafunc):
    """Run every test at min, low, high and max unless it opts out."""
    if "size_case" in metafunc.fixturenames and not getattr(
        metafunc.function, "_no_size_sweep", False
    ):
        metafunc.parametrize("size_case", SIZE_CASES, indirect=True)


# Only axis 0 (the batch dimension) may be dynamic.
# Constraints:
#   min >= 8
#   max > min
#   min and max are multiples of granularity
#   max <= 128 * granularity
#   min <= runtime size <= max, runtime size a multiple of granularity
def _axis_spec(minimum, maximum, granularity):
    """Return the metadata for one dynamic axis."""
    return {"min": minimum, "max": maximum, "granularity": granularity}


def _dyn(minimum, maximum, granularity):
    """Return a batch-only (axis 0) dynamic specification."""
    return {0: _axis_spec(minimum, maximum, granularity)}


def _common_range(*dynamics):
    """Return (min, max, granularity) of the range valid for every spec.

    A single spec yields its own range. For several specs the result is the
    intersection, with granularity widened to the least common multiple so a
    runtime size is valid for all of them.
    """
    specs = [dynamic[0] for dynamic in dynamics]
    granularity = lcm(*(spec["granularity"] for spec in specs))
    minimum = max(spec["min"] for spec in specs)
    minimum = -(-minimum // granularity) * granularity  # Round up.
    maximum = min(spec["max"] for spec in specs)
    maximum = maximum // granularity * granularity  # Round down.
    assert minimum < maximum, f"specs {dynamics} have no common range"
    return minimum, maximum, granularity


def _size_points(*dynamics):
    """Return the min/low/high/max runtime batch sizes for the given spec(s).

    ``low`` and ``high`` sit about one and two thirds of the way from min to
    max, snapped to a multiple of the granularity.
    """
    minimum, maximum, granularity = _common_range(*dynamics)
    span = maximum - minimum

    def snap(value):
        return int(round(value / granularity)) * granularity

    points = {
        "min": minimum,
        "low": snap(minimum + span / 3),
        "high": snap(minimum + 2 * span / 3),
        "max": maximum,
    }
    assert minimum < points["low"] <= points["high"] < maximum, points
    return points


def _rows(*dynamics):
    """Return the runtime batch size for the running test's size case."""
    if SIZE_CASE is None:
        raise RuntimeError("_rows() requires a size-swept test (size_case unset)")
    return _size_points(*dynamics)[SIZE_CASE]


def _shape(*dynamics, tail=(FEATURES,)):
    """Return the runtime tensor shape: (batch for this size case, *tail)."""
    return (_rows(*dynamics), *tail)


def _validate_dynamic_spec(dynamic, tensor_shape):
    """Validate the batch-only dynamic contract and the tensor's runtime size."""
    if dynamic is None:
        return
    assert len(tensor_shape) >= 1
    assert set(dynamic) == {0}, "Only batch dimension (axis 0) may be declared dynamic"
    spec = dynamic[0]
    minimum = spec["min"]
    maximum = spec["max"]
    granularity = spec["granularity"]
    assert minimum >= 8, f"dynamic min must be >= 8, got {minimum}"
    assert maximum > minimum, (
        f"dynamic max must be greater than min, got min={minimum}, max={maximum}"
    )
    assert granularity > 0, f"granularity must be positive, got {granularity}"
    assert minimum % granularity == 0, (
        f"min={minimum} must be divisible by granularity={granularity}"
    )
    assert maximum % granularity == 0, (
        f"max={maximum} must be divisible by granularity={granularity}"
    )
    limit = MAX_GRANULARITY_MULTIPLE * granularity
    assert maximum <= limit, (
        f"max={maximum} must be <= {MAX_GRANULARITY_MULTIPLE} * granularity ({limit})"
    )
    runtime_size = tensor_shape[0]
    assert minimum <= runtime_size <= maximum, (
        f"runtime batch={runtime_size} must be within [{minimum}, {maximum}]"
    )
    assert runtime_size % granularity == 0, (
        f"runtime batch={runtime_size} must be divisible by granularity={granularity}"
    )


def _randn(*shape, dtype=None):
    if dtype is None:
        dtype = DTYPE
    return torch.randn(*shape, dtype=dtype)


# Largest integer N such that 0..N-1 are all exactly representable per dtype.
_MAX_EXACT_INTEGER = {
    torch.float16: 2048,
    torch.bfloat16: 256,
    torch.float32: 2**24,
}


def _unique_along(shape, dim):
    """Return values that are distinct along ``dim`` (a permutation of 0..n-1).

    The integers are exactly representable in the dtype under test (see
    ``_MAX_EXACT_INTEGER``), so ``argmax``/``argmin`` results cannot be
    affected by ties or rounding.
    """
    limit = _MAX_EXACT_INTEGER[DTYPE]
    assert shape[dim] <= limit, (
        f"{shape[dim]} distinct values are not exactly representable in {DTYPE}"
    )
    return torch.argsort(torch.rand(shape), dim=dim).to(DTYPE)


def _to_spyre(cpu_tensor, dynamic=None):
    """Transfer a CPU tensor to Spyre with valid batch-only dynamic metadata."""
    _validate_dynamic_spec(dynamic, cpu_tensor.shape)
    return cpu_tensor.to(DEVICE, dynamic=dynamic) if dynamic else cpu_tensor.to(DEVICE)


# Operation-family tolerances. Values are (rtol, atol), keyed by dtype.
# The FP16 sigmoid and reduction entries are based on the observed Spyre
# differences in the supplied run (sigmoid: max abs ~= 0.00195, max rel ~=
# 0.0048; reductions: max abs ~= 0.00781, max rel ~= 0.00195). They are
# deliberately operation-specific; they must not be applied to unrelated ops.
# Other families, including the transformer ops (exp, tanh, gelu, silu, sqrt,
# layer_norm), retain PyTorch's dtype defaults until measured Spyre data
# justifies a backend-specific adjustment.
OPERATION_TOLERANCES = {
    "exact": {
        torch.float16: (0.0, 0.0),
        torch.bfloat16: (0.0, 0.0),
        torch.float32: (0.0, 0.0),
        torch.float64: (0.0, 0.0),
    },
    # FP16 values are loosened to ~1-2 ulp (0.0078 at magnitude 1-2). The root
    # cause is FP16 host<->Spyre fidelity, tracked by the xfailed round-trip tests.
    "elementwise": {
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (1.6e-2, 1e-5),
        torch.float32: (1.3e-6, 1e-5),
        torch.float64: (1e-7, 1e-7),
    },
    "sigmoid": {
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (1.6e-2, 1e-5),
        torch.float32: (1e-3, 5e-4),
        torch.float64: (1e-7, 1e-7),
    },
    "reduction": {
        torch.float16: (1e-2, 1e-1),
        torch.bfloat16: (2e-2, 2e-1),
        torch.float32: (1e-4, 1e-4),
        torch.float64: (1e-7, 1e-7),
    },
    "matmul": PYTORCH_ASSERT_CLOSE_TOLERANCES,
    "softmax": {
        torch.float16: (1e-3, 1e-5),
        torch.bfloat16: (1.6e-2, 1e-5),
        torch.float32: (2e-3, 1e-4),
        torch.float64: (1e-7, 1e-7),
    },
    "norm": {
        torch.float16: (1e-2, 5e-2),
        torch.bfloat16: (1.6e-2, 1e-5),
        torch.float32: (1.3e-6, 1e-5),
        torch.float64: (1e-7, 1e-7),
    },
}


def _tolerance_for(operation):
    """Return (rtol, atol) for an operation family and the selected dtype.

    Unknown families and unsupported dtypes both raise ValueError so a missing
    table entry can never silently turn into a zero-tolerance comparison.
    """
    try:
        by_dtype = OPERATION_TOLERANCES[operation]
    except KeyError:
        raise ValueError(f"Unknown operation tolerance family: {operation!r}") from None
    try:
        rtol, atol = by_dtype[DTYPE]
    except KeyError:
        raise ValueError(
            f"No {operation!r} tolerance defined for dtype {DTYPE}"
        ) from None
    if operation != "exact":
        if RTOL_OVERRIDE is not None:
            rtol = RTOL_OVERRIDE
        if ATOL_OVERRIDE is not None:
            atol = ATOL_OVERRIDE
    return rtol, atol


def _assert_close(actual, expected, *, operation="elementwise", atol=None, rtol=None):
    assert tuple(actual.shape) == tuple(expected.shape), (
        f"shape mismatch: Spyre={tuple(actual.shape)}, CPU={tuple(expected.shape)}"
    )
    default_rtol, default_atol = _tolerance_for(operation)
    torch.testing.assert_close(
        actual.cpu(),
        expected,
        atol=default_atol if atol is None else atol,
        rtol=default_rtol if rtol is None else rtol,
    )


def _run_rows(op, dynamic, tail=(FEATURES,), operation="elementwise", prepare=None):
    """Run a unary-style ``op`` on a dynamic tensor and compare with CPU.

    The batch size comes from the running test's size case. ``prepare``
    optionally adjusts the CPU input (for example to keep values positive)
    before it is transferred.
    """
    x = _randn(*_shape(dynamic, tail=tail))
    if prepare is not None:
        x = prepare(x)
    xs = _to_spyre(x, dynamic)
    _assert_close(op(xs), op(x), operation=operation)  # Direct eager call.


def _run_binary(op, dynamic, operation="elementwise"):
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(op(xs, ys), op(x, y), operation=operation)


# ---------------------------------------------------------------------------
# A. Elementwise operations
# ---------------------------------------------------------------------------


def test_relu_symbolic_eager():
    _run_rows(torch.relu, _dyn(16, 1024, 8))


def test_sigmoid_symbolic_eager():
    _run_rows(torch.sigmoid, _dyn(64, 192, 64), operation="sigmoid")


def test_abs_symbolic_eager():
    _run_rows(torch.abs, _dyn(32, 976, 16))


def test_neg_symbolic_eager():
    _run_rows(torch.neg, _dyn(24, 912, 8))


def test_add_symbolic_eager():
    _run_binary(torch.add, _dyn(64, 576, 64))


def test_multiply_symbolic_eager():
    _run_binary(torch.mul, _dyn(16, 688, 16))


def test_divide_symbolic_eager():
    dynamic = _dyn(20, 990, 10)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape).abs().add_(0.5)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(torch.div(xs, ys), torch.div(x, y), operation="elementwise")


# ---------------------------------------------------------------------------
# B. Common transformer operations
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known FP32 exp numerical mismatch: #6781",
)
def test_exp_symbolic_eager():
    _run_rows(torch.exp, _dyn(96, 800, 32))


def test_tanh_symbolic_eager():
    _run_rows(torch.tanh, _dyn(24, 984, 12))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known BF16 GELU numerical mismatch: #6780",
)
def test_gelu_symbolic_eager():
    _run_rows(F.gelu, _dyn(128, 640, 64))


def test_silu_symbolic_eager():
    _run_rows(F.silu, _dyn(36, 780, 12))


def test_sqrt_symbolic_eager():
    # Shift to strictly positive inputs: sqrt of a negative value is NaN.
    _run_rows(torch.sqrt, _dyn(16, 952, 8), prepare=lambda t: t.abs().add_(0.5))


def test_layer_norm_symbolic_eager():
    dynamic = _dyn(32, 800, 16)
    x = _randn(*_shape(dynamic))
    weight, bias = _randn(FEATURES), _randn(FEATURES)
    xs = _to_spyre(x, dynamic)
    ws, bs = _to_spyre(weight), _to_spyre(bias)
    actual = F.layer_norm(xs, (FEATURES,), ws, bs)
    expected = F.layer_norm(x, (FEATURES,), weight, bias)
    _assert_close(actual, expected, operation="norm")


@_uses_exact_comparison
def test_where_symbolic_eager():
    dynamic = _dyn(27, 945, 9)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    actual = torch.where(xs > 0, xs, ys)
    expected = torch.where(x > 0, x, y)
    _assert_close(actual, expected, operation="exact")


@pytest.mark.parametrize(
    "compare",
    [torch.gt, torch.ge, torch.lt, torch.le, torch.eq, torch.ne],
    ids=lambda fn: fn.__name__,
)
@_uses_exact_comparison
def test_comparison_symbolic_eager(compare):
    dynamic = _dyn(32, 1024, 32)
    shape = _shape(dynamic)
    x = _randn(*shape)
    y = x.clone()
    y[::2] = _randn((shape[0] + 1) // 2, FEATURES)  # Half equal, half different.
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(compare(xs, ys), compare(x, y), operation="exact")


@_uses_exact_comparison
def test_masked_fill_symbolic_eager():
    dynamic = _dyn(20, 890, 10)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    actual = xs.masked_fill(xs > 0, -1.0)
    expected = x.masked_fill(x > 0, -1.0)
    _assert_close(actual, expected, operation="exact")


# ---------------------------------------------------------------------------
# C. Broadcasting and mixed operands
# ---------------------------------------------------------------------------


def test_broadcast_dynamic_plus_static_row_eager():
    dynamic = _dyn(192, 960, 64)
    x, row = _randn(*_shape(dynamic)), _randn(1, FEATURES)
    xs, rows = _to_spyre(x, dynamic), _to_spyre(row)
    _assert_close(xs + rows, x + row)
    _assert_close(rows + xs, row + x)


def test_broadcast_dynamic_plus_scalar_eager():
    dynamic = _dyn(24, 876, 12)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    _assert_close(xs + 2.5, x + 2.5)
    _assert_close(xs * 0.5, x * 0.5)
    _assert_close(3.0 - xs, 3.0 - x)


def test_broadcast_dynamic_plus_bias_vector_eager():
    dynamic = _dyn(16, 1000, 8)
    x, bias = _randn(*_shape(dynamic)), _randn(FEATURES)
    xs, bs = _to_spyre(x, dynamic), _to_spyre(bias)
    _assert_close(xs + bs, x + bias)
    _assert_close(xs * bs, x * bias)


def test_broadcast_dynamic_column_against_dynamic_matrix_eager():
    dynamic = _dyn(48, 880, 16)
    rows = _rows(dynamic)
    x, col = _randn(rows, FEATURES), _randn(rows, 1)
    xs, cs = _to_spyre(x, dynamic), _to_spyre(col, dynamic)
    _assert_close(xs + cs, x + col)


def test_mixed_dynamic_and_static_operands_eager():
    dynamic = _dyn(18, 990, 9)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y)  # y is not dynamic.
    _assert_close(xs + ys, x + y)
    _assert_close(ys * xs, y * x)


def test_two_tensors_with_different_specs_eager():
    # The runtime size is drawn from the range both specs accept.
    dyn_x, dyn_y = _dyn(16, 680, 8), _dyn(32, 656, 16)
    shape = _shape(dyn_x, dyn_y)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dyn_x), _to_spyre(y, dyn_y)
    _assert_close(xs + ys, x + y)
    _assert_close(xs * ys, x * y)


@_uses_exact_comparison
def test_cat_with_different_specs_eager():
    dyn_x, dyn_y = _dyn(20, 970, 10), _dyn(40, 620, 20)
    shape = _shape(dyn_x, dyn_y)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dyn_x), _to_spyre(y, dyn_y)
    _assert_close(
        torch.cat((xs, ys), dim=0), torch.cat((x, y), dim=0), operation="exact"
    )


# ---------------------------------------------------------------------------
# D. Shape manipulation
# ---------------------------------------------------------------------------


@_uses_exact_comparison
def test_reshape_symbolic_eager():
    dynamic = _dyn(48, 912, 24)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    xs = _to_spyre(x, dynamic)
    _assert_close(xs.reshape(rows, 16, 16), x.reshape(rows, 16, 16), operation="exact")


@_uses_exact_comparison
def test_view_symbolic_eager():
    dynamic = _dyn(30, 940, 10)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    xs = _to_spyre(x, dynamic)
    _assert_close(xs.view(rows, 16, 16), x.view(rows, 16, 16), operation="exact")


@_uses_exact_comparison
def test_transpose_symbolic_eager():
    _run_rows(lambda x: x.transpose(0, 1), _dyn(48, 912, 48), operation="exact")


@_uses_exact_comparison
def test_permute_symbolic_eager():
    _run_rows(lambda x: x.permute(1, 0), _dyn(24, 936, 12), operation="exact")


@_uses_exact_comparison
def test_unsqueeze_symbolic_eager():
    _run_rows(lambda x: x.unsqueeze(0), _dyn(64, 256, 64), operation="exact")


@_uses_exact_comparison
def test_squeeze_symbolic_eager():
    # Dynamic dimension is axis 0; squeeze acts on a separate singleton axis.
    dynamic = _dyn(16, 992, 16)
    x = _randn(_rows(dynamic), 1, FEATURES)
    xs = _to_spyre(x, dynamic)
    _assert_close(xs.squeeze(1), x.squeeze(1), operation="exact")


@_uses_exact_comparison
def test_flatten_symbolic_eager():
    _run_rows(
        lambda x: x.flatten(1),
        _dyn(16, 920, 8),
        tail=(4, 64),
        operation="exact",
    )


@_uses_exact_comparison
def test_expand_dynamic_column_eager():
    dynamic = _dyn(48, 736, 16)
    rows = _rows(dynamic)
    x = _randn(rows, 1)
    xs = _to_spyre(x, dynamic)
    _assert_close(
        xs.expand(rows, FEATURES), x.expand(rows, FEATURES), operation="exact"
    )
    _assert_close(xs.expand(-1, 64), x.expand(-1, 64), operation="exact")


@_uses_exact_comparison
def test_repeat_static_axis_eager():
    _run_rows(lambda x: x.repeat(1, 2), _dyn(20, 1010, 10), operation="exact")


@_uses_exact_comparison
def test_repeat_dynamic_axis_eager():
    _run_rows(lambda x: x.repeat(2, 1), _dyn(64, 832, 32), operation="exact")


# ---------------------------------------------------------------------------
# E. Concatenation, stacking and chunking
# ---------------------------------------------------------------------------


@_uses_exact_comparison
def test_cat_dynamic_dimension_eager():
    dynamic = _dyn(36, 996, 12)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(
        torch.cat((xs, ys), dim=0), torch.cat((x, y), dim=0), operation="exact"
    )


@_uses_exact_comparison
def test_cat_static_dimension_eager():
    dynamic = _dyn(64, 704, 64)
    shape = _shape(dynamic, tail=(128,))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(
        torch.cat((xs, ys), dim=1), torch.cat((x, y), dim=1), operation="exact"
    )


@_uses_exact_comparison
def test_stack_symbolic_eager():
    dynamic = _dyn(24, 792, 12)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(
        torch.stack((xs, ys), dim=0), torch.stack((x, y), dim=0), operation="exact"
    )


@_uses_exact_comparison
def test_split_symbolic_eager():
    dynamic = _dyn(24, 968, 8)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    piece = x.shape[0] // 4  # Four equal pieces at every runtime size.
    actual, expected = torch.split(xs, piece, dim=0), torch.split(x, piece, dim=0)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        _assert_close(a, e, operation="exact")


@_uses_exact_comparison
def test_chunk_symbolic_eager():
    dynamic = _dyn(16, 816, 16)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    actual, expected = torch.chunk(xs, 4, dim=0), torch.chunk(x, 4, dim=0)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        _assert_close(a, e, operation="exact")


# ---------------------------------------------------------------------------
# F. Indexing, slicing and data movement
# ---------------------------------------------------------------------------


@_uses_exact_comparison
def test_slice_prefix_symbolic_eager():
    dynamic = _dyn(18, 954, 9)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    half = x.shape[0] // 2
    _assert_close(xs[:half], x[:half], operation="exact")


@_uses_exact_comparison
def test_slice_range_symbolic_eager():
    dynamic = _dyn(72, 816, 24)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    start, stop = x.shape[0] // 4, 3 * x.shape[0] // 4
    _assert_close(xs[start:stop], x[start:stop], operation="exact")


@_uses_exact_comparison
def test_slice_negative_index_symbolic_eager():
    dynamic = _dyn(20, 900, 10)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    quarter, eighth = x.shape[0] // 4, x.shape[0] // 8
    _assert_close(xs[-quarter:], x[-quarter:], operation="exact")
    _assert_close(xs[:-eighth], x[:-eighth], operation="exact")
    _assert_close(
        xs[-3 * quarter : -eighth], x[-3 * quarter : -eighth], operation="exact"
    )
    _assert_close(xs[:, -64:], x[:, -64:], operation="exact")


@_uses_exact_comparison
def test_slice_step_noncontiguous_view_eager():
    # Strided slicing yields a non-contiguous view over the dynamic axis.
    dynamic = _dyn(128, 1024, 64)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    _assert_close(xs[::2], x[::2], operation="exact")
    _assert_close(xs[:, ::2], x[:, ::2], operation="exact")


def test_noncontiguous_transposed_operand_eager():
    dynamic = _dyn(36, 888, 12)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    transposed = xs.t()
    assert not transposed.is_contiguous()
    _assert_close(transposed + 1, x.t() + 1)


@_uses_exact_comparison
def test_flip_dynamic_axis_eager():
    # PyTorch has no negative-step slicing; flip is the negative-stride access.
    _run_rows(lambda x: torch.flip(x, dims=(0,)), _dyn(16, 1008, 8), operation="exact")


@_uses_exact_comparison
def test_index_select_symbolic_eager():
    dynamic = _dyn(32, 928, 16)
    x = _randn(*_shape(dynamic))
    idx = torch.arange(0, 16, dtype=torch.long)
    xs = _to_spyre(x, dynamic)
    idxs = _to_spyre(idx)
    _assert_close(
        torch.index_select(xs, 0, idxs),
        torch.index_select(x, 0, idx),
        operation="exact",
    )


@_uses_exact_comparison
def test_slice_static_axis_symbolic_eager():
    dynamic = _dyn(27, 999, 9)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    _assert_close(xs[:, :128], x[:, :128], operation="exact")


# TODO(#4328): eager gather; when it lands this becomes a positive test.
@expects_raise
@_uses_exact_comparison
def test_gather_static_axis_eager():
    dynamic = _dyn(24, 936, 24)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    idx = torch.randint(0, FEATURES, (rows, 32), dtype=torch.long)
    xs, idxs = _to_spyre(x, dynamic), _to_spyre(idx)
    with pytest.raises(NotImplementedError, match=r"Could not run 'aten::gather\.out'"):
        torch.gather(xs, 1, idxs)


# TODO(#4328): eager gather; when it lands this becomes a positive test.
@expects_raise
@_uses_exact_comparison
def test_gather_dynamic_axis_eager():
    dynamic = _dyn(20, 950, 10)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    idx = torch.randint(0, rows, (16, FEATURES), dtype=torch.long)
    xs, idxs = _to_spyre(x, dynamic), _to_spyre(idx)
    with pytest.raises(NotImplementedError, match=r"Could not run 'aten::gather\.out'"):
        torch.gather(xs, 0, idxs)


# TODO(#1002): eager scatter; when it lands this becomes a positive test.
@expects_raise
@_uses_exact_comparison
def test_scatter_static_axis_eager():
    dynamic = _dyn(96, 704, 32)
    rows = _rows(dynamic)
    x, src = _randn(rows, FEATURES), _randn(rows, 32)
    # Distinct column indices per row keep scatter deterministic.
    idx = torch.argsort(torch.rand(rows, FEATURES), dim=1)[:, :32]
    xs, srcs = _to_spyre(x, dynamic), _to_spyre(src, dynamic)
    idxs = _to_spyre(idx)
    with pytest.raises(
        NotImplementedError, match=r"Could not run 'aten::scatter\.src_out'"
    ):
        torch.scatter(xs, 1, idxs, srcs)


@_uses_exact_comparison
def test_clone_symbolic_eager():
    dynamic = _dyn(24, 948, 12)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    cloned = xs.clone()
    _assert_close(cloned, x, operation="exact")
    cloned.add_(1)  # Mutating the clone must not touch the source.
    _assert_close(xs, x, operation="exact")


@_uses_exact_comparison
def test_contiguous_after_transpose_eager():
    dynamic = _dyn(128, 384, 64)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    transposed = xs.transpose(0, 1)
    assert not transposed.is_contiguous()
    result = transposed.contiguous()
    assert result.is_contiguous()
    _assert_close(result, x.transpose(0, 1).contiguous(), operation="exact")


@_uses_exact_comparison
def test_dtype_cast_symbolic_eager():
    dynamic = _dyn(48, 1008, 16)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    target = torch.float32 if DTYPE is not torch.float32 else torch.bfloat16
    actual = xs.to(target)
    assert actual.dtype == target
    _assert_close(actual, x.to(target), operation="exact")


# ---------------------------------------------------------------------------
# G. Reductions
# ---------------------------------------------------------------------------


def test_sum_dynamic_axis_eager():
    _run_rows(lambda x: torch.sum(x, dim=0), _dyn(16, 936, 8), operation="reduction")


def test_sum_static_axis_eager():
    _run_rows(lambda x: torch.sum(x, dim=1), _dyn(32, 752, 16), operation="reduction")


def test_sum_keepdim_dynamic_axis_eager():
    _run_rows(
        lambda x: torch.sum(x, dim=0, keepdim=True),
        _dyn(30, 1020, 10),
        operation="reduction",
    )


def test_mean_dynamic_axis_eager():
    _run_rows(lambda x: torch.mean(x, dim=0), _dyn(32, 928, 32), operation="reduction")


def test_mean_last_dim_eager():
    _run_rows(lambda x: torch.mean(x, dim=-1), _dyn(20, 860, 10), operation="reduction")


def test_mean_keepdim_last_dim_eager():
    _run_rows(
        lambda x: torch.mean(x, dim=-1, keepdim=True),
        _dyn(192, 832, 64),
        operation="reduction",
    )


def test_max_dynamic_axis_eager():
    _run_rows(
        lambda x: torch.max(x, dim=0).values, _dyn(24, 804, 12), operation="reduction"
    )


def test_max_last_dim_eager():
    _run_rows(
        lambda x: torch.max(x, dim=-1).values, _dyn(16, 976, 8), operation="reduction"
    )


def test_min_dynamic_axis_eager():
    _run_rows(
        lambda x: torch.min(x, dim=0).values, _dyn(48, 848, 16), operation="reduction"
    )


def test_min_last_dim_eager():
    _run_rows(
        lambda x: torch.min(x, dim=-1).values, _dyn(18, 963, 9), operation="reduction"
    )


@_uses_exact_comparison
def test_argmax_dynamic_axis_eager():
    dynamic = _dyn(48, 840, 24)
    x = _unique_along(_shape(dynamic), dim=0)
    xs = _to_spyre(x, dynamic)
    _assert_close(torch.argmax(xs, dim=0), torch.argmax(x, dim=0), operation="exact")


@_uses_exact_comparison
def test_argmax_last_dim_eager():
    dynamic = _dyn(30, 910, 10)
    x = _unique_along(_shape(dynamic), dim=-1)
    xs = _to_spyre(x, dynamic)
    _assert_close(torch.argmax(xs, dim=-1), torch.argmax(x, dim=-1), operation="exact")


@_uses_exact_comparison
def test_argmax_keepdim_eager():
    dynamic = _dyn(48, 816, 48)
    x = _unique_along(_shape(dynamic), dim=-1)
    xs = _to_spyre(x, dynamic)
    _assert_close(
        torch.argmax(xs, dim=-1, keepdim=True),
        torch.argmax(x, dim=-1, keepdim=True),
        operation="exact",
    )


def test_softmax_symbolic_eager():
    _run_rows(
        lambda x: torch.softmax(x, dim=-1), _dyn(24, 900, 12), operation="softmax"
    )


# ---------------------------------------------------------------------------
# H. Matrix operations
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=(AssertionError, InductorError),
    reason="Known Spyre matmul issue: #6355 (FP32 batchmatmul unsupported / mismatch)",
)
def test_matmul_symbolic_eager():
    dynamic = _dyn(24, 1016, 8)
    x, y = _randn(*_shape(dynamic)), _randn(FEATURES, 512)
    xs = _to_spyre(x, dynamic)
    ys = _to_spyre(y)
    _assert_close(torch.matmul(xs, ys), torch.matmul(x, y), operation="matmul")


@pytest.mark.xfail(
    strict=True,
    raises=(AssertionError, InductorError),
    reason="Known Spyre matmul issue: #6777 (FP32 batchmatmul unsupported / mismatch)",
)
def test_bmm_symbolic_batch_eager():
    dynamic = _dyn(36, 180, 36)
    rows = _rows(dynamic)
    x, y = _randn(rows, 128, 64), _randn(rows, 64, 32)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(torch.bmm(xs, ys), torch.bmm(x, y), operation="matmul")


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Known Spyre numerical mismatch: #6355"
)
def test_addmm_symbolic_eager():
    dynamic = _dyn(16, 944, 16)
    rows = _rows(dynamic)
    x, y, bias = _randn(rows, FEATURES), _randn(FEATURES, 512), _randn(rows, 512)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y)
    bs = _to_spyre(bias, dynamic)
    _assert_close(torch.addmm(bs, xs, ys), torch.addmm(bias, x, y), operation="matmul")


# TODO(#6779): eager baddbmm; when it lands this becomes a positive test.
@expects_raise
def test_baddbmm_symbolic_eager():
    dynamic = _dyn(36, 252, 36)
    rows = _rows(dynamic)
    x, y = _randn(rows, 128, 64), _randn(rows, 64, 32)
    bias = _randn(rows, 128, 32)
    xs, ys, bs = _to_spyre(x, dynamic), _to_spyre(y, dynamic), _to_spyre(bias, dynamic)
    with pytest.raises(
        NotImplementedError, match=r"Could not run 'aten::baddbmm(\.out)?'"
    ):
        torch.baddbmm(bs, xs, ys)


# ---------------------------------------------------------------------------
# I. In-place and mutation operations
# ---------------------------------------------------------------------------


@_uses_exact_comparison
def test_add_inplace_symbolic_eager():
    dynamic = _dyn(18, 1017, 9)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    expected = x.clone().add_(y)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    result = xs.add_(ys)
    assert result is xs
    assert tuple(xs.shape) == shape  # Shape metadata survives the in-place op.
    _assert_close(xs, expected, operation="elementwise")
    _assert_close(ys, y, operation="exact")  # The other operand is unchanged.
    _assert_close(torch.relu(xs), torch.relu(expected))  # Still usable as dynamic.


@_uses_exact_comparison
def test_mul_inplace_symbolic_eager():
    dynamic = _dyn(72, 1008, 24)
    shape = _shape(dynamic)
    x = _randn(*shape)
    expected = x.clone().mul_(2)
    xs = _to_spyre(x, dynamic)
    result = xs.mul_(2)
    assert result is xs
    assert tuple(xs.shape) == shape
    _assert_close(xs, expected, operation="elementwise")
    _assert_close(
        torch.sum(xs, dim=0), torch.sum(expected, dim=0), operation="reduction"
    )


@_uses_exact_comparison
def test_copy_inplace_symbolic_eager():
    dyn_x, dyn_y = _dyn(24, 852, 12), _dyn(48, 648, 24)
    shape = _shape(dyn_x, dyn_y)
    x, y = _randn(*shape), _randn(*shape)
    xs = _to_spyre(x, dyn_x)
    ys = _to_spyre(y, dyn_y)
    result = xs.copy_(ys)
    assert result is xs
    _assert_close(xs, y, operation="exact")
    _assert_close(ys, y, operation="exact")  # The source is unchanged.


# TODO(#6483): eager index_copy_ with sharding resolution; when supported this becomes a positive test.
@expects_raise
@_uses_exact_comparison
def test_index_copy_symbolic_eager():
    dynamic = _dyn(20, 980, 10)
    x = _randn(*_shape(dynamic))
    idx = torch.arange(4, dtype=torch.long)
    src = _randn(4, FEATURES)
    xs, idxs, srcs = _to_spyre(x, dynamic), _to_spyre(idx), _to_spyre(src)
    with pytest.raises(InductorError, match=r"cannot resolve sharding"):
        xs.index_copy_(0, idxs, srcs)


# ---------------------------------------------------------------------------
# J. Multi-operation eager sequences
# ---------------------------------------------------------------------------


def test_sequence_relu_add_mul_symbolic_eager():
    dynamic = _dyn(64, 736, 32)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    actual = torch.relu(xs).add(ys).mul(0.5)
    expected = torch.relu(x).add(y).mul(0.5)
    _assert_close(actual, expected, operation="elementwise")


def test_sequence_transpose_reshape_relu_symbolic_eager():
    dynamic = _dyn(36, 972, 12)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    xs = _to_spyre(x, dynamic)
    actual = torch.relu(xs.transpose(0, 1).contiguous().reshape(FEATURES, rows))
    expected = torch.relu(x.transpose(0, 1).contiguous().reshape(FEATURES, rows))
    _assert_close(actual, expected, operation="elementwise")


def test_sequence_slice_cat_add_symbolic_eager():
    dynamic = _dyn(64, 512, 64)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    half = x.shape[0] // 2
    actual = torch.cat((xs[:half], xs[half:]), dim=0).add(1)
    expected = torch.cat((x[:half], x[half:]), dim=0).add(1)
    _assert_close(actual, expected, operation="elementwise")


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Known Spyre numerical mismatch: #6355"
)
def test_sequence_matmul_softmax_symbolic_eager():
    dynamic = _dyn(32, 1024, 16)
    x, weight = _randn(*_shape(dynamic)), _randn(FEATURES, FEATURES)
    xs, ws = _to_spyre(x, dynamic), _to_spyre(weight)
    actual = torch.softmax(torch.matmul(xs, ws), dim=-1)
    expected = torch.softmax(torch.matmul(x, weight), dim=-1)
    _assert_close(actual, expected, operation="softmax")


def test_sequence_index_select_add_inplace_symbolic_eager():
    dynamic = _dyn(24, 944, 8)
    x = _randn(*_shape(dynamic))
    idx = torch.arange(16, dtype=torch.long)
    xs, idxs = _to_spyre(x, dynamic), _to_spyre(idx)
    actual = torch.index_select(xs, 0, idxs)
    actual.add_(1)
    expected = torch.index_select(x, 0, idx).add_(1)
    _assert_close(actual, expected, operation="elementwise")


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Known Spyre numerical mismatch: #6777"
)
def test_sequence_cat_matmul_reshape_symbolic_eager():
    dynamic = _dyn(16, 784, 16)
    rows = _rows(dynamic)
    x = _randn(rows, 128)
    weight = _randn(256, 64)
    xs = _to_spyre(x, dynamic)
    ws = _to_spyre(weight)
    joined = torch.cat((xs, xs), dim=1)
    actual = torch.matmul(joined, ws).reshape(rows, 8, 8)
    joined_cpu = torch.cat((x, x), dim=1)
    expected = torch.matmul(joined_cpu, weight).reshape(rows, 8, 8)
    _assert_close(actual, expected, operation="matmul")


def test_sequence_slice_index_copy_sum_symbolic_eager():
    dynamic = _dyn(18, 927, 9)
    x = _randn(*_shape(dynamic))
    src = _randn(4, FEATURES)
    idx = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    expected = x.clone()
    expected[:16].index_copy_(0, idx, src)
    expected = expected.sum(dim=0)
    xs = _to_spyre(x, dynamic)
    srcs, idxs = _to_spyre(src), _to_spyre(idx)
    view = xs[:16]
    view.index_copy_(0, idxs, srcs)
    _assert_close(xs.sum(dim=0), expected, operation="reduction")


# ---------------------------------------------------------------------------
# K. Additional symbolic-dimension coverage
# ---------------------------------------------------------------------------


def test_batch_dynamic_elementwise_with_static_feature_size_eager():
    # Axis 0 is the only dynamic dimension. Axis 1 is static (384).
    dynamic = _dyn(96, 960, 32)
    shape = _shape(dynamic, tail=(384,))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(xs + ys, x + y, operation="elementwise")


def test_batch_dynamic_with_static_sequence_dimension_eager():
    # The sequence/feature dimension is fixed; only batch axis 0 is dynamic.
    dynamic = _dyn(20, 870, 10)
    x = _randn(*_shape(dynamic, tail=(128,)))
    xs = _to_spyre(x, dynamic)
    _assert_close(torch.relu(xs), torch.relu(x), operation="elementwise")


@no_size_sweep
def test_dynamic_tensor_minimum_and_maximum_boundary_eager():
    # Walks every size point (min, low, high, max) of one declared range.
    dynamic = _dyn(128, 896, 64)
    for rows in _size_points(dynamic).values():
        x = _randn(rows, FEATURES)
        xs = _to_spyre(x, dynamic)
        _assert_close(torch.relu(xs) + 1, torch.relu(x) + 1, operation="elementwise")


@pytest.mark.parametrize(
    ("op", "operation"),
    [
        (torch.relu, "elementwise"),
        (lambda x: x.reshape(x.shape[0], 16, 16), "exact"),
        (lambda x: x.transpose(0, 1), "exact"),
        (lambda x: torch.mean(x, dim=0), "reduction"),
        (lambda x: torch.softmax(x, dim=-1), "softmax"),
    ],
    ids=["relu", "reshape", "transpose", "mean_dim0", "softmax"],
)
@_uses_exact_comparison
def test_boundary_sizes_across_operations_eager(op, operation):
    dynamic = _dyn(36, 840, 12)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    _assert_close(op(xs), op(x), operation=operation)


@no_size_sweep
@_uses_exact_comparison
def test_single_row_static_input_eager():
    # A 1-row tensor cannot be dynamic (min >= 8), so it is transferred static.
    x = _randn(1, FEATURES)
    xs = _to_spyre(x)
    _assert_close(xs, x, operation="exact")
    _assert_close(torch.relu(xs), torch.relu(x))
    _assert_close(torch.sum(xs, dim=0), torch.sum(x, dim=0), operation="reduction")
    _assert_close(
        torch.softmax(xs, dim=-1), torch.softmax(x, dim=-1), operation="softmax"
    )


# ---------------------------------------------------------------------------
# L. The same operation across several runtime batch sizes
# ---------------------------------------------------------------------------
# These tests carry no batch parameter of their own: the suite-wide size sweep
# (min, low, high, max of each declared range) provides the batch sizes.


def test_elementwise_sequence_across_batch_sizes_eager():
    dynamic = _dyn(16, 984, 8)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    actual = torch.relu(xs).add(ys).mul(0.5)
    expected = torch.relu(x).add(y).mul(0.5)
    _assert_close(actual, expected, operation="elementwise")


@_uses_exact_comparison
def test_reshape_across_batch_sizes_eager():
    dynamic = _dyn(32, 864, 16)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    xs = _to_spyre(x, dynamic)
    _assert_close(xs.reshape(rows, 16, 16), x.reshape(rows, 16, 16), operation="exact")


@_uses_exact_comparison
def test_cat_across_batch_sizes_eager():
    dynamic = _dyn(27, 981, 9)
    shape = _shape(dynamic, tail=(128,))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    _assert_close(
        torch.cat((xs, ys), dim=0), torch.cat((x, y), dim=0), operation="exact"
    )
    _assert_close(
        torch.cat((xs, ys), dim=1), torch.cat((x, y), dim=1), operation="exact"
    )


def test_sum_across_batch_sizes_eager():
    dynamic = _dyn(24, 888, 24)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    _assert_close(torch.sum(xs, dim=0), torch.sum(x, dim=0), operation="reduction")


def test_softmax_across_batch_sizes_eager():
    dynamic = _dyn(20, 930, 10)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    _assert_close(
        torch.softmax(xs, dim=-1), torch.softmax(x, dim=-1), operation="softmax"
    )


@no_size_sweep
def test_repeated_ops_across_batch_sizes_eager():
    # Reuse the same ops back-to-back with growing and shrinking batch sizes in
    # one test to expose stale shape or buffer state between invocations.
    dynamic = _dyn(144, 864, 48)
    points = _size_points(dynamic)
    order = ("low", "max", "min", "low", "high", "min", "high", "max")
    for case in order:
        x = _randn(points[case], FEATURES)
        xs = _to_spyre(x, dynamic)
        _assert_close(torch.relu(xs), torch.relu(x), operation="elementwise")
        _assert_close(torch.sum(xs, dim=0), torch.sum(x, dim=0), operation="reduction")


# ---------------------------------------------------------------------------
# M. Transfer round trips
# ---------------------------------------------------------------------------

ROUND_TRIP_DTYPES = [
    pytest.param(
        torch.float16,
        marks=pytest.mark.xfail(
            strict=True,
            raises=AssertionError,
            reason="Known Spyre FP16 host<->device transfer mismatch (~50% elements, 1 ulp), #6355",
        ),
    ),
    torch.bfloat16,
    torch.float32,
]


@pytest.mark.parametrize("dtype", ROUND_TRIP_DTYPES, ids=str)
def test_round_trip_dynamic_eager(dtype):
    # Takes the dtype explicitly (independent of the per-test dtype fixture) so
    # FP16 transfer fidelity is checked here rather than in operation tests.
    dynamic = _dyn(24, 924, 12)
    x = _randn(*_shape(dynamic), dtype=dtype)
    xs = _to_spyre(x, dynamic)
    torch.testing.assert_close(xs.cpu(), x, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", ROUND_TRIP_DTYPES, ids=str)
def test_round_trip_static_control_eager(dtype):
    # Control for the test above: same transfer without dynamic metadata. If
    # only the dynamic variant fails, the dynamic path is at fault. The sizes
    # match the dynamic test so both transfer identical data volumes.
    x = _randn(*_shape(_dyn(24, 924, 12)), dtype=dtype)
    torch.testing.assert_close(_to_spyre(x).cpu(), x, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# N. Dynamic-shape contract (invalid specifications must be rejected)
# ---------------------------------------------------------------------------

# Exceptions the device is allowed to raise for an invalid dynamic spec. The
# exact type is not part of this suite's contract; rejection is.
# Cases the device currently accepts instead of rejecting.
DEVICE_ACCEPTS_INVALID_SPEC_IDS = {
    "max-above-128-times-granularity",
    "max-equal-to-min",
}

CONTRACT_ERRORS = (ValueError, RuntimeError, TypeError, AssertionError)

INVALID_SPEC_CASES = [
    pytest.param((128, 256), {1: _axis_spec(16, 512, 16)}, id="dynamic-axis-1-only"),
    pytest.param(
        (128, 256),
        {0: _axis_spec(64, 512, 16), 1: _axis_spec(16, 512, 16)},
        id="dynamic-axes-0-and-1",
    ),
    pytest.param((128, 4, 64), {2: _axis_spec(16, 128, 16)}, id="dynamic-axis-2-of-3d"),
    pytest.param((64, 256), _dyn(4, 128, 4), id="min-below-8"),
    pytest.param((128, 256), _dyn(24, 256, 16), id="min-not-multiple-of-granularity"),
    pytest.param((128, 256), _dyn(16, 250, 16), id="max-not-multiple-of-granularity"),
    # 129 * granularity: one granule beyond the largest allowed range.
    pytest.param((128, 256), _dyn(16, 2064, 16), id="max-above-128-times-granularity"),
    pytest.param((128, 256), _dyn(128, 128, 16), id="max-equal-to-min"),
    pytest.param((128, 256), _dyn(256, 128, 16), id="max-below-min"),
    pytest.param(
        (100, 256), _dyn(64, 512, 16), id="runtime-not-multiple-of-granularity"
    ),
    pytest.param((32, 256), _dyn(64, 512, 16), id="runtime-below-min"),
    pytest.param((1024, 256), _dyn(64, 512, 16), id="runtime-above-max"),
    pytest.param((1, 256), _dyn(8, 256, 8), id="single-row-runtime"),
]


@no_size_sweep
@pytest.mark.parametrize(("shape", "dynamic"), INVALID_SPEC_CASES)
def test_device_rejects_invalid_dynamic_spec_eager(request, shape, dynamic):
    # Bypasses _to_spyre so the device, not the test helper, is what rejects.
    if request.node.callspec.id in DEVICE_ACCEPTS_INVALID_SPEC_IDS:
        strict_xfail(
            request,
            raises=pytest.fail.Exception,
            reason="Known gap: device does not validate this dynamic spec, #6355",
        )
    x = _randn(*shape)
    with pytest.raises(CONTRACT_ERRORS):
        x.to(DEVICE, dynamic=dynamic)
