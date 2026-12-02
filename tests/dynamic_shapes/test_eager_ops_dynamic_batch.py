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

"""Eager-mode dynamic-shape tests for tensors transferred to Spyre.

The suite validates operations on tensors with a dynamic batch dimension
across min, low, high, and max runtime sizes, using CPU references and
independent output-shape checks. Tests cover ranks 2–6 and FP16, BF16, and
FP32; selected cases document known backend limitations or expected errors.

Execution mechanics:
Eager operations on tensors transferred with dynamic specs execute through
``dynamic=False`` frames that specialize on the concrete runtime size of each
call. This suite validates end-to-end eager dispatch, memory management, and
numerical correctness across representative runtime sizes, rather than the
generation of a single polymorphic symbolic-shape kernel (which is tested
under ``torch.compile(..., dynamic=True)``).

Relationship to other test suites:
- Complementary to ``tests/tensor/test_eager_op_declared_dynamic.py`` (which focuses
  on Dynamo mark propagation and eager wrapper mechanics) by providing comprehensive
  operator-level behavioral sweeps across ranks, dimensions, and dtypes.
- Distinct from ``tests/dynamic_shapes/test_batch_dim_module_level_eager.py`` (which
  tests composite neural network architectures and full layers) by isolating
  individual PyTorch ATen ops and multi-op eager execution sequences.
"""

import copy
import functools
import itertools
import os
import regex as re
from math import lcm, prod
from zlib import crc32

import pytest
import torch
import torch.nn.functional as F
from torch._dynamo.exc import TorchRuntimeError
from torch._inductor.exc import InductorError
from inductor.utils_inductor import (  # type: ignore[attr-defined]
    expects_raise,
    strict_xfail,
)


DEVICE = os.environ.get("SPYRE_DEVICE", "spyre:0")
DTYPE = torch.float16  # Reassigned by the autouse per-test dtype fixture.
FEATURES = 256  # Default static (feature) size; axis 0 is the dynamic batch.

# Maximum number of granularity units a dynamic axis may span.
MAX_GRANULARITY_MULTIPLE = 256

# Match the documented defaults used by torch.testing.assert_close.
# Override only when a measured Spyre-specific numerical tolerance is justified.
PYTORCH_ASSERT_CLOSE_TOLERANCES = {
    torch.float16: (1e-3, 1e-5),
    torch.bfloat16: (1.6e-2, 1e-5),
    torch.float32: (1.3e-6, 1e-5),
    torch.float64: (1e-7, 1e-7),
}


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

if ENV_DTYPE is not None:
    DTYPES = [ENV_DTYPE]
else:
    DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def no_size_sweep(test):
    """Opt a test out of the automatic min/low/high/max runtime-size sweep."""
    test._no_size_sweep = True
    return test


class NumericalMismatch(AssertionError):
    """Values differ beyond tolerance (as opposed to a shape or contract failure)."""


def pytest_generate_tests(metafunc):
    """Parametrize tests across DTYPES; negative tests run only on float16."""
    if "test_dtype" in metafunc.fixturenames:
        if getattr(metafunc.function, "_expects_raise", False) and ENV_DTYPE is None:
            dtypes = [torch.float16]
        else:
            dtypes = DTYPES
        metafunc.parametrize(
            "test_dtype",
            dtypes,
            ids=[str(d).split(".")[-1] for d in dtypes],
        )


@pytest.fixture(autouse=True)
def _select_dtype_for_test(request, test_dtype):
    """Set the active dtype for each test; SPYRE_DTYPE overrides the parameter."""
    global DTYPE
    torch.manual_seed(crc32(request.node.nodeid.encode("utf-8")))
    DTYPE = test_dtype


SIZE_CASES = ("min", "low", "high", "max")
SIZE_CASE: str | None = None


def _sweep_all_sizes(test):
    """Run the test at every configured runtime batch size and report all failures."""

    @functools.wraps(test)
    def wrapper(*args, **kwargs):
        global SIZE_CASE
        failures = []
        try:
            for case in SIZE_CASES:
                SIZE_CASE = case
                try:
                    test(*args, **kwargs)
                except (Exception, pytest.fail.Exception) as exc:
                    failures.append((case, exc))
        finally:
            SIZE_CASE = None
        if failures:
            first = failures[0][1]
            if hasattr(first, "add_note"):
                first.add_note(
                    "failing runtime size cases: "
                    + ", ".join(case for case, _ in failures)
                    + f" (traceback shown is for {failures[0][0]})"
                )
            raise first

    return wrapper


# Only axis 0 (the batch dimension) may be dynamic.
# Constraints:
#   min >= 8
#   max > min
#   min and max are multiples of granularity
#   max <= 256 * granularity
#   min <= runtime size <= max, runtime size a multiple of granularity
def _axis_spec(minimum, maximum, granularity):
    """Return the metadata for one dynamic axis."""
    return {"min": minimum, "max": maximum, "granularity": granularity}


def _dyn(minimum, maximum, granularity):
    """Return a batch-only (axis 0) dynamic specification."""
    return {0: _axis_spec(minimum, maximum, granularity)}


def _common_range(*dynamics):
    """Return the common valid range and least-common-multiple granularity."""
    specs = [dynamic[0] for dynamic in dynamics]
    granularity = lcm(*(spec["granularity"] for spec in specs))
    minimum = max(spec["min"] for spec in specs)
    minimum = -(-minimum // granularity) * granularity
    maximum = min(spec["max"] for spec in specs)
    maximum = maximum // granularity * granularity
    assert minimum < maximum, f"specs {dynamics} have no common range"
    return minimum, maximum, granularity


def _size_points(*dynamics):
    """Return the four runtime batch sizes valid for the supplied specification(s)."""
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
    assert minimum < points["low"] < points["high"] < maximum, points
    return points


def _rows(*dynamics):
    """Return the runtime batch size for the running test's size case."""
    if SIZE_CASE is None:
        raise RuntimeError("_rows() requires a size-swept test (no size case active)")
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


_MAX_EXACT_INTEGER = {
    torch.float16: 1024,
    torch.bfloat16: 256,
    torch.float32: 2**24,
}


def _unique_along(shape, dim):
    """Return distinct values along ``dim`` that are exactly representable in DTYPE."""
    limit = _MAX_EXACT_INTEGER[DTYPE]
    assert shape[dim] <= limit, (
        f"{shape[dim]} distinct values are not exactly representable in {DTYPE}"
    )
    return torch.argsort(torch.randn(shape), dim=dim).to(DTYPE)


def _to_spyre(cpu_tensor, dynamic=None):
    """Transfer a CPU tensor to Spyre with valid batch-only dynamic metadata."""
    _validate_dynamic_spec(dynamic, cpu_tensor.shape)
    return cpu_tensor.to(DEVICE, dynamic=dynamic) if dynamic else cpu_tensor.to(DEVICE)


OPERATION_TOLERANCES = {
    "exact": {
        torch.float16: (0.0, 0.0),
        torch.bfloat16: (0.0, 0.0),
        torch.float32: (0.0, 0.0),
        torch.float64: (0.0, 0.0),
    },
    # BF16 atol: CPU and Spyre are about equally far from FP32. The largest gap
    # between them near zero is 0.0039, one BF16 step in [0.5, 1).
    "elementwise": {
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (1.6e-2, 8e-3),
        torch.float32: (1.3e-6, 1e-5),
        torch.float64: (1e-7, 1e-7),
    },
    # GELU keeps a strict BF16 atol: the wider elementwise atol hides #6780,
    # whose largest reported error is 0.0022.
    "gelu": {
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (1.6e-2, 1e-5),
        torch.float32: (1.3e-6, 1e-5),
        torch.float64: (1e-7, 1e-7),
    },
    "sigmoid": {
        torch.float16: (1e-2, 1e-5),
        torch.bfloat16: (1.6e-2, 1e-5),
        torch.float32: (1e-3, 1e-5),
        torch.float64: (1e-7, 1e-7),
    },
    "reduction": {
        torch.float16: (1e-2, 1e-1),
        torch.bfloat16: (2e-2, 2e-1),
        torch.float32: (1e-4, 1e-4),
        torch.float64: (1e-7, 1e-7),
    },
    # bf16 stays at the strict default: its mismatch is an open bug (#6777), so
    # every bf16 matmul-family test is a strict xfail instead of a wider atol.
    # FP32 atol: Spyre is closer to FP64 than CPU FP32 is (max error 2.2e-5
    # against 6.8e-5), so the gap to the CPU reference is mostly CPU rounding.
    "matmul": {**PYTORCH_ASSERT_CLOSE_TOLERANCES, torch.float32: (1.3e-6, 5e-5)},
    # Module outputs require an absolute tolerance for near-zero values.
    "module": {
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (3.2e-2, 1e-2),
        torch.float32: (1.3e-6, 1e-5),
        torch.float64: (1e-7, 1e-7),
    },
    "softmax": {
        torch.float16: (1e-3, 1e-5),
        torch.bfloat16: (1.6e-2, 1e-5),
        torch.float32: (2e-3, 1e-4),
        torch.float64: (1e-7, 1e-7),
    },
    # BF16 atol: Spyre differs from CPU by up to 0.008 beyond rtol (one BF16
    # step in [1, 2)). Spyre's max error against FP32 is 2.5-4.4x CPU's.
    "norm": {
        torch.float16: (1e-2, 1e-2),
        torch.bfloat16: (1.6e-2, 2e-2),
        torch.float32: (1.3e-6, 1e-5),
        torch.float64: (1e-7, 1e-7),
    },
}


# Means share the reduction rtol; only their scaled atol differs.
OPERATION_TOLERANCES["mean"] = OPERATION_TOLERANCES["reduction"]


def _tolerance_for(operation):
    """Return the configured (rtol, atol) for an operation family and DTYPE."""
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
    return rtol, atol


def _assert_values_close(actual, expected, *, rtol, atol):
    """Compare values only; a mismatch raises NumericalMismatch."""
    try:
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
    except AssertionError as exc:
        raise NumericalMismatch(str(exc)) from exc


# Sum error grows with the number of terms and the input size, not with the
# (possibly cancelling) result: atol = factor * sqrt(terms) * rms(input).
# Largest errors measured on Spyre, in these units without the factor:
# FP16 about 0.012, BF16 about 0.017. The factors leave about 2x headroom.
_REDUCTION_ATOL_PER_UNIT = {
    torch.float16: 12 * 2.0**-9,
    torch.bfloat16: 4 * 2.0**-7,
}


def _reduction_atol(reduced_from, expected, *, is_mean):
    """atol for a sum or mean of ``reduced_from`` that produced ``expected``."""
    terms = reduced_from.numel() / expected.numel()
    rms = reduced_from.float().pow(2).mean().sqrt().item()
    atol = _REDUCTION_ATOL_PER_UNIT[DTYPE] * terms**0.5 * rms
    # A mean is a sum divided by the number of terms, and so is its error.
    return atol / terms if is_mean else atol


def _assert_close(
    actual,
    expected,
    *,
    operation="elementwise",
    atol=None,
    rtol=None,
    shape=None,
    reduced_from=None,
):
    """Compare Spyre output with CPU reference and validate output shape."""
    if shape is not None:
        assert tuple(actual.shape) == tuple(shape), (
            f"output shape mismatch: Spyre={tuple(actual.shape)}, "
            f"expected={tuple(shape)}"
        )
    assert tuple(actual.shape) == tuple(expected.shape), (
        f"shape mismatch: Spyre={tuple(actual.shape)}, CPU={tuple(expected.shape)}"
    )
    default_rtol, default_atol = _tolerance_for(operation)
    if operation in ("reduction", "mean") and reduced_from is not None:
        if DTYPE in _REDUCTION_ATOL_PER_UNIT:
            default_atol = _reduction_atol(
                reduced_from, expected, is_mean=operation == "mean"
            )
    _assert_values_close(
        actual,
        expected,
        rtol=default_rtol if rtol is None else rtol,
        atol=default_atol if atol is None else atol,
    )


def _xfail_known_matmul_mismatch(request):
    """Strictly xfail a fp16/bf16 matmul-family test: both mismatches are open bugs."""
    if DTYPE == torch.bfloat16:
        strict_xfail(
            request,
            raises=NumericalMismatch,
            reason="Known BF16 matmul numerical mismatch (static and dynamic): #6777",
        )
    elif DTYPE == torch.float16:
        strict_xfail(
            request,
            raises=NumericalMismatch,
            reason="Known FP16 matmul numerical mismatch against CPU: #6355",
        )


def _xfail_known_softmax_mismatch(request):
    """Strictly xfail FP16 softmax: about 1% relative error on Spyre."""
    if DTYPE == torch.float16:
        strict_xfail(
            request,
            raises=NumericalMismatch,
            reason="Known FP16 softmax numerical mismatch: #6785",
        )


def _batch_features(rows):
    """Output shape of an op that maps (rows, FEATURES) to the same shape."""
    return (rows, FEATURES)


def _tail(rank):
    """Static dimensions after the batch axis for a tensor of ``rank`` (2 to 6)."""
    assert 2 <= rank <= 6, rank
    return (2,) * (rank - 2) + (FEATURES,)


def _same_shape(tail):
    """Output shape of an op that keeps the (rows, *tail) input shape."""
    return lambda rows: (rows, *tail)


def _run_rows(
    op, dynamic, out_shape, tail=(FEATURES,), operation="elementwise", prepare=None
):
    """Run unary op on dynamic tensor and compare with CPU reference."""
    rows = _rows(dynamic)
    x = _randn(rows, *tail)
    if prepare is not None:
        x = prepare(x)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    _assert_close(
        op(xs), op(x), operation=operation, shape=out_shape(rows), reduced_from=x
    )


def _run_binary(op, dynamic, operation="elementwise", tail=(FEATURES,)):
    shape = _shape(dynamic, tail=tail)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(op(xs, ys), op(x, y), operation=operation, shape=shape)


def test_dynamic_output_can_feed_followup_eager_op():
    """Exercise output metadata propagation behaviorally, without private APIs."""
    dynamic = _dyn(32, 960, 16)
    shape = _shape(dynamic)
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()

    first = torch.relu(xs)
    assert tuple(first.shape) == shape
    assert first.device.type == xs.device.type

    second = torch.sigmoid(first)
    assert tuple(second.shape) == shape
    _assert_close(second, torch.sigmoid(torch.relu(x)), operation="sigmoid")


@no_size_sweep
def test_module_reuses_dynamic_input_max_to_min_eager():
    """Reuse max input allocation across descending and repeated batch sizes."""
    dynamic = _dyn(32, 256, 16)
    points = _size_points(dynamic)
    maximum = points["max"]

    tail = _tail(3)
    out_tail = (*tail[:-1], 128)
    x = _randn(maximum, *tail)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    x_before = x.clone()
    xs_before = xs.cpu().clone()

    cpu_module = torch.nn.Sequential(
        torch.nn.Linear(FEATURES, 128),
        torch.nn.ReLU(),
    ).to(dtype=DTYPE)
    module = copy.deepcopy(cpu_module).to(device=DEVICE)
    cpu_module.eval()
    module.eval()

    order = ("max", "high", "low", "min", "high", "min", "max")
    for case in order:
        rows = points[case]
        x_view = x[:rows]
        xs_view = xs[:rows]
        expected = cpu_module(x_view)
        actual = module(xs_view)

        assert tuple(actual.shape) == (rows, *out_tail), (
            f"module output shape stale for {case}: {tuple(actual.shape)}"
        )
        _assert_close(actual, expected, operation="module", shape=(rows, *out_tail))
        _assert_close(xs, xs_before, operation="exact")
        _assert_close(x, x_before, operation="exact")


def test_module_call_preserves_input_and_dynamic_output_eager():
    """A non-mutating module call must leave its input unchanged."""
    dynamic = _dyn(32, 960, 16)
    shape = _shape(dynamic, tail=_tail(3))
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    x_before = x.clone()
    xs_before = xs.cpu().clone()

    module = torch.nn.Sequential(
        torch.nn.Linear(FEATURES, 128),
        torch.nn.ReLU(),
    ).to(device=DEVICE, dtype=DTYPE)
    actual = module(xs)
    expected = module.cpu()(x)

    assert tuple(actual.shape) == (*shape[:-1], 128)
    assert tuple(xs.shape) == shape
    _assert_close(xs, xs_before, operation="exact")
    _assert_close(x, x_before, operation="exact")
    _assert_close(actual, expected, operation="module", shape=(*shape[:-1], 128))

    chained = torch.relu(actual)
    assert tuple(chained.shape) == (*shape[:-1], 128)
    _assert_close(
        chained,
        torch.relu(actual.cpu()),
        operation="elementwise",
        shape=(*shape[:-1], 128),
    )


def test_module_output_feeds_second_module_eager():
    """Pass a dynamic output directly across two eager module boundaries."""
    dynamic = _dyn(32, 960, 16)
    shape = _shape(dynamic, tail=_tail(4))
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()

    cpu_first = torch.nn.Sequential(
        torch.nn.Linear(FEATURES, 128),
        torch.nn.ReLU(),
    ).to(dtype=DTYPE)
    cpu_second = torch.nn.Sequential(
        torch.nn.Linear(128, 64),
        torch.nn.ReLU(),
    ).to(dtype=DTYPE)
    spyre_first = copy.deepcopy(cpu_first).to(device=DEVICE)
    spyre_second = copy.deepcopy(cpu_second).to(device=DEVICE)

    intermediate = spyre_first(xs)
    assert tuple(intermediate.shape) == (*shape[:-1], 128)
    _assert_close(
        intermediate, cpu_first(x), operation="module", shape=(*shape[:-1], 128)
    )

    actual = spyre_second(intermediate)
    assert tuple(actual.shape) == (*shape[:-1], 64)
    expected = cpu_second(intermediate.cpu())
    _assert_close(actual, expected, operation="module", shape=(*shape[:-1], 64))


def test_module_dynamic_input_with_static_buffer_eager():
    """Combine a dynamic input with a module-owned static feature bias."""
    dynamic = _dyn(32, 960, 16)
    shape = _shape(dynamic, tail=_tail(6))
    x = _randn(*shape)
    bias = _randn(FEATURES)

    class AddStaticBias(torch.nn.Module):
        def __init__(self, initial_bias):
            super().__init__()
            self.register_buffer("bias", initial_bias.clone())

        def forward(self, value):
            return torch.relu(value + self.bias)

    cpu_module = AddStaticBias(bias).to(dtype=DTYPE)
    spyre_module = copy.deepcopy(cpu_module).to(device=DEVICE)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()

    expected = cpu_module(x)
    actual = spyre_module(xs)

    assert tuple(actual.shape) == shape
    assert tuple(spyre_module.bias.shape) == (FEATURES,)
    _assert_close(actual, expected, operation="elementwise")


@no_size_sweep
def test_reuse_dynamic_tensor_after_inplace_operation_eager():
    """Reuse one dynamic allocation after mutation and across batch sizes."""
    dynamic = _dyn(32, 256, 16)
    points = _size_points(dynamic)
    maximum = points["max"]
    x = _randn(maximum, FEATURES)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    x_expected = x.clone().add_(0.25)
    xs.add_(0.25)
    _assert_close(xs, x_expected, operation="elementwise", shape=(maximum, FEATURES))
    xs_after_add = xs.cpu().clone()

    for case in ("max", "high", "low", "min", "high", "min", "max"):
        rows = points[case]
        actual = torch.relu(xs[:rows])
        expected = torch.relu(x_expected[:rows])
        assert tuple(actual.shape) == (rows, FEATURES), (
            f"stale output shape after in-place reuse at {case}: {tuple(actual.shape)}"
        )
        _assert_close(actual, expected, operation="elementwise", shape=(rows, FEATURES))
        _assert_close(xs, xs_after_add, operation="exact")


def test_keepdim_reduction_output_feeds_module_eager():
    """Feed a keepdim reduction result into a second eager module."""
    dynamic = _dyn(32, 960, 16)
    shape = _shape(dynamic, tail=_tail(4))
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()

    cpu_module = torch.nn.Linear(1, 4).to(dtype=DTYPE)
    spyre_module = copy.deepcopy(cpu_module).to(device=DEVICE)

    reduced = torch.sum(xs, dim=-1, keepdim=True)
    expected_reduced = torch.sum(x, dim=-1, keepdim=True)
    assert tuple(reduced.shape) == (*shape[:-1], 1)
    _assert_close(
        reduced,
        expected_reduced,
        operation="reduction",
        reduced_from=x,
        shape=(*shape[:-1], 1),
    )

    actual = spyre_module(reduced)
    expected = cpu_module(reduced.cpu())
    assert tuple(actual.shape) == (*shape[:-1], 4)
    _assert_close(actual, expected, operation="module", shape=(*shape[:-1], 4))


_BROADCAST_LEN = r"Attempting to broadcast a dimension of length \d+ at -{dim}!"
_FAKE = TorchRuntimeError
# Each case is (op, x tail, y tail, error type, root-cause pattern): the static
# dimensions after the batch axis, then the exception type the op raises and a
# regex for the underlying reason. Dynamo wraps the fake-tensor failure, so the
# reason is only in the end of the ``__cause__`` chain. The two operands share
# one dynamic spec; only their runtime batch sizes differ.
MISMATCHED_BATCH_CASES = [
    pytest.param(
        torch.add,
        (FEATURES,),
        (FEATURES,),
        _FAKE,
        _BROADCAST_LEN.format(dim=2),
        id="add",
    ),
    pytest.param(
        torch.mul,
        (FEATURES,),
        (FEATURES,),
        _FAKE,
        _BROADCAST_LEN.format(dim=2),
        id="mul",
    ),
    pytest.param(
        torch.maximum,
        (FEATURES,),
        (FEATURES,),
        _FAKE,
        _BROADCAST_LEN.format(dim=2),
        id="maximum",
    ),
    pytest.param(
        lambda a, b: torch.where(a > 0, a, b),
        (FEATURES,),
        (FEATURES,),
        _FAKE,
        _BROADCAST_LEN.format(dim=2) + " Mismatching argument at index 2",
        id="where",
    ),
    pytest.param(
        lambda a, b: torch.cat((a, b), dim=1),
        (FEATURES,),
        (FEATURES,),
        _FAKE,
        "Sizes of tensors must match except in dimension 1",
        id="cat_static_dim",
    ),
    pytest.param(
        lambda a, b: torch.stack((a, b), dim=0),
        (FEATURES,),
        (FEATURES,),
        _FAKE,
        "stack expects each tensor to be equal size",
        id="stack",
    ),
    pytest.param(
        lambda a, b: a.add_(b),
        (FEATURES,),
        (FEATURES,),
        _FAKE,
        _BROADCAST_LEN.format(dim=2),
        id="add_",
    ),
    pytest.param(
        lambda a, b: a.copy_(b),
        (FEATURES,),
        (FEATURES,),
        InductorError,
        "Broadcast failed in ExpandView",
        id="copy_",
    ),
    pytest.param(
        lambda a, b: a + b,
        (FEATURES,),
        (1,),
        _FAKE,
        _BROADCAST_LEN.format(dim=2),
        id="broadcast_dynamic_column",
    ),
    pytest.param(
        torch.add,
        (8, 32),
        (8, 32),
        _FAKE,
        _BROADCAST_LEN.format(dim=3),
        id="add_3d",
    ),
    pytest.param(
        torch.bmm,
        (128, 64),
        (64, 32),
        _FAKE,
        "Expected size for first two dimensions of batch2 tensor",
        id="bmm",
    ),
]


def _exception_chain_text(error):
    """The messages of ``error`` and of every exception in its ``__cause__`` chain."""
    texts = []
    while error is not None:
        texts.append(str(error))
        error = error.__cause__
    return "\n".join(texts)


@expects_raise
@no_size_sweep
@pytest.mark.parametrize(
    ("op", "x_tail", "y_tail", "error", "message"), MISMATCHED_BATCH_CASES
)
def test_op_rejects_mismatched_runtime_batch_sizes_eager(
    op, x_tail, y_tail, error, message
):
    """Verify ops reject tensors with different valid runtime batch sizes."""
    dynamic = _dyn(16, 256, 16)
    points = _size_points(dynamic)
    for case_x, case_y in itertools.permutations(SIZE_CASES, 2):
        x = _randn(points[case_x], *x_tail)
        y = _randn(points[case_y], *y_tail)
        xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
        with pytest.raises(error) as raised:
            op(xs, ys)
        assert re.search(message, _exception_chain_text(raised.value))


def _spec_accepts(dynamic, rows):
    """Whether ``rows`` is a valid runtime batch size for the dynamic spec."""
    spec = dynamic[0]
    return spec["min"] <= rows <= spec["max"] and rows % spec["granularity"] == 0


# Each case is (first spec, second spec). The first spec's min/low/high/max
# runtime sizes are all valid for it; those not valid for the second spec must be
# rejected at the transfer and the others must still add.
OUT_OF_RANGE_SECOND_SPEC_CASES = [
    pytest.param(_dyn(16, 256, 16), _dyn(128, 512, 64), id="below-second-min"),
    pytest.param(_dyn(16, 256, 16), _dyn(8, 32, 8), id="above-second-max"),
    pytest.param(
        _dyn(16, 256, 16),
        _dyn(32, 256, 32),
        id="not-multiple-of-second-granularity",
    ),
]


@expects_raise
@no_size_sweep
@pytest.mark.parametrize(("dyn_x", "dyn_y"), OUT_OF_RANGE_SECOND_SPEC_CASES)
def test_binary_op_rejects_runtime_batch_outside_second_spec_eager(dyn_x, dyn_y):
    rejected = 0
    for case, rows in _size_points(dyn_x).items():
        shape = (rows, FEATURES)
        x, y = _randn(*shape), _randn(*shape)
        xs = _to_spyre(x, dyn_x)  # Valid for the first spec.
        x = xs.cpu()
        assert tuple(xs.shape) == shape

        if _spec_accepts(dyn_y, rows):
            # Positive control: a size valid for both specs must still work.
            ys = _to_spyre(y, dyn_y)
            y = ys.cpu()
            _assert_close(xs + ys, x + y, shape=shape)
            continue

        rejected += 1
        spec = dyn_y[0]
        if rows < spec["min"] or rows > spec["max"]:
            message = (
                rf"current size {rows} at dim 0 is not within "
                rf"\[min={spec['min']}, max={spec['max']}\]"
            )
        else:
            message = (
                rf"current size {rows} at dim 0 is not a multiple of "
                rf"granularity={spec['granularity']}"
            )
        # Bypasses _to_spyre so the device, not the test helper, validates.
        with pytest.raises(ValueError, match=message):
            y.to(DEVICE, dynamic=dyn_y)
    assert rejected > 0, "case does not exercise any out-of-range runtime size"


# ---------------------------------------------------------------------------
# A. Elementwise operations
# ---------------------------------------------------------------------------


def test_relu_symbolic_eager():
    # Rank 3 input; only axis 0 (batch) is dynamic.
    tail = _tail(3)
    _run_rows(torch.relu, _dyn(16, 1024, 8), _same_shape(tail), tail=tail)


def test_sigmoid_symbolic_eager():
    tail = _tail(4)
    _run_rows(
        torch.sigmoid,
        _dyn(64, 320, 64),
        _same_shape(tail),
        tail=tail,
        operation="sigmoid",
    )


def test_abs_symbolic_eager():
    tail = _tail(5)
    _run_rows(torch.abs, _dyn(32, 976, 16), _same_shape(tail), tail=tail)


def test_neg_symbolic_eager():
    tail = _tail(6)
    _run_rows(torch.neg, _dyn(24, 912, 8), _same_shape(tail), tail=tail)


def test_add_symbolic_eager():
    _run_binary(torch.add, _dyn(64, 576, 64), tail=_tail(3))


def test_multiply_symbolic_eager():
    _run_binary(torch.mul, _dyn(16, 688, 16), tail=_tail(4))


def test_divide_symbolic_eager():
    dynamic = _dyn(20, 990, 10)
    shape = _shape(dynamic, tail=_tail(5))
    x, y = _randn(*shape), _randn(*shape).abs().add_(0.5)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(
        torch.div(xs, ys), torch.div(x, y), operation="elementwise", shape=shape
    )


def test_log_symbolic_eager():
    # Keep inputs positive so the result is finite for every runtime batch size.
    _run_rows(
        torch.log,
        _dyn(32, 960, 16),
        _batch_features,
        prepare=lambda x: x.abs().add_(0.5),
    )


def test_pow_symbolic_eager():
    _run_rows(lambda x: torch.pow(x, 2), _dyn(24, 936, 12), _batch_features)


def test_clamp_symbolic_eager():
    _run_rows(
        lambda x: torch.clamp(x, min=-1.0, max=1.0), _dyn(40, 920, 20), _batch_features
    )


def test_pad_symbolic_eager():
    # Pad only the final static feature dimension; batch axis 0 stays dynamic.
    _run_rows(
        lambda x: F.pad(x, (1, 2), mode="constant", value=0.25),
        _dyn(48, 912, 24),
        lambda rows: (rows, FEATURES + 3),
    )


# ---------------------------------------------------------------------------
# B. Common transformer operations
# ---------------------------------------------------------------------------


def test_exp_symbolic_eager(request):
    if DTYPE == torch.float32:
        strict_xfail(
            request,
            raises=NumericalMismatch,
            reason="Known FP32 exp numerical mismatch: #6781",
        )
    _run_rows(torch.exp, _dyn(96, 800, 32), _batch_features)


def test_tanh_symbolic_eager():
    if DTYPE == torch.float32:
        # TODO(#6782): Spyre does not support tanh on IEEE_FP32 yet.
        with pytest.raises(
            InductorError,
            match=r"does not support: tanh on DataFormats\.IEEE_FP32",
        ):
            _run_rows(torch.tanh, _dyn(24, 984, 12), _batch_features)
        return
    _run_rows(torch.tanh, _dyn(24, 984, 12), _batch_features)


def test_gelu_symbolic_eager(request):
    if DTYPE == torch.bfloat16:
        strict_xfail(
            request,
            raises=NumericalMismatch,
            reason="Known BF16 GELU numerical mismatch: #6780",
        )
    if DTYPE == torch.float32:
        # TODO(#6783): Spyre does not support gelufwd on IEEE_FP32 yet.
        with pytest.raises(
            InductorError,
            match=r"does not support: gelufwd on DataFormats\.IEEE_FP32",
        ):
            _run_rows(F.gelu, _dyn(128, 640, 64), _batch_features, operation="gelu")
        return
    _run_rows(F.gelu, _dyn(128, 640, 64), _batch_features, operation="gelu")


def test_silu_symbolic_eager():
    # silu is x * sigmoid(x); Spyre's sigmoid is approximate, so use that family.
    _run_rows(F.silu, _dyn(36, 780, 12), _batch_features, operation="sigmoid")


def test_sqrt_symbolic_eager():
    # Shift to strictly positive inputs: sqrt of a negative value is NaN.
    _run_rows(
        torch.sqrt,
        _dyn(16, 952, 8),
        _batch_features,
        prepare=lambda t: t.abs().add_(0.5),
    )


def test_layer_norm_symbolic_eager():
    # 4D coverage: normalize the last static dimension; batch axis 0 is dynamic.
    dynamic = _dyn(32, 800, 16)
    tail = (8, 4, FEATURES)
    shape = _shape(dynamic, tail=tail)
    x = _randn(*shape)
    weight, bias = _randn(FEATURES), _randn(FEATURES)
    xs = _to_spyre(x, dynamic)
    ws, bs = _to_spyre(weight), _to_spyre(bias)
    x, weight, bias = xs.cpu(), ws.cpu(), bs.cpu()
    actual = F.layer_norm(xs, (FEATURES,), ws, bs)
    expected = F.layer_norm(x, (FEATURES,), weight, bias)
    _assert_close(actual, expected, operation="norm", shape=shape)


def test_where_symbolic_eager():
    dynamic = _dyn(27, 945, 9)
    shape = _shape(dynamic, tail=_tail(4))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    actual = torch.where(xs > 0, xs, ys)
    expected = torch.where(x > 0, x, y)
    _assert_close(actual, expected, operation="exact", shape=shape)


@pytest.mark.parametrize(
    "compare",
    [torch.gt, torch.ge, torch.lt, torch.le, torch.eq, torch.ne],
    ids=lambda fn: fn.__name__,
)
def test_comparison_symbolic_eager(compare):
    dynamic = _dyn(32, 1024, 32)
    shape = _shape(dynamic, tail=_tail(5))
    x = _randn(*shape)
    y = x.clone()
    y[::2] = _randn((shape[0] + 1) // 2, *shape[1:])
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(compare(xs, ys), compare(x, y), operation="exact", shape=shape)


def test_masked_fill_symbolic_eager():
    dynamic = _dyn(20, 890, 10)
    shape = _shape(dynamic, tail=_tail(6))
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    actual = xs.masked_fill(xs > 0, -1.0)
    expected = x.masked_fill(x > 0, -1.0)
    _assert_close(actual, expected, operation="exact", shape=shape)


# ---------------------------------------------------------------------------
# C. Broadcasting and mixed operands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("broadcast_kind", ("scalar", "static_row"))
def test_broadcast_dynamic_with_scalar_or_static_row_eager(broadcast_kind):
    if broadcast_kind == "scalar":
        dynamic = _dyn(24, 876, 12)
        shape = _shape(dynamic)
        x = _randn(*shape)
        xs = _to_spyre(x, dynamic)
        x = xs.cpu()
        _assert_close(xs + 2.5, x + 2.5, shape=shape)
        _assert_close(xs * 0.5, x * 0.5, shape=shape)
        _assert_close(3.0 - xs, 3.0 - x, shape=shape)
    else:
        dynamic = _dyn(192, 960, 64)
        shape = _shape(dynamic)
        x, row = _randn(*shape), _randn(1, FEATURES)
        xs, rows = _to_spyre(x, dynamic), _to_spyre(row)
        x, row = xs.cpu(), rows.cpu()
        _assert_close(xs + rows, x + row, shape=shape)
        _assert_close(rows + xs, row + x, shape=shape)


def test_broadcast_dynamic_plus_bias_vector_eager():
    # 3D coverage: the bias broadcasts across the leading static dimension.
    tail = (16, FEATURES)
    dynamic = _dyn(16, 1000, 8)
    shape = _shape(dynamic, tail=tail)
    x, bias = _randn(*shape), _randn(tail[-1])
    xs, bs = _to_spyre(x, dynamic), _to_spyre(bias)
    x, bias = xs.cpu(), bs.cpu()
    _assert_close(xs + bs, x + bias, shape=shape)
    _assert_close(xs * bs, x * bias, shape=shape)


def test_broadcast_dynamic_column_against_dynamic_matrix_eager():
    dynamic = _dyn(48, 880, 16)
    rows = _rows(dynamic)
    x, col = _randn(rows, FEATURES), _randn(rows, 1)
    xs, cs = _to_spyre(x, dynamic), _to_spyre(col, dynamic)
    x, col = xs.cpu(), cs.cpu()
    _assert_close(xs + cs, x + col, shape=(rows, FEATURES))


def test_mixed_dynamic_and_static_operands_eager():
    dynamic = _dyn(18, 990, 9)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y)  # y is not dynamic.
    x, y = xs.cpu(), ys.cpu()
    _assert_close(xs + ys, x + y, shape=shape)
    _assert_close(ys * xs, y * x, shape=shape)


def test_two_tensors_with_different_specs_eager():
    # Addition and multiplication use the intersection of two different
    # dynamic specifications (granularities 8 and 16).
    dyn_x, dyn_y = _dyn(16, 680, 8), _dyn(32, 656, 16)
    assert _common_range(dyn_x, dyn_y) == (32, 656, 16)
    shape = _shape(dyn_x, dyn_y)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dyn_x), _to_spyre(y, dyn_y)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(xs + ys, x + y, shape=shape)
    _assert_close(xs * ys, x * y, shape=shape)


def test_broadcast_with_different_specs_eager():
    # Both operands have dynamic batch metadata with different granularities.
    # The second operand broadcasts over the middle static dimension.
    dyn_x, dyn_y = _dyn(16, 680, 8), _dyn(32, 656, 16)
    # Both operands must share one runtime batch valid for both specs.
    rows = _rows(dyn_x, dyn_y)
    shape = (rows, 8, 32)
    x = _randn(*shape)
    y = _randn(rows, 1, 32)
    xs, ys = _to_spyre(x, dyn_x), _to_spyre(y, dyn_y)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(xs + ys, x + y, shape=shape)
    _assert_close(xs * ys, x * y, shape=shape)


def test_cat_with_different_specs_eager():
    dyn_x, dyn_y = _dyn(20, 970, 10), _dyn(40, 620, 20)
    shape = _shape(dyn_x, dyn_y)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dyn_x), _to_spyre(y, dyn_y)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(
        torch.cat((xs, ys), dim=0),
        torch.cat((x, y), dim=0),
        operation="exact",
        shape=(2 * shape[0], FEATURES),
    )


def test_three_tensors_with_different_specs_eager():
    # Exercise _common_range() across three specifications. The LCM of
    # granularities 8, 16 and 24 is 48, and the common valid range is [48, 576].
    dyn_x = _dyn(16, 640, 8)
    dyn_y = _dyn(32, 608, 16)
    dyn_z = _dyn(48, 576, 24)
    assert _common_range(dyn_x, dyn_y, dyn_z) == (48, 576, 48)

    shape = _shape(dyn_x, dyn_y, dyn_z)
    x, y, z = _randn(*shape), _randn(*shape), _randn(*shape)
    xs = _to_spyre(x, dyn_x)
    ys = _to_spyre(y, dyn_y)
    zs = _to_spyre(z, dyn_z)
    x, y, z = xs.cpu(), ys.cpu(), zs.cpu()

    actual = xs + ys * zs
    expected = x + y * z
    atol = 2**-6 if DTYPE is torch.bfloat16 else None
    _assert_close(actual, expected, atol=atol, shape=shape)


# ---------------------------------------------------------------------------
# D. Shape manipulation
# ---------------------------------------------------------------------------


def test_reshape_symbolic_eager():
    dynamic = _dyn(48, 912, 24)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    _assert_close(
        xs.reshape(rows, 16, 16),
        x.reshape(rows, 16, 16),
        operation="exact",
        shape=(rows, 16, 16),
    )


def test_view_symbolic_eager():
    dynamic = _dyn(30, 940, 10)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    _assert_close(
        xs.view(rows, 16, 16),
        x.view(rows, 16, 16),
        operation="exact",
        shape=(rows, 16, 16),
    )


def test_transpose_symbolic_eager():
    _run_rows(
        lambda x: x.transpose(0, 1),
        _dyn(48, 912, 48),
        lambda rows: (FEATURES, rows),
        operation="exact",
    )


def test_permute_symbolic_eager():
    # 5D coverage: move the dynamic batch axis from position 0 to the last axis.
    tail = (2, 2, 4, 8)
    dims = (1, 2, 3, 4, 0)
    _run_rows(
        lambda x: x.permute(*dims),
        _dyn(24, 936, 12),
        lambda rows: (*tail, rows),
        tail=tail,
        operation="exact",
    )


def test_unsqueeze_symbolic_eager():
    _run_rows(
        lambda x: x.unsqueeze(0),
        _dyn(64, 256, 64),
        lambda rows: (1, rows, FEATURES),
        operation="exact",
    )


def test_squeeze_symbolic_eager():
    # Dynamic dimension is axis 0; squeeze acts on a separate singleton axis.
    dynamic = _dyn(16, 992, 16)
    rows = _rows(dynamic)
    x = _randn(rows, 1, FEATURES)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    _assert_close(
        xs.squeeze(1), x.squeeze(1), operation="exact", shape=(rows, FEATURES)
    )


def test_flatten_symbolic_eager():
    # Dynamic batch is preserved while all three static dimensions are flattened.
    _run_rows(
        lambda x: x.flatten(1),
        _dyn(16, 920, 8),
        lambda rows: (rows, 4 * 8 * 8),
        tail=(4, 8, 8),
        operation="exact",
    )


@pytest.mark.parametrize(
    ("reshape", "out_shape"),
    (
        pytest.param(
            lambda x: x.reshape(x.shape[0] * 8, 32),
            lambda rows: (rows * 8, 32),
            id="reshape_merge_batch_explicit",
        ),
        pytest.param(
            lambda x: x.reshape(-1, 32),
            lambda rows: (rows * 8, 32),
            id="reshape_merge_batch_inferred",
        ),
        pytest.param(
            lambda x: x.view(-1, 32),
            lambda rows: (rows * 8, 32),
            id="view_merge_batch_inferred",
        ),
        pytest.param(
            lambda x: x.flatten(0, 1),
            lambda rows: (rows * 8, 32),
            id="flatten_batch_and_static_axis",
        ),
        pytest.param(
            lambda x: x.flatten(),
            lambda rows: (rows * 8 * 32,),
            id="flatten_all",
        ),
        pytest.param(
            lambda x: x.reshape(x.shape[0] // 2, 2, 8, 32),
            lambda rows: (rows // 2, 2, 8, 32),
            id="reshape_split_batch",
        ),
    ),
)
def test_reshape_merging_or_splitting_batch_axis_eager(reshape, out_shape):
    # The output size along axis 0 (or its only axis) is the dynamic batch times
    # a static factor, or half of it, rather than the batch itself.
    _run_rows(reshape, _dyn(24, 1000, 8), out_shape, tail=(8, 32), operation="exact")


def test_merged_batch_output_feeds_followup_ops_eager():
    # The product of the dynamic batch and a static axis must remain usable.
    dynamic = _dyn(40, 840, 20)
    rows = _rows(dynamic)
    x = _randn(rows, 4, 8)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    merged, merged_cpu = xs.flatten(0, 1), x.flatten(0, 1)
    assert tuple(merged.shape) == (rows * 4, 8)
    _assert_close(
        torch.relu(merged),
        torch.relu(merged_cpu),
        operation="elementwise",
        shape=(rows * 4, 8),
    )
    _assert_close(
        torch.sum(merged, dim=0),
        torch.sum(merged_cpu, dim=0),
        operation="reduction",
        reduced_from=merged_cpu,
        shape=(8,),
    )
    restored = merged.reshape(rows, 4, 8)
    assert tuple(restored.shape) == (rows, 4, 8)
    _assert_close(restored, x, operation="exact", shape=(rows, 4, 8))


def test_expand_dynamic_column_eager():
    dynamic = _dyn(48, 736, 16)
    rows = _rows(dynamic)
    x = _randn(rows, 1, 1, 1)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    _assert_close(
        xs.expand(rows, 2, 2, FEATURES),
        x.expand(rows, 2, 2, FEATURES),
        operation="exact",
        shape=(rows, 2, 2, FEATURES),
    )
    _assert_close(
        xs.expand(-1, 2, 2, 64),
        x.expand(-1, 2, 2, 64),
        operation="exact",
        shape=(rows, 2, 2, 64),
    )


def test_repeat_static_axis_eager():
    _run_rows(
        lambda x: x.repeat(1, 1, 2, 1),
        _dyn(20, 1010, 10),
        lambda rows: (rows, 2, 4, FEATURES),
        tail=_tail(4),
        operation="exact",
    )


def test_repeat_dynamic_axis_eager():
    _run_rows(
        lambda x: x.repeat(2, 1, 1, 1, 1),
        _dyn(64, 832, 32),
        lambda rows: (2 * rows, *_tail(5)),
        tail=_tail(5),
        operation="exact",
    )


# ---------------------------------------------------------------------------
# E. Concatenation, stacking and chunking
# ---------------------------------------------------------------------------


def test_cat_dynamic_dimension_eager():
    dynamic = _dyn(36, 996, 12)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(
        torch.cat((xs, ys), dim=0),
        torch.cat((x, y), dim=0),
        operation="exact",
        shape=(2 * shape[0], FEATURES),
    )


def test_cat_static_dimension_eager():
    dynamic = _dyn(64, 704, 64)
    shape = _shape(dynamic, tail=(128,))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(
        torch.cat((xs, ys), dim=1),
        torch.cat((x, y), dim=1),
        operation="exact",
        shape=(shape[0], 256),
    )


def test_stack_symbolic_eager():
    dynamic = _dyn(24, 792, 12)
    shape = _shape(dynamic, tail=_tail(4))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(
        torch.stack((xs, ys), dim=0),
        torch.stack((x, y), dim=0),
        operation="exact",
        shape=(2, *shape),
    )


def test_split_symbolic_eager():
    dynamic = _dyn(24, 968, 8)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    piece = x.shape[0] // 4  # Four equal pieces at every runtime size.
    actual, expected = torch.split(xs, piece, dim=0), torch.split(x, piece, dim=0)
    assert len(actual) == len(expected) == 4
    for a, e in zip(actual, expected):
        _assert_close(a, e, operation="exact", shape=(piece, FEATURES))


def test_chunk_symbolic_eager():
    dynamic = _dyn(16, 816, 16)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    actual, expected = torch.chunk(xs, 4, dim=0), torch.chunk(x, 4, dim=0)
    assert len(actual) == len(expected) == 4
    for a, e in zip(actual, expected):
        _assert_close(a, e, operation="exact", shape=(x.shape[0] // 4, FEATURES))


# ---------------------------------------------------------------------------
# F. Indexing, slicing and data movement
# ---------------------------------------------------------------------------


def test_slice_prefix_symbolic_eager():
    dynamic = _dyn(18, 954, 9)
    x = _randn(*_shape(dynamic, tail=_tail(3)))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    half = x.shape[0] // 2
    _assert_close(xs[:half], x[:half], operation="exact", shape=(half, *x.shape[1:]))


def test_slice_range_symbolic_eager():
    dynamic = _dyn(72, 816, 24)
    x = _randn(*_shape(dynamic, tail=_tail(4)))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    start, stop = x.shape[0] // 4, 3 * x.shape[0] // 4
    _assert_close(
        xs[start:stop],
        x[start:stop],
        operation="exact",
        shape=(stop - start, *x.shape[1:]),
    )


def test_slice_negative_index_symbolic_eager():
    dynamic = _dyn(20, 900, 10)
    x = _randn(*_shape(dynamic, tail=_tail(5)))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    rows = x.shape[0]
    quarter, eighth = rows // 4, rows // 8
    _assert_close(
        xs[-quarter:], x[-quarter:], operation="exact", shape=(quarter, *x.shape[1:])
    )
    _assert_close(
        xs[:-eighth],
        x[:-eighth],
        operation="exact",
        shape=(rows - eighth, *x.shape[1:]),
    )
    _assert_close(
        xs[-3 * quarter : -eighth],
        x[-3 * quarter : -eighth],
        operation="exact",
        shape=(3 * quarter - eighth, *x.shape[1:]),
    )
    _assert_close(
        xs[..., -64:],
        x[..., -64:],
        operation="exact",
        shape=(rows, *x.shape[1:-1], 64),
    )


def test_slice_step_noncontiguous_view_eager():
    # Strided slicing yields a non-contiguous view over the dynamic axis.
    dynamic = _dyn(128, 1024, 64)
    x = _randn(*_shape(dynamic, tail=_tail(6)))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    rows = x.shape[0]
    _assert_close(
        xs[::2], x[::2], operation="exact", shape=((rows + 1) // 2, *x.shape[1:])
    )
    _assert_close(
        xs[..., ::2],
        x[..., ::2],
        operation="exact",
        shape=(rows, *x.shape[1:-1], FEATURES // 2),
    )


def test_noncontiguous_transposed_operand_eager():
    dynamic = _dyn(36, 888, 12)
    x = _randn(*_shape(dynamic))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    transposed = xs.t()
    assert not transposed.is_contiguous()
    _assert_close(transposed + 1, x.t() + 1, shape=(FEATURES, x.shape[0]))


def test_noncontiguous_static_axes_transposed_operand_eager():
    # Only the two static axes are swapped, so the dynamic batch stays on axis 0
    # while the feature layout is non-contiguous.
    dynamic = _dyn(36, 888, 12)
    tail = (8, 32)
    x = _randn(*_shape(dynamic, tail=tail))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    transposed = xs.transpose(1, 2)
    assert not transposed.is_contiguous()
    shape = (x.shape[0], 32, 8)
    _assert_close(transposed + 1, x.transpose(1, 2) + 1, shape=shape)
    _assert_close(transposed * transposed, x.transpose(1, 2) ** 2, shape=shape)


@pytest.mark.parametrize(
    ("reduce", "out_shape", "operation"),
    [
        pytest.param(
            lambda t: t.transpose(1, 2).sum(dim=0),
            lambda rows: (32, 8),
            "reduction",
            id="sum_dynamic_axis",
        ),
        pytest.param(
            lambda t: t.transpose(1, 2).sum(dim=1),
            lambda rows: (rows, 8),
            "reduction",
            id="sum_static_axis",
        ),
        pytest.param(
            lambda t: t.transpose(0, 1).sum(dim=1),
            lambda rows: (8, 32),
            "reduction",
            id="sum_swapped_batch_axis",
        ),
        pytest.param(
            lambda t: t.transpose(1, 2).amax(dim=0),
            lambda rows: (32, 8),
            "exact",
            id="amax_dynamic_axis",
        ),
    ],
)
def test_reduce_noncontiguous_dynamic_input_eager(reduce, out_shape, operation):
    # A reduction reading through a transposed (non-contiguous) view of a
    # dynamic tensor, including one that swaps the batch axis away from axis 0.
    _run_rows(reduce, _dyn(48, 912, 24), out_shape, tail=(8, 32), operation=operation)


def test_flip_dynamic_axis_eager():
    # PyTorch has no negative-step slicing; flip is the negative-stride access.
    _run_rows(
        lambda x: torch.flip(x, dims=(0,)),
        _dyn(16, 1008, 8),
        _batch_features,
        operation="exact",
    )


def test_masked_scatter_dynamic_batch_eager():
    # Use a row-wise mask and source; element-wise masked_scatter is unsupported.
    dynamic = _dyn(32, 928, 16)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    mask = torch.rand(rows, 1) > 0.5
    source = _randn(rows, FEATURES)

    xs = _to_spyre(x, dynamic)
    masks = _to_spyre(mask, dynamic)
    sources = _to_spyre(source)
    x, mask, source = xs.cpu(), masks.cpu(), sources.cpu()

    actual = torch.masked_scatter(xs, masks, sources)
    expected = torch.masked_scatter(x, mask, source)
    _assert_close(actual, expected, operation="elementwise", shape=(rows, FEATURES))


def test_index_select_symbolic_eager():
    dynamic = _dyn(32, 928, 16)
    x = _randn(*_shape(dynamic, tail=_tail(4)))
    idx = torch.arange(0, 16, dtype=torch.long)
    xs = _to_spyre(x, dynamic)
    idxs = _to_spyre(idx)
    x, idx = xs.cpu(), idxs.cpu()
    _assert_close(
        torch.index_select(xs, 0, idxs),
        torch.index_select(x, 0, idx),
        operation="exact",
        shape=(16, *x.shape[1:]),
    )
    # A negative dim that resolves to the dynamic axis (-rank).
    _assert_close(
        torch.index_select(xs, -x.dim(), idxs),
        torch.index_select(x, -x.dim(), idx),
        operation="exact",
        shape=(16, *x.shape[1:]),
    )


def test_slice_static_axis_symbolic_eager():
    dynamic = _dyn(27, 999, 9)
    x = _randn(*_shape(dynamic, tail=_tail(3)))
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    _assert_close(
        xs[..., :128],
        x[..., :128],
        operation="exact",
        shape=(x.shape[0], *x.shape[1:-1], 128),
    )


# TODO(#4328): eager gather; when it lands this becomes a positive test.
@expects_raise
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


# TODO(#1002): eager scatter; when it lands this becomes a positive test.
@expects_raise
def test_scatter_dynamic_axis_eager():
    dynamic = _dyn(96, 704, 32)
    rows = _rows(dynamic)
    x = _randn(rows, FEATURES)
    src = _randn(16, FEATURES)
    # Distinct row indices per column keep scatter deterministic.
    idx = torch.argsort(torch.rand(rows, FEATURES), dim=0)[:16]
    xs, srcs = _to_spyre(x, dynamic), _to_spyre(src)
    idxs = _to_spyre(idx)
    with pytest.raises(
        NotImplementedError, match=r"Could not run 'aten::scatter\.src_out'"
    ):
        torch.scatter(xs, 0, idxs, srcs)


def test_clone_symbolic_eager():
    dynamic = _dyn(24, 948, 12)
    shape = _shape(dynamic)
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    cloned = xs.clone()
    _assert_close(cloned, x, operation="exact", shape=shape)
    cloned.add_(1)  # Mutating the clone must not touch the source.
    _assert_close(xs, x, operation="exact", shape=shape)


def test_contiguous_after_transpose_eager():
    # 3D input: transpose static axes, then materialize a contiguous tensor.
    dynamic = _dyn(128, 384, 64)
    tail = (8, 32)
    shape = _shape(dynamic, tail=tail)
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    transposed = xs.transpose(1, 2)
    assert not transposed.is_contiguous()
    assert tuple(transposed.shape) == (shape[0], tail[1], tail[0])
    result = transposed.contiguous()
    assert result.is_contiguous()
    _assert_close(
        result,
        x.transpose(1, 2).contiguous(),
        operation="exact",
        shape=(shape[0], tail[1], tail[0]),
    )


def test_dtype_cast_symbolic_eager():
    dynamic = _dyn(48, 1008, 16)
    shape = _shape(dynamic)
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    target = torch.float32 if DTYPE is not torch.float32 else torch.bfloat16
    actual = xs.to(target)
    assert actual.dtype == target
    _assert_close(
        actual,
        x.to(target),
        operation="exact" if target == torch.float32 else "elementwise",
        atol=1e-2 if target != torch.float32 else 0.0,
        rtol=2e-2 if target != torch.float32 else 0.0,
        shape=shape,
    )


# ---------------------------------------------------------------------------
# G. Reductions
# ---------------------------------------------------------------------------


def test_sum_dynamic_axis_eager():
    # 4D coverage: reduction removes the dynamic batch axis and preserves
    # the three static dimensions.
    _run_rows(
        lambda x: torch.sum(x, dim=0),
        _dyn(16, 936, 8),
        lambda rows: (8, 8, 4),
        tail=(8, 8, 4),
        operation="reduction",
    )


def test_sum_static_axis_eager():
    _run_rows(
        lambda x: torch.sum(x, dim=1),
        _dyn(32, 752, 16),
        lambda rows: (rows,),
        operation="reduction",
    )


def test_sum_keepdim_dynamic_axis_eager():
    _run_rows(
        lambda x: torch.sum(x, dim=0, keepdim=True),
        _dyn(30, 1020, 10),
        lambda rows: (1, FEATURES),
        operation="reduction",
    )


@pytest.mark.parametrize(
    ("dim", "keepdim", "dynamic", "out_shape"),
    [
        (0, False, _dyn(32, 928, 32), lambda rows: (FEATURES,)),
        (-1, False, _dyn(20, 860, 10), lambda rows: (rows,)),
        (-1, True, _dyn(192, 832, 64), lambda rows: (rows, 1)),
    ],
    ids=("dynamic_axis", "last_dim", "last_dim_keepdim"),
)
def test_mean_dynamic_eager(dim, keepdim, dynamic, out_shape):
    _run_rows(
        lambda x: torch.mean(x, dim=dim, keepdim=keepdim),
        dynamic,
        out_shape,
        operation="mean",
    )


def test_max_dynamic_axis_eager():
    _run_rows(
        lambda x: torch.max(x, dim=0).values,
        _dyn(24, 804, 12),
        lambda rows: (FEATURES,),
        operation="exact",
    )


def test_amax_dynamic_axis_eager():
    # amax reduces over the dynamic batch axis and returns the static feature
    # dimensions. Keep this separate from max(dim), which returns indices too.
    _run_rows(
        lambda x: torch.amax(x, dim=0),
        _dyn(24, 816, 12),
        lambda rows: (FEATURES,),
        operation="exact",
    )


def test_max_last_dim_eager():
    _run_rows(
        lambda x: torch.max(x, dim=-1).values,
        _dyn(16, 976, 8),
        lambda rows: (rows,),
        operation="exact",
    )


def test_min_dynamic_axis_eager():
    _run_rows(
        lambda x: torch.min(x, dim=0).values,
        _dyn(48, 848, 16),
        lambda rows: (FEATURES,),
        operation="exact",
    )


def test_min_last_dim_eager():
    _run_rows(
        lambda x: torch.min(x, dim=-1).values,
        _dyn(18, 963, 9),
        lambda rows: (rows,),
        operation="exact",
    )


@pytest.mark.parametrize(
    ("dim", "keepdim", "dynamic", "rank", "out_shape"),
    [
        (0, False, _dyn(48, 840, 24), 4, lambda rows: _tail(4)),
        (-1, False, _dyn(30, 910, 10), 5, lambda rows: (rows, *_tail(5)[:-1])),
        (-1, True, _dyn(48, 816, 48), 6, lambda rows: (rows, *_tail(6)[:-1], 1)),
    ],
    ids=("dynamic_axis", "last_dim", "last_dim_keepdim"),
)
def test_argmax_dynamic_eager(request, dim, keepdim, dynamic, rank, out_shape):
    if dim == -1 and DTYPE in (torch.float16, torch.bfloat16):
        strict_xfail(
            request,
            raises=NumericalMismatch,
            reason="Known higher-rank multi-stick argmax reduction mismatch: #7323",
        )
    if dim == 0 and DTYPE == torch.bfloat16:
        # Ranks above 256 are not exact in bf16 and would tie, so the argmax
        # winner would be undefined. Keep the reduced batch axis within 256 rows.
        dynamic = _dyn(48, 240, 24)
    shape = _shape(dynamic, tail=_tail(rank))
    x = _unique_along(shape, dim=dim)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    _assert_close(
        torch.argmax(xs, dim=dim, keepdim=keepdim),
        torch.argmax(x, dim=dim, keepdim=keepdim),
        operation="exact",
        shape=out_shape(shape[0]),
    )


def test_softmax_symbolic_eager(request):
    _xfail_known_softmax_mismatch(request)
    # 3D coverage: softmax operates on the last static dimension.
    _run_rows(
        lambda x: torch.softmax(x, dim=-1),
        _dyn(24, 900, 12),
        lambda rows: (rows, 16, FEATURES),
        tail=(16, FEATURES),
        operation="softmax",
    )


@pytest.mark.parametrize("dim", (0, 1), ids=("dynamic_axis", "middle_static_axis"))
def test_softmax_non_last_dim_higher_rank_eager(request, dim):
    _xfail_known_softmax_mismatch(request)
    # 3D input: softmax over the dynamic batch axis and over a static axis that
    # is not the last one. The last-axis case is covered by the test above.
    _run_rows(
        lambda x: torch.softmax(x, dim=dim),
        _dyn(32, 992, 32),
        lambda rows: (rows, 8, 64),
        tail=(8, 64),
        operation="softmax",
    )


@pytest.mark.parametrize(
    ("reduce", "out_shape", "operation"),
    (
        pytest.param(lambda x: torch.sum(x, dim=0), (4, 8, 16), "reduction", id="sum"),
        pytest.param(
            lambda x: torch.sum(x, dim=0, keepdim=True),
            (1, 4, 8, 16),
            "reduction",
            id="sum_keepdim",
        ),
        pytest.param(lambda x: torch.mean(x, dim=0), (4, 8, 16), "mean", id="mean"),
        pytest.param(lambda x: torch.amax(x, dim=0), (4, 8, 16), "exact", id="amax"),
        pytest.param(lambda x: torch.amin(x, dim=0), (4, 8, 16), "exact", id="amin"),
        pytest.param(
            lambda x: torch.max(x, dim=0).values, (4, 8, 16), "exact", id="max_values"
        ),
        pytest.param(
            lambda x: torch.min(x, dim=0).values, (4, 8, 16), "exact", id="min_values"
        ),
        pytest.param(
            lambda x: torch.sum(x, dim=-4), (4, 8, 16), "reduction", id="sum_neg_dim"
        ),
        pytest.param(
            lambda x: torch.amax(x, dim=-4), (4, 8, 16), "exact", id="amax_neg_dim"
        ),
        pytest.param(
            lambda x: torch.sum(x, dim=(-4, -2)),
            (4, 16),
            "reduction",
            id="sum_neg_dims_tuple",
        ),
        pytest.param(
            lambda x: torch.sum(x, dim=(0, 2)),
            (4, 16),
            "reduction",
            id="sum_dynamic_and_static_axes",
        ),
        pytest.param(
            lambda x: torch.mean(x, dim=(0, 1)),
            (8, 16),
            "mean",
            id="mean_dynamic_and_static_axes",
        ),
        # Full reductions: every axis, including the dynamic one, is reduced to a
        # 0-d tensor.
        pytest.param(lambda x: x.sum(), (), "reduction", id="sum_all"),
        pytest.param(lambda x: x.mean(), (), "mean", id="mean_all"),
        pytest.param(lambda x: x.max(), (), "exact", id="max_all"),
        pytest.param(
            lambda x: torch.sum(x, dim=(0, 1, 2, 3)),
            (),
            "reduction",
            id="sum_all_dims_tuple",
        ),
    ),
)
def test_reduce_dynamic_axis_higher_rank_eager(reduce, out_shape, operation):
    # 4D input: every reduction includes the dynamic batch axis (axis 0), so the
    # output shape does not depend on the runtime batch.
    _run_rows(
        reduce,
        _dyn(48, 1008, 24),
        lambda rows: out_shape,
        tail=(4, 8, 16),
        operation=operation,
    )


# ---------------------------------------------------------------------------
# H. Matrix operations
# ---------------------------------------------------------------------------


def test_matmul_symbolic_eager(request):
    _xfail_known_matmul_mismatch(request)
    dynamic = _dyn(128, 1024, 128)
    x = _randn(*_shape(dynamic, tail=(16, FEATURES)))  # [batch, seq, hidden]
    y = _randn(FEATURES, 512)
    xs = _to_spyre(x, dynamic)
    ys = _to_spyre(y)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(
        torch.matmul(xs, ys),
        torch.matmul(x, y),
        operation="matmul",
        shape=(x.shape[0], 16, 512),
    )


def test_bmm_symbolic_batch_eager(request):
    _xfail_known_matmul_mismatch(request)
    dynamic = _dyn(36, 180, 36)
    rows = _rows(dynamic)
    x, y = _randn(rows, 128, 64), _randn(rows, 64, 32)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(
        torch.bmm(xs, ys),
        torch.bmm(x, y),
        operation="matmul",
        shape=(rows, 128, 32),
    )


def test_addmm_symbolic_eager(request):
    _xfail_known_matmul_mismatch(request)
    dynamic = _dyn(16, 944, 16)
    rows = _rows(dynamic)
    x, y, bias = _randn(rows, FEATURES), _randn(FEATURES, 512), _randn(rows, 512)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y)
    bs = _to_spyre(bias, dynamic)
    x, y, bias = xs.cpu(), ys.cpu(), bs.cpu()
    _assert_close(
        torch.addmm(bs, xs, ys),
        torch.addmm(bias, x, y),
        operation="matmul",
        shape=(rows, 512),
    )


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


def test_add_inplace_symbolic_eager():
    dynamic = _dyn(18, 1017, 9)
    shape = _shape(dynamic, tail=_tail(4))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    expected = x.clone().add_(y)
    result = xs.add_(ys)
    assert result is xs
    assert tuple(xs.shape) == shape  # Shape metadata survives the in-place op.
    _assert_close(xs, expected, operation="elementwise")
    _assert_close(ys, y, operation="exact")  # The other operand is unchanged.
    _assert_close(torch.relu(xs), torch.relu(expected), shape=shape)


def test_mul_inplace_symbolic_eager():
    dynamic = _dyn(72, 1008, 24)
    shape = _shape(dynamic, tail=_tail(5))
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    expected = x.clone().mul_(2)
    result = xs.mul_(2)
    assert result is xs
    assert tuple(xs.shape) == shape
    _assert_close(xs, expected, operation="elementwise")
    _assert_close(
        torch.sum(xs, dim=0),
        torch.sum(expected, dim=0),
        operation="reduction",
        reduced_from=expected,
        shape=shape[1:],
    )


def test_copy_inplace_symbolic_eager():
    dyn_x, dyn_y = _dyn(24, 852, 12), _dyn(48, 648, 24)
    shape = _shape(dyn_x, dyn_y, tail=_tail(6))
    x, y = _randn(*shape), _randn(*shape)
    xs = _to_spyre(x, dyn_x)
    ys = _to_spyre(y, dyn_y)
    x, y = xs.cpu(), ys.cpu()
    result = xs.copy_(ys)
    assert result is xs
    assert tuple(xs.shape) == shape
    _assert_close(xs, y, operation="exact", shape=shape)
    _assert_close(ys, y, operation="exact", shape=shape)


def test_add_inplace_with_different_specs_eager():
    # In-place arithmetic must accept a source tensor whose dynamic metadata
    # has a different granularity from the mutation target's metadata.
    dyn_x, dyn_y = _dyn(16, 680, 8), _dyn(32, 656, 16)
    shape = _shape(dyn_x, dyn_y, tail=_tail(3))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dyn_x), _to_spyre(y, dyn_y)
    x, y = xs.cpu(), ys.cpu()
    expected = x.clone().add_(y)

    result = xs.add_(ys)
    assert result is xs
    assert tuple(xs.shape) == shape
    _assert_close(xs, expected, operation="elementwise")
    _assert_close(ys, y, operation="exact")


# TODO(#7465): whole-tensor eager index_copy_ is unsupported; test the current
# behavior until support is added. A static-size slice is covered separately.
@expects_raise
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


def test_sequence_transpose_reshape_relu_symbolic_eager():
    # Dynamic batch remains on axis 0 while the two static axes are transposed.
    dynamic = _dyn(36, 972, 12)
    rows = _rows(dynamic)
    tail = (8, 32)
    x = _randn(rows, *tail)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    actual = xs.transpose(1, 2).contiguous().reshape(rows, 256)
    expected = x.transpose(1, 2).contiguous().reshape(rows, 256)
    assert tuple(actual.shape) == (rows, 256)
    _assert_close(
        torch.relu(actual),
        torch.relu(expected),
        operation="exact",
        shape=(rows, 256),
    )


def test_sequence_slice_cat_add_symbolic_eager():
    # Slice and reassemble both the dynamic batch axis and a static axis.
    dynamic = _dyn(64, 512, 64)
    rows = _rows(dynamic)
    tail = (8, 32)
    x = _randn(rows, *tail)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    half = rows // 2

    batch_reassembled = torch.cat((xs[:half], xs[half:]), dim=0)
    assert tuple(batch_reassembled.shape) == (rows, *tail)
    actual = torch.cat(
        (batch_reassembled[:, :4, :], batch_reassembled[:, 4:, :]), dim=1
    )
    expected_batch = torch.cat((x[:half], x[half:]), dim=0)
    expected = torch.cat((expected_batch[:, :4, :], expected_batch[:, 4:, :]), dim=1)
    _assert_close(actual, expected, operation="exact", shape=(rows, *tail))


def test_sequence_unsqueeze_squeeze_symbolic_eager():
    # Temporarily insert a leading axis, moving the dynamic batch axis to 1,
    # then remove the inserted axis and verify the original shape/data return.
    dynamic = _dyn(24, 936, 12)
    shape = _shape(dynamic, tail=(8, 32))
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    unsqueezed = xs.unsqueeze(0)
    assert tuple(unsqueezed.shape) == (1, *shape)
    actual = unsqueezed.squeeze(0)
    expected = x.unsqueeze(0).squeeze(0)
    _assert_close(actual, expected, operation="exact", shape=shape)


def test_sequence_view_based_mutation_symbolic_eager():
    # Mutate a view and verify that the mutation is visible through its base.
    # The view keeps a 64-wide last dimension: Spyre needs the innermost (stick)
    # index to be a bare variable or Mod(var, 64) plus a constant, so a narrower
    # split such as (rows, 16, 16) is rejected by the backend.
    dynamic = _dyn(16, 920, 8)
    rows = _rows(dynamic)
    view_shape = (rows, FEATURES // 64, 64)
    x = _randn(rows, FEATURES)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    expected = x.clone()
    expected_view = expected.view(*view_shape)
    expected_view[:, :2, :].add_(1)
    view = xs.view(*view_shape)
    mutated_view = view[:, :2, :]
    mutated_view.add_(1)

    _assert_close(xs, expected, operation="elementwise", shape=(rows, FEATURES))
    _assert_close(view, expected_view, operation="elementwise", shape=view_shape)


def test_sequence_op_output_view_mutation_symbolic_eager():
    # The tensor being mutated is the output of an operation, not a transferred
    # tensor, so its dynamic metadata comes from the op that produced it.
    dynamic = _dyn(16, 920, 8)
    rows = _rows(dynamic)
    view_shape = (rows, FEATURES // 64, 64)
    x = _randn(rows, FEATURES)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    expected = torch.relu(x)
    expected_view = expected.view(*view_shape)
    expected_view[:, :2, :].add_(1)

    produced = torch.relu(xs)
    view = produced.view(*view_shape)
    view[:, :2, :].add_(1)

    _assert_close(produced, expected, operation="elementwise", shape=(rows, FEATURES))
    _assert_close(view, expected_view, operation="elementwise", shape=view_shape)
    # The mutated output keeps working as a dynamic tensor.
    _assert_close(
        produced.sum(dim=0),
        expected.sum(dim=0),
        operation="reduction",
        reduced_from=torch.relu(x),
        shape=(FEATURES,),
    )


def test_sequence_matmul_softmax_symbolic_eager(request):
    _xfail_known_matmul_mismatch(request)
    dynamic = _dyn(32, 1024, 16)
    shape = _shape(dynamic)
    x, weight = _randn(*shape), _randn(FEATURES, FEATURES) / FEATURES**0.5
    xs, ws = _to_spyre(x, dynamic), _to_spyre(weight)
    x, weight = xs.cpu(), ws.cpu()
    logits = torch.matmul(xs, ws)
    _assert_close(logits, torch.matmul(x, weight), operation="matmul", shape=shape)
    actual = torch.softmax(logits, dim=-1)
    expected = torch.softmax(logits.cpu(), dim=-1)
    _assert_close(actual, expected, operation="softmax", rtol=3.2e-2, shape=shape)


def test_sequence_index_select_add_inplace_symbolic_eager():
    dynamic = _dyn(24, 944, 8)
    x = _randn(*_shape(dynamic))
    idx = torch.arange(16, dtype=torch.long)
    xs, idxs = _to_spyre(x, dynamic), _to_spyre(idx)
    x, idx = xs.cpu(), idxs.cpu()
    actual = torch.index_select(xs, 0, idxs)
    actual.add_(1)
    expected = torch.index_select(x, 0, idx).add_(1)
    _assert_close(actual, expected, operation="elementwise", shape=(16, FEATURES))


def test_sequence_cat_matmul_reshape_symbolic_eager(request):
    _xfail_known_matmul_mismatch(request)
    dynamic = _dyn(16, 784, 16)
    rows = _rows(dynamic)
    x = _randn(rows, 128)
    weight = _randn(256, 64)
    xs = _to_spyre(x, dynamic)
    ws = _to_spyre(weight)
    x, weight = xs.cpu(), ws.cpu()
    joined = torch.cat((xs, xs), dim=1)
    actual = torch.matmul(joined, ws).reshape(rows, 8, 8)
    joined_cpu = torch.cat((x, x), dim=1)
    expected = torch.matmul(joined_cpu, weight).reshape(rows, 8, 8)
    _assert_close(actual, expected, operation="matmul", shape=(rows, 8, 8))


def test_sequence_slice_index_copy_sum_symbolic_eager():
    dynamic = _dyn(18, 927, 9)
    x = _randn(*_shape(dynamic))
    src = _randn(4, FEATURES)
    idx = torch.tensor([0, 3, 7, 11], dtype=torch.long)
    xs = _to_spyre(x, dynamic)
    srcs, idxs = _to_spyre(src), _to_spyre(idx)
    x, src, idx = xs.cpu(), srcs.cpu(), idxs.cpu()
    expected = x.clone()
    expected[:16].index_copy_(0, idx, src)
    expected = expected.sum(dim=0)
    # A static-size slice; index_copy_ on the whole dynamic tensor is rejected.
    view = xs[:16]
    view.index_copy_(0, idxs, srcs)
    _assert_close(
        xs.sum(dim=0),
        expected,
        operation="reduction",
        reduced_from=x,
        shape=(FEATURES,),
    )


# ---------------------------------------------------------------------------
# K. Additional symbolic-dimension coverage
# ---------------------------------------------------------------------------


def test_batch_dynamic_elementwise_with_static_feature_size_eager():
    # Axis 0 is the only dynamic dimension. Axis 1 is static (384).
    dynamic = _dyn(96, 960, 32)
    shape = _shape(dynamic, tail=(384,))
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(xs + ys, x + y, operation="elementwise", shape=shape)


def test_batch_dynamic_with_static_sequence_dimension_eager():
    # The sequence/feature dimension is fixed; only batch axis 0 is dynamic.
    dynamic = _dyn(20, 870, 10)
    shape = _shape(dynamic, tail=(128,))
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    _assert_close(torch.relu(xs), torch.relu(x), operation="elementwise", shape=shape)


@no_size_sweep
def test_single_row_static_input_eager():
    # A 1-row tensor cannot be dynamic (min >= 8), so it is transferred static.
    x = _randn(1, FEATURES)
    xs = _to_spyre(x)
    x = xs.cpu()
    _assert_close(xs, x, operation="exact", shape=(1, FEATURES))
    _assert_close(torch.relu(xs), torch.relu(x), shape=(1, FEATURES))
    _assert_close(
        torch.sum(xs, dim=0),
        torch.sum(x, dim=0),
        operation="reduction",
        reduced_from=x,
        shape=(FEATURES,),
    )


@no_size_sweep
def test_single_row_static_input_softmax_eager(request):
    _xfail_known_softmax_mismatch(request)
    x = _randn(1, FEATURES)
    xs = _to_spyre(x)
    x = xs.cpu()
    _assert_close(
        torch.softmax(xs, dim=-1),
        torch.softmax(x, dim=-1),
        operation="softmax",
        shape=(1, FEATURES),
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
    x, y = xs.cpu(), ys.cpu()
    actual = torch.relu(xs).add(ys).mul(0.5)
    expected = torch.relu(x).add(y).mul(0.5)
    _assert_close(actual, expected, operation="elementwise", shape=shape)


@no_size_sweep
def test_repeated_ops_across_batch_sizes_eager():
    # Reuse the same ops back-to-back with growing and shrinking batch sizes in
    # one test to expose stale shape or buffer state between invocations.
    dynamic = _dyn(144, 864, 48)
    points = _size_points(dynamic)
    order = ("low", "max", "min", "low", "high", "min", "high", "max")
    for case in order:
        rows = points[case]
        x = _randn(rows, FEATURES)
        xs = _to_spyre(x, dynamic)
        x = xs.cpu()
        _assert_close(
            torch.relu(xs),
            torch.relu(x),
            operation="elementwise",
            shape=(rows, FEATURES),
        )
        _assert_close(
            torch.sum(xs, dim=0),
            torch.sum(x, dim=0),
            operation="reduction",
            reduced_from=x,
            shape=(FEATURES,),
        )


@no_size_sweep
def test_shape_changing_ops_across_batch_sizes_eager():
    # Output shapes of these ops depend on the runtime batch (cat, reshape that
    # merges or splits the batch axis) or drop it (reductions over axis 0).
    # Revisit sizes in growing and shrinking order, with fresh allocations each
    # time, to expose a shape-dependent plan or buffer cached from a prior size.
    dynamic = _dyn(64, 960, 32)
    points = _size_points(dynamic)
    tail = (8, 32)
    order = ("max", "min", "high", "low", "min", "max", "low", "high", "high")
    for case in order:
        rows = points[case]
        x, y = _randn(rows, *tail), _randn(rows, *tail)
        xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
        x, y = xs.cpu(), ys.cpu()

        cat0 = torch.cat((xs, ys), dim=0)
        assert tuple(cat0.shape) == (2 * rows, *tail), f"stale cat dim0 at {case}"
        _assert_close(
            cat0,
            torch.cat((x, y), dim=0),
            operation="exact",
            shape=(2 * rows, *tail),
        )

        cat1 = torch.cat((xs, ys), dim=1)
        assert tuple(cat1.shape) == (rows, 2 * tail[0], tail[1]), (
            f"stale cat dim1 at {case}"
        )
        _assert_close(
            cat1,
            torch.cat((x, y), dim=1),
            operation="exact",
            shape=(rows, 2 * tail[0], tail[1]),
        )

        merged = xs.reshape(rows * tail[0], tail[1])
        assert tuple(merged.shape) == (rows * tail[0], tail[1]), (
            f"stale merged reshape at {case}"
        )
        _assert_close(
            merged,
            x.reshape(rows * tail[0], tail[1]),
            operation="exact",
            shape=(rows * tail[0], tail[1]),
        )

        for name, op, out_shape, operation in (
            ("sum", lambda t: torch.sum(t, dim=0), tail, "reduction"),
            ("amax", lambda t: torch.amax(t, dim=0), tail, "exact"),
            ("mean", lambda t: torch.mean(t, dim=(0, 1)), (tail[1],), "mean"),
        ):
            actual, expected = op(xs), op(x)
            assert tuple(actual.shape) == out_shape, (
                f"stale {name} reduction shape at {case}"
            )
            _assert_close(
                actual, expected, operation=operation, reduced_from=x, shape=out_shape
            )


@no_size_sweep
def test_matmul_across_batch_sizes_eager(request):
    _xfail_known_matmul_mismatch(request)
    # One static weight is reused while the dynamic batch grows and shrinks.
    dynamic = _dyn(48, 1008, 16)
    points = _size_points(dynamic)
    weight = _randn(FEATURES, 64)
    weights = _to_spyre(weight)
    weight = weights.cpu()
    order = ("low", "max", "min", "high", "min", "max", "low")
    for case in order:
        rows = points[case]
        x = _randn(rows, FEATURES)
        xs = _to_spyre(x, dynamic)
        x = xs.cpu()
        actual = torch.matmul(xs, weights)
        assert tuple(actual.shape) == (rows, 64), f"stale matmul shape at {case}"
        _assert_close(
            actual, torch.matmul(x, weight), operation="matmul", shape=(rows, 64)
        )


# ---------------------------------------------------------------------------
# M. Transfer round trips
# ---------------------------------------------------------------------------


def test_round_trip_dynamic_eager():
    dynamic = _dyn(24, 924, 12)
    shape = _shape(dynamic)
    x = _randn(*shape, dtype=DTYPE)
    xs = _to_spyre(x, dynamic)
    assert tuple(xs.shape) == shape
    # FP16 is stored on Spyre device in DL16 format with 9 mantissa bits (1 bit
    # fewer than IEEE FP16's 10 bits). A host<->device round trip therefore
    # rounds away the least-significant mantissa bit (~1 ulp, rtol <= 2e-3).
    rtol, atol = (2e-3, 1e-5) if DTYPE == torch.float16 else (0.0, 0.0)
    _assert_values_close(xs, x, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# M2. Metadata propagation (factories, out=, size queries, deepcopy)
# ---------------------------------------------------------------------------


def _dynamic_pair(dynamic, tail=None):
    """Return (shape, x, xs) for a rank-4 dynamic input at the running size."""
    shape = _shape(dynamic, tail=_tail(3) if tail is None else tail)
    x = _randn(*shape)
    xs = _to_spyre(x, dynamic)
    x = xs.cpu()
    return shape, x, xs


@pytest.mark.parametrize(
    ("factory", "fill"),
    [
        pytest.param(torch.zeros_like, 0.0, id="zeros_like"),
        pytest.param(torch.ones_like, 1.0, id="ones_like"),
        pytest.param(lambda t: torch.full_like(t, 2.5), 2.5, id="full_like"),
        pytest.param(lambda t: torch.empty_like(t).fill_(1.0), 1.0, id="empty_like"),
    ],
)
def test_like_factories_keep_dynamic_shape_eager(factory, fill):
    dynamic = _dyn(32, 480, 32)
    shape, x, xs = _dynamic_pair(dynamic)
    like = factory(xs)
    assert tuple(like.shape) == shape
    assert like.dtype == xs.dtype
    assert like.device == xs.device
    _assert_close(like, torch.full_like(x, fill), operation="exact", shape=shape)
    # The result must still behave as a dynamic tensor in later operations.
    _assert_close(like + xs, torch.full_like(x, fill) + x, shape=shape)


@pytest.mark.parametrize(
    ("make", "expected_value"),
    [
        pytest.param(lambda t, shape: t.new_zeros(shape), 0.0, id="new_zeros"),
        pytest.param(lambda t, shape: t.new_ones(shape), 1.0, id="new_ones"),
        pytest.param(lambda t, shape: t.new_full(shape, 3.0), 3.0, id="new_full"),
        pytest.param(
            lambda t, shape: t.new_empty(shape).fill_(1.0), 1.0, id="new_empty"
        ),
    ],
)
def test_new_factories_from_dynamic_tensor_eager(make, expected_value):
    dynamic = _dyn(32, 480, 32)
    shape, x, xs = _dynamic_pair(dynamic)
    # A tensor built from a dynamic one with its runtime shape, and with an
    # unrelated static shape.
    for new_shape in (shape, (4, 8)):
        created = make(xs, new_shape)
        assert tuple(created.shape) == new_shape
        assert created.dtype == xs.dtype
        assert created.device == xs.device
        _assert_close(
            created,
            torch.full(new_shape, expected_value, dtype=x.dtype),
            operation="exact",
            shape=new_shape,
        )


@pytest.mark.parametrize(
    ("op", "arity"),
    [
        pytest.param(torch.add, 2, id="add"),
        pytest.param(torch.mul, 2, id="mul"),
        pytest.param(torch.neg, 1, id="neg"),
    ],
)
def test_out_variant_with_dynamic_tensors_eager(op, arity):
    dynamic = _dyn(32, 480, 32)
    shape = _shape(dynamic, tail=_tail(3))
    inputs = [_randn(*shape) for _ in range(arity)]
    spyre_inputs = [_to_spyre(t, dynamic) for t in inputs]
    inputs = [t.cpu() for t in spyre_inputs]
    out = _to_spyre(torch.zeros(*shape, dtype=inputs[0].dtype), dynamic)
    result = op(*spyre_inputs, out=out)
    assert result is out
    assert tuple(out.shape) == shape
    _assert_close(out, op(*inputs), operation="elementwise", shape=shape)
    # The out tensor stays a usable dynamic tensor.
    _assert_close(out + 1, op(*inputs) + 1, shape=shape)


def test_size_queries_on_dynamic_tensor_eager():
    dynamic = _dyn(32, 480, 32)
    shape, x, xs = _dynamic_pair(dynamic, tail=_tail(4))
    rows = shape[0]
    assert xs.numel() == x.numel() == prod(shape)
    assert xs.dim() == x.dim() == len(shape)
    assert xs.size(0) == rows
    assert tuple(xs.size()) == shape
    assert xs.stride() == x.stride()
    assert xs.is_contiguous()
    # Results of shape-changing ops report their own sizes and strides.
    assert xs.transpose(0, 1).stride() == x.transpose(0, 1).stride()
    assert not xs.transpose(0, 1).is_contiguous()
    half = xs[: rows // 2]
    assert half.numel() == x[: rows // 2].numel()
    assert half.stride() == x[: rows // 2].stride()
    strided = xs[::2]
    assert strided.numel() == x[::2].numel()
    assert strided.stride() == x[::2].stride()
    reduced = xs.sum(dim=0)
    assert reduced.numel() == x.sum(dim=0).numel()
    assert reduced.stride() == x.sum(dim=0).stride()


@no_size_sweep
def test_small_and_large_dynamic_tensors_coexist_eager():
    """Verify that live tensors at different runtime sizes remain independent."""
    dynamic = _dyn(32, 480, 32)
    points = _size_points(dynamic)
    tail = _tail(3)
    small, large = points["min"], points["max"]
    x_small, x_large = _randn(small, *tail), _randn(large, *tail)
    xs_small, xs_large = _to_spyre(x_small, dynamic), _to_spyre(x_large, dynamic)
    x_small, x_large = xs_small.cpu(), xs_large.cpu()

    for round_number in range(3):
        _assert_close(
            torch.relu(xs_small) + xs_small,
            torch.relu(x_small) + x_small,
            shape=(small, *tail),
        )
        _assert_close(xs_large * 0.5, x_large * 0.5, shape=(large, *tail))
        _assert_close(
            torch.sum(xs_small, dim=0),
            torch.sum(x_small, dim=0),
            operation="reduction",
            reduced_from=x_small,
            shape=tail,
        )
        _assert_close(
            torch.sum(xs_large, dim=0),
            torch.sum(x_large, dim=0),
            operation="reduction",
            reduced_from=x_large,
            shape=tail,
        )
        # Mutating one live tensor must not disturb the other.
        xs_large.add_(0.25)
        x_large = x_large + 0.25
        _assert_close(xs_small, x_small, operation="exact", shape=(small, *tail))
        _assert_close(xs_large, x_large, operation="elementwise", shape=(large, *tail))
        assert tuple(xs_small.shape) == (small, *tail), round_number
        assert tuple(xs_large.shape) == (large, *tail), round_number


@expects_raise
@no_size_sweep
@pytest.mark.parametrize(
    "source_dynamic", (None, _dyn(32, 480, 32)), ids=("static_source", "dynamic_source")
)
def test_device_rejects_reannotating_device_tensor_eager(source_dynamic):
    # dynamic= is only valid for the initial CPU -> device transfer. Bypasses
    # _to_spyre so the device, not the test helper, is what rejects.
    xs = _to_spyre(_randn(64, FEATURES), source_dynamic)
    with pytest.raises(
        ValueError, match=r'dynamic= is only supported for CPU -> "spyre" transfers'
    ):
        xs.to(DEVICE, dynamic=_dyn(32, 480, 32))
    assert tuple(xs.shape) == (64, FEATURES)  # The rejected call changed nothing.


# ---------------------------------------------------------------------------
# N. Dynamic-shape contract (invalid specifications must be rejected)
# ---------------------------------------------------------------------------

# Specs that declare more than one dynamic dimension (shape, dynamic, error type,
# message regex).
INVALID_SPEC_CASES = [
    pytest.param(
        (128, 256),
        {0: _axis_spec(64, 512, 16), 1: _axis_spec(16, 512, 16)},
        ValueError,
        r"dynamic= currently supports exactly one dim",
        id="dynamic-axes-0-and-1",
    ),
]

# Specs the device rejects with a ValueError (shape, dynamic, message regex).
REJECTED_SPEC_CASES = [
    pytest.param(
        (64, 256),
        _dyn(4, 128, 4),
        r"min=4 is below the minimum supported reservation floor \(8\)",
        id="min-below-8",
    ),
    pytest.param(
        (128, 256),
        _dyn(256, 128, 16),
        r"min=256 exceeds max=128",
        id="max-below-min",
    ),
    pytest.param(
        (128, 256),
        _dyn(24, 256, 16),
        r"min=24 is not a multiple of granularity=16",
        id="min-not-multiple-of-granularity",
    ),
    pytest.param(
        (128, 256),
        _dyn(16, 250, 16),
        r"max=250 is not a multiple of granularity=16",
        id="max-not-multiple-of-granularity",
    ),
    pytest.param(
        (32, 256),
        _dyn(64, 512, 16),
        r"current size 32 at dim 0 is not within \[min=64, max=512\]",
        id="runtime-below-min",
    ),
    pytest.param(
        (1024, 256),
        _dyn(64, 512, 16),
        r"current size 1024 at dim 0 is not within \[min=64, max=512\]",
        id="runtime-above-max",
    ),
    pytest.param(
        (100, 256),
        _dyn(64, 512, 16),
        r"current size 100 at dim 0 is not a multiple of granularity=16",
        id="runtime-not-multiple-of-granularity",
    ),
    pytest.param(
        (1, 256),
        _dyn(8, 256, 8),
        r"current size 1 at dim 0 is not within \[min=8, max=256\]",
        id="single-row-runtime",
    ),
    pytest.param(
        (128, 256),
        {},
        r"dynamic= currently supports exactly one dim",
        id="empty-dynamic-dict",
    ),
    pytest.param(
        (128, 256),
        {0: {"min": 16, "max": 128, "granularity": 0}},
        r"granularity=0 must be a positive int",
        id="granularity-zero",
    ),
    pytest.param(
        (128, 256),
        {0: {"min": 16, "max": 128, "granularity": -16}},
        r"granularity=-16 must be a positive int",
        id="granularity-negative",
    ),
    pytest.param(
        (128, 256),
        {0: {"max": 128, "granularity": 16}},
        r"requires a 'min' entry",
        id="missing-min",
    ),
    pytest.param(
        (128, 256),
        {0: {"min": 16, "granularity": 16}},
        r"requires a 'max' entry",
        id="missing-max",
    ),
    # 'max' is checked first, so a spec missing both reports 'max'.
    pytest.param(
        (128, 256),
        {0: {"granularity": 16}},
        r"requires a 'max' entry",
        id="missing-min-and-max",
    ),
    # 512 buckets (max / granularity), twice the device's cap of 256.
    pytest.param(
        (128, 256),
        _dyn(16, 8192, 16),
        r"max=8192 / granularity=16 = 512 buckets, exceeding the cap of 256",
        id="max-512-times-granularity",
    ),
]


@expects_raise
@no_size_sweep
@pytest.mark.parametrize(("shape", "dynamic", "error", "message"), INVALID_SPEC_CASES)
def test_device_rejects_invalid_dynamic_spec_eager(shape, dynamic, error, message):
    # Bypasses _to_spyre so the device, not the test helper, is what rejects.
    x = _randn(*shape)
    with pytest.raises(error, match=message):
        x.to(DEVICE, dynamic=dynamic)


@expects_raise
@no_size_sweep
@pytest.mark.parametrize(("shape", "dynamic", "message"), REJECTED_SPEC_CASES)
def test_device_rejects_out_of_contract_dynamic_spec_eager(shape, dynamic, message):
    # Bypasses _to_spyre so the device, not the test helper, is what rejects.
    x = _randn(*shape)
    with pytest.raises(ValueError, match=message):
        x.to(DEVICE, dynamic=dynamic)


@no_size_sweep
def test_device_accepts_missing_granularity_eager():
    # Bypasses _to_spyre, whose validation requires a granularity. The device
    # treats an omitted granularity as 1, so sizes that are not multiples of
    # any larger granularity must be accepted across the whole range.
    dynamic = {0: {"min": 16, "max": 128}}
    for rows in (16, 37, 100, 128):
        x = _randn(rows, FEATURES)
        xs = x.to(DEVICE, dynamic=dynamic)
        x = xs.cpu()
        assert tuple(xs.shape) == (rows, FEATURES), f"rows={rows}"
        _assert_values_close(xs, x, rtol=0.0, atol=0.0)
        _assert_close(xs + xs, x + x, operation="elementwise", shape=(rows, FEATURES))


def test_device_accepts_granularity_one_eager():
    # Granularity 1 lets every row count in [min, max] through, so the sweep's
    # low and high sizes are not multiples of the usual 8 or 16.
    dynamic = _dyn(16, 128, 1)
    shape = _shape(dynamic)
    x, y = _randn(*shape), _randn(*shape)
    xs, ys = _to_spyre(x, dynamic), _to_spyre(y, dynamic)
    x, y = xs.cpu(), ys.cpu()
    _assert_close(xs + ys, x + y, shape=shape)
    _assert_close(
        torch.sum(xs, dim=0),
        torch.sum(x, dim=0),
        operation="reduction",
        reduced_from=x,
        shape=(FEATURES,),
    )


# The test below also bypasses _to_spyre so the device is exercised directly
# (its validation requires max > min).


@no_size_sweep
def test_device_max_equal_to_min_matches_static_eager():
    # With min == max the only legal runtime size is fixed, so the result must
    # equal the same computation on a tensor transferred without dynamic metadata.
    dynamic = _dyn(128, 128, 16)
    shape = (128, FEATURES)
    x = _randn(*shape)
    xs = x.to(DEVICE, dynamic=dynamic)
    static = x.to(DEVICE)
    x = xs.cpu()
    assert tuple(xs.shape) == shape
    torch.testing.assert_close(xs.cpu(), x, rtol=0.0, atol=0.0)
    actual, baseline = xs + xs, static + static
    _assert_close(actual, x + x, operation="elementwise", shape=shape)
    torch.testing.assert_close(actual.cpu(), baseline.cpu(), rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# Size sweep
# ---------------------------------------------------------------------------
# Every test not opted out with ``no_size_sweep`` runs all of SIZE_CASES inside
# one invocation. Keep this block at the end of the module so that it wraps
# every test defined above.


def _apply_size_sweep():
    for name, obj in list(globals().items()):
        if (
            name.startswith("test_")
            and callable(obj)
            and not getattr(obj, "_no_size_sweep", False)
        ):
            globals()[name] = _sweep_all_sizes(obj)


_apply_size_sweep()
