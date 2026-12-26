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

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
import copy
import functools
import hashlib
from pathlib import Path
import subprocess
from unittest.mock import patch as mock_patch
import torch
import os
import pytest
import regex as re
from torch._inductor.utils import run_and_get_code

import torch_spyre.execution.async_compile as async_compile_module
from torch_spyre._C import (
    SpyreTensorLayout,
    reinterpret_tensor_with_layout,
)
from torch_spyre.constants import DEVICE_NAME

import unittest
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from torch_spyre._inductor.work_division import OpSplitSpace
    from torch_spyre._inductor.wsr.enumerate_tilings import TilingSpace

# A string, not ``torch.device("spyre")``: that call fails until the backend has
# registered the device, and conftests import this module in the xdist
# controller, which runs with autoload off (#6672).
DEVICE = DEVICE_NAME

try:
    from ortools.sat.python import cp_model as _cp_model  # noqa: F401

    HAS_ORTOOLS = True
except ImportError:
    HAS_ORTOOLS = False


def _make_generator(*args) -> torch.Generator:
    """Return a seeded Generator whose seed is a stable hash of ``args``.

    Uses SHA-256 via hashlib so the seed is identical across Python processes
    regardless of PYTHONHASHSEED (unlike the built-in ``hash()``).
    """
    key = repr(args).encode()
    seed = int(hashlib.sha256(key).hexdigest()[:8], 16)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def strict_xfail(request, raises, reason):
    """Mark the running test as a strict xfail that must fail with ``raises``.

    Unlike ``pytest.xfail`` this runs the body, so the test XPASSes (and fails,
    being strict) once the gap is fixed, and any other failure still fails.
    """
    request.applymarker(pytest.mark.xfail(raises=raises, strict=True, reason=reason))


@functools.lru_cache(maxsize=None)
def cached_randn(
    shape, differentiation=None, abs=False, dtype=torch.float16, scale=1.0
):
    """Return a deterministically-seeded random tensor, cached by arguments.

    Args:
        shape: Tuple of ints giving the tensor dimensions.
        differentiation: Optional hashable value added to the cache key so two
            calls with the same shape but different ``differentiation`` values
            return independent tensors rather than the same cached one.
        abs: If True, return the absolute value of the generated tensor.
        dtype: Output dtype (default: float16).
        scale: Variance multiplier applied as ``randn(...) * scale``. A value of
            1.0 gives unit-variance outputs; larger values spread the range.
            Also seeds the RNG so the same (shape, scale) always yields the same
            values across test runs.

    Returns:
        A cached CPU tensor of the requested shape and dtype.
    """
    gen = _make_generator(shape, differentiation, abs, dtype, scale)
    out = torch.randn(shape, dtype=dtype, generator=gen) * scale
    return out if not abs else torch.abs(out)


@functools.lru_cache(maxsize=None)
def cached_randint(
    shape,
    differentiation=None,
    low=0,
    high=512,
    dtype=torch.int32,
):
    """Return a cached integer tensor with the given shape and dtype.

    Uses a stable seed derived from the arguments so results are identical
    across processes regardless of PYTHONHASHSEED.
    """
    gen = _make_generator(shape, differentiation, low, high, dtype)
    return torch.randint(low, high, shape, dtype=dtype, generator=gen)


@functools.lru_cache(maxsize=None)
def cached_xavier(
    shape,
    differentiation=None,
    dtype=torch.float16,
):
    gen = _make_generator(shape, differentiation, dtype)
    out = torch.empty(shape, dtype=dtype)
    torch.nn.init.xavier_uniform_(out, generator=gen)
    return out


def dl16_round(t: torch.Tensor) -> torch.Tensor:
    """Round a CPU fp32 tensor to approximate Spyre's on-device dl16 format.

    Spyre's on-device dl16 (SEN169_FP16) has one more mantissa bit than
    bf16, so bf16 is a conservative (slightly looser, never tighter) proxy
    for it -- fine wherever the comparison uses atol/rtol rather than an
    exact match.
    """
    return t.bfloat16().float()


def assert_layout_equal(
    tc: unittest.TestCase, actual: SpyreTensorLayout, expected: SpyreTensorLayout
) -> None:
    """Assert two SpyreTensorLayouts are equal, valid_elements included."""
    tc.assertEqual(actual, expected)


@functools.lru_cache(maxsize=None)
def unique_randn_along_dim(
    shape,
    dim=None,
    min_val=-100.0,
    max_val=100.0,
    dtype=torch.float16,
    seed=None,
    warn_precision=True,
):
    """
    Generate tensor with unique values along a specified dimension or globally.

    This is useful for testing operations like argmax/argmin where you want
    to avoid that multiple elements in a tensor have the same maximum value,
    which is called "tie-breaking". For large tensors, generating globally
    unique values can cause float16 overflow. This function generates unique
    values only along the specified dimension, keeping values in a safe range.

    The function automatically checks for float16 precision issues and warns
    if the spacing between values is too small to guarantee uniqueness after
    float16 conversion.

    Args:
        shape: Tuple specifying tensor shape (e.g., (64, 128, 256))
        dim: Dimension along which to ensure uniqueness (default: None, globally unique)
             If None, generates globally unique values across entire tensor
             Can be an integer (positive or negative) to ensure uniqueness along that dimension
        min_val: Minimum value in the range
        max_val: Maximum value in the range
        dtype: Target data type (torch.float16, torch.float32, or integer types)
        seed: Optional integer seed. When given, the generator is seeded with
            this value. When omitted, a stable seed is derived from the other
            arguments via SHA-256 so results are identical across processes.
        warn_precision: If True, warn about potential float16 precision issues

    Returns:
        Tensor with unique values along the specified dimension or globally

    Raises:
        ValueError: If parameters would cause float16 overflow or precision loss

    Examples:
        >>> # Globally unique values across entire tensor (default)
        >>> tensor = unique_randn_along_dim((10, 10))
        >>> # All 100 values are unique

        >>> # Unique values along last dimension (rows)
        >>> tensor = unique_randn_along_dim((64, 128), dim=-1)
        >>> # Each row has 128 unique values

        >>> # Unique values along first dimension (columns)
        >>> tensor = unique_randn_along_dim((64, 128), dim=0)
        >>> # Each column has 64 unique values

        >>> # 3D tensor with unique values along middle dimension
        >>> tensor = unique_randn_along_dim((32, 64, 128), dim=1)
        >>> # For each (i, k), tensor[i, :, k] has 64 unique values

        >>> # Large tensor - automatically uses safe range
        >>> tensor = unique_randn_along_dim((1000, 1000), dim=-1)
        >>> # Warns if range is too large for float16 precision
    """

    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(seed)
    else:
        gen = _make_generator(shape, dim, min_val, max_val, dtype)

    # Check if dtype is an integer type
    is_integer_dtype = dtype in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    )

    # Handle global uniqueness (dim=None)
    if dim is None:
        # Generate globally unique values
        total_elements = 1
        for s in shape:
            total_elements *= s

        unique_size = total_elements
        num_slices = 1

        # Check for float16 overflow
        if dtype == torch.float16:
            float16_max = torch.finfo(torch.float16).max
            if abs(min_val) > float16_max or abs(max_val) > float16_max:
                raise ValueError(
                    f"Values [{min_val}, {max_val}] exceed float16 range "
                    f"[{-float16_max}, {float16_max}]. Use smaller range or float32."
                )

        # Check for float16 precision issues
        value_range = max_val - min_val
        min_spacing = value_range / unique_size

        if dtype == torch.float16 and warn_precision:
            max_abs_val = max(abs(min_val), abs(max_val))
            float16_eps = 0.001
            estimated_precision = max_abs_val * float16_eps

            if min_spacing < estimated_precision * 2:
                import warnings

                warnings.warn(
                    f"Float16 precision warning: Spacing between values ({min_spacing:.4f}) "
                    f"is close to float16 precision (~{estimated_precision:.4f}) at this range. "
                    f"With {unique_size} unique values in range [{min_val}, {max_val}], "
                    f"some values may become equal after float16 conversion.\n"
                    f"Recommendations:\n"
                    f"  1. Use smaller range (e.g., [{-max_abs_val / 2:.0f}, {max_abs_val / 2:.0f}])\n"
                    f"  2. Use smaller tensor size\n"
                    f"  3. Use dtype=torch.float32 instead",
                    UserWarning,
                    stacklevel=2,
                )

        # Generate globally unique values
        intermediate_dtype = torch.int64 if is_integer_dtype else torch.float32
        if is_integer_dtype:
            unique_vals = torch.randperm(unique_size, dtype=torch.int64, generator=gen)
            scaled = min_val + (unique_vals * value_range) // unique_size
        else:
            unique_vals = torch.randperm(
                unique_size, dtype=torch.float32, generator=gen
            )
            scaled = min_val + (unique_vals / unique_size) * value_range

        # Reshape to target shape and convert to target dtype
        result = scaled.reshape(shape).to(dtype)
        return result

    # Normalize dimension to positive index
    ndim = len(shape)
    if dim < 0:
        dim = ndim + dim

    if dim < 0 or dim >= ndim:
        raise ValueError(f"dim {dim} out of range for tensor with {ndim} dimensions")

    # Size along the dimension we want to make unique
    unique_size = shape[dim]

    # Calculate total number of "slices" along the unique dimension
    # For shape (A, B, C) with dim=1, we have A*C slices of size B each
    num_slices = 1
    for i, s in enumerate(shape):
        if i != dim:
            num_slices *= s

    # Check for float16 overflow
    if dtype == torch.float16:
        float16_max = torch.finfo(torch.float16).max  # 65504.0
        if abs(min_val) > float16_max or abs(max_val) > float16_max:
            raise ValueError(
                f"Values [{min_val}, {max_val}] exceed float16 range "
                f"[{-float16_max}, {float16_max}]. Use smaller range or float32."
            )

    # Check for float16 precision issues
    value_range = max_val - min_val
    min_spacing = value_range / unique_size

    if dtype == torch.float16 and warn_precision:
        # Estimate float16 precision at this value range
        # Float16 precision degrades with larger absolute values
        max_abs_val = max(abs(min_val), abs(max_val))

        # Float16 precision formula: eps * value
        # For values around 1000, precision is ~0.5
        # For values around 100, precision is ~0.05
        float16_eps = 0.001  # Approximate relative precision
        estimated_precision = max_abs_val * float16_eps

        if min_spacing < estimated_precision * 2:  # 2x safety margin
            import warnings

            warnings.warn(
                f"Float16 precision warning: Spacing between values ({min_spacing:.4f}) "
                f"is close to float16 precision (~{estimated_precision:.4f}) at this range. "
                f"With {unique_size} unique values in range [{min_val}, {max_val}], "
                f"some values may become equal after float16 conversion.\n"
                f"Recommendations:\n"
                f"  1. Use smaller range (e.g., [{-max_abs_val / 2:.0f}, {max_abs_val / 2:.0f}])\n"
                f"  2. Use fewer unique values (reduce size along dim {dim})\n"
                f"  3. Use dtype=torch.float32 instead",
                UserWarning,
                stacklevel=2,
            )

    # Create result tensor
    # Use float32 for intermediate calculations, or int64 for integer dtypes
    intermediate_dtype = torch.int64 if is_integer_dtype else torch.float32
    result = torch.zeros(shape, dtype=intermediate_dtype)

    # Flatten all dimensions except the unique dimension
    # This makes it easier to iterate over slices
    if dim == 0:
        # Special case: unique along first dimension
        for slice_idx in range(num_slices):
            # Generate unique values
            if is_integer_dtype:
                # For integers, generate unique integers in range
                unique_ints = torch.randperm(
                    unique_size, dtype=torch.int64, generator=gen
                )
                scaled = min_val + (unique_ints * value_range) // unique_size
            else:
                unique_ints = torch.randperm(
                    unique_size, dtype=torch.float32, generator=gen
                )
                scaled = min_val + (unique_ints / unique_size) * value_range

            # Compute multi-dimensional index for this slice
            remaining_shape = shape[1:]
            multi_idx = []
            temp_idx = slice_idx
            for s in reversed(remaining_shape):
                multi_idx.insert(0, temp_idx % s)
                temp_idx //= s

            # Assign to result
            result[(slice(None),) + tuple(multi_idx)] = scaled

    elif dim == ndim - 1:
        # Special case: unique along last dimension (most common, optimized)
        result_flat = result.view(-1, unique_size)
        for i in range(num_slices):
            if is_integer_dtype:
                # For integers, generate unique integers in range
                unique_ints = torch.randperm(
                    unique_size, dtype=torch.int64, generator=gen
                )
                scaled = min_val + (unique_ints * value_range) // unique_size
            else:
                unique_ints = torch.randperm(
                    unique_size, dtype=torch.float32, generator=gen
                )
                scaled = min_val + (unique_ints / unique_size) * value_range
            result_flat[i] = scaled

    else:
        # General case: unique along middle dimension
        # Move the unique dimension to the last position for easier processing
        perm = list(range(ndim))
        perm[dim], perm[-1] = perm[-1], perm[dim]

        # Permute and flatten
        result_permuted = result.permute(perm)
        result_flat = result_permuted.reshape(-1, unique_size)
        # Generate unique values for each slice
        for i in range(num_slices):
            if is_integer_dtype:
                # For integers, generate unique integers in range
                unique_ints = torch.randperm(
                    unique_size, dtype=torch.int64, generator=gen
                )
                scaled = min_val + (unique_ints * value_range) // unique_size
            else:
                unique_ints = torch.randperm(
                    unique_size, dtype=torch.float32, generator=gen
                )
                scaled = min_val + (unique_ints / unique_size) * value_range
            result_flat[i] = scaled
        # Reshape and permute back
        result_permuted = result_flat.reshape(result_permuted.shape)
        result = result_permuted.permute(perm)
    # Convert to target dtype (no-op if already correct dtype)
    result = result.to(dtype)

    # Verify uniqueness after conversion (for float16)
    if dtype == torch.float16 and warn_precision:
        # Check a sample of slices for uniqueness
        sample_size = min(10, num_slices)
        issues_found = 0

        if dim == ndim - 1:
            # Check sample rows
            result_flat = result.view(-1, unique_size)
            for i in range(sample_size):
                unique_count = len(torch.unique(result_flat[i]))
                if unique_count < unique_size:
                    issues_found += 1
        elif dim == 0:
            # Check sample columns
            for j in range(min(sample_size, shape[1] if ndim > 1 else 1)):
                if ndim == 2:
                    unique_count = len(torch.unique(result[:, j]))
                else:
                    # For higher dimensions, check first slice
                    unique_count = len(
                        torch.unique(result[:, j, 0] if ndim > 2 else result[:, j])
                    )
                if unique_count < unique_size:
                    issues_found += 1

        if issues_found > 0:
            import warnings

            warnings.warn(
                f"Float16 precision loss detected: {issues_found}/{sample_size} sampled slices "
                f"have duplicate values after float16 conversion. "
                f"Consider using a smaller range or dtype=torch.float32.",
                UserWarning,
                stacklevel=2,
            )

    return result.contiguous()


# init_helper initiates tensors given a list of shape tuples
def init_helper(shapes, dtype=torch.float16, cached=True, rand_type="randn"):
    def uncached_xavier(shape, dtype):
        return torch.nn.init.xavier_uniform_(torch.empty(shape, dtype=dtype))

    cached_fn, uncached_fn = {
        "randn": (cached_randn, torch.randn),
        "xavier": (cached_xavier, uncached_xavier),
    }[rand_type]
    rand_fn = cached_fn if cached else uncached_fn

    return tuple(
        rand_fn(shape, dtype=dtype, **({"differentiation": i} if cached else {}))
        for i, shape in enumerate(shapes)
    )


# shapes2key uses the int values of shape tuples to construct
# a string as unique id for the parameterized test cases
# e.g. ((4, 8), (4, 8)) -> 4x8_4x8
# shapes: tuple of shapes
def shapes2key(shapes):
    return "_".join(["x".join(str(dim) for dim in s) for s in shapes])


# cases: Tuple of cases. Each case is defined by shapes of tensors
def make_param_dict(cases, rand_type="randn", dtype=torch.float16):
    return {
        shapes2key(shapes): init_helper(shapes, dtype=dtype, rand_type=rand_type)
        for shapes in cases
    }


def _safe_test_name(name: str) -> str:
    # PyTorch >= 2.14 rejects generated test names containing "." (pytorch#192648),
    # since unittest.TestLoader.loadTestsFromName splits on it. Param keys built
    # from floats (e.g. "alpha_0.5") are spelled with "p" instead ("alpha_0p5").
    return name.replace(".", "p")


# ParameterizedTestMeta injects parameterized test methods
# based on PARAMS of the subclass.
# The metaclass looks through the keys in the PARAMS dict,
# and use "base_func_name" to look up the base_func as the
# template for creating parameterized test methods.
#
# PARAMS is a dictionary of test parameters, where
# each key-value pair contains
# (test_name_prefix, base_func_name):
#    {
#        "ops_dict": ops_dict, # optional
#        "param_sets": param_dict,
#    }
# the number of test methods is determined by the cross-
# product of the ops_dict and param_sets.
# if ops_dict is not provided, it means the base_function
# has concrete implementation.
#
# ops_dict (optional) contains the mapping from op_name to
# op_func pointer. The op_names are used to create new test
# method names, and the op_func pointer is used to make
# specialized new test functions.
#
# param_dict contains a mapping from a user defined test case
# name to a tuple of arguments that will be passed to the
# materialized test functions when invoked.
#
# The materialized test function name is determined by:
# 1. Explicitly specified --> {test_name_prefix}_[op_name_]{test_case}
# 2. If using make_param_dict helper function,
#    the test case name is {test_name_prefix}_[op_name_]{shapes2key(shapes)}
#
# E.g. The following example has a test_name_prefix == "test_name"
#      and 3 test cases (per op if ops_dict is supplied):
#      "test_name_[op_name_]case_0", "test_name_[op_name_]case_1",
#      and "test_name_[op_name_]case_2"
# ("test_name", "base_func_name"): {
#       "case_0": (arg0, arg1, ...),
#       "case_1": (arg0, arg1, ...),
#       "case_2": (arg0, arg1, ...),
# }
#
# NOTE:
# - The base_func will be removed from the namespace if there is
#   at least one parameterized method associated with it.
# - If parameterization is not needed for a concrete test case,
#   simply implement it in TestOps without adding an item
#   to PARAMS. It will be executed by unittests.
# - Any "." in a materialized name is replaced with "p"
#   (e.g. "alpha_0.5" -> "alpha_0p5"); see _safe_test_name.
def _generated_names(cases):
    """The case names one PARAMS item can be addressed by: ``case`` or ``op_case``."""
    ops = cases.get("ops_dict") or {}
    return set(cases["param_sets"]) | {
        f"{op}_{case}" for op in ops for case in cases["param_sets"]
    }


def _check_expect_fail(prefix, cases):
    """Validate ``expect_fail``: a list of cases, or a ``{case: reason}`` mapping.

    An entry that names no generated test marks nothing, so it would go on looking
    like a known failure after the case is renamed or removed.
    """
    expect_fail = cases.get("expect_fail", [])
    generated = _generated_names(cases)
    unmatched = [key for key in expect_fail if key not in generated]
    assert not unmatched, f"{prefix}: expect_fail entries {unmatched} match no test"
    if isinstance(expect_fail, Mapping):
        for key, reason in expect_fail.items():
            assert isinstance(reason, str) and reason.strip(), (
                f"{prefix}: expect_fail entry {key!r} needs a non-empty reason"
            )


def _expect_fail_reason(expect_fail, key):
    """The xfail reason for ``key``: its own reason when ``expect_fail`` is a mapping."""
    if isinstance(expect_fail, Mapping):
        return f"Expected fail for {key}: {expect_fail[key]}"
    return f"Expected fail for {key}"


def _check_expect_fail_unstable(prefix, cases):
    """Validate the ``expect_fail_unstable`` entries of one PARAMS item."""
    entries = cases.get("expect_fail_unstable", {})
    generated = _generated_names(cases)
    for key, reason in entries.items():
        assert reason and reason.strip(), (
            f"{prefix}: expect_fail_unstable entry {key!r} needs a reason"
        )
        assert key in generated, (
            f"{prefix}: expect_fail_unstable entry {key!r} matches no generated test"
        )
        for other in ("expect_fail", "skip", "device_fault", "expect_raise"):
            assert key not in cases.get(other, ()), (
                f"{prefix}: {key!r} is in both expect_fail_unstable and {other}"
            )


def expects_raise(test):
    """Tag a test that asserts a rejection of the op under test.

    test_inductor_ops_lx_planning.py does not copy a tagged test: the rejection
    happens in the op under test, before the second op the LX suite appends is
    built and before any LX planning, so the copy would only repeat the base test.
    Generated ``expect_raise`` cases are tagged automatically; use this on a
    hand-written test that wraps its body in ``pytest.raises``.
    """
    test._expects_raise = True
    return test


def _expect_raise_test(test, fragment):
    """Wrap a generated test so it passes only if it raises with ``fragment``."""

    @functools.wraps(test)
    def raising(self):
        with pytest.raises(Exception, match=fragment):
            test(self)

    return expects_raise(raising)


class ParameterizedTestMeta(type):
    def __new__(mcs, name, bases, namespace):
        param_map = namespace.get("PARAMS", {})
        to_delete = set()

        for (test_name_prefix, base_func_name), cases in param_map.items():
            base_func = namespace.get(base_func_name)
            if base_func is None:
                continue

            ops_dict = cases["ops_dict"] if "ops_dict" in cases else None
            param_sets = cases["param_sets"]
            # [case, ...] or {case or "<op>_<case>": reason}: a strict xfail. Use the
            # mapping to say why, e.g. to cite the issue.
            expect_fail = cases.get("expect_fail", [])
            _check_expect_fail(test_name_prefix, cases)
            # {case or "<op>_<case>": reason}: a non-strict xfail, for a case that
            # fails but is known to pass on some runs. A strict xfail that passes
            # fails the run, which would make such a case a flaky failure.
            expect_fail_unstable = cases.get("expect_fail_unstable", {})
            _check_expect_fail_unstable(test_name_prefix, cases)
            skip_list = cases.get("skip", [])
            # {case: reason}: an xfail still runs on the card, so a case that faults it is skipped.
            device_fault = cases.get("device_fault", {})
            # {case or "<op>_<case>": fragment}: a negative test. The body must raise,
            # and the message must match the fragment, so a case that stops raising,
            # or raises for another reason, fails.
            expect_raise = cases.get("expect_raise", {})
            used_expect_raise = set()
            # The fragment is what separates "rejected for the documented reason" from
            # "failed some other way": "" matches any exception, None is a bare raise.
            for key, fragment in expect_raise.items():
                assert isinstance(fragment, str) and fragment.strip(), (
                    f"{test_name_prefix}: expect_raise[{key!r}] needs a non-empty "
                    "message fragment"
                )
            for overlap, other in (
                (expect_fail, "expect_fail"),
                (skip_list, "skip"),
                (device_fault, "device_fault"),
            ):
                both = set(expect_raise) & set(overlap)
                assert not both, (
                    f"{test_name_prefix}: {sorted(both)} in both expect_raise and {other}"
                )

            for test_case, params in param_sets.items():
                if ops_dict:
                    # ---- Cross product: ops × cases ----
                    for op_name, op in ops_dict.items():

                        def make_test(_base_func, _op, _params):
                            @functools.wraps(_base_func)
                            def test(self):
                                _base_func(self, _op, *_params)

                            # Propagate unittest.skip from base
                            if getattr(_base_func, "__unittest_skip__", False):
                                setattr(test, "__unittest_skip__", True)
                                setattr(
                                    test,
                                    "__unittest_skip_why__",
                                    getattr(_base_func, "__unittest_skip_why__", ""),
                                )
                            return test

                        test_name = _safe_test_name(
                            f"{test_name_prefix}_{op_name}_{test_case}"
                        )
                        assert test_name not in namespace, (
                            f"Test name conflict: {test_name}"
                        )
                        namespace[test_name] = make_test(base_func, op, params)
                        op_case = f"{op_name}_{test_case}"
                        op_case_skip = op_case in skip_list
                        if test_case in skip_list or op_case_skip:
                            marked = op_case if op_case_skip else test_case
                            namespace[test_name] = pytest.mark.skip(
                                reason=f"Skipped for {marked}"
                            )(namespace[test_name])
                        elif test_case in expect_raise or op_case in expect_raise:
                            marked = op_case if op_case in expect_raise else test_case
                            # A bare key covers every op, so compare per test, not just
                            # the raw keys: expect_raise={"c"} and expect_fail=["a_c"]
                            # would otherwise lose the xfail silently.
                            assert (
                                test_case not in expect_fail
                                and op_case not in expect_fail
                            ), (
                                f"{test_name_prefix}: {test_name} is in both "
                                "expect_raise and expect_fail"
                            )
                            assert (
                                test_case not in expect_fail_unstable
                                and op_case not in expect_fail_unstable
                            ), (
                                f"{test_name_prefix}: {test_name} is in both "
                                "expect_raise and expect_fail_unstable"
                            )
                            used_expect_raise.add(marked)
                            namespace[test_name] = _expect_raise_test(
                                namespace[test_name], expect_raise[marked]
                            )
                        else:
                            # An expect_fail entry may target either the bare param
                            # key (xfails every op for that shape) or the specific
                            # ``{op_name}_{test_case}`` combination (xfails just that
                            # op), so a single op can be marked without affecting the
                            # others sharing the shape.
                            op_case_match = op_case in expect_fail
                            unstable_key = next(
                                (
                                    k
                                    for k in (op_case, test_case)
                                    if k in expect_fail_unstable
                                ),
                                None,
                            )
                            if unstable_key is not None:
                                namespace[test_name] = pytest.mark.xfail(
                                    reason=f"Unstable: {expect_fail_unstable[unstable_key]}",
                                    strict=False,
                                )(namespace[test_name])
                            elif test_case in expect_fail or op_case_match:
                                marked = op_case if op_case_match else test_case
                                namespace[test_name] = pytest.mark.xfail(
                                    reason=_expect_fail_reason(expect_fail, marked),
                                    strict=True,
                                )(namespace[test_name])
                else:
                    # ---- Original per-case expansion ----
                    def make_test(_base_func, _params):
                        @functools.wraps(_base_func)
                        def test(self):
                            _base_func(self, *_params)

                        if getattr(_base_func, "__unittest_skip__", False):
                            setattr(test, "__unittest_skip__", True)
                            setattr(
                                test,
                                "__unittest_skip_why__",
                                getattr(_base_func, "__unittest_skip_why__", ""),
                            )
                        return test

                    test_name = _safe_test_name(f"{test_name_prefix}_{test_case}")
                    assert test_name not in namespace, (
                        f"Test name conflict: {test_name}"
                    )
                    namespace[test_name] = make_test(base_func, params)
                    if test_case in skip_list:
                        namespace[test_name] = pytest.mark.skip(
                            reason=f"Skipped for {test_case}"
                        )(namespace[test_name])
                    elif test_case in device_fault:
                        namespace[test_name] = pytest.mark.skip(
                            reason=f"Faults the device: {device_fault[test_case]}"
                        )(namespace[test_name])
                    elif test_case in expect_raise:
                        used_expect_raise.add(test_case)
                        namespace[test_name] = _expect_raise_test(
                            namespace[test_name], expect_raise[test_case]
                        )
                    elif test_case in expect_fail:
                        namespace[test_name] = pytest.mark.xfail(
                            reason=_expect_fail_reason(expect_fail, test_case),
                            strict=True,
                        )(namespace[test_name])
                    elif test_case in expect_fail_unstable:
                        namespace[test_name] = pytest.mark.xfail(
                            reason=f"Unstable: {expect_fail_unstable[test_case]}",
                            strict=False,
                        )(namespace[test_name])

            unused = set(expect_raise) - used_expect_raise
            assert not unused, (
                f"{test_name_prefix}: expect_raise entry {sorted(unused)} matches no "
                "generated test (typo, or the case is skipped)"
            )

            # Remove base function if parameterized
            to_delete.add(base_func_name)

        for key in to_delete:
            namespace.pop(key, None)

        return super().__new__(mcs, name, bases, namespace)


# Helper functions for compare operations
def _to_cpu(result, device):
    """Move a result (tensor, tuple/list of tensors, or scalar) to CPU, with device validation."""
    if isinstance(result, torch.Tensor):
        assert result.device.type == device.type, (
            f"Output not on expected device. Expected {device}, got {result.device}"
        )
        return result.cpu()
    elif isinstance(result, (tuple, list)):
        cpu_items = [_to_cpu(r, device) for r in result]
        return type(result)(cpu_items)
    else:
        # Scalars (e.g. Python int from torch.numel()) are returned as-is
        return result


def _compile_and_run(
    fn,
    args,
    device,
    backend="inductor",
    needs_device=False,
    compile=True,
    source_check=None,
):
    """Compile and execute function on specified device/backend, returning result on CPU."""
    torch._dynamo.reset_code_caches()
    torch._inductor.codecache.FxGraphCache.clear()
    device = torch.device(device) if isinstance(device, str) else device
    device_args = [
        arg.to(device) if isinstance(arg, torch.Tensor) else arg for arg in args
    ]
    device_kwargs = {"device": device} if needs_device else {}

    if compile:
        comp_func = torch.compile(fn, backend=backend)

        if source_check is not None and device.type == "spyre":
            result, source_codes = run_and_get_code(
                comp_func, *device_args, **device_kwargs
            )
            if len(source_codes) > 0:
                source_check(source_codes[0])
        else:
            result = comp_func(*device_args, **device_kwargs)
    else:
        result = fn(*device_args, **device_kwargs)

    if isinstance(result, (int, float)):
        return result

    return _to_cpu(result, device)


def _assert_results_close(actual, expected, atol, rtol, comparison_name):
    """Assert two results are close with formatted error message."""
    if isinstance(actual, (tuple, list)):
        assert isinstance(actual, type(expected)) and len(actual) == len(expected), (
            f"{comparison_name} mismatch: result types or lengths differ "
            f"(actual: {type(actual).__name__}[{len(actual)}], "
            f"expected: {type(expected).__name__}[{len(expected)}])"
        )
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_results_close(a, e, atol, rtol, f"{comparison_name}[{i}]")
    else:
        torch.testing.assert_close(
            actual,
            expected,
            equal_nan=True,
            atol=atol,
            rtol=rtol,
            msg=lambda msg: f"{comparison_name} mismatch\n\n{msg}\n",
        )


# Compare functions
# The compare functions would compile the function with torch-spyre and
# assign the result of excuting the compiled function to `target` for comparison
# if `target` is not set by the caller. Otherwise, the target tensor is used
# in the comparisons.


def compare_with_cpu(
    fn,
    *args,
    atol=0.1,
    rtol=0.1,
    needs_device=False,
    cpu_compile=None,
    target=None,
    cpu_eager_result=None,
    cpu_compile_result=None,
    run_eager=True,
    run_compile=True,
    source_check=None,
    clone_inputs=False,
):
    """Compare Spyre execution against CPU for one or both Spyre execution paths.

    ``run_compile`` and ``run_eager`` select ``torch.compile`` vs eager on ``DEVICE``
    (spyre). At least one must be ``True``:

    - **Both** (default): ``run_compile=True``, ``run_eager=True`` — run compiled
      Spyre, then eager Spyre (same order as before).
    - **Compiled only**: ``run_compile=True``, ``run_eager=False``.
    - **Eager only**: ``run_compile=False``, ``run_eager=True``.
    - **Neither**: raises ``ValueError``.

    When ``cpu_compile`` is True, each selected Spyre path is also compared
    against a compiled-CPU reference.

    Args:
        run_compile: Run the compiled path on Spyre.
        run_eager: Run the eager (non-compiled) path on Spyre.
        cpu_eager_result: Optional precomputed eager CPU reference; skips live
            ``fn(*args)`` on CPU when set.
        cpu_compile_result: Optional precomputed compiled-CPU reference; when set
            and ``cpu_compile`` is True, skips live compiled-CPU execution.
    """
    # if this flag is explicitly passed in by the test, use it
    if cpu_compile is None:
        # the bool function parses all non-empty strings to true
        # if this env var is set at all, it gets marked as true
        cpu_compile = bool(os.getenv("TEST_COMPARE_CPU_COMPILE"))

    def get_args():
        if not clone_inputs:
            return args
        return [arg.clone() if isinstance(arg, torch.Tensor) else arg for arg in args]

    cpu_eager_precomputed = cpu_eager_result is not None
    if not cpu_eager_precomputed:
        cpu_eager_result = fn(*get_args())

    # Order: compiled first, then eager (matches prior [True, False] when both on).
    modes = tuple(
        compiled
        for compiled, enabled in ((True, run_compile), (False, run_eager))
        if enabled
    )
    if not modes:
        raise ValueError("At least one of run_compile or run_eager must be True")

    if cpu_compile and cpu_compile_result is None:
        cpu_compile_result = _compile_and_run(
            fn, get_args(), "cpu", needs_device=needs_device, compile=True
        )

    for compiled in modes:
        mode = "compiled" if compiled else "eager"
        spyre_result = (
            target
            if target is not None
            else _compile_and_run(
                fn,
                get_args(),
                DEVICE,
                needs_device=needs_device,
                compile=compiled,
                source_check=source_check,
            )
        )

        _assert_results_close(
            spyre_result,
            cpu_eager_result,
            atol,
            rtol,
            (
                f"{mode} spyre <-> precomputed cpu ref"
                if cpu_eager_precomputed
                else f"{mode} spyre <-> cpu"
            ),
        )

        if cpu_compile:
            _assert_results_close(
                spyre_result,
                cpu_compile_result,
                atol,
                rtol,
                f"{mode} spyre <-> compiled cpu",
            )


def compare_with_pytorch(fn, fn_pytorch, *args, atol=0.1, rtol=0.1, target=None):
    """Compare compiled Spyre function against uncompiled PyTorch reference function."""
    if target is None:
        target = _compile_and_run(fn, args, DEVICE)
    pytorch_result = fn_pytorch(*args)
    _assert_results_close(target, pytorch_result, atol, rtol, "pytorch")


def copy_tests(my_cls, other_cls, suffix, test_failures=None, xfail_prop=None):
    for name, value in my_cls.__dict__.items():
        if name.startswith("test_"):
            # You cannot copy functions in Python, so we use closures here to
            # create objects with different ids. Otherwise, unittest.skip
            # would modify all methods sharing the same object id. Also, by
            # using a default argument, we create a copy instead of a
            # reference. Otherwise, we would lose access to the value.

            @functools.wraps(value)
            def new_test(self, value=value):
                return value(self)

            # Copy __dict__ which may contain test metadata
            new_test.__dict__ = copy.deepcopy(value.__dict__)

            tf = test_failures and name in test_failures
            if tf:
                skip_func = unittest.skip("Skipped!")
                new_test = skip_func(new_test)

            setattr(other_cls, f"{name}_{suffix}", new_test)

    # Copy helper routines that copied tests may call on self.
    for name in dir(my_cls):
        value = getattr(my_cls, name)
        if (
            name.startswith("_get_")
            and callable(value)
            and not hasattr(other_cls, name)
        ):
            setattr(other_cls, name, value)

    # Special case convenience routine
    if hasattr(my_cls, "is_dtype_supported"):
        other_cls.is_dtype_supported = my_cls.is_dtype_supported


# ---------------------------------------------------------------- LX relayouts


@contextmanager
def mock_backend_compiler():
    """Stub the backend compiler, writing the artifact a real one would.

    Replaces ``subprocess.run`` for tests that exercise bundle emission without
    a compiler.  A bare ``mock_patch("subprocess.run")`` is not enough: the
    compile path treats a missing ``spyreCodeDir/spyrecode.json`` as a failure
    even on exit 0, because the backend can return success having written
    nothing.  So the stub creates that file, keeping the production check
    unconditional rather than teaching it to recognise a mock.

    The compile dir is read from ``--export-dir=`` in argv, so this works
    whether or not ``--device`` is passed.

    Patches ``subprocess.run`` both globally and on the module object
    ``async_compile`` holds: call sites historically used either spelling, and a
    stub that misses the one actually in use lets the real compiler run (or,
    writing no artifact, trips the check above).
    """

    def fake_run(cmd, *args, **kwargs):
        export_dir = None
        for arg in cmd[1:] if isinstance(cmd, (list, tuple)) else []:
            if isinstance(arg, str) and arg.startswith("--export-dir="):
                export_dir = arg.split("=", 1)[1]
                break
        if export_dir:
            code_dir = Path(export_dir) / "spyreCodeDir"
            code_dir.mkdir(parents=True, exist_ok=True)
            (code_dir / "spyrecode.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with (
        # These process-local mocks cannot run in Inductor's compile workers.
        torch._inductor.config.patch({"compile_threads": 1}),
        mock_patch("subprocess.run", side_effect=fake_run) as m,
        mock_patch.object(async_compile_module.subprocess, "run", side_effect=fake_run),
    ):
        yield m


@contextmanager
def capture_backend_output_dirs():
    """Record the final kernel directory for every kernel resolved inside the context.

    Intercepts all three paths through SpyreAsyncCompile.sdsc():

    - No-cache  (SPYRE_KERNEL_CACHE=0): patches ``get_output_dir``.
    - Cache miss (first compile):        patches ``commit_compile_dir`` in
      kernel_cache, which returns the committed directory after the rename.
    - Cache hit  (binary already on disk): patches ``get_cached_kernel_dir``
      in kernel_cache, which returns the existing directory.
    """

    output_dirs = []

    get_output_dir = async_compile_module.get_output_dir

    def capture_fresh(kernel_name, sdsc_bundle_dir_prefix=None):
        output_dir = get_output_dir(kernel_name, sdsc_bundle_dir_prefix)
        output_dirs.append(Path(output_dir))
        return output_dir

    # async_compile imports get_cached_kernel_dir directly, so we must patch
    # the binding on the async_compile module itself (not kernel_cache) to
    # intercept cache hits when SPYRE_KERNEL_CACHE=1.
    get_cached_kernel_dir = async_compile_module.get_cached_kernel_dir

    def capture_cached(cache_key):
        cached_dir = get_cached_kernel_dir(cache_key)
        if cached_dir is not None:
            output_dirs.append(Path(cached_dir))
        return cached_dir

    # Path 3: cache MISS → compile_dir is committed to the cache root via
    # commit_compile_dir(tmp_dir, cache_key) which returns the final dir.
    commit_compile_dir = async_compile_module.commit_compile_dir

    def capture_committed(tmp_dir, cache_key):
        final_dir = commit_compile_dir(tmp_dir, cache_key)
        output_dirs.append(Path(final_dir))
        return final_dir

    with (
        mock_patch.object(
            async_compile_module, "get_output_dir", side_effect=capture_fresh
        ),
        mock_patch.object(
            async_compile_module, "get_cached_kernel_dir", side_effect=capture_cached
        ),
        mock_patch.object(
            async_compile_module, "commit_compile_dir", side_effect=capture_committed
        ),
    ):
        yield output_dirs


def mock_op_split_space(
    domains: dict,
    output_axes: Iterable,
    *,
    op: Any = None,
    legal: Callable[[dict], bool] | None = None,
    tiling: "TilingSpace | None" = None,
) -> "OpSplitSpace":
    """An ``OpSplitSpace`` over stated domains, legal wherever ``legal`` says
    (everywhere by default). The real legality rules are tested against the
    enumeration in ``test_work_division.py``; a test of what *asks* a space
    only needs some rule."""
    from unittest.mock import MagicMock

    from torch_spyre._inductor.work_division import OpSplitSpace

    context = MagicMock()
    context.axes = list(domains)
    context.is_legal.side_effect = legal or (lambda splits: True)
    context.factor_domain.side_effect = domains.__getitem__
    space = OpSplitSpace(
        op=MagicMock() if op is None else op,
        context=context,
        output_axes=frozenset(output_axes),
        factor_domains=domains,
        tiling=tiling,
    )
    # Every tiling is judged in this one context: how a per-tile frame narrows
    # a domain is the real context's business.
    space._context = lambda tiling: context  # type: ignore[method-assign]
    return space


def opspec_summaries(source: str) -> list[dict[str, Any]]:
    """One summary per ``OpSpec`` in generated kernel source, in source order.

    Each dict has ``op`` (the op name), ``allocations`` (the allocation kind --
    ``hbm``, ``lx`` or ``hbm_pool`` -- of each ``TensorArg``, in argument
    order) and ``splits`` (the per-core split of each iteration-space axis).
    Lets a test say where a value lives and how cores divide an op without
    matching the whole OpSpec text.
    """
    summaries = []
    for chunk in source.split("OpSpec(\n")[1:]:
        op = re.search(r"op='(\w+)'", chunk)
        space = re.search(r"iteration_space=\{(.*?)\},\n", chunk)
        splits = (
            [
                int(split)
                for _, split in re.findall(
                    r"\(sympify\('(\d+)'\), (\d+)\)", space.group(1)
                )
            ]
            if space
            else []
        )
        summaries.append(
            {
                "op": op.group(1) if op else None,
                "allocations": re.findall(r"allocation=\{'(\w+)'", chunk),
                "splits": splits,
            }
        )
    return summaries


def try_reinterpret_host_shape(t_dev: torch.Tensor, size: list[int]) -> torch.Tensor:
    """Reinterpret existing tensor with another shape

    This function creates a canonical STL for a given shape and
    creates a view to an existing tensor with that shape. It should
    only be used for testing purposes, for example to inspect the
    contents of padding, as it can result in invalid memory access.
    """
    stl = SpyreTensorLayout(size, t_dev.dtype)
    stride = torch.empty(size).stride()
    view = reinterpret_tensor_with_layout(t_dev, size, list(stride), 0, stl)
    return view


def ir_input_loader(name: str, size: list[int]) -> Callable:
    """A loader over a float32 CPU ``InputBuffer`` registered with the active
    graph handler."""
    from torch._inductor.ir import FixedLayout, InputBuffer, StorageBox, TensorBox
    from torch._inductor.virtualized import V

    inp = InputBuffer(
        name=name, layout=FixedLayout(torch.device("cpu"), torch.float32, size)
    )
    V.graph.name_to_buffer[name] = inp
    return TensorBox(StorageBox(inp)).make_loader()


def ir_computed_buffer(
    name: str,
    ranges: list[int],
    inner_fn: Callable,
    reduction_ranges: list[int] | None = None,
) -> tuple[Callable, Any]:
    """``(loader, op)`` for a ``ComputedBuffer`` -- a ``Pointwise``, or a sum
    ``Reduction`` over ``reduction_ranges`` -- registered with the active graph
    handler. It computes on the CPU and is laid out as a row-major fp16 Spyre
    tensor, so per-core and per-tile views of it can be built."""
    from torch._inductor.ir import (
        ComputedBuffer,
        FlexibleLayout,
        Pointwise,
        Reduction,
        StorageBox,
        TensorBox,
    )
    from torch._inductor.virtualized import V

    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.ir import FixedTiledLayout

    cpu = torch.device("cpu")
    if reduction_ranges is None:
        box = Pointwise.create(
            device=cpu, dtype=torch.float32, inner_fn=inner_fn, ranges=ranges
        )
    else:
        box = Reduction.create(
            device=cpu,
            dst_dtype=torch.float32,
            src_dtype=torch.float32,
            inner_fn=inner_fn,
            ranges=ranges,
            reduction_ranges=reduction_ranges,
            reduction_type="sum",
        )
    stride = [int(st) for st in FlexibleLayout.contiguous_strides(ranges)]
    device_layout = SpyreTensorLayout(
        list(ranges), stride, torch.float16, list(range(len(ranges)))
    )
    op = ComputedBuffer(
        name=name,
        layout=FixedTiledLayout(
            "spyre:0", torch.float16, ranges, stride, device_layout
        ),
        data=box.data.data,
    )
    op.operation_name = name
    V.graph.name_to_buffer[name] = op
    return TensorBox(StorageBox(op)).make_loader(), op


def patch_row_major_out_coords() -> Any:
    """Patch ``coarse_tiling.op_out_coords``: the host coords of a row-major
    layout are the write's own loop vars."""
    return mock_patch(
        "torch_spyre._inductor.scratchpad.coarse_tiling.op_out_coords",
        side_effect=lambda op: list(next(iter(op.get_read_writes().writes)).var_names),
    )


class patch_tiling_helper:
    """Patch a helper that lives in ``loop_tiling_common`` and is re-exported.

    ``coarse_tile`` re-exports the helpers it moved to ``loop_tiling_common``
    (and, for ``op_read_writes`` and friends, the ``pass_utils`` functions they
    both import).  A moved function looks a global up in its *new* module, so a
    patch on ``coarse_tile.<name>`` alone no longer reaches it and the test can
    pass vacuously.  This patches the same mock into both modules, so callers
    that stayed in ``coarse_tile`` and callers that moved are both covered.

    Pass ``common_only=True`` for a name that no function left in
    ``coarse_tile`` uses (``reduction_loop_vars``, ``_loop_var_to_ranges_pos``).

    Usable as a context manager (yielding the mock) or via ``start``/``stop``.
    """

    _MODULES = (
        "torch_spyre._inductor.wsr.loop_tiling_common",
        "torch_spyre._inductor.wsr.coarse_tile",
    )

    def __init__(self, name: str, *, common_only: bool = False, **mock_kwargs: Any):
        from unittest.mock import MagicMock

        self._mock = MagicMock(**mock_kwargs)
        modules = self._MODULES[:1] if common_only else self._MODULES
        self._patchers = [
            mock_patch(f"{module}.{name}", new=self._mock) for module in modules
        ]

    def start(self) -> Any:
        started = []
        try:
            for patcher in self._patchers:
                patcher.start()
                started.append(patcher)
        except BaseException:
            for patcher in reversed(started):
                patcher.stop()
            raise
        return self._mock

    def stop(self) -> None:
        for patcher in reversed(self._patchers):
            patcher.stop()

    def __enter__(self) -> Any:
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.stop()


def loop_member_view(op):
    """The loop facts of ``op`` as a ``LoopMember``, read from the nodes around it
    (``enclosing_loops``), or ``None`` for an op in no loop.

    The lowering's ``op.loop_member`` is spent when the nodes are built (stage
    9.4.3), so a test that inspects an op after the pipeline asks the nodes."""
    from torch_spyre._inductor.loop_facts import enclosing_loops, strict_loop_vars
    from torch_spyre._inductor.loop_node import LoopMember

    levels = enclosing_loops(op)
    if not levels:
        return None
    return LoopMember(
        loop_group_id=levels[-1].group_path,
        loop_count=[level.trip_count for level in levels],
        loop_tiled_dims=[list(level.tiled_dims) for level in levels],
        loop_tiled_reduction_dims=[
            list(level.tiled_reduction_dims) for level in levels
        ],
        strict_loop_vars=strict_loop_vars(op),
    )


def total_core_split(source: str) -> int:
    """Return the product of split factors in the emitted ``iteration_space``.

    Co-optimization spreads the work division across several ``c`` dims rather
    than loading all cores onto ``c0``, so the total core usage is the product
    of the per-dim split factors (e.g. ``c0:(256, 2), c1:(128, 4), c2:(512, 4)``
    uses ``2 * 4 * 4 == 32`` cores).

    Reads the first ``iteration_space`` in ``source``, i.e. the first kernel;
    pass a source with one kernel or slice it first.
    """
    match = re.search(r"iteration_space=\{([^}]*)\}", source)
    assert match, "no iteration_space found in emitted source"
    factors = [
        int(f) for f in re.findall(r"sympify\('\d+'\),\s*(\d+)\)", match.group(1))
    ]
    assert factors, f"no split factors found in {match.group(1)!r}"
    product = 1
    for f in factors:
        product *= f
    return product


_INDUCTOR_DIR = Path(__file__).resolve().parents[2] / "torch_spyre" / "_inductor"


class EditRecordingList(list):
    """A list that records each in-place edit made from a production module.

    An edit is a call of one of the methods in ``_EDITS`` whose calling frame
    belongs to a module under ``torch_spyre._inductor`` other than
    ``torch_spyre._inductor.loop_node``, the one module allowed to edit the
    operation list directly. Each entry of ``edits`` is ``(method, path relative
    to torch_spyre/_inductor, line)``. The call is then performed. ``append`` and
    reads are not recorded.
    """

    _EDITS = (
        "insert",
        "remove",
        "pop",
        "extend",
        "clear",
        "sort",
        "reverse",
        "__setitem__",
        "__delitem__",
        "__iadd__",
    )

    def __init__(self, *args):
        super().__init__(*args)
        self.edits: list[tuple[str, str, int]] = []

    def _record(self, method):
        import sys

        frame = sys._getframe(2)
        module = frame.f_globals.get("__name__", "")
        if not module.startswith("torch_spyre._inductor.") or (
            module == "torch_spyre._inductor.loop_node"
        ):
            return
        path = Path(frame.f_code.co_filename)
        try:
            where = str(path.resolve().relative_to(_INDUCTOR_DIR))
        except ValueError:
            where = str(path)
        self.edits.append((method, where, frame.f_lineno))


def _recording(method):
    base = getattr(list, method)

    def edit(self, *args, **kwargs):
        self._record(method)
        result = base(self, *args, **kwargs)
        return self if method == "__iadd__" else result

    edit.__name__ = method
    return edit


for _method in EditRecordingList._EDITS:
    setattr(EditRecordingList, _method, _recording(_method))
del _method


@contextmanager
def record_raw_edits():
    """Record raw edits of ``graph.operations`` during pre-scheduling.

    At the entry of each ``CustomPreSchedulingPasses`` call ``graph.operations``
    becomes an :class:`EditRecordingList` of its contents. Yields a list that
    collects every such list's ``edits``. Fails if a pass rebinds
    ``graph.operations`` to another list (later edits would go unrecorded) or if
    the pipeline never runs (nothing was checked).
    """
    from torch_spyre._inductor import passes

    edits: list[tuple[str, str, int]] = []
    calls = 0
    original = passes.CustomPreSchedulingPasses.__call__

    def call(self, graph):
        nonlocal calls
        calls += 1
        recorded = EditRecordingList(graph.operations)
        graph.operations = recorded
        try:
            result = original(self, graph)
        finally:
            edits.extend(recorded.edits)
        assert graph.operations is recorded, (
            "a pre-scheduling pass rebound graph.operations, so its later edits "
            "went unrecorded"
        )
        return result

    with mock_patch.object(passes.CustomPreSchedulingPasses, "__call__", call):
        yield edits
    assert calls, "CustomPreSchedulingPasses never ran: no edit was checked"
