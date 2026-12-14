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

import copy
import dataclasses
import functools
import torch_spyre
import os
import sys
from typing import Optional

import pytest
import regex as re
import torch
from torch._inductor.exc import InductorError
from torch.utils import _pytree as pytree

from torch._dynamo.testing import make_test_cls_with_patches

import unittest
from utils_inductor import (
    DEVICE,
    _compile_and_run,
    _expect_raise_test,
    _safe_test_name,
    compare_with_cpu,
)

_test_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(_test_dir)

import inductor.test_inductor_ops  # noqa: E402
from inductor.test_inductor_ops import (  # noqa: E402
    _arch_needs_fp32_proxy_cpu_ref,
    _build_fp32_proxy_cpu_refs,
    _dlfloat16_saturating_ref,
    _is_test_large_matmul_fp32_proxy_shape,
)

tests_lx_planning_run_skips: bool = (
    os.environ.get("TEST_LX_PLANNING_RUN_SKIPS", "1") == "1"
)

# By default, only run one representative test per (prefix, op) cell of
# TestOps.PARAMS plus all non-parameterized methods. Set this to "1" to
# wrap every generated test — useful for thorough triage, skip-list
# maintenance, and CI but slow for everyday dev workflow.
tests_lx_planning_full: bool = os.environ.get("TEST_LX_PLANNING_FULL", "1") == "1"


def make_lx_planning_class(cls):
    return make_test_cls_with_patches(
        cls,
        "LxPlanning",
        "",
        (torch_spyre._inductor.config, "lx_planning", True),
        (torch_spyre._inductor.config, "allow_all_ops_in_lx_planning", True),
        (torch_spyre._inductor.config, "sencores", 32),
        (torch_spyre._inductor.config, "co_optimizing_lx_planning", True),
    )


def _copy_inherited_methods(src, dst, attrs):
    for attr in attrs:
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))


def _canonical_test_names(test_cls):
    """Pick one representative test name per (prefix, op) cell of
    ``test_cls.PARAMS``, plus all non-parameterized test methods.

    For a PARAMS entry with an ``ops_dict``, every op gets one shape (the
    first ``param_sets`` case that is not in ``expect_fail`` or ``expect_raise``
    for that op); without an ``ops_dict``, only the first such case is emitted.
    Neither kind of case is ever copied (see ``_copy_canonical_tests``), so it
    cannot be the representative.
    """
    params = getattr(test_cls, "PARAMS", {})
    canonical = set()
    parameterized_prefixes = []
    for (prefix, _base_func_name), cases in params.items():
        param_sets = cases.get("param_sets", {})
        if not param_sets:
            continue
        parameterized_prefixes.append(prefix)
        # expect_fail and expect_raise cases are not copied either.
        expect_fail = set(cases.get("expect_fail", [])) | set(
            cases.get("expect_raise", {})
        )
        ops_dict = cases.get("ops_dict")
        if ops_dict:
            for op_name in ops_dict:
                case = next(
                    (
                        c
                        for c in param_sets
                        if c not in expect_fail and f"{op_name}_{c}" not in expect_fail
                    ),
                    None,
                )
                if case is not None:
                    canonical.add(_safe_test_name(f"{prefix}_{op_name}_{case}"))
        else:
            case = next((c for c in param_sets if c not in expect_fail), None)
            if case is not None:
                canonical.add(_safe_test_name(f"{prefix}_{case}"))
    for name in vars(test_cls):
        if name.startswith("test_") and not any(
            name.startswith(p + "_") for p in parameterized_prefixes
        ):
            canonical.add(name)
    return canonical


@dataclasses.dataclass(frozen=True)
class _LxKnownFailure:
    """A copy that fails although its base ``TestOps`` test passes.

    The failure comes from the second op the wrap appends or from LX planning, so
    it is declared here rather than in ``TestOps.PARAMS``. ``pattern`` is a regex
    matched in full against the copy's name, suffix included. Give exactly one of:

    - ``match``: the copy must raise an exception whose message contains this text
      (a rejection, asserted like ``expect_raise``). ``reason`` says what is not
      supported and cites the issue to make the copy a positive test again.
    - ``raises``: the copy is a strict xfail that must fail with this exception
      type. ``reason`` describes the failure today and cites an open issue.
    """

    pattern: str
    reason: str
    match: Optional[str] = None
    raises: Optional[type] = None

    def __post_init__(self):
        assert (self.match is None) != (self.raises is None), (
            f"{self.pattern}: give exactly one of match and raises"
        )


_LX_KNOWN_FAILURES = (
    _LxKnownFailure(
        r"test_transpose_2d_large_dim_0_[12](_nopad)?_lx_planning_(pointwise|reduction)",
        "TODO(#6941): the second op materializes the 384.5 MB transpose, whose "
        "per-core span exceeds the 256 MB limit",
        match="per-core tensor span",
    ),
    _LxKnownFailure(
        r"test_conv2d_mistral_model_lx_planning_(pointwise|reduction)",
        "TODO(#6941): the second op over the 384 MB conv output exceeds the 256 MB "
        "per-core span limit",
        match="per-core tensor span",
    ),
    _LxKnownFailure(
        r"test_flatten_3d_noncontig_(full_lx_planning_pointwise"
        r"|partial_lx_planning_(pointwise|reduction))",
        "TODO(#6940): flatten of a permuted tensor gives a sub-stick stick "
        "expression, Mod(d, 3)",
        match="Unexpected stick expression Mod(",
    ),
    _LxKnownFailure(
        r"test_unbind_1d_dim0_lx_planning_(pointwise|reduction)",
        "TODO(#6939): the 0-d results of unbind on a 1-D tensor have no supported "
        "output layout for the second op",
        match="no supported output layout found",
    ),
    _LxKnownFailure(
        r"test_flatten_(2d_full|3d_full|3d_mixed_dims|3d_neg_full|3d_noncontig_full"
        r"|4d_full|4d_large_full)_lx_planning_reduction",
        "#6938: the sum over the flattened tensor splits more than one reduction dim "
        "across cores, which dbo-opt rejects",
        raises=InductorError,
    ),
    _LxKnownFailure(
        r"test_unbind_(2d_dim1|2d_dimneg1|3d_dim2|3d_dimneg1|4d_dim3)"
        r"_lx_planning_(pointwise|reduction)",
        "#6435: assert device_dim is not None in _pad_restickify_output for the "
        "second op on a size-1 trailing slice",
        raises=InductorError,
    ),
    _LxKnownFailure(
        r"test_log_log_zero_val_lx_planning_(pointwise|reduction)",
        "#6054: log(0) = -inf, and the wrap's -inf + -inf gives NaN on the device",
        raises=AssertionError,
    ),
    _LxKnownFailure(
        r"test_log1p_fp16_log1p_special_fp16_lx_planning_pointwise",
        "#5190: log1p(-1) = -inf, and the wrap's -inf + -inf gives NaN on the device",
        raises=AssertionError,
    ),
    _LxKnownFailure(
        r"test_t_2d_contiguous_4096x49280_lx_planning_reduction",
        "#5719: a column of the sum(dim=0) wrap nearly cancels, so its DLFloat16 "
        "accumulation error exceeds atol 1.0",
        raises=AssertionError,
    ),
    _LxKnownFailure(
        r"test_(to_dtype|round_trip_to_dtype_copy)_float32_to_float16_100"
        r"_lx_planning_reduction",
        "TODO(#4014): the wrap sums the FP32_TO_DL16 result over an unaligned "
        "100-element stick, which is rejected until #4014 lands",
        match="sum over a stick dim of 100 elements of a FP32_TO_DL16 input",
    ),
)

_used_lx_known_failures: set = set()


def _lx_known_failure(copy_name):
    """Return the first ``_LX_KNOWN_FAILURES`` entry that matches ``copy_name``."""
    for entry in _LX_KNOWN_FAILURES:
        if re.fullmatch(entry.pattern, copy_name):
            _used_lx_known_failures.add(entry.pattern)
            return entry
    return None


def _apply_lx_known_failure(test, copy_name):
    entry = _lx_known_failure(copy_name)
    if entry is None:
        return test
    if entry.match is not None:
        return _expect_raise_test(test, re.escape(entry.match))
    return pytest.mark.xfail(raises=entry.raises, strict=True, reason=entry.reason)(
        test
    )


def _check_lx_known_failures_used():
    """Fail if an ``_LX_KNOWN_FAILURES`` entry matched no copy (typo or stale)."""
    unused = [
        e.pattern
        for e in _LX_KNOWN_FAILURES
        if e.pattern not in _used_lx_known_failures
    ]
    assert not unused, f"_LX_KNOWN_FAILURES entries match no copied test: {unused}"


def _has_xfail_mark(fn):
    return any(m.name == "xfail" for m in getattr(fn, "pytestmark", []))


def _copy_canonical_tests(
    src_cls, dst_cls, suffix, test_failures, inherited_test_attributes
):
    """Copy test methods from ``src_cls`` into ``dst_cls`` with ``_{suffix}``
    appended to each name. Unless ``TEST_LX_PLANNING_FULL`` is set, restrict
    to the canonical subset derived from ``TestOps.PARAMS``.

    A test that asserts a rejection (``expect_raise``, tagged ``_expects_raise``)
    is not copied either: it says nothing about LX planning, and the wrap would
    only change which op raises.

    A test marked xfail in ``src_cls`` is not copied. It fails for a reason
    unrelated to LX planning (an unsupported op, wrong values), and the wrap can
    hide or change that failure: the reduction wrap's atol floor and dim-0 sum
    pass some of them, so a copy would not reliably fail. A copy that fails although
    its base test passes is declared in ``_LX_KNOWN_FAILURES``."""
    keep = (
        None
        if tests_lx_planning_full
        else _canonical_test_names(inductor.test_inductor_ops.TestOps)
    )
    for name, value in src_cls.__dict__.items():
        if not name.startswith("test_"):
            continue
        if _has_xfail_mark(value) or getattr(value, "_expects_raise", False):
            continue
        if keep is not None and name not in keep:
            continue

        @functools.wraps(value)
        def new_test(self, value=value):
            return value(self)

        new_test.__dict__ = copy.deepcopy(value.__dict__)
        if test_failures and name in test_failures:
            new_test = unittest.skip("Skipped!")(new_test)
        copy_name = f"{name}_{suffix}"
        new_test = _apply_lx_known_failure(new_test, copy_name)
        setattr(dst_cls, copy_name, new_test)
    _copy_inherited_methods(src_cls, dst_cls, inherited_test_attributes)


INHERITED_TEST_ATTRIBUTES = [
    "is_dtype_supported",
    "_run_clamp_cpu",
    # Shared body for the direct-path conv3d cases; the im2col conv3d and gate
    # tests are self-contained, but test_conv3d_via_conv2d_base delegates here.
    "_run_conv3d_via_conv2d",
    "_assert_conversion_on_device",
    # Shared body of the index_reduce cases.
    "_index_reduce_all_modes",
]

POINTWISE_TEST_FAILURES = []
REDUCTION_TEST_FAILURES = []


class _LxPlanningTwoOpTestBase(unittest.TestCase):
    """Shared scaffolding for LX-planning two-op tests.

    Subclasses implement ``wrap(fn)`` to append a second op (pointwise,
    reduction, ...) onto the result of each upstream op test.
    """

    # Floor on the compiled-vs-CPU absolute tolerance for this wrap. The
    # pointwise-addition wrap (x + x) is exact and per-element sensitive, so it
    # stays strict (0.0 floor) and is the authoritative coherence signal. A
    # cross-core reduction wrap (e.g. sum) accumulates in fp16 across up to 32
    # cores, whose partial-sum order differs from the CPU reference and produces
    # sparse order/cancellation noise (empirically <~0.8 abs on a handful of
    # elements, sometimes flaky run-to-run) that the strict 0.1 atol wrongly
    # flags. Subclasses with such a wrap raise this floor; wholesale coherence
    # bugs (orders of magnitude larger) still fail.
    _wrap_atol_floor: float = 0.0
    # Floor on the relative tolerance, for the same wraps. The device sums fp16
    # in DLFloat16, whose step is ~0.2% of the running sum, so the error grows
    # with the sum and an absolute floor alone cannot cover a large one. It also
    # keeps a base test's exact compare (rtol=0), meant for its own op, from
    # being applied to the wrap's accumulation.
    # TODO: the error scales with the sum of the magnitudes summed, not with the
    # result, so a cancelling column still fails; replace both floors with a
    # per-element bound (#5719).
    _wrap_rtol_floor: float = 0.0

    def setUp(self):
        super().setUp()
        torch.manual_seed(0xAFFE)

    def wrap(self, fn):
        raise NotImplementedError

    def wrap_dlfloat16_reference(self, result):
        raise NotImplementedError

    def compare_with_cpu(self, fn, *args, dlfloat16_reference=None, **kwargs):
        # TODO(#6097): this suite meant to assert that a buffer is placed at LX
        # offset 0 (FileCheck().check("{lx: 0}")). That check never ran, because
        # compare_with_cpu did not call source_check (#6094), and it matches
        # nothing: the code contains 'lx': 0. With that pattern about a fifth of a
        # sample still fails. Passing no source_check keeps what the suite does
        # today until #6097 decides what to assert.
        kwargs["cpu_compile"] = False
        if dlfloat16_reference is not None:
            kwargs["cpu_eager_result"] = self.wrap_dlfloat16_reference(
                _dlfloat16_saturating_ref(dlfloat16_reference)
            ).to(torch.float16)
        if self._wrap_atol_floor:
            kwargs["atol"] = max(kwargs.get("atol") or 0.0, self._wrap_atol_floor)
        # Only an rtol the base test passes is raised; without one, the
        # comparison's own default applies.
        if self._wrap_rtol_floor and "rtol" in kwargs:
            kwargs["rtol"] = max(kwargs["rtol"] or 0.0, self._wrap_rtol_floor)

        # Large matmul on s390x/ppc64: live fp16 CPU GEMM inside wrap(fn) is slow.
        # Build fp32→fp16 proxy gold through the same wrap as Spyre (matmul-only
        # refs for TestOps are built in test_mm_relaxed behind compare_with_cpu guard).
        if (
            kwargs.get("cpu_eager_result") is None
            and len(args) >= 2
            and isinstance(args[0], torch.Tensor)
            and isinstance(args[1], torch.Tensor)
            and _arch_needs_fp32_proxy_cpu_ref()
            and _is_test_large_matmul_fp32_proxy_shape(args[0], args[1])
        ):
            kwargs.update(
                _build_fp32_proxy_cpu_refs(fn, args[0], args[1], wrap=self.wrap)
            )

        return compare_with_cpu(self.wrap(fn), *args, **kwargs)

    def compare_values_and_indices(self, fn, x, ref=None):
        """``TestOps.compare_values_and_indices`` with the wrap appended.

        The wrap changes the fp16 values only. The int64 indices pass through it
        and are still compared exactly. ``ref`` is the reference ``(values,
        indices)`` of the unwrapped ``fn``, with fp64 values, as in ``TestOps``.
        The wrap runs on the fp64 values before they are cast, so that an
        overflow in the appended op happens in DLFloat16 range, as on the device.
        """
        wrapped = self.wrap(fn)
        if ref is None:
            ref_values, ref_indices = wrapped(x)
        else:
            ref_values = self.wrap_dlfloat16_reference(ref[0])
            ref_indices = ref[1]
        # Compiled only, unlike TestOps.compare_values_and_indices. LX planning
        # assigns scratchpad buffers across the ops of one compiled graph, and an
        # eager call dispatches each op separately, so the wrap's appended op
        # would not share a graph with the sort or topk. An eager run would repeat
        # what TestOps already checks and exercise no LX planning.
        values, indices = _compile_and_run(wrapped, [x], DEVICE)
        torch.testing.assert_close(
            values,
            ref_values.to(values.dtype),
            atol=max(0.1, self._wrap_atol_floor),
            rtol=max(0.1, self._wrap_rtol_floor),
            equal_nan=True,
        )
        torch.testing.assert_close(indices, ref_indices, atol=0, rtol=0)

    def compare(
        self,
        fn,
        *args,
        atol=0.0,
        rtol=0.0,
        cpu_atol=0.1,
        cpu_rtol=0.1,
        needs_device=False,
    ):
        return compare_with_cpu(
            self.wrap(fn),
            *args,
            atol=max(cpu_atol, self._wrap_atol_floor),
            rtol=max(cpu_rtol, self._wrap_rtol_floor),
            needs_device=needs_device,
            cpu_compile=False,
        )


class LxPlanningTwoOpPointwiseAdditionTest(_LxPlanningTwoOpTestBase):
    def wrap_dlfloat16_reference(self, result):
        # Check the addition before dividing: the final mathematical result
        # can fit even though the intermediate addition overflows to NINF.
        return _dlfloat16_saturating_ref(result + result) / 2

    def wrap(self, fn):
        @functools.wraps(fn)
        def make_seq_of_ops(*fn_args, **fn_kwargs):
            result = fn(*fn_args, **fn_kwargs)
            return pytree.tree_map(
                lambda x: (
                    (x + x) / 2
                    if isinstance(x, torch.Tensor) and x.dtype == torch.float16
                    else x
                ),
                result,
            )

        return make_seq_of_ops


_copy_canonical_tests(
    make_lx_planning_class(inductor.test_inductor_ops.TestOps),
    LxPlanningTwoOpPointwiseAdditionTest,
    "lx_planning_pointwise",
    POINTWISE_TEST_FAILURES if not tests_lx_planning_run_skips else None,
    INHERITED_TEST_ATTRIBUTES,
)


REDUCTION_TEST_FAILURES = []


class LxPlanningTwoOpReductionTest(_LxPlanningTwoOpTestBase):
    # The sum-reduction wrap accumulates in fp16 across cores; allow for the
    # resulting order/cancellation noise (see _wrap_atol_floor and
    # _wrap_rtol_floor).
    _wrap_atol_floor = 1.0
    _wrap_rtol_floor = 0.1

    def wrap_dlfloat16_reference(self, result):
        # These references contain same-sign values, so a sum cannot overflow
        # transiently and then return to range through cancellation.
        return _dlfloat16_saturating_ref(torch.sum(result, dim=0))

    def wrap(self, fn):
        @functools.wraps(fn)
        def make_seq_of_ops(*fn_args, **fn_kwargs):
            result = fn(*fn_args, **fn_kwargs)
            return pytree.tree_map(
                lambda x: (
                    torch.sum(x, dim=0)
                    if isinstance(x, torch.Tensor) and x.dtype == torch.float16
                    else x
                ),
                result,
            )

        return make_seq_of_ops


_copy_canonical_tests(
    make_lx_planning_class(inductor.test_inductor_ops.TestOps),
    LxPlanningTwoOpReductionTest,
    "lx_planning_reduction",
    REDUCTION_TEST_FAILURES if not tests_lx_planning_run_skips else None,
    INHERITED_TEST_ATTRIBUTES,
)

if tests_lx_planning_full:
    # Only the full suite copies every case, so only it can tell a stale entry.
    _check_lx_known_failures_used()
