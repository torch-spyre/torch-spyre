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

"""Dynamic batch module tests, eager path.

The same cases as test_batch_dim_module_level_compile.py, run eagerly on Spyre at the
minimum, a tile-aligned middle size and the maximum, against a CPU reference. Cases the
eager path rejects with a stable error are asserted with pytest.raises (EAGER_REJECT).
See the common module for the case rules and tolerances.
"""

import pytest
import torch
from torch._inductor.exc import InductorError
from torch_spyre.constants import DEVICE_NAME
from inductor.utils_inductor import (  # type: ignore[attr-defined]
    compare_with_cpu,
    expects_raise,
)

from batch_dim_module_level_common import (
    CASES,
    Case,
    atol_for,
    cleanup_test_memory,  # noqa: F401  (autouse fixture, applies to this module)
    _to_cpu_f32,
)


# ---------------------------------------------------------------------------
# Test Functions
# ---------------------------------------------------------------------------


# Eager rejections with a stable error: case name -> (exceptions, issue, message regex).
# Asserted with pytest.raises(match=...) in test_dynamic_batch_modules_rejected_eager,
# not xfailed. TODO: when the feature lands, the case must become a positive eager test.
# The conv-containing YOLO modules run in fp32 (the same dtype as the compiled test).
# The first failing op in every one of them, at every eager size, is the fp32 conv
# matmul, which lowers to a batchmatmul that Spyre rejects (#5779), before any
# batch_norm is reached.
_EAGER_CONV_REJECT = (
    InductorError,
    "#5779",
    r"batchmatmul on DataFormats\.IEEE_FP32",
)
EAGER_REJECT = {
    "yolo26_BatchNorm2d": (
        NotImplementedError,
        "#1889",
        r"aten::native_batch_norm",
    ),
    "yolo26_MaxPool2d": (
        NotImplementedError,
        "#6790",
        r"aten::max_pool2d_with_indices",
    ),
    "yolo26_Upsample": (
        NotImplementedError,
        "#6789",
        r"aten::upsample_nearest2d",
    ),
    # reshape(9, -1, C) of the row axis: only rows % 9 == 0 (576, the one such size in
    # [128, 1024]) compiles. The eager sizes 128 and 1024 raise Mod(k*c2, 9).
    "gemma4_vision_pool_proj": (
        InductorError,
        "#1353",
        r"Unsupported modular coordinate expression Mod\(\d+\*c2, 9\)",
    ),
    "fp8_linear": (
        InductorError,
        "#5779",
        r"batchmatmul on DataFormats\.IEEE_FP32",
    ),
    **{
        name: _EAGER_CONV_REJECT
        for name in (
            "yolo26_Conv",
            "yolo26_Conv2d",
            "yolo26_Bottleneck",
            "yolo26_C3k2",
            "yolo26_C3k",
            "yolo26_Sequential",
            "yolo26_SPPF",
        )
    },
}


def _eager_case_param(case: Case):
    """Apply eager-only xfails for known eager wrong-value / compiler bugs."""
    marks = []
    if case.name == "granite_vision_siglip_encoder_layer":
        marks.append(
            pytest.mark.xfail(
                strict=True,
                raises=InductorError,
                reason="#6659: eager F.pad of a transposed 72-wide-head view raises Unsupported: Unexpected stick expression Mod(72*d1 + d3, 64)",
            )
        )
    return pytest.param(case, id=case.name, marks=marks)


# Expensive eager cases run at the minimum size only.
_EAGER_MIN_ONLY = {"bert_sdpa_rectangular", "yolo26_C3k", "yolo26_Sequential"}


def _eager_sizes(case: Case) -> list[int]:
    """Return the eager sizes: min, a tile-aligned middle size, and max."""
    if case.name in _EAGER_MIN_ONLY:
        return [case.lo]
    mid = case.lo + ((case.hi - case.lo) // case.tile // 2) * case.tile
    return [case.lo, mid, case.hi]


def _run_eager(case: Case):
    """Run each module eagerly at min, a middle size, and max, against a CPU reference."""
    dyn_cpu, static_cpu = case.make_inputs(case.hi)

    assert all(t.dim() >= 2 for t in dyn_cpu), (
        f"{case.name}: declared dimension cannot be on a 1-D tensor"
    )

    spec = {"min": case.lo, "max": case.hi, "granularity": case.tile}
    static = [t.to(DEVICE_NAME) for t in static_cpu]

    reference_body = case.cpu_body if case.cpu_body is not None else case.body

    def eager_reference(*args):
        eager_dyn, eager_static = args[: case.n_dyn], args[case.n_dyn :]
        if case.n_carry:
            carry = tuple(eager_static[: case.n_carry])
            invariants = eager_static[case.n_carry :]
            result = reference_body(carry, *eager_dyn, *invariants)
        else:
            result = reference_body(*args)
        return _to_cpu_f32(result)

    def _f32_cast(t):
        if case.ref_native_dtype:
            return t
        return t.float() if isinstance(t, torch.Tensor) and t.is_floating_point() else t

    for rows in _eager_sizes(case):
        # A fresh transfer per size with the same declaration: rows regained by a
        # resize_ would be an undefined stale tail.
        dyn = [t[:rows].to(DEVICE_NAME, dynamic={0: spec}) for t in dyn_cpu]
        with torch.no_grad():
            if case.n_carry:
                carry = tuple(static[: case.n_carry])
                invariants = static[case.n_carry :]
                out = case.body(carry, *dyn, *invariants)
            else:
                out = case.body(*dyn, *static)

        cpu_args = [_f32_cast(t[:rows]) for t in dyn_cpu] + [
            _f32_cast(t) for t in static_cpu
        ]
        ref = eager_reference(*cpu_args)
        compare_with_cpu(
            eager_reference,
            *cpu_args,
            atol=atol_for(case.op, case.dtype, ref),
            rtol=case.tol,
            target=_to_cpu_f32(out),
            run_eager=False,
            cpu_compile=False,
            cpu_eager_result=ref,
        )


@pytest.mark.parametrize(
    "case", [_eager_case_param(c) for c in CASES if c.name not in EAGER_REJECT]
)
def test_dynamic_batch_modules_eager(case: Case):
    _run_eager(case)


@expects_raise
@pytest.mark.parametrize(
    "case", [pytest.param(c, id=c.name) for c in CASES if c.name in EAGER_REJECT]
)
def test_dynamic_batch_modules_rejected_eager(case: Case):
    """A missing eager feature fails with a stable error: assert it, do not xfail it.

    TODO: when the issue is fixed, the case must become a positive test.
    """
    raises, _issue, match = EAGER_REJECT[case.name]
    with pytest.raises(raises, match=match):
        _run_eager(case)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
