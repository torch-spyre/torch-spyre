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

"""Dynamic batch module tests, torch.compile path.

One parametrized test per distinct module in batch_dim_module_level_common.CASES, each
run under a declared dynamic batch dimension at the minimum, the maximum and five
intermediate sizes, with a single compiled graph. Missing features are asserted with
pytest.raises (reject=) and tracked failures are strict xfails. See the common module
for the case rules and tolerances. The eager path is in
test_batch_dim_module_level_eager.py.
"""

import pytest
import torch
from torch._dynamo.utils import counters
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
    cpu_reference,
    runtime_sizes,
    traced_module,
    _to_cpu_f32,
)


# ---------------------------------------------------------------------------
# Test Functions
# ---------------------------------------------------------------------------


def _case_param(case: Case):
    """Format pytest parameter with xfail mark if tracked by an open issue."""
    marks = []
    if case.skip_reason:
        marks.append(pytest.mark.skip(reason=case.skip_reason))
    if case.xfail_reason:
        reason, raises = case.xfail_reason
        marks.append(pytest.mark.xfail(strict=True, raises=raises, reason=reason))
    return pytest.param(case, id=case.name, marks=marks)


def _run_compiled(case: Case):
    """Run dynamic batch module test across min, max and 5 intermediate runtime sizes."""
    counters.clear()

    dyn_cpu, static_cpu = case.make_inputs(case.hi)
    assert all(t.dim() >= 2 for t in dyn_cpu), (
        f"{case.name}: declared dimension cannot be on a 1-D tensor"
    )

    spec = {"min": case.lo, "max": case.hi, "granularity": case.tile}
    static = [t.to(DEVICE_NAME) for t in static_cpu]

    fn = torch.compile(traced_module(case), backend="inductor", fullgraph=True)

    reference = cpu_reference(case)

    def _f32_cast(t):
        if case.ref_native_dtype:
            return t
        return t.float() if isinstance(t, torch.Tensor) and t.is_floating_point() else t

    for rows in runtime_sizes(case.lo, case.hi, case.tile):
        # Transfer a fresh tensor per size with the same declaration instead of
        # resize_ on one tensor: rows regained by a resize_ are undefined (stale
        # tail), and a device copy_ would add a graph to unique_graphs.
        dyn = [t[:rows].to(DEVICE_NAME, dynamic={0: spec}) for t in dyn_cpu]

        out = _to_cpu_f32(fn(*dyn, *static))
        cpu_args = [_f32_cast(t[:rows]) for t in dyn_cpu] + [
            _f32_cast(t) for t in static_cpu
        ]
        ref = reference(*cpu_args)

        compare_with_cpu(
            reference,
            *cpu_args,
            atol=atol_for(case.op, case.dtype, ref),
            rtol=case.tol,
            target=out,
            run_eager=False,
            cpu_compile=False,
            cpu_eager_result=ref,
        )

    assert counters["stats"]["unique_graphs"] == 1, (
        f"{case.name}: a runtime size caused an unexpected graph recompile"
    )


@pytest.mark.parametrize("case", [_case_param(c) for c in CASES if c.reject is None])
def test_dynamic_batch_modules_compile(case: Case):
    _run_compiled(case)


@expects_raise
@pytest.mark.parametrize(
    "case", [pytest.param(c, id=c.name) for c in CASES if c.reject is not None]
)
def test_dynamic_batch_modules_rejected_compile(case: Case):
    """A missing feature fails with a stable error: assert it, do not xfail it.

    TODO: when the issue is fixed, the case must become a positive test.
    """
    assert case.reject is not None
    _issue, match = case.reject
    with pytest.raises(InductorError, match=match):
        _run_compiled(case)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
