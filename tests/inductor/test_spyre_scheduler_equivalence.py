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


"""``SpyreScheduler`` (``SPYRE_SCHEDULER=1``) against the patched stock
scheduler on the device.

Each case compiles once per path. The generated code must be the same up to
what differs between two compiles of one graph (LX and HBM-pool offsets, a
carry's ``id()``), the loop tree the node passes see must be the same, and the
answers must agree with each other and with the CPU. The DCE cases are the
graphs on which upstream dead-node elimination (with the ``has_side_effects``
patch) removed something; ``SpyreScheduler``'s own elimination must remove the
same buffers and operations.

No collective case: ``test_collective_kernels.py`` checks codegen on hand-built
nodes and has no single-process compiled graph to reuse.
"""

import contextlib
import difflib
import os
import sys
from unittest import mock

import pytest
import regex as re
import torch
import torch.nn.functional as F
from torch._inductor.scheduler import Scheduler
from torch._inductor.virtualized import V

sys.path.insert(0, os.path.dirname(__file__))

import test_fallback_kernel  # noqa: F401  registers the test_fk_* custom ops
from test_loop_scheduler_review import (
    _CASES,
    _assert_matches_cpu,
    _compile,
    _deterministic_algorithms,
    _mask,
)
from test_active_count_e2e import C as _AC_C
from test_active_count_e2e import G as _AC_G
from test_active_count_e2e import _count_rows, _flat, _nested
from test_moe_gemma4 import DECODE_T, EXPERTS, HIDDEN, K8, _hf_dispatch

from torch_spyre._inductor import config
from torch_spyre.constants import DEVICE_NAME

_HBM = re.compile(r"('hbm_pool':\s*)\d+")
_AOT_ID = re.compile(r"(# AOT ID: \[')\d+")


def _masked(code: str) -> str:
    """``_mask`` plus HBM-pool offsets, which the planner may place differently,
    and the AOT ID, a per-process compile counter."""
    return _AOT_ID.sub(r"\g<1>N", _HBM.sub(r"\g<1>N", _mask(code)))


def _pointwise_reduction(x):
    return (x * 2).sum(-1) + 1


def _void_inplace(x):
    """``test_void_inplace_compiles``: an extern with no Spyre lowering."""
    out = torch.zeros_like(x)
    torch.ops.test_fk_s3.inplace_add(x, out)
    return out + 1.0


def _cpu_roundtrip(x):
    """``TestTracedDeviceCopy.test_cpu_slice_roundtrip_compiles``: Spyre and
    CPU nodes in one schedule."""
    x_cpu = x.to("cpu")
    d = x_cpu.shape[-1] // 2
    x1 = x_cpu[..., :d].to(DEVICE_NAME)
    x2 = x_cpu[..., d:].to(DEVICE_NAME)
    return F.silu(x1) * x2


def _cpu_roundtrip_reference(x):
    """``_cpu_roundtrip`` with every op on the CPU."""
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]


def _inplace_arg(x):
    """``test_inplace_arg_keeps_dtype``: a fallback mutating a graph input."""
    residual = x.clone()
    torch.ops.test_fk_pool.norm_inplace(x, residual)
    x = residual + x
    residual = x.clone()
    torch.ops.test_fk_pool.norm_inplace(x, residual)
    return residual + x


def _f16(*shape):
    def make():
        torch.manual_seed(0)
        return (torch.randn(*shape, dtype=torch.float16),)

    return make


def _active_count_args(counts, trips):
    def make():
        torch.manual_seed(0)
        x = torch.randn(len(counts) * trips * _AC_G, _AC_C)
        return x, _count_rows(counts)

    return make


def _ran(trips):
    """``out`` with the tiles past the count (clamped to [1, trips]) zeroed: the
    loop never writes them, so they hold whatever the allocation held, which
    ``test_active_count_e2e`` does not check either."""

    def defined(out, x, cnt):
        groups = cnt.shape[0]
        kept = torch.zeros_like(out).view(groups, trips, _AC_G, _AC_C)
        tiles = out.view(groups, trips, _AC_G, _AC_C)
        for g in range(groups):
            ran = min(max(int(cnt[g, 0].abs()), 1), trips)
            kept[g, :ran] = tiles[g, :ran]
        return kept.view_as(out)

    return defined


def _active_count_reference(trips):
    """``test_active_count_e2e``'s tiles: each run tile is ``x + 1``."""

    def reference(x, cnt):
        return _ran(trips)(x + 1, x, cnt)

    return reference


_EXTRA = {
    "pointwise_reduction": (_pointwise_reduction, _f16(64, 128), None),
    "extern_fallback": (_void_inplace, lambda: (torch.full((4,), 5.0).half(),), None),
    "cpu_roundtrip": (_cpu_roundtrip, _f16(16, 256), None),
    # A device-read trip count written in the graph and read only by the loop:
    # SpyreScheduler orders it as a StarDep on the loop's first leaf.
    "active_count_flat": (_flat, _active_count_args([3], 16), None),
    "active_count_nested": (_nested(32), _active_count_args([1, 4, 32], 32), None),
}

# The CPU reference of a case whose fn names the device or runs a device loop.
_REFERENCE = {
    "cpu_roundtrip": _cpu_roundtrip_reference,
    "active_count_flat": _active_count_reference(16),
    "active_count_nested": _active_count_reference(32),
}

# What of the output is defined, for a case that leaves part of it unwritten.
_DEFINED = {"active_count_flat": _ran(16), "active_count_nested": _ran(32)}


@pytest.mark.parametrize("case", list(_CASES) + list(_EXTRA))
def test_same_code_structure_and_answer(case):
    fn, make_args, extra = {**_CASES, **_EXTRA}[case]
    args = make_args()
    with config.patch(spyre_scheduler=False):
        old = _compile(fn, args, extra)
    with config.patch(spyre_scheduler=True):
        new = _compile(fn, args, extra)
    old_code, new_code = _masked(old["code"]), _masked(new["code"])
    assert new_code == old_code, "\n".join(
        difflib.unified_diff(
            old_code.splitlines(), new_code.splitlines(), "patched", "spyre", n=1
        )
    )
    assert new["pre_fusion"] == old["pre_fusion"]
    assert new["scheduler_loops"] == old["scheduler_loops"]
    defined = _DEFINED.get(case, lambda out, *args: out)
    new_out, old_out = defined(new["out"], *args), defined(old["out"], *args)
    torch.testing.assert_close(new_out, old_out)
    _assert_matches_cpu(_REFERENCE.get(case, fn), args, new_out)


def _sort_dispatch_args(T):
    def make():
        torch.manual_seed(0)
        hidden = torch.randn(T, HIDDEN, dtype=torch.bfloat16)
        weights = torch.rand(T, K8)
        ids = (torch.arange(T * K8) * 37 % EXPERTS).reshape(T, K8)
        return hidden, weights, ids

    return make


# sort_dispatch at T=12 is not here: it removes nothing at the scheduler and then
# fails in codegen (restickify, #4327), so it cannot tell the two DCEs apart.
_DCE_CASES = {
    "sort_dispatch_decode1": (_hf_dispatch, _sort_dispatch_args(DECODE_T)),
    "void_inplace_fallback": (_void_inplace, lambda: (torch.full((4,), 5.0).half(),)),
    "inplace_arg_keeps_dtype": (_inplace_arg, _f16(16, 4096)),
}


def _removed_at_last_usage(fn, args) -> tuple[list, type | None]:
    """The removed operations and buffers of every scheduler built for the
    compile, read as ``compute_last_usage`` is entered (both paths call it
    last), and the type of the exception the compile raised, if any."""
    seen: list = []
    original = Scheduler.compute_last_usage

    def record(self):
        seen.append(
            (
                sorted(V.graph.removed_operations),
                sorted(V.graph.removed_buffers),
            )
        )
        return original(self)

    raised = None
    torch._dynamo.reset()
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(Scheduler, "compute_last_usage", record))
        stack.enter_context(torch._inductor.config.patch(force_disable_caches=True))
        stack.enter_context(_deterministic_algorithms())
        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
        try:
            compiled(*[a.to(DEVICE_NAME) for a in args])
        except Exception as e:  # noqa: BLE001  compared across the two paths
            raised = type(e)
    return seen, raised


@pytest.mark.parametrize("case", list(_DCE_CASES))
def test_same_removed_buffers_and_operations(case):
    fn, make_args = _DCE_CASES[case]
    with config.patch(spyre_scheduler=False):
        old, old_raised = _removed_at_last_usage(fn, make_args())
    with config.patch(spyre_scheduler=True):
        new, new_raised = _removed_at_last_usage(fn, make_args())
    assert new_raised is old_raised
    assert old, "no scheduler was built"
    assert any(ops or bufs for ops, bufs in old), "upstream removed nothing here"
    assert new == old
