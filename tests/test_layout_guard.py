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

"""The guard ``_spyre_TENSOR_MATCH`` adds to Dynamo's check of every Spyre tensor.

TENSOR_MATCH compares sizes, strides, dtype and device. Two Spyre tensors equal in all of those
still compile to different kernels when their device layout, storage offset (#3770),
sharding or ``dynamic=`` reservation differs, so a compiled graph must not be reused across them.
The check is a C++ callable; it replaced a Python lambda that ran the same comparisons, and
``test_dynamo_guards_match_the_python_guard_this_replaced`` holds it to that lambda's verdicts.
``nested_compile_region``'s subgraph reuse evaluates the same callable, and
``test_subgraph_reuse_agrees_with_the_dynamo_guards`` holds that check to the same verdicts.
"""

import inspect

import pytest
import torch
from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list
from torch._dynamo.guards import GUARD_VALUE_DISPATCH, GuardBuilder
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode

from torch_spyre._C import (
    SpyreTensorLayout,
    _spyre_empty_replicated,
    _spyre_empty_sharded,
    _spyre_layout_guard,
    _spyre_mark_replicated,
)
from torch_spyre._monkey_patch import _reserved_dims_key, _sharding_key

DEVICE = "spyre"
SHAPE = (128, 128)
STICK = 64
# Splits into whole sticks along either dim at 8 or 16 shards, the counts sharding supports.
SHARDED_SHAPE = [256, 1024]


def _host() -> torch.Tensor:
    return torch.arange(SHAPE[0] * SHAPE[1], dtype=torch.float16).reshape(SHAPE)


def test_a_tensor_with_the_same_layout_passes():
    guard = _spyre_layout_guard(_host().to(DEVICE))
    assert guard(_host().to(DEVICE))


def test_another_device_layout_fails():
    guard = _spyre_layout_guard(_host().to(DEVICE))
    columns_outermost = SpyreTensorLayout(
        list(SHAPE), [SHAPE[1], 1], torch.float16, [1, 0]
    )
    assert not guard(_host().to(DEVICE, device_layout=columns_outermost))


def test_another_storage_offset_fails():
    base = torch.arange(4 * STICK, dtype=torch.float16).to(DEVICE)
    guard = _spyre_layout_guard(base[:STICK])
    assert guard(base[:STICK])
    assert not guard(base[STICK : 2 * STICK])


def test_another_reservation_fails():
    spec = {"min": 8, "max": SHAPE[0], "granularity": 8}
    guard = _spyre_layout_guard(_host().to(DEVICE, dynamic={0: spec}))
    assert guard(_host().to(DEVICE, dynamic={0: spec}))
    assert not guard(_host().to(DEVICE, dynamic={0: {**spec, "min": 16}}))
    assert not guard(_host().to(DEVICE))


def test_a_tensor_not_on_spyre_gets_no_guard_and_passes_one():
    assert _spyre_layout_guard(_host()) is None
    assert _spyre_layout_guard(_host().to(DEVICE))(_host())


class _NoLayout(torch.Tensor):
    """A Spyre-device tensor without a SpyreTensorImpl, so without a SpyreTensorLayout."""

    @staticmethod
    def __new__(cls, size):
        return torch.Tensor._make_wrapper_subclass(
            cls, size, dtype=torch.float16, device=DEVICE
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise NotImplementedError(func)


_NO_LAYOUT = "Spyre tensor without a device layout is not supported"


def test_a_spyre_tensor_without_a_layout_fails_loudly():
    """As the Python guard did: ``device_tensor_layout()`` raised while building it."""
    tensor = _NoLayout(SHAPE)
    with pytest.raises(RuntimeError, match=_NO_LAYOUT):
        tensor.device_tensor_layout()
    with pytest.raises(RuntimeError, match=_NO_LAYOUT):
        _spyre_layout_guard(tensor)


def test_a_view_at_another_offset_recompiles():
    """Through Dynamo: the same sizes at another offset must not reuse the first graph."""
    counter = CompileCounterWithBackend("inductor")
    fn = torch.compile(lambda x: x + 1, backend=counter, fullgraph=True, dynamic=False)
    host = torch.arange(4 * STICK, dtype=torch.float16)
    base = host.to(DEVICE)

    first = fn(base[:STICK]).cpu()
    second = fn(base[STICK : 2 * STICK]).cpu()

    torch.testing.assert_close(first, host[:STICK] + 1, rtol=0, atol=0)
    torch.testing.assert_close(second, host[STICK : 2 * STICK] + 1, rtol=0, atol=0)
    assert counter.frame_count == 2


def _python_tensor_match():
    """``_spyre_TENSOR_MATCH`` as torch-spyre 7460c2f6 built it, with its Python lambda."""
    stock = inspect.getclosurevars(GuardBuilder.TENSOR_MATCH).nonlocals[
        "_original_TENSOR_MATCH"
    ]

    def _spyre_TENSOR_MATCH(self, guard, value=None):
        stock(self, guard, value=value)
        if value is None:
            value = self.get(guard)
        if isinstance(value, torch.utils.weak.TensorWeakRef):
            value = value()
        if value is None or value.device.type != DEVICE:
            return
        expected_layout = value.device_tensor_layout()
        if expected_layout is None:
            return
        expected_offset = value.storage_offset()
        expected_sharding = _sharding_key(value)
        expected_reserved = _reserved_dims_key(value)
        self.get_guard_manager(guard).add_lambda_guard(
            lambda x: (
                x.device.type != DEVICE
                or (
                    x.device_tensor_layout() == expected_layout
                    and x.storage_offset() == expected_offset
                    and _sharding_key(x) == expected_sharding
                    and _reserved_dims_key(x) == expected_reserved
                )
            ),
            [f"SpyreTensorLayout({guard.name})"],
            guard.user_stack,
        )

    return _spyre_TENSOR_MATCH


def _guarded(x):
    return x * 1


def _never_run(gm, example_inputs):
    """Compiles nothing and runs nothing on the device: only the guards are under test."""
    return lambda *args: (args[-1],)


def _verdicts(expected, candidates):
    """Whether each candidate passes every guard Dynamo built for a call with ``expected``."""
    torch._dynamo.reset()
    torch.compile(_guarded, backend=_never_run, fullgraph=True, dynamic=False)(expected)
    (entry,) = _debug_get_cache_entry_list(_guarded.__code__)
    return {name: entry.guard_manager.check({"x": c}) for name, c in candidates.items()}


def _replicated(host: torch.Tensor) -> torch.Tensor:
    tensor = host.to(DEVICE)
    _spyre_mark_replicated(tensor)
    return tensor


def _candidates():
    host = _host()
    spec = {"min": 8, "max": SHAPE[0], "granularity": 8}
    rows = [torch.arange(4 * STICK, dtype=torch.float16).to(DEVICE) for _ in range(2)]
    columns_outermost = SpyreTensorLayout(
        list(SHAPE), [SHAPE[1], 1], torch.float16, [1, 0]
    )
    return {
        "contiguous": host.to(DEVICE),
        "contiguous_twin": host.to(DEVICE),
        "columns_outermost": host.to(DEVICE, device_layout=columns_outermost),
        "fp32": host.float().to(DEVICE),
        "fewer_rows": host[:64].to(DEVICE),
        "on_host": host,
        "offset_0": rows[0][:STICK],
        "offset_64": rows[0][STICK : 2 * STICK],
        "offset_64_twin": rows[1][STICK : 2 * STICK],
        "offset_128": rows[0][2 * STICK : 3 * STICK],
        "reserved": host.to(DEVICE, dynamic={0: spec}),
        "reserved_twin": host.to(DEVICE, dynamic={0: spec}),
        "reserved_min_16": host.to(DEVICE, dynamic={0: {**spec, "min": 16}}),
        "sharded_8": _spyre_empty_sharded(SHARDED_SHAPE, torch.float16, 0, 8),
        "sharded_8_twin": _spyre_empty_sharded(SHARDED_SHAPE, torch.float16, 0, 8),
        "sharded_16": _spyre_empty_sharded(SHARDED_SHAPE, torch.float16, 0, 16),
        "sharded_dim_1": _spyre_empty_sharded(SHARDED_SHAPE, torch.float16, 1, 8),
        "replicated": _replicated(host),
        "replicated_twin": _replicated(host),
        "replicated_hbm_group": _spyre_empty_replicated(
            list(SHAPE), torch.float16, "hbm_group", 8
        ),
        "replicated_hbm_group_twin": _spyre_empty_replicated(
            list(SHAPE), torch.float16, "hbm_group", 8
        ),
        "replicated_core_8": _spyre_empty_replicated(
            list(SHAPE), torch.float16, "core", 8
        ),
        "replicated_core_8_twin": _spyre_empty_replicated(
            list(SHAPE), torch.float16, "core", 8
        ),
        "replicated_core_16": _spyre_empty_replicated(
            list(SHAPE), torch.float16, "core", 16
        ),
    }


_EXPECTED = [
    "contiguous",
    "offset_64",
    "reserved",
    "sharded_8",
    "replicated",
    "replicated_hbm_group",
    "replicated_core_8",
]


@pytest.mark.parametrize("expected", _EXPECTED)
def test_dynamo_guards_match_the_python_guard_this_replaced(expected, monkeypatch):
    """Through TENSOR_MATCH as Dynamo builds it: the stock tensor check, then the Spyre one.

    The candidates differ from ``expected`` in what TENSOR_MATCH compares (rows, dtype,
    device) and in what only the Spyre guard does (layout, offset, reservation, sharding,
    Replicate() placement).
    """
    candidates = _candidates()
    with torch.no_grad():
        cpp = _verdicts(candidates[expected], candidates)
        monkeypatch.setattr(GuardBuilder, "TENSOR_MATCH", _python_tensor_match())
        python = _verdicts(candidates[expected], candidates)
    torch._dynamo.reset()

    assert cpp == python
    assert cpp[expected] and cpp[f"{expected}_twin"]
    assert not cpp["on_host"] and not cpp["fp32"]
    assert sum(cpp.values()) == 2, f"only the tensor and its twin should pass: {cpp}"


@pytest.mark.parametrize("expected", _EXPECTED)
def test_subgraph_reuse_agrees_with_the_dynamo_guards(expected):
    """nested_compile_region reuses a subgraph by the GUARD_VALUE_DISPATCH check, not by
    the guards Dynamo installs, so the two must reach the same verdict on every tensor."""
    spec = GUARD_VALUE_DISPATCH["_spyre_TENSOR_MATCH"]
    candidates = _candidates()
    with torch.no_grad():
        guards = _verdicts(candidates[expected], candidates)
    torch._dynamo.reset()

    metadata = spec.get_metadata_fn(None, candidates[expected])
    reuse = {name: spec.eval_fn(c, metadata) for name, c in candidates.items()}
    assert reuse == guards


def test_a_fake_tensor_input_gets_no_layout_guard(monkeypatch):
    """A fake input has no layout, so neither guard is added, and building the guards
    must not fail on it the way it does for a real Spyre tensor without a layout."""
    fake = FakeTensorMode(allow_non_fake_inputs=True).from_tensor(_host().to(DEVICE))

    def guards():
        torch._dynamo.reset()
        torch.compile(_guarded, backend=_never_run, fullgraph=True, dynamic=False)(fake)
        (entry,) = _debug_get_cache_entry_list(_guarded.__code__)
        return str(entry.guard_manager)

    with torch.no_grad():
        cpp = guards()
        monkeypatch.setattr(GuardBuilder, "TENSOR_MATCH", _python_tensor_match())
        python = guards()
    torch._dynamo.reset()

    assert "SpyreTensorLayout" not in cpp
    assert "SpyreTensorLayout" not in python
