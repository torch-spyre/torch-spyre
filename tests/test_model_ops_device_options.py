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

"""``device_options`` in model-op YAML picks the model loader's upload layout.

A tensor entry may carry ``device_options: indirect_access`` or
``device_options: dim_order_swapped``. Both the v1 runner (tests/models) and
the v2 framework (tests/oot_framework) then copy that tensor to the device
with the torch_spyre.model_utils DMA helper that ``model.to("spyre")`` uses for
that kind of weight (``_dma_to_spyre_indirect_access`` /
``_dma_to_spyre_dim_order_swapped``) instead of a plain ``.to(device)``.

These tests check the parsing, validation and dispatch on the host. The DMA
helpers are replaced by recording stubs, so no Spyre device is needed.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from models import runner  # noqa: E402
from oot_framework.oot_test_config_models import (  # noqa: E402
    InputArgTensor,
    InputsEdits,
    InputTensorSpec,
)

DEVICE = torch.device("meta")


@pytest.fixture
def dma(monkeypatch):
    """Stub the two torch_spyre.model_utils DMA helpers and record each call.

    The stubs return a meta tensor of the input's shape, tagged with the helper
    that produced it. ``indirect_result`` lets a test make the indirect-access
    helper report that the layout does not fit (it returns None then).
    """
    calls = []
    state = {"indirect_result": "tensor"}

    def _result(kind, t, device):
        calls.append((kind, tuple(t.shape), device))
        out = torch.empty(t.shape, dtype=t.dtype, device="meta")
        out.dma_kind = kind
        return out

    def dim_order_swapped(weight, target_dtype=None, *, device=None):
        return _result("dim_order_swapped", weight, device)

    def indirect_access(weight, target_dtype=None, *, device=None):
        if state["indirect_result"] is None:
            calls.append(("indirect_access", tuple(weight.shape), device))
            return None
        return _result("indirect_access", weight, device)

    model_utils = types.ModuleType("torch_spyre.model_utils")
    model_utils._dma_to_spyre_dim_order_swapped = dim_order_swapped
    model_utils._dma_to_spyre_indirect_access = indirect_access
    if "torch_spyre" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_spyre", types.ModuleType("torch_spyre"))
    monkeypatch.setitem(sys.modules, "torch_spyre.model_utils", model_utils)
    return types.SimpleNamespace(calls=calls, state=state)


def _entry(shape=(50, 128), device_options=None, dtype="torch.float16"):
    entry = {
        "shape": list(shape),
        "stride": [shape[1], 1] if len(shape) == 2 else [1] * len(shape),
        "storage_offset": 0,
        "dtype": dtype,
        "device": "cuda:0",
        "init": "rand",
    }
    if device_options is not None:
        entry["device_options"] = device_options
    return entry


# ---- v1: tests/models/runner.py ---------------------------------------------


def _v1_case(*, positional, kwmap=None):
    return {
        "op": "torch.nn.functional.linear",
        "inputs": positional,
        "kwmap": kwmap or {},
    }


def test_v1_reads_device_options_per_input():
    case = _v1_case(
        positional=[
            {"tensor": _entry((1, 128))},
            {"tensor": _entry(device_options="dim_order_swapped")},
            {"value": 3},
            {"tensor_list": [_entry(), _entry(device_options="indirect_access")]},
        ],
        kwmap={
            "weight": {"tensor": _entry(device_options="indirect_access")},
            "bias": {"tensor": _entry((50,))},
            "dim": 1,
        },
    )
    positional, kwargs = runner.input_device_options(case)
    assert positional == [None, "dim_order_swapped", None, [None, "indirect_access"]]
    assert kwargs == {"weight": "indirect_access", "bias": None, "dim": None}
    assert runner.has_device_options(case)


def test_v1_case_without_device_options_keeps_plain_path():
    case = _v1_case(positional=[{"tensor": _entry()}, {"tensor": _entry((50,))}])
    assert not runner.has_device_options(case)


@pytest.mark.parametrize(
    "entry, match",
    [
        pytest.param(
            _entry(device_options="swapped"), "Unknown device_options", id="unknown"
        ),
        pytest.param(
            _entry((50,), device_options="dim_order_swapped"), "2-D shape", id="1-d"
        ),
        pytest.param(
            _entry((2, 3, 4), device_options="indirect_access"), "2-D shape", id="3-d"
        ),
    ],
)
def test_v1_rejects_invalid_device_options(entry, match):
    case = _v1_case(positional=[{"tensor": entry}])
    with pytest.raises(ValueError, match=match):
        runner.input_device_options(case)


@pytest.mark.parametrize("option", ["dim_order_swapped", "indirect_access"])
def test_v1_uploads_with_the_named_helper(dma, option):
    t = torch.ones(50, 128, dtype=torch.float16)
    out = runner.to_test_device(t, DEVICE, option)
    assert out.dma_kind == option
    assert dma.calls == [(option, (50, 128), DEVICE)]


def test_v1_tensor_without_option_uses_plain_to(dma):
    out = runner.to_test_device(torch.ones(4, 8), DEVICE, None)
    assert out.device.type == "meta"
    assert not hasattr(out, "dma_kind")
    assert dma.calls == []


def test_v1_list_entries_follow_their_own_options(dma):
    tensors = [torch.ones(50, 128), torch.ones(50, 128)]
    out = runner.to_test_device(tensors, DEVICE, [None, "indirect_access"])
    assert isinstance(out, list)
    assert not hasattr(out[0], "dma_kind")
    assert out[1].dma_kind == "indirect_access"


def test_v1_indirect_access_that_does_not_fit_is_an_error(dma):
    """The loader falls back to the default layout; a case that names
    indirect_access must not silently test another layout."""
    dma.state["indirect_result"] = None
    with pytest.raises(ValueError, match="not a multiple of the Spyre stick"):
        runner.to_test_device(torch.ones(10, 100), DEVICE, "indirect_access")


# ---- v2: tests/oot_framework ------------------------------------------------


@pytest.mark.parametrize("option", ["dim_order_swapped", "indirect_access"])
def test_v2_accepts_device_options(option):
    spec = InputTensorSpec(**_entry(device_options=option))
    assert spec.device_options == option


def test_v2_device_options_defaults_to_none():
    assert InputTensorSpec(**_entry()).device_options is None


@pytest.mark.parametrize(
    "entry, match",
    [
        pytest.param(
            _entry(device_options="swapped"), "Unknown device_options", id="unknown"
        ),
        pytest.param(
            _entry((50,), device_options="dim_order_swapped"), "2-D shape", id="1-d"
        ),
        pytest.param(
            {
                **_entry(device_options="indirect_access"),
                "device_layout": {
                    "device_size": [50, 2, 64],
                    "stride_map": [128, 64, 1],
                    "device_dtype": "torch.float16",
                },
            },
            "only one",
            id="with-device-layout",
        ),
    ],
)
def test_v2_rejects_invalid_device_options(entry, match):
    with pytest.raises(ValidationError, match=match):
        InputTensorSpec(**entry)


@pytest.mark.parametrize("option", ["dim_order_swapped", "indirect_access"])
def test_v2_uploads_with_the_named_helper(dma, option):
    spec = InputTensorSpec(**_entry(device_options=option))
    out = spec.to_spyre_with_device_options(torch.ones(50, 128), DEVICE)
    assert out.dma_kind == option
    assert dma.calls == [(option, (50, 128), DEVICE)]


def test_v2_indirect_access_that_does_not_fit_is_an_error(dma):
    dma.state["indirect_result"] = None
    spec = InputTensorSpec(**_entry((10, 100), device_options="indirect_access"))
    with pytest.raises(ValueError, match="not a multiple of the Spyre stick"):
        spec.to_spyre_with_device_options(torch.ones(10, 100), DEVICE)


def test_v2_kwarg_tensor_specs_expose_device_options():
    edits = InputsEdits(
        args=[{"tensor": _entry((1, 128))}],
        kwargs={
            "weight": {"tensor": _entry(device_options="dim_order_swapped")},
            "bias": {"tensor": _entry((50,))},
            "dim": 1,
        },
    )
    specs = edits.kwarg_tensor_specs()
    assert set(specs) == {"weight", "bias"}
    assert isinstance(specs["weight"], InputArgTensor)
    assert specs["weight"].tensor.device_options == "dim_order_swapped"
    assert specs["bias"].tensor.device_options is None


def test_v2_positional_spec_carries_device_options():
    edits = InputsEdits(
        args=[
            {"tensor": _entry((1, 128))},
            {"tensor": _entry(device_options="indirect_access")},
        ]
    )
    assert edits.args[0].tensor.device_options is None
    assert edits.args[1].tensor.device_options == "indirect_access"
