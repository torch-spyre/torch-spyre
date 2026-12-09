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

"""Lets processes on different Spyre cards share FX graph cache entries
(``config.device_agnostic_cache``)."""

import functools
import re
from typing import Any, Optional

import torch

from . import config

DEVICE_NAME = "spyre"

DEVICE_VAR = "_spyre_current_device"
HEADER_LINE = (
    f"{DEVICE_VAR} = torch.device({DEVICE_NAME!r}, torch.spyre.current_device())"
)

_GM_DEVICE = re.compile(rf"device\(type='{DEVICE_NAME}', index=\d+\)")
_GM_DEVICE_STR = re.compile(rf"(['\"]){DEVICE_NAME}:\d+\1")

_installed = False


def current_index() -> Optional[int]:
    try:
        return int(torch.spyre.current_device())
    except Exception:  # noqa: BLE001 - no runtime: nothing is agnostic
        return None


def _devices(obj: Any):
    if isinstance(obj, torch.Tensor):
        yield obj.device
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _devices(item)


def on_current_device(gm: torch.fx.GraphModule, example_inputs: Any) -> bool:
    current = current_index()
    if current is None:
        return False
    sources = [example_inputs, *(n.meta.get("val") for n in gm.graph.nodes)]
    for device in _devices(sources):
        if device.type == DEVICE_NAME and device.index not in (None, current):
            return False
    return True


def device_expr(device: torch.device, quote: str = "'") -> str:
    if (
        config.device_agnostic_cache
        and device.type == DEVICE_NAME
        and device.index in (None, current_index())
    ):
        return DEVICE_VAR
    return f"torch.device({quote}{device}{quote})"


def _reduce_graph_module(gm: torch.fx.GraphModule) -> Any:
    # The graph's generated code spells out device indices; pickle it with them set to 0.
    fn, (data, *rest) = gm.__reduce__()
    code = _GM_DEVICE.sub(f"device(type='{DEVICE_NAME}', index=0)", data["_code"])
    data["_code"] = _GM_DEVICE_STR.sub(rf"\1{DEVICE_NAME}:0\1", code)
    return fn, (data, *rest)


def install() -> None:
    # Reads the option on every call, so config.patch works without reinstalling.
    global _installed
    if _installed:
        return
    _installed = True
    from torch._inductor import codecache

    original = codecache.compiled_fx_graph_hash

    @functools.wraps(original)
    def compiled_fx_graph_hash(gm, example_inputs, fx_kwargs, inputs_to_check):
        if not config.device_agnostic_cache or not on_current_device(
            gm, example_inputs
        ):
            return original(gm, example_inputs, fx_kwargs, inputs_to_check)
        details = codecache.FxGraphHashDetails(
            gm, example_inputs, fx_kwargs, inputs_to_check
        )
        # Keeps these keys apart from those of graphs that hard-code their device.
        details.spyre_device_agnostic = True
        has_user_triton = len(details.user_defined_triton_source) != 0
        pickler = codecache.FxGraphCachePickler(
            gm, has_user_triton, device_id_agnostic=True
        )
        if not has_user_triton:
            pickler.dispatch_table[gm.__class__] = _reduce_graph_module
        return pickler.get_key(details), pickler.debug_lines(details)

    codecache.compiled_fx_graph_hash = compiled_fx_graph_hash
