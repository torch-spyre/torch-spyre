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
(``config.device_agnostic_cache``).

Assumes one card per process, which the runtime enforces. torch's compile-on-one-rank
leaves both the Spyre device emit sites and the FX graph cache key as they are.

Assumes ``torch._inductor.config.wrap_inductor_compiled_regions`` is off: with it on, an
entry also stores the original graph, whose devices keep their index.
"""

import functools
import logging
from typing import Any, Optional

import regex as re
import torch
from torch._dynamo.utils import counters

from . import config

log = logging.getLogger(__name__)

DEVICE_NAME = "spyre"

DEVICE_VAR = "_spyre_current_device"
HEADER_LINE = (
    f"{DEVICE_VAR} = torch.device({DEVICE_NAME!r}, torch.spyre.current_device())"
)

_GM_DEVICE = re.compile(rf"device\(type='{DEVICE_NAME}', index=\d+\)")
_GM_DEVICE_STR = re.compile(rf"(['\"]){DEVICE_NAME}:\d+\1")
# Both spellings of an indexed device: torch.device('spyre:0') and repr(torch.device).
_NAMES_A_CARD = re.compile(rf"{DEVICE_NAME}:\d|type='{DEVICE_NAME}', index=\d")

_installed = False
_agnostic_keys: set[str] = set()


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


def names_a_card(source: str) -> bool:
    # Comment lines hold the FX graph, whose tensor types name the compile-time card.
    return any(
        _NAMES_A_CARD.search(line)
        for line in source.splitlines()
        if not line.lstrip().startswith("#")
    )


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

    # Follows torch 2.14's codecache.compiled_fx_graph_hash; recheck it on a torch upgrade.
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
        key = pickler.get_key(details)
        debug_lines = pickler.debug_lines(details)
        log.debug(
            "FX graph cache hash details for device-agnostic key %s:\n%s",
            key,
            "\n".join(debug_lines),
        )
        _agnostic_keys.add(key)
        return key, debug_lines

    codecache.compiled_fx_graph_hash = compiled_fx_graph_hash

    save_graph = codecache.FxGraphCache._save_graph

    def _save_graph(key, compiled_graph, *args, **kwargs):
        # Code that still names a card would run on that card in every process loading it.
        if key in _agnostic_keys and names_a_card(
            getattr(compiled_graph, "source_code", "")
        ):
            counters["inductor"]["spyre_device_agnostic_not_saved"] += 1
            log.warning("Not caching FX graph %s: its code names a Spyre card", key)
            # Without a key, AOTAutograd does not cache an entry pointing at it either.
            compiled_graph._fx_graph_cache_key = None
            return
        save_graph(key, compiled_graph, *args, **kwargs)

    codecache.FxGraphCache._save_graph = staticmethod(_save_graph)
