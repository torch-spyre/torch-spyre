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

"""``config.device_agnostic_cache``: one FX graph cache entry serves every Spyre card."""

import glob
import os

import torch
from torch._dynamo.utils import counters
from torch._inductor.utils import fresh_cache
from torch.compiler import nested_compile_region

from torch_spyre._inductor import config as spyre_config
from torch_spyre._inductor import wrapper as spyre_wrapper
from torch_spyre._inductor.device_agnostic import names_a_card


def _fn(t):
    return torch.relu(t * 2 - 1).sum(dim=0)


def _input():
    return torch.arange(64 * 128, dtype=torch.float16).reshape(64, 128) / 1024


def _compile(agnostic: bool, fn=_fn) -> dict:
    torch._dynamo.reset()
    counters.clear()
    x = _input()
    with spyre_config.patch(device_agnostic_cache=agnostic):
        out = torch.compile(fn)(x.to("spyre"))
    return {
        "hit": counters["inductor"]["fxgraph_cache_hit"],
        "miss": counters["inductor"]["fxgraph_cache_miss"],
        "close": torch.allclose(out.cpu().float(), fn(x.float()), rtol=1e-2, atol=1e-1),
        "device": str(out.device),
    }


def _wrappers() -> list[str]:
    root = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    files = glob.glob(root + "/**/*.py", recursive=True)
    return [s for f in files if "def call(" in (s := open(f).read())]


def test_the_generated_code_allocates_on_the_current_device():
    with fresh_cache():
        assert _compile(agnostic=True) == {
            "hit": 0,
            "miss": 1,
            "close": True,
            "device": "spyre:0",
        }
        (wrapper,) = _wrappers()
        assert "_spyre_current_device = torch.device" in wrapper
        assert not names_a_card(wrapper)


def test_the_option_keeps_its_own_cache_entries():
    """Code that names its card must never be loaded under an agnostic key."""
    with fresh_cache():
        assert _compile(agnostic=False)["miss"] == 1
        assert any("torch.device('spyre:0')" in w for w in _wrappers())
        assert _compile(agnostic=True)["miss"] == 1
        assert _compile(agnostic=False)["hit"] == 1
        assert _compile(agnostic=True)["hit"] == 1


def test_code_that_names_its_card_is_not_cached_under_an_agnostic_key(monkeypatch):
    # Stands in for an emit site that still writes the card's index.
    monkeypatch.setattr(
        spyre_wrapper,
        "device_expr",
        lambda device, quote="'": f"torch.device({quote}{device}{quote})",
    )
    with fresh_cache():
        assert _compile(agnostic=True)["miss"] == 1
        assert counters["inductor"]["spyre_device_agnostic_not_saved"] == 1
        assert _compile(agnostic=True)["miss"] == 1


@nested_compile_region
def _block(h):
    return torch.relu(h * 3.0 + 1.0)


def _fn_with_subgraph(t):
    return _block(_block(t)).sum(dim=0)


def test_a_subgraph_allocates_on_the_current_device():
    with fresh_cache():
        result = _compile(agnostic=True, fn=_fn_with_subgraph)
        assert result == {"hit": 0, "miss": 1, "close": True, "device": "spyre:0"}
        (wrapper,) = _wrappers()
        assert not names_a_card(wrapper)
        assert _compile(agnostic=True, fn=_fn_with_subgraph)["hit"] == 1
