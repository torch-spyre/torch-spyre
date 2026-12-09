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
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch
from torch._dynamo.utils import counters
from torch._inductor.utils import fresh_cache

from torch_spyre._inductor import config as spyre_config


def _fn(t):
    return torch.relu(t * 2 - 1).sum(dim=0)


def _input():
    return torch.arange(64 * 128, dtype=torch.float16).reshape(64, 128) / 1024


def _compile(agnostic: bool) -> dict:
    """Compile ``_fn`` in this process, on its current card."""
    torch._dynamo.reset()
    counters.clear()
    x = _input()
    with spyre_config.patch(device_agnostic_cache=agnostic):
        out = torch.compile(_fn)(x.to("spyre"))
    return {
        "hit": counters["inductor"]["fxgraph_cache_hit"],
        "miss": counters["inductor"]["fxgraph_cache_miss"],
        "close": torch.allclose(
            out.cpu().float(), _fn(x.float()), rtol=1e-2, atol=1e-1
        ),
        "device": str(out.device),
    }


def _wrappers() -> list[str]:
    root = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    files = glob.glob(root + "/**/*.py", recursive=True)
    return [s for f in files if "def call(" in (s := open(f).read())]


# Another card needs another process: a process runs on one card, and a tensor's
# device index follows the process's current device.
_OTHER_CARD = textwrap.dedent(
    """
    import json, sys
    import torch
    from torch._dynamo.utils import counters

    torch.spyre.set_device(int(sys.argv[1]))
    x = torch.arange(64 * 128, dtype=torch.float16).reshape(64, 128) / 1024
    fn = lambda t: torch.relu(t * 2 - 1).sum(dim=0)
    out = torch.compile(fn)(x.to("spyre"))
    print("PROBE" + json.dumps({
        "hit": counters["inductor"]["fxgraph_cache_hit"],
        "miss": counters["inductor"]["fxgraph_cache_miss"],
        "close": torch.allclose(out.cpu().float(), fn(x.float()), rtol=1e-2, atol=1e-1),
        "device": str(out.device),
    }))
    """
)


def _compile_on(device: int, agnostic: bool) -> dict:
    env = dict(os.environ, SPYRE_DEVICE_AGNOSTIC_CACHE="1" if agnostic else "0")
    run = subprocess.run(
        [sys.executable, "-c", _OTHER_CARD, str(device)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.split("PROBE", 1)[1].splitlines()[0])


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
        assert "torch.device('spyre:" not in wrapper


def test_the_option_keeps_its_own_cache_entries():
    """Code that names its card must never be loaded under an agnostic key."""
    with fresh_cache():
        assert _compile(agnostic=False)["miss"] == 1
        assert any("torch.device('spyre:0')" in w for w in _wrappers())
        assert _compile(agnostic=True)["miss"] == 1
        assert _compile(agnostic=False)["hit"] == 1
        assert _compile(agnostic=True)["hit"] == 1


two_cards = pytest.mark.skipif(
    torch.spyre.device_count() < 2, reason="Requires at least 2 Spyre devices"
)


@two_cards
def test_a_graph_compiled_on_one_card_runs_from_the_cache_on_another():
    with fresh_cache():
        assert _compile(agnostic=True)["miss"] == 1
        assert _compile_on(1, agnostic=True) == {
            "hit": 1,
            "miss": 0,
            "close": True,
            "device": "spyre:1",
        }


@two_cards
def test_without_the_option_each_card_compiles_its_own():
    with fresh_cache():
        assert _compile(agnostic=False)["miss"] == 1
        assert _compile_on(1, agnostic=False)["miss"] == 1
