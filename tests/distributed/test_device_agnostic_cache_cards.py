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

"""``config.device_agnostic_cache`` across cards: a graph compiled on card 0 runs on
card 1 from the same FX graph cache entry.

Each compile runs in a child process on its own card, since a process holds one card.
Under torchrun every rank runs this file, so only rank 0 runs the cases.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest

_CHILD = textwrap.dedent(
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

_RANK_VARS = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("RANK", "0") != "0", reason="runs in rank 0 only"
    ),
    pytest.mark.skipif(
        int(os.environ.get("AIU_WORLD_SIZE", "1")) < 2,
        reason="Requires at least 2 Spyre devices",
    ),
]


def _compile_on(device: int, agnostic: bool, cache_dir) -> dict:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TORCHELASTIC_")
        and k not in ("MASTER_ADDR", "MASTER_PORT", *_RANK_VARS)
    }
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)
    env["SPYRE_DEVICE_AGNOSTIC_CACHE"] = "1" if agnostic else "0"
    run = subprocess.run(
        [sys.executable, "-c", _CHILD, str(device)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.split("PROBE", 1)[1].splitlines()[0])


def test_a_graph_compiled_on_one_card_runs_from_the_cache_on_another(tmp_path):
    first = _compile_on(0, agnostic=True, cache_dir=tmp_path)
    assert first == {"hit": 0, "miss": 1, "close": True, "device": "spyre:0"}
    assert _compile_on(1, agnostic=True, cache_dir=tmp_path) == {
        "hit": 1,
        "miss": 0,
        "close": True,
        "device": "spyre:1",
    }


def test_without_the_option_each_card_compiles_its_own(tmp_path):
    assert _compile_on(0, agnostic=False, cache_dir=tmp_path)["miss"] == 1
    assert _compile_on(1, agnostic=False, cache_dir=tmp_path)["miss"] == 1
