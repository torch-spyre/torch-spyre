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

"""A thread first used after the runtime started runs on the runtime's card, also when
the card came from ``set_device`` and ``LOCAL_RANK`` names another one.

The case runs in a child process on card 1, since a process holds one card. Under
torchrun every rank runs this file, so only rank 0 runs it.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest

_CHILD = textwrap.dedent(
    """
    import json
    from concurrent.futures import ThreadPoolExecutor
    import torch

    torch.spyre.set_device(1)
    x = torch.arange(64 * 128, dtype=torch.float16).reshape(64, 128) / 1024
    x_spyre = x.to("spyre")
    fn = lambda t: torch.relu(t * 2 - 1).sum(dim=0)

    def on_a_new_thread():
        out = torch.compile(fn)(x_spyre)
        return torch.spyre.current_device(), out

    with ThreadPoolExecutor(1) as pool:
        device, out = pool.submit(on_a_new_thread).result()
    print("PROBE" + json.dumps({
        "current_device": device,
        "device": str(out.device),
        "close": torch.allclose(out.cpu().float(), fn(x.float()), rtol=1e-2, atol=1e-1),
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


def test_a_new_thread_runs_on_the_runtime_card(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TORCHELASTIC_")
        and k not in ("MASTER_ADDR", "MASTER_PORT", *_RANK_VARS)
    }
    env["TORCHINDUCTOR_CACHE_DIR"] = str(tmp_path)
    run = subprocess.run(
        [sys.executable, "-c", _CHILD],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    probe = json.loads(run.stdout.split("PROBE", 1)[1].splitlines()[0])
    assert probe == {"current_device": 1, "device": "spyre:1", "close": True}
