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

"""Loading the backend does not read the rank variables or open the card.

RANK, WORLD_SIZE, LOCAL_RANK and LOCAL_WORLD_SIZE are read when the device
runtime starts (the first device operation, or init_process_group with
spyreccl) and when spyre-comms creates the group, never while the backend
loads; loading does not start the runtime either. This holds for both ways of
loading it: ``import torch`` with backend autoload on, and, with it off,
``import torch_spyre`` followed by ``torch_spyre._autoload()``, as sglang-spyre
and spyre-inference do. A launcher can therefore set the variables after the
load, and a parent process that must stay off the card can load the backend:
neither needs backend autoload turned off.

Each case runs a spyreccl group in child processes, because the backend loads
once per process. The child opens the card, so this process must not: these
are plain pytest functions, not a torch ``TestCase``, whose setUp seeds every
device's generator and so starts the runtime here.

The one-process cases run in rank 0 only. Under torchrun with two or more ranks
on one host (as CI runs this file), every rank also starts a child on its own
card, and the children form one group.
"""

import json
import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch.distributed as dist

# The rank variables of a one-process group.
_ONE_RANK = {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1"}
# A value that anything parsing a rank variable rejects.
_UNPARSEABLE = "not-a-number"
_UNPARSEABLE_RANK = dict.fromkeys(_ONE_RANK, _UNPARSEABLE)

# Loads the backend with one set of rank variables, replaces them with another,
# then runs a spyreccl group whose rank and size come from the second set. With
# backend autoload off, ``import torch_spyre`` registers nothing; the backend
# loads at ``torch_spyre._autoload()``. The group uses a file store, so the
# child needs no port and none of torchrun's rendezvous variables.
_SCRIPT = """
import json
import os
import sys

at_load, at_init, store = json.loads(sys.argv[1])
os.environ.update(at_load)

import torch
import torch.distributed as dist

if os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0":
    import torch_spyre

    torch_spyre._autoload()
assert hasattr(torch, "spyre"), "the backend did not load"
assert not torch.spyre.is_initialized(), "loading the backend opened the card"
os.environ.update(at_init)
world_size = int(os.environ["WORLD_SIZE"])
dist.init_process_group(
    backend="spyreccl",
    init_method="file://" + store,
    rank=int(os.environ["RANK"]),
    world_size=world_size,
)
t = torch.ones(64, dtype=torch.float16, device="spyre")
dist.all_reduce(t)
assert bool((t.cpu() == world_size).all()), t.cpu()
dist.destroy_process_group()
print("ALL_REDUCE_OK")
"""

# Under torchrun every rank runs this file. A one-process child uses rank 0's
# card (LOCAL_RANK=0), so only rank 0 runs those cases.
_rank_0_only = pytest.mark.skipif(
    os.environ.get("RANK", "0") != "0",
    reason="uses rank 0's card; runs in rank 0 only",
)
# The multi-rank case needs a child per card on one host, and torchrun's store
# to agree on the group's file store.
_multi_rank = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2
    or os.environ.get("LOCAL_WORLD_SIZE") != os.environ.get("WORLD_SIZE")
    or "MASTER_PORT" not in os.environ,
    reason="needs torchrun with two or more ranks on one host",
)


def _run(
    at_load: dict[str, str],
    at_init: dict[str, str],
    store: str,
    autoload: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TORCHELASTIC_")
        and k not in ("MASTER_ADDR", "MASTER_PORT", *_ONE_RANK)
    }
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1" if autoload else "0"
    return subprocess.run(
        [sys.executable, "-c", _SCRIPT, json.dumps([at_load, at_init, store])],
        capture_output=True,
        env=env,
        timeout=130,
        text=True,
        check=False,
    )


def _shared_store(tmp_path) -> str:
    """Rank 0's file-store path, handed to every rank through torchrun's store.

    Rank 0 reaches this test after its one-process cases, which the other ranks
    skip, so they wait here for it.
    """
    launcher = dist.TCPStore(
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]),
        is_master=False,
        timeout=timedelta(seconds=600),
    )
    key = "test_rank_env/multi_rank_store"
    if os.environ["RANK"] == "0":
        launcher.set(key, str(tmp_path / "store"))
    return launcher.get(key).decode()


@_rank_0_only
@pytest.mark.parametrize("autoload", [True, False], ids=["autoload", "explicit"])
def test_rank_env_not_read_at_load(tmp_path, autoload):
    proc = _run(
        at_load=_UNPARSEABLE_RANK,
        at_init=_ONE_RANK,
        store=str(tmp_path / "store"),
        autoload=autoload,
    )
    output = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, output
    assert "ALL_REDUCE_OK" in proc.stdout, output


@_rank_0_only
def test_rank_env_read_at_init(tmp_path):
    # The converse of test_rank_env_not_read_at_load: the same variables, set
    # wrong at the same point, do make the group fail. Without this, that test
    # would also pass if nothing read them at all.
    proc = _run(
        at_load=_ONE_RANK,
        at_init={**_ONE_RANK, "LOCAL_RANK": _UNPARSEABLE},
        store=str(tmp_path / "store"),
    )
    output = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode != 0, output
    # torch-spyre reads LOCAL_RANK when the runtime starts, and spyre-comms
    # reads it again when the group is created; either may reject it:
    # - Torch Spyre: LOCAL_RANK is not a valid integer: 'not-a-number'
    # - Spyre Comms: LOCAL_RANK must be a valid integer value: 'not-a-number'
    assert any(
        text in output
        for text in (
            "LOCAL_RANK is not a valid integer",
            "LOCAL_RANK must be a valid integer",
        )
    ), output


@_multi_rank
def test_rank_env_not_read_at_load_multi_rank(tmp_path):
    # As test_rank_env_not_read_at_load, but every rank's child loads the
    # backend with unparseable values, then gets this rank's variables and
    # joins one group with the other ranks' children, each on its own card.
    at_init = {name: os.environ[name] for name in _ONE_RANK}
    proc = _run(
        at_load=_UNPARSEABLE_RANK, at_init=at_init, store=_shared_store(tmp_path)
    )
    output = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, output
    assert "ALL_REDUCE_OK" in proc.stdout, output
