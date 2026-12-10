# Copyright 2025-2026 The Torch-Spyre Authors.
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


"""Tests for the package-wide Inductor cache key (torch_spyre_key, #5149).

The FX graph cache used to key only on the pass source files, so an edit to
lowering.py or codegen/superdsc.py kept hitting stale cache entries. These
tests pin the fix: the key covers the whole installed package, is stable
across processes, and reaches every pipeline's uuid(). No device is needed.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import torch_spyre
from torch_spyre._inductor import config, package_key, passes


def _noop_pass(graph) -> None:
    pass


@pytest.fixture(autouse=True)
def _fresh_key_cache():
    """Compute the key afresh around every test.

    torch_spyre_key is memoized per process, so a test that monkeypatches the
    file reader must clear the cache first, and the next test must not see the
    patched result afterwards.
    """
    package_key.torch_spyre_key.cache_clear()
    yield
    package_key.torch_spyre_key.cache_clear()


def _key_in_subprocess(hash_seed: str) -> str:
    """The key as a fresh process computes it, under a fixed PYTHONHASHSEED."""
    # Resolve torch_spyre the way this process does: prepend the directory
    # the package lives in, so the child cannot pick up another install.
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(torch_spyre.__file__)))
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = hash_seed
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (pkg_parent, env.get("PYTHONPATH")) if p
    )
    script = (
        "from torch_spyre._inductor.package_key import torch_spyre_key; "
        "print(torch_spyre_key())"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_key_stable_across_hash_seed():
    """The digest must not depend on a process's hash randomization."""
    keys = {_key_in_subprocess(seed) for seed in ("0", "1", "12345")}
    assert len(keys) == 1
    # And it is the same digest this process computes, not a per-process one.
    assert keys.pop() == package_key.torch_spyre_key()


def test_walk_covers_files_beyond_the_passes():
    """The #5149 bug: lowering.py and codegen/superdsc.py change the compiled
    code but were not in the key. The walk must list them."""
    modules = dict(package_key._module_files(torch_spyre.__path__, "torch_spyre."))
    for name in (
        "torch_spyre._inductor.passes",
        "torch_spyre._inductor.lowering",
        "torch_spyre._inductor.codegen.superdsc",
        "torch_spyre._inductor.config",
    ):
        assert name in modules, f"{name} is missing from the cache-key walk"


def test_extension_module_is_walked_when_present():
    """An extension module (_C*.so) changes the compiled code, so its bytes
    must be hashed. Skipped in a source checkout with no built extensions."""
    modules = dict(package_key._module_files(torch_spyre.__path__, "torch_spyre."))
    if not any(p.endswith(".so") for p in modules.values()):
        pytest.skip("no extension module in this install")
    assert "torch_spyre._C" in modules


def test_key_changes_when_a_non_pass_file_changes(monkeypatch):
    """An edit to lowering.py must change the key: that is the #5149 bug.
    _module_bytes is the reader seam; patching it simulates the edit without
    touching the installed tree."""
    unpatched = package_key.torch_spyre_key()
    real_reader = package_key._module_bytes

    def edited_reader(path: str) -> bytes:
        data = real_reader(path)
        if Path(path).name == "lowering.py":
            data += b"\n# an edit\n"
        return data

    monkeypatch.setattr(package_key, "_module_bytes", edited_reader)
    # The first call above populated the per-process cache; the patched key
    # must be computed afresh, not recalled.
    package_key.torch_spyre_key.cache_clear()
    assert package_key.torch_spyre_key() != unpatched


# CustomPreSchedulingPasses builds its own pass list; the others take one.
_PIPELINE_CLASSES = (
    passes.CustomPreGradPasses,
    passes.CustomPrePasses,
    passes.CustomPostPasses,
    passes.CustomPreFusionPasses,
    passes.CustomPostFusionPasses,
    passes.CustomPreSchedulingPasses,
)


@pytest.mark.parametrize(
    "pipeline_cls", _PIPELINE_CLASSES, ids=lambda cls: cls.__name__
)
def test_uuid_includes_the_package_key(pipeline_cls, monkeypatch):
    """Every pipeline's uuid() must fold in torch_spyre_key, so an edit
    anywhere in the package invalidates the Inductor caches for all of them."""
    pipeline = (
        pipeline_cls()
        if pipeline_cls is passes.CustomPreSchedulingPasses
        else pipeline_cls([_noop_pass])
    )
    assert package_key.torch_spyre_key() in pipeline.uuid()
    with monkeypatch.context() as m:
        m.setattr(passes, "torch_spyre_key", lambda: "package-key-one")
        with_one = pipeline.uuid()
        m.setattr(passes, "torch_spyre_key", lambda: "package-key-two")
        with_two = pipeline.uuid()
    assert with_one != with_two


def test_pool_unsafe_setting_reaches_the_inductor_cache_key():
    """config.pool_unsafe decides whether the pool lowering raises, so it must
    be part of the key. It was a direct os.environ read in lowering.py before
    #5149, invisible to save_config_portable."""
    with config.patch(pool_unsafe=True):
        assert (
            config.save_config_portable(
                ignore_private_configs=False, readonly_values=True
            )["pool_unsafe"]
            is True
        )
    assert (
        config.save_config_portable(ignore_private_configs=False, readonly_values=True)[
            "pool_unsafe"
        ]
        is False
    )
