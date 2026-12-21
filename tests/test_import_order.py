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

"""Importing torch_spyre works whether or not torch was imported first (#2925).

Each case runs in a fresh interpreter, because import order only matters in a
process that has imported neither package yet. The test process itself has
already imported torch (and, through backend autoload, torch_spyre).
"""

import importlib.util
import json
import os
import site
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_IMPORT_TIMEOUT_S = 300

# Marks the one stdout line the child reports on, so that anything else printed
# during import (a native library, logging) cannot change the result.
_MARKER = "__IMPORT_ORDER_REPORT__"

# Run in the child after the imports under test.
_REPORT = """
import json
import sys
import torch
facts = {"spyre_registered": hasattr(torch, "spyre"), "torch_file": torch.__file__}
if hasattr(torch, "spyre"):
    facts["device"] = torch.device("spyre").type
    # Import alone must not start the device runtime (open the card).
    facts["runtime_started"] = torch.spyre._impl._initialized
ts = sys.modules["torch_spyre"]
facts["torch_spyre_file"] = ts.__file__
facts["deferred"] = ts._autoload_deferred
facts["ran"] = getattr(ts._autoload, "_ran", False)
print(MARKER, json.dumps(facts))
""".replace("MARKER", repr(_MARKER))

# Run in the child before anything is imported, for a child that is expected to
# fail. find_spec() on a top-level name does not import the package.
_REPORT_ORIGINS = """
import importlib.util
import json
print(MARKER, json.dumps({
    "torch_spyre_file": importlib.util.find_spec("torch_spyre").origin,
    "torch_file": importlib.util.find_spec("torch").origin,
}))
""".replace("MARKER", repr(_MARKER))

# Makes the backend load fail inside _autoload_impl() and nowhere else: the module
# body of torch_spyre never imports torch_spyre.ops.eager, and _autoload_impl()
# imports it only after it has registered the device with torch.
_BREAK_LOAD = 'import sys\nsys.modules["torch_spyre.ops.eager"] = None\n'
_LOAD_ERROR = "import of torch_spyre.ops.eager halted"
# Printed by torch_spyre's _load() when torch called it (#3659).
_BANNER = "torch_spyre backend autoload failed"
# torch's RuntimeError around an exception from a backend's autoload hook.
_TORCH_WRAPPER = "Failed to load the backend extension"
_RETRY_ERROR = "torch_spyre failed to load earlier in this process"
# Python's line between an exception and the one raised ``from`` it.
_CHAINED = "The above exception was the direct cause of the following exception"


def _package_origin() -> str:
    spec = importlib.util.find_spec("torch_spyre")
    assert spec is not None and spec.origin is not None
    return spec.origin


def _spawn(code: str, autoload: bool, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="1" if autoload else "0")
    # It makes _SpyreImpl start out initialized, so runtime_started would read
    # True without the import having started anything.
    env.pop("IS_INDUCTOR_SPAWNED_SUBPROCESS", None)
    # Make the child find the torch_spyre this process uses, e.g. a source tree
    # this process imported through its working directory while an editable
    # install points elsewhere. For a wheel the root is site-packages, which
    # the child has anyway, and putting it first on PYTHONPATH could make the
    # child pick up another torch than this process did. ``cwd`` is an empty
    # directory, because ``python -c`` puts the working directory first on
    # sys.path, where it could shadow both packages.
    package_root = os.path.realpath(Path(_package_origin()).parent.parent)
    site_dirs = {
        os.path.realpath(p)
        for p in (*site.getsitepackages(), site.getusersitepackages())
    }
    if package_root not in site_dirs:
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (package_root, env.get("PYTHONPATH")) if p
        )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        cwd=cwd,
        env=env,
        text=True,
        timeout=_IMPORT_TIMEOUT_S,
    )


def _report(proc: subprocess.CompletedProcess) -> dict:
    """Parse the child's one marked line and check it used this process's files."""
    reports = [
        line.removeprefix(_MARKER)
        for line in proc.stdout.splitlines()
        if line.startswith(_MARKER)
    ]
    assert len(reports) == 1, proc.stdout
    facts = json.loads(reports[0])
    # The child imported the same packages as this process.
    assert os.path.realpath(facts.pop("torch_spyre_file")) == os.path.realpath(
        _package_origin()
    )
    assert os.path.realpath(facts.pop("torch_file")) == os.path.realpath(torch.__file__)
    return facts


def _run(imports: str, autoload: bool, cwd: Path) -> dict:
    proc = _spawn(imports + "\n" + _REPORT, autoload, cwd)
    assert proc.returncode == 0, proc.stderr
    return _report(proc)


def _run_failing(code: str, cwd: Path) -> subprocess.CompletedProcess:
    """Run ``code`` with the backend load broken; it must exit nonzero."""
    proc = _spawn(_REPORT_ORIGINS + _BREAK_LOAD + code, autoload=True, cwd=cwd)
    assert proc.returncode != 0
    assert _report(proc) == {}
    return proc


@pytest.mark.parametrize(
    "imports, deferred",
    [
        # The #2925 order: torch's autoload hook runs during the `import torch`
        # inside torch_spyre/__init__.py, so the load waits for the module.
        ("import torch_spyre", True),
        # torch imports the whole package, then calls the hook itself.
        ("import torch\nimport torch_spyre", False),
    ],
    ids=["torch_spyre_first", "torch_first"],
)
def test_import_registers_device(imports, deferred, tmp_path):
    facts = _run(imports, autoload=True, cwd=tmp_path)
    assert facts == {
        "spyre_registered": True,
        "device": "spyre",
        "runtime_started": False,
        "deferred": deferred,
        "ran": True,
    }


@pytest.mark.parametrize(
    "imports",
    ["import torch_spyre", "import torch\nimport torch_spyre"],
    ids=["torch_spyre_first", "torch_first"],
)
def test_import_without_autoload_registers_nothing(imports, tmp_path):
    # The xdist controller and the sharding tests rely on this: with autoload
    # off, importing torch_spyre leaves torch.spyre unregistered.
    facts = _run(imports, autoload=False, cwd=tmp_path)
    assert facts == {
        "spyre_registered": False,
        "deferred": False,
        "ran": False,
    }


def test_failed_load_torch_first(tmp_path):
    # torch calls the hook and wraps its error, so torch_spyre prints the cause
    # first.
    proc = _run_failing("import torch", tmp_path)
    assert _LOAD_ERROR in proc.stderr
    assert _BANNER in proc.stderr
    assert _TORCH_WRAPPER in proc.stderr


def test_failed_load_torch_spyre_first(tmp_path):
    # The deferred load raises out of `import torch_spyre` itself: no torch
    # wrapper, and the traceback is printed once, by Python.
    proc = _run_failing("import torch_spyre", tmp_path)
    assert _LOAD_ERROR in proc.stderr
    assert _BANNER not in proc.stderr
    assert _TORCH_WRAPPER not in proc.stderr
    assert proc.stderr.count("Traceback (most recent call last)") == 1, proc.stderr


def test_failed_load_cannot_be_retried(tmp_path):
    # After a failed deferred load, the device is already registered with
    # torch, so importing torch_spyre again must fail rather than return a
    # half-loaded backend. The first error is swallowed, as an optional-dependency
    # guard would, so it reaches stderr only chained onto the second.
    proc = _run_failing(
        "try:\n"
        "    import torch_spyre\n"
        "except ImportError:\n"
        "    pass\n"
        "else:\n"
        '    raise SystemExit("the first import did not fail")\n'
        "import torch_spyre\n",
        tmp_path,
    )
    assert _RETRY_ERROR in proc.stderr
    assert _LOAD_ERROR in proc.stderr
    assert _CHAINED in proc.stderr
