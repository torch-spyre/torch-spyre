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

"""Read the upstream_beta test configs: file blocks, test entries and dtype rules."""

from dataclasses import dataclass
from pathlib import Path

import yaml


# The upstream-beta configs, which the upstream-beta Jenkins job runs. Other
# configs (e.g. the per-model torch_spyre_tests ones) can list the same test
# many times, and a crash id can't tell which of them ran it.
CONFIG_GLOB = "tests/configs/upstream_tests_beta/*.yaml"


def platform_tags(group):
    return tuple(
        sorted(
            str(t) for t in (group.get("tags") or []) if str(t).startswith("platform__")
        )
    )


@dataclass
class Block:
    config: Path  # tests/configs/.../test_ops.yaml (relative to torch-spyre)
    index: int  # position in test_suite_config.files
    path: str  # ${TORCH_ROOT}/test/test_ops.py
    unlisted: str  # unlisted_test_mode
    groups: list  # the parsed `tests:` groups
    global_dtypes: frozenset | None = None  # global.supported_dtypes (None: no filter)


# The framework's defaults when a config leaves these out
# (tests/oot_framework/oot_test_config_models.py: TestEntry.mode,
# FileEntry.unlisted_test_mode).
DEFAULT_MODE = "mandatory_success"
DEFAULT_UNLISTED_MODE = "xfail"


def entry_mode(group):
    """A test entry's mode, with the framework's default when `mode:` is left out."""
    return group.get("mode", DEFAULT_MODE)


def config_blocks(root, configs=CONFIG_GLOB):
    """Every files[] block of every config under tests/configs."""
    blocks = []
    for p in sorted(Path(root).glob(configs)):
        try:
            cfg = yaml.safe_load(p.read_text()) or {}
        except yaml.YAMLError:
            continue
        suite = cfg.get("test_suite_config") or {}
        files = suite.get("files") or []
        gd = (suite.get("global") or {}).get("supported_dtypes")
        gdt = (
            frozenset(
                canonical(d["name"])
                for d in gd
                if isinstance(d, dict) and d.get("name")
            )
            if gd
            else None
        )
        for i, f in enumerate(files):
            if isinstance(f, dict) and f.get("path"):
                blocks.append(
                    Block(
                        p.relative_to(root),
                        i,
                        f["path"],
                        f.get("unlisted_test_mode", DEFAULT_UNLISTED_MODE),
                        f.get("tests") or [],
                        gdt,
                    )
                )
    return blocks


def canonical(dtype):
    return {"half": "float16"}.get(dtype, dtype)


def dtype_runs(group, dtype, global_dtypes):
    """Whether the framework runs a variant of this dtype under this entry
    (oot_test_base_common._should_run): not excluded, and listed in the entry's
    dtypes.include, or in the config's global supported_dtypes (or there is
    no global filter). Each file runs under its own config's global, also in
    merged runs (torch-spyre #7144)."""
    d = canonical(dtype)
    edits = (group.get("edits") or {}).get("dtypes") or {}

    def names(key):
        return {
            canonical(i["name"]) for i in edits.get(key) or [] if isinstance(i, dict)
        }

    if d in names("exclude"):
        return False
    if d in names("include") or global_dtypes is None:
        return True
    return d in global_dtypes


def excluded_items(group, kind):
    items = (((group.get("edits") or {}).get(kind) or {}).get("exclude")) or []
    return {i["name"] for i in items if isinstance(i, dict) and i.get("name")}
