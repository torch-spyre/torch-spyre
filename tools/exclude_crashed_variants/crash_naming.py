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

"""Test, op and dtype names, derived the way torch-spyre's test framework does.

Mirrors ``oot_test_utilities._extract_op_name_from_method`` and
``oot_test_matching.extract_dtype_from_name`` in ``tests/oot_framework``.
"""

import ast
from pathlib import Path

import regex as re


DEFAULT_DEVICE = "spyre"


# DTYPE_STR_MAP's keys, used only if oot_test_constants.py can't be read.
# Longest first, as DTYPE_NAMES_ORDERED is: a name must be tried before any
# name it ends with (float8_e4m3fnuz before float8_e4m3fn).
FALLBACK_DTYPES = [
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float8_e4m3fn",
    "float8_e5m2",
    "complex128",
    "complex64",
    "complex32",
    "bfloat16",
    "float16",
    "float32",
    "float64",
    "uint16",
    "uint32",
    "uint64",
    "int16",
    "int32",
    "int64",
    "uint8",
    "int8",
    "bool",
    "half",
]


# ---------------------------------------------------------------------------
# 2. Naming rules, as torch-spyre's test framework applies them
# ---------------------------------------------------------------------------
def dtype_names(torch_spyre):
    """DTYPE_NAMES_ORDERED from tests/oot_framework/oot_test_constants.py,
    read without importing it (it imports torch)."""
    p = Path(torch_spyre) / "tests" / "oot_framework" / "oot_test_constants.py"
    try:
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            target = (
                node.target
                if isinstance(node, ast.AnnAssign)
                else node.targets[0]
                if isinstance(node, ast.Assign)
                else None
            )
            if isinstance(target, ast.Name) and target.id == "DTYPE_STR_MAP":
                keys = [k.value for k in node.value.keys]
                return sorted(keys, key=len, reverse=True)
    except (OSError, SyntaxError, AttributeError):
        pass
    return sorted(FALLBACK_DTYPES, key=len, reverse=True)


def extract_dtype(method, dtypes):
    """oot_test_matching.extract_dtype_from_name."""
    for d in dtypes:
        if f"_{d}_" in method or method.endswith(f"_{d}"):
            return d
    return None


def extract_op(method, base, device=DEFAULT_DEVICE):
    """oot_test_utilities._extract_op_name_from_method."""
    if not method.startswith(base + "_"):
        return None
    rest = method[len(base) + 1 :]
    infix = f"_{device}_"
    if infix in rest:
        return rest.split(infix)[0]
    suffix = f"_{device}"
    if rest.endswith(suffix) and rest != device:
        return rest[: -len(suffix)]
    return None


def split_node(node, device=DEFAULT_DEVICE):
    """node id -> (test file stem, config class name, method name)."""
    parts = node.split("::")
    stem = Path(parts[0]).name[:-3] if parts[0].endswith(".py") else Path(parts[0]).name
    stem = re.sub(r"__oot_wrapper$", "", stem)
    cls, meth = parts[-2], parts[-1]
    # the instantiated class: <Base><DEVICE>, e.g. TestCommonSPYRE or, with the
    # generic backend name, LxPlanningTwoOpReductionTestPRIVATEUSE1
    for suffix in (device.upper(), "PRIVATEUSE1"):
        if cls.endswith(suffix) and len(cls) > len(suffix):
            cls = cls[: -len(suffix)]
            break
    return stem, cls, meth


def source_test_names(pytorch_root, stem, cls):
    """test_* methods of class `cls` in pytorch's test/**/<stem>.py."""
    if not pytorch_root:
        return []
    names = []
    for p in Path(pytorch_root, "test").rglob(f"{stem}.py"):
        try:
            tree = ast.parse(p.read_text())
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls:
                names += [
                    f.name
                    for f in node.body
                    if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and f.name.startswith("test")
                ]
    return names


def base_test(method, candidates):
    """The longest candidate test name that `method` was instantiated from."""
    hits = [c for c in candidates if method == c or method.startswith(c + "_")]
    return max(hits, key=len) if hits else None
