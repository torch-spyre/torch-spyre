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

"""How the model-ops runner turns a YAML case into a SampleInput (CPU only)."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from models.runner import make_SampleInput  # noqa: E402


def _getitem_case(shape, dtype, index_entry):
    tensor = {"shape": shape, "stride": None, "dtype": dtype, "init": "rand"}
    return {"op": "torch.getitem", "inputs": [{"tensor": tensor}, index_entry]}


def _decode(entry, op="torch.getitem"):
    case = {"op": op, "inputs": [{"value": 1}, entry]}
    sample = make_SampleInput(case, seed=0, dtype=torch.float16, test_device=None)
    return sample.args[0]


@pytest.mark.parametrize(
    "text, expected",
    [
        # Issue 6326: gemma-4 configs write getitem indices as value strings.
        ("slice(None, 9, None)", slice(None, 9, None)),
        ("slice(0, 1, None)", slice(0, 1, None)),
        ("(Ellipsis, slice(None, 128, None))", (Ellipsis, slice(None, 128, None))),
    ],
)
def test_value_string_with_slice_decodes_to_index(text, expected):
    assert _decode({"value": text}) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("3", 3),
        ("[1, -1]", [1, -1]),
        ("(None, 2)", (None, 2)),
        # Not Python literals: must reach the op unchanged.
        ("cpu", "cpu"),
        ("python.nn_module", "python.nn_module"),
        ("torch.bfloat16", "torch.bfloat16"),
        ("slice(1, 2, 3, 4)", "slice(1, 2, 3, 4)"),
    ],
)
def test_other_value_strings_are_unchanged(text, expected):
    assert _decode({"value": text}) == expected


def test_getitem_with_value_slice_matches_cpu_slice():
    case = _getitem_case([9, 32], "torch.int32", {"value": "slice(None, 9, None)"})
    sample = make_SampleInput(case, seed=0, dtype=torch.int32, test_device=None)
    out = sample.input[sample.args[0]]
    torch.testing.assert_close(out, sample.input[:9], rtol=0, atol=0)
