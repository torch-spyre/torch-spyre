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

"""Pre-scheduling edits ``graph.operations`` only through the ``loop_node`` helpers.

Loop queries B (#6675) turns ``graph.operations`` into a guarded container. These
tests pin the part that holds now: no production pass edits the list in place
(``insert``, ``remove``, item assignment, ...) except ``loop_node``.
"""

import contextlib

import pytest
import torch

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor import loop_node

import test_loop_advance
from utils_inductor import EditRecordingList, record_raw_edits


class _Op:
    """Stands in for an operation: the helpers here only name and compare ops."""

    def __init__(self, name):
        self.name = name

    def get_name(self):
        return self.name


def test_the_recorder_ignores_tests_loop_node_and_append():
    a, b, c = _Op("a"), _Op("b"), _Op("c")
    ops = EditRecordingList([a])
    ops.insert(0, b)
    ops[0] = b
    ops.append(c)
    loop_node.insert_before(ops, a, _Op("d"))
    loop_node.remove_op(ops, c)
    assert ops.edits == []
    assert [op.name for op in ops] == ["b", "d", "a"]


def test_the_recorder_records_an_edit_from_a_production_module():
    g = {"__name__": "torch_spyre._inductor.probe"}
    exec("def edit(ops, x):\n    ops.remove(x)\n", g)
    a = _Op("a")
    ops = EditRecordingList([a])
    g["edit"](ops, a)
    assert [method for method, _path, _line in ops.edits] == ["remove"]
    assert list(ops) == []


def _padded_mm_constants():
    # The unaligned K of test_dedup_constants.test_constants_at_front: padding K
    # makes constants, which dedup_constants hoists to the front.
    a = torch.randn(4, 65, dtype=torch.float16)
    b = torch.randn(65, 32, dtype=torch.float16)
    return torch.mm, (a, b), None


_CASES = {
    **test_loop_advance.CORPUS,
    "padded_mm_constants": _padded_mm_constants,
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_pipeline_edits_operations_only_through_loop_node(case):
    fn, args, ctx = _CASES[case]()
    torch._dynamo.reset()
    with (
        record_raw_edits() as edits,
        torch._inductor.config.patch(force_disable_caches=True),
        ctx if ctx is not None else contextlib.nullcontext(),
    ):
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        compiled(*(a.to(DEVICE_NAME) for a in args))
    assert edits == [], f"raw edits of graph.operations: {edits}"
