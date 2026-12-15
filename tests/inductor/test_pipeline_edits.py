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

import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import torch_spyre  # noqa: F401  registers the "spyre" device
from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor import loop_node, passes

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


def test_the_recorder_fails_when_a_pass_rebinds_operations():
    # A rebound list would leave every later raw edit unrecorded.
    def rebinding(self, graph):
        graph.operations = list(graph.operations)

    graph = SimpleNamespace(operations=[_Op("a")])
    with mock.patch.object(passes.CustomPreSchedulingPasses, "__call__", rebinding):
        with pytest.raises(AssertionError, match="rebound graph.operations"):
            with record_raw_edits():
                passes.CustomPreSchedulingPasses.__call__(object(), graph)


def test_the_recorder_fails_when_the_pipeline_never_runs():
    with pytest.raises(AssertionError, match="never ran"):
        with record_raw_edits():
            pass


_EDIT_METHODS = {"insert", "remove", "pop", "extend", "clear", "sort", "reverse"}


def _is_operations(node):
    return (isinstance(node, ast.Attribute) and node.attr == "operations") or (
        isinstance(node, ast.Name) and node.id == "operations"
    )


def _raw_edits_in(source):
    """The lines of ``source`` that edit ``<x>.operations`` or a name
    ``operations`` in place: an edit method, item or slice assignment, ``del``
    or ``+=``. Static, so it also sees paths no compiled case takes."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in _EDIT_METHODS
                and _is_operations(func.value)
            ):
                lines.append(node.lineno)
        elif isinstance(node, (ast.Assign, ast.Delete)):
            if any(
                isinstance(t, ast.Subscript) and _is_operations(t.value)
                for t in node.targets
            ):
                lines.append(node.lineno)
        elif isinstance(node, ast.AugAssign):
            target = node.target
            if _is_operations(target) or (
                isinstance(target, ast.Subscript) and _is_operations(target.value)
            ):
                lines.append(node.lineno)
    return sorted(lines)


def test_the_static_check_finds_each_form_of_raw_edit():
    source = (
        "graph.operations.insert(0, x)\n"
        "operations.remove(x)\n"
        "graph.operations[i] = x\n"
        "operations[:] = xs\n"
        "del operations[0]\n"
        "graph.operations += xs\n"
        "graph.operations.append(x)\n"
        "body_ops.insert(0, x)\n"
        "for op in graph.operations:\n"
        "    pass\n"
    )
    assert _raw_edits_in(source) == [1, 2, 3, 4, 5, 6]


def test_no_production_module_edits_operations_in_place():
    inductor = Path(passes.__file__).parent
    found = {
        str(path.relative_to(inductor)): lines
        for path in sorted(inductor.rglob("*.py"))
        if path.name != "loop_node.py" and (lines := _raw_edits_in(path.read_text()))
    }
    assert found == {}, f"raw edits of operations outside loop_node: {found}"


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
