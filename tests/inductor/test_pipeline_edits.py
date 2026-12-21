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


# The public loop_node helpers, called by bare name or as ``loop_node.<name>``. A
# method call (``x.expand(...)``) or a private helper is not one of them.
_ALLOWED_CALLEES = {
    name
    for name, value in vars(loop_node).items()
    if callable(value)
    and getattr(value, "__module__", None) == loop_node.__name__
    and not name.startswith("_")
} | {"len", "id", "isinstance", "hasattr", "getattr"}


def _callee(func):
    if isinstance(func, ast.Name):
        return func.id
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "loop_node"
    ):
        return func.attr
    return None


def _is_plain_read(node, parent):
    """Whether the load ``node`` (``<x>.operations``) reads the list without
    naming how: the guarded container refuses such a read. ``len``, ``in``,
    ``is``, ``append``, a slice from a ``len()`` mark, and handing the list to a
    ``loop_node`` accessor or helper are allowed."""
    if isinstance(parent, ast.Attribute):
        return parent.attr != "append"
    if isinstance(parent, ast.Call) and node in parent.args:
        return _callee(parent.func) not in _ALLOWED_CALLEES
    if isinstance(parent, ast.Compare):
        # An identity check (the pipeline's rebinding check) reads no entry.
        if all(isinstance(o, (ast.Is, ast.IsNot)) for o in parent.ops):
            return False
        if node in parent.comparators:
            return not all(isinstance(o, (ast.In, ast.NotIn)) for o in parent.ops)
    if isinstance(parent, ast.Subscript) and parent.value is node:
        sl = parent.slice
        from_a_mark = (
            isinstance(sl, ast.Slice)
            and sl.lower is not None
            and sl.upper is None
            and sl.step is None
        )
        return not from_a_mark
    return True


def _plain_reads_in(source):
    """Per enclosing function (its qualname, ``"<module>"`` at top level), the
    number of plain reads of ``<x>.operations`` in ``source``.

    Static, so it also sees paths no compiled case takes. It sees only an
    attribute named ``operations``: ``getattr(graph, "operations")`` is
    invisible, and a helper that iterates a parameter its caller filled with the
    raw list is flagged at the call site, as an argument read."""
    counts: dict[str, int] = {}

    def visit(node, scope, parent):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = (*scope, node.name)
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "operations"
            and isinstance(node.ctx, ast.Load)
            and _is_plain_read(node, parent)
        ):
            key = ".".join(scope) or "<module>"
            counts[key] = counts.get(key, 0) + 1
        for child in ast.iter_child_nodes(node):
            visit(child, scope, node)

    visit(ast.parse(source), (), None)
    return counts


def test_the_read_check_flags_each_plain_read():
    read = {
        "iterates": "for op in graph.operations:\n        pass",
        "comprehends": "[op for op in graph.operations]",
        "snapshots": "list(graph.operations)",
        "indexes": "graph.operations[0]",
        "asks_index": "graph.operations.index(x)",
        "aliases": "ops = graph.operations",
        "hands_on": "helper(graph.operations)",
        "hands_to_a_method": "x.expand(graph.operations)",
        "hands_to_a_private_helper": "_move(graph.operations, x)",
    }
    allowed = {
        "counts": "len(graph.operations)",
        "asks_in": "x in graph.operations",
        "appends": "graph.operations.append(x)",
        "slices_from_a_mark": "graph.operations[mark:]",
        "names_flat_view": "flat_view(graph.operations)",
        "names_all_ops": "all_ops(graph.operations)",
        "names_walk_ops": "walk_ops(graph.operations)",
        "names_the_module": "loop_node.all_ops(graph.operations)",
        "edits_through_a_helper": "remove_op(graph.operations, x)",
        "probes": "isinstance(graph.operations, list)",
        "asks_identity": "graph.operations is not x",
    }
    source = "".join(
        f"def {name}():\n    {body}\n" for name, body in {**read, **allowed}.items()
    )
    assert _plain_reads_in(source) == dict.fromkeys(read, 1)


# Why a read is still plain. Each loop-queries stage deletes its entries; the
# check fails on a read that is not listed, and on an entry that no longer reads.
# It compares counts per function, so a read swapped for another in the same
# function, or moved within it, passes.
_SUBGRAPH = "a body subgraph's own list, not graph.operations"

_UNMIGRATED_READS: dict[str, tuple[str, ...]] = {
    "wsr/for_each_tile_lowering.py::_index_buffers": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::_counter_indexed_writes": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::_write_at_loop_var": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::_stacking_carry_indices": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::_recordable_op_names._walk": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::split_multi_ops_in_while_loop_bodies.visit": (
        _SUBGRAPH,
    ),
    "wsr/while_loop_bridge.py::splice_while_loop": (_SUBGRAPH,),
}


def test_every_plain_read_of_operations_is_migrated_or_listed():
    inductor = Path(passes.__file__).parent
    found = {
        f"{path.relative_to(inductor)}::{scope}": count
        for path in sorted(inductor.rglob("*.py"))
        if path.name != "loop_node.py"
        for scope, count in _plain_reads_in(path.read_text()).items()
    }
    listed = {key: len(reasons) for key, reasons in _UNMIGRATED_READS.items()}
    unlisted = {k: n for k, n in found.items() if listed.get(k) != n}
    stale = {k: n for k, n in listed.items() if found.get(k) != n}
    assert not unlisted and not stale, (
        f"plain reads of operations not listed (or miscounted): {unlisted}; "
        f"listed but not found (or miscounted): {stale}"
    )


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


# ------------------------------------------------- the guard on graph.operations


def _compile_with_probe(monkeypatch, case, probe):
    """Compile ``case`` with ``probe`` appended to the pipeline as a pass named
    ``probe``. Returns what the compile raised, or None."""
    original = passes.CustomPreSchedulingPasses._run_pass_loop

    def run_pass_loop(self, graph):
        saved = self.passes
        self.passes = [*saved, probe]
        try:
            return original(self, graph)
        finally:
            self.passes = saved

    monkeypatch.setattr(
        passes.CustomPreSchedulingPasses, "_run_pass_loop", run_pass_loop
    )
    fn, args, ctx = case()
    torch._dynamo.reset()
    with (
        torch._inductor.config.patch(force_disable_caches=True),
        ctx if ctx is not None else contextlib.nullcontext(),
    ):
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        compiled(*(a.to(DEVICE_NAME) for a in args))


def _loop_free_add():
    a = torch.randn(64, 64, dtype=torch.float16)
    return torch.add, (a, a), None


def test_the_guard_is_installed_for_a_loop_free_graph(monkeypatch):
    seen = {}

    def probe(graph):
        seen["type"] = type(graph.operations)
        with pytest.raises(TypeError, match="flat_view"):
            list(graph.operations)
        seen["checked"] = True

    _compile_with_probe(monkeypatch, _loop_free_add, probe)
    assert seen == {"type": loop_node.GuardedOperations, "checked": True}


def test_the_scheduler_gets_the_real_list(monkeypatch):
    from torch._inductor.scheduler import Scheduler

    seen = []
    original = Scheduler.__init__

    def init(self, nodes, *a, **k):
        seen.append(type(nodes))
        return original(self, nodes, *a, **k)

    monkeypatch.setattr(Scheduler, "__init__", init)
    _compile_with_probe(monkeypatch, _loop_free_add, lambda graph: None)
    assert seen and all(t is list for t in seen)


def test_an_error_in_a_pass_leaves_the_real_flat_list(monkeypatch):
    captured = []

    def probe(graph):
        captured.append(graph)
        raise RuntimeError("probe failed on purpose")

    with pytest.raises(Exception, match="probe failed on purpose"):
        _compile_with_probe(monkeypatch, test_loop_advance.CORPUS["split_m"], probe)
    (graph,) = captured
    assert type(graph.operations) is list
    assert not loop_node.has_loop_nodes(graph.operations)


def test_a_pass_that_rebinds_operations_is_named(monkeypatch):
    def probe(graph):
        graph.operations = list(loop_node.top_level(graph.operations))

    with pytest.raises(Exception, match="probe rebound graph.operations"):
        _compile_with_probe(monkeypatch, _loop_free_add, probe)


def test_the_marker_map_is_found_through_the_guard(monkeypatch):
    """splice_while_loops records its marker map from a pass's view and
    lookup_marker_dim reads it through graph.operations: one key for both."""
    from torch_spyre._inductor.wsr import for_each_tile_lowering

    found = []

    def probe(graph):
        key = loop_node.storage_id(graph.operations)
        found.append(bool(for_each_tile_lowering._MARKER_MAPS.get(key)))

    _compile_with_probe(monkeypatch, test_loop_advance.CORPUS["split_m"], probe)
    assert found and all(found)


def test_a_pass_that_rebinds_to_a_view_is_named_and_the_real_list_comes_back(
    monkeypatch,
):
    seen = {}

    def probe(graph):
        seen["graph"] = graph
        seen["real"] = graph.operations.real
        graph.operations = loop_node.flat_view(graph.operations)

    with pytest.raises(Exception, match="probe rebound graph.operations"):
        _compile_with_probe(monkeypatch, _loop_free_add, probe)
    assert seen["graph"].operations is seen["real"]
