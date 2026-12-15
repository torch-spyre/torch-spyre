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


_ALLOWED_CALLEES = {
    name
    for name, value in vars(loop_node).items()
    if callable(value) and getattr(value, "__module__", None) == loop_node.__name__
} | {"len", "id", "isinstance", "hasattr", "getattr"}


def _callee(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_plain_read(node, parent):
    """Whether the load ``node`` (``<x>.operations``) reads the list without
    naming how: Bfinal's guarded container refuses such a read. ``len``, ``in``,
    ``append``, a slice from a ``len()`` mark, and handing the list to a
    ``loop_node`` accessor or helper are allowed."""
    if isinstance(parent, ast.Attribute):
        return parent.attr not in ("append", "real")
    if isinstance(parent, ast.Call) and node in parent.args:
        return _callee(parent.func) not in _ALLOWED_CALLEES
    if isinstance(parent, ast.Compare) and node in parent.comparators:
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
    }
    allowed = {
        "counts": "len(graph.operations)",
        "asks_in": "x in graph.operations",
        "appends": "graph.operations.append(x)",
        "slices_from_a_mark": "graph.operations[mark:]",
        "names_flat_view": "flat_view(graph.operations)",
        "names_all_ops": "all_ops(graph.operations)",
        "names_walk_ops": "walk_ops(graph.operations)",
        "edits_through_a_helper": "remove_op(graph.operations, x)",
        "probes": "isinstance(graph.operations, list)",
    }
    source = "".join(
        f"def {name}():\n    {body}\n" for name, body in {**read, **allowed}.items()
    )
    assert _plain_reads_in(source) == dict.fromkeys(read, 1)


# Why a read is still plain. Each loop-queries stage deletes its entries; the
# check fails on a read that is not listed, and on an entry that no longer reads.
_B3 = "B3: a pre-scheduling pass, onto all_ops or flat_view"
_B4 = "B4: scratchpad positions (LoopProgram slots index the flat view)"
_RUNNER = "Bfinal: the pass runner, or __call__ before the guard is installed"
_PROBE = "Bfinal: a type probe or an identity key"
_FORMAT = "Bfinal: format_operations prints the nesting, so it needs a walk"
_SUBGRAPH = "a body subgraph's own list, not graph.operations"

_UNMIGRATED_READS: dict[str, tuple[str, ...]] = {
    "deadcode_elimination.py::live_operations": (_B3,),
    "deadcode_elimination.py::deadcode_elimination": (_B3,),
    "element_arrangement.py::validate_ops": (_B3,),
    "element_arrangement.py::_mark_mismatched_ea": (_B3,),
    "element_arrangement.py::insert_ea_shuffle": (_B3,),
    "enforce_indirect_access_layout.py::_insert_relayout_copy": (_B3,),
    "enforce_indirect_access_layout.py::enforce_indirect_access_layout": (_B3,),
    "fold_shared_indirect_dims.py::fold_shared_indirect_dims": (
        _B3,
        _B3,
    ),
    "insert_restickify.py::insert_restickify": (_B3,),
    "insert_restickify.py::finalize_layouts": (_B3,),
    "insert_restickify.py::insert_post_mutation_restickify": (_B3,),
    "insert_restickify.py::validate_no_restickify_on_mutation_targets": (_B3,),
    "loop_carries.py::apply_loop_carries": (_PROBE,),
    "loop_queries.py::LoopProgram.__init__": (_PROBE,),
    "nonstick_dim_order.py::_insert_mutation_relayout_copy": (_B3,),
    "optimize_restickify.py::optimize_restickify_locations": (_B3,),
    "padding.py::insert_bmm_padding": (_B3,),
    "padding.py::_clone_input_for_padding": (
        _B3,
        _B3,
    ),
    "padding.py::insert_restickify_padding": (_B3,),
    "padding.py::insert_staggered_ea_padding": (_B3,),
    "pass_utils.py::output_is_indirectly_mutated": (_B3,),
    "passes.py::_log_after_pass": (_FORMAT,),
    "passes.py::_flat_operations": (
        _RUNNER,
        _RUNNER,
    ),
    "passes.py::CustomPreSchedulingPasses.__call__": (
        _RUNNER,
        _FORMAT,
        _FORMAT,
        _B3,
        _B3,
    ),
    "passes.py::CustomPreSchedulingPasses._run_one_pass": (_B3,),
    "propagate_layouts.py::propagate_spyre_tensor_layouts": (
        _B3,
        _B3,
        _B3,
    ),
    "read_copy_elision.py::project_transport_read_copies": (_B3,),
    "read_copy_elision.py::elide_proven_read_copies": (_B3,),
    "scratchpad/allocator.py::_mutation_target_names": (_B4,),
    "scratchpad/allocator.py::_extern_kernel_in_live_range": (
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::_multi_output_extern_kernel_in_live_range": (_B4,),
    "scratchpad/allocator.py::_collective_accesses_buffer": (_B4,),
    "scratchpad/allocator.py::validated_drain_plans": (
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::_post_loop_collective_accesses": (
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::_read_after_mutation": (_B4,),
    "scratchpad/allocator.py::ScratchpadAllocator._is_index_or_indirectly_accessed": (
        _B4,
    ),
    "scratchpad/allocator.py::ScratchpadAllocator._residency_reasons": (_B4,),
    "scratchpad/allocator.py::ScratchpadAllocator._restickify_barrier": (
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::ScratchpadAllocator._restickify_read_is_core_local": (
        _B4,
    ),
    "scratchpad/allocator.py::ScratchpadAllocator._build_bound_buffers": (_B4,),
    "scratchpad/allocator.py::ScratchpadAllocator._determine_in_place": (_B4,),
    "scratchpad/allocator.py::ScratchpadAllocator._append_lx_relayout_destinations": (
        _B4,
    ),
    "scratchpad/allocator.py::ScratchpadAllocator._log_lx_pinning": (_B4,),
    "scratchpad/allocator.py::ScratchpadAllocator._push_allocation": (_B4,),
    "scratchpad/allocator.py::_fused_layout_group_ops": (
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::_fp8_matmul_consumer_seeds": (
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::commit_divisions": (_B4,),
    "scratchpad/allocator.py::log_solver_decisions": (_B4,),
    "scratchpad/allocator.py::CoOptimizingAllocator._prepare_buffers": (
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::CoOptimizingAllocator._solve": (
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::CoOptimizingAllocator._stage_collective_outputs": (
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::CoOptimizingAllocator._get_spill_reasons": (
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::CoOptimizingAllocator._division_map": (
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::CoOptimizingAllocator._determine_in_place_division_invariant": (
        _B4,
    ),
    "scratchpad/allocator.py::CoOptimizingAllocator._build_cd_bound_buffers": (
        _B4,
        _B4,
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/allocator.py::CoOptimizingAllocator._add_carry_writer_edges": (_B4,),
    "scratchpad/coarse_tiling.py::derive_tiling_groups": (_B4,),
    "scratchpad/coarse_tiling.py::_derive_hint_id_base": (_B4,),
    "scratchpad/coarse_tiling.py::_derive_group_idx_offset": (_B4,),
    "scratchpad/coarse_tiling.py::apply_tilings": (
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/coarse_tiling.py::chosen_tilings": (_B4,),
    "scratchpad/coarse_tiling.py::planned_splits": (_B4,),
    "scratchpad/coarse_tiling.py::_SolveTilingContext.__init__": (_B4,),
    "scratchpad/coarse_tiling.py::_tile_planner_groups": (
        _B4,
        _B4,
    ),
    "scratchpad/coarse_tiling.py::apply_planner_tilings": (
        _B4,
        _B4,
    ),
    "scratchpad/graph_editor.py::GraphEditor.push_allocation_with_clone": (_B4,),
    "scratchpad/graph_editor.py::GraphEditor._place_clone": (_B4,),
    "scratchpad/graph_editor.py::GraphEditor._last_writer": (_B4,),
    "scratchpad/graph_editor.py::GraphEditor.all_uses_are_rewritable": (_B4,),
    "scratchpad/lx_context_switching.py::_select_bracket_targets": (_B4,),
    "scratchpad/lx_relayout.py::_is_activation_source": (_B4,),
    "scratchpad/lx_relayout.py::_persistent_scatter_storage_safe": (_B4,),
    "scratchpad/lx_relayout.py::prefix_lx_gather_source": (
        _B4,
        _B4,
    ),
    "scratchpad/lx_relayout.py::local_lx_subrange_geometry": (_B4,),
    "scratchpad/lx_relayout.py::local_lx_subrange_source": (_B4,),
    "scratchpad/lx_relayout.py::collect_lx_relayout_plans": (
        _B4,
        _B4,
    ),
    "scratchpad/lx_relayout.py::anchor_lx_relayout_ownership": (_B4,),
    "scratchpad/lx_relayout.py::anchor_lx_relayout_ownership.direct_consumers_match": (
        _B4,
    ),
    "scratchpad/utils.py::mem_usage_by_buf": (_B4,),
    "scratchpad/utils.py::storage_has_single_writer": (_B4,),
    "scratchpad/utils.py::buffer_not_read_in_full": (_B4,),
    "scratchpad/utils.py::ops_in_offset_mutation_component": (
        _B4,
        _B4,
        _B4,
    ),
    "scratchpad/utils.py::get_buffer_users": (_B4,),
    "scratchpad/utils.py::_get_buffer_user_deps": (_B4,),
    "scratchpad/utils.py::_would_produce_lx_back_gap": (_B4,),
    "sharded_hbm.py::plan_sharded_hbm": (
        _B3,
        _B3,
    ),
    "split_multi_ops.py::_lower_fx_node": (_B3,),
    "split_multi_ops.py::split_multi_ops": (_B3,),
    "work_division.py::work_distribution": (_B3,),
    "work_division.py::cost_model_matmul_division": (_B3,),
    "work_division.py::defer_work_division": (_B3,),
    "work_division.py::divide_deferred_ops": (_B3,),
    "wsr/coarse_tile_span_overflow.py::span_overflow_groups": (
        _B3,
        _B3,
    ),
    "wsr/for_each_tile_lowering.py::_index_buffers": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::_counter_indexed_writes": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::_write_at_loop_var": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::_stacking_carry_indices": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::lookup_marker_dim": (_PROBE,),
    "wsr/for_each_tile_lowering.py::_recordable_op_names._walk": (_SUBGRAPH,),
    "wsr/for_each_tile_lowering.py::split_multi_ops_in_while_loop_bodies.visit": (
        _SUBGRAPH,
    ),
    "wsr/for_each_tile_lowering.py::splice_while_loops": (
        _FORMAT,
        _FORMAT,
    ),
    "wsr/loop_tiling_lowering.py::_plan_carries": (_B3,),
    "wsr/loop_tiling_lowering.py::_lower_group": (_B3,),
    "wsr/loop_tiling_lowering.py::lower_loop_tiling": (_B3,),
    "wsr/loop_tiling_lowering.py::tile_groups": (_B3,),
    "wsr/propagate_named_dims.py::_propagate_named_dims_impl": (_B3,),
    "wsr/propagate_named_dims.py::_graph_has_named_dims_hint": (_B3,),
    "wsr/propagate_named_dims.py::validate_named_dims": (_B3,),
    "wsr/propagate_named_dims.py::assign_dim_hints": (_B3,),
    "wsr/while_loop_bridge.py::_rewire_accumulator_output": (
        _B3,
        _B3,
    ),
    "wsr/while_loop_bridge.py::elide_forwarded_carry_copies": (_B3,),
    "wsr/while_loop_bridge.py::_repoint_refs_to_buffer": (_B3,),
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
