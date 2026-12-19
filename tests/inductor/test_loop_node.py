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

"""Unit tests for ``loop_node``: the node, the flat view, collapse/expand."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import sympy
import torch
from torch import fx
from torch._inductor.dependencies import MemoryDep, ReadWrites, StarDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    ExternKernel,
    FallbackKernel,
    FixedLayout,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.deadcode_elimination import (
    _has_side_effects,
    deadcode_elimination,
)
from torch_spyre._inductor.loop_facts import (
    counted_loop_path,
    enclosing_loops,
    is_looped,
    node_levels,
    pending_levels,
)
from torch_spyre._inductor.loop_node import LoopMember
from torch_spyre._inductor.loop_node import LoopCarryRecord
from torch_spyre._inductor.loop_node import (
    GuardedOperations,
    LoopNode,
    OpsView,
    all_ops,
    build_pending_loop_nodes,
    building_loop,
    collapse,
    expand,
    flat_view,
    has_loop_nodes,
    known_loop_free,
    hoist_to_front,
    in_building_loop,
    insert_after,
    insert_at_start,
    insert_before,
    insert_on_back_edge,
    move_after,
    move_before,
    owning_list,
    inherit_loop_membership,
    record_member,
    remove_op,
    remove_ops,
    replace_op,
    replace_with_ops,
    request_loop_nodes,
    storage_id,
    top_level,
    top_level_entry,
    walk_ops,
)


def _dep(name):
    return MemoryDep(name, sympy.Integer(0), (), ())


class _Op:
    """A stub op: a name, reads/writes, optional loop_member and layout."""

    def __init__(self, name, gid=None, counts=None, reads=(), writes=None):
        self._name = name
        if gid is not None:
            self.loop_member = LoopMember(
                loop_group_id=tuple(gid),
                loop_count=list(counts),
                loop_tiled_dims=[[] for _ in gid],
                loop_tiled_reduction_dims=[[] for _ in gid],
            )
        self._reads = [_dep(r) for r in reads]
        self._writes = [_dep(w) for w in (writes if writes is not None else [name])]
        self.layout = None

    def get_name(self):
        return self._name

    def get_operation_name(self):
        return self._name

    def get_device(self):
        return torch.device("cpu")

    def get_outputs(self):
        return [self]

    def get_read_writes(self):
        return ReadWrites(
            OrderedSet(self._reads), OrderedSet(self._writes), OrderedSet()
        )

    def __repr__(self):
        return f"_Op({self._name})"


def _graph(ops):
    return SimpleNamespace(operations=list(ops))


def _names(ops):
    return [op.get_name() for op in ops]


def _node(name, body, trip=4, induction=None):
    return LoopNode(name, body, induction=induction, trip_count=trip)


class TestLoopNode(unittest.TestCase):
    def test_construction_has_scheduler_attributes(self):
        a = _Op("a")
        node = _node("loopnode0", [a], induction=sympy.Symbol("u0"))
        for attr in ("origin_node", "origins", "stream_idx", "mempool"):
            self.assertTrue(hasattr(node, attr), attr)
        # torch's ir.Operation accessors assert the attribute exists.
        self.assertIsNone(node.get_origin_node())
        self.assertEqual(node.get_origins(), OrderedSet())
        self.assertIsNone(node.get_stream_idx())
        self.assertIsNone(node.mempool)
        self.assertEqual(node.get_name(), "loopnode0")
        self.assertEqual(node.get_operation_name(), "loopnode0")
        self.assertEqual(node.name, "loopnode0")
        self.assertFalse(node.is_extern())
        self.assertEqual(node.get_device(), torch.device("cpu"))
        self.assertEqual(node.induction, sympy.Symbol("u0"))
        self.assertIn("loopnode0", repr(node))

    def test_origins_and_origin_node_kept(self):
        origin = object()
        node = LoopNode(
            "n",
            [_Op("a")],
            induction=None,
            trip_count=2,
            origin_node=origin,
            origins=OrderedSet([origin]),
        )
        self.assertIs(node.get_origin_node(), origin)
        self.assertEqual(list(node.get_origins()), [origin])

    def test_nodes_compare_by_identity(self):
        n1, n2 = _node("n1", [_Op("a")]), _node("n2", [_Op("b")])
        self.assertNotEqual(n1, n2)
        lst = [n1, n2]
        lst.remove(n2)
        self.assertEqual(lst, [n1])

    def test_get_outputs_concatenates_body(self):
        a, b, c = _Op("a"), _Op("b"), _Op("c")
        node = _node("outer", [a, _node("inner", [b]), c])
        self.assertEqual(node.get_outputs(), [a, b, c])
        self.assertEqual(node.get_device(), torch.device("cpu"))

    def test_get_read_writes_union_and_mutation_stardep(self):
        target = _Op("acc")
        a = _Op("a", reads=["x"], writes=["a"])
        m = _Op("m", reads=["a", "acc"], writes=["m"])
        m.layout = MagicMock(spec=MutationLayoutSHOULDREMOVE)
        m.layout.get_buffer.return_value = target
        # _mutation_target only accepts a ComputedBuffer.
        m.__class__ = type("_MutOp", (_Op, ComputedBuffer), {})
        node = _node("n", [a, _node("inner", [m])])
        rw = node.get_read_writes()
        self.assertEqual({d.name for d in rw.reads}, {"x", "a", "acc"})
        self.assertIn(StarDep("acc"), rw.writes)
        self.assertEqual(
            {d.name for d in rw.writes if not isinstance(d, StarDep)}, {"a", "m"}
        )
        self.assertEqual(node.mutation_targets(), ["acc"])
        self.assertTrue(node.has_side_effects())
        self.assertTrue(_has_side_effects(node))

    def test_pure_node_has_no_side_effects(self):
        node = _node("n", [_Op("a"), _node("inner", [_Op("b")])])
        self.assertFalse(node.has_side_effects())
        self.assertFalse(_has_side_effects(node))
        self.assertEqual(node.mutation_targets(), [])

    def test_impure_fallback_in_body_has_side_effects(self):
        fb = MagicMock(spec=FallbackKernel)
        fb.has_side_effects.return_value = True
        node = _node("n", [_Op("a"), fb])
        self.assertTrue(node.has_side_effects())
        fb.has_side_effects.return_value = False
        self.assertFalse(node.has_side_effects())


class TestHelpers(unittest.TestCase):
    def test_all_ops_and_owning_list(self):
        a, b, c, d = (_Op(n) for n in "abcd")
        inner = _node("inner", [b, c])
        outer = _node("outer", [inner, d])
        ops = [a, outer]
        self.assertEqual(list(all_ops(ops)), [a, b, c, d])
        self.assertEqual(owning_list(ops, a), (ops, 0))
        self.assertEqual(owning_list(ops, c), (inner.body, 1))
        self.assertEqual(owning_list(ops, inner), (outer.body, 0))
        self.assertIsNone(owning_list(ops, _Op("z")))

    def test_building_loop(self):
        self.assertFalse(in_building_loop())
        with building_loop():
            self.assertTrue(in_building_loop())
            with building_loop():
                self.assertTrue(in_building_loop())
            self.assertTrue(in_building_loop())
        self.assertFalse(in_building_loop())

    def test_building_loop_resets_on_error(self):
        with self.assertRaises(ZeroDivisionError):
            with building_loop():
                1 / 0
        self.assertFalse(in_building_loop())


def _round_trip(test, ops):
    graph = _graph(ops)
    before = list(graph.operations)
    real = graph.operations
    collapse(graph)
    test.assertIs(graph.operations, real, "collapse must edit the list in place")
    collapsed = list(graph.operations)
    test.assertEqual(list(all_ops(collapsed)), before)
    expand(graph)
    test.assertIs(graph.operations, real)
    after = list(graph.operations)
    test.assertEqual(len(after), len(before))
    for x, y in zip(after, before):
        test.assertIs(x, y)
    test.assertEqual(_names(after), _names(before))
    test.assertFalse(any(isinstance(o, LoopNode) for o in after))
    return collapsed


class TestCollapse(unittest.TestCase):
    def test_flat_loop(self):
        pre, a, b, post = (
            _Op("pre"),
            _Op("a", (0,), [4]),
            _Op("b", (0,), [4]),
            _Op("post"),
        )
        out = _round_trip(self, [pre, a, b, post])
        self.assertEqual(len(out), 3)
        self.assertIs(out[0], pre)
        self.assertIs(out[2], post)
        node = out[1]
        self.assertIsInstance(node, LoopNode)
        self.assertEqual(node.body, [a, b])
        self.assertEqual(node.trip_count, 4)
        self.assertIsNone(node.induction)

    def test_nested_loop(self):
        a = _Op("a", (0,), [2])
        b = _Op("b", (0, 1), [2, 8])
        c = _Op("c", (0, 1), [2, 8])
        d = _Op("d", (0,), [2])
        out = _round_trip(self, [a, b, c, d])
        (outer,) = out
        self.assertEqual(outer.trip_count, 2)
        self.assertIs(outer.body[0], a)
        inner = outer.body[1]
        self.assertIsInstance(inner, LoopNode)
        self.assertEqual(inner.body, [b, c])
        self.assertEqual(inner.trip_count, 8)
        self.assertIs(outer.body[2], d)

    def test_two_sibling_loops(self):
        a = _Op("a", (0,), [4])
        mid = _Op("mid")
        b = _Op("b", (1,), [3])
        out = _round_trip(self, [a, mid, b])
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0].body, [a])
        self.assertIs(out[1], mid)
        self.assertEqual(out[2].body, [b])
        self.assertEqual((out[0].trip_count, out[2].trip_count), (4, 3))

    def test_sibling_inner_loops(self):
        ops = [
            _Op("i0", (0, 1), [2, 4]),
            _Op("x", (0,), [2]),
            _Op("j0", (0, 2), [2, 5]),
        ]
        (outer,) = _round_trip(self, ops)
        self.assertEqual(len(outer.body), 3)
        self.assertEqual(outer.body[0].trip_count, 4)
        self.assertIs(outer.body[1], ops[1])
        self.assertEqual(outer.body[2].trip_count, 5)

    def test_ops_between_members_stay_in_span(self):
        # Ops without a group id that sit between two members of a loop are
        # kept in that loop's body, in place.
        a = _Op("a", (0,), [4])
        between = _Op("between")
        b = _Op("b", (0,), [4])
        (node,) = _round_trip(self, [a, between, b])
        self.assertEqual(node.body, [a, between, b])

    def test_other_loop_between_members_stays_in_span(self):
        a = _Op("a", (0,), [4])
        other = _Op("other", (1,), [3])
        b = _Op("b", (0,), [4])
        (node,) = _round_trip(self, [a, other, b])
        # ``other`` is a different top-level loop; it is kept in place, not
        # wrapped into a node of its own inside loop 0.
        self.assertEqual(node.body, [a, other, b])

    def test_op_with_no_loop_info(self):
        ops = [_Op("x"), _Op("y")]
        graph = _graph(ops)
        collapse(graph)
        self.assertEqual(graph.operations, ops)

    def test_extern_kernel_with_loop_info_is_not_a_member(self):
        """An extern kernel runs once, before its loop. Ahead of the loop's first
        member it is already there, and the round trip keeps it. Between members
        node build moves it before the node, so this round trip deliberately does
        not give back the list it was given: ``expand`` restores the moved order."""
        ext = MagicMock(spec=ExternKernel)
        ext.loop_member = LoopMember((0,), [4], [[]], [[]])
        ext.get_name.return_value = "ext"
        ext.is_no_op.return_value = False
        ext.get_device.return_value = torch.device("spyre")
        ext.get_read_writes.return_value = ReadWrites(
            OrderedSet(), OrderedSet([_dep("ext")]), OrderedSet()
        )
        a = _Op("a", (0,), [4])
        out = _round_trip(self, [ext, a])
        self.assertIs(out[0], ext)
        self.assertEqual(out[1].body, [a])
        # Between members it is moved before the node. (Fresh ops: the first
        # collapse spent the lowering's record on ``a``.)
        a2, b2 = _Op("a2", (0,), [4]), _Op("b2", (0,), [4])
        graph = _graph([a2, ext, b2])
        collapse(graph)
        moved, node = graph.operations
        self.assertIs(moved, ext)
        self.assertEqual(node.body, [a2, b2])
        expand(graph)
        self.assertEqual(graph.operations, [ext, a2, b2])

    def test_induction_and_carries(self):
        u0, u1 = sympy.Symbol("u0"), sympy.Symbol("u1")
        a = _Op("a", (0,), [2])
        b = _Op("b", (0, 1), [2, 8])
        record = LoopCarryRecord(storage_name="a", update_name="b")
        a._loop_carry_record = record
        b._loop_carry_record = record
        graph = _graph([a, b])
        collapse(graph, inductions={0: u0, 1: u1})
        (outer,) = graph.operations
        inner = outer.body[1]
        self.assertEqual((outer.induction, inner.induction), (u0, u1))
        self.assertEqual(outer.carries, (record,))
        self.assertEqual(inner.carries, (record,))

    def test_unique_node_names(self):
        ops = [
            _Op("a", (0, 1), [2, 2]),
            _Op("b", (0, 2), [2, 2]),
            _Op("c", (3,), [2]),
        ]
        graph = _graph(ops)
        collapse(graph)
        names = []

        def walk(lst):
            for o in lst:
                if isinstance(o, LoopNode):
                    names.append(o.get_name())
                    walk(o.body)

        walk(graph.operations)
        self.assertEqual(len(names), 4)
        self.assertEqual(len(set(names)), 4)


def _nested():
    """``[a, outer[b, inner[c, d], e], f]`` and its pieces."""
    a, b, c, d, e, f = (_Op(n) for n in "abcdef")
    inner = _node("inner", [c, d])
    outer = _node("outer", [b, inner, e])
    return [a, outer, f], outer, inner, (a, b, c, d, e, f)


class TestPendingLoopNodes(unittest.TestCase):
    """``request_loop_nodes`` / ``build_pending_loop_nodes``: a lowering records the
    loops it built mid-pipeline and the pass loop wraps them once the pass is over."""

    def test_only_the_requested_group_is_wrapped(self):
        u1 = sympy.Symbol("u1")
        a, b = _Op("a", (0,), [2]), _Op("b", (0,), [2])  # a flat loop nobody asked for
        c, d = _Op("c", (1,), [4]), _Op("d", (1,), [4])
        graph = _graph([a, b, c, d])
        request_loop_nodes(graph, {1: u1})
        build_pending_loop_nodes(graph)
        first, node = graph.operations[:2], graph.operations[2]
        self.assertEqual(first, [a, b])
        self.assertIsInstance(node, LoopNode)
        self.assertEqual((node.body, node.induction, node.trip_count), ([c, d], u1, 4))

    def test_an_existing_node_is_kept_and_the_new_one_is_numbered_after_it(self):
        u0, u1 = sympy.Symbol("u0"), sympy.Symbol("u1")
        a = _Op("a", (0,), [2])
        graph = _graph([a])
        collapse(graph, inductions={0: u0})
        (existing,) = graph.operations
        self.assertEqual(existing.get_name(), "loopnode0")
        c, d = _Op("c", (1,), [4]), _Op("d", (1,), [4])
        graph.operations.extend([c, d])
        request_loop_nodes(graph, {1: u1})
        build_pending_loop_nodes(graph)
        self.assertIs(graph.operations[0], existing)
        self.assertEqual(
            [o.get_name() for o in graph.operations], ["loopnode0", "loopnode1"]
        )
        self.assertEqual(graph.operations[1].body, [c, d])

    def test_a_later_build_keeps_an_earlier_nodes_strict_flag(self):
        """Two passes that tile build their nodes at different times (span-overflow
        tiling, then the allocator's). The second build must not read the first
        node's leaves, whose records were spent, as "not strict"."""
        a, b = _Op("a", (0,), [2]), _Op("b", (0,), [2])
        a.loop_member.strict_loop_vars = b.loop_member.strict_loop_vars = True
        c, d = _Op("c", (1,), [4]), _Op("d", (1,), [4])
        c.loop_member.strict_loop_vars = d.loop_member.strict_loop_vars = True
        graph = _graph([a, b])
        request_loop_nodes(graph, {0: sympy.Symbol("u0")})
        build_pending_loop_nodes(graph)
        first = graph.operations[0]
        self.assertTrue(first.strict_loop_vars)
        graph.operations.extend([c, d])
        request_loop_nodes(graph, {1: sympy.Symbol("u1")})
        build_pending_loop_nodes(graph)
        second = graph.operations[1]
        self.assertIsNot(first, second)
        self.assertTrue(first.strict_loop_vars)
        self.assertTrue(second.strict_loop_vars)
        self.assertFalse(hasattr(a, "loop_member"))

    def test_a_nested_strict_loop_gives_the_inner_node_its_flag_too(self):
        """The outer node's records are not deleted before the inner node reads
        its own flag."""
        a, b = _Op("a", (0, 0), [2, 3]), _Op("b", (0, 0), [2, 3])
        a.loop_member.strict_loop_vars = b.loop_member.strict_loop_vars = True
        graph = _graph([a, b])
        collapse(graph)
        (outer,) = graph.operations
        (inner,) = outer.body
        self.assertTrue(outer.strict_loop_vars)
        self.assertTrue(inner.strict_loop_vars)

    def test_building_twice_changes_nothing(self):
        c, d = _Op("c", (1,), [4]), _Op("d", (1,), [4])
        graph = _graph([c, d])
        request_loop_nodes(graph, {1: sympy.Symbol("u1")})
        build_pending_loop_nodes(graph)
        built = list(graph.operations)
        build_pending_loop_nodes(graph)
        self.assertEqual(graph.operations, built)

    def test_requests_accumulate_until_built(self):
        a, b = _Op("a", (0,), [2]), _Op("b", (1,), [3])
        graph = _graph([a, b])
        request_loop_nodes(graph, {0: sympy.Symbol("u0")})
        request_loop_nodes(graph, {1: sympy.Symbol("u1")})
        build_pending_loop_nodes(graph)
        self.assertEqual([type(o) for o in graph.operations], [LoopNode, LoopNode])

    def test_an_empty_request_is_not_recorded(self):
        graph = _graph([_Op("a")])
        request_loop_nodes(graph, {})
        build_pending_loop_nodes(graph)
        self.assertEqual(len(graph.operations), 1)

    def test_the_flat_view_is_refused(self):
        graph = _graph([_Op("c", (1,), [4])])
        request_loop_nodes(graph, {1: sympy.Symbol("u1")})
        graph.operations = OpsView(graph.operations)
        with self.assertRaises(AssertionError):
            build_pending_loop_nodes(graph)


class TestOpsView(unittest.TestCase):
    def test_iteration_is_flat(self):
        real, _, _, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        self.assertEqual(list(view), [a, b, c, d, e, f])
        self.assertEqual(list(reversed(view)), [f, e, d, c, b, a])
        self.assertEqual(len(view), 6)
        self.assertIs(view[2], c)
        self.assertEqual(view[1:3], [b, c])
        self.assertEqual(view.index(d), 3)
        self.assertIn(e, view)

    def test_append_goes_to_top_level(self):
        real, *_ = _nested()
        x = _Op("x")
        OpsView(real).append(x)
        self.assertIs(real[-1], x)

    def test_the_list_mutators_refuse_and_change_nothing(self):
        """``insert`` / ``remove`` / item assignment / ``del`` place an op by its flat
        neighbour, which cannot say whether it belongs in a body or beside the node.
        They raise, and the graph is untouched."""
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        x = _Op("x")
        edits = {
            "insert": lambda: view.insert(view.index(d), x),
            "insert at end": lambda: view.insert(len(view), x),
            "remove": lambda: view.remove(c),
            "setitem": lambda: view.__setitem__(view.index(d), x),
            "slice assignment": lambda: view.__setitem__(slice(None), list(view)),
            "delitem": lambda: view.__delitem__(view.index(e)),
            "pop": lambda: view.pop(),
            "reverse": lambda: view.reverse(),
            "clear": lambda: view.clear(),
        }
        for what, edit in edits.items():
            with self.subTest(what), self.assertRaisesRegex(TypeError, "read-only"):
                edit()
        self.assertEqual(list(view), [a, b, c, d, e, f])
        self.assertEqual(real, [a, outer, f])
        self.assertEqual(outer.body, [b, inner, e])
        self.assertEqual(inner.body, [c, d])

    def test_helpers_edit_through_the_view_and_the_view_follows(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        self.assertEqual(len(view), 6)
        x, y = _Op("x"), _Op("y")
        insert_before(view, d, x)
        self.assertEqual(inner.body, [c, x, d])
        self.assertEqual(list(view), [a, b, c, x, d, e, f])
        remove_op(view, c)
        self.assertEqual(inner.body, [x, d])
        replace_op(view, x, y)
        self.assertEqual(inner.body, [y, d])
        self.assertEqual(len(view), 6)
        view.append(x)
        self.assertIs(view[-1], x)

    def test_removing_the_visited_op_matches_a_list_iteration(self):
        # A pass that removes the op it is visiting skips the next one on a
        # list; iterating the view while editing through the helpers must too.
        real, *_ = _nested()
        flat = list(all_ops(real))
        seen_view, seen_list = [], []
        view = OpsView(real)
        for op in view:
            seen_view.append(op)
            if op.get_name() in ("b", "d"):
                remove_op(view, op)
        for op in flat:
            seen_list.append(op)
            if op.get_name() in ("b", "d"):
                flat.remove(op)
        self.assertEqual(seen_view, seen_list)
        self.assertEqual(list(view), flat)


class TestGuardedOperations(unittest.TestCase):
    """``graph.operations`` during the pipeline: it cannot be iterated or indexed
    without naming how, refuses raw edits, and keeps what Inductor relies on."""

    def setUp(self):
        self.a, self.b, self.c, self.d, self.e = (_Op(n) for n in "abcde")
        self.node = _node("n", [self.c, self.d])
        self.g = GuardedOperations([self.a, self.b, self.node, self.e])

    def test_plain_iteration_raises_and_names_the_accessors(self):
        g = self.g
        for read in (
            lambda: [op for op in g],
            lambda: list(g),
            lambda: list(enumerate(g)),
            lambda: list(reversed(g)),
            lambda: g[0],
            lambda: g[1:3],
            lambda: g.index(self.a),
        ):
            with self.assertRaises(TypeError) as caught:
                read()
            for name in ("flat_view", "walk_ops", "all_ops", "top_level"):
                self.assertIn(name, str(caught.exception))

    def test_raw_edits_are_refused(self):
        g, x = self.g, _Op("x")
        for edit in (
            lambda: g.insert(0, x),
            lambda: g.remove(self.a),
            lambda: g.__setitem__(0, x),
            lambda: g.__delitem__(0),
        ):
            with self.assertRaises(TypeError):
                edit()

    def test_len_counts_leaves_so_a_new_name_is_fresh(self):
        self.assertEqual(len(self.g), 5)
        self.assertNotIn(f"op{len(self.g)}", _names(all_ops(self.g)))

    def test_a_mark_slice_returns_the_ops_appended_since(self):
        mark = len(self.g)
        x, y = _Op("x"), _Op("y")
        self.g.append(x)
        self.g.append(y)
        since = self.g[mark:]
        self.assertIsInstance(since, list)
        self.assertEqual(since, [x, y])
        self.assertEqual(self.g.real[-2:], [x, y])

    def test_in_asks_leaf_membership(self):
        self.assertIn(self.c, self.g)
        self.assertNotIn(_Op("z"), self.g)

    def test_flat_view_of_the_container_is_one_live_view(self):
        view = flat_view(self.g)
        self.assertIs(view, flat_view(self.g))
        self.assertEqual(_names(view), ["a", "b", "c", "d", "e"])

    def test_an_insert_through_the_container_is_seen_by_a_running_flat_view(self):
        new, seen = _Op("new"), []
        for op in flat_view(self.g):
            seen.append(op.get_name())
            if op is self.a:
                insert_after(self.g, self.a, new)
        self.assertEqual(seen, ["a", "new", "b", "c", "d", "e"])
        self.assertEqual(len(self.g), 6)

    def test_top_level_is_the_real_entries_as_a_tuple(self):
        self.assertEqual(top_level(self.g), tuple(self.g.real))
        self.assertIsInstance(top_level(self.g), tuple)
        plain = [self.a, self.node]
        self.assertEqual(top_level(plain), (self.a, self.node))
        self.assertEqual(top_level(OpsView(plain)), (self.a, self.node))

    def test_storage_id_names_the_real_list_through_any_wrapper(self):
        real = self.g.real
        self.assertEqual(storage_id(self.g), id(real))
        self.assertEqual(storage_id(flat_view(self.g)), id(real))
        self.assertEqual(storage_id(OpsView(real)), id(real))
        self.assertEqual(storage_id(real), id(real))

    def test_accessors_read_through_the_container(self):
        g, real = self.g, self.g.real
        self.assertEqual(list(all_ops(g)), list(all_ops(real)))
        self.assertTrue(has_loop_nodes(g))
        self.assertEqual(owning_list(g, self.c), owning_list(real, self.c))
        self.assertEqual(
            [op for op, _ in walk_ops(g)], [op for op, _ in walk_ops(real)]
        )

    def test_collapse_and_expand_keep_the_container(self):
        graph = _graph([_Op("a", (0,), [4]), _Op("b", (0,), [4])])
        guard = GuardedOperations(graph.operations)
        real = guard.real
        graph.operations = guard
        collapse(graph)
        self.assertIs(graph.operations, guard)
        self.assertIs(guard.real, real)
        self.assertTrue(any(isinstance(o, LoopNode) for o in real))
        self.assertEqual(len(guard), 2)
        expand(graph)
        self.assertIs(graph.operations, guard)
        self.assertEqual(_names(real), ["a", "b"])

    def test_build_pending_loop_nodes_accepts_the_container(self):
        graph = _graph([_Op("a", (0,), [4]), _Op("b", (0,), [4])])
        guard = GuardedOperations(graph.operations)
        graph.operations = guard
        request_loop_nodes(graph, {0: sympy.Symbol("u0")})
        build_pending_loop_nodes(graph)
        self.assertTrue(any(isinstance(o, LoopNode) for o in guard.real))
        self.assertEqual(_names(flat_view(guard)), ["a", "b"])


class TestTheLoopFreeFastPath(unittest.TestCase):
    """While the pipeline's graph holds no ``LoopNode``, the container's flat
    view reads the real list itself: no copy, and no rebuild after an edit."""

    def test_a_loop_free_container_reads_the_real_list(self):
        a, b = _Op("a"), _Op("b")
        guard = GuardedOperations([a, b])
        self.assertTrue(known_loop_free(guard))
        self.assertIs(flat_view(guard)._flat(), guard.real)

    def test_an_edit_on_a_loop_free_container_copies_nothing(self):
        a, b, c = _Op("a"), _Op("b"), _Op("c")
        guard = GuardedOperations([a, b])
        seen = []
        for op in flat_view(guard):
            seen.append(op.get_name())
            if op is a:
                insert_after(guard, a, c)
            self.assertIs(flat_view(guard)._flat(), guard.real)
        self.assertEqual(seen, ["a", "c", "b"])
        self.assertEqual(len(guard), 3)

    def test_a_container_holding_a_loop_is_not_loop_free(self):
        guard = GuardedOperations([_Op("a"), _node("n", [_Op("b")])])
        self.assertFalse(known_loop_free(guard))
        self.assertEqual(_names(flat_view(guard)), ["a", "b"])

    def test_a_bare_view_or_a_plain_list_is_never_known_loop_free(self):
        self.assertFalse(known_loop_free(OpsView([_Op("a")])))
        self.assertFalse(known_loop_free([_Op("a")]))

    def test_building_nodes_clears_the_mark(self):
        graph = _graph([_Op("a", (0,), [4]), _Op("b", (0,), [4])])
        graph.operations = guard = GuardedOperations(graph.operations)
        request_loop_nodes(graph, {0: sympy.Symbol("u0")})
        build_pending_loop_nodes(graph)
        self.assertFalse(known_loop_free(guard))
        self.assertEqual(_names(flat_view(guard)), ["a", "b"])

    def test_collapse_clears_the_mark_and_expand_sets_it(self):
        graph = _graph([_Op("a", (0,), [4]), _Op("b", (0,), [4])])
        graph.operations = guard = GuardedOperations(graph.operations)
        collapse(graph)
        self.assertFalse(known_loop_free(guard))
        self.assertEqual(_names(flat_view(guard)), ["a", "b"])
        expand(graph)
        self.assertTrue(known_loop_free(guard))
        self.assertIs(flat_view(guard)._flat(), guard.real)

    def test_collapse_with_no_loop_keeps_the_mark(self):
        graph = _graph([_Op("a"), _Op("b")])
        graph.operations = guard = GuardedOperations(graph.operations)
        collapse(graph)
        self.assertTrue(known_loop_free(guard))


class TestAccessors(unittest.TestCase):
    """``flat_view`` and ``walk_ops``: a pass names how it iterates the ops."""

    def test_flat_view_of_a_view_is_that_view(self):
        real = [_Op("a"), _node("n", [_Op("b")])]
        view = OpsView(real)
        self.assertIs(flat_view(view), view)

    def test_flat_view_refuses_a_plain_list_that_holds_a_loop(self):
        # Only the pass runner's OpsView flattens; a nested list would hand the
        # caller LoopNodes instead of leaf ops.
        with self.assertRaisesRegex(ValueError, "walk_ops"):
            flat_view([_Op("a"), _node("n", [_Op("b")])])

    def test_flat_view_of_a_plain_list_is_the_list(self):
        ops = [_Op("a"), _Op("b")]
        self.assertIs(flat_view(ops), ops)

    def test_flat_view_sees_an_op_inserted_by_a_helper_while_iterating(self):
        a, b, c = _Op("a"), _Op("b"), _Op("c")
        view = OpsView([a, _node("n", [b])])
        seen = []
        for op in flat_view(view):
            seen.append(op.get_name())
            if op is b:
                insert_after(view, b, c)
        self.assertEqual(seen, ["a", "b", "c"])

    def test_walk_ops_yields_each_leaf_with_its_loops_outermost_first(self):
        a, b, c = _Op("a"), _Op("b"), _Op("c")
        inner = _node("inner", [c])
        outer = _node("outer", [b, inner])
        got = [
            (op.get_name(), [n.get_name() for n in loops])
            for op, loops in walk_ops([a, outer])
        ]
        self.assertEqual(got, [("a", []), ("b", ["outer"]), ("c", ["outer", "inner"])])

    def test_walk_ops_of_a_view_walks_the_real_list(self):
        b = _Op("b")
        outer = _node("outer", [b])
        self.assertEqual(list(walk_ops(OpsView([outer]))), [(b, (outer,))])


class TestManyOpEdits(unittest.TestCase):
    """``replace_with_ops`` and ``remove_ops``: many ops in one helper call."""

    def test_replace_with_ops_puts_the_ops_where_the_old_one_was(self):
        a, w, z = _Op("a"), _Op("w"), _Op("z")
        b1, b2 = _Op("b1"), _Op("b2")
        ops = [a, w, z]
        replace_with_ops(ops, w, [b1, b2])
        self.assertEqual(_names(ops), ["a", "b1", "b2", "z"])

    def test_replace_with_ops_in_a_body_keeps_the_new_ops_in_that_loop(self):
        # A built node (through collapse), so each op has its loop chain and the
        # node holds its tiling: the new ops must take both, as replace_op's does.
        a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
        graph = _graph([_Op("pre"), a, b])
        collapse(graph)
        n = next(o for o in graph.operations if isinstance(o, LoopNode))
        p, q = _Op("p", (0,), [4]), _Op("q", (0,), [4])
        p.loop_member.loop_tiled_dims = [[0]]
        q.loop_member.loop_tiled_reduction_dims = [[1]]
        replace_with_ops(graph.operations, a, [p, q])
        self.assertEqual(_names(n.body), ["p", "q", "b"])
        self.assertEqual(p._loop_chain, (n,))
        self.assertEqual(q._loop_chain, (n,))
        self.assertEqual(n.tiling["p"], ((0,), ()))
        self.assertEqual(n.tiling["q"], ((), (1,)))
        self.assertFalse(hasattr(p, "loop_member"))
        self.assertFalse(hasattr(q, "loop_member"))

    def test_replace_with_ops_refuses_an_extern_in_a_body(self):
        # As replace_op does: nothing is changed.
        a = _Op("a")
        node = _node("n0", [a])
        with self.assertRaisesRegex(ValueError, "cannot run in a loop body"):
            replace_with_ops([node], a, [_Op("p"), _Extern("ext")])
        self.assertEqual(node.body, [a])

    def _built(self):
        a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
        graph = _graph([_Op("pre"), a, b])
        collapse(graph)
        n = next(o for o in graph.operations if isinstance(o, LoopNode))
        return graph, n, a

    def test_replace_with_ops_forgets_the_old_op_when_no_new_op_takes_its_name(self):
        # As remove_op does: no stale tiling entry under a name no op holds.
        graph, n, a = self._built()
        self.assertIn("a", n.tiling)
        replace_with_ops(graph.operations, a, [_Op("p", (0,), [4])])
        self.assertNotIn("a", n.tiling)
        self.assertEqual(a._loop_chain, ())

    def test_replace_with_ops_keeps_the_entry_a_new_op_takes_by_name(self):
        graph, n, a = self._built()
        new = _Op("a", (0,), [4])
        new.loop_member.loop_tiled_dims = [[1]]
        replace_with_ops(graph.operations, a, [new, _Op("p", (0,), [4])])
        self.assertEqual(n.tiling["a"], ((1,), ()))
        self.assertEqual(new._loop_chain, (n,))

    def _built_nested(self):
        # outer[b, inner[c, d]], built through collapse: c tiles dim 1 at the
        # outer level, and the lowering's record is spent (the nodes hold it).
        b = _Op("b", (0,), [4])
        c, d = _Op("c", (0, 0), [4, 2]), _Op("d", (0, 0), [4, 2])
        c.loop_member.loop_tiled_dims = [[1], [2]]
        graph = _graph([b, c, d])
        collapse(graph)
        (outer,) = graph.operations
        inner = outer.body[1]
        self.assertFalse(hasattr(c, "loop_member"))  # PRECONDITION
        return graph, outer, inner, (b, c, d)

    def test_replacing_a_nested_node_by_its_body_keeps_the_ops_in_the_outer_loop(
        self,
    ):
        graph, outer, inner, (b, c, d) = self._built_nested()
        replace_with_ops(graph.operations, inner, list(inner.body))
        self.assertEqual(outer.body, [b, c, d])
        self.assertEqual(c._loop_chain, (outer,))
        self.assertEqual(d._loop_chain, (outer,))
        # The record is gone, so the outer level's entry is the only source left.
        self.assertEqual(outer.tiling["c"], ((1,), ()))

    def test_replacing_a_nested_node_forgets_the_ops_it_drops(self):
        graph, outer, inner, (b, c, d) = self._built_nested()
        p = _Op("p")
        replace_with_ops(graph.operations, inner, [p])
        self.assertEqual(outer.body, [b, p])
        self.assertEqual(p._loop_chain, (outer,))
        self.assertEqual((c._loop_chain, d._loop_chain), ((), ()))
        self.assertNotIn("c", outer.tiling)
        self.assertNotIn("d", outer.tiling)

    def test_replace_with_no_ops_removes_the_old_one(self):
        a, w = _Op("a"), _Op("w")
        ops = [a, w]
        replace_with_ops(ops, w, [])
        self.assertEqual(_names(ops), ["a"])

    def test_replace_with_ops_of_an_absent_op_raises(self):
        with self.assertRaises(ValueError):
            replace_with_ops([_Op("a")], _Op("x"), [_Op("y")])

    def test_remove_ops_takes_selected_ops_from_every_list_in_program_order(self):
        a, b, c, d = _Op("a"), _Op("b"), _Op("c"), _Op("d")
        n = _node("n", [b, c])
        ops = [a, n, d]
        removed = remove_ops(ops, lambda op: op.get_name() in {"c", "a", "d"})
        self.assertEqual(_names(removed), ["a", "c", "d"])
        self.assertEqual(ops, [n])
        self.assertEqual(_names(n.body), ["b"])

    def test_remove_ops_leaves_an_emptied_node_and_never_asks_about_a_node(self):
        b = _Op("b")
        n = _node("n", [b])
        asked = []

        def select(op):
            asked.append(op)
            return True

        ops = [n]
        remove_ops(ops, select)
        self.assertEqual(ops, [n])
        self.assertEqual(n.body, [])
        self.assertEqual(asked, [b])

    def test_remove_ops_through_a_view_drops_its_cache(self):
        a, b = _Op("a"), _Op("b")
        view = OpsView([a, b])
        self.assertEqual(len(view), 2)
        remove_ops(view, lambda op: op is b)
        self.assertEqual(list(view), [a])

    def test_hoist_to_front_on_a_plain_list_keeps_both_orders(self):
        a, c1, b, c2 = _Op("a"), _Op("c1"), _Op("b"), _Op("c2")
        ops = [a, c1, b, c2]
        hoist_to_front(ops, [c1, c2])
        self.assertEqual(_names(ops), ["c1", "c2", "a", "b"])

    def test_hoist_to_front_takes_a_body_op_out_of_its_loop(self):
        a, b, c = _Op("a"), _Op("b"), _Op("c")
        n = _node("n", [b, c])
        ops = [a, n]
        hoist_to_front(ops, [c])
        self.assertIs(ops[0], c)
        self.assertEqual(_names(n.body), ["b"])

    def test_hoist_to_front_through_a_view_matches_the_method(self):
        a, b = _Op("a"), _Op("b")
        view = OpsView([a, _node("n", [b])])
        hoist_to_front(view, [b])
        self.assertEqual([o.get_name() for o in view], ["b", "a"])

    def test_hoist_to_front_of_a_missing_op_raises_and_moves_nothing(self):
        a, b, c = _Op("a"), _Op("b"), _Op("c")
        n = _node("n", [b])
        ops = [a, n]
        with self.assertRaises(ValueError):
            hoist_to_front(ops, [b, c])
        self.assertEqual(ops, [a, n])
        self.assertEqual(_names(n.body), ["b"])


class TestOpsViewCrossingNodes(unittest.TestCase):
    """The two view edits that cross a node boundary on purpose."""

    def test_hoist_to_front_takes_ops_out_of_every_level(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        OpsView(real).hoist_to_front([d, b])
        # d left two levels, b one; they head the top-level list in the order given
        self.assertEqual(real[:2], [d, b])
        self.assertEqual(inner.body, [c])
        self.assertEqual(outer.body, [inner, e])
        self.assertEqual(real[2:], [a, outer, f])

    def test_hoist_to_front_drops_the_cached_flat_order(self):
        real, _, _, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        self.assertEqual(list(view), [a, b, c, d, e, f])  # fills the cache
        view.hoist_to_front([d])
        self.assertEqual(list(view), [d, a, b, c, e, f])
        self.assertEqual(list(view), list(all_ops(real)))

    def test_hoisting_every_op_leaves_an_empty_node_in_place(self):
        """The pass can take a body's only members out. The node is kept, empty:
        nothing here decides what an empty node means."""
        x, y = _Op("x"), _Op("y")
        node = _node("loop", [x, y])
        real = [node]
        OpsView(real).hoist_to_front([x, y])
        self.assertEqual(real, [x, y, node])
        self.assertEqual(node.body, [])

    def test_hoist_to_front_of_an_op_not_in_the_graph_raises(self):
        real, *_ = _nested()
        with self.assertRaises(ValueError):
            OpsView(real).hoist_to_front([_Op("stranger")])

    def test_insert_after_through_the_view_stays_beside_the_anchor(self):
        """After the last op of a body the op still belongs in the body, next to its
        anchor, not at the top level."""
        x, y, z = _Op("x"), _Op("y"), _Op("z")
        node = _node("loop", [x, y])
        real = [node, z]
        view = OpsView(real)
        w = _Op("w")
        insert_after(view, y, w)  # y is the last op of the body
        self.assertEqual(node.body, [x, y, w])
        self.assertEqual(real, [node, z])
        self.assertEqual(list(view), [x, y, w, z])  # and the cache was dropped

    def test_insert_after_a_node_is_outside_it(self):
        x, z = _Op("x"), _Op("z")
        node = _node("loop", [x])
        real = [node, z]
        w = _Op("w")
        insert_after(OpsView(real), node, w)
        self.assertEqual(real, [node, w, z])


class TestExplicitEdits(unittest.TestCase):
    """Edits that say where the op belongs (stage 8.0).

    A flat position cannot say whether "just before the loop's first member" means
    inside the body or beside the node. These say it explicitly: an op placed before
    a node is outside it, an op placed before a body op is in that body.
    """

    def test_insert_before_a_body_op_joins_its_body_through_the_view(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        self.assertEqual(list(view), [a, b, c, d, e, f])  # fills the cache
        x = _Op("x")
        insert_before(view, d, x)
        self.assertEqual(inner.body, [c, x, d])
        self.assertEqual(list(view), [a, b, c, x, d, e, f])  # the cache was dropped

    def test_insert_before_a_node_is_outside_it_even_when_its_first_member_is_next(
        self,
    ):
        """``c`` is the first flat op of ``inner``. Naming ``c`` puts the op inside
        the body; naming the node puts it before the loop, where it runs once."""
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        inside, outside = _Op("inside"), _Op("outside")
        insert_before(view, c, inside)
        self.assertEqual(inner.body, [inside, c, d])
        insert_before(view, inner, outside)
        self.assertEqual(outer.body, [b, outside, inner, e])
        self.assertEqual(real, [a, outer, f])

    def test_insert_before_a_top_level_node_goes_to_the_top_level(self):
        real, outer, _, (a, b, c, d, e, f) = _nested()
        x = _Op("x")
        insert_before(OpsView(real), outer, x)
        self.assertEqual(real, [a, x, outer, f])

    def test_insert_before_an_op_that_is_not_there_raises(self):
        real, *_ = _nested()
        with self.assertRaises(ValueError):
            insert_before(OpsView(real), _Op("stranger"), _Op("x"))

    def test_move_before_takes_an_op_out_of_its_list_and_into_the_anchors(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        move_before(view, d, f)  # a top-level op into the inner body
        self.assertEqual(inner.body, [c, f, d])
        self.assertEqual(real, [a, outer])
        self.assertEqual(list(view), [a, b, c, f, d, e])

    def test_move_before_a_node_takes_a_body_op_out_of_the_loop(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        move_before(OpsView(real), outer, d)
        self.assertEqual(real, [a, d, outer, f])
        self.assertEqual(inner.body, [c])

    def test_move_before_within_one_list_reorders_it(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        move_before(OpsView(real), c, d)
        self.assertEqual(inner.body, [d, c])

    def test_move_after_a_node_puts_the_op_after_the_loop(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        move_after(OpsView(real), inner, b)
        self.assertEqual(outer.body, [inner, b, e])

    def test_move_after_the_last_body_op_stays_in_the_body(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        move_after(OpsView(real), d, a)
        self.assertEqual(inner.body, [c, d, a])
        self.assertEqual(real, [outer, f])

    def test_moving_an_op_relative_to_itself_raises(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        with self.assertRaises(ValueError):
            move_before(OpsView(real), c, c)
        self.assertEqual(inner.body, [c, d])  # and the op was not taken out

    def test_move_of_an_op_that_is_not_there_raises_and_changes_nothing(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        with self.assertRaises(ValueError):
            move_before(OpsView(real), c, _Op("stranger"))
        self.assertEqual(inner.body, [c, d])

    def test_a_node_cannot_be_moved_relative_to_an_op_it_holds(self):
        """Detaching the node would detach the anchor: it raises before changing
        anything, and the node is still where it was."""
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        for move in (move_before, move_after):
            with self.assertRaises(ValueError):
                move(OpsView(real), c, outer)  # c is in a node nested in outer
            with self.assertRaises(ValueError):
                move(OpsView(real), inner, outer)
            self.assertEqual(real, [a, outer, f])
            self.assertEqual(outer.body, [b, inner, e])
            self.assertEqual(inner.body, [c, d])

    def test_a_node_moves_with_its_body_relative_to_an_outside_anchor(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        move_before(OpsView(real), a, inner)
        self.assertEqual(real, [inner, a, outer, f])
        self.assertEqual(inner.body, [c, d])
        self.assertEqual(outer.body, [b, e])

    def test_move_to_an_anchor_that_is_not_there_raises_and_changes_nothing(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        with self.assertRaises(ValueError):
            move_before(OpsView(real), _Op("stranger"), d)
        self.assertEqual(inner.body, [c, d])  # d is still where it was

    def test_remove_op_takes_the_op_from_the_list_that_holds_it(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        remove_op(view, d)
        self.assertEqual(inner.body, [c])
        self.assertEqual(list(view), [a, b, c, e, f])

    def test_remove_op_works_on_the_real_list_and_on_a_node(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        remove_op(real, inner)
        self.assertEqual(outer.body, [b, e])

    def test_removing_the_last_member_leaves_an_empty_body(self):
        """Nothing here decides what an empty node means (see the hoist test)."""
        x = _Op("x")
        node = _node("loop", [x])
        real = [node]
        remove_op(real, x)
        self.assertEqual(node.body, [])
        self.assertEqual(real, [node])

    def test_remove_op_of_an_op_that_is_not_there_raises(self):
        real, *_ = _nested()
        with self.assertRaises(ValueError):
            remove_op(OpsView(real), _Op("stranger"))


class TestTopLevelEntry(unittest.TestCase):
    """``top_level_entry``: the op, or the outermost node that holds it. A clone that
    must run once, outside every loop of its anchor, is placed beside this."""

    def test_a_top_level_op_is_its_own_entry(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        self.assertIs(top_level_entry(OpsView(real), a), a)
        self.assertIs(top_level_entry(real, f), f)

    def test_a_body_op_has_the_outermost_node_as_its_entry(self):
        real, outer, inner, (a, b, c, d, e, f) = _nested()
        view = OpsView(real)
        self.assertIs(top_level_entry(view, b), outer)  # one level down
        self.assertIs(top_level_entry(view, d), outer)  # two levels down

    def test_a_node_is_its_own_entry_at_the_top_level_and_nested(self):
        real, outer, inner, _ = _nested()
        self.assertIs(top_level_entry(real, outer), outer)
        self.assertIs(top_level_entry(real, inner), outer)

    def test_an_op_that_is_not_there_raises(self):
        real, *_ = _nested()
        with self.assertRaises(ValueError):
            top_level_entry(OpsView(real), _Op("stranger"))


class TestNodeFacts(unittest.TestCase):
    """Once the nodes are built they hold the loop facts: the group id, trip count and
    each member's tiled dims, and each leaf op points at its enclosing nodes. The
    lowering's ``loop_member`` record is spent and removed from the ops they hold."""

    def _tiled_pair(self):
        a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
        a.loop_member.loop_tiled_dims = [[1]]
        b.loop_member.loop_tiled_reduction_dims = [[0]]
        graph = _graph([_Op("pre"), a, b, _Op("post")])
        collapse(graph)
        node = next(o for o in graph.operations if isinstance(o, LoopNode))
        return graph, node, a, b

    @staticmethod
    def _facts(levels):
        return [
            (x.group_path, x.trip_count, x.tiled_dims, x.tiled_reduction_dims)
            for x in levels
        ]

    def test_collapse_records_group_id_tiling_and_chain_and_spends_the_record(self):
        graph, node, a, b = self._tiled_pair()
        self.assertEqual(node.group_id, 0)
        self.assertEqual(node.tiling, {"a": ((1,), ()), "b": ((), (0,))})
        self.assertEqual(a._loop_chain, (node,))
        self.assertTrue(node.facts_recorded)
        self.assertEqual(self._facts(enclosing_loops(a)), [((0,), 4, (1,), ())])
        self.assertEqual(self._facts(enclosing_loops(b)), [((0,), 4, (), (0,))])
        self.assertEqual(enclosing_loops(a), node_levels(a))
        self.assertEqual(counted_loop_path(a), (0,))
        for op in (a, b):
            self.assertFalse(hasattr(op, "loop_member"))
            self.assertEqual(pending_levels(op), ())

    def test_an_op_no_node_holds_answers_from_its_pending_record(self):
        a = _Op("a", (0,), [4])
        a.loop_member.loop_tiled_dims = [[1]]
        self.assertEqual(node_levels(a), ())
        (level,) = enclosing_loops(a)
        self.assertEqual((level.group_path, level.tiled_dims), ((0,), (1,)))
        self.assertEqual(counted_loop_path(a), (0,))

    def test_an_op_moved_out_of_its_loop_is_no_longer_looped(self):
        graph, node, a, b = self._tiled_pair()
        move_after(graph.operations, node, a)
        self.assertEqual(a._loop_chain, ())
        self.assertEqual(node_levels(a), ())
        self.assertEqual(enclosing_loops(a), ())
        self.assertFalse(is_looped(a))

    def test_nested_chain_is_outermost_first(self):
        b = _Op("b", (0,), [4])
        c = _Op("c", (0, 0), [4, 2])
        c.loop_member.loop_tiled_dims = [[], [2]]
        graph = _graph([b, c])
        collapse(graph)
        (outer,) = graph.operations
        inner = outer.body[1]
        self.assertEqual(c._loop_chain, (outer, inner))
        self.assertEqual(b._loop_chain, (outer,))
        self.assertEqual(inner.tiling["c"], ((2,), ()))
        self.assertEqual(outer.tiling["c"], ((), ()))
        self.assertEqual([level.group_path for level in node_levels(c)], [(0,), (0, 0)])

    def test_an_op_placed_in_a_body_joins_its_chain_and_a_stale_record_is_dropped(
        self,
    ):
        graph, node, a, b = self._tiled_pair()
        new = _Op("new", (0,), [4])
        new.loop_member.loop_tiled_dims = [[0]]
        insert_before(graph.operations, b, new)
        self.assertEqual(new._loop_chain, (node,))
        self.assertEqual(node.tiling["new"], ((0,), ()))
        self.assertFalse(hasattr(new, "loop_member"))
        out = _Op("out")
        insert_after(graph.operations, node, out)
        self.assertEqual(out._loop_chain, ())

    def test_moving_an_op_out_of_a_body_clears_its_chain(self):
        graph, node, a, b = self._tiled_pair()
        move_after(graph.operations, node, a)
        self.assertEqual(a._loop_chain, ())
        self.assertEqual(node_levels(a), ())

    def test_record_member_makes_a_placed_op_a_member(self):
        graph, node, a, b = self._tiled_pair()
        late = _Op("late")
        insert_before(graph.operations, b, late)
        self.assertNotIn("late", node.tiling)
        self.assertFalse(is_looped(late))
        record_member(late, [([2], [])])
        self.assertEqual(node.tiling["late"], ((2,), ()))
        self.assertTrue(is_looped(late))
        self.assertEqual(self._facts(enclosing_loops(late)), [((0,), 4, (2,), ())])

    def test_record_member_needs_one_entry_per_node(self):
        graph, node, a, b = self._tiled_pair()
        with self.assertRaises(ValueError):
            record_member(a, [([], []), ([], [])])
        with self.assertRaises(ValueError):
            record_member(graph.operations[0], [([], [])])  # "pre": in no node

    def test_an_unplaced_member_op_inherits_its_stand_in_s_nodes(self):
        graph, node, a, b = self._tiled_pair()
        probe = _Op("a")
        inherit_loop_membership(a, probe)
        self.assertEqual(probe._loop_chain, (node,))
        self.assertTrue(is_looped(probe))

    def test_a_copy_of_a_member_placed_in_its_nodes_tiles_what_it_tiles(self):
        """``copy_op_metadata`` marks a copy with its donor; placing the copy in the
        donor's nodes makes it a member (an allocator clone beside its consumer)."""
        from torch_spyre._inductor.pass_utils import copy_op_metadata

        graph, node, a, b = self._tiled_pair()
        clone = _Op("clone")
        copy_op_metadata(a, clone)
        insert_before(graph.operations, b, clone)
        self.assertEqual(node.tiling["clone"], node.tiling["a"])
        self.assertTrue(is_looped(clone))
        self.assertFalse(hasattr(clone, "_member_like"))

    def test_a_copy_of_a_non_member_stays_a_non_member(self):
        from torch_spyre._inductor.pass_utils import copy_op_metadata

        graph, node, a, b = self._tiled_pair()
        pre = graph.operations[0]
        clone = _Op("clone")
        copy_op_metadata(pre, clone)
        insert_before(graph.operations, b, clone)
        self.assertNotIn("clone", node.tiling)
        self.assertFalse(is_looped(clone))

    def test_an_allocator_drain_or_hoisted_clone_is_not_a_member(self):
        """The allocator clears the donor marker for a clone that is neither a member
        nor a carry (``_clear_loop_membership_metadata``), so a copy of a member placed
        in the body still reads as not looped."""
        from torch_spyre._inductor.pass_utils import copy_op_metadata
        from torch_spyre._inductor.scratchpad.boundary_clones import (
            _clear_loop_membership_metadata,
        )

        graph, node, a, b = self._tiled_pair()
        clone = _Op("clone")
        copy_op_metadata(a, clone)
        _clear_loop_membership_metadata(clone)
        insert_before(graph.operations, b, clone)
        self.assertNotIn("clone", node.tiling)
        self.assertFalse(is_looped(clone))

    def test_a_probe_that_inherits_membership_drops_its_donor_marker(self):
        from torch_spyre._inductor.pass_utils import copy_op_metadata

        graph, node, a, b = self._tiled_pair()
        probe = _Op("a")
        copy_op_metadata(a, probe)
        self.assertTrue(hasattr(probe, "_member_like"))
        inherit_loop_membership(a, probe)
        self.assertFalse(hasattr(probe, "_member_like"))
        self.assertTrue(is_looped(probe))

    def test_a_loop_that_mixes_the_tiling_lowering_with_another_is_refused(self):
        a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
        a.loop_member.strict_loop_vars = True
        with self.assertRaisesRegex(RuntimeError, "holds ops of the loop-tiling"):
            collapse(_graph([a, b]))

    def test_a_loop_the_tiling_lowering_made_is_strict_as_a_whole(self):
        a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
        a.loop_member.strict_loop_vars = b.loop_member.strict_loop_vars = True
        graph = _graph([a, b])
        collapse(graph)
        (node,) = graph.operations
        self.assertTrue(node.strict_loop_vars)

    def test_an_unstamped_op_in_a_body_is_not_a_member(self):
        """Being placed in a body is not being a member of the loop: an LX clone
        beside a body consumer runs every trip but tiles nothing and has no entry, so
        it answers "not looped" (counting it as looped made the same-tile-group
        relayout offer a wrong candidate for it)."""
        graph, node, a, b = self._tiled_pair()
        once = _Op("once")
        insert_before(graph.operations, b, once)
        self.assertEqual(once._loop_chain, (node,))
        self.assertEqual(len(node_levels(once)), 1)
        self.assertEqual(enclosing_loops(once), ())
        self.assertFalse(is_looped(once))
        self.assertTrue(is_looped(a))

    def test_replace_op_takes_the_new_ops_tiling(self):
        graph, node, a, b = self._tiled_pair()
        new = _Op("a", (0,), [4])
        new.loop_member.loop_tiled_dims = [[0, 2]]
        replace_op(graph.operations, a, new)
        self.assertEqual(new._loop_chain, (node,))
        self.assertEqual(node.tiling["a"], ((0, 2), ()))
        self.assertFalse(hasattr(new, "loop_member"))

    def test_remove_op_forgets_the_op_but_a_move_keeps_it(self):
        graph, node, a, b = self._tiled_pair()
        move_before(graph.operations, a, b)
        self.assertEqual(node.tiling["b"], ((), (0,)))
        self.assertEqual(b._loop_chain, (node,))
        remove_op(graph.operations, a)
        self.assertNotIn("a", node.tiling)
        self.assertEqual(a._loop_chain, ())
        self.assertEqual(node.tiling["b"], ((), (0,)))

    def test_hoist_to_front_clears_the_chain(self):
        graph, node, a, b = self._tiled_pair()
        OpsView(graph.operations).hoist_to_front([a])
        self.assertEqual(a._loop_chain, ())


class TestDeadcodeOnRealNestedList(unittest.TestCase):
    """``deadcode_elimination`` given the REAL nested list (no view)."""

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()
        self.addCleanup(self._graph_ctx.__exit__, None, None, None)

    @staticmethod
    def _buf(name, reads=None):
        src_name = reads if reads is not None else f"in_{name}"
        src = V.graph.name_to_buffer.get(src_name)
        if src is None:
            src = InputBuffer(
                name=src_name,
                layout=FixedLayout(torch.device("cpu"), torch.float32, [8], [1]),
            )
            V.graph.name_to_buffer[src_name] = src
        box = TensorBox(StorageBox(src))
        pw = Pointwise.create(
            device=torch.device("cpu"),
            dtype=torch.float32,
            inner_fn=lambda index: box.make_loader()(index),
            ranges=[8],
        )
        buf = ComputedBuffer(
            name=name,
            layout=FixedLayout(torch.device("cpu"), torch.float32, [8], None),
            data=pw.data.data,
        )
        buf.operation_name = name
        V.graph.name_to_buffer[name] = buf
        return buf

    def _run(self, operations, output_names):
        V.graph.operations = operations
        V.graph.get_output_names = lambda: list(output_names)
        deadcode_elimination(V.graph)
        return V.graph.operations

    def test_mutation_only_loop_is_kept(self):
        # The loop writes only into ``acc`` (a mutation); nothing reads any of
        # its own outputs.  It must survive because ``acc`` is live.
        acc = self._buf("acc")
        tile = self._buf("tile")
        update = self._buf("update", reads="tile")
        update.layout = MutationLayoutSHOULDREMOVE(acc)
        node = _node("loopnode0", [tile, update])
        survivors = self._run([acc, node], output_names=["acc"])
        self.assertEqual(survivors, [acc, node])
        self.assertEqual(node.body, [tile, update])
        self.assertNotIn("update", V.graph.removed_buffers)

    def test_dead_loop_is_removed_with_every_leaf_output(self):
        acc = self._buf("acc")
        tile = self._buf("tile")
        update = self._buf("update", reads="tile")
        update.layout = MutationLayoutSHOULDREMOVE(acc)
        inner_op = self._buf("inner_op", reads="tile")
        node = _node("loopnode0", [tile, _node("loopnode1", [inner_op]), update])
        keep = self._buf("keep")
        survivors = self._run([acc, node, keep], output_names=["keep"])
        self.assertEqual(survivors, [keep])
        for name in ("tile", "update", "inner_op", "acc"):
            self.assertIn(name, V.graph.removed_buffers)

    def test_pure_loop_kept_through_its_outputs(self):
        tile = self._buf("tile")
        out = self._buf("out", reads="tile")
        node = _node("loopnode0", [tile, out])
        survivors = self._run([node], output_names=["out"])
        self.assertEqual(survivors, [node])

    def test_mutation_into_dead_target_loop_is_removed(self):
        acc = self._buf("acc")
        update = self._buf("update")
        update.layout = MutationLayoutSHOULDREMOVE(acc)
        node = _node("loopnode0", [update])
        keep = self._buf("keep")
        survivors = self._run([acc, node, keep], output_names=["keep"])
        self.assertEqual(survivors, [keep])

    def test_a_dead_leaf_is_removed_from_its_body_through_the_flat_view(self):
        """As the pass runs it: ``graph.operations`` is the flat view, and a dead op
        inside a body leaves that body, not the top level."""
        keep = self._buf("keep")
        live = self._buf("live")
        dead = self._buf("dead")
        node = _node("loopnode0", [live, dead])
        real = [node, keep]
        self._run(OpsView(real), output_names=["keep", "live"])
        self.assertEqual(node.body, [live])
        self.assertEqual(real, [node, keep])
        self.assertIn("dead", V.graph.removed_buffers)

    def test_impure_fallback_keeps_loop(self):
        fb = MagicMock(spec=FallbackKernel)
        fb.has_side_effects.return_value = True
        fb.get_read_writes.return_value = ReadWrites(
            OrderedSet(), OrderedSet([_dep("fb")]), OrderedSet()
        )
        fb.get_operation_name.return_value = "fb"
        node = _node("loopnode0", [fb])
        survivors = self._run([node], output_names=[])
        self.assertEqual(survivors, [node])


# ---------------------------------------------------------------------------
# Node build moves an extern kernel out of the loop body
# ---------------------------------------------------------------------------


class _Extern(_Op, ExternKernel):
    """A stub extern kernel on the Spyre device: it runs once, so node build moves
    it out of a body."""

    def is_no_op(self):
        return False

    def get_device(self):
        return torch.device("spyre")

    # ir.Operation's dataclass __eq__ compares fields this stub never sets.
    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)


class _Alloc(_Extern):
    """Stands for the defensive ``is_no_op()`` clause of ``runs_once_outside_loops``,
    not for a production kind: real allocations are zero-element ``ComputedBuffer``s,
    which are not extern kernels at all."""

    def is_no_op(self):
        return True


def test_an_extern_between_members_moves_before_its_node():
    a, b = _Op("a", gid=(0,), counts=[4]), _Op("b", gid=(0,), counts=[4])
    ext = _Extern("ext", gid=(0,), counts=[4])
    graph = _graph([_Op("pre"), a, ext, b])
    collapse(graph)
    assert [x.get_name() for x in graph.operations] == ["pre", "ext", "loopnode0"]
    assert [x.get_name() for x in graph.operations[2].body] == ["a", "b"]
    assert not hasattr(ext, "loop_member")  # it runs once; its record is spent


def test_an_extern_in_a_nested_body_moves_before_the_outermost_node():
    o1, o2 = _Op("o1", (0,), [2]), _Op("o2", (0,), [2])
    i1, i2 = _Op("i1", (0, 0), [2, 4]), _Op("i2", (0, 0), [2, 4])
    ext = _Extern("ext", (0, 0), [2, 4])
    graph = _graph([o1, i1, ext, i2, o2])
    collapse(graph)
    assert _names(graph.operations) == ["ext", "loopnode0"]
    outer = graph.operations[1]
    assert ext not in list(all_ops(outer.body))
    assert _names(all_ops(outer.body)) == ["o1", "i1", "i2", "o2"]
    assert ext._loop_chain == ()
    assert not hasattr(ext, "loop_member")


def test_an_extern_outside_the_first_and_last_member_stays_where_it_is():
    """An extern with a ``loop_member`` just before the first member or after the
    last is in no span, so node build leaves it where it is. It runs once, outside
    the loop, like an extern node build moves, so its record is spent too (#7044)."""
    a, b = _Op("a", gid=(0,), counts=[4]), _Op("b", gid=(0,), counts=[4])
    before = _Extern("before", gid=(0,), counts=[4])
    after = _Extern("after", gid=(0,), counts=[4])
    graph = _graph([before, a, b, after])
    collapse(graph)
    assert _names(graph.operations) == ["before", "loopnode0", "after"]
    assert _names(graph.operations[1].body) == ["a", "b"]
    assert not hasattr(before, "loop_member")
    assert not hasattr(after, "loop_member")
    assert counted_loop_path(before, include_extern=True) == ()


def test_a_pending_build_keeps_the_record_of_an_extern_of_a_loop_it_does_not_build():
    """``build_pending_loop_nodes`` wraps only the loops a lowering asked for. An
    extern at the edge of another loop keeps its record for that loop's build, which
    spends it; one at the edge of a built loop loses it."""
    a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
    c, d = _Op("c", (1,), [4]), _Op("d", (1,), [4])
    e0, e1 = _Extern("e0", (0,), [4]), _Extern("e1", (1,), [4])
    graph = _graph([e0, a, b, e1, c, d])
    request_loop_nodes(graph, {0: sympy.Symbol("u0")})
    build_pending_loop_nodes(graph)
    assert _names(graph.operations) == ["e0", "loopnode0", "e1", "c", "d"]
    assert not hasattr(e0, "loop_member")
    assert e1.loop_member.loop_group_id == (1,)
    # That loop's own build spends the record it kept.
    request_loop_nodes(graph, {1: sympy.Symbol("u1")})
    build_pending_loop_nodes(graph)
    assert _names(graph.operations) == ["e0", "loopnode0", "e1", "loopnode1"]
    assert not hasattr(e1, "loop_member")
    assert counted_loop_path(e1, include_extern=True) == ()


def test_two_sibling_loops_each_get_their_own_extern_first():
    a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
    c, d = _Op("c", (1,), [4]), _Op("d", (1,), [4])
    e0, e1 = _Extern("e0", (0,), [4]), _Extern("e1", (1,), [4])
    graph = _graph([a, e0, b, c, e1, d])
    collapse(graph)
    assert _names(graph.operations) == ["e0", "loopnode0", "e1", "loopnode1"]
    assert graph.operations[1].body == [a, b]
    assert graph.operations[3].body == [c, d]


def test_moved_externs_keep_their_order():
    a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
    e1, e2 = _Extern("e1", (0,), [4]), _Extern("e2", (0,), [4])
    graph = _graph([a, e1, e2, b])
    collapse(graph)
    assert _names(graph.operations) == ["e1", "e2", "loopnode0"]


def test_an_extern_feeding_a_body_op_still_comes_before_it():
    a = _Op("a", (0,), [4])
    ext = _Extern("mask", gid=(0,), counts=[4])
    r = _Op("r", gid=(0,), counts=[4], reads=["mask"])
    graph = _graph([a, ext, r])
    collapse(graph)
    assert graph.operations[0] is ext
    assert graph.operations[1].body == [a, r]
    expand(graph)
    flat = graph.operations
    assert flat.index(ext) < flat.index(r)


def test_an_extern_reading_a_buffer_its_loop_writes_is_refused():
    w = _Op("w", gid=(0,), counts=[4])
    ext = _Extern("ext", gid=(0,), counts=[4], reads=["w"])
    with pytest.raises(Unsupported, match=r"reads \['w'\], which the loop writes"):
        collapse(_graph([w, ext, _Op("z", gid=(0,), counts=[4])]))


def test_an_extern_reading_a_carry_storage_is_refused():
    """The update writes the carry's storage in place, not under its own name;
    an extern in the body that reads the storage cannot run before the loop."""
    init = _Op("acc")
    upd = _Op("upd", (0,), [4], reads=["acc"], writes=["upd"])
    upd.layout = MagicMock(spec=MutationLayoutSHOULDREMOVE)
    upd.layout.get_buffer.return_value = init
    # _mutation_target only accepts a ComputedBuffer.
    upd.__class__ = type("_MutOp", (_Op, ComputedBuffer), {})
    ext = _Extern("ext", (0,), [4], reads=["acc"])
    z = _Op("z", (0,), [4])
    with pytest.raises(
        Unsupported,
        match=r"_Extern ext in counted loop loopnode0 reads \['acc'\], which the "
        r"loop writes, so it cannot be placed before the loop",
    ):
        collapse(_graph([init, upd, ext, z]))


def test_an_extern_mutating_a_buffer_the_loop_reads_is_refused():
    """Moving it before the loop would change what the body reads: it ran after
    the first member, which read the old value."""
    x = _Op("X")
    a = _Op("a", (0,), [4], reads=["X"])
    ext = _Extern("ext", (0,), [4], reads=["X"], writes=["ext", "X"])
    b = _Op("b", (0,), [4])
    with pytest.raises(
        Unsupported,
        match=r"_Extern ext in counted loop loopnode0 writes \['X'\], which the "
        r"loop reads or writes, so it cannot be placed before the loop",
    ):
        collapse(_graph([x, a, ext, b]))


def test_an_extern_mutating_a_buffer_the_loop_writes_is_refused():
    w = _Op("w", (0,), [4])
    ext = _Extern("ext", (0,), [4], writes=["ext", "w"])
    with pytest.raises(Unsupported, match=r"writes \['w'\], which the loop reads"):
        collapse(_graph([w, ext, _Op("z", (0,), [4])]))


def test_an_extern_reporting_a_mutation_name_is_refused():
    class _Mutating(_Extern):
        def get_mutation_names(self):
            return ["X"]

    a = _Op("a", (0,), [4], reads=["X"])
    ext = _Mutating("ext", (0,), [4])
    with pytest.raises(Unsupported, match=r"writes \['X'\]"):
        collapse(_graph([_Op("X"), a, ext, _Op("b", (0,), [4])]))


def test_an_extern_writing_only_its_own_output_still_moves():
    """The extern's own output is read by a body op, and the loop 'reads' it, but
    nothing in the body touched it before the extern ran."""
    a = _Op("a", (0,), [4])
    ext = _Extern("ext", (0,), [4])
    r = _Op("r", (0,), [4], reads=["ext"])
    graph = _graph([a, ext, r])
    collapse(graph)
    assert _names(graph.operations) == ["ext", "loopnode0"]


def test_inserting_an_extern_that_mutates_a_loop_buffer_is_refused():
    a = _Op("a", reads=["X"])
    node = _node("n0", [a])
    real = [node]
    with pytest.raises(Unsupported, match=r"writes \['X'\], which the loop reads"):
        insert_after(real, a, _Extern("ext", writes=["ext", "X"]))
    assert real == [node]


class _CpuExtern(_Extern):
    """An extern kernel on the CPU device (a graph lowered on CPU tensors)."""

    def get_device(self):
        return torch.device("cpu")


def test_an_extern_on_another_device_stays_in_the_body():
    """Only Spyre codegen cannot run an extern kernel in a counted loop: one on
    another device stays where it is, and is not refused even though it reads
    what the loop writes."""
    w = _Op("w", (0,), [4])
    mm = _CpuExtern("mm", (0,), [4], reads=["w"])
    z = _Op("z", (0,), [4], reads=["mm"])
    graph = _graph([w, mm, z])
    collapse(graph)
    (node,) = graph.operations
    assert node.body == [w, mm, z]


def test_an_extern_with_no_known_device_counts_as_spyre():
    class _NoDevice(_Extern):
        def get_device(self):
            return None

    a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
    ext = _NoDevice("ext", (0,), [4])
    graph = _graph([a, ext, b])
    collapse(graph)
    assert _names(graph.operations) == ["ext", "loopnode0"]


def test_an_allocation_in_a_body_stays_in_place():
    a, b = _Op("a", (0,), [4]), _Op("b", (0,), [4])
    alloc = _Alloc("alloc", (0,), [4])
    graph = _graph([a, alloc, b])
    collapse(graph)
    (node,) = graph.operations
    assert node.body == [a, alloc, b]


def test_expand_after_a_move_keeps_producers_first():
    pre = _Op("pre")
    a = _Op("a", (0,), [4], reads=["pre"])
    ext = _Extern("ext", (0,), [4], reads=["pre"])
    r = _Op("r", (0,), [4], reads=["a", "ext"])
    graph = _graph([pre, a, ext, r])
    collapse(graph)
    expand(graph)
    flat = graph.operations
    assert _names(flat) == ["pre", "ext", "a", "r"]
    seen: set[str] = set()
    for op in flat:
        assert {d.name for d in op.get_read_writes().reads} <= seen, op
        seen.add(op.get_name())


if __name__ == "__main__":
    pytest.main([__file__])


# ---------------------------------------------------------------------------
# The edit helpers never put an extern kernel in a loop body
# ---------------------------------------------------------------------------


def test_inserting_an_extern_next_to_a_body_op_lands_before_the_outer_loop():
    a = _Op("a")
    node = _node("n0", [_node("n1", [a])])
    real = [_Op("pre"), node]
    insert_after(real, a, _Extern("ext"))
    assert _names(real) == ["pre", "ext", "n0"]
    real = [_Op("pre"), node]
    insert_before(real, a, _Extern("ext2"))
    assert _names(real) == ["pre", "ext2", "n0"]
    assert _names(all_ops(node.body)) == ["a"]


def test_moving_an_extern_next_to_a_body_op_lands_before_the_outer_loop():
    a = _Op("a")
    node = _node("n0", [_node("n1", [a])])
    ext = _Extern("ext")
    real = [_Op("pre"), node, ext]
    move_after(real, a, ext)
    assert _names(real) == ["pre", "ext", "n0"]
    ext2 = _Extern("ext2")
    real = [node, ext2]
    move_before(real, a, ext2)
    assert _names(real) == ["ext2", "n0"]


def test_externs_placed_next_to_a_body_keep_their_order():
    a = _Op("a")
    node = _node("n0", [a])
    real = [node]
    insert_after(real, a, _Extern("e1"))
    insert_after(real, a, _Extern("e2"))
    assert _names(real) == ["e1", "e2", "n0"]


def test_an_extern_inserted_next_to_a_top_level_op_stays_put():
    pre = _Op("pre")
    node = _node("n0", [_Op("a")])
    real = [pre, node]
    insert_after(real, pre, _Extern("ext"))
    assert _names(real) == ["pre", "ext", "n0"]
    insert_after(real, node, _Extern("post"))
    assert _names(real) == ["pre", "ext", "n0", "post"]


def test_inserting_an_extern_that_reads_what_the_loop_writes_is_refused():
    a = _Op("a")
    node = _node("n0", [a])
    real = [node]
    with pytest.raises(Unsupported, match=r"reads \['a'\], which the loop writes"):
        insert_after(real, a, _Extern("ext", reads=["a"]))
    assert real == [node]
    ext = _Extern("ext2", reads=["a"])
    real = [node, ext]
    with pytest.raises(Unsupported, match="cannot be placed before the loop"):
        move_before(real, a, ext)
    assert real == [node, ext]  # a refused move changes nothing


def test_explicit_body_positions_refuse_an_extern():
    for place in (
        lambda n, op: insert_at_start(n, op),
        lambda n, op: insert_on_back_edge(n, op),
    ):
        node = _node("n0", [_Op("a")])
        with pytest.raises(ValueError, match="cannot run in a loop body"):
            place(node, _Extern("ext"))
        assert _names(node.body) == ["a"]
    a = _Op("a")
    node = _node("n0", [a])
    real = [node]
    with pytest.raises(ValueError, match="cannot run in a loop body"):
        replace_op(real, a, _Extern("ext"))
    assert node.body == [a]


def test_replacing_a_top_level_op_by_an_extern_is_allowed():
    pre = _Op("pre")
    real = [pre]
    ext = _Extern("ext")
    replace_op(real, pre, ext)
    assert real == [ext]


def test_an_allocation_can_still_go_in_a_body():
    a = _Op("a")
    node = _node("n0", [a])
    real = [node]
    insert_after(real, a, _Alloc("alloc"))
    assert _names(node.body) == ["a", "alloc"]
    insert_at_start(node, _Alloc("alloc2"))
    insert_on_back_edge(node, _Alloc("alloc3"))
    assert _names(node.body) == ["alloc2", "a", "alloc", "alloc3"]
