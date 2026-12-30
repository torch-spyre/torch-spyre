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

"""Tests for ``loop_checker`` and the ``loop_node`` insertion points."""

import os
import unittest
import unittest.mock
from types import SimpleNamespace

import sympy
import torch
from torch._inductor.dependencies import MemoryDep, ReadWrites, StarDep
from torch._inductor.ir import ExternKernel
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor import loop_checker
from torch_spyre._inductor.loop_checker import (
    LoopStructureError,
    check_loops,
    find_violations,
)
from torch_spyre._inductor.loop_node import LoopCarryRecord
from torch_spyre._inductor.loop_node import (
    GuardedOperations,
    LoopNode,
    OpsView,
    all_ops,
    building_loop,
    flat_view,
    insert_after,
    insert_at_start,
    insert_before,
    insert_on_back_edge,
)

U0, U1 = sympy.symbols("u0 u1")


class _Op:
    """A stub op: a name and the index expression of one read and one write."""

    def __init__(self, name, index=sympy.Integer(0), reads=()):
        self._name = name
        self._index = index
        self._reads = list(reads)

    def get_name(self):
        return self._name

    def get_device(self):
        return torch.device("cpu")

    def get_outputs(self):
        return [self]

    def get_read_writes(self):
        reads = OrderedSet(MemoryDep(r, self._index, (), ()) for r in self._reads)
        writes = OrderedSet([MemoryDep(self._name, self._index, (), ())])
        return ReadWrites(reads, writes, OrderedSet())

    def __repr__(self):
        return f"_Op({self._name})"


class _SpyreOp(_Op):
    """Like ``_Op`` but reports a Spyre device, so the pass pipeline runs."""

    def get_device(self):
        return torch.device("spyre")


class _StarOp(_Op):
    """An op whose only dependency is a StarDep, which has no index."""

    def get_read_writes(self):
        return ReadWrites(OrderedSet(), OrderedSet([StarDep(self._name)]), OrderedSet())


class _LoopOp(_Op):
    """An op whose ``loop_member`` names the counted loop it runs in."""

    def __init__(self, name, path, **kwargs):
        super().__init__(name, **kwargs)
        self.loop_member = SimpleNamespace(loop_group_id=tuple(path))


class _ExternLoopOp(_LoopOp, ExternKernel):
    """Like ``_LoopOp`` but an ``ExternKernel``: it keeps its ``loop_member`` and
    runs once, so it has no loop path. Only the base class matters to the checker;
    ``ExternKernel.__init__`` is not run. It reports the Spyre device: only a
    Spyre extern kernel must run outside counted loops."""

    def is_no_op(self):
        return False

    def get_device(self):
        return torch.device("spyre")


class _AllocationLoopOp(_ExternLoopOp):
    """Stands for the defensive ``is_no_op()`` clause, not for a production kind:
    real allocations are zero-element ``ComputedBuffer``s, not extern kernels."""

    def is_no_op(self):
        return True


class _SpyreLoopOp(_LoopOp, _SpyreOp):
    """A Spyre-device op with a ``loop_member``, so the pass pipeline runs on it."""


def _node(name, body, induction=U0, carries=()):
    return LoopNode(
        name, body, induction=induction, trip_count=4, carries=tuple(carries)
    )


def _graph(ops):
    return SimpleNamespace(operations=list(ops))


class TestFindViolations(unittest.TestCase):
    def test_a_well_formed_tree_has_none(self):
        outer = _node("outer", [_Op("a", U0), _node("inner", [_Op("b", U0 + U1)], U1)])
        self.assertEqual(find_violations([_Op("pre"), outer]), [])

    def test_an_op_in_two_bodies_is_reported(self):
        shared = _Op("shared")
        problems = find_violations([_node("n0", [shared]), _node("n1", [shared])])
        self.assertEqual(len(problems), 1)
        self.assertIn("shared appears more than once", problems[0])

    def test_an_index_using_another_loops_variable_is_reported(self):
        # u1 belongs to the second loop; "a" is in the first.
        problems = find_violations(
            [_node("n0", [_Op("a", U1)], U0), _node("n1", [_Op("b", U1)], U1)]
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("a indexes with ['u1']", problems[0])

    def test_an_outer_loops_variable_in_an_inner_body_is_allowed(self):
        inner_uses_outer = _node("outer", [_node("inner", [_Op("a", U0)], U1)], U0)
        self.assertEqual(find_violations([inner_uses_outer]), [])

    def test_an_op_outside_every_loop_using_a_loop_variable_is_reported(self):
        problems = find_violations([_Op("loose", U0), _node("n0", [_Op("a", U0)])])
        self.assertEqual(len(problems), 1)
        self.assertIn("loose indexes with ['u0']", problems[0])

    def test_a_stardep_has_no_index_and_is_ignored(self):
        self.assertEqual(find_violations([_node("n0", [_StarOp("s")])]), [])

    def test_a_carry_whose_update_is_not_in_the_body_is_reported(self):
        carry = LoopCarryRecord(storage_name="acc", update_name="gone")
        problems = find_violations([_node("n0", [_Op("a")], carries=[carry])])
        self.assertEqual(len(problems), 1)
        self.assertIn("carry update 'gone' is not an op in its body", problems[0])

    def test_a_carry_whose_storage_is_outside_the_body_is_allowed(self):
        # The storage is the carry's initial buffer, written before the loop.
        carry = LoopCarryRecord(storage_name="acc", update_name="a")
        tree = [_Op("acc"), _node("n0", [_Op("a")], carries=[carry])]
        self.assertEqual(find_violations(tree), [])


class TestMembership(unittest.TestCase):
    """Rules 4 and 5: each op's ``loop_member`` agrees with the node it sits in."""

    def test_members_in_their_own_nodes_have_none(self):
        tree = [
            _node("n0", [_LoopOp("a", (0,)), _LoopOp("b", (0,))]),
            _node("n1", [_LoopOp("c", (1,))], U1),
        ]
        self.assertEqual(find_violations(tree), [])

    def test_nested_members_have_none(self):
        inner = _node("inner", [_LoopOp("b", (0, 1))], U1)
        tree = [_node("outer", [_LoopOp("a", (0,)), inner])]
        self.assertEqual(find_violations(tree), [])

    def test_a_member_outside_every_node_is_reported(self):
        # The copy-back placed after the loop by a flat index (#6101).
        tree = [_node("n0", [_LoopOp("a", (0,))]), _LoopOp("late", (0,))]
        problems = find_violations(tree)
        self.assertEqual(len(problems), 1)
        self.assertIn("late runs in the counted loop (0,)", problems[0])
        self.assertIn("outside every loop node", problems[0])

    def test_a_flat_loop_no_node_covers_is_allowed(self):
        # A loop a lowering has recorded but whose nodes are not built yet (the pass
        # loop builds them once the pass returns): a node covers group 0 only, so
        # the group-1 ops are such a loop, not misplaced.
        tree = [
            _node("n0", [_LoopOp("a", (0,))]),
            _LoopOp("flat", (1,)),
            _LoopOp("flat_copy", (1,)),
        ]
        self.assertEqual(find_violations(tree), [])

    def test_a_member_of_an_uncovered_loop_is_not_misplaced_in_a_node_body(self):
        # The same flat op INSIDE another loop's body is still wrong.
        tree = [_node("n0", [_LoopOp("a", (0,)), _LoopOp("flat", (1,))])]
        problems = find_violations(tree)
        self.assertEqual(len(problems), 1)
        self.assertIn("flat runs in the counted loop (1,)", problems[0])

    def test_a_member_of_another_loop_in_the_body_is_reported(self):
        tree = [_node("n0", [_LoopOp("a", (0,)), _LoopOp("stray", (1,))])]
        problems = find_violations(tree)
        self.assertEqual(len(problems), 1)
        self.assertIn("stray runs in the counted loop (1,)", problems[0])
        self.assertIn("in the body of the loop (0,)", problems[0])

    def test_a_loop_nested_in_the_wrong_loop_is_reported(self):
        inner = _node("inner", [_LoopOp("b", (1, 2))], U1)
        tree = [_node("outer", [_LoopOp("a", (0,)), inner])]
        problems = find_violations(tree)
        self.assertEqual(len(problems), 1)
        self.assertIn("inner is a loop of group path (1, 2)", problems[0])

    def test_an_extern_kernel_outside_a_node_is_allowed(self):
        # It keeps its loop_member but runs once: it has no loop path.
        tree = [_ExternLoopOp("const", (0,)), _node("n0", [_LoopOp("a", (0,))])]
        self.assertEqual(find_violations(tree), [])

    def test_an_op_with_no_loop_info_outside_a_node_is_allowed(self):
        self.assertEqual(
            find_violations([_Op("pre"), _node("n0", [_LoopOp("a", (0,))])]), []
        )

    def test_a_non_member_between_two_members_is_reported(self):
        tree = [_node("n0", [_LoopOp("a", (0,)), _Op("mid"), _LoopOp("b", (0,))])]
        problems = find_violations(tree)
        self.assertEqual(len(problems), 1)
        self.assertIn("mid is in the body of n0 but is not a member", problems[0])

    def test_a_non_member_at_the_head_or_tail_is_reported(self):
        """The hand-off used to move such an op out of the node (stage 8.5 removed
        that repair), so it is a violation: the node would run it every trip."""
        tree = [_node("n0", [_Op("head"), _LoopOp("a", (0,)), _Op("tail")])]
        problems = find_violations(tree)
        self.assertEqual(len(problems), 2)
        self.assertIn("head is in the body of n0", problems[0])
        self.assertIn("tail is in the body of n0", problems[1])

    def test_an_extern_kernel_in_a_body_is_a_violation(self):
        """An extern kernel runs once, before the loop: in a body it is wrong at
        the head, between two members and at the tail alike."""
        for label, body in (
            ("head", [_ExternLoopOp("x", (0,)), _LoopOp("a", (0,))]),
            (
                "middle",
                [_LoopOp("a", (0,)), _ExternLoopOp("x", (0,)), _LoopOp("b", (0,))],
            ),
            ("tail", [_LoopOp("a", (0,)), _ExternLoopOp("x", (0,))]),
        ):
            with self.subTest(label):
                problems = find_violations([_node("n0", body)])
                self.assertEqual(
                    problems,
                    [
                        "x is an extern kernel in the body of n0; "
                        "it runs once, before the loop"
                    ],
                )

    def test_an_allocation_in_a_body_is_allowed(self):
        tree = [
            _node(
                "n0",
                [
                    _LoopOp("a", (0,)),
                    _AllocationLoopOp("buf", (0,)),
                    _LoopOp("b", (0,)),
                ],
            )
        ]
        self.assertEqual(find_violations(tree), [])

    def test_an_extern_on_another_device_in_a_body_is_allowed(self):
        """Rule 7 is Spyre's: ``runs_once_outside_loops`` is false on the CPU."""

        class _CpuExtern(_ExternLoopOp):
            def get_device(self):
                return torch.device("cpu")

        tree = [_node("n0", [_LoopOp("a", (0,)), _CpuExtern("x", (0,))])]
        self.assertEqual(find_violations(tree), [])

    def test_a_node_with_no_member_is_not_checked(self):
        # Hand-built nodes (and the tests above) have ops with no loop_member.
        tree = [_node("n0", [_Op("a"), _Op("b")])]
        self.assertEqual(find_violations(tree), [])


class TestNodeChainRule(unittest.TestCase):
    """Rule 6: an op in nodes the pipeline built points at them and carries no
    ``loop_member`` (the nodes own the facts once they are built)."""

    def _built(self, index=sympy.Integer(0)):
        from types import SimpleNamespace

        from torch_spyre._inductor.loop_node import LoopMember, collapse

        a, b = _LoopOp("a", (0,), index=index), _LoopOp("b", (0,), index=index)
        for op in (a, b):
            op.loop_member = LoopMember(
                loop_group_id=(0,),
                loop_count=[4],
                loop_tiled_dims=[[]],
                loop_tiled_reduction_dims=[[]],
            )
        graph = SimpleNamespace(operations=[a, b])
        collapse(graph, inductions={0: U0})
        return graph, a, b

    def test_a_built_node_is_clean_and_its_members_lose_the_record(self):
        graph, a, b = self._built()
        self.assertEqual(find_violations(graph.operations), [])
        self.assertFalse(hasattr(a, "loop_member"))
        self.assertFalse(hasattr(b, "loop_member"))

    def test_a_record_written_after_the_build_is_reported(self):
        from torch_spyre._inductor.loop_node import LoopMember

        graph, a, b = self._built()
        a.loop_member = LoopMember(
            loop_group_id=(0,),
            loop_count=[4],
            loop_tiled_dims=[[]],
            loop_tiled_reduction_dims=[[]],
        )
        (problem,) = find_violations(graph.operations)
        self.assertIn("a: carries a loop_member inside built nodes", problem)
        self.assertIn("record_member", problem)

    def test_an_op_that_advances_with_the_loop_but_holds_no_tiling_is_reported(self):
        """Without an entry an op reads as "not in the loop", which would drop its
        advance silently; the loop variable in its index is what gives it away."""
        from torch_spyre._inductor.loop_node import insert_before, record_member

        graph, a, b = self._built(index=4 * U0)
        self.assertEqual(find_violations(graph.operations), [])
        late = _Op("late", index=4 * U0)
        insert_before(graph.operations, b, late)
        problems = find_violations(graph.operations)
        self.assertTrue(
            any("late advances with the loop variable" in p for p in problems),
            problems,
        )
        self.assertTrue(any("record_member" in p for p in problems), problems)
        record_member(late, [([], [])])
        self.assertTrue(
            not any("late advances" in p for p in find_violations(graph.operations))
        )

    def test_an_op_that_does_not_use_the_loop_variable_needs_no_entry(self):
        from torch_spyre._inductor.loop_node import insert_before

        graph, a, b = self._built(index=4 * U0)
        once = _Op("once")  # index 0: a once-op beside the members
        insert_before(graph.operations, b, once)
        self.assertTrue(
            not any("once advances" in p for p in find_violations(graph.operations))
        )

    def test_an_op_with_no_recorded_chain_is_reported(self):
        graph, a, b = self._built()
        del a._loop_chain
        problems = find_violations(graph.operations)
        self.assertTrue(
            any("a: its recorded node chain" in problem for problem in problems),
            problems,
        )

    def test_an_unstamped_op_placed_by_a_helper_is_a_rule_5_case_not_rule_6(self):
        from torch_spyre._inductor.loop_node import insert_before

        graph, a, b = self._built()
        late = _Op("late")
        insert_before(graph.operations, b, late)
        (problem,) = find_violations(graph.operations)
        self.assertIn("late is in the body", problem)

    def test_a_hand_built_node_is_not_checked(self):
        tree = [_node("n0", [_LoopOp("a", (0,))])]
        tree[0].body[0].loop_member.loop_tiled_dims = [[1]]
        self.assertEqual(find_violations(tree), [])


class TestCheckLoops(unittest.TestCase):
    def setUp(self):
        self.enabled_patch = unittest.mock.patch.object(
            loop_checker, "checking_enabled", return_value=True
        )
        self.enabled_patch.start()
        self.addCleanup(self.enabled_patch.stop)

    def bad_graph(self):
        # "a" is in the u0 loop but indexes with u1, which the second loop owns.
        return _graph([_node("n0", [_Op("a", U1)], U0), _node("n1", [_Op("b")], U1)])

    def test_a_loop_behind_the_loop_free_mark_is_a_violation(self):
        # The container reads the real list as the flat view only while it is
        # marked loop-free; a node placed without the builders would be read
        # as a leaf op.
        guard = GuardedOperations([_Op("x")])
        guard.real[:] = [_node("n0", [_Op("a", U0)], U0)]
        with self.assertRaisesRegex(
            LoopStructureError, r"(?s)after my_pass: .*marked loop-free"
        ):
            check_loops(SimpleNamespace(operations=guard), where="my_pass")

    def test_it_raises_and_names_the_pass(self):
        with self.assertRaisesRegex(
            LoopStructureError, r"(?s)after my_pass: .*a indexes with \['u1'\]"
        ):
            check_loops(self.bad_graph(), where="my_pass")

    def test_building_a_loop_suspends_it(self):
        with building_loop():
            check_loops(self.bad_graph(), where="my_pass")

    def test_it_is_off_when_disabled(self):
        with unittest.mock.patch.object(
            loop_checker, "checking_enabled", return_value=False
        ):
            check_loops(self.bad_graph(), where="my_pass")

    def test_a_graph_without_loops_is_not_checked(self):
        check_loops(_graph([_Op("a", U0)]), where="my_pass")

    def test_it_reads_the_real_list_behind_a_view(self):
        graph = self.bad_graph()
        graph.operations = OpsView(graph.operations)
        with self.assertRaises(LoopStructureError):
            check_loops(graph, where="my_pass")

    def test_the_usual_spellings_are_accepted_and_a_typo_raises(self):
        self.enabled_patch.stop()
        self.addCleanup(self.enabled_patch.start)
        for value, expected in (
            ("1", True),
            ("true", True),
            ("YES", True),
            ("on", True),
            ("0", False),
            ("False", False),
            ("no", False),
            ("off", False),
        ):
            with self.subTest(value=value):
                with unittest.mock.patch.dict(
                    "os.environ", {"TORCH_SPYRE_CHECK_LOOPS": value}
                ):
                    self.assertEqual(loop_checker.checking_enabled(), expected)
        with unittest.mock.patch.dict(
            "os.environ", {"TORCH_SPYRE_CHECK_LOOPS": "maybe"}
        ):
            with self.assertRaisesRegex(ValueError, "TORCH_SPYRE_CHECK_LOOPS='maybe'"):
                loop_checker.checking_enabled()

    def test_the_default_follows_the_environment(self):
        # Undo setUp's patch for this test only.
        self.enabled_patch.stop()
        self.addCleanup(self.enabled_patch.start)
        with unittest.mock.patch.dict("os.environ", {"TORCH_SPYRE_CHECK_LOOPS": "0"}):
            self.assertFalse(loop_checker.checking_enabled())
        with unittest.mock.patch.dict("os.environ", {"TORCH_SPYRE_CHECK_LOOPS": "1"}):
            self.assertTrue(loop_checker.checking_enabled())
        with unittest.mock.patch.dict("os.environ"):
            os.environ.pop("TORCH_SPYRE_CHECK_LOOPS", None)
            self.assertTrue(loop_checker.checking_enabled())  # pytest is loaded


class TestPipelineWiring(unittest.TestCase):
    """``CustomPreSchedulingPasses`` calls the checker after each pass.

    The unit tests above call ``check_loops`` directly, so they would stay green
    if the call in ``_run_pass_loop`` were dropped. These go through the real
    ``__call__``.
    """

    def setUp(self):
        patcher = unittest.mock.patch.object(
            loop_checker, "checking_enabled", return_value=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def tree(self):
        # "a" is in the u0 loop and indexes with u1, which the second loop owns.
        return [
            _node("n0", [_SpyreOp("a", U1)], U0),
            _node("n1", [_SpyreOp("b")], U1),
        ]

    def run_passes(self, passes, operations):
        from torch_spyre._inductor.passes import CustomPreSchedulingPasses

        graph = SimpleNamespace(operations=list(operations), name_to_op={})
        pipeline = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        pipeline.passes = passes
        with (
            unittest.mock.patch("torch_spyre._inductor.passes.cost_model_pass"),
            unittest.mock.patch("torch_spyre._inductor.passes.dump_cost_model"),
            unittest.mock.patch(
                "torch_spyre._inductor.passes.finalize_work_division_for_scheduler"
            ),
        ):
            pipeline(graph)
        return graph

    def test_a_pass_that_leaves_a_bad_tree_is_named(self):
        def benign(graph):
            pass

        def corrupt(graph):
            pass  # the tree is already bad; the checker must run after THIS pass

        with self.assertRaises(LoopStructureError) as caught:
            self.run_passes([corrupt, benign], self.tree())
        self.assertEqual(caught.exception.where, "corrupt")
        self.assertIn("a indexes with ['u1']", str(caught.exception))

    def test_a_pass_that_breaks_a_good_tree_is_the_one_named(self):
        good = [
            _node("n0", [_SpyreOp("a", U0)], U0),
            _node("n1", [_SpyreOp("b", U1)], U1),
        ]

        def innocent(graph):
            pass

        def break_it(graph):
            # The flat view's first entry is the first leaf op.
            flat_view(graph.operations)[0]._index = U1

        with self.assertRaises(LoopStructureError) as caught:
            self.run_passes([innocent, break_it], good)
        self.assertEqual(caught.exception.where, "break_it")

    def test_control_a_good_tree_passes_every_pass(self):
        good = [
            _node("n0", [_SpyreOp("a", U0)], U0),
            _node("n1", [_SpyreOp("b", U1)], U1),
        ]

        def benign(graph):
            pass

        self.run_passes([benign, benign], good)

    def test_a_pass_that_places_a_member_outside_its_loop_is_named(self):
        # What reorder_nonstick_dims_mutation did before #6101: a copy-back that
        # belongs to the loop was inserted after it.
        good = [_node("n0", [_SpyreLoopOp("a", (0,))], U0)]

        def innocent(graph):
            pass

        def misplace(graph):
            graph.operations.append(_SpyreLoopOp("copyback", (0,)))

        with self.assertRaises(LoopStructureError) as caught:
            self.run_passes([innocent, misplace], good)
        self.assertEqual(caught.exception.where, "misplace")
        self.assertIn("copyback runs in the counted loop (0,)", str(caught.exception))

    def test_the_checker_does_not_run_when_disabled(self):
        def corrupt(graph):
            pass

        with unittest.mock.patch.object(
            loop_checker, "checking_enabled", return_value=False
        ):
            self.run_passes([corrupt], self.tree())

    def test_the_error_is_not_unsupported(self):
        # A test that asserts Unsupported around a whole compile must not pass
        # on a checker failure.
        from torch_spyre._inductor.errors import Unsupported

        self.assertFalse(issubclass(LoopStructureError, Unsupported))
        self.assertTrue(issubclass(LoopStructureError, RuntimeError))


class TestInsertionPoints(unittest.TestCase):
    def setUp(self):
        self.a, self.b = _Op("a"), _Op("b")
        self.node = _node("loop", [self.a, self.b])
        self.pre = _Op("pre")
        self.ops = [self.pre, self.node]

    def names(self):
        return [o.get_name() for o in all_ops(self.ops)]

    def test_before_a_node_is_outside_the_loop(self):
        new = _Op("new")
        insert_before(self.ops, self.node, new)
        self.assertEqual([o.get_name() for o in self.ops], ["pre", "new", "loop"])
        self.assertNotIn(new, self.node.body)

    def test_after_a_node_is_outside_the_loop(self):
        new = _Op("new")
        insert_after(self.ops, self.node, new)
        self.assertEqual([o.get_name() for o in self.ops], ["pre", "loop", "new"])
        self.assertNotIn(new, self.node.body)

    def test_before_and_after_a_body_op_stay_in_the_body(self):
        before, after = _Op("before_b"), _Op("after_a")
        insert_before(self.ops, self.b, before)
        insert_after(self.ops, self.a, after)
        self.assertEqual(
            [o.get_name() for o in self.node.body], ["a", "after_a", "before_b", "b"]
        )

    def test_before_a_nested_node_goes_to_the_enclosing_body(self):
        inner = _node("inner", [_Op("x")], U1)
        outer = _node("outer", [self.a, inner])
        ops = [outer]
        new = _Op("new")
        insert_before(ops, inner, new)
        self.assertEqual([o.get_name() for o in outer.body], ["a", "new", "inner"])

    def test_start_of_each_iteration_is_the_first_body_entry(self):
        new = _Op("new")
        insert_at_start(self.node, new)
        self.assertEqual([o.get_name() for o in self.node.body], ["new", "a", "b"])

    def test_the_back_edge_is_the_last_body_entry(self):
        new = _Op("copy")
        insert_on_back_edge(self.node, new)
        self.assertEqual([o.get_name() for o in self.node.body], ["a", "b", "copy"])

    def test_the_back_edge_follows_every_reader_of_the_old_value(self):
        # b reads "acc" (the old value); the copy overwrites "acc".
        reader = _Op("b", reads=["acc"])
        node = _node("loop", [_Op("a"), reader])
        copy = _Op("acc")
        insert_on_back_edge(node, copy)
        order = [o.get_name() for o in node.body]
        self.assertGreater(order.index("acc"), order.index("b"))

    def test_an_anchor_not_in_the_list_raises(self):
        with self.assertRaisesRegex(ValueError, "is not in the operations list"):
            insert_before(self.ops, _Op("stranger"), _Op("new"))

    def test_an_inserted_op_passes_the_checker(self):
        for place in (
            lambda n: insert_before(self.ops, self.node, n),
            lambda n: insert_after(self.ops, self.node, n),
            lambda n: insert_at_start(self.node, n),
            lambda n: insert_on_back_edge(self.node, n),
        ):
            place(_Op(f"new{id(place)}"))
        self.assertEqual(find_violations(self.ops), [])


if __name__ == "__main__":
    unittest.main()
