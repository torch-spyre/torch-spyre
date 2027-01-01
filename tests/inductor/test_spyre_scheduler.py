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

"""Unit tests for ``SpyreScheduler`` on real Inductor objects on the CPU.

A real ``GraphLowering`` and real IR (``_Graph``, shared with
``test_loop_scheduler.py``); each test builds its graph and hands the operations
to ``SpyreScheduler`` or to the stock ``Scheduler``. A scheduler changes graph
state (``removed_buffers``, ``additional_star_deps``), so a test that compares
the two builds the graph twice, once per scheduler.
"""

import contextlib
import importlib
from unittest import mock

import torch

from torch._inductor import scheduler as scheduler_module
from torch._inductor.dependencies import StarDep
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    MutationLayoutSHOULDREMOVE,
)
from torch._inductor.scheduler import (
    FusedSchedulerNode,
    NopKernelSchedulerNode,
    Scheduler,
    SchedulerNode,
)
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor import config as spyre_config
from torch_spyre._inductor import spyre_scheduler
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.loop_node import LoopCountSource
from torch_spyre._inductor.loop_scheduler import LoopSchedulerNode
from torch_spyre._inductor.spyre_scheduler import (
    ALLOWED_MISSING,
    UPSTREAM_SURFACE,
    SpyreScheduler,
    build_scheduler,
    graph_has_spyre_op,
    has_spyre_side_effects,
)

from test_loop_scheduler import _Graph


def _leaves(sched):
    """Every leaf scheduler node, inside fused or loop nodes too."""
    out = []
    for node in sched.nodes:
        if isinstance(node, FusedSchedulerNode):
            out.extend(_leaves_of(node))
        else:
            out.append(node)
    return out


def _leaves_of(node):
    out = []
    for child in node.get_nodes():
        if isinstance(child, FusedSchedulerNode):
            out.extend(_leaves_of(child))
        else:
            out.append(child)
    return out


def _deps(sched):
    """Per leaf: its unmet dependencies; per buffer: its users' names."""
    unmet = {
        n.get_name(): sorted(d.name for d in n.unmet_dependencies)
        for n in _leaves(sched)
    }
    users = {
        name: sorted(u.get_name() for u in buf.users)
        for name, buf in sched.name_to_buf.items()
    }
    return unmet, users


def _last_usage(sched):
    return {n.get_name(): sorted(n.last_usage) for n in _leaves(sched)}


class _FlatGraph(_Graph):
    """``a`` -> reduction-free chain ``b`` -> ``c``, plus an unrelated ``d`` read
    by the output; built fresh for each scheduler."""

    def _ops(self):
        a = self._buf("a", reads="x")
        b = self._buf("b", reads="a", flip=True)
        c = self._buf("c", reads="b")
        d = self._buf("d", reads="x", flip=True)
        e = self._buf("e", reads="c")
        self.outputs = ["d", "e"]
        return [a, b, c, d, e]

    def _build(self, cls):
        """Tear the graph down and build it again, then schedule it with ``cls``.

        The stock scheduler runs with fusion off: the CPU backend would otherwise
        fuse these pointwise ops, and a fused node's members get different
        ``last_usage``. What is compared is the flat analysis, which SpyreScheduler
        reproduces; fusion is a stage it does not run."""
        self._exit()
        self.setUp()
        with torch._inductor.config.patch(max_fusion_size=1):
            return cls(self._ops())


class TestCodegenState(_FlatGraph):
    def test_has_every_attribute_the_stock_scheduler_sets(self):
        stock = set(vars(self._build(Scheduler)))
        spyre = set(vars(self._build(SpyreScheduler)))
        self.assertLessEqual(stock - spyre, set(ALLOWED_MISSING))

    def test_allowed_missing_entries_are_really_missing(self):
        stock = set(vars(self._build(Scheduler)))
        spyre = set(vars(self._build(SpyreScheduler)))
        for name in ALLOWED_MISSING:
            self.assertIn(name, stock, name)
            self.assertNotIn(name, spyre, name)

    def test_codegen_state_defaults(self):
        s = self._build(SpyreScheduler)
        self.assertIs(V.graph.scheduler, s)
        self.assertEqual(s.node_to_stream, {})
        self.assertEqual(s.buff_to_stream, {})
        self.assertEqual(s.node_to_mempool, {})
        self.assertEqual(s.buff_to_mempool, {})
        self.assertIsNone(s.default_device_context)
        self.assertEqual(s.removed_ops, OrderedSet())
        self.assertEqual(s.get_buf_stream("a"), 0)
        self.assertIsNone(s.get_buf_mempool("a"))


class TestFlatDependencies(_FlatGraph):
    def test_users_and_unmet_deps_match_stock_on_a_flat_graph(self):
        stock = _deps(self._build(Scheduler))
        self.assertEqual(_deps(self._build(SpyreScheduler)), stock)

    def test_last_usage_matches_stock(self):
        stock = _last_usage(self._build(Scheduler))
        self.assertEqual(_last_usage(self._build(SpyreScheduler)), stock)

    def test_order_fields_are_set_on_every_node(self):
        s = self._build(SpyreScheduler)
        for i, node in enumerate(s.nodes):
            self.assertEqual((node.min_order, node.max_order), (i, i))
            self.assertEqual((node.min_input_distance, node.max_input_distance), (0, 0))


class TestUpstreamSurface(_Graph):
    def test_surface_names_resolve(self):
        owners = {
            "Scheduler": Scheduler,
            "BaseSchedulerNode": scheduler_module.BaseSchedulerNode,
            "FusedSchedulerNode": FusedSchedulerNode,
            "comms": importlib.import_module("torch._inductor.comms"),
            "scheduler": scheduler_module,
        }
        self.assertIn("Scheduler._init", {e.split(" ")[0] for e in UPSTREAM_SURFACE})
        for entry in UPSTREAM_SURFACE:
            owner, name = entry.split(" ")[0].split(".")
            self.assertTrue(hasattr(owners[owner], name), entry)


def _names(nodes):
    return [n.get_name() for n in nodes]


class TestEmissionOrder(_Graph):
    def test_nop_in_body_lands_immediately_before_its_loop(self):
        pre = self._buf("pre", reads="x")
        ext = self._nop("ext", reads="x")
        t = self._buf("t", reads="pre")
        self.outputs = ["t", "ext"]
        sched = SpyreScheduler([pre, self._loop("loopnode0", [ext, t])])
        self.assertEqual(_names(sched.nodes), ["pre", "ext", "loopnode0"])
        self.assertIsInstance(sched.nodes[1], NopKernelSchedulerNode)
        self.assertEqual(_names(sched.nodes[2].get_nodes()), ["t"])

    def test_each_loops_hoisted_op_lands_before_its_own_loop(self):
        e0 = self._nop("e0", reads="x")
        t0 = self._buf("t0", reads="x")
        mid = self._buf("mid", reads="t0")
        e1 = self._nop("e1", reads="mid")
        t1 = self._buf("t1", reads="mid")
        self.outputs = ["t1", "e0", "e1"]
        ops = [self._loop("loopnode0", [e0, t0]), mid]
        ops.append(self._loop("loopnode1", [e1, t1]))
        sched = SpyreScheduler(ops)
        self.assertEqual(
            _names(sched.nodes), ["e0", "loopnode0", "mid", "e1", "loopnode1"]
        )

    def test_nop_in_nested_body_lands_before_the_outermost_loop(self):
        ext = self._nop("ext", reads="x")
        a = self._buf("a", reads="x")
        b = self._buf("b", reads="a")
        self.outputs = ["b", "ext"]
        outer = self._loop("loopnode0", [a, self._loop("loopnode1", [ext, b])])
        sched = SpyreScheduler([outer])
        self.assertEqual(_names(sched.nodes), ["ext", "loopnode0"])
        inner = sched.nodes[1].get_nodes()[1]
        self.assertIsInstance(inner, LoopSchedulerNode)
        self.assertEqual(_names(inner.get_nodes()), ["b"])

    def test_an_extern_on_another_device_in_a_body_is_still_hoisted(self):
        t = self._buf("t", reads="x")
        ext = self._extern("ext", reads="x", device="cpu")
        self.outputs = ["t", "ext"]
        sched = SpyreScheduler([self._loop("loopnode0", [ext, t])])
        self.assertEqual(_names(sched.nodes), ["ext", "loopnode0"])

    def test_a_spyre_extern_in_a_body_raises_runtime_error(self):
        t = self._buf("t", reads="x")
        ext = self._extern("ext", reads="x", device="spyre")
        with self.assertRaisesRegex(
            RuntimeError,
            "extern kernel .* in the body of .*: the IR places it before the loop",
        ):
            SpyreScheduler([self._loop("loopnode0", [ext, t])])

    def test_hoisted_op_reading_a_loop_buffer_is_refused(self):
        t = self._buf("t", reads="x")
        ext = self._nop("ext", reads="t")
        with self.assertRaisesRegex(Unsupported, "ext"):
            SpyreScheduler([self._loop("loopnode0", [t, ext])])

    def test_body_with_no_kernel_is_refused(self):
        ext = self._nop("ext", reads="x")
        with self.assertRaises(Unsupported):
            SpyreScheduler([self._loop("loopnode0", [ext])])

    def test_graph_operations_is_the_leaf_list_after_build(self):
        pre = self._buf("pre", reads="x")
        t = self._buf("t", reads="pre")
        u = self._buf("u", reads="t")
        self.outputs = ["u"]
        V.graph.operations = [pre, self._loop("loopnode0", [t, u])]
        SpyreScheduler(V.graph.operations)
        self.assertEqual(_names(V.graph.operations), ["pre", "t", "u"])


class TestGrouping(_Graph):
    def _nested(self):
        a = self._buf("a", reads="x")
        b = self._buf("b", reads="a")
        c = self._buf("c", reads="b")
        post = self._buf("post", reads="c")
        self.outputs = ["post"]
        inner = self._loop("loopnode1", [b])
        return SpyreScheduler([self._loop("loopnode0", [a, inner, c]), post])

    def test_a_loop_becomes_one_node_with_a_nested_one(self):
        sched = self._nested()
        self.assertEqual(_names(sched.nodes), ["loopnode0", "post"])
        outer = sched.nodes[0]
        self.assertIsInstance(outer, LoopSchedulerNode)
        self.assertEqual(_names(outer.get_nodes()), ["a", "loopnode1", "c"])
        self.assertEqual(outer.loop_count, 4)

    def test_external_reads_exclude_the_loops_own_buffers(self):
        outer = self._nested().nodes[0]
        self.assertEqual({d.name for d in outer.read_writes.reads}, {"x"})
        self.assertEqual({d.name for d in outer.unmet_dependencies}, set())

    def test_body_buffer_defining_op_is_the_outermost_loop(self):
        sched = self._nested()
        for name in ("a", "b", "c"):
            self.assertIs(sched.name_to_buf[name].defining_op, sched.nodes[0])

    def test_name_to_fused_node_maps_every_descendant_to_the_outermost_loop(self):
        sched = self._nested()
        for name in ("a", "b", "c", "loopnode0", "loopnode1"):
            self.assertIs(sched.name_to_fused_node[name], sched.nodes[0])

    def test_order_fields_are_set_on_leaves_and_loops(self):
        sched = self._nested()
        outer, post = sched.nodes
        self.assertEqual((outer.min_order, outer.max_order), (0, 2))
        self.assertEqual((post.min_order, post.max_order), (3, 3))
        inner = outer.get_nodes()[1]
        self.assertEqual((inner.min_order, inner.max_order), (1, 1))

    def test_count_source_buffer_is_a_live_dependency(self):
        cnt = self._buf("cnt", reads="x")
        t = self._buf("t", reads="x")
        self.outputs = ["t"]
        loop = self._loop("loopnode0", [t])
        loop.count_source = LoopCountSource(buffer="cnt", index=0, max_value=4)
        sched = SpyreScheduler([cnt, loop])
        self.assertEqual(_names(sched.nodes), ["cnt", "loopnode0"])
        loop_snode = sched.nodes[1]
        self.assertIn(StarDep("cnt"), loop_snode.read_writes.reads)
        self.assertIn("cnt", {d.name for d in loop_snode.unmet_dependencies})
        users = {u.get_name() for u in sched.name_to_buf["cnt"].users}
        self.assertIn("t", users)


class TestLoopDependencies(_Graph):
    def test_child_mutating_an_internal_buffer_is_no_self_dependency(self):
        t = self._buf("t", reads="x")
        upd = self._buf("upd", reads="t", mutates="t")
        out = self._buf("out", reads="t")
        self.outputs = ["out"]
        sched = SpyreScheduler([self._loop("loopnode0", [t, upd, out])])
        loop_snode = sched.nodes[0]
        self.assertEqual(
            {d.name for d in loop_snode.unmet_dependencies}
            & set(loop_snode.get_buffer_names()),
            set(),
        )

    def test_child_mutates_external_buffer_later_child_reads_it(self):
        acc = self._buf("acc", reads="x")
        upd = self._buf("upd", reads="acc", mutates="acc")
        rd = self._buf("rd", reads="acc")
        post = self._buf("post", reads="rd")
        self.outputs = ["post", "acc"]
        sched = SpyreScheduler([acc, self._loop("loopnode0", [upd, rd]), post])
        self.assertEqual(_names(sched.nodes), ["acc", "loopnode0", "post"])
        leaves = {n.get_name(): n for n in sched.nodes[1].get_nodes()}
        # rd reads the value upd wrote: its dependency names upd's buffer.
        self.assertIn("upd", {d.name for d in leaves["rd"].unmet_dependencies})
        self.assertIn("acc", {d.name for d in sched.nodes[1].unmet_dependencies})

    def test_loop_reading_a_mutated_input_runs_after_the_mutator(self):
        a = self._buf("a", reads="x")
        mut = self._buf("mut", reads="x", mutates="a")
        t = self._buf("t", reads="a")
        self.outputs = ["t", "a"]
        sched = SpyreScheduler([a, mut, self._loop("loopnode0", [t])])
        self.assertEqual(_names(sched.nodes), ["a", "mut", "loopnode0"])
        self.assertIn("mut", {d.name for d in sched.nodes[2].unmet_dependencies})

    def test_reader_after_loop_sees_body_mutation(self):
        pre = self._buf("pre", reads="x")
        upd = self._buf("upd", reads="pre", mutates="pre")
        post = self._buf("post", reads="pre")
        self.outputs = ["post"]
        sched = SpyreScheduler([pre, self._loop("loopnode0", [upd]), post])
        self.assertEqual(_names(sched.nodes), ["pre", "loopnode0", "post"])
        self.assertIn("upd", {d.name for d in sched.nodes[2].unmet_dependencies})

    def test_additional_deps_of_a_child_reach_the_loop(self):
        side = self._buf("side", reads="x")
        t = self._buf("t", reads="x")
        self.outputs = ["t", "side"]
        V.graph.additional_star_deps["t"].add("side")
        sched = SpyreScheduler([side, self._loop("loopnode0", [t])])
        self.assertIn("side", {d.name for d in sched.nodes[1].unmet_dependencies})


class TestDce(_Graph):
    def test_dead_loop_is_removed_with_its_body(self):
        t = self._buf("t", reads="x")
        u = self._buf("u", reads="t")
        keep = self._buf("keep", reads="x")
        self.outputs = ["keep"]
        sched = SpyreScheduler([self._loop("loopnode0", [t, u]), keep])
        self.assertEqual(_names(sched.nodes), ["keep"])
        for name in ("loopnode0", "t", "u"):
            self.assertIn(name, V.graph.removed_operations)
        for name in ("t", "u"):
            self.assertIn(name, V.graph.removed_buffers)

    def test_live_loop_keeps_an_unread_body_buffer(self):
        t = self._buf("t", reads="x")
        dead = self._buf("dead", reads="t")
        out = self._buf("out", reads="t")
        self.outputs = ["out"]
        sched = SpyreScheduler([self._loop("loopnode0", [t, dead, out])])
        self.assertEqual(_names(sched.nodes[0].get_nodes()), ["t", "dead", "out"])
        for name in ("t", "dead", "out"):
            self.assertNotIn(name, V.graph.removed_buffers)

    def test_nested_loop_with_no_external_user_is_dead(self):
        a = self._buf("a", reads="x")
        b = self._buf("b", reads="a")
        keep = self._buf("keep", reads="x")
        self.outputs = ["keep"]
        outer = self._loop("loopnode0", [a, self._loop("loopnode1", [b])])
        sched = SpyreScheduler([outer, keep])
        self.assertEqual(_names(sched.nodes), ["keep"])
        for name in ("loopnode0", "loopnode1", "a", "b"):
            self.assertIn(name, V.graph.removed_operations)

    def test_force_live_body_op_keeps_its_loop(self):
        t = self._buf("t", reads="x")
        t._coarse_tile_force_live = True
        keep = self._buf("keep", reads="x")
        self.outputs = ["keep"]
        sched = SpyreScheduler([self._loop("loopnode0", [t]), keep])
        self.assertEqual(_names(sched.nodes), ["loopnode0", "keep"])
        self.assertNotIn("t", V.graph.removed_buffers)

    def test_loop_with_a_force_live_member_reports_side_effects(self):
        # No has_side_effects patch is installed here (none is with the switch
        # on): the loop node must answer with the same rule as the DCE.
        t = self._buf("t", reads="x")
        t._coarse_tile_force_live = True
        keep = self._buf("keep", reads="x")
        self.outputs = ["keep"]
        sched = SpyreScheduler([self._loop("loopnode0", [t]), keep])
        loop = sched.nodes[0]
        self.assertIsInstance(loop, LoopSchedulerNode)
        self.assertTrue(loop.has_side_effects())

    def test_mutation_layout_write_is_kept(self):
        pre = self._buf("pre", reads="x")
        upd = self._buf("upd", reads="x", mutates="pre")
        keep = self._buf("keep", reads="x")
        self.outputs = ["keep"]
        sched = SpyreScheduler([pre, upd, keep])
        self.assertIn("upd", _names(sched.nodes))

    def test_dead_node_outside_loops_is_removed(self):
        dead = self._buf("dead", reads="x")
        keep = self._buf("keep", reads="x")
        self.outputs = ["keep"]
        sched = SpyreScheduler([dead, keep])
        self.assertEqual(_names(sched.nodes), ["keep"])
        self.assertIn("dead", V.graph.removed_operations)
        self.assertIn("dead", V.graph.removed_buffers)

    def test_use_dce_false_removes_nothing(self):
        dead = self._buf("dead", reads="x")
        t = self._buf("t", reads="x")
        keep = self._buf("keep", reads="x")
        self.outputs = ["keep"]
        with torch._inductor.config.patch(use_dce=False):
            sched = SpyreScheduler([dead, self._loop("loopnode0", [t]), keep])
        self.assertEqual(_names(sched.nodes), ["dead", "loopnode0", "keep"])
        self.assertEqual(set(V.graph.removed_operations), set())

    def test_weak_deps_on_a_removed_node_are_pruned(self):
        dead = self._buf("dead", reads="x")
        keep = self._buf("keep", reads="x")
        self.outputs = ["keep"]
        V.graph.additional_buffer_deps["keep"].add("dead")
        sched = SpyreScheduler([dead, keep])
        self.assertEqual(_names(sched.nodes), ["keep"])
        self.assertNotIn("dead", {d.name for d in sched.nodes[0].unmet_dependencies})


class TestDceMatchesStock(_FlatGraph):
    """On a graph with no loop, Spyre's DCE removes what the stock pass removes
    with today's ``SchedulerNode.has_side_effects`` patch (patches.py)."""

    def _ops(self):
        pre = self._buf("pre", reads="x")
        upd = self._buf("upd", reads="x", mutates="pre")
        dead = self._buf("dead", reads="pre")
        live = self._buf("live", reads="pre")
        forced = self._buf("forced", reads="x")
        forced._coarse_tile_force_live = True
        self.outputs = ["live"]
        return [pre, upd, dead, live, forced]

    def _removed(self, cls):
        sched = self._build(cls)
        # Kept nodes as a set: the stock scheduler also reorders this CPU graph,
        # which is not what is compared here.
        return (
            sorted(_names(sched.nodes)),
            sorted(V.graph.removed_operations),
            sorted(V.graph.removed_buffers),
        )

    def test_same_removals_as_the_patched_stock_pass(self):
        original = SchedulerNode.has_side_effects

        def patched(node):
            # The rule patches.py installs today, written out: the oracle.
            if getattr(node.node, "_coarse_tile_force_live", False):
                return True
            if isinstance(node.node, ComputedBuffer) and isinstance(
                node.node.layout, MutationLayoutSHOULDREMOVE
            ):
                return True
            return original(node)

        with mock.patch.object(SchedulerNode, "has_side_effects", patched):
            stock = self._removed(Scheduler)
        self.assertEqual(self._removed(SpyreScheduler), stock)

    def test_side_effect_rules(self):
        self._exit()
        self.setUp()
        ops = {op.get_name(): op for op in self._ops()}
        sched = Scheduler([])
        nodes = {n: sched.create_scheduler_node(op) for n, op in ops.items()}
        self.assertTrue(has_spyre_side_effects(nodes["upd"]))
        self.assertTrue(has_spyre_side_effects(nodes["forced"]))
        self.assertFalse(has_spyre_side_effects(nodes["dead"]))


class _Identity:
    """Stands for a node-pass pipeline: records each call, returns the list."""

    calls: list = []

    def __init__(self, tag):
        self.tag = tag

    def __call__(self, nodes):
        type(self).calls.append((self.tag, _names(nodes)))
        return nodes


def _identity_passes():
    """Replace both node-pass pipelines (looked up on the passes module)."""
    from torch_spyre._inductor import passes

    _Identity.calls = []
    return (
        mock.patch.object(passes, "CustomPreFusionPasses", lambda: _Identity("pre")),
        mock.patch.object(passes, "CustomPostFusionPasses", lambda: _Identity("post")),
    )


class TestPipeline(_Graph):
    def test_order_check_raises_on_a_non_topological_list(self):
        a = self._buf("a", reads="x")
        b = self._buf("b", reads="a")
        self.outputs = ["b"]
        with self.assertRaisesRegex(RuntimeError, "b .*a.*later"):
            SpyreScheduler([b, a])

    def test_spyre_node_passes_run_once_in_order_on_the_grouped_list(self):
        pre = self._buf("pre", reads="x")
        t = self._buf("t", reads="pre")
        self.outputs = ["t"]
        first, second = _identity_passes()
        with first, second:
            SpyreScheduler([pre, self._loop("loopnode0", [t])])
        self.assertEqual(
            _Identity.calls,
            [("pre", ["pre", "loopnode0"]), ("post", ["pre", "loopnode0"])],
        )

    def test_upstream_build_stages_are_not_called(self):
        a = self._buf("a", reads="x")
        t = self._buf("t", reads="a")
        self.outputs = ["t"]
        stages = (
            "fuse_nodes",
            "compute_ancestors",
            "compute_input_distances",
            "topological_sort_schedule",
            "create_foreach_nodes",
            "merge_loops",
            "finalize_multi_template_buffers",
            "_populate_stream_assignments",
            "_populate_mempool_assignments",
        )
        with contextlib.ExitStack() as stack:
            for name in stages:
                stack.enter_context(
                    mock.patch.object(Scheduler, name, side_effect=AssertionError(name))
                )
            stack.enter_context(
                mock.patch(
                    "torch._inductor.memory.reorder_for_peak_memory",
                    side_effect=AssertionError("reorder_for_peak_memory"),
                )
            )
            SpyreScheduler([a, self._loop("loopnode0", [t])])


class TestSelection(_Graph):
    def _spyre_buf(self, name, reads="x"):
        buf = self._buf(name, reads=reads)
        buf.layout = FixedLayout(torch.device(DEVICE_NAME), torch.float32, [8], [1])
        return buf

    def test_graph_has_spyre_op(self):
        cpu = self._buf("cpu", reads="x")
        self.assertFalse(graph_has_spyre_op([cpu]))
        dev = self._spyre_buf("dev")
        self.assertTrue(graph_has_spyre_op([cpu, self._loop("loopnode0", [dev])]))

    def test_graph_without_spyre_op_uses_the_stock_scheduler(self):
        V.graph.operations = [self._buf("a", reads="x")]
        self.outputs = ["a"]
        sched = build_scheduler(V.graph)
        self.assertIs(type(sched), Scheduler)
        self.assertIs(V.graph.scheduler, sched)

    def test_graph_with_spyre_op_uses_spyre_scheduler(self):
        V.graph.operations = [self._spyre_buf("a", reads="x")]
        self.outputs = ["a"]
        first, second = _identity_passes()
        with first, second:
            sched = build_scheduler(V.graph)
        self.assertIs(type(sched), SpyreScheduler)

    def test_a_non_spyre_graph_holding_a_loop_node_is_refused(self):
        t = self._buf("t", reads="x")
        V.graph.operations = [self._loop("loopnode0", [t])]
        with self.assertRaisesRegex(RuntimeError, "LoopNode"):
            build_scheduler(V.graph)

    def test_switch_off_installs_the_patches(self):
        from torch_spyre._inductor.patches import enable_spyre_context

        before = _scheduler_methods()
        with spyre_config.patch(spyre_scheduler=False), enable_spyre_context([]):
            self.assertNotEqual(_scheduler_methods(), before)

    def test_switch_on_installs_neither_patch(self):
        from torch_spyre._inductor.patches import enable_spyre_context

        before = _scheduler_methods()
        with spyre_config.patch(spyre_scheduler=True), enable_spyre_context([]):
            self.assertEqual(_scheduler_methods(), before)
        self.assertEqual(_scheduler_methods(), before)

    def test_second_update_reuses_pre_scheduling(self):
        from torch_spyre._inductor import passes
        from torch_spyre._inductor.patches import enable_spyre_context

        runs = []

        class _Pre:
            def __call__(self, graph):
                runs.append(graph)

        V.graph.operations = [self._buf("a", reads="x")]
        self.outputs = ["a"]
        with (
            mock.patch.object(passes, "CustomPreSchedulingPasses", _Pre),
            spyre_config.patch(spyre_scheduler=True),
            enable_spyre_context([]),
        ):
            V.graph._update_scheduler()
            first = V.graph.scheduler
            V.graph._update_scheduler()
        self.assertEqual(len(runs), 1)
        self.assertIsNot(V.graph.scheduler, first)


def _scheduler_methods():
    from torch_spyre._inductor.loop_scheduler import _PATCHED

    methods = {name: Scheduler.__dict__[name] for name in _PATCHED}
    methods["has_side_effects"] = SchedulerNode.__dict__["has_side_effects"]
    methods["refresh"] = scheduler_module.refresh_group_node_dependencies
    return methods


class TestReleaseGate(_Graph):
    def test_unsupported_release_warns_and_builds(self):
        a = self._buf("a", reads="x")
        self.outputs = ["a"]
        with (
            mock.patch.object(torch, "__version__", "2.99.0"),
            self.assertLogs("spyre.inductor.spyre_scheduler", "WARNING") as logs,
        ):
            sched = SpyreScheduler([a])
        self.assertEqual(_names(sched.nodes), ["a"])
        self.assertIn("2.99.0", "\n".join(logs.output))
        self.assertIn("2.14", "\n".join(logs.output))

    def test_unsupported_release_does_not_refuse_a_loop_when_switch_on(self):
        from torch_spyre._inductor import passes

        t = self._buf("t", reads="x")
        loop = self._loop("loopnode0", [t])
        V.graph.operations = [loop]
        spyre_scheduler.select(V.graph, True)
        with mock.patch.object(torch, "__version__", "2.98.0"):
            passes._hand_off_loop_nodes(V.graph)
        self.assertEqual(V.graph.operations, [loop])

    def test_hand_off_follows_the_choice_made_at_entry_not_the_live_config(self):
        # The patched stock scheduler was chosen when the compile started; a
        # config.patch after that must not skip the patched path's refusal.
        from torch_spyre._inductor import passes

        t = self._buf("t", reads="x")
        V.graph.operations = [self._loop("loopnode0", [t])]
        spyre_scheduler.select(V.graph, False)
        with (
            mock.patch.object(torch, "__version__", "2.98.0"),
            spyre_config.patch(spyre_scheduler=True),
            self.assertRaisesRegex(Unsupported, "2.98.0"),
        ):
            passes._hand_off_loop_nodes(V.graph)
