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

import importlib

import torch

from torch._inductor import scheduler as scheduler_module
from torch._inductor.scheduler import FusedSchedulerNode, Scheduler
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor.spyre_scheduler import (
    ALLOWED_MISSING,
    UPSTREAM_SURFACE,
    SpyreScheduler,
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
