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
"""Record-and-resolve ordering deps for removed buffers (issues #6418, #6967).

``Scheduler.compute_dependencies`` turns every name in
``V.graph.additional_buffer_deps`` / ``additional_star_deps`` into a fake
``WeakDep`` on a buffer in ``name_to_buf``, and ``compute_ancestors`` looks
that buffer up by name. Pre-scheduling passes remove ops through
``remove_buffer_op(graph, op, taken_over_by=...)``, which records the removed
op's reads and takeover target, and ``resolve_ordering_deps(graph)`` rewrites
both tables once at scheduler entry.

These tests cover:
1. the resolver rules directly (value role, key role, chains, cycles,
   self-deps, reader-cycle errors, unrecorded removal errors);
2. every pre-scheduling removal site calling ``remove_buffer_op`` with the
   expected takeover;
3. AST guard scans preventing raw ``removed_buffers.add(`` and
   ``remove_op(`` / ``remove_ops(`` calls outside ``loop_node.py`` and the
   explicit allowlist.
"""

import ast
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import sympy
import torch
from torch import fx
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    Scatter,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.constants import COPY_BACK_CANDIDATE_ATTR
from torch_spyre._inductor.deadcode_elimination import deadcode_elimination
from torch_spyre._inductor.dedup_constants import _drop_constant
from torch_spyre._inductor.ir import FixedTiledLayout, SpyreConstantFallback
from torch_spyre._inductor.loop_carries import elide_loop_carry_self_copies
from torch_spyre._inductor import loop_node
from torch_spyre._inductor.loop_node import (
    LoopCarryRecord,
    LoopNode,
    remove_buffer_op,
    resolve_ordering_deps,
)
from torch_spyre._inductor.propagate_layouts import _resolve_copy_back_candidates
from torch_spyre._inductor.read_copy_elision import (
    ReadCopyElisionRecord,
    elide_proven_read_copies,
)
from torch_spyre._inductor.wsr.for_each_tile_lowering import _take_active_counts
from torch_spyre._inductor.wsr.while_loop_bridge import elide_forwarded_carry_copies


class _ReadWrites:
    def __init__(self, reads=(), writes=()):
        self.reads = OrderedSet(
            MemoryDep(r, sympy.Integer(0), (), ()) if isinstance(r, str) else r
            for r in reads
        )
        self.writes = OrderedSet(
            MemoryDep(w, sympy.Integer(0), (), ()) if isinstance(w, str) else w
            for w in writes
        )


class _StubOp:
    """Minimal op stand-in with distinct buffer/operation names when requested."""

    def __init__(self, name, reads=(), *, operation_name=None, writes=None):
        self._name = name
        self._operation_name = operation_name or name
        self._reads = tuple(reads)
        self._writes = tuple(writes) if writes is not None else (name,)

    def get_name(self):
        return self._name

    def get_operation_name(self):
        return self._operation_name

    def get_read_writes(self):
        return _ReadWrites(reads=self._reads, writes=self._writes)

    def get_outputs(self):
        return [self]


def _stub_graph(ops, *, inputs=(), buffer_deps=None, star_deps=None):
    return SimpleNamespace(
        operations=list(ops),
        removed_buffers=set(),
        graph_input_names=list(inputs),
        graph_inputs={name: None for name in inputs},
        constants={},
        name_to_buffer={},
        name_to_op={},
        additional_buffer_deps=defaultdict(OrderedSet, buffer_deps or {}),
        additional_star_deps=defaultdict(OrderedSet, star_deps or {}),
    )


class TestRemoveBufferOpAndResolve(unittest.TestCase):
    """The helper and resolver rules directly."""

    def test_value_role_resolves_through_removed_op_reads_in_order(self):
        first = _StubOp("first", reads=("x",))
        a = _StubOp("a", reads=("x",))
        gone = _StubOp("gone", reads=("x", "a"))
        last = _StubOp("last", reads=("x",))
        consumer = _StubOp("consumer", reads=("x",))
        graph = _stub_graph(
            [first, a, gone, last, consumer],
            inputs=["x"],
            buffer_deps={"consumer": OrderedSet(["first", "gone", "last"])},
        )

        remove_buffer_op(graph, gone)
        resolve_ordering_deps(graph)

        self.assertIn("gone", graph.removed_buffers)
        self.assertEqual(
            list(graph.additional_buffer_deps["consumer"]),
            ["first", "x", "a", "last"],
        )

    def test_value_role_resolves_transitively_independent_of_removal_order(self):
        a = _StubOp("a", reads=("x",))
        b = _StubOp("b", reads=("a",))
        c = _StubOp("c", reads=("b",))
        consumer = _StubOp("consumer", reads=("x",))

        for order in ((b, c), (c, b)):
            with self.subTest(order=[op.get_name() for op in order]):
                graph = _stub_graph(
                    [a, b, c, consumer],
                    inputs=["x"],
                    buffer_deps={"consumer": OrderedSet(["c"])},
                )
                for removed in order:
                    remove_buffer_op(graph, removed)
                resolve_ordering_deps(graph)
                self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["a"])

    def test_value_role_drops_readless_removed_op_and_empty_entry(self):
        const = _StubOp("const", reads=())
        consumer = _StubOp("consumer", reads=("x",))
        graph = _stub_graph(
            [const, consumer],
            inputs=["x"],
            buffer_deps={"consumer": OrderedSet(["const"])},
        )

        remove_buffer_op(graph, const)
        resolve_ordering_deps(graph)

        self.assertNotIn("consumer", graph.additional_buffer_deps)

    def test_value_role_cycle_in_removed_reads_terminates(self):
        a = _StubOp("a", reads=("b", "x"))
        b = _StubOp("b", reads=("a",))
        consumer = _StubOp("consumer", reads=("x",))
        graph = _stub_graph(
            [a, b, consumer],
            inputs=["x"],
            buffer_deps={"consumer": OrderedSet(["a"])},
        )

        remove_buffer_op(graph, a)
        remove_buffer_op(graph, b)
        resolve_ordering_deps(graph)

        self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["x"])

    def test_key_role_moves_entry_along_takeover_chain_and_merges_in_order(self):
        a = _StubOp("a", reads=("x",))
        b = _StubOp("b", reads=("x",))
        c = _StubOp("c", reads=("x",))
        gone1 = _StubOp("gone1", reads=("x",))
        gone2 = _StubOp("gone2", reads=("x",))
        final = _StubOp("final", reads=("x",))
        graph = _stub_graph(
            [a, b, c, gone1, gone2, final],
            inputs=["x"],
            buffer_deps={
                "final": OrderedSet(["a"]),
                "gone1": OrderedSet(["b", "a"]),
                "gone2": OrderedSet(["c"]),
            },
        )

        remove_buffer_op(graph, gone1, taken_over_by=gone2)
        remove_buffer_op(graph, gone2, taken_over_by=final)
        resolve_ordering_deps(graph)

        self.assertNotIn("gone1", graph.additional_buffer_deps)
        self.assertNotIn("gone2", graph.additional_buffer_deps)
        self.assertEqual(
            list(graph.additional_buffer_deps["final"]),
            ["a", "b", "c"],
        )

    def test_key_role_with_no_takeover_is_dropped(self):
        a = _StubOp("a", reads=("x",))
        gone = _StubOp("gone", reads=("x",))
        graph = _stub_graph(
            [a, gone],
            inputs=["x"],
            buffer_deps={"gone": OrderedSet(["a"])},
            star_deps={"gone": OrderedSet(["a"])},
        )

        remove_buffer_op(graph, gone)
        resolve_ordering_deps(graph)

        self.assertNotIn("gone", graph.additional_buffer_deps)
        self.assertNotIn("gone", graph.additional_star_deps)

    def test_key_role_handles_differing_buffer_and_operation_names(self):
        a = _StubOp("a", reads=("x",))
        gone = _StubOp("buf3", reads=("x",), operation_name="op7")
        takeover = _StubOp("buf9", reads=("x",), operation_name="op9")
        graph = _stub_graph(
            [a, gone, takeover],
            inputs=["x"],
            buffer_deps={"op7": OrderedSet(["a"])},
        )

        remove_buffer_op(graph, gone, taken_over_by=takeover)
        resolve_ordering_deps(graph)

        self.assertNotIn("op7", graph.additional_buffer_deps)
        self.assertEqual(list(graph.additional_buffer_deps["op9"]), ["a"])

    def test_key_role_moves_to_multiple_takeovers(self):
        src = _StubOp("src", reads=("x",))
        gone = _StubOp("gone", reads=("x",))
        c1 = _StubOp("c1", reads=("x",))
        c2 = _StubOp("c2", reads=("x",))
        graph = _stub_graph(
            [src, gone, c1, c2],
            inputs=["x"],
            buffer_deps={"gone": OrderedSet(["src", "c1"])},
        )

        remove_buffer_op(graph, gone, taken_over_by=[c1, c2])
        resolve_ordering_deps(graph)

        self.assertNotIn("gone", graph.additional_buffer_deps)
        self.assertEqual(list(graph.additional_buffer_deps["c1"]), ["src"])
        self.assertEqual(list(graph.additional_buffer_deps["c2"]), ["src", "c1"])

    def test_key_role_diamond_takeover_deduplicates_without_cycle_error(self):
        src = _StubOp("src", reads=("x",))
        root = _StubOp("root", reads=("x",))
        left = _StubOp("left", reads=("x",))
        right = _StubOp("right", reads=("x",))
        sink = _StubOp("sink", reads=("x",))
        graph = _stub_graph(
            [src, root, left, right, sink],
            inputs=["x"],
            buffer_deps={"root": OrderedSet(["src"])},
        )

        remove_buffer_op(graph, root, taken_over_by=[left, right])
        remove_buffer_op(graph, left, taken_over_by=sink)
        remove_buffer_op(graph, right, taken_over_by=sink)
        resolve_ordering_deps(graph)

        self.assertNotIn("root", graph.additional_buffer_deps)
        self.assertEqual(list(graph.additional_buffer_deps["sink"]), ["src"])

    def test_resolve_value_memoizes_shared_removed_subgraph(self):
        src = _StubOp("src", reads=("x",))
        # Build a deep diamond chain that would be exponential without memoization.
        ops = [src]
        prev = src
        for i in range(25):
            a = _StubOp(f"a_{i}", reads=(prev.get_name(),))
            b = _StubOp(f"b_{i}", reads=(prev.get_name(),))
            join = _StubOp(f"j_{i}", reads=(a.get_name(), b.get_name()))
            ops.extend([a, b, join])
            prev = join
        consumer1 = _StubOp("consumer1", reads=("x",))
        consumer2 = _StubOp("consumer2", reads=("x",))
        graph = _stub_graph(
            [*ops, consumer1, consumer2],
            inputs=["x"],
            buffer_deps={
                "consumer1": OrderedSet([prev.get_name()]),
                "consumer2": OrderedSet([prev.get_name()]),
            },
        )
        for op in ops:
            if op is not src:
                remove_buffer_op(graph, op)
        resolve_ordering_deps(graph)

        self.assertEqual(list(graph.additional_buffer_deps["consumer1"]), ["src"])
        self.assertEqual(list(graph.additional_buffer_deps["consumer2"]), ["src"])

    def test_resolve_value_cycle_does_not_poison_cache(self):
        x = _StubOp("x", reads=())
        c = _StubOp("c", reads=())
        a = _StubOp("a", reads=("b", "c"))
        b = _StubOp("b", reads=("a", "x"))
        consumer_a = _StubOp("consumer_a", reads=())
        consumer_b = _StubOp("consumer_b", reads=())
        graph = _stub_graph(
            [x, c, a, b, consumer_a, consumer_b],
            buffer_deps={
                "consumer_a": OrderedSet(["a"]),
                "consumer_b": OrderedSet(["b"]),
            },
        )

        remove_buffer_op(graph, a)
        remove_buffer_op(graph, b)
        resolve_ordering_deps(graph)

        self.assertEqual(list(graph.additional_buffer_deps["consumer_a"]), ["x", "c"])
        self.assertEqual(list(graph.additional_buffer_deps["consumer_b"]), ["c", "x"])

    def test_key_role_with_loop_node_takeover_drops_internal_self_deps(self):
        ext = _StubOp("ext", reads=("x",))
        body_buf = _StubOp("body_buf", reads=("x",))
        marker = _StubOp("marker", reads=("ext",))
        loop = LoopNode("loopnode0", [marker, body_buf], induction=None, trip_count=4)
        graph = _stub_graph(
            [ext, loop],
            inputs=["x"],
            buffer_deps={"marker": OrderedSet(["ext", "body_buf"])},
        )

        remove_buffer_op(graph, marker, taken_over_by=loop)
        resolve_ordering_deps(graph)

        self.assertNotIn("marker", graph.additional_buffer_deps)
        self.assertEqual(list(graph.additional_buffer_deps["loopnode0"]), ["ext"])

    def test_self_dep_created_by_resolution_is_dropped(self):
        source = _StubOp("source", reads=("x",))
        gone = _StubOp("gone", reads=("source",))
        other = _StubOp("other", reads=("x",))
        graph = _stub_graph(
            [source, other, gone],
            inputs=["x"],
            buffer_deps={"source": OrderedSet(["gone", "other"])},
            star_deps={"source": OrderedSet(["gone"])},
        )

        remove_buffer_op(graph, gone)
        resolve_ordering_deps(graph)

        self.assertEqual(list(graph.additional_buffer_deps["source"]), ["other"])
        self.assertNotIn("source", graph.additional_star_deps)

    def test_star_deps_follow_the_same_rules(self):
        src = _StubOp("src", reads=("x",))
        gone = _StubOp("gone", reads=("src",))
        consumer = _StubOp("consumer", reads=("x",))
        graph = _stub_graph(
            [src, gone, consumer],
            inputs=["x"],
            star_deps={"consumer": OrderedSet(["gone"])},
        )

        remove_buffer_op(graph, gone, taken_over_by=consumer)
        resolve_ordering_deps(graph)

        self.assertEqual(list(graph.additional_star_deps["consumer"]), ["src"])

    def test_moving_entry_onto_upstream_takeover_rejects_reader_cycle(self):
        source = _StubOp("source", reads=("x",))
        reader = _StubOp("reader", reads=("source",))
        handoff = _StubOp("handoff", reads=("source",))
        graph = _stub_graph(
            [source, reader, handoff],
            inputs=["x"],
            buffer_deps={"handoff": OrderedSet(["reader"])},
        )

        remove_buffer_op(graph, handoff, taken_over_by=source)

        with self.assertRaisesRegex(RuntimeError, "own reader 'reader'"):
            resolve_ordering_deps(graph)

    def test_moving_entry_onto_upstream_takeover_rejects_transitive_reader_cycle(self):
        source = _StubOp("source", reads=("x",))
        reader = _StubOp("reader", reads=("source",))
        downstream = _StubOp("downstream", reads=("reader",))
        handoff = _StubOp("handoff", reads=("source",))
        graph = _stub_graph(
            [source, reader, downstream, handoff],
            inputs=["x"],
            buffer_deps={"handoff": OrderedSet(["downstream"])},
        )

        remove_buffer_op(graph, handoff, taken_over_by=source)

        with self.assertRaisesRegex(RuntimeError, "transitively reads 'source'"):
            resolve_ordering_deps(graph)

    def test_void_op_with_none_buffer_name_is_ignored_cleanly(self):
        src = _StubOp("src", reads=("x",))
        void_op = _StubOp(None, reads=("x",), operation_name="op_void", writes=())
        consumer = _StubOp("consumer", reads=("x",))
        graph = _stub_graph(
            [src, void_op, consumer],
            inputs=["x"],
            buffer_deps={"op_void": OrderedSet(["src"])},
        )

        resolve_ordering_deps(graph)

        self.assertEqual(list(graph.additional_buffer_deps["op_void"]), ["src"])

    def test_live_mutation_output_stays_live_unless_removed(self):
        from torch._inductor import ir as inductor_ir

        mut_cls = getattr(inductor_ir, "MutationOutput", None)
        if mut_cls is None:
            self.skipTest("MutationOutput not present in this PyTorch version")
        consumer = _StubOp("consumer", reads=("x",))
        mut = mut_cls.__new__(mut_cls)
        graph = _stub_graph(
            [consumer],
            inputs=["x"],
            buffer_deps={"consumer": OrderedSet(["mut_out"])},
        )
        graph.name_to_buffer["mut_out"] = mut

        resolve_ordering_deps(graph)
        self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["mut_out"])

        graph.removed_buffers.add("mut_out")
        with self.assertRaisesRegex(RuntimeError, "mut_out.*without remove_buffer_op"):
            resolve_ordering_deps(graph)

    def test_unrecorded_removed_buffer_raises_clear_error(self):
        consumer = _StubOp("consumer", reads=("x",))
        graph = _stub_graph(
            [consumer],
            inputs=["x"],
            buffer_deps={"consumer": OrderedSet(["buf12"])},
        )
        graph.removed_buffers.add("buf12")

        with self.assertRaisesRegex(
            RuntimeError,
            "buf12.*without remove_buffer_op.*remove_buffer_op\\(graph, op",
        ):
            resolve_ordering_deps(graph)

    def test_missing_value_name_raises_clear_error(self):
        consumer = _StubOp("consumer", reads=("x",))
        graph = _stub_graph(
            [consumer],
            inputs=["x"],
            buffer_deps={"consumer": OrderedSet(["ghost"])},
        )

        with self.assertRaisesRegex(RuntimeError, "ghost.*not a live buffer"):
            resolve_ordering_deps(graph)

    def test_missing_key_name_raises_clear_error(self):
        src = _StubOp("src", reads=("x",))
        graph = _stub_graph(
            [src],
            inputs=["x"],
            buffer_deps={"vanished": OrderedSet(["src"])},
        )

        with self.assertRaisesRegex(RuntimeError, "vanished.*not a live operation"):
            resolve_ordering_deps(graph)

    def test_graph_without_dep_tables_is_safe(self):
        op = _StubOp("dup", reads=())
        graph = SimpleNamespace(operations=[op], removed_buffers=set())

        remove_buffer_op(graph, op)
        resolve_ordering_deps(graph)

        self.assertIn("dup", graph.removed_buffers)
        self.assertFalse(hasattr(graph, "additional_buffer_deps"))


class _GraphFixture(unittest.TestCase):
    """A bare ``GraphLowering`` as ``V.graph``, torn down after each test."""

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()
        self.addCleanup(self._graph_ctx.__exit__, None, None, None)
        V.graph.graph_outputs = []

    def _input(self, name, size=8):
        buf = InputBuffer(
            name=name,
            layout=FixedLayout(torch.device("cpu"), torch.float32, [size], [1]),
        )
        V.graph.name_to_buffer[name] = buf
        V.graph.graph_input_names.append(name)
        return buf

    def _buffer(self, name, reads, size=8, stride=None, layout=None):
        box = TensorBox(StorageBox(reads))
        pw = Pointwise.create(
            device=torch.device("cpu"),
            dtype=torch.float32,
            inner_fn=lambda index: box.make_loader()(index),
            ranges=[size],
        )
        buf = ComputedBuffer(
            name=name,
            layout=layout
            or FixedLayout(torch.device("cpu"), torch.float32, [size], stride),
            data=pw.data.data,
        )
        buf.operation_name = name
        V.graph.name_to_buffer[name] = buf
        return buf


class TestReadCopyElisionResolves(_GraphFixture):
    """``elide_proven_read_copies`` hands ``copy_op`` to ``replacement``."""

    def _elide(self, operations, deps):
        V.graph.operations = operations
        V.graph.get_output_names = lambda: []
        V.graph.additional_buffer_deps.update(deps)
        with mock.patch(
            "torch_spyre._inductor.read_copy_elision._prove_matmul_direct_read",
            return_value=(operations[0], "proved"),
        ):
            elide_proven_read_copies(V.graph)
        resolve_ordering_deps(V.graph)

    def _fixture(self, size=8):
        source = self._input("source", size=size)
        copy = self._buffer("copy", source, size=size)
        consumer = self._buffer("consumer", copy, size=size)
        consumer._read_copy_elision_record = ReadCopyElisionRecord(
            consumer_name="consumer",
            copy_name="copy",
            source_name="source",
            direct_inner_fn=lambda: None,
        )
        return copy, consumer

    def test_value_dep_on_elided_copy_resolves_to_source(self):
        copy, consumer = self._fixture()
        self._elide([copy, consumer], {"consumer": OrderedSet(["copy"])})
        self.assertIn("copy", V.graph.removed_buffers, "fixture drifted")
        self.assertEqual(list(V.graph.additional_buffer_deps["consumer"]), ["source"])

    def test_key_dep_on_elided_copy_moves_to_replacement(self):
        copy, consumer = self._fixture()
        other = self._buffer("other", self._input("ox"))
        self._elide([other, copy, consumer], {"copy": OrderedSet(["other"])})
        self.assertNotIn("copy", V.graph.additional_buffer_deps)
        self.assertEqual(list(V.graph.additional_buffer_deps["consumer"]), ["other"])

    def test_orphan_has_no_takeover_and_resolves_through_its_reads(self):
        source = self._input("source")
        copy = self._buffer("copy", source)
        orphan = self._buffer("orphan", source)
        consumer = self._buffer("consumer", copy)
        sibling = self._buffer("sibling", source)
        consumer._read_copy_elision_record = ReadCopyElisionRecord(
            consumer_name="consumer",
            copy_name="copy",
            source_name="source",
            direct_inner_fn=lambda: None,
            orphaned_copy_names=("orphan",),
        )
        self._elide(
            [orphan, copy, consumer, sibling],
            {
                "sibling": OrderedSet(["orphan"]),
                "orphan": OrderedSet(["copy"]),
            },
        )
        self.assertIn("orphan", V.graph.removed_buffers, "fixture drifted")
        self.assertNotIn("orphan", V.graph.additional_buffer_deps)
        self.assertEqual(list(V.graph.additional_buffer_deps["sibling"]), ["source"])


class TestDedupConstantResolves(_GraphFixture):
    """``_drop_constant`` records removal with no takeover and pops maps."""

    def _constant(self):
        return SpyreConstantFallback(
            torch.ops.spyre.constant.default,
            0.0,
            torch.float32,
            torch.device("spyre"),
        )

    def test_duplicate_constant_deps_drop_in_both_roles(self):
        canonical, dup = self._constant(), self._constant()
        consumer = self._buffer("consumer", self._input("x"))
        V.graph.operations = [canonical, dup, consumer]
        V.graph.name_to_buffer[dup.get_name()] = dup
        V.graph.name_to_op[dup.get_operation_name()] = dup
        V.graph.additional_buffer_deps["consumer"] = OrderedSet([dup.get_name()])
        V.graph.additional_buffer_deps[dup.get_operation_name()] = OrderedSet(
            [canonical.get_name()]
        )

        _drop_constant(V.graph.operations, dup, canonical)
        resolve_ordering_deps(V.graph)

        self.assertIn(dup.get_name(), V.graph.removed_buffers, "fixture drifted")
        self.assertNotIn(dup.get_name(), V.graph.name_to_buffer)
        self.assertNotIn(dup.get_operation_name(), V.graph.name_to_op)
        self.assertNotIn("consumer", V.graph.additional_buffer_deps)
        self.assertNotIn(dup.get_operation_name(), V.graph.additional_buffer_deps)


class TestCopyBackElisionResolves(_GraphFixture):
    """``_resolve_copy_back_candidates`` hands ``copy_back`` to ``producer``."""

    def _fixture(self):
        target = self._input("target")
        V.graph.graph_inputs["target"] = TensorBox(StorageBox(target))
        src = self._input("src")
        producer = self._buffer("producer", src, stride=[1])
        stl = SpyreTensorLayout([8], torch.float32)
        producer.layout = FixedTiledLayout(
            torch.device("cpu"), torch.float32, [8], [1], stl
        )
        producer.layouts = [stl]
        target.layouts = [stl]
        copy_back = self._buffer(
            "copy_back",
            producer,
            layout=MutationLayoutSHOULDREMOVE(TensorBox(StorageBox(target))),
        )
        setattr(copy_back, COPY_BACK_CANDIDATE_ATTR, True)
        target.users = [SimpleNamespace(node=copy_back, is_weak=False)]
        return producer, copy_back

    def test_value_and_key_deps_follow_copy_back_to_producer(self):
        producer, copy_back = self._fixture()
        reader = self._buffer("reader", self._input("rx"))
        side = self._buffer("side", self._input("sx"))
        V.graph.operations = [side, producer, copy_back, reader]
        V.graph.additional_buffer_deps["reader"] = OrderedSet(["copy_back"])
        V.graph.additional_buffer_deps["copy_back"] = OrderedSet(["side"])

        _resolve_copy_back_candidates(V.graph.operations)
        resolve_ordering_deps(V.graph)

        self.assertIn("copy_back", V.graph.removed_buffers, "fixture drifted")
        self.assertEqual(list(V.graph.additional_buffer_deps["reader"]), ["producer"])
        self.assertEqual(list(V.graph.additional_buffer_deps["producer"]), ["side"])
        self.assertNotIn("copy_back", V.graph.additional_buffer_deps)


class TestDeadcodeEliminationResolves(_GraphFixture):
    """``deadcode_elimination`` records removals for leaves and ``LoopNode``s."""

    def test_dead_loop_node_records_body_leaves_not_mutation_targets(self):
        x = self._input("x")
        target = self._buffer("dead_target", x)
        body_op = self._buffer(
            "body_op",
            x,
            layout=MutationLayoutSHOULDREMOVE(target),
        )
        loop = LoopNode("loopnode0", [body_op], induction=None, trip_count=4)
        live = self._buffer("live", x)
        V.graph.operations = [target, loop, live]
        V.graph.get_output_names = lambda: ["live"]
        V.graph.additional_buffer_deps["live"] = OrderedSet(["body_op"])
        V.graph.additional_buffer_deps["loopnode0"] = OrderedSet(["x"])

        deadcode_elimination(V.graph)
        resolve_ordering_deps(V.graph)

        self.assertIn("body_op", V.graph.removed_buffers)
        self.assertIn("dead_target", V.graph.removed_buffers)
        self.assertNotIn("loopnode0", V.graph.additional_buffer_deps)
        self.assertEqual(list(V.graph.additional_buffer_deps["live"]), ["x"])


class TestLoopCarrySelfCopyResolves(_GraphFixture):
    """``elide_loop_carry_self_copies`` hands the self-copy to ``scatter``."""

    def test_self_copy_deps_move_to_scatter(self):
        self._input("x")
        self._input("values")
        storage = self._buffer("storage", V.graph.name_to_buffer["x"])
        side = self._buffer("side", V.graph.name_to_buffer["x"])
        clone = self._buffer("clone", storage)
        record = LoopCarryRecord("storage", "clone", None)
        storage._loop_carry_record = record
        clone._loop_carry_record = record
        clone.layout = MutationLayoutSHOULDREMOVE(storage)
        scatter = ComputedBuffer(
            name="update",
            layout=MutationLayoutSHOULDREMOVE(storage),
            data=Scatter(
                device=torch.device("cpu"),
                dtype=torch.float32,
                inner_fn=lambda index: V.ops.load("values", index[0]),
                ranges=[8],
                output_indexer=lambda index: [index[0]],
            ),
        )
        scatter.operation_name = "update"
        V.graph.name_to_buffer["update"] = scatter
        node = LoopNode(
            "outer", [clone, scatter], induction=None, trip_count=4, carries=[record]
        )
        V.graph.operations = [storage, side, node]
        V.graph.additional_buffer_deps["clone"] = OrderedSet(["side"])

        elide_loop_carry_self_copies(V.graph)
        resolve_ordering_deps(V.graph)

        self.assertIn("clone", V.graph.removed_buffers, "fixture drifted")
        self.assertNotIn("clone", V.graph.additional_buffer_deps)
        self.assertEqual(list(V.graph.additional_buffer_deps["update"]), ["side"])


class TestForwardedCarryCopyResolves(_GraphFixture):
    """``elide_forwarded_carry_copies`` hands the copy to upstream ``source``."""

    def _fixture(self):
        x = self._input("x")
        storage = self._buffer("storage", x)
        source = self._buffer("source", x, stride=[1])
        source.layout = FixedLayout(torch.device("cpu"), torch.float32, [8], [1])
        source_record = LoopCarryRecord("storage", "source", None)
        source._loop_carry_record = source_record
        storage._loop_carry_record = source_record

        fwd = self._buffer("fwd", source, stride=[1])
        fwd.layout = FixedLayout(torch.device("cpu"), torch.float32, [8], [1])
        fwd_record = LoopCarryRecord("storage", "fwd", None)
        fwd._loop_carry_record = fwd_record
        fwd._nested_carry_forward = True
        return storage, source, fwd

    def test_forwarded_copy_deps_move_to_source(self):
        storage, source, fwd = self._fixture()
        side = self._buffer("side", V.graph.name_to_buffer["x"])
        V.graph.operations = [storage, side, source, fwd]
        V.graph.additional_buffer_deps["fwd"] = OrderedSet(["side"])

        elide_forwarded_carry_copies(V.graph)
        resolve_ordering_deps(V.graph)

        self.assertIn("fwd", V.graph.removed_buffers, "fixture drifted")
        self.assertNotIn("fwd", V.graph.additional_buffer_deps)
        self.assertEqual(list(V.graph.additional_buffer_deps["source"]), ["side"])

    def test_forwarded_copy_dep_on_source_reader_raises(self):
        storage, source, fwd = self._fixture()
        reader = self._buffer("reader", source)
        V.graph.operations = [storage, source, reader, fwd]
        V.graph.additional_buffer_deps["fwd"] = OrderedSet(["reader"])

        elide_forwarded_carry_copies(V.graph)

        with self.assertRaisesRegex(RuntimeError, "own reader 'reader'"):
            resolve_ordering_deps(V.graph)


class TestActiveCountMarkerResolves(unittest.TestCase):
    """``_take_active_counts`` hands the marker's key-role deps to ``node``."""

    def test_marker_deps_move_to_enclosing_loop_node(self):
        u0 = sympy.Symbol("u0")
        cnt = _StubOp("cnt", reads=("x",))
        marker = _StubOp("marker", reads=("cnt",))
        marker.active_count_max = 4
        body_op = _StubOp("body_op", reads=("x",))
        loop = LoopNode("loopnode0", [marker, body_op], induction=u0, trip_count=4)
        graph = _stub_graph(
            [cnt, loop],
            inputs=["x"],
            buffer_deps={"marker": OrderedSet(["cnt", "body_op"])},
        )

        _take_active_counts(graph)
        resolve_ordering_deps(graph)

        self.assertIn("marker", graph.removed_buffers, "fixture drifted")
        self.assertNotIn("marker", graph.additional_buffer_deps)
        self.assertEqual(list(graph.additional_buffer_deps["loopnode0"]), ["cnt"])


class TestDeadIdentityChainUsesRemoveBufferOp(unittest.TestCase):
    """``_contract_cross_scope_input_materializations`` passes ``replacement``."""

    def test_dead_identity_uses_replacement_as_takeover(self):
        path = Path(loop_node.__file__).parent / "wsr" / "for_each_tile_lowering.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "_contract_cross_scope_input_materializations"
        )
        calls = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "remove_buffer_op"
        ]
        self.assertEqual(len(calls), 1)
        kw = {k.arg: k.value for k in calls[0].keywords}
        self.assertIn("taken_over_by", kw)
        self.assertIsInstance(kw["taken_over_by"], ast.Name)
        self.assertEqual(kw["taken_over_by"].id, "replacement")


# Files allowed to call ``*.removed_buffers.add(...)`` directly (post-scheduler
# bookkeeping after ``resolve_ordering_deps`` has already run).
_ALLOWED_REMOVED_BUFFERS_ADD = {
    "loop_node.py",
    "spyre_kernel.py",
    "hbm_pool_planning.py",
}

# ``(relative_posix_path, enclosing_function)`` allowed to call ``remove_op`` /
# ``remove_ops`` directly instead of ``remove_buffer_op``.
_ALLOWED_RAW_REMOVE_OP = {
    # MultiOutput children of a spliced while_op (no removed_buffers entry).
    ("wsr/while_loop_bridge.py", "splice_while_loop"),
}


def _scan_removed_buffers_add(source: str) -> list[int]:
    tree = ast.parse(source)
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "removed_buffers"
    ]


def _scan_raw_remove_op(source: str) -> list[tuple[int, str | None, str]]:
    tree = ast.parse(source)
    found: list[tuple[int, str | None, str]] = []

    def visit(node: ast.AST, enclosing: str | None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            enclosing = node.name
        if isinstance(node, ast.Call):
            callee = None
            if isinstance(node.func, ast.Name):
                callee = node.func.id
            elif isinstance(node.func, ast.Attribute):
                callee = node.func.attr
            if callee in ("remove_op", "remove_ops"):
                found.append((node.lineno, enclosing, callee))
        for child in ast.iter_child_nodes(node):
            visit(child, enclosing)

    visit(tree, None)
    return found


class TestRemovalSiteGuards(unittest.TestCase):
    """Ensure pre-scheduling removals go through ``remove_buffer_op``."""

    def test_scanner_catches_raw_calls(self):
        self.assertEqual(
            _scan_removed_buffers_add("graph.removed_buffers.add(x)\n"), [1]
        )
        self.assertEqual(
            _scan_raw_remove_op("def f():\n    remove_op(ops, x)\n"),
            [(2, "f", "remove_op")],
        )

    def test_removed_buffers_add_only_in_helper_or_post_scheduler(self):
        inductor = Path(loop_node.__file__).parent
        found = {}
        for path in sorted(inductor.rglob("*.py")):
            rel = path.relative_to(inductor).as_posix()
            if rel in _ALLOWED_REMOVED_BUFFERS_ADD:
                continue
            lines = _scan_removed_buffers_add(path.read_text(encoding="utf-8"))
            if lines:
                found[rel] = lines
        self.assertEqual(
            found,
            {},
            f"removed_buffers.add() outside remove_buffer_op / allowlist: {found}",
        )

    def test_remove_op_only_in_helper_or_allowlist(self):
        inductor = Path(loop_node.__file__).parent
        found = {}
        for path in sorted(inductor.rglob("*.py")):
            rel = path.relative_to(inductor).as_posix()
            if rel == "loop_node.py":
                continue
            hits = [
                (line, fn, callee)
                for line, fn, callee in _scan_raw_remove_op(
                    path.read_text(encoding="utf-8")
                )
                if (rel, fn) not in _ALLOWED_RAW_REMOVE_OP
            ]
            if hits:
                found[rel] = hits
        self.assertEqual(
            found,
            {},
            f"raw remove_op/remove_ops outside remove_buffer_op / allowlist: {found}",
        )
