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
"""Ordering deps follow a buffer a pre-scheduling pass removes (issue #6967).

``Scheduler.compute_dependencies`` turns every name in
``V.graph.additional_buffer_deps`` / ``additional_star_deps`` into a fake
``WeakDep`` on a buffer in ``name_to_buf``, and ``compute_ancestors`` looks
that buffer up by name. A pass that removes a buffer and leaves its name in
either table therefore fails the compile with ``KeyError``, as #6418 did before
``deadcode_elimination`` learned to clean up after itself (#6689).

These tests pin the three passes #6967 lists, one at a time, and the helper
they share. Every fixture is plain IR under a bare ``GraphLowering`` -- no
Spyre device, no compile -- so the assertions are about bookkeeping only.
"""

import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest import mock

import torch
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.constants import COPY_BACK_CANDIDATE_ATTR
from torch_spyre._inductor.dedup_constants import _drop_constant
from torch_spyre._inductor.ir import FixedTiledLayout, SpyreConstantFallback
from torch_spyre._inductor.loop_node import retarget_buffer_deps, rewrite_deps
from torch_spyre._inductor.propagate_layouts import _resolve_copy_back_candidates
from torch_spyre._inductor.read_copy_elision import (
    ReadCopyElisionRecord,
    elide_proven_read_copies,
)


def _graph(*, buffer_deps=None, star_deps=None):
    """A graph stub holding only what the helper reads.

    ``defaultdict(OrderedSet)``, as upstream builds it, so a lookup of an
    absent key inserts an empty entry exactly as the real graph does.
    """
    return SimpleNamespace(
        additional_buffer_deps=defaultdict(OrderedSet, buffer_deps or {}),
        additional_star_deps=defaultdict(OrderedSet, star_deps or {}),
    )


class TestRetargetBufferDeps(unittest.TestCase):
    """The helper itself: both roles of the name, both tables, and the edges."""

    def test_a_dep_on_the_removed_buffer_names_its_replacement(self):
        graph = _graph(buffer_deps={"consumer": OrderedSet(["gone"])})

        retarget_buffer_deps(graph, "gone", "source")

        self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["source"])

    def test_the_replacement_keeps_the_dep_s_place_in_the_entry(self):
        """The order inside an entry is the order the scheduler adds deps in."""
        graph = _graph(buffer_deps={"consumer": OrderedSet(["a", "gone", "b"])})

        retarget_buffer_deps(graph, "gone", "source")

        self.assertEqual(
            list(graph.additional_buffer_deps["consumer"]), ["a", "source", "b"]
        )

    def test_a_dep_with_no_replacement_is_dropped(self):
        graph = _graph(buffer_deps={"consumer": OrderedSet(["gone", "kept"])})

        retarget_buffer_deps(graph, "gone")

        self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["kept"])

    def test_an_entry_emptied_by_the_drop_leaves_the_table(self):
        """An empty entry would key a node's lookup, for nothing."""
        graph = _graph(buffer_deps={"consumer": OrderedSet(["gone"])})

        retarget_buffer_deps(graph, "gone")

        self.assertNotIn("consumer", graph.additional_buffer_deps)

    def test_a_dep_that_would_name_its_own_op_is_dropped(self):
        """An op cannot run after itself, so the self-dep is not retargeted."""
        graph = _graph(buffer_deps={"source": OrderedSet(["gone", "other"])})

        retarget_buffer_deps(graph, "gone", "source")

        self.assertEqual(list(graph.additional_buffer_deps["source"]), ["other"])

    def test_an_entry_left_holding_only_a_self_dep_leaves_the_table(self):
        graph = _graph(buffer_deps={"source": OrderedSet(["gone"])})

        retarget_buffer_deps(graph, "gone", "source")

        self.assertNotIn("source", graph.additional_buffer_deps)

    def test_the_removed_name_as_a_key_leaves_the_table(self):
        """The entry is filed under the op the pass removed: nothing reads it."""
        graph = _graph(
            buffer_deps={"gone": OrderedSet(["a"])},
            star_deps={"gone": OrderedSet(["b"])},
        )

        retarget_buffer_deps(graph, "gone", "source")

        self.assertNotIn("gone", graph.additional_buffer_deps)
        self.assertNotIn("gone", graph.additional_star_deps)

    def test_a_key_that_differs_from_the_buffer_name_is_dropped_explicitly(self):
        """A FallbackKernel names its buffer and its operation differently."""
        graph = _graph(buffer_deps={"op7": OrderedSet(["a"])})

        retarget_buffer_deps(graph, "buf3", "source", removed_operation_name="op7")

        self.assertNotIn("op7", graph.additional_buffer_deps)

    def test_star_deps_get_the_same_treatment(self):
        graph = _graph(star_deps={"consumer": OrderedSet(["gone"])})

        retarget_buffer_deps(graph, "gone", "source")

        self.assertEqual(list(graph.additional_star_deps["consumer"]), ["source"])

    def test_a_star_dep_with_no_replacement_is_dropped_too(self):
        """A strong dep gets no assertion here; the pass decides its fate."""
        graph = _graph(star_deps={"consumer": OrderedSet(["gone"])})

        retarget_buffer_deps(graph, "gone")

        self.assertNotIn("consumer", graph.additional_star_deps)

    def test_a_replacement_equal_to_the_removed_name_changes_nothing(self):
        graph = _graph(buffer_deps={"consumer": OrderedSet(["gone"])})

        retarget_buffer_deps(graph, "gone", "gone")

        self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["gone"])

    def test_a_name_no_entry_mentions_leaves_both_tables_alone(self):
        graph = _graph(
            buffer_deps={"consumer": OrderedSet(["a", "b"])},
            star_deps={"consumer": OrderedSet(["c"])},
        )

        retarget_buffer_deps(graph, "gone", "source")

        self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["a", "b"])
        self.assertEqual(list(graph.additional_star_deps["consumer"]), ["c"])

    def test_rewrite_deps_retargets_many_names_in_one_pass(self):
        graph = _graph(
            buffer_deps={
                "consumer": OrderedSet(["a", "b", "kept"]),
                "other": OrderedSet(["a"]),
            }
        )

        rewrite_deps(graph, {"a": "x", "b": None})

        self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["x", "kept"])
        self.assertEqual(list(graph.additional_buffer_deps["other"]), ["x"])

    def test_rewrite_deps_can_be_held_to_one_table(self):
        """``deadcode_elimination`` leaves ``additional_star_deps`` untouched."""
        graph = _graph(
            buffer_deps={"consumer": OrderedSet(["gone"])},
            star_deps={"consumer": OrderedSet(["gone"])},
        )

        rewrite_deps(graph, {"gone": None}, tables=("additional_buffer_deps",))

        self.assertNotIn("consumer", graph.additional_buffer_deps)
        self.assertEqual(list(graph.additional_star_deps["consumer"]), ["gone"])

    def test_a_name_outside_the_mapping_keeps_an_entry_the_removal_touches(self):
        """The mapping is what the pass reports; every other name is kept."""
        graph = _graph(buffer_deps={"consumer": OrderedSet(["gone", "kept"])})

        rewrite_deps(graph, {"gone": None})

        self.assertEqual(list(graph.additional_buffer_deps["consumer"]), ["kept"])

    def test_a_graph_without_the_tables_is_left_alone(self):
        """A pass's test stub need not build them; there is nothing to retarget.

        ``GraphLowering`` always has both, but ``_drop_constant`` is called
        directly on a bare ``SimpleNamespace`` in
        ``test_provenance_observer.py``.
        """
        graph = SimpleNamespace()

        retarget_buffer_deps(graph, "gone", "source")

        self.assertFalse(hasattr(graph, "additional_buffer_deps"))


class _GraphFixture(unittest.TestCase):
    """A bare ``GraphLowering`` as ``V.graph``, torn down after each test.

    Holds no tests, so a class that inherits it does not re-run another's.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()
        self.addCleanup(self._graph_ctx.__exit__, None, None, None)
        # ``graph_outputs`` is a bare annotation on ``GraphLowering``, filled in
        # by lowering; ``get_output_names`` reads it, so a graph that never
        # lowered needs it set.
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
        """A ``ComputedBuffer(Pointwise)`` over the buffer ``reads``.

        ``stride`` is a per-dimension list, as ``FixedLayout`` takes it.
        """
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


class TestReadCopyElisionRetargets(_GraphFixture):
    """``elide_proven_read_copies`` retargets onto the copy's source."""

    def _elide(self, operations, deps):
        """Elide with the direct-read proof stubbed to succeed.

        The proof itself is not what these tests are about: it is exercised by
        ``test_coarse_tiling.py::TestReadCopyElisionProof`` and by the e2e
        copy-elision tests, which need a device. Here it only has to say yes,
        so the fixture stays plain IR and the pass still reaches its removal
        path.
        """
        V.graph.operations = operations
        V.graph.get_output_names = lambda: []
        V.graph.additional_buffer_deps.update(deps)
        with mock.patch(
            "torch_spyre._inductor.read_copy_elision._prove_matmul_direct_read",
            return_value=(operations[0], "proved"),
        ):
            elide_proven_read_copies(V.graph)

    def _fixture(self, size=8):
        """``source --copy--> consumer``, recorded as an elidable read copy."""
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

    def test_a_dep_on_the_elided_copy_names_the_source_it_now_reads(self):
        copy, consumer = self._fixture()

        self._elide([copy, consumer], {"consumer": OrderedSet(["copy"])})

        self.assertIn("copy", V.graph.removed_buffers, "fixture drifted")
        self.assertEqual(list(V.graph.additional_buffer_deps["consumer"]), ["source"])

    def test_the_elided_copy_s_entry_goes_with_its_op(self):
        copy, consumer = self._fixture()

        self._elide([copy, consumer], {"copy": OrderedSet(["source"])})

        self.assertNotIn("copy", V.graph.additional_buffer_deps)

    def test_a_dep_on_an_orphaned_copy_is_dropped(self):
        """An orphan has no replacement: nothing carries its value on."""
        source = self._input("source")
        copy = self._buffer("copy", source)
        orphan = self._buffer("orphan", source)
        consumer = self._buffer("consumer", copy)
        consumer._read_copy_elision_record = ReadCopyElisionRecord(
            consumer_name="consumer",
            copy_name="copy",
            source_name="source",
            direct_inner_fn=lambda: None,
            orphaned_copy_names=("orphan",),
        )

        self._elide(
            [orphan, copy, consumer],
            {"sibling": OrderedSet(["orphan", "source"])},
        )

        self.assertIn("orphan", V.graph.removed_buffers, "fixture drifted")
        self.assertEqual(list(V.graph.additional_buffer_deps["sibling"]), ["source"])


class TestDedupConstantRetargets(_GraphFixture):
    """``_drop_constant`` moves a dep on the duplicate onto the canonical."""

    def _constant(self):
        return SpyreConstantFallback(
            torch.ops.spyre.constant.default,
            0.0,
            torch.float32,
            torch.device("spyre"),
        )

    def test_a_dep_on_the_duplicate_now_names_the_canonical(self):
        canonical, dup = self._constant(), self._constant()
        V.graph.operations = [canonical, dup]
        V.graph.additional_buffer_deps["consumer"] = OrderedSet([dup.get_name()])

        _drop_constant([canonical, dup], dup, canonical)

        self.assertIn(dup.get_name(), V.graph.removed_buffers, "fixture drifted")
        self.assertEqual(
            list(V.graph.additional_buffer_deps["consumer"]),
            [canonical.get_name()],
        )

    def test_the_duplicate_s_own_entry_goes_with_its_op(self):
        canonical, dup = self._constant(), self._constant()
        V.graph.operations = [canonical, dup]
        V.graph.additional_buffer_deps[dup.get_operation_name()] = OrderedSet(
            [canonical.get_name()]
        )

        _drop_constant([canonical, dup], dup, canonical)

        self.assertNotIn(dup.get_operation_name(), V.graph.additional_buffer_deps)


class TestCopyBackElisionRetargets(_GraphFixture):
    """``_resolve_copy_back_candidates`` retargets onto the producer."""

    def _fixture(self):
        """``producer`` writes ``producer``; ``copy_back`` copies it into ``target``.

        ``copy_back`` is the shape lowering marks: a mutation op over the graph
        input, reading the producer's output. It writes its own buffer, whose
        indexer is the target's, so the name removed with it is its own.
        """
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
        # The write to ``target`` is the copy-back's only observable effect, so
        # ``target`` itself is the one user the resolver deletes it for.
        target.users = [SimpleNamespace(node=copy_back, is_weak=False)]
        return producer, copy_back

    def test_a_dep_on_the_elided_copy_back_names_its_producer(self):
        producer, copy_back = self._fixture()
        V.graph.operations = [producer, copy_back]
        V.graph.additional_buffer_deps["reader"] = OrderedSet(["copy_back"])

        _resolve_copy_back_candidates(V.graph.operations)

        self.assertIn("copy_back", V.graph.removed_buffers, "fixture drifted")
        self.assertEqual(list(V.graph.additional_buffer_deps["reader"]), ["producer"])

    def test_the_copy_back_s_own_entry_goes_with_its_op(self):
        producer, copy_back = self._fixture()
        V.graph.operations = [producer, copy_back]
        V.graph.additional_buffer_deps["copy_back"] = OrderedSet(["src"])

        _resolve_copy_back_candidates(V.graph.operations)

        self.assertNotIn("copy_back", V.graph.additional_buffer_deps)
