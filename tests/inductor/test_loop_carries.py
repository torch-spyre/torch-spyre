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

"""Unit tests for ``loop_carries.apply_loop_carries`` on hand-built real IR.

Each graph is a carry in the pure form the splice leaves: a storage (the
carry's initial buffer), an update that reads it and writes its own buffer,
and readers of the update in the body and after the loop. The pass must turn
the update into an in-place write of the storage and send every reader to the
storage. No Spyre device is needed.
"""

import unittest
from dataclasses import replace
from unittest.mock import patch

import sympy
import torch
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    NoneAsConstantBuffer,
    Pointwise,
    ReinterpretView,
    Scatter,
    ShapeAsConstantBuffer,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V

from torch_spyre._inductor.deadcode_elimination import deadcode_elimination
from torch_spyre._inductor.loop_carries import (
    apply_loop_carries,
    elide_loop_carry_self_copies,
)
from torch_spyre._inductor.loop_node import LoopCarryRecord
from torch_spyre._inductor.loop_node import LoopNode, OpsView
from torch_spyre._inductor.pass_utils import redirect_computed_buffer_reads


def _layout(size=(8,), stride=None):
    return FixedLayout(torch.device("cpu"), torch.float32, list(size), stride)


class _CarryGraph(unittest.TestCase):
    """A fresh GraphLowering per test, and helpers to build ops on it."""

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self.graph = GraphLowering(gm)
        ctx = V.set_graph_handler(self.graph)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        self.graph.operations = []
        self.graph.graph_outputs = []

    def _input(self, name, size=(8,)):
        buf = InputBuffer(name=name, layout=_layout(size))
        self.graph.name_to_buffer[name] = buf
        self.graph.graph_inputs[name] = TensorBox(StorageBox(buf))
        return buf

    def _op(self, name, reads, size=(8,), stride=None):
        """A Pointwise ComputedBuffer summing the buffers named in ``reads``."""

        def inner_fn(index, _reads=tuple(reads)):
            vals = [V.ops.load(r, index[-1]) for r in _reads]
            out = vals[0]
            for v in vals[1:]:
                out = V.ops.add(out, v)
            return out

        buf = ComputedBuffer(
            name=name,
            layout=_layout(size, stride),
            data=Pointwise(
                device=torch.device("cpu"),
                dtype=torch.float32,
                inner_fn=inner_fn,
                ranges=list(size),
            ),
        )
        buf.operation_name = name
        self.graph.name_to_buffer[name] = buf
        self.graph.name_to_op[name] = buf
        return buf

    def _carry(self, view=None):
        """storage <- x;  [loop: upd = storage + x;  body_reader = upd];
        after = upd.  Returns the ops and the record."""
        self._input("x")
        storage = self._op("storage", ["x"])
        update = self._op("upd", ["storage", "x"])
        body_reader = self._op("body_reader", ["upd"])
        after = self._op("after", ["upd"])
        record = LoopCarryRecord("storage", "upd", None, storage_view=view)
        storage._loop_carry_record = record
        update._loop_carry_record = record
        return storage, update, body_reader, after, record

    @staticmethod
    def _reads(op):
        return {dep.name for dep in op.get_read_writes().reads}

    def _by_name(self, name):
        from torch_spyre._inductor.loop_node import all_ops

        return next(
            op for op in all_ops(self.graph.operations) if op.get_name() == name
        )


class TestApplyLoopCarries(_CarryGraph):
    def test_applies_mutation_and_redirects_body_and_outside_readers(self):
        storage, update, body_reader, after, _ = self._carry()
        self.graph.operations = [storage, update, body_reader, after]
        self.graph.graph_outputs = [TensorBox(StorageBox(update))]

        apply_loop_carries(self.graph)

        self.assertIsInstance(update.layout, MutationLayoutSHOULDREMOVE)
        self.assertIs(update.layout.get_buffer(), storage)
        self.assertIn("storage", self.graph.mutated_buffers)
        for name in ("body_reader", "after"):
            self.assertEqual(self._reads(self._by_name(name)), {"storage"}, name)
        # The update still reads the storage it now writes.
        self.assertEqual(self._reads(self._by_name("upd")), {"storage", "x"})
        # The graph output that was the update's buffer is the storage now.
        self.assertEqual(self.graph.graph_outputs[0].get_name(), "storage")

    def test_second_run_changes_nothing(self):
        storage, update, body_reader, after, _ = self._carry()
        self.graph.operations = [storage, update, body_reader, after]
        apply_loop_carries(self.graph)
        ops = list(self.graph.operations)
        layout = update.layout

        apply_loop_carries(self.graph)

        self.assertEqual([id(o) for o in self.graph.operations], [id(o) for o in ops])
        self.assertIs(update.layout, layout)

    def test_finds_the_update_by_name_after_a_rebuild(self):
        """A pass rebuilt the update under its name: the live object is applied,
        not the one the record was stamped on."""
        storage, update, body_reader, after, _ = self._carry()
        self.graph.operations = [storage, update, body_reader, after]
        rebuilt = redirect_computed_buffer_reads(
            update, {}, self.graph.operations, pass_name="test"
        )
        self.assertIsNot(rebuilt, update)

        apply_loop_carries(self.graph)

        self.assertIsInstance(rebuilt.layout, MutationLayoutSHOULDREMOVE)
        self.assertNotIsInstance(update.layout, MutationLayoutSHOULDREMOVE)
        self.assertEqual(self._reads(self._by_name("body_reader")), {"storage"})

    def test_finds_a_rebuilt_storage_by_name(self):
        storage, update, body_reader, after, _ = self._carry()
        self.graph.operations = [storage, update, body_reader, after]
        rebuilt = redirect_computed_buffer_reads(
            storage, {}, self.graph.operations, pass_name="test"
        )

        apply_loop_carries(self.graph)

        self.assertIs(update.layout.get_buffer(), rebuilt)

    def test_writes_through_the_recorded_view(self):
        """A carry whose init is a view of its storage writes through the view."""
        self._input("x", size=(2, 4))
        storage = self._op("storage", ["x"], size=(2, 4), stride=[4, 1])
        view = ReinterpretView(data=StorageBox(storage), layout=_layout((4, 2), [1, 4]))
        update = self._op("upd", ["storage"], size=(4, 2), stride=[2, 1])
        record = LoopCarryRecord("storage", "upd", None, storage_view=view)
        storage._loop_carry_record = record
        update._loop_carry_record = record
        self.graph.operations = [storage, update]

        apply_loop_carries(self.graph)

        self.assertIs(update.layout.target, view)
        self.assertIs(update.layout.get_buffer(), storage)
        # The store indexes through the view (transposed), not the storage.
        i, j = sympy.symbols("i j")
        self.assertEqual(update.layout.make_indexer()([i, j]), i + 4 * j)

    def test_redirects_a_reader_inside_a_loop_node(self):
        storage, update, body_reader, after, _ = self._carry()
        node = LoopNode(
            "loopnode0", [update, body_reader], induction=None, trip_count=4
        )
        self.graph.operations = [storage, node, after]

        apply_loop_carries(self.graph)

        self.assertIsInstance(update.layout, MutationLayoutSHOULDREMOVE)
        self.assertIs(node.body[0], update)
        self.assertEqual(self._reads(node.body[1]), {"storage"})
        self.assertEqual(self._reads(self.graph.operations[2]), {"storage"})

    def test_ignores_a_scatter_style_mutation_without_a_record(self):
        """A scatter carry stays a mutation from the splice and has no record."""
        self._input("x")
        dst = self._op("dst", ["x"])
        scatter = self._op("scatter", ["x"])
        scatter.layout = MutationLayoutSHOULDREMOVE(dst)
        reader = self._op("reader", ["scatter"])
        self.graph.operations = [dst, scatter, reader]
        layout = scatter.layout

        apply_loop_carries(self.graph)

        self.assertIs(scatter.layout, layout)
        self.assertIs(self.graph.operations[2], reader)
        self.assertEqual(self._reads(reader), {"scatter"})

    def test_leaves_a_loop_without_records_untouched(self):
        self._input("x")
        a = self._op("a", ["x"])
        b = self._op("b", ["a"])
        node = LoopNode("loopnode0", [a, b], induction=None, trip_count=4)
        self.graph.operations = [node]

        apply_loop_carries(self.graph)

        self.assertEqual(node.body, [a, b])
        self.assertNotIsInstance(a.layout, MutationLayoutSHOULDREMOVE)
        self.assertEqual(self._reads(b), {"a"})

    def test_a_dead_carry_is_skipped(self):
        """Dead-code elimination removed both ends: nothing to apply."""
        storage, update, *_ = self._carry()
        self._input("y")
        other = self._op("other", ["y"])
        self.graph.operations = [other]

        apply_loop_carries(self.graph)  # must not raise

        self.assertNotIsInstance(update.layout, MutationLayoutSHOULDREMOVE)

    def test_missing_storage_of_a_live_update_raises(self):
        storage, update, body_reader, after, _ = self._carry()
        self.graph.operations = [update, body_reader, after]
        with self.assertRaisesRegex(RuntimeError, "storage 'storage' is not"):
            apply_loop_carries(self.graph)

    def test_missing_update_of_a_live_storage_raises(self):
        storage, update, body_reader, after, _ = self._carry()
        self.graph.operations = [storage, body_reader, after]
        with self.assertRaisesRegex(RuntimeError, "update 'upd' is gone"):
            apply_loop_carries(self.graph)


class TestPureWindow(_CarryGraph):
    """Between the splice and ``apply_loop_carries`` the update is pure, and
    its record is what says it is live."""

    def test_dce_keeps_a_carry_nobody_reads(self):
        """The carry's result is read by no one after the loop, but the update
        feeds the next trip through its storage, and a live op (``out``)
        reads that storage."""
        self._input("x")
        storage = self._op("storage", ["x"])
        out = self._op("out", ["storage"])  # an in-body reader of the old value
        update = self._op("upd", ["storage", "x"])
        record = LoopCarryRecord("storage", "upd")
        storage._loop_carry_record = record
        update._loop_carry_record = record
        self.graph.operations = [storage, out, update]
        self.graph.get_output_names = lambda: ["out"]

        deadcode_elimination(self.graph)

        self.assertEqual(
            [op.get_name() for op in self.graph.operations], ["storage", "out", "upd"]
        )
        self.assertNotIsInstance(update.layout, MutationLayoutSHOULDREMOVE)
        self.assertNotIn("upd", self.graph.removed_buffers)

    def test_dce_collects_a_carry_whose_storage_is_dead(self):
        """Nobody reads the storage either: the whole carry is dead, as an
        in-place write into a dead target is."""
        self._input("x")
        storage, update, *_ = self._carry()
        self._input("y")
        other = self._op("other", ["y"])
        self.graph.operations = [storage, update, other]
        self.graph.get_output_names = lambda: ["other"]

        deadcode_elimination(self.graph)

        self.assertEqual([op.get_name() for op in self.graph.operations], ["other"])
        apply_loop_carries(self.graph)  # nothing left to apply; must not raise

    def test_loop_node_reports_the_pending_carry_as_its_mutation(self):
        storage, update, body_reader, after, _ = self._carry()
        node = LoopNode(
            "loopnode0", [update, body_reader], induction=None, trip_count=4
        )
        self.assertEqual(node.mutation_targets(), ["storage"])
        self.assertTrue(node.has_side_effects())
        writes = {dep.name for dep in node.get_read_writes().writes}
        self.assertIn("storage", writes)
        self.assertIn("upd", writes)


class TestElideBoundCarrySelfCopy(_CarryGraph):
    """Real-IR proof checks, including nested metadata and rejected aliases."""

    def make(
        self, *, aliased=False, shifted=False, multiple=False, different_loop=False
    ):
        self._input("x")
        self._input("values")
        storage = self._op("storage", ["x"])
        other = self._op("other", ["x"])
        clone = self._op("clone", ["other" if aliased else "storage"])
        if shifted:
            clone.data = replace(
                clone.data, inner_fn=lambda index: V.ops.load("storage", index[0] + 1)
            )
        record = LoopCarryRecord("storage", "clone", None)
        storage._loop_carry_record = record
        clone._loop_carry_record = record
        clone.layout = MutationLayoutSHOULDREMOVE(storage)

        def scatter(name):
            op = ComputedBuffer(
                name=name,
                layout=MutationLayoutSHOULDREMOVE(storage),
                data=Scatter(
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                    inner_fn=lambda index: V.ops.load("values", index[0]),
                    ranges=[8],
                    output_indexer=lambda index: [index[0]],
                ),
            )
            op.operation_name = name
            self.graph.name_to_buffer[name] = op
            self.graph.name_to_op[name] = op
            return op

        update = scatter("update")
        body = [clone, update]
        if multiple:
            body.append(scatter("update2"))
        if different_loop:
            node = LoopNode(
                "outer",
                [
                    LoopNode(
                        "a", [clone], induction=None, trip_count=4, carries=[record]
                    ),
                    LoopNode("b", [update], induction=None, trip_count=4),
                ],
                induction=None,
                trip_count=2,
            )
        else:
            node = LoopNode(
                "outer",
                [
                    LoopNode(
                        "inner", body, induction=None, trip_count=4, carries=[record]
                    )
                ],
                induction=None,
                trip_count=2,
            )
        self.graph.operations = [storage, other, node]
        self.graph.graph_outputs = []
        return storage, clone, update, node

    def test_removes_self_copy_and_repairs_nested_carry_record(self):
        storage, clone, update, node = self.make()
        elide_loop_carry_self_copies(self.graph)
        self.assertEqual([o.get_name() for o in node.body[0].body], ["update"])
        self.assertEqual(node.body[0].carries[0].update_name, "update")
        self.assertEqual(storage._loop_carry_record.update_name, "update")
        self.assertIs(update._loop_carry_record, storage._loop_carry_record)
        self.assertIn("clone", self.graph.removed_buffers)
        elide_loop_carry_self_copies(self.graph)
        self.assertIn("clone", self.graph.removed_buffers)

    def test_keeps_copy_from_different_storage(self):
        _, clone, _, node = self.make(aliased=True)
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_with_different_address_mapping(self):
        _, clone, _, node = self.make(shifted=True)
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_when_update_is_ambiguous(self):
        _, clone, _, node = self.make(multiple=True)
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_for_a_different_loop(self):
        _, clone, _, node = self.make(different_loop=True)
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_with_a_live_alias_reader(self):
        _, clone, _, node = self.make()
        reader = self._op("reader", ["clone"])
        node.body[0].body.insert(1, reader)
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_when_alias_reader_is_unknown(self):
        _, clone, update, node = self.make()
        with patch.object(
            update, "get_read_writes", side_effect=RuntimeError("unknown")
        ):
            elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_binding_then_elision_redirects_readers_and_graph_output(self):
        storage, clone, update, node = self.make()
        clone.layout = _layout()
        reader = self._op("reader", ["clone"])
        node.body[0].body.insert(1, reader)
        self.graph.graph_outputs = [TensorBox(StorageBox(clone))]
        apply_loop_carries(self.graph)
        elide_loop_carry_self_copies(self.graph)
        self.assertEqual(
            [o.get_name() for o in node.body[0].body], ["reader", "update"]
        )
        self.assertEqual(self._reads(self._by_name("reader")), {"storage"})
        self.assertEqual(self.graph.graph_outputs[0].get_name(), "storage")
        self.assertEqual(storage._loop_carry_record.update_name, "update")
        self.assertIs(update.layout.get_buffer(), storage)
        # A second binding pass must find the surviving declared update.
        apply_loop_carries(self.graph)

    def test_repairs_shared_outer_and_inner_records_through_flat_view(self):
        storage, _, update, node = self.make()
        node.carries = node.body[0].carries
        self.graph.operations = OpsView(self.graph.operations)
        elide_loop_carry_self_copies(self.graph)
        record = storage._loop_carry_record
        self.assertIs(node.carries[0], record)
        self.assertIs(node.body[0].carries[0], record)
        self.assertIs(update._loop_carry_record, record)
        self.assertEqual(record.update_name, "update")

    def test_constant_none_and_shape_outputs_do_not_block_elision(self):
        _, clone, _, node = self.make()
        self.graph.graph_outputs = [
            NoneAsConstantBuffer(),
            ShapeAsConstantBuffer(expr=sympy.Integer(8)),
        ]
        elide_loop_carry_self_copies(self.graph)
        self.assertNotIn(clone, node.body[0].body)
        self.assertIn("clone", self.graph.removed_buffers)

    def test_keeps_copy_with_live_graph_output_alias(self):
        _, clone, _, node = self.make()
        self.graph.graph_outputs = [TensorBox(StorageBox(clone))]
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_when_mutation_precedes_identity(self):
        _, clone, update, node = self.make()
        node.body[0].body = [update, clone]
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_with_another_pointwise_mutation(self):
        storage, clone, _, node = self.make()
        other = self._op("another_write", ["storage"])
        other.layout = MutationLayoutSHOULDREMOVE(storage)
        node.body[0].body.append(other)
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_with_partial_range(self):
        _, clone, _, node = self.make()
        clone.data = replace(clone.data, ranges=[7])
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_with_different_dtype(self):
        _, clone, _, node = self.make()
        clone.data = replace(clone.data, dtype=torch.float16)
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_nonidentity_update(self):
        _, clone, _, node = self.make()
        clone.data = self._op("sum", ["storage", "values"]).data
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)

    def test_keeps_copy_with_conflicting_scatter_record(self):
        _, clone, update, node = self.make()
        update._loop_carry_record = LoopCarryRecord("storage", "update")
        elide_loop_carry_self_copies(self.graph)
        self.assertIn(clone, node.body[0].body)


if __name__ == "__main__":
    unittest.main()
