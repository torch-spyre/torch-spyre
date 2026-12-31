# Copyright 2025 The Torch-Spyre Authors.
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
"""Unit tests for the ``deadcode_elimination`` IR pass."""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FallbackKernel,
    FixedLayout,
    IndexPutFallback,
    InputBuffer,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    StorageBox,
    TensorBox,
)
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._ordered_set import OrderedSet

from torch_spyre.constants import DEVICE_NAME

from torch_spyre._inductor import deadcode_elimination as dce_module
from torch_spyre._inductor.ir import AllGatherKernel, AllReduceKernel, WaitKernel
from torch_spyre._inductor.wsr import for_each_tile_lowering
from torch_spyre._inductor.deadcode_elimination import deadcode_elimination
from torch_spyre._inductor.loop_node import flat_view, resolve_ordering_deps

_c10d = torch.ops._c10d_functional


class TestDeadMutationElimination(unittest.TestCase):
    """Unit tests for ``deadcode_elimination`` on a mutation whose target is dead.

    A mutation writes into a buffer it does not own, so it cannot be dropped for
    its own output being unread -- unless that buffer is dead too, when the write
    reaches nothing. Exercised against real IR rather than through a compile, so
    the rule stays pinned independently of the pass that creates such a mutation.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()
        self.addCleanup(self._graph_ctx.__exit__, None, None, None)

    @staticmethod
    def _make_buffer(name, reads=None):
        """A ComputedBuffer(Pointwise) reading ``reads`` (an InputBuffer name)."""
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
        # setUp builds a fresh GraphLowering per test, so the stub needs no undo.
        V.graph.operations = list(operations)
        V.graph.get_output_names = lambda: list(output_names)
        deadcode_elimination(V.graph)
        return {op.get_name() for op in V.graph.operations}

    def test_mutation_into_dead_target_is_collected(self):
        """The write cannot be observed, so the op and its reads go."""
        target = self._make_buffer("dead_target")
        producer = self._make_buffer("producer")
        mutation = self._make_buffer("mutation", reads="producer")
        mutation.layout = MutationLayoutSHOULDREMOVE(target)

        survivors = self._run([target, producer, mutation], output_names=[])

        self.assertNotIn("mutation", survivors)
        self.assertNotIn("producer", survivors)

    def test_mutation_into_graph_input_is_kept(self):
        """An ``out=`` destination is observable even though it is no output.

        Regression coverage for test_copy_back_elision, which an outputs-only
        liveness seed silently miscompiled by collecting such a write.
        """
        target = self._make_buffer("arg_target")
        producer = self._make_buffer("producer")
        mutation = self._make_buffer("mutation", reads="producer")
        mutation.layout = MutationLayoutSHOULDREMOVE(target)
        V.graph.graph_inputs["arg_target"] = target

        survivors = self._run([target, producer, mutation], output_names=[])

        self.assertIn("mutation", survivors)
        self.assertIn("producer", survivors)

    def test_mutation_into_live_target_is_kept(self):
        """A write that reaches a graph output keeps the op and its reads."""
        target = self._make_buffer("live_target")
        producer = self._make_buffer("producer")
        mutation = self._make_buffer("mutation", reads="producer")
        mutation.layout = MutationLayoutSHOULDREMOVE(target)

        survivors = self._run(
            [target, producer, mutation], output_names=["live_target"]
        )

        self.assertIn("mutation", survivors)
        self.assertIn("producer", survivors)

    def test_loop_accumulator_write_is_kept(self):
        """A spliced loop body keeps an accumulator write read ahead of it.

        ``R = acc * 2; acc <- R + 1`` with only ``R`` observed. In a while-loop
        body the read at the top sees the write at the bottom on the next trip,
        although it precedes the write in list order. A single reverse pass
        judges the write before learning ``acc`` is live and drops it, so this
        pins the iteration to a fixed point.
        """
        acc = self._make_buffer("acc")
        reader = self._make_buffer("reader", reads="acc")
        mutation = self._make_buffer("mutation", reads="reader")
        mutation.layout = MutationLayoutSHOULDREMOVE(acc)

        survivors = self._run([acc, reader, mutation], output_names=["reader"])

        self.assertIn("mutation", survivors)
        self.assertIn("acc", survivors)

    def test_live_mutation_keeps_its_target(self):
        """A mutation that survives keeps the buffer it writes into."""
        target = self._make_buffer("target")
        producer = self._make_buffer("producer")
        mutation = self._make_buffer("mutation", reads="producer")
        mutation.layout = MutationLayoutSHOULDREMOVE(target)

        survivors = self._run([target, producer, mutation], output_names=["mutation"])

        self.assertIn("mutation", survivors)
        self.assertIn("target", survivors)
        self.assertNotIn("target", V.graph.removed_buffers)

    def test_mutation_into_constant_is_kept(self):
        """A frozen constant is observable even though it is no output."""
        target = self._make_buffer("const_target")
        producer = self._make_buffer("producer")
        mutation = self._make_buffer("mutation", reads="producer")
        mutation.layout = MutationLayoutSHOULDREMOVE(target)
        V.graph.constants["const_target"] = torch.zeros(8)

        survivors = self._run([target, producer, mutation], output_names=[])

        self.assertIn("mutation", survivors)
        self.assertIn("producer", survivors)


class TestMutatingFallbackElimination(unittest.TestCase):
    """A mutating ``ExternKernel`` is judged by the mutation it declares.

    An ``IndexPutFallback`` owns no output buffer and is no ``FallbackKernel``,
    so judging side effects by class alone reads it as pure and drops the write.
    A ``FallbackKernel`` is excluded: the one name it declares does not cover
    all it does, so ``has_side_effects`` stays the decider for it.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(V.set_fake_mode(FakeTensorMode()))
        stack.enter_context(V.set_graph_handler(GraphLowering(gm)))
        stack.enter_context(V.set_current_node(next(iter(gm.graph.nodes))))

    def _index_put(self, target_name):
        """``target[index] = values`` as the lowering's mutating fallback."""
        # Same buffer fixture as the class above.
        make = TestDeadMutationElimination._make_buffer
        target = make(target_name)
        values = make("values")
        index = make("index")
        fallback = IndexPutFallback(
            torch.ops.aten.index_put_.default,
            TensorBox(StorageBox(target)),
            [TensorBox(StorageBox(index))],
            TensorBox(StorageBox(values)),
            False,
        )
        self.assertEqual(
            fallback.get_mutation_names(), [target_name], "fixture drifted"
        )
        return [target, values, index, fallback], fallback.get_name()

    def _run(self, operations, output_names):
        V.graph.operations = list(operations)
        V.graph.get_output_names = lambda: list(output_names)
        deadcode_elimination(V.graph)
        return {op.get_name() for op in V.graph.operations}

    def test_mutating_fallback_into_live_target_is_kept(self):
        """The write reaches a graph output, so the op and its reads stay."""
        ops, name = self._index_put("live_target")

        survivors = self._run(ops, output_names=["live_target"])

        self.assertIn(name, survivors)
        self.assertIn("values", survivors)

    def test_mutating_fallback_into_dead_target_is_collected(self):
        """Nothing reads the destination, so the write is still dropped."""
        ops, name = self._index_put("dead_target")

        survivors = self._run(ops, output_names=[])

        self.assertNotIn(name, survivors)
        self.assertNotIn("values", survivors)

    def test_impure_fallback_into_dead_target_is_kept(self):
        """An impure fallback stays although the buffer it writes is dead.

        ``normal_`` is a Spyre fallback op: it mutates its argument and also
        advances the generator, so the write going unread does not make the
        call dead. Judging it by the one name it declares would drop it and
        shift the RNG stream for every random op after it.
        """
        target = TestDeadMutationElimination._make_buffer("rng_target")
        before = len(V.graph.operations)
        FallbackKernel.create(
            torch.ops.aten.normal_.default, TensorBox(StorageBox(target))
        )
        ops = V.graph.operations[before:]
        self.assertEqual(
            [list(op.get_mutation_names()) for op in ops],
            [["rng_target"]],
            "fixture drifted",
        )
        self.assertTrue(all(op.has_side_effects() for op in ops), "not impure")

        survivors = self._run([target, *ops], output_names=[])

        self.assertLessEqual({op.get_name() for op in ops}, survivors)


class TestDanglingOrderingDepIsPruned(unittest.TestCase):
    """A weak ordering dep on a buffer the pass removes is dropped with it.

    ``control_deps`` lowering currently saves every buffer of its predecessor in
    ``additional_buffer_deps``, redundant/unused ones included (an SDPA's logsumexp and
    philox seeds). Once the pass removes such a buffer, a leftover buffer name in
    the table reaches ``Scheduler.compute_ancestors`` leading to KeyError (#6418).
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        self._graph_ctx = V.set_graph_handler(GraphLowering(gm))
        self._graph_ctx.__enter__()
        self.addCleanup(self._graph_ctx.__exit__, None, None, None)
        make = TestDeadMutationElimination._make_buffer
        self.producer = make("producer")
        self.live = make("live", reads="producer")
        self.dead = make("dead_empty")
        V.graph.graph_inputs["in_producer"] = V.graph.name_to_buffer["in_producer"]
        V.graph.operations = [self.producer, self.dead, self.live]
        V.graph.get_output_names = lambda: ["live"]

    def test_weak_ordering_dep_on_removed_buffer_is_pruned(self):
        """A removed buffer resolves through its reads; live deps stay."""
        V.graph.additional_buffer_deps["live"] = OrderedSet(
            ["dead_empty", "producer", "in_producer"]
        )

        deadcode_elimination(V.graph)
        resolve_ordering_deps(V.graph)

        self.assertIn("dead_empty", V.graph.removed_buffers, "fixture drifted")
        self.assertEqual(
            list(V.graph.additional_buffer_deps["live"]),
            ["in_dead_empty", "producer", "in_producer"],
        )

    def test_weak_ordering_dep_on_readless_removed_buffer_is_dropped(self):
        """A dead op with no reads drops out of the table at resolution."""
        dead_const = ComputedBuffer(
            name="dead_readless",
            layout=FixedLayout(torch.device("cpu"), torch.float32, [8], None),
            data=Pointwise.create(
                device=torch.device("cpu"),
                dtype=torch.float32,
                inner_fn=lambda index: 0.0,
                ranges=[8],
            ).data.data,
        )
        dead_const.operation_name = "dead_readless"
        V.graph.name_to_buffer["dead_readless"] = dead_const
        V.graph.operations.insert(0, dead_const)
        V.graph.additional_buffer_deps["live"] = OrderedSet(
            ["dead_readless", "producer"]
        )

        deadcode_elimination(V.graph)
        resolve_ordering_deps(V.graph)

        self.assertIn("dead_readless", V.graph.removed_buffers, "fixture drifted")
        self.assertEqual(
            list(V.graph.additional_buffer_deps["live"]),
            ["producer"],
        )


class TestUnusedCollectiveIsKept(unittest.TestCase):
    """An unused collective or wait survives, and so does what it reads.

    Every rank takes part in a collective, so dropping one on a rank whose
    result goes unread would leave the other ranks waiting for it. The nodes
    are built with the upstream ``_CollectiveKernel`` factories, as the
    lowerings build them, so they are ``FallbackKernel``s whose
    ``has_side_effects()`` is True; this pins that the pass honours it.
    """

    def setUp(self):
        gm = fx.symbolic_trace(lambda: None)
        stack = ExitStack()
        self.addCleanup(stack.close)
        # The factories run the op's Meta impl under the graph's fake mode.
        stack.enter_context(V.set_fake_mode(FakeTensorMode()))
        stack.enter_context(V.set_graph_handler(GraphLowering(gm)))
        # process_kernel reads the FX node being lowered (newer torch checks
        # its target); a lowering always has one, so provide the graph's own.
        stack.enter_context(V.set_current_node(next(iter(gm.graph.nodes))))

    def _collective_ops(self, build):
        """Run ``build`` and return the operations it registered."""
        before = len(V.graph.operations)
        build()
        return V.graph.operations[before:]

    def test_unused_all_reduce_is_kept(self):
        producer = TestDeadMutationElimination._make_buffer("producer")
        operand = TensorBox(StorageBox(producer))
        ops = self._collective_ops(
            lambda: AllReduceKernel.create_inplace(
                _c10d.all_reduce_.default, operand, "sum", "group0"
            )
        )
        names = {op.get_name() for op in ops}

        V.graph.operations = [producer, *ops]
        V.graph.get_output_names = lambda: []
        deadcode_elimination(V.graph)
        survivors = {op.get_name() for op in V.graph.operations}

        self.assertEqual(survivors, {"producer"} | names)

    def test_unused_all_gather_and_wait_are_kept(self):
        producer = TestDeadMutationElimination._make_buffer("producer")
        operand = TensorBox(StorageBox(producer))

        def build():
            gathered = AllGatherKernel.create_out_of_place(
                _c10d.all_gather_into_tensor.default, operand, 2, "group0"
            )
            WaitKernel.create_wait(
                _c10d.wait_tensor.default, TensorBox.create(gathered)
            )

        ops = self._collective_ops(build)
        self.assertEqual(
            [type(op) for op in ops], [AllGatherKernel, WaitKernel], "fixture drifted"
        )

        V.graph.operations = [producer, *ops]
        V.graph.get_output_names = lambda: []
        deadcode_elimination(V.graph)
        survivors = {op.get_name() for op in V.graph.operations}

        self.assertEqual(survivors, {"producer"} | {op.get_name() for op in ops})


class TestForEachTileCarryIsCollected(unittest.TestCase):
    """A ``for_each_tile`` carry nobody reads is collected.

    ``scan`` requires a carry in map mode and a one-leaf reduction needs a
    second output leaf, so a step counter is supplied that every mode discards.
    Splicing leaves its whole chain behind, and the pass must collect it.

    What the chain lowers to is not the point and will change: whether its ops
    are pure or mutate the carry's own buffer in place decides which liveness
    rule retires them, and only the outcome is asserted here.

    This is characterization, not regression coverage for the dead-mutation
    rule: it passes with that rule reverted too, as the chain then lowers to
    ops the older rule already retires. The unit tests above pin the rule.
    """

    def test_spliced_carry_scaffolding_is_collected(self):
        from for_each_tile_fixtures import K, M, N, split_m_fn
        from utils_inductor import cached_xavier

        tallies = []
        original = dce_module.deadcode_elimination

        def record(graph):
            before = {op.get_operation_name() for op in flat_view(graph.operations)}
            original(graph)
            after = {op.get_operation_name() for op in flat_view(graph.operations)}
            tallies.append((before, after))

        torch._dynamo.reset()
        X = cached_xavier((M, K)).to(DEVICE_NAME)
        Y = cached_xavier((K, N)).to(DEVICE_NAME)
        # Patch the post-splice call site: the pipeline's own earlier call runs
        # before the carry scaffolding exists. The cache is off because a compile
        # served from the FX graph cache never runs the splice, so the recorder
        # would see nothing (the test passed on a cold cache and failed on a warm one).
        with (
            patch.object(for_each_tile_lowering, "deadcode_elimination", record),
            torch._inductor.config.patch(force_disable_caches=True),
        ):
            torch.compile(split_m_fn, backend="inductor", fullgraph=True)(X, Y)

        self.assertTrue(tallies, "post-splice deadcode_elimination never ran")
        before, after = max(tallies, key=lambda t: len(t[0]))
        removed = before - after

        carry = {name for name in before if "while_loop_carry_copy" in name}
        self.assertTrue(carry, "fixture produced no spliced carry copies")
        self.assertTrue(
            carry <= removed, f"carry copies survived: {sorted(carry - removed)}"
        )
        self.assertLess(len(after), len(before))


if __name__ == "__main__":
    unittest.main()
