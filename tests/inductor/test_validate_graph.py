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
"""Tests for the operation-order check run after the pre-scheduling passes
(always after the last one, and after every one with
``config.validate_every_pass``), and for the split_multi_ops ordering bug that
motivated it (PR #5982)."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import fx
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FallbackKernel,
    FixedLayout,
    InputBuffer,
    MultiOutput,
    MultiOutputLayout,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    Reduction,
    StorageBox,
    TensorBox,
)
from torch._inductor.lowering import lowerings
from torch._inductor.virtualized import V

from torch_spyre._inductor import config as ts_config
from torch_spyre._inductor import pass_counters
from torch_spyre._inductor import split_multi_ops as smo
from torch_spyre._inductor.pass_counters import READ_WRITES_EXTRACTIONS
from torch_spyre._inductor.passes import (
    CustomPreSchedulingPasses,
    InvalidGraphError,
    check_final_operation_order,
    check_operation_order,
)

_CPU = torch.device("cpu")


def _layout(stride=(1,)):
    return FixedLayout(_CPU, torch.float32, [8], list(stride) if stride else None)


@pytest.fixture
def graph():
    gm = fx.symbolic_trace(lambda: None)
    gl = GraphLowering(gm)
    with V.set_graph_handler(gl):
        yield gl


def _input(name):
    buf = InputBuffer(name=name, layout=_layout())
    V.graph.graph_inputs[name] = TensorBox(StorageBox(buf))
    V.graph.name_to_buffer[name] = buf
    return buf


def _pointwise(name, *reads, layout=None):
    """A ComputedBuffer named ``name`` that adds the buffers in ``reads``."""
    boxes = [TensorBox(StorageBox(r)) for r in reads]

    def inner_fn(index):
        values = [b.make_loader()(index) for b in boxes]
        out = values[0]
        for v in values[1:]:
            out = V.ops.add(out, v)
        return out

    pw = Pointwise.create(
        device=_CPU, dtype=torch.float32, inner_fn=inner_fn, ranges=[8]
    )
    buf = ComputedBuffer(name=name, layout=layout or _layout(), data=pw.data.data)
    buf.operation_name = f"op_{name}"
    V.graph.name_to_buffer[name] = buf
    V.graph.name_to_op[buf.operation_name] = buf
    return buf


def _fallback_with_output(arg):
    """A FallbackKernel with a MultiOutputLayout and the MultiOutput reading it,
    registered in that order, as FallbackKernel.create does for a tuple result."""
    kernel = FallbackKernel(
        MultiOutputLayout(device=_CPU),
        torch.ops.aten.sort.default,
        [arg],
        [],
        lambda *a: a,
    )
    out = MultiOutput(_layout(), kernel, [(tuple, 0)])
    kernel.outputs = [out]
    return kernel, out


class TestCheckOperationOrder:
    def test_ordered_graph_passes(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        b = _pointwise("b", a, x)
        check_operation_order([a, b], "p")

    def test_consumer_before_producer_raises(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        b = _pointwise("b", a)
        with pytest.raises(
            InvalidGraphError,
            match=r"after pre-scheduling pass p: operation b .* at position 0 "
            r"reads a, which a .* produces later, at position 1",
        ):
            check_operation_order([b, a], "p")

    def test_reduction_body_is_traced(self, graph):
        # get_reads() raises NotImplementedError on a Reduction body; the check
        # must still see its reads.
        x = _input("x")
        a = _pointwise("a", x)
        red = lowerings[torch.ops.aten.sum.default](TensorBox(StorageBox(a)))
        red.realize()
        r = red.data.data
        assert isinstance(r.data, Reduction)
        check_operation_order([a, r], "p")
        with pytest.raises(InvalidGraphError, match="reads a"):
            check_operation_order([r, a], "p")

    def test_multi_output_before_parent_raises(self, graph):
        x = _input("x")
        kernel, out = _fallback_with_output(x)
        check_operation_order([kernel, out], "p")
        with pytest.raises(
            InvalidGraphError,
            match=rf"{out.get_name()} \(MultiOutput\) at position 0 reads "
            rf"{kernel.get_name()}",
        ):
            check_operation_order([out, kernel], "p")

    def test_inputs_and_unknown_names_are_outside_the_check(self, graph):
        # x is a graph input; y is named nowhere in the list (as for a buffer
        # of an enclosing graph). Neither has a producer to be out of order with.
        x = _input("x")
        y = InputBuffer(name="y", layout=_layout())
        V.graph.name_to_buffer["y"] = y
        check_operation_order([_pointwise("a", x, y)], "p")

    def test_mutation_may_read_its_target(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        mut = _pointwise(
            "mut", a, layout=MutationLayoutSHOULDREMOVE(TensorBox(StorageBox(a)))
        )
        check_operation_order([a, mut], "p")
        with pytest.raises(InvalidGraphError, match="reads a"):
            check_operation_order([mut, a], "p")


class TestLowerFxNodeOrder:
    """_lower_fx_node must move every operation a lowering registers, in order.

    A host fallback with a tuple result registers a FallbackKernel and then the
    MultiOutput that reads it. Before the fix only the MultiOutput was moved,
    which left it ahead of its parent and the parent after the consumer.
    """

    def test_fallback_and_multi_output_move_together(self, graph):
        x = _input("x")
        before = _pointwise("before", x)
        consumer = _pointwise("consumer", x)
        graph.operations[:] = [before, consumer]
        registered = []

        def run_node(node):
            kernel, out = _fallback_with_output(x)  # appended by register_*
            registered.extend([kernel, out])
            return TensorBox(StorageBox(out))

        node = graph.graph.create_node("placeholder", "n")
        with patch.object(graph, "run_node", run_node):
            buf = smo._lower_fx_node(node, graph, graph.operations, consumer)

        kernel, out = registered
        assert buf is out
        assert graph.operations == [before, kernel, out, consumer]
        check_operation_order(graph.operations, "split_multi_ops")

    def test_the_new_ops_join_the_body_of_the_op_being_split(self, graph):
        """As the pass runs it: ``graph.operations`` is the flat view, the op being
        split is in a loop body, and what its lowering registers lands in that body,
        right before it, not at the top level."""
        from torch_spyre._inductor.loop_node import LoopNode, OpsView

        x = _input("x")
        before = _pointwise("before", x)
        member = _pointwise("member", x)
        consumer = _pointwise("consumer", x)
        node = LoopNode("loop", [member, consumer], induction=None, trip_count=4)
        real = [before, node]
        graph.operations = OpsView(real)
        registered = []

        def run_node(fx_node):
            kernel, out = _fallback_with_output(x)
            registered.extend([kernel, out])
            return TensorBox(StorageBox(out))

        fx_node = graph.graph.create_node("placeholder", "n")
        with patch.object(graph, "run_node", run_node):
            smo._lower_fx_node(fx_node, graph, graph.operations, consumer)

        kernel, out = registered
        assert node.body == [member, kernel, out, consumer]
        assert real == [before, node]


def _out_of_order_pass(graph):
    a, b = graph.operations
    graph.operations[:] = [b, a]


def _no_op_pass(graph):
    pass


class TestRunsAfterEveryPass:
    def _passes(self, pass_fn=_out_of_order_pass):
        obj = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        obj.passes = [pass_fn]
        return obj

    def _graph_ops(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        graph.operations[:] = [a, _pointwise("b", a)]

    def test_pass_that_breaks_order_is_named(self, graph):
        self._graph_ops(graph)
        with ts_config.patch("validate_every_pass", True):
            with pytest.raises(InvalidGraphError, match="_out_of_order_pass"):
                self._passes()._run_pass_loop(graph)

    def test_off_by_default(self, graph):
        # The final check catches it instead; the pass loop alone does not.
        self._graph_ops(graph)
        with ts_config.patch("validate_every_pass", False):
            self._passes()._run_pass_loop(graph)


class TestValidatorWiringInPassLoop:
    """The invariant validator's integration: called once per pass, cheap
    checks only by default, deep checks per pass only under
    validate_every_pass, not called when disabled (PR #4265 review item 5)."""

    def _passes(self, pass_fn=_no_op_pass):
        obj = CustomPreSchedulingPasses.__new__(CustomPreSchedulingPasses)
        obj.passes = [pass_fn]
        return obj

    def _graph_ops(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        graph.operations[:] = [a, _pointwise("b", a)]

    def test_called_once_per_pass_with_structural_checks(self, graph):
        self._graph_ops(graph)
        validator = MagicMock()
        with patch("torch_spyre._inductor.passes.validate_graph", validator):
            self._passes()._run_pass_loop(graph)
        validator.assert_called_once()
        kwargs = validator.call_args.kwargs
        assert kwargs["pass_name"] == "_no_op_pass"
        assert kwargs["deep"] is False

    def test_not_called_when_validator_disabled(self, graph):
        self._graph_ops(graph)
        validator = MagicMock()
        with ts_config.patch("validate_graph_invariants", False):
            with patch("torch_spyre._inductor.passes.validate_graph", validator):
                self._passes()._run_pass_loop(graph)
        validator.assert_not_called()

    def test_deep_per_pass_only_with_validate_every_pass(self, graph):
        self._graph_ops(graph)
        validator = MagicMock()
        with ts_config.patch("validate_every_pass", True):
            with patch("torch_spyre._inductor.passes.validate_graph", validator):
                self._passes()._run_pass_loop(graph)
        validator.assert_called_once()
        assert validator.call_args.kwargs["deep"] is True


class TestFinalCheck:
    def test_ordered_graph_passes(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        check_final_operation_order([a, _pointwise("b", a)], "Pipeline")

    def test_error_asks_for_the_per_pass_check(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        b = _pointwise("b", a)
        with pytest.raises(
            InvalidGraphError,
            match=r"(?s)after the Pipeline pre-scheduling passes: operation b .* "
            r"reads a.*SPYRE_VALIDATE_EVERY_PASS=1",
        ):
            check_final_operation_order([b, a], "Pipeline")


class TestStaleBufferReferences:
    def test_while_loop_carries_are_checked(self, graph):
        """A nested WhileLoop reads its carries; each stale one is reported
        once, though ``inputs`` repeats it, and the repoint clears it. A stale
        ``inputs`` entry is still reported when the carries are current. The
        loop has no name, and is still reported."""
        from torch._inductor.ir import WhileLoop

        from torch_spyre._inductor.pass_utils import _repoint_direct_references
        from torch_spyre._inductor.passes import stale_buffer_references

        x = _input("x")
        old_a, old_b = _pointwise("a", x), _pointwise("b", x)
        new_a, new_b = _pointwise("a", x), _pointwise("b", x)  # the graph's now
        loop = WhileLoop.__new__(WhileLoop)
        loop.carried_inputs = [TensorBox(StorageBox(old_a))]
        loop.additional_inputs = [old_b]
        # As WhileLoop.__init__ builds it: the carries again.
        loop.inputs = [*loop.carried_inputs, *loop.additional_inputs]
        graph.operations[:] = [new_a, new_b, loop]

        assert stale_buffer_references(graph) == [
            "WhileLoop carried_inputs is an old copy of a",
            "WhileLoop additional_inputs is an old copy of b",
        ]
        _repoint_direct_references(graph.operations, old_a, new_a)
        _repoint_direct_references(graph.operations, old_b, new_b)
        assert stale_buffer_references(graph) == []

        # A pass that updates the carry lists but not ``inputs``.
        loop.inputs = [old_a]
        assert stale_buffer_references(graph) == ["WhileLoop input is an old copy of a"]

    def test_inputs_inside_a_nested_list_are_checked(self, graph):
        """``InputsKernel.inputs`` may hold a list of inputs; a stale buffer in
        it is reported, and the repoint clears it."""
        from torch._inductor.ir import ExternKernel

        from torch_spyre._inductor.pass_utils import _repoint_direct_references
        from torch_spyre._inductor.passes import stale_buffer_references

        x = _input("x")
        old = _pointwise("a", x)
        new = _pointwise("a", x)
        kernel = ExternKernel.__new__(ExternKernel)
        kernel.inputs = [[x, TensorBox(StorageBox(old))]]
        graph.operations[:] = [new, kernel]

        assert stale_buffer_references(graph) == [
            "ExternKernel input is an old copy of a"
        ]
        _repoint_direct_references(graph.operations, old, new)
        assert stale_buffer_references(graph) == []


class TestNotCounted:
    """The check's read-set extractions are not the work the pass counters
    describe, so they must not move test_frontend_work_bounds.py's bounds."""

    def test_check_is_not_counted(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        ops = [a, _pointwise("b", a)]
        with pass_counters.counted_region() as counts:
            check_operation_order(ops, "p")
            check_final_operation_order(ops, "Pipeline")
        assert READ_WRITES_EXTRACTIONS not in counts

    def test_counting_resumes_after_the_check(self, graph):
        x = _input("x")
        a = _pointwise("a", x)
        with pass_counters.counted_region() as counts:
            check_operation_order([a], "p")
            a.get_read_writes()
        assert counts[READ_WRITES_EXTRACTIONS] == 1
