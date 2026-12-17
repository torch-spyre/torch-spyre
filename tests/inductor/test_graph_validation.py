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

"""Unit tests for torch_spyre._inductor.graph_validation.

Tests exercise the validate_graph() public entry point. No Spyre
hardware is required — all tests build lightweight GraphLowering
instances with known buffer/operation configurations.
"""

import unittest
from unittest.mock import MagicMock

import torch
from sympy import Integer
from torch import fx
from torch._inductor.dependencies import MemoryDep, StarDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, FlexibleLayout, Pointwise
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre._inductor import pass_counters
from torch_spyre._inductor.errors import InvalidGraphError
from torch_spyre._inductor.graph_validation import (
    GraphValidationError,
    validate_graph,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_HOST_SIZE = (64, 64)


def _enter_fresh_graph(test: unittest.TestCase) -> GraphLowering:
    """Push a bare GraphLowering as V.graph and register cleanup."""
    ctx = V.set_graph_handler(GraphLowering(fx.symbolic_trace(lambda: None)))
    ctx.__enter__()
    test.addCleanup(ctx.__exit__, None, None, None)
    V.graph.graph_outputs = []
    return V.graph


def _make_buffer(name: str, host_size: tuple[int, ...] = _HOST_SIZE) -> ComputedBuffer:
    """Create a minimal ComputedBuffer with the given name."""
    layout = FlexibleLayout(
        torch.device("cpu"),
        torch.float16,
        [Integer(s) for s in host_size],
        list(range(len(host_size) - 1, -1, -1)),
    )
    data = Pointwise(
        device=torch.device("cpu"),
        dtype=torch.float16,
        inner_fn=lambda index: Integer(1),
        ranges=[Integer(s) for s in host_size],
    )
    buf = ComputedBuffer(name=name, layout=layout, data=data)
    return buf


def _register_buffer(graph: GraphLowering, buf: ComputedBuffer) -> str:
    """Register a buffer on the graph in the standard way."""
    name = graph.register_buffer(buf, set_name=True)
    return name


def _register_and_add_operation(
    graph: GraphLowering,
    buf: ComputedBuffer,
) -> str:
    """Register a buffer AND add it as an operation."""
    name = _register_buffer(graph, buf)
    graph.register_operation(buf)
    return name


def _make_read_writes(reads: list[str], writes: list[str]):
    """Create a mock ReadWrites with the given buffer names as reads/writes."""
    mock_rw = MagicMock()
    mock_rw.reads = OrderedSet()
    for r in reads:
        dep = MagicMock(spec=MemoryDep)
        dep.name = r
        mock_rw.reads.add(dep)
    mock_rw.writes = OrderedSet()
    for w in writes:
        dep = MagicMock(spec=MemoryDep)
        dep.name = w
        mock_rw.writes.add(dep)
    return mock_rw


# ---------------------------------------------------------------------------
# Tests: Happy Path
# ---------------------------------------------------------------------------


class TestGraphValidationHappyPath(unittest.TestCase):
    """A well-formed graph should pass all checks without error."""

    def test_empty_graph_is_valid(self):
        graph = _enter_fresh_graph(self)
        validate_graph(graph)

    def test_single_buffer_single_op(self):
        graph = _enter_fresh_graph(self)
        buf = _make_buffer("placeholder")
        _register_and_add_operation(graph, buf)
        validate_graph(graph)

    def test_multiple_buffers_and_ops(self):
        graph = _enter_fresh_graph(self)
        for _ in range(5):
            buf = _make_buffer("placeholder")
            _register_and_add_operation(graph, buf)
        validate_graph(graph)

    def test_removed_buffer_in_removed_set(self):
        """A buffer in removed_buffers should not cause a validation error
        as long as it is still in the buffers list."""
        graph = _enter_fresh_graph(self)
        buf = _make_buffer("placeholder")
        name = _register_and_add_operation(graph, buf)
        graph.removed_buffers.add(name)
        graph.name_to_buffer.pop(name, None)
        graph.operations.remove(buf)
        validate_graph(graph)

    def test_graph_with_output(self):
        graph = _enter_fresh_graph(self)
        buf = _make_buffer("placeholder")
        _register_and_add_operation(graph, buf)
        graph.graph_outputs = [buf]
        validate_graph(graph)

    def test_pass_name_in_error_messages(self):
        """Multiple violations appear in one exception with pass_name."""
        graph = _enter_fresh_graph(self)
        # Violation 1: duplicate buffer names (INV-1)
        buf1 = _make_buffer("placeholder")
        _register_buffer(graph, buf1)
        dup_buf = _make_buffer("placeholder")
        dup_buf.name = buf1.get_name()
        graph.buffers.append(dup_buf)
        # Violation 2: output referencing undefined buffer (INV-6)
        mock_output = MagicMock()
        mock_output.get_name.return_value = "nonexistent_output"
        graph.graph_outputs = [mock_output]

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(graph, pass_name="test_pass")
        err = ctx.exception
        self.assertIn("test_pass", str(err))
        self.assertGreaterEqual(len(err.violations), 2)
        self.assertIn("INV-1", str(err))
        self.assertIn("INV-6", str(err))

    def test_validate_graph_skips_non_graphlowering(self):
        """Non-GraphLowering objects should be silently skipped."""
        mock_graph = MagicMock()
        mock_graph.operations = []
        validate_graph(mock_graph)


# ---------------------------------------------------------------------------
# Tests: Buffer Name Uniqueness (INV-1)
# ---------------------------------------------------------------------------


class TestBufferNameUniqueness(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_duplicate_buffer_names_detected(self):
        """Two buffers with the same name should be caught."""
        buf1 = _make_buffer("placeholder")
        _register_buffer(self.graph, buf1)
        buf2 = _make_buffer("placeholder")
        buf2.name = buf1.get_name()
        self.graph.buffers.append(buf2)

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("unique", str(ctx.exception).lower())

    def test_unique_names_pass(self):
        for _ in range(3):
            buf = _make_buffer("placeholder")
            _register_buffer(self.graph, buf)
        validate_graph(self.graph)


# ---------------------------------------------------------------------------
# Tests: Buffer List Immutability (INV-2)
# ---------------------------------------------------------------------------


class TestBufferListImmutability(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_buffer_removal_detected(self):
        """Removing a buffer from graph.buffers should be caught by INV-2."""
        buf = _make_buffer("placeholder")
        _register_buffer(self.graph, buf)
        prev_count = len(self.graph.buffers)
        self.graph.buffers.pop()
        self.graph.name_to_buffer.pop(buf.get_name(), None)

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph, prev_buffer_count=prev_count)
        self.assertIn("INV-2", str(ctx.exception))

    def test_buffer_append_is_valid(self):
        """Adding buffers should not trigger INV-2."""
        buf1 = _make_buffer("placeholder")
        _register_buffer(self.graph, buf1)
        prev_count = len(self.graph.buffers)
        buf2 = _make_buffer("placeholder")
        _register_buffer(self.graph, buf2)
        validate_graph(self.graph, prev_buffer_count=prev_count)

    def test_no_prev_count_skips_inv2(self):
        """Without prev_buffer_count, INV-2 is not checked."""
        buf = _make_buffer("placeholder")
        _register_buffer(self.graph, buf)
        self.graph.buffers.pop()
        self.graph.name_to_buffer.pop(buf.get_name(), None)
        validate_graph(self.graph)


# ---------------------------------------------------------------------------
# Tests: name_to_buffer Consistency (INV-3)
# ---------------------------------------------------------------------------


class TestNameToBufferConsistency(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_missing_name_to_buffer_entry(self):
        """A live buffer not in name_to_buffer should be caught."""
        buf = _make_buffer("placeholder")
        _register_buffer(self.graph, buf)
        name = buf.get_name()
        self.graph.name_to_buffer.pop(name)

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("name_to_buffer", str(ctx.exception))

    def test_stale_name_to_buffer_for_removed_buffer(self):
        """A removed buffer still in name_to_buffer is logged, not an error.

        Tolerated on purpose: the removed-buffers convention (deadcode
        elimination, dedup_constants, propagate_layouts, hbm_pool_planning,
        for_each_tile_lowering) marks a buffer dead by naming it in
        removed_buffers while leaving its name_to_buffer entry in place, so
        such an entry is the graph's normal state. See the graph_validation
        module docstring.
        """
        buf = _make_buffer("placeholder")
        name = _register_buffer(self.graph, buf)
        self.graph.removed_buffers.add(name)
        validate_graph(self.graph)

    def test_name_to_buffer_references_wrong_buffer(self):
        """name_to_buffer entry whose buffer name doesn't match the key."""
        buf1 = _make_buffer("placeholder")
        name1 = _register_buffer(self.graph, buf1)
        buf2 = _make_buffer("placeholder")
        _register_buffer(self.graph, buf2)
        self.graph.name_to_buffer[name1] = buf2

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("does not match", str(ctx.exception))

    def test_replacement_buffer_does_not_trigger_inv3(self):
        """replace_computed_buffer_body pattern: new object with same name.

        After replace_computed_buffer_body(), name_to_buffer holds a
        replacement ComputedBuffer while graph.buffers retains the
        original. As long as the replacement's get_name() matches the
        dict key, INV-3 must not fire.
        """
        buf1 = _make_buffer("placeholder")
        name = _register_buffer(self.graph, buf1)
        buf2 = _make_buffer("placeholder")
        buf2.name = name
        self.graph.name_to_buffer[name] = buf2
        validate_graph(self.graph)


# ---------------------------------------------------------------------------
# Tests: name_to_op Consistency (INV-4)
# ---------------------------------------------------------------------------


class TestNameToOpConsistency(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_missing_name_to_op_entry(self):
        """A live operation not in name_to_op should be caught."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        op_name = buf.get_operation_name()
        self.graph.name_to_op.pop(op_name)

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("name_to_op", str(ctx.exception))

    def test_operation_with_none_operation_name(self):
        """An operation with operation_name=None should be caught."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        buf.operation_name = None

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("operation_name", str(ctx.exception))

    def test_name_to_op_identity_mismatch(self):
        """name_to_op pointing to wrong object should be caught."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        op_name = buf.get_operation_name()
        wrong_op = _make_buffer("placeholder")
        self.graph.name_to_op[op_name] = wrong_op

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("INV-4", str(ctx.exception))
        self.assertIn("wrong object", str(ctx.exception))


# ---------------------------------------------------------------------------
# Tests: Operation Name Uniqueness (INV-10)
# ---------------------------------------------------------------------------


class TestOperationNameUniqueness(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_duplicate_operation_names_detected(self):
        """Two operations with the same operation_name should be caught."""
        buf1 = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf1)
        op_name = buf1.get_operation_name()

        buf2 = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf2)
        buf2.operation_name = op_name
        self.graph.name_to_op[op_name] = buf2

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("INV-10", str(ctx.exception))
        self.assertIn("unique", str(ctx.exception).lower())

    def test_unique_operation_names_pass(self):
        """Operations with distinct names should not trigger INV-10."""
        for _ in range(3):
            buf = _make_buffer("placeholder")
            _register_and_add_operation(self.graph, buf)
        validate_graph(self.graph)

    def test_duplicate_op_name_after_manual_assignment(self):
        """A manually assigned duplicate name should be caught.

        Simulates the while_loop_bridge pattern where operation_name is
        set directly without going through register_operation.
        """
        buf1 = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf1)
        op_name = buf1.get_operation_name()

        buf2 = _make_buffer("placeholder")
        buf2.name = "manual_buf"
        buf2.operation_name = op_name
        self.graph.operations.append(buf2)
        self.graph.name_to_op[op_name] = buf2

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("INV-10", str(ctx.exception))


# ---------------------------------------------------------------------------
# Tests: Reads from Defined Buffers (INV-5)
# ---------------------------------------------------------------------------


class TestReadsFromDefinedBuffers(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_read_from_undefined_buffer(self):
        """An operation reading a buffer not in name_to_buffer or
        graph_inputs should be caught."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        mock_rw = _make_read_writes(reads=["nonexistent_buf"], writes=[buf.get_name()])
        buf.get_read_writes = lambda: mock_rw

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("undefined", str(ctx.exception).lower())

    def test_read_from_graph_input_is_valid(self):
        """Reading from a graph input should not raise."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        self.graph.graph_inputs["input_buf"] = MagicMock()
        mock_rw = _make_read_writes(reads=["input_buf"], writes=[buf.get_name()])
        buf.get_read_writes = lambda: mock_rw
        validate_graph(self.graph)

    def test_read_from_constant_is_valid(self):
        """Reading from a name in graph.constants should not raise."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        self.graph.constants["const_buf"] = MagicMock()
        mock_rw = _make_read_writes(reads=["const_buf"], writes=[buf.get_name()])
        buf.get_read_writes = lambda: mock_rw
        validate_graph(self.graph)

    def test_star_dep_is_ignored(self):
        """StarDep reads (ordering dependencies) should not be validated
        as buffer reads."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        mock_rw = MagicMock()
        star = MagicMock(spec=StarDep)
        star.name = "nonexistent"
        mock_rw.reads = OrderedSet([star])
        mock_rw.writes = OrderedSet()
        buf.get_read_writes = lambda: mock_rw
        validate_graph(self.graph)


# ---------------------------------------------------------------------------
# Tests: Graph Outputs Valid (INV-6)
# ---------------------------------------------------------------------------


class TestGraphOutputsValid(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_output_referencing_undefined_buffer(self):
        """A graph output whose name is not in name_to_buffer or
        graph_inputs should be caught."""
        mock_output = MagicMock()
        mock_output.get_name.return_value = "nonexistent_output"
        self.graph.graph_outputs = [mock_output]

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("output", str(ctx.exception).lower())

    def test_valid_output(self):
        """An output that references a registered buffer should pass."""
        buf = _make_buffer("placeholder")
        _register_buffer(self.graph, buf)
        self.graph.graph_outputs = [buf]
        validate_graph(self.graph)


# ---------------------------------------------------------------------------
# Tests: name_to_users Consistency (INV-7)
# ---------------------------------------------------------------------------


class TestNameToUsersConsistency(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_name_to_users_orphan_detected(self):
        """name_to_users entry for an undefined name should be caught."""
        self.graph.name_to_users["nonexistent_buf"] = OrderedSet()

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("INV-7", str(ctx.exception))
        self.assertIn("name_to_users", str(ctx.exception))

    def test_name_to_users_with_valid_entries(self):
        """name_to_users entries for defined buffers should pass."""
        buf = _make_buffer("placeholder")
        name = _register_buffer(self.graph, buf)
        self.graph.name_to_users[name] = OrderedSet()
        validate_graph(self.graph)

    def test_name_to_users_with_removed_buffer(self):
        """name_to_users entries for removed buffers should pass."""
        buf = _make_buffer("placeholder")
        name = _register_buffer(self.graph, buf)
        self.graph.removed_buffers.add(name)
        self.graph.name_to_buffer.pop(name, None)
        self.graph.name_to_users[name] = OrderedSet()
        validate_graph(self.graph)


# ---------------------------------------------------------------------------
# Tests: No Reads from Removed Buffers (INV-8)
# ---------------------------------------------------------------------------


class TestNoReadsFromRemovedBuffers(unittest.TestCase):
    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_read_from_removed_buffer(self):
        """An operation reading from a buffer in removed_buffers should be
        caught."""
        producer = _make_buffer("placeholder")
        prod_name = _register_and_add_operation(self.graph, producer)
        consumer = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, consumer)

        self.graph.removed_buffers.add(prod_name)
        self.graph.name_to_buffer.pop(prod_name, None)
        self.graph.operations.remove(producer)

        mock_rw = _make_read_writes(reads=[prod_name], writes=[consumer.get_name()])
        consumer.get_read_writes = lambda: mock_rw

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        err_msg = str(ctx.exception).lower()
        self.assertTrue(
            "removed" in err_msg or "undefined" in err_msg,
            f"Expected 'removed' or 'undefined' in error: {ctx.exception}",
        )


# ---------------------------------------------------------------------------
# Tests: deep parameter (read-set checks skipped unless asked for)
# ---------------------------------------------------------------------------


class TestDeepParameter(unittest.TestCase):
    """deep=False skips the read-set checks (INV-5/8); deep=True runs them.

    The pass loop calls with deep=False by default and deep=True only under
    SPYRE_VALIDATE_EVERY_PASS, mirroring check_operation_order's gating.
    """

    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_deep_false_skips_undefined_read(self):
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        mock_rw = _make_read_writes(reads=["nonexistent_buf"], writes=[buf.get_name()])
        buf.get_read_writes = lambda: mock_rw

        validate_graph(self.graph, deep=False)
        with self.assertRaises(GraphValidationError):
            validate_graph(self.graph, deep=True)

    def test_deep_false_skips_removed_read(self):
        producer = _make_buffer("placeholder")
        prod_name = _register_and_add_operation(self.graph, producer)
        consumer = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, consumer)
        self.graph.removed_buffers.add(prod_name)
        self.graph.name_to_buffer.pop(prod_name, None)
        self.graph.operations.remove(producer)
        mock_rw = _make_read_writes(reads=[prod_name], writes=[consumer.get_name()])
        consumer.get_read_writes = lambda: mock_rw

        validate_graph(self.graph, deep=False)
        with self.assertRaises(GraphValidationError):
            validate_graph(self.graph, deep=True)

    def test_deep_false_still_runs_structural_checks(self):
        """Skipping the read-set checks must not skip the structural ones."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        op_name = buf.get_operation_name()
        self.graph.name_to_op.pop(op_name)

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph, deep=False)
        self.assertIn("INV-4", str(ctx.exception))


# ---------------------------------------------------------------------------
# Tests: skipped read/write extractions are counted and warned
# ---------------------------------------------------------------------------


class TestSkippedReadWritesReported(unittest.TestCase):
    """A get_read_writes failure must not silently hide an op from INV-5/8.

    The skip is counted (counter visible in timing records) and logged once
    at warning level, per review item 4 on PR #4265.
    """

    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    def test_skip_counted_and_warned(self):
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)

        def _raise():
            raise RuntimeError("synthetic extraction failure")

        buf.get_read_writes = _raise

        with pass_counters.counted_region() as counts:
            with self.assertLogs(
                "torch_spyre._inductor.graph_validation", level="WARNING"
            ) as logs:
                validate_graph(self.graph)
        self.assertEqual(counts.get(pass_counters.VALIDATION_READ_WRITES_SKIPPED), 1)
        self.assertIn("synthetic extraction failure", "\n".join(logs.output))
        # The op itself is not a violation: the checker's failure is not the
        # graph's.
        self.assertEqual(counts.get(pass_counters.READ_WRITES_EXTRACTIONS), None)


# ---------------------------------------------------------------------------
# Tests: GraphValidationError attributes
# ---------------------------------------------------------------------------


class TestGraphValidationErrorAttributes(unittest.TestCase):
    def test_invariant_and_pass_name_stored(self):
        err = GraphValidationError("INV-1", "detail", pass_name="my_pass")
        self.assertEqual(err.invariant, "INV-1")
        self.assertEqual(err.pass_name, "my_pass")
        self.assertIn("my_pass", str(err))
        self.assertIn("INV-1", str(err))

    def test_empty_pass_name(self):
        err = GraphValidationError("INV-1", "detail")
        self.assertNotIn("[after", str(err))

    def test_detail_attribute_stored(self):
        err = GraphValidationError("INV-1", "some detail text")
        self.assertEqual(err.detail, "some detail text")

    def test_violations_default_empty(self):
        err = GraphValidationError("INV-1", "detail")
        self.assertEqual(err.violations, [])

    def test_violations_attribute_stored(self):
        v1 = GraphValidationError("INV-1", "first")
        v2 = GraphValidationError("INV-3", "second")
        err = GraphValidationError(
            "multiple violations", "2 found", violations=[v1, v2]
        )
        self.assertEqual(len(err.violations), 2)
        self.assertIs(err.violations[0], v1)
        self.assertIs(err.violations[1], v2)

    def test_is_invalid_graph_error(self):
        """Catching InvalidGraphError (what the operation-order checks in
        passes.py raise) catches the validator's error too: one type for
        every graph-validation failure."""
        err = GraphValidationError("INV-1", "detail")
        self.assertIsInstance(err, InvalidGraphError)
        with self.assertRaises(InvalidGraphError):
            raise err

    def test_hint_appended_to_error(self):
        """hint lands in the raised message, for call sites whose errors name
        no pass (the pipeline's final check)."""
        graph = _enter_fresh_graph(self)
        mock_output = MagicMock()
        mock_output.get_name.return_value = "nonexistent_output"
        graph.graph_outputs = [mock_output]

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(graph, hint="rerun with SPYRE_VALIDATE_EVERY_PASS=1")
        self.assertIn("rerun with SPYRE_VALIDATE_EVERY_PASS=1", str(ctx.exception))


# ---------------------------------------------------------------------------
# Tests: LoopNode transparency
# ---------------------------------------------------------------------------


class TestLoopNodeTransparency(unittest.TestCase):
    """Validator must descend into LoopNode wrappers and check leaf ops."""

    def setUp(self):
        self.graph = _enter_fresh_graph(self)

    @staticmethod
    def _make_loop_node(body):
        from sympy import Symbol

        from torch_spyre._inductor.loop_node import LoopNode

        return LoopNode(
            "loopnode0",
            body,
            induction=Symbol("i"),
            trip_count=4,
        )

    def test_loop_node_is_transparent_to_inv4(self):
        """A LoopNode wrapping properly registered leaf ops must not trigger
        INV-4."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        self.graph.operations.remove(buf)

        node = self._make_loop_node([buf])
        self.graph.operations.append(node)

        validate_graph(self.graph)

    def test_loop_node_leaf_violation_still_caught(self):
        """INV-4 must still catch a leaf op inside a LoopNode whose
        name_to_op entry is missing."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        self.graph.operations.remove(buf)

        node = self._make_loop_node([buf])
        self.graph.operations.append(node)

        del self.graph.name_to_op[buf.get_operation_name()]

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("INV-4", str(ctx.exception))

    def test_loop_node_transparent_to_inv10(self):
        """INV-10 (duplicate operation names) must detect duplicates inside
        a LoopNode."""
        buf1 = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf1)
        op_name = buf1.get_operation_name()

        buf2 = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf2)
        buf2.operation_name = op_name

        self.graph.operations.remove(buf1)
        self.graph.operations.remove(buf2)

        node = self._make_loop_node([buf1, buf2])
        self.graph.operations.append(node)

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("INV-10", str(ctx.exception))

    def test_loop_node_transparent_to_inv5(self):
        """INV-5 must catch a leaf op inside a LoopNode that reads from an
        undefined buffer."""
        buf = _make_buffer("placeholder")
        _register_and_add_operation(self.graph, buf)
        self.graph.operations.remove(buf)

        mock_rw = _make_read_writes(
            reads=["nonexistent_buffer"], writes=[buf.get_name()]
        )
        buf.get_read_writes = lambda: mock_rw

        node = self._make_loop_node([buf])
        self.graph.operations.append(node)

        with self.assertRaises(GraphValidationError) as ctx:
            validate_graph(self.graph)
        self.assertIn("INV-5", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
