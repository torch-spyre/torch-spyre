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

"""for_each_tile(active_count=...): the keyword's checks, the marker that reads
the count once in the loop body so the capture keeps it, the loop's
``count_source`` that the splice makes from it, its read edges, and the
resolver that turns it into the loop's ``CountSource`` after pooling.

No device needed: the IR is stand-ins. The device runs are in
test_active_count_e2e.py.
"""

import dataclasses
import unittest
from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor.utils import IndentedBuffer
from torch._inductor.dependencies import MemoryDep, ReadWrites, StarDep
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from torch_spyre._C import DataFormats, ElementArrangement, SpyreTensorLayout

from torch_spyre._inductor.deadcode_elimination import live_operations
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import AllReduceKernel, FixedTiledLayout
from torch_spyre._inductor.loop_checker import find_violations
from torch_spyre._inductor.loop_node import LoopCountSource, LoopNode, OpsView
from torch_spyre._inductor.op_spec import CountSource, LoopSpec
from torch_spyre._inductor.scheduler import (
    _resolve_count_source,
    resolve_count_sources,
)
from torch_spyre._inductor.spyre_kernel import SpyreKernel, _codegen_op_spec_list
from torch_spyre._inductor.wsr.for_each_tile import Gather, for_each_tile
from torch_spyre._inductor.wsr.for_each_tile_lowering import _take_active_counts
from utils_inductor import expects_raise


U0, U1 = sympy.Symbol("u0", integer=True), sympy.Symbol("u1", integer=True)


class _Op:
    """A stub op: a name, the buffers it reads and the index it reads them at."""

    def __init__(self, name, reads=(), index=sympy.Integer(0), **attrs):
        self._name = name
        self._reads = list(reads)
        self._index = sympy.sympify(index)
        self.__dict__.update(attrs)

    def get_name(self):
        return self._name

    get_operation_name = get_name

    def get_outputs(self):
        return [self]

    def get_read_writes(self):
        reads = OrderedSet(MemoryDep(r, self._index, (), ()) for r in self._reads)
        writes = OrderedSet([MemoryDep(self._name, sympy.Integer(0), (), ())])
        return ReadWrites(reads, writes, OrderedSet())

    def __repr__(self):
        return f"_Op({self._name})"


def _marker(name, count, index, max_value=4):
    return _Op(name, reads=[count], index=index, active_count_max=max_value)


def _node(name, body, induction=U0):
    return LoopNode(name, body, induction=induction, trip_count=4)


def _counted(name, body, buffer="cnt", index=sympy.Integer(0), induction=U0):
    node = _node(name, body, induction)
    node.count_source = LoopCountSource(buffer, index, 4)
    return node


def _graph(ops, inputs=()):
    return SimpleNamespace(
        operations=list(ops),
        removed_buffers=set(),
        graph_inputs={name: None for name in inputs},
        constants={},
        get_output_names=lambda: [],
    )


def _all_reduce(name):
    # Only the class matters to the splice; the kernel's __init__ is not run.
    op = AllReduceKernel.__new__(AllReduceKernel)
    op.name = op.operation_name = name
    return op


class TestTheSpelling(unittest.TestCase):
    """The checks for_each_tile makes before any loop is built (plan 2.1)."""

    @staticmethod
    def _call(count, x=None, **kw):
        x = torch.ones(8, 4) if x is None else x

        def body(_, tiles):
            return None, tiles[0] + 1

        return for_each_tile(
            body, (x,), dims=(0,), tile_size=2, out_dim=0, active_count=count, **kw
        )

    def test_a_non_tensor_count_is_refused(self):
        with self.assertRaisesRegex(TypeError, "active_count must be a tensor"):
            self._call(3)

    def test_a_non_fp32_count_is_refused(self):
        with self.assertRaisesRegex(TypeError, "must be float32"):
            self._call(torch.ones(1, 32, dtype=torch.float16))

    def test_a_count_on_another_device_is_refused(self):
        with self.assertRaisesRegex(ValueError, "on the operands' device"):
            self._call(torch.ones(1, 32, device="meta"))

    def test_a_count_the_loop_tiles_is_refused(self):
        x = torch.ones(8, 4)
        with self.assertRaisesRegex(ValueError, "also an operand this loop tiles"):
            self._call(x, x=x)

    def test_reverse_is_refused(self):
        with self.assertRaisesRegex(ValueError, "reverse=True"):
            self._call(torch.ones(1, 32), reverse=True)

    @expects_raise
    def test_out_with_an_int_out_dim_is_refused(self):
        """On CPU the trips past the count would write rows of ``out`` that Spyre
        leaves alone; a Gather index can send them to a sink row instead."""
        with pytest.raises(ValueError, match="use out_dim=Gather with a sink row"):
            self._call(torch.ones(1, 32), out=torch.zeros(8, 4))

    def test_eager_runs_every_trip(self):
        """Off the device the loop is the static one: all 4 tiles, whatever
        the count says, so trips past the count must be harmless there."""
        _, out = self._call(torch.full((1, 32), 1.0))
        torch.testing.assert_close(out, torch.full((8, 4), 2.0))


def _doubled(x, cnt):
    def body(_, tiles):
        return None, tiles[0] * 2

    return for_each_tile(
        body, (x,), dims=(0,), tile_size=2, out_dim=0, active_count=cnt
    )[1]


class TestTheKeywordReachesTheGraph(unittest.TestCase):
    """Plan 2.2: the lifted count is read once in the body (the marker);
    lifted but unread, the capture would drop it."""

    def test_the_marker_is_in_the_captured_body(self):
        graphs = []

        def backend(gm, _inputs):
            graphs.append(gm)
            return gm

        torch._dynamo.reset()
        x, cnt = torch.ones(8, 4), torch.full((1, 32), 2.0)
        out = torch.compile(_doubled, backend=backend, fullgraph=True)(x, cnt)
        torch.testing.assert_close(out, x * 2)
        text = "\n".join(
            m.print_readable(print_output=False)
            for gm in graphs
            for m in gm.modules()
            if isinstance(m, torch.fx.GraphModule)
        )
        self.assertIn("active_count_marker", text)

    def test_cpu_inductor_matches_eager(self):
        """Plan 2.7: on CPU the loop runs every trip, compiled or not."""
        torch._dynamo.reset()
        x, cnt = torch.randn(8, 4), torch.full((1, 32), 1.0)
        out = torch.compile(_doubled, fullgraph=True)(x, cnt)
        torch.testing.assert_close(out, x * 2)

    def test_out_gets_only_its_destinations(self):
        """The count is lifted after the ``out`` leaves, so the write must not
        take it for one more destination."""
        x, cnt = torch.randn(8, 4), torch.full((1, 32), 2.0)
        index = torch.tensor([[7, 0], [3, 9], [1, 5], [8, 2]])
        expected = torch.full((10, 4), 3.0)
        expected[index.reshape(-1)] = x * 2

        def fn(x, cnt, pool):
            def body(_, tiles):
                return None, tiles[0] * 2

            return for_each_tile(
                body,
                (x,),
                dims=(0,),
                tile_size=2,
                out_dim=Gather(0, index),
                out=pool,
                active_count=cnt,
            )[1]

        torch._dynamo.reset()
        for name, run in (
            ("eager", fn),
            ("compiled", torch.compile(fn, fullgraph=True)),
        ):
            with self.subTest(name), torch.no_grad():
                pool = torch.full((10, 4), 3.0)
                run(x, cnt, pool)
                torch.testing.assert_close(pool, expected)


class TestTheMarker(unittest.TestCase):
    def test_eagerly_it_reads_the_first_value(self):
        count = torch.tensor([[5.0, 9.0], [7.0, 1.0]])
        out = torch.ops.spyre.active_count_marker(count, 16)
        torch.testing.assert_close(out, torch.tensor([5.0]))

    def test_fx_keeps_it_although_nothing_reads_it(self):
        op = torch.ops.spyre.active_count_marker.default
        self.assertIn(op, torch.fx.node._side_effectful_functions)


class TestTheSplice(unittest.TestCase):
    """Plan 2.3: the splice records the marker's read on its loop and removes
    the marker. #6506: no collective in such a loop."""

    def test_the_read_becomes_the_loops_count_source(self):
        marker = _marker("m", "cnt", 32 * U0)
        inner = _node("inner", [_Op("t"), marker], induction=U1)
        outer = _node("outer", [inner])
        graph = _graph([_Op("cnt"), outer])
        _take_active_counts(graph)
        self.assertEqual(inner.count_source, LoopCountSource("cnt", 32 * U0, 4))
        self.assertIsNone(outer.count_source)
        self.assertNotIn(marker, inner.body)
        self.assertIn("m", graph.removed_buffers)

    def test_two_markers_in_one_loop_are_refused(self):
        loop = _node("loop", [_marker("m1", "a", 0), _marker("m2", "b", 0)])
        with self.assertRaisesRegex(Unsupported, "2 active_count markers"):
            _take_active_counts(_graph([loop]))

    def test_a_marker_outside_any_loop_is_refused(self):
        with self.assertRaisesRegex(Unsupported, "outside any loop"):
            _take_active_counts(_graph([_marker("m", "cnt", 0)]))

    def test_a_collective_in_the_loop_is_refused(self):
        loop = _node("loop", [_all_reduce("all_reduce_0"), _marker("m", "cnt", 0)])
        with self.assertRaisesRegex(Unsupported, "collective all_reduce_0"):
            _take_active_counts(_graph([_Op("cnt"), loop]))

    def test_a_collective_in_an_ordinary_loop_is_left_alone(self):
        _take_active_counts(_graph([_node("loop", [_all_reduce("all_reduce_0")])]))


class TestTheReadEdges(unittest.TestCase):
    """Item 4: the loop reads its count, so the count's writer stays live and
    runs first."""

    def test_the_loop_node_reads_the_count(self):
        loop = _counted("loop", [_Op("t")])
        self.assertIn(StarDep("cnt"), loop.get_read_writes().reads)

    def test_dead_code_elimination_keeps_the_count(self):
        """A pass sees the leaves only (OpsView), and no leaf reads the count."""
        graph = _graph([])
        graph.operations = OpsView(
            [_Op("cnt"), _counted("loop", [_Op("t", reads=["x"])])]
        )
        graph.get_output_names = lambda: ["t"]
        self.assertIn("cnt", live_operations(graph))

    def test_a_count_written_before_the_loop_is_fine(self):
        ops = [_Op("cnt"), _counted("loop", [_Op("t")])]
        self.assertEqual(find_violations(ops, inputs=set()), [])

    def test_a_count_written_inside_the_loop_is_flagged(self):
        ops = [_counted("loop", [_Op("cnt"), _Op("t")])]
        problems = find_violations(ops, inputs=set())
        self.assertTrue(any("written inside the loop" in p for p in problems))

    def test_a_count_nothing_writes_is_flagged(self):
        problems = find_violations([_counted("loop", [_Op("t")])], inputs=set())
        self.assertTrue(any("no op writes" in p for p in problems))

    def test_a_count_read_by_the_outer_loop_variable_is_fine(self):
        """Prefill: the expert loop (u0) picks the tile loop's count row."""
        inner = _counted("tiles", [_Op("t")], index=32 * U0, induction=U1)
        ops = [_Op("cnt"), _node("experts", [inner], induction=U0)]
        self.assertEqual(find_violations(ops, inputs=set()), [])

    def test_a_count_read_by_its_own_loop_variable_is_flagged(self):
        """The count is read before the first trip: u1 has no value yet."""
        inner = _counted("tiles", [_Op("t")], index=32 * U1, induction=U1)
        ops = [_Op("cnt"), _node("experts", [inner], induction=U0)]
        problems = find_violations(ops, inputs=set())
        self.assertTrue(any("not only the variables of loops" in p for p in problems))

    def test_a_count_read_by_a_variable_no_loop_has_is_flagged(self):
        """A pass removed or renamed the loop the index still names."""
        stale = sympy.Symbol("u5", integer=True)
        ops = [_Op("cnt"), _counted("loop", [_Op("t")], index=32 * stale)]
        problems = find_violations(ops, inputs=set())
        self.assertTrue(any("['u5']" in p for p in problems))

    def test_a_graph_input_count_is_not_a_structure_error(self):
        """It is refused at codegen instead, with a message for the user."""
        ops = [_counted("loop", [_Op("t")])]
        self.assertEqual(find_violations(ops, inputs={"cnt"}), [])


class TestCountedLoop(unittest.TestCase):
    """Plan 2.4: counted_loop runs before pooling, so it keeps the source."""

    def test_the_source_waits_on_the_loop_spec(self):
        source = LoopCountSource("cnt", 32 * U0, 4)
        loop = SpyreKernel.counted_loop(sympy.Integer(4), [], source, (U0,))
        self.assertEqual(loop.pending_count_source, (source, (U0,)))
        self.assertIsNone(loop.count_from_buffer)

    def test_an_ordinary_loop_has_none(self):
        loop = SpyreKernel.counted_loop(sympy.Integer(4), [])
        self.assertIsNone(loop.pending_count_source)

    def test_a_copy_keeps_the_source(self):
        """A declared field survives dataclasses.replace; an attribute set
        after construction would be dropped, and the loop would run its
        maximum without a word."""
        source = LoopCountSource("cnt", 32 * U0, 4)
        loop = SpyreKernel.counted_loop(sympy.Integer(4), [], source, (U0,))
        copy = dataclasses.replace(loop, body=[])
        self.assertEqual(copy.pending_count_source, (source, (U0,)))

    def test_the_resolver_clears_the_source(self):
        source = LoopCountSource("buf_count", sympy.Integer(0), 4)
        loop = SpyreKernel.counted_loop(sympy.Integer(4), [], source, (U0,))
        layout = TestTheResolver()._layout()
        graph = SimpleNamespace(
            try_get_buffer=lambda name: SimpleNamespace(get_layout=lambda: layout)
        )
        with V.set_graph_handler(graph):
            resolve_count_sources([loop])
        self.assertIsNone(loop.pending_count_source)
        self.assertEqual(
            loop.count_from_buffer,
            CountSource(pool_offset=4096, max_value=4, outer_strides=()),
        )

    def test_codegen_refuses_an_unresolved_source(self):
        source = LoopCountSource("cnt", 32 * U0, 4)
        loop = SpyreKernel.counted_loop(sympy.Integer(4), [], source, (U0,))
        with self.assertRaisesRegex(RuntimeError, "unresolved device-read count"):
            _codegen_op_spec_list([loop], IndentedBuffer(), str)


class TestTheResolver(unittest.TestCase):
    """Plan 2.5. A count buffer of 8 rows, one 128-byte stick each, placed at
    pool byte 4096 by pooling; the read index says which row this loop uses."""

    ROWS = 8

    def _layout(self, arrangement=ElementArrangement.STANDARD, cols=32, pool=4096):
        stl = SpyreTensorLayout([self.ROWS, cols], torch.float32)
        if arrangement != ElementArrangement.STANDARD:
            stl = stl.with_element_arrangement(arrangement)
        layout = FixedTiledLayout(
            torch.device("cpu"), torch.float32, [self.ROWS, cols], [cols, 1], stl
        )
        if pool is not None:
            layout.allocation["hbm_pool"] = pool
        return layout

    def _resolve(self, index, enclosing=(), max_value=4, layout=None, trips=4):
        layout = layout or self._layout()
        graph = SimpleNamespace(
            try_get_buffer=lambda name: SimpleNamespace(get_layout=lambda: layout)
        )
        loop = LoopSpec(count=sympy.Integer(trips), body=[])
        source = LoopCountSource("buf_count", sympy.sympify(index), max_value)
        with V.set_graph_handler(graph):
            _resolve_count_source(loop, source, tuple(enclosing))
        return loop.count_from_buffer

    def _origin_layout(self, pool=4096):
        stl = SpyreTensorLayout(
            [2, 1, 1, 32],
            [0, 32, 0, 1],
            DataFormats.IEEE_FP32,
            {(0,): 1, (1, 3): 32, (2,): 1},
            ElementArrangement.DL16_TO_FP32,
        )
        layout = FixedTiledLayout(
            torch.device("cpu"), torch.float32, [1, 32], [32, 1], stl
        )
        if pool is not None:
            layout.allocation["hbm_pool"] = pool
        return layout

    def test_a_padded_upcast_origin_uses_the_pool_base(self):
        """DL16_TO_FP32 preserves logical lane zero at physical lane zero."""
        for pool in (0, 256, 33024):
            with self.subTest(pool=pool):
                self.assertEqual(
                    self._resolve(0, layout=self._origin_layout(pool=pool)),
                    CountSource(pool_offset=pool, max_value=4),
                )

    def test_a_padded_upcast_non_origin_read_is_refused(self):
        """Logical lane four is at byte 128, not the naive byte 16."""
        for index, enclosing in ((4, ()), (32 * U0, (U0,)), (0, (U0,))):
            with self.subTest(index=index, enclosing=enclosing):
                with self.assertRaisesRegex(Unsupported, "origin scalar"):
                    self._resolve(
                        index, enclosing=enclosing, layout=self._origin_layout()
                    )

    def test_a_padded_upcast_view_is_refused(self):
        for attr, value in (
            ("offset", sympy.Integer(1)),
            ("size", [2, 32]),
            ("stride", [64, 1]),
        ):
            with self.subTest(attr=attr):
                layout = self._origin_layout()
                setattr(layout, attr, value)
                with self.assertRaisesRegex(Unsupported, "origin scalar"):
                    self._resolve(0, layout=layout)

    def test_a_padded_upcast_different_physical_layout_is_refused(self):
        """The arrangement name alone does not establish the count address."""
        for size, strides, valid in (
            ([2, 1, 1, 32], [0, 0, 0, 1], {(0,): 1, (1, 3): 32, (2,): 1}),
            ([4, 1, 1, 32], [0, 32, 0, 1], {(0,): 1, (1, 3): 32, (2,): 1}),
            ([2, 1, 1, 32], [0, 32, 0, 1], {}),
        ):
            with self.subTest(size=size, strides=strides, valid=valid):
                layout = self._origin_layout()
                layout.device_layout = SpyreTensorLayout(
                    size,
                    strides,
                    DataFormats.IEEE_FP32,
                    valid,
                    ElementArrangement.DL16_TO_FP32,
                )
                with self.assertRaisesRegex(Unsupported, "origin scalar"):
                    self._resolve(0, layout=layout)

    def test_a_padded_upcast_keeps_the_pool_dtype_and_bound_checks(self):
        with self.assertRaisesRegex(Unsupported, "not in this bundle's pool"):
            self._resolve(0, layout=self._origin_layout(pool=None))
        layout = self._origin_layout()
        layout.dtype = torch.float16
        with self.assertRaisesRegex(Unsupported, "the device reads IEEE_FP32"):
            self._resolve(0, layout=layout)
        with self.assertRaisesRegex(Unsupported, "active_count max"):
            self._resolve(0, layout=self._origin_layout(), max_value=3)

    def test_a_per_trip_copy_is_a_fixed_address(self):
        """Prefill as lowered today: each expert trip copies its row to a
        buffer of its own, which the inner loop reads at index 0."""
        self.assertEqual(
            self._resolve(0, enclosing=[U0]),
            CountSource(pool_offset=4096, max_value=4, outer_strides=()),
        )

    def test_a_row_read_in_place_moves_one_stick_per_trip(self):
        self.assertEqual(
            self._resolve(32 * U0, enclosing=[U0]),
            CountSource(pool_offset=4096, max_value=4, outer_strides=(128,)),
        )

    def test_two_levels_give_one_stride_each(self):
        self.assertEqual(
            self._resolve(128 * U0 + 32 * U1 + 64, enclosing=[U0, U1]),
            CountSource(pool_offset=4096 + 256, max_value=4, outer_strides=(512, 128)),
        )

    def test_a_loop_the_count_does_not_move_with_gets_a_zero(self):
        self.assertEqual(
            self._resolve(32 * U1, enclosing=[U0, U1]),
            CountSource(pool_offset=4096, max_value=4, outer_strides=(0, 128)),
        )

    def test_a_count_outside_the_pool_is_refused(self):
        """A host count (a kernel input) lands here: CountSource has no field
        for it yet."""
        with self.assertRaisesRegex(Unsupported, "not in this bundle's pool"):
            self._resolve(0, layout=self._layout(pool=None))

    def test_a_staggered_count_is_refused(self):
        layout = self._layout(arrangement=ElementArrangement.DL16_TO_FP32)
        with self.assertRaisesRegex(Unsupported, "stored DL16_TO_FP32"):
            self._resolve(0, layout=layout)

    def test_a_non_default_device_layout_is_refused(self):
        """Columns first on the device: row r's count sits at byte 4 * r, not
        at the start of stick r, so the offset formula would read the wrong
        value."""
        stl = SpyreTensorLayout([self.ROWS, 32], [32, 1], torch.float32, [1, 0])
        layout = FixedTiledLayout(
            torch.device("cpu"), torch.float32, [self.ROWS, 32], [32, 1], stl
        )
        layout.allocation["hbm_pool"] = 4096
        with self.assertRaisesRegex(Unsupported, "default device layout"):
            self._resolve(32 * U0, enclosing=[U0], layout=layout)

    def test_a_count_stored_as_fp16_on_the_device_is_refused(self):
        default = SpyreTensorLayout([self.ROWS, 32], torch.float32)
        stl = SpyreTensorLayout(
            list(default.device_size),
            list(default.stride_map),
            DataFormats.SEN169_FP16,
            dict(default.valid_elements),
        )
        layout = FixedTiledLayout(
            torch.device("cpu"), torch.float32, [self.ROWS, 32], [32, 1], stl
        )
        layout.allocation["hbm_pool"] = 4096
        with self.assertRaisesRegex(Unsupported, "the device reads IEEE_FP32"):
            self._resolve(0, layout=layout)

    def test_a_mid_stick_read_is_refused(self):
        with self.assertRaisesRegex(Unsupported, "not at the start of a stick"):
            self._resolve(1)

    def test_a_row_narrower_than_a_stick_is_refused(self):
        with self.assertRaisesRegex(Unsupported, "one stick per row"):
            self._resolve(0, layout=self._layout(cols=16))

    def test_a_read_over_another_symbol_is_refused(self):
        with self.assertRaisesRegex(Unsupported, "not only on enclosing loop"):
            self._resolve(32 * U1, enclosing=[U0])

    def test_a_non_affine_active_count_read_is_refused(self):
        """``Expr.coeff`` sees no ``u0`` term in ``4*floor(u0/2)``, which read as a
        fixed address; ``loop_facts`` refuses the floor instead (#7329)."""
        with self.assertRaisesRegex(Unsupported, "not affine"):
            self._resolve(4 * sympy.floor(U0 / 2) + 64, enclosing=[U0])

    def test_a_read_affine_only_on_the_first_trips_is_refused(self):
        """``floor(u0/3)`` and ``Mod(u0, 3)`` look affine at ``u0`` = 0, 1, 2 (step 0
        and step 4); the read must equal its base plus its strides exactly."""
        for index in (4 * sympy.floor(U0 / 3) + 64, 32 * sympy.Mod(U0, 3) + 64):
            with self.subTest(index=index):
                with self.assertRaisesRegex(Unsupported, "not affine"):
                    self._resolve(index, enclosing=[U0])

    def test_an_integer_floor_of_the_loop_variable_is_affine(self):
        self.assertEqual(
            self._resolve(sympy.floor(32 * U0), enclosing=[U0]),
            CountSource(pool_offset=4096, max_value=4, outer_strides=(128,)),
        )

    def test_a_maximum_other_than_the_trip_count_is_refused(self):
        with self.assertRaisesRegex(Unsupported, "!= the loop's 4 trips"):
            self._resolve(0, max_value=8)


if __name__ == "__main__":
    unittest.main()
