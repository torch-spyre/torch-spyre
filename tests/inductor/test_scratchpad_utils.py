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

"""Helpers in ``scratchpad/utils.py`` that decide LX residency.

``_would_produce_lx_back_gap`` asks whether a device dimension is *fully
covered* by the iteration symbols that walk it: a backGap fires when
``device_size[d]`` exceeds the extent the coordinate actually reaches, a bare
coordinate iterates beyond its physical extent, or normalization splits an
overlapping coordinate into a negative-gap inner axis.
The backend supports these gaps for HBM but not for LX.

The covered extent is a property of the whole coordinate expression, not of any
one symbol in it. These tests pin that, because the two obvious cheaper
approximations are both wrong and were both live:

* Substituting *one* symbol's iteration range (what this did before) breaks as
  soon as a coordinate folds two symbols into one axis, in both directions --
  see ``test_multi_symbol_*`` for a spurious gap and ``test_stickified_*`` for a
  missed one. It was also read out of the unordered ``free_symbols`` set, so
  which symbol you got moved with ``PYTHONHASHSEED``; that made LX plans, and
  hence core-division plans, differ between processes on identical input.
* Substituting *every* symbol's maximum is right only for a monotone
  coordinate. ``test_mod_coordinate_uses_a_real_bound`` is the counter-example.
"""

import operator
import unittest
from types import SimpleNamespace
from unittest import TestCase, mock

import pytest
import sympy
import torch
import torch._dynamo
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import (
    ComputedBuffer,
    ExternKernel,
    FallbackKernel,
    FixedLayout,
    MutationLayoutSHOULDREMOVE,
    NonOwningLayout,
    OperationBuffer,
    Pointwise,
)
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V, ops

from torch_spyre._inductor import config
from torch_spyre._inductor.passes import CustomPreSchedulingPasses
from torch_spyre._inductor.scratchpad.utils import (
    _would_produce_lx_back_gap,
    get_ncores_for_buffers,
    ops_in_offset_mutation_component,
    storage_has_single_writer,
)
from utils_inductor import HAS_ORTOOLS, cached_randn, compare_with_cpu

_COORDS = "torch_spyre._inductor.scratchpad.utils.device_coordinates"
_PADDED_IT_SPACE = "torch_spyre._inductor.scratchpad.utils._padded_it_space"

_BUF = "buf0"

# Iteration symbols, named as the pre-scheduler names them.
d0, d1, d2, d3 = sympy.symbols("d0 d1 d2 d3", integer=True, nonnegative=True)

# The trailing device coordinate is the within-stick lane, which the check skips
# (a stick is atomic, so it cannot carry a gap). Every fixture here has exactly
# one non-stick device dim, so ``device_size[0]`` is the dim under test.
_STICK_COORD = sympy.Mod(d0, 64)
_STICK_SIZE = 64


class SingleWriterTest(TestCase):
    """Exercise the shared proof with real IR and dependency extraction."""

    @staticmethod
    def _producer(name=_BUF, layout=None, input_name="input"):
        return ComputedBuffer(
            name=name,
            layout=layout
            if layout is not None
            else FixedLayout(torch.device("cpu"), torch.float16, [4, 64], [64, 1]),
            data=Pointwise(
                device=torch.device("cpu"),
                dtype=torch.float16,
                inner_fn=lambda index: ops.load(input_name, 64 * index[0] + index[1]),
                ranges=[4, 64],
            ),
        )

    def setUp(self):
        self.graph = SimpleNamespace(
            operations=[],
            sizevars=SizeVarAllocator(),
            mark_buffer_mutated=lambda name: None,
        )

    def test_fresh_storage_and_read_only_consumer(self):
        with V.set_graph_handler(self.graph):
            producer = self._producer()
            reader = self._producer("reader", input_name=_BUF)
            self.graph.operations = [producer, reader]
            self.assertTrue(storage_has_single_writer(self.graph, producer))

    def test_second_writer_is_rejected(self):
        with V.set_graph_handler(self.graph):
            producer, second_writer = self._producer(), self._producer()
            self.assertIsNot(producer, second_writer)
            self.assertEqual(
                {dep.name for dep in second_writer.get_read_writes().writes}, {_BUF}
            )
            self.graph.operations = [producer, second_writer]
            self.assertFalse(storage_has_single_writer(self.graph, producer))

    def test_mutation_is_rejected(self):
        with V.set_graph_handler(self.graph):
            producer = self._producer()
            mutation = self._producer("mutation", MutationLayoutSHOULDREMOVE(producer))
            self.assertIn(_BUF, mutation.get_mutation_names())
            self.graph.operations = [producer, mutation]
            self.assertFalse(storage_has_single_writer(self.graph, producer))

    def test_output_alias_is_rejected(self):
        with V.set_graph_handler(self.graph):
            producer = self._producer()
            alias = OperationBuffer(name="alias", layout=NonOwningLayout(producer))
            self.assertIn(_BUF, alias.get_inputs_that_alias_output())
            self.graph.operations = [producer, alias]
            self.assertFalse(storage_has_single_writer(self.graph, producer))

    def test_unimplemented_dependency_proof_is_rejected(self):
        with V.set_graph_handler(self.graph):
            producer = self._producer()
            # OperationBuffer cannot describe its writes. Unknown operations must
            # fail closed rather than be treated as read-only.
            unknown = OperationBuffer(name="unknown", layout=producer.get_layout())
            with self.assertRaises(NotImplementedError):
                unknown.get_read_writes()
            self.graph.operations = [producer, unknown]
            self.assertFalse(storage_has_single_writer(self.graph, producer))


class PointwiseInPlaceInputsTest(TestCase):
    def test_lowered_indices_determine_reuse(self):
        from torch_spyre._inductor.scratchpad.allocator import ScratchpadAllocator

        def same(i, j):
            return 64 * i + j

        def transpose(i, j):
            return i + 64 * j

        cases = [
            ("identity", [("a", same)], ["a"]),
            ("transpose", [("a", transpose)], []),
            ("broadcast", [("a", lambda i, j: j)], []),
            ("offset", [("a", lambda i, j: same(i, j) + 1)], []),
            ("per input", [("a", same), ("b", transpose)], ["a"]),
            ("mixed reads", [("a", same), ("a", transpose)], []),
            ("mixed reads reversed", [("a", transpose), ("a", same)], []),
        ]
        allocator = object.__new__(ScratchpadAllocator)
        for label, reads, expected in cases:
            with self.subTest(label=label):

                def inner_fn(index):
                    values = [
                        ops.load(name, index_fn(*index)) for name, index_fn in reads
                    ]
                    result = values[0]
                    for value in values[1:]:
                        result = ops.add(result, value)
                    return result

                op = ComputedBuffer(
                    name="output",
                    layout=FixedLayout(
                        torch.device("cpu"), torch.float16, [64, 64], [64, 1]
                    ),
                    data=Pointwise(
                        device=torch.device("cpu"),
                        dtype=torch.float16,
                        ranges=[64, 64],
                        inner_fn=inner_fn,
                    ),
                )
                # Both tagged and tag-less origins need real load/store checks.
                for target in (torch.ops.aten.add.Tensor, operator.add):
                    with self.subTest(target=target):
                        op.origin_node = torch.fx.Graph().call_function(target)
                        with V.set_graph_handler(
                            SimpleNamespace(sizevars=SizeVarAllocator())
                        ):
                            self.assertEqual(
                                allocator._op_inputs_good_for_lx_inplace(op), expected
                            )


def _graph(extent, ranges):
    """A one-op graph whose only read of ``_BUF`` carries ``ranges``.

    ``extent`` is ``device_size[0]``, the non-stick device dim under test.
    ``ranges`` maps each iteration symbol to its size, which is what
    ``MemoryDep`` exposes as ``dep.ranges``.
    """
    symbols = tuple(ranges)
    dep = MemoryDep(
        _BUF,
        # The index is unused here: the coordinate under test is supplied by the
        # patched ``device_coordinates``. Kept plausible rather than empty.
        sum(symbols, sympy.Integer(0)),
        symbols,
        tuple(ranges[sym] for sym in symbols),
    )
    op = SimpleNamespace(
        get_read_writes=lambda: SimpleNamespace(reads={dep}, writes=set())
    )
    buf = SimpleNamespace(
        layout=SimpleNamespace(
            device_layout=SimpleNamespace(device_size=[extent, _STICK_SIZE])
        )
    )
    return SimpleNamespace(operations=[op], get_buffer=lambda _name: buf)


def _back_gap(coord, extent, ranges):
    graph = _graph(extent, ranges)
    with mock.patch(_COORDS, return_value=[coord, _STICK_COORD]):
        return _would_produce_lx_back_gap(graph, _BUF, [0])


class BackGapTest(TestCase):
    def test_negative_gap_bars_lx(self):
        self.assertTrue(_back_gap(d0, 2, {d0: 4}))

    def test_overlapping_affine_coordinate_bars_lx(self):
        # The original row axis is fully covered, but normalization gives d1
        # a two-row physical extent while it iterates over four rows.
        self.assertTrue(_back_gap(2 * d0 + d1, 16, {d0: 7, d1: 4}))

    def test_multi_symbol_coordinate_that_covers_its_dim_has_no_gap(self):
        """``2*d1 + d3`` over ``d1 in [0,40)``, ``d3 in [0,2)`` reaches 0..79.

        The dim is 80 wide, so it is exactly covered and there is no gap. Note
        that *neither* single symbol's range answers this: 80 > 40 and 80 > 2 are
        both true, so picking either one reports a gap that is not there. This
        case fails on any hash seed, which is what makes it a regression test.
        """
        self.assertFalse(_back_gap(2 * d1 + d3, 80, {d1: 40, d3: 2}))

    def test_multi_symbol_stickified_coordinate_has_no_gap(self):
        """``2*d0 + floor(d2/64)`` over ``d0 in [0,8)``, ``d2 in [0,128)``.

        The shape observed on a granite-4.0-micro decoder block, where this
        decided one buffer's LX residency and, through it, the whole
        core-division plan. Reaches 0..15 on a dim 16 wide: no gap. Here the two
        symbols disagree (``d0`` says gap, ``d2`` says none), which is how the
        verdict came to depend on the hash seed.
        """
        self.assertFalse(_back_gap(2 * d0 + sympy.floor(d2 / 64), 16, {d0: 8, d2: 128}))

    def test_uncovered_dim_has_a_gap(self):
        """``d0`` over ``[0,8)`` reaches 0..7, which leaves a dim 16 wide short.

        The positive case: without it the tests above would pass against a
        function that always returned False.
        """
        self.assertTrue(_back_gap(d0, 16, {d0: 8}))

    def test_stickified_coordinate_gap_is_not_hidden_by_the_element_range(self):
        """``floor(d1/64)`` over ``d1 in [0,1024)`` reaches 0..15, not 0..1023.

        A stick-count coordinate covers ``range/64``, so a dim 32 wide really
        does have a gap. Reading ``d1``'s raw *element* range instead (1024)
        overstates coverage by 64x and hides it -- the dangerous direction, since
        LX has no backGap support, so a missed gap is a codegen hazard rather
        than a lost optimization.
        """
        self.assertTrue(_back_gap(sympy.floor(d1 / 64), 32, {d1: 1024}))

    def test_mod_coordinate_uses_a_real_bound(self):
        """``Mod(d0, 5)`` over ``d0 in [0,8)`` reaches 0..4, so a dim 4 wide is
        covered.

        Non-monotone, so substituting the symbol's maximum is not its bound:
        ``Mod(7, 5)`` is 2, which would understate the extent as 3 and report a
        gap. This is why the check needs real range analysis and not ``subs``.
        """
        self.assertFalse(_back_gap(sympy.Mod(d0, 5), 4, {d0: 8}))

    def test_iterating_the_padding_covers_a_padded_dim(self):
        """``d0`` over ``[0,61)`` on a dim padded to 64 (#741).

        With the host extent, rows 61..63 are never reached, which is a gap.
        When the op iterates into the padding, as work division and codegen do
        for a padded dim, ``d0`` runs to 64 and the dim is covered. The fake op
        is not a ``ComputedBuffer``, so the first call also checks that
        ``_padded_it_space`` falls back to the host ranges.
        """
        self.assertTrue(_back_gap(d0, 64, {d0: 61}))
        with mock.patch(_PADDED_IT_SPACE, return_value={d0: sympy.Integer(64)}):
            self.assertFalse(_back_gap(d0, 64, {d0: 61}))


class ExternalOperandTest(TestCase):
    def test_external_operands_never_publish_physical_ownership(self):
        graph = SimpleNamespace(try_get_buffer=lambda name: None)
        for op_type in (ExternKernel, FallbackKernel):
            for cores in (1, 32):
                with self.subTest(op=op_type.__name__, cores=cores):
                    op = mock.Mock(spec=op_type)
                    op.get_name.return_value = "opaque"
                    with (
                        config.patch({"sencores": cores}),
                        mock.patch(
                            "torch_spyre._inductor.scratchpad.utils._get_buffer_user_deps",
                            return_value={_BUF: [(op, None)]},
                        ),
                        mock.patch(
                            "torch_spyre._inductor.scratchpad.utils._per_core_view_on_buf"
                        ) as project,
                    ):
                        counts, reasons, views = get_ncores_for_buffers(graph)
                    self.assertEqual(counts, {_BUF: -1})
                    self.assertIn("FallbackKernel/ExternKernel", reasons[_BUF])
                    self.assertEqual(views, {})
                    project.assert_not_called()

    def test_a_drained_collective_is_not_a_user_of_the_carry(self):
        """A drain plan repoints this collective at a post-loop copy, so the
        carry it still reads before the push is judged by its other users."""
        graph = SimpleNamespace(try_get_buffer=lambda name: None)
        writer = mock.Mock(iteration_space_ownership=None)
        writer.get_name.return_value = "writer"
        collective = mock.Mock(spec=ExternKernel)
        collective.get_name.return_value = "all_reduce"
        write = mock.sentinel.write
        view = SimpleNamespace(work_slice_dims=[], same_partition=lambda _: True)
        utils = "torch_spyre._inductor.scratchpad.utils"
        for drained, cores in ((None, -1), ({_BUF: {"all_reduce"}}, 1)):
            with (
                self.subTest(drained=drained),
                mock.patch(
                    f"{utils}._get_buffer_user_deps",
                    return_value={_BUF: [(writer, write), (collective, None)]},
                ),
                mock.patch(
                    f"{utils}._per_core_view_on_buf", return_value=(view, False, True)
                ),
                mock.patch(
                    f"{utils}.op_read_writes",
                    return_value=SimpleNamespace(reads=set(), writes={write}),
                ),
            ):
                counts, _reasons, views = get_ncores_for_buffers(
                    graph, drained_readers=drained
                )
                self.assertEqual(counts, {_BUF: cores})
                self.assertEqual(_BUF in views, drained is not None)


def _pin_dep(name, offset=0):
    """A (4, 64) access of ``name``, starting ``offset`` elements in."""
    return MemoryDep(name, 64 * d0 + d1 + offset, (d0, d1), (4, 64))


def _pin_op(name, reads=(), target=None, write_offset=0):
    """An op writing ``name`` (or, through a MutationLayout, ``target``)."""
    layout = None
    if target is not None:
        layout = mock.MagicMock(spec=MutationLayoutSHOULDREMOVE)
        layout.get_buffer.return_value.get_name.return_value = target
    rw = SimpleNamespace(
        reads=[_pin_dep(r) for r in reads], writes=[_pin_dep(name, write_offset)]
    )
    return SimpleNamespace(name=name, layout=layout, rw=rw)


def _pinned(ops):
    graph = SimpleNamespace(operations=ops)
    with mock.patch(
        "torch_spyre._inductor.scratchpad.utils.op_read_writes",
        side_effect=lambda op: op.rw,
    ):
        return ops_in_offset_mutation_component(graph)


class OffsetMutationPinTest(TestCase):
    """Which ops ``ops_in_offset_mutation_component`` pins around an offset write."""

    def test_reader_chain_has_no_hop_limit(self):
        for depth in (3, 32):
            with self.subTest(depth=depth):
                ops = [
                    _pin_op("producer", reads=["arg0"]),
                    _pin_op("clone", reads=["arg1"]),
                    _pin_op(
                        "write", reads=["producer"], target="clone", write_offset=32
                    ),
                ]
                parent = "clone"
                for i in range(depth):
                    name = f"hop{i}"
                    ops.append(_pin_op(name, reads=[parent]))
                    parent = name
                expected = {"clone", "write"} | {f"hop{i}" for i in range(depth)}
                self.assertEqual(_pinned(ops), expected)
                self.assertEqual(_pinned(list(reversed(ops))), expected)

    def test_transitive_zero_offset_writer_reaches_target_and_readers(self):
        ops = [
            _pin_op("clone", reads=["src"]),
            _pin_op("write", reads=["value"], target="clone", write_offset=32),
            _pin_op("hop1", reads=["clone"]),
            _pin_op("hop2", reads=["hop1"]),
            _pin_op("hop3", reads=["hop2"]),
            _pin_op("copy_back", reads=["hop3"], target="arg0"),
            _pin_op("reader", reads=["arg0"]),
            _pin_op("second_copy", reads=["reader"], target="arg1"),
            _pin_op("tail", reads=["arg1"]),
            _pin_op("unrelated", reads=["value"]),
        ]
        expected = {op.name for op in ops} - {"unrelated"}
        self.assertEqual(_pinned(ops), expected)
        self.assertEqual(_pinned(list(reversed(ops))), expected)

    def test_alias_cycle_terminates(self):
        ops = [
            _pin_op("write", reads=["arg0"], target="clone", write_offset=32),
            _pin_op("clone", reads=["write"]),
            _pin_op("copy_back", reads=["clone"], target="arg0"),
            _pin_op("reader", reads=["arg0"]),
        ]
        self.assertEqual(_pinned(ops), {op.name for op in ops})

    def test_symbolic_tile_offset_does_not_seed_pin(self):
        tile = sympy.Symbol("tile", integer=True, nonnegative=True)
        ops = [
            _pin_op("storage"),
            _pin_op("write", target="storage", write_offset=64 * tile),
            _pin_op("reader", reads=["storage"]),
        ]
        self.assertEqual(_pinned(ops), set())

    def test_no_offset_write_pins_nothing(self):
        ops = [_pin_op("a", reads=["arg0"]), _pin_op("b", reads=["a"])]
        self.assertEqual(_pinned(ops), set())

    def test_pad_before_ffn_does_not_pin_upstream_attention(self):
        # attention -> o_proj -> norm -> pad (fill + two mutations, one at an
        # offset) -> gate_up -> silu -> down -> residual: the shape of issue #4990.
        ops = [
            _pin_op("attn", reads=["q", "k_pages", "v_pages"]),
            _pin_op("o_proj", reads=["attn", "w_o"]),
            _pin_op("norm", reads=["o_proj"]),
            _pin_op("pad_fill"),
            _pin_op("pad_rows", reads=["norm"], target="pad_fill"),
            _pin_op("pad_zeros", target="pad_fill", write_offset=256),
            _pin_op("gate_up", reads=["pad_fill", "w_gu"]),
            _pin_op("silu", reads=["gate_up"]),
            _pin_op("down", reads=["silu", "w_d"]),
            _pin_op("residual", reads=["o_proj", "down"]),
        ]
        self.assertEqual(
            _pinned(ops),
            {
                "pad_fill",
                "pad_rows",
                "pad_zeros",
                "gate_up",
                "silu",
                "down",
                "residual",
            },
        )

    def test_copy_back_into_graph_input_pins_its_readers(self):
        # z = x.copy_(y)._base; (z + 1) + amax(z), with z a mutated graph input:
        # the offset write lands in a clone that is then copied back into arg0.
        ops = [
            _pin_op("y_slice", reads=["arg1"]),
            _pin_op("y_restick", reads=["y_slice"]),
            _pin_op("clone", reads=["arg0"]),
            _pin_op(
                "slice_write", reads=["y_restick"], target="clone", write_offset=32
            ),
            _pin_op("copy_back", reads=["clone"], target="arg0"),
            _pin_op("add_one", reads=["arg0", "one"]),
            _pin_op("amax", reads=["arg0"]),
            _pin_op("add", reads=["add_one", "amax"]),
        ]
        self.assertEqual(
            _pinned(ops),
            {"clone", "slice_write", "copy_back", "add_one", "amax", "add"},
        )


@unittest.skipUnless(HAS_ORTOOLS, "default cpsat layout_solver needs ortools")
class TestPartialLxReadOfAnInput(TestCase):
    """``partial_lx_read_names`` applies the post-solve ownership judge's rule
    (``is_partial_lx_read``) to every read in one pass, so the residency gate can
    refuse what the judge would refuse after the solve (issue #6905)."""

    d0, d1 = sympy.symbols("d0 d1", integer=True, nonnegative=True)
    s15 = sympy.Symbol("s15", integer=True, positive=True)

    def _graph(self, sizes, reads, traced=None):
        from torch._inductor.dependencies import ReadWrites
        from torch.utils._ordered_set import OrderedSet

        def op(op_reads):
            def get_read_writes():
                if traced is not None:
                    traced.append(1)
                return ReadWrites(OrderedSet(op_reads), OrderedSet(), OrderedSet())

            return SimpleNamespace(get_read_writes=get_read_writes)

        return SimpleNamespace(
            operations=[op([r]) for r in reads],
            try_get_buffer=lambda name: SimpleNamespace(
                layout=SimpleNamespace(size=sizes[name])
            ),
        )

    def _read(self, name="w"):
        index = 128 * self.d0 + self.d1
        return MemoryDep(name, index, (self.d0, self.d1), (512, 128))

    def test_a_whole_read_of_a_declared_dim_at_its_maximum_is_partial(self):
        from torch_spyre._inductor.scratchpad.utils import partial_lx_read_names

        # The read covers 512 rows; the buffer has s15 (declared, max 512): the
        # judge cannot prove the two equal, so it calls the read partial.
        graph = self._graph({"w": [self.s15, 128]}, [self._read()])
        self.assertEqual(partial_lx_read_names(graph), {"w"})

    def test_a_whole_read_of_a_static_buffer_is_not_partial(self):
        from torch_spyre._inductor.scratchpad.utils import partial_lx_read_names

        graph = self._graph({"w": [512, 128]}, [self._read()])
        self.assertEqual(partial_lx_read_names(graph), set())

    def test_each_buffer_is_judged_by_its_own_reads_in_one_pass(self):
        from torch_spyre._inductor import pass_utils
        from torch_spyre._inductor.scratchpad.utils import partial_lx_read_names

        traced: list[int] = []
        sizes = {"w": [self.s15, 128], "x": [512, 128], "y": [512, 128]}
        graph = self._graph(
            sizes, [self._read("w"), self._read("x"), self._read("y")], traced
        )
        for op in graph.operations:
            pass_utils.invalidate_op_read_writes(op)
        self.assertEqual(partial_lx_read_names(graph), {"w"})
        # One trace per op, however many buffers are judged.
        self.assertEqual(len(traced), 3)


class TestBackGapProducingBufferExclusion(TestCase):
    """A cat whose internal seam is not stick-aligned (an 8-wide piece next
    to a 120-wide one, seam at column 8 of a 64-element stick) must be
    excluded from LX for a real residency reason, not silently placed.

    The buffers that would leave the gap are the restickify and clone pieces
    the unaligned seam is lowered into; they must get "lx back gap". The cat
    buffer itself cannot show this: it has a mutation layout, so it is "op not
    allowed" whatever the seam. An aligned seam (64 + 64) is the control: it
    produces no such pieces and no back-gap exclusion.
    """

    def _residency_reasons(self, c1, c2):
        from torch_spyre._inductor.scratchpad.allocator import ScratchpadAllocator

        def cat_then_use_twice(a, b):
            cat = torch.cat([a, b], dim=-1)
            return cat * 2 + cat

        a = cached_randn((32, c1))
        b = cached_randn((32, c2), differentiation=1)

        captured: dict[str, "str | None"] = {}
        orig = ScratchpadAllocator._buffer_residency_reason

        def wrapper(self, graph, name, uses, op, **kwargs):
            reason = orig(self, graph, name, uses, op, **kwargs)
            captured[name] = reason
            return reason

        with (
            config.patch({"lx_planning": True, "allow_all_ops_in_lx_planning": True}),
            mock.patch.object(ScratchpadAllocator, "_buffer_residency_reason", wrapper),
        ):
            torch._dynamo.reset()
            compare_with_cpu(cat_then_use_twice, a, b)
        self.assertTrue(captured, "the allocator never evaluated a buffer")
        return captured

    def test_gap_producing_buffer_is_excluded_from_lx(self):
        captured = self._residency_reasons(8, 120)
        back_gap = {
            name for name, reason in captured.items() if reason == "lx back gap"
        }
        self.assertTrue(
            back_gap,
            "no buffer of the unaligned-seam cat was excluded for 'lx back gap'; "
            f"reasons: {captured}",
        )

    def test_aligned_seam_produces_no_back_gap(self):
        captured = self._residency_reasons(64, 64)
        back_gap = {
            name for name, reason in captured.items() if reason == "lx back gap"
        }
        self.assertEqual(
            back_gap,
            set(),
            "a stick-aligned seam must not produce an LX back gap; "
            f"reasons: {captured}",
        )


def _layernorm_chain(x, weight, bias, normalized_shape):
    # A second op after layer_norm so the normalized output is a real LX
    # candidate, not just an unread graph output.
    y = torch.nn.functional.layer_norm(x, normalized_shape, weight, bias, eps=1e-5)
    return y * 2 + y


def _layernorm_output_lx_placements(fn, *args, **kwargs) -> list[bool]:
    """Run compare_with_cpu(fn, *args, **kwargs); return, for each buffer
    lowered from spyre.layernormnorm (the normalized output) that another op
    in the same graph reads, whether the Spyre pre-scheduling passes placed it
    in LX. Unread copies are skipped: eager runs LayerNorm as a graph of its
    own, where the output is an unread graph output and rightly stays in HBM."""
    placements: list[bool] = []
    orig = CustomPreSchedulingPasses.__call__

    def spy(self, graph):
        orig(self, graph)
        for op in graph.operations:
            targets = {str(node.target) for node in getattr(op, "origins", ())}
            read_by_others = any(
                dep.name == op.get_name()
                for other in graph.operations
                if other is not op
                for dep in other.get_read_writes().reads
            )
            if read_by_others and any("layernormnorm" in t for t in targets):
                layout = graph.get_buffer(op.get_name()).get_layout()
                placements.append("lx" in (getattr(layout, "allocation", None) or {}))

    torch._dynamo.reset()
    torch._inductor.codecache.FxGraphCache.clear()
    with mock.patch.object(CustomPreSchedulingPasses, "__call__", spy):
        compare_with_cpu(fn, *args, **kwargs)
    assert placements, "no graph had a spyre.layernormnorm output that an op reads"
    return placements


@pytest.mark.skipif(not HAS_ORTOOLS, reason="default cpsat layout_solver needs ortools")
class TestLayerNormAddressing:
    """LayerNorm correctness and LX residency under default lx_planning,
    including across core counts (#2533).

    The LX residency check is applied only where the normalized output can
    reside: its per-core slice, ceil(rows / cores) * hidden * itemsize, must
    fit the frontend's LX share (about 1.55 MiB, see _lx_planning_size).
    Elsewhere the test is a correctness check only. The check reads the
    normalized output's own placement: a search of the generated code cannot
    tell, because the small LayerNorm statistics buffers are in LX in every
    case (and `{lx:` matches nothing; the code writes `'lx': N`, see #6097).
    """

    def setup_method(self):
        torch.manual_seed(0xAFFE)

    @pytest.mark.parametrize(
        "rows,hidden,dtype,expect_lx",
        [
            # expect_lx: the per-core slice at the default 32 cores fits LX.
            (2048, 4096, torch.float16, True),  # Granite/Llama prefill: 512 KiB
            (1, 4096, torch.float16, True),  # decode (M=1) -- boundary shape
            (49152, 768, torch.bfloat16, False),  # BERT-style, bf16: 2.25 MiB
            (2048, 12800, torch.float16, False),  # Granite intermediate: 1.56 MiB
            (2049, 4096, torch.float16, True),  # non-power-of-2 rows: 520 KiB
            (32, 256, torch.bfloat16, True),  # small shape, bf16
        ],
    )
    def test_layernorm_matches_cpu_under_default_lx_planning(
        self, rows, hidden, dtype, expect_lx
    ):
        x = cached_randn((rows, hidden), dtype=dtype)
        weight = cached_randn((hidden,), differentiation=1, dtype=dtype)
        bias = cached_randn((hidden,), differentiation=2, dtype=dtype)

        with config.patch({"lx_planning": True, "allow_all_ops_in_lx_planning": True}):
            placements = _layernorm_output_lx_placements(
                lambda x, w, b: _layernorm_chain(x, w, b, (hidden,)),
                x,
                weight,
                bias,
                atol=0.15,
                rtol=0.15,
            )
        if expect_lx:
            assert all(placements), f"normalized output not in LX: {placements}"

    @pytest.mark.parametrize("sencores", [1, 4, 8, 32])
    def test_layernorm_matches_cpu_across_sencores(self, sencores):
        """LayerNorm's split dim is the outer (row) dim; sweep core counts
        to exercise the per-core LX addressing path. The 2048 x 4096 fp16
        output is 16 MiB, so only the 32-core slice (512 KiB) can reside in
        LX; the smaller core counts are correctness-only."""
        rows, hidden = 2048, 4096
        x = cached_randn((rows, hidden))
        weight = cached_randn((hidden,), differentiation=1)
        bias = cached_randn((hidden,), differentiation=2)

        with config.patch(
            {
                "lx_planning": True,
                "allow_all_ops_in_lx_planning": True,
                "sencores": sencores,
            }
        ):
            placements = _layernorm_output_lx_placements(
                lambda x, w, b: _layernorm_chain(x, w, b, (hidden,)),
                x,
                weight,
                bias,
                atol=0.15,
                rtol=0.15,
            )
        if sencores == 32:
            assert all(placements), f"normalized output not in LX: {placements}"


if __name__ == "__main__":
    unittest.main()
