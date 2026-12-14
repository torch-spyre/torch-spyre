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

"""The captured per-division ``OpFeatures`` fixture, and what it buys.

The point of the fixture is that the co-optimizer's memory-only objective scores
a division change as *exactly free* unless it moves a buffer in or out of LX --
which is why several captures sit at that objective's floor and can distinguish
no move set, schedule or capacity at all. These tests assert the fixture is
well-formed and that it actually separates those cases, so a regression in the
extractor (or a schema drift in the cost model) is caught here rather
than as a silently flat search landscape.

Regenerate with ``python3 docs/source/user_guide/examples/scratchpad/capture_op_features.py`` on a Spyre machine.
"""

import dataclasses
import json
import math
import os
import unittest
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pytest
import sympy

from torch_spyre._inductor.cost_model import (
    ArgTraffic,
    CostParams,
    OpFeatures,
    _loop_reread_bytes,
    _op_cols,
    op_from_dict,
    predict_by_bundle,
    predict_ops,
)
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivision
from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices

FIXTURE = os.path.join(os.path.dirname(__file__), "cooptimization_op_features.json")


def _graphs():
    with open(FIXTURE) as fh:
        return json.load(fh)["graphs"]


def _entries():
    """(graph, buffer, buffer_dict) for every captured buffer."""
    for gname, g in _graphs().items():
        for bname, b in g["buffers"].items():
            yield gname, bname, b


class CandidateDivisionTest(TestCase):
    def test_candidate_is_restored_as_complete_symbol_keyed_map(self):
        """SA feature extraction neither encodes nor mutates Scheduler transport."""
        m, n, kk = sympy.symbols("m n kk")
        op = object()
        division = CoreDivision(splits={m: 8, kk: 2}, reduction_syms=frozenset({kk}))
        expected = {m: 8, n: 1, kk: 2}
        with patch(
            "torch_spyre._inductor.scratchpad.sa_cooptimizer.iteration_space_from_op",
            return_value={m: 1024, n: 1024, kk: 2048},
        ):
            self.assertEqual(_work_slices(op, division), expected)

    def test_symbolic_and_concrete_prices_receive_the_whole_legal_menu(self):
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator

        m, n, k, split = sympy.symbols("m n k split", integer=True, positive=True)
        op = SimpleNamespace(get_name=lambda: "out")
        divisions = [CoreDivision(splits={m: 16}), CoreDivision(splits={m: 8, n: 2})]
        expected = [{m: 16, n: 1, k: 1}, {m: 8, n: 2, k: 1}]
        buffers = {
            "out": SimpleNamespace(sym_core_divs={m: split}, core_divisions=divisions)
        }
        with (
            patch(
                "torch_spyre._inductor.scratchpad.sa_cooptimizer.iteration_space_from_op",
                return_value={m: 32, n: 128, k: 64},
            ),
            patch("torch_spyre._inductor.cost_features.extract_op_features") as extract,
            patch("torch_spyre._inductor.cost_model.predict_ops", return_value=1.0),
            patch(
                "torch_spyre._inductor.scratchpad.allocator.op_read_writes",
                return_value=SimpleNamespace(reads=[SimpleNamespace(name="weight")]),
            ),
            # The fake op has no read/writes to classify its split axes from;
            # this test is about the candidate menu, not the reduction axes.
            patch(
                "torch_spyre._inductor.scratchpad.allocator._reduction_syms",
                return_value=frozenset(),
            ),
        ):
            program = object()  # forwarded as is: extract_op_features is patched
            CoOptimizingAllocator._extract_op_features(
                None, None, "out", buffers, {}, program=program, op=op
            )
            self.assertEqual(
                extract.call_args.kwargs["candidate_work_slices"], expected
            )
            self.assertIs(extract.call_args.kwargs["program"], program)
            self.assertEqual(extract.call_args.args[1], {m: split, n: 1, k: 1})
            extract.reset_mock()

            # Shortlisting prices only candidate 0, but applicability must still
            # see candidate 1. Otherwise symbolic and concrete prices disagree.
            CoOptimizingAllocator._relayout_consumer_costs(
                op,
                divisions,
                "weight",
                [SimpleNamespace(consumer_division=0)],
                program=program,
            )
            extract.assert_called_once()
            self.assertIs(extract.call_args.kwargs["program"], program)
            self.assertEqual(
                extract.call_args.kwargs["candidate_work_slices"], expected
            )
            self.assertEqual(extract.call_args.args[1], expected[0])

    def test_an_uneven_candidate_is_priced_with_its_padding(self):
        """A candidate tiling of 3 over a range of 10 runs the op over 12 (#741
        stage 2). The allocator hands the extractor that as ``sym_padding``:
        6/5 when the menu holds only that tiling, and ``1 + padding / 10`` over
        the buffer's padding symbol when the solve still chooses."""
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
        from torch_spyre._inductor.scratchpad.plan_solver import (
            CoreDivisionBuffer,
            TileAxis,
            TileSpec,
        )

        row = sympy.Symbol("row", integer=True, positive=True)
        uneven = TileSpec((TileAxis(0, 3),))
        buffer = CoreDivisionBuffer(
            "out",
            640,
            [0, 1],
            core_divisions=[CoreDivision(), CoreDivision(tiling=uneven)],
        )
        buffer.padded_extents = {0: (10, 10)}
        (padding,) = buffer.sym_paddings.values()
        op = SimpleNamespace(get_name=lambda: "out")
        for menu, expected in (
            ([uneven], {row: sympy.Rational(6, 5)}),
            ([TileSpec(), uneven], {row: 1 + padding / 10}),
        ):
            with (
                self.subTest(menu=len(menu)),
                patch(
                    "torch_spyre._inductor.scratchpad.sa_cooptimizer.iteration_space_from_op",
                    return_value={row: 10},
                ),
                patch(
                    "torch_spyre._inductor.cost_features.extract_op_features"
                ) as extract,
                patch(
                    "torch_spyre._inductor.scratchpad.coarse_tiling.try_resolve_tile_axis_loop_vars",
                    return_value=([row], None),
                ),
                patch(
                    "torch_spyre._inductor.scratchpad.allocator._reduction_syms",
                    return_value=frozenset(),
                ),
            ):
                CoOptimizingAllocator._extract_op_features(
                    None,
                    None,
                    "out",
                    {"out": buffer},
                    {},
                    program=object(),
                    op=op,
                    menu=menu,
                )
                self.assertEqual(extract.call_args.kwargs["sym_padding"], expected)


class FixturePresentTest(TestCase):
    def test_fixture_covers_several_graphs(self):
        graphs = _graphs()
        self.assertGreaterEqual(len(graphs), 3, "fixture lost graphs")
        for gname, g in graphs.items():
            self.assertTrue(g["buffers"], f"{gname} captured no buffers")


class SchemaTest(TestCase):
    def test_features_are_index_aligned_with_the_division_menu(self):
        # A menu index must select its own features: the co-optimizer indexes
        # core_divisions by the same integer, so a length mismatch would silently
        # score the wrong division.
        for gname, bname, b in _entries():
            tag = f"{gname}/{bname}"
            self.assertEqual(len(b["features"]), b["menu_size"], tag)
            self.assertEqual(len(b["output_partitions"]), b["menu_size"], tag)

    def test_every_feature_round_trips_and_scores(self):
        # Guards against schema drift in the cost model: a renamed or
        # newly-required field would break op_from_dict, and the branch's own
        # committed dataset already went stale that way once.
        n = 0
        for gname, bname, b in _entries():
            for i, raw in enumerate(b["features"]):
                if raw is None:
                    continue
                op = op_from_dict(raw)
                self.assertIsInstance(op, OpFeatures, f"{gname}/{bname}[{i}]")
                cost = predict_ops([op])
                self.assertTrue(
                    math.isfinite(cost) and cost >= 0.0,
                    f"{gname}/{bname}[{i}] scored {cost}",
                )
                n += 1
        self.assertGreater(n, 100, "suspiciously few featurized divisions")

    def test_featurization_coverage_is_high(self):
        # Extraction is best-effort, but a collapse in coverage means the
        # extractor stopped understanding the IR rather than a few odd ops.
        total = sum(b["menu_size"] for _, _, b in _entries())
        got = sum(1 for _, _, b in _entries() for f in b["features"] if f is not None)
        self.assertGreater(got / total, 0.85, f"only {got}/{total} featurized")


class DiscriminationTest(TestCase):
    """The property the fixture exists for."""

    def test_some_buffers_separate_across_their_division_menu(self):
        # Under the memory-only objective every one of these is an exact tie.
        separating = []
        for gname, bname, b in _entries():
            costs = {
                round(predict_ops([op_from_dict(f)]), 6)
                for f in b["features"]
                if f is not None
            }
            if len(costs) > 1:
                separating.append(
                    (f"{gname}/{bname}", len(costs), max(costs) / min(costs))
                )
        self.assertGreaterEqual(
            len(separating), 5, "the fixture no longer separates any divisions"
        )
        # And the separation is large, not a rounding artifact.
        self.assertGreater(max(s[2] for s in separating), 2.0)

    def test_only_matmul_and_reduction_buffers_separate(self):
        # cost_model reads ``cores`` only under ``is_matmul`` or ``is_reduction``,
        # so a pointwise op's cost is division-invariant by construction.
        # Asserting the split matches that expectation keeps the fixture honest
        # about *why* it separates.
        for gname, bname, b in _entries():
            feats = [op_from_dict(f) for f in b["features"] if f is not None]
            if not feats:
                continue
            costs = {round(predict_ops([f]), 6) for f in feats}
            if len(costs) > 1:
                self.assertTrue(
                    any(f.is_matmul or f.is_reduction for f in feats),
                    f"{gname}/{bname} separates but is pointwise",
                )


class OpColsTest(TestCase):
    def test_plain_int_shapes(self):
        """Features loaded from JSON carry plain ints. ``_op_cols`` used to return 0
        for them (issue #6536), which disabled the coarse-underfill and LX-spill
        derates in offline pricing."""

        def arg(role, name, logical):
            return ArgTraffic(
                name=name,
                role=role,
                is_lx=False,
                elems=math.prod(logical),
                dims=list(logical),
                logical=logical,
            )

        op = OpFeatures(
            name="neg",
            is_reduction=False,
            out_elems=4096 * 2048,
            cores=32,
            dtype_bytes=2,
            args=[
                arg("output", "buf0", [4096, 2048]),
                arg("input", "buf1", [4096, 1024]),
            ],
        )
        self.assertEqual(_op_cols(op), 2048)


class SymbolicTiledFeatureTest(TestCase):
    """Coarse-tiled features carrying the co-optimizer's UNDECIDED symbols.

    ``CoOptimizingAllocator._extract_op_features`` keys ``is_lx`` and the core
    splits on the solver's own variables, so a coarse-tiled op reaches
    ``predict_ops`` with a symbolic per-core tile height. Every tiling surface
    keyed on it is a piecewise power law, and branching on a symbol raised
    ``cannot determine truth value of Relational`` -- taking down the compile,
    not just the objective (issue #4233).

    ``explain()`` (the ``SPYRE_DUMP_COST`` report path) is deliberately NOT
    covered here: it is reached only from ``dump_cost_model``'s dump hook on the
    deterministic pre-scheduling extraction, never from
    ``CoOptimizingAllocator``'s symbolic path -- so it never sees a symbolic
    feature and there is no regression surface to test.

    Tests that model the co-optimizer's objective take its derate settings from
    ``allocator._COST_PARAMS``, which every symbolic call in the allocator
    passes. Those zero the coarse-underfill and LX-spill exponents, so neither
    derate keeps the split symbol. With the default params both derates are
    fractional powers of a symbolic ``rpc``. The rest of ``_COST_PARAMS`` (the
    upstream matmul model) needs matmul fields this fixture predates, so it is
    left at the defaults.
    """

    #: The ``CostParams`` fields with which ``allocator._COST_PARAMS`` neutralizes
    #: the tiling derates.
    _DERATE_FIELDS = (
        "coarse_underfill_exp",
        "coarse_underfill_col_exp",
        "coarse_underfill_cap",
        "lx_spill_exp",
        "mm_spill_ws_exp",
    )

    @classmethod
    def _params(cls) -> CostParams:
        from torch_spyre._inductor.scratchpad.allocator import _COST_PARAMS

        return dataclasses.replace(
            CostParams(),
            **{f: getattr(_COST_PARAMS, f) for f in cls._DERATE_FIELDS},
        )

    #: One residency symbol PER BUFFER NAME, matching ``LifetimeBoundBuffer.sym_is_lx``
    #: (plan_solver.py) and how ``cost_features.extract_op_features`` looks each arg's
    #: own buffer name up in the co-optimizer's buffer map --
    #: two different buffers get two DIFFERENT symbols, not one shared symbol.
    @staticmethod
    def _sym_is_lx(name: str) -> sympy.Symbol:
        return sympy.Symbol(f"is_lx_{name}", integer=True, nonnegative=True)

    #: What the allocator's split symbols look like (see ``plan_solver.sym_core_divs``):
    #: positive integer, one per stride coefficient. A single stand-in is enough here --
    #: only its SHAPE (must not survive) is under test, not its identity.
    SPLIT = sympy.Symbol("output_split_buf0_d0", integer=True, positive=True)

    #: Untiled row extent. A constant, not the capture's own: some captured
    #: ``logical`` entries are NAMED dims (strings), and the tile height only has
    #: to be symbolic in the right variables, not realistic.
    ROWS = 1024

    def _symbolize(self, op: OpFeatures, loop_trip: int = 8) -> OpFeatures:
        """``op`` as the co-optimizing path presents it: each arg carrying its OWN
        per-buffer residency symbol, and output-tiled with a symbolic per-core tile
        height keyed on the output's residency symbol and a split symbol."""
        rows = self.ROWS
        args = [dataclasses.replace(a, is_lx=self._sym_is_lx(a.name)) for a in op.args]
        out_is_lx = next(a.is_lx for a in args if a.role == "output")
        return dataclasses.replace(
            op,
            args=args,
            loop_trip=loop_trip,
            tiles_output_dim=True,
            tile_rows_per_core=(rows / loop_trip * (1 - out_is_lx) + rows * out_is_lx)
            / self.SPLIT,
        )

    @staticmethod
    def _leaked_symbols(expr) -> set:
        """Free symbols other than a per-buffer residency symbol -- the SPLIT symbol,
        or anything else, must never survive into the cost expression."""
        return {s for s in expr.free_symbols if not s.name.startswith("is_lx_")}

    def test_every_captured_op_builds_a_cost_expression_when_tiled(self):
        checked = 0
        for gname, bname, b in _entries():
            for raw in b["features"][:2]:
                if raw is None:
                    continue
                op = self._symbolize(op_from_dict(raw))
                # The bug: this raised TypeError rather than returning anything.
                expr = sympy.sympify(predict_ops([op], self._params()))
                self.assertFalse(
                    self._leaked_symbols(expr),
                    f"{gname}/{bname}: a non-residency symbol leaked into the cost "
                    "expr (the tiling split, or something else)",
                )
                checked += 1
        self.assertGreater(checked, 10)

    def test_the_tiled_cost_expression_lowers(self):
        """The table lowering lowers it, over one residency literal per buffer: an
        expression it refuses would fail the solve, which takes no other objective."""
        try:
            from ortools.sat.python import cp_model
        except ImportError:
            self.skipTest("the table lowering needs ortools")
        from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
            lower_cost_with_tables,
        )

        for _, _, b in _entries():
            raw = next((f for f in b["features"] if f is not None), None)
            if raw is None:
                continue
            expr = sympy.sympify(
                predict_ops([self._symbolize(op_from_dict(raw))], self._params())
            )
            model = cp_model.CpModel()
            sym_map = {s.name: model.new_bool_var(s.name) for s in expr.free_symbols}
            lower_cost_with_tables(model, sym_map, {}, expr, cap=8192)

    def test_default_params_keep_the_tiled_derates(self):
        """The default params DO apply the derates to a symbolic ``rpc``: only the
        co-optimizer's params neutralize them. Offline pricing (``eval_model.py``)
        and the in-compile report keep them."""
        raw = next(
            (f for _, _, b in _entries() for f in b["features"] if f is not None), None
        )
        self.assertIsNotNone(raw)
        op = self._symbolize(op_from_dict(raw))
        self.assertIn(self.SPLIT, sympy.sympify(predict_ops([op])).free_symbols)

    def test_a_loop_reread_arg_does_not_consult_symbolic_mem(self):
        """``ArgTraffic.mem`` REJECTS a symbolic ``is_lx``, and
        ``_loop_reread_bytes`` is reached unconditionally for an output-tiled
        matmul, so it used to lose the whole objective to a ValueError there --
        but only once a symbolic ``rpc`` no longer raises earlier. On
        the TRUE parent commit, the underfill-eff loop's
        ``o.tile_rows_per_core > 0`` comparison (``predict_ops``, a few lines
        before ``_loop_reread_bytes`` is called) raises the SAME TypeError as
        the other two tests above, first -- so this isolates the
        ``_loop_reread_bytes``/``ArgTraffic.mem`` defect specifically, and
        checks the fixed term is actually PRESENT and correctly scaled, not
        just silently absent, against ``_loop_reread_bytes`` itself.
        """
        raw = next(
            (
                f
                for _, _, b in _entries()
                for f in b["features"]
                if f is not None and f.get("is_matmul")
            ),
            None,
        )
        self.assertIsNotNone(raw, "fixture no longer holds a matmul")
        symbolized = self._symbolize(op_from_dict(raw))

        def with_input_loop_factor(lf: int) -> OpFeatures:
            return dataclasses.replace(
                symbolized,
                args=[
                    dataclasses.replace(a, loop_factor=lf) if a.role == "input" else a
                    for a in symbolized.args
                ],
            )

        base, tiled = with_input_loop_factor(1), with_input_loop_factor(4)
        expected_extra = sum(
            a.elems * 3 * tiled.dtype_bytes * (1 - a.is_lx)
            for a in tiled.args
            if a.role == "input"
        )
        # Inert at loop_factor=1 (matches _loop_reread_bytes' own docstring), and
        # exactly the documented excess-over-first-pass term at loop_factor=4 -- not
        # zeroed, not double-counted, per-arg residency correctly weighted in.
        self.assertEqual(_loop_reread_bytes([base]), 0.0)
        self.assertEqual(sympy.expand(_loop_reread_bytes([tiled]) - expected_extra), 0)
        # And the fix is reachable end-to-end through predict_ops, not just in
        # isolation.
        sympy.sympify(predict_ops([tiled]))

    def test_a_standalone_reduction_does_not_consult_symbolic_mem(self):
        """``_reduction_rows`` filtered its HBM candidates via ``a.mem == "hbm"``,
        which -- like ``_loop_reread_bytes`` before it -- REJECTS a symbolic
        ``is_lx``. Unlike the matmul case above, this branch of ``predict_ops``
        (a standalone, UNTILED reduction: ``len(ops) == 1``, ``is_reduction``,
        not matmul, ``tiles_output_dim=False``) never touches
        ``tile_rows_per_core`` at all, so it is reachable even when tiling is
        not involved (935 of the 6453 concrete-feature predictions this commit's
        message cites are exactly this shape). Built WITHOUT ``_symbolize``,
        which forces ``tiles_output_dim=True`` and would route around this
        branch entirely.
        """
        raw = next(
            (
                f
                for _, _, b in _entries()
                for f in b["features"]
                if f is not None
                and f.get("is_reduction")
                and not f.get("is_matmul")
                and not f.get("tiles_output_dim")
            ),
            None,
        )
        self.assertIsNotNone(raw, "fixture no longer holds an untiled reduction")
        op = op_from_dict(raw)
        op = dataclasses.replace(
            op,
            args=[
                dataclasses.replace(a, is_lx=self._sym_is_lx(a.name)) for a in op.args
            ],
        )
        self.assertEqual(op.loop_trip, 1, "captured entry unexpectedly coarse-tiled")
        expr = sympy.sympify(predict_ops([op]))  # ValueError before the fix
        self.assertFalse(
            self._leaked_symbols(expr), "a non-residency symbol leaked into the cost"
        )

    def test_a_working_set_with_symbolic_cols_does_not_break_the_spill_gate(self):
        """``_lx_spill_working_set`` multiplies ``rpc * _op_cols(o)``; a
        symbolic ``rpc`` is a solver variable it keeps, but ``_op_cols`` -- an
        arg's own LOGICAL row width, e.g. a dynamic-shape symbol, NOT a
        co-optimizer variable -- was not guarded. ``_lx_spill_bw_derate`` then
        compares the resulting symbolic working set against its byte cap (``if ws <= _cap``), the same
        "cannot determine truth value of Relational" failure as #4233 from an
        unrelated source. Built from scratch (independent of ``_symbolize`` and of
        the fixture's own residency) so ``rpc`` stays concrete and only ``cols`` is
        symbolic -- and only ONE arg carries a ``logical`` shape at all, since
        ``_op_cols`` takes the max over every arg that has one.
        """
        s0 = sympy.Symbol("s0", integer=True, positive=True)  # a dynamic-shape symbol
        op = OpFeatures(
            name="symbolic_cols_pointwise",
            is_reduction=False,
            out_elems=1024,
            cores=1,
            dtype_bytes=2,
            tiles_output_dim=True,
            tile_rows_per_core=16.0,  # concrete: only `cols` is symbolic
            args=[
                ArgTraffic(
                    name="out0", role="output", is_lx=False, elems=1024, logical=[]
                ),
                ArgTraffic(
                    name="in0",
                    role="input",
                    is_lx=False,
                    elems=1024,
                    logical=[16, s0],  # the ONLY arg with a logical shape
                ),
            ],
        )
        expr = sympy.sympify(predict_ops([op]))  # TypeError before the fix
        self.assertFalse(
            expr.free_symbols, f"the dynamic-shape symbol leaked into the cost: {expr}"
        )

    def test_predict_by_bundle_handles_a_mixed_symbolic_and_concrete_bundle(self):
        """``predict_by_bundle`` -- what ``CoOptimizingAllocator._solve`` actually
        calls (allocator.py:1845) -- groups ``operations`` via
        ``fusion.estimate_bundles`` before any op reaches ``predict_ops``. Real IR
        operations aren't available from this JSON fixture, so the grouping is
        stubbed to put one symbolic-tiled op and one concrete op in the SAME
        bundle -- e.g. an output-tiled matmul fused beside an untiled epilogue --
        checking the bundle-level dedup/derate logic tolerates the mix.
        """
        raw = next(
            (f for _, _, b in _entries() for f in b["features"] if f is not None), None
        )
        self.assertIsNotNone(raw)
        concrete = dataclasses.replace(op_from_dict(raw), name="concrete_op")
        symbolic = self._symbolize(op_from_dict(raw))
        symbolic = dataclasses.replace(
            symbolic,
            name="symbolic_op",
            # Distinct arg names: `raw` is reused for both ops, and
            # `_fused_hbm_bytes` dedups external "argN" inputs by name across a
            # bundle -- sharing names would run a concrete float and a symbolic
            # HBM-bytes term through the same `max()`, a collision this test is
            # not about.
            args=[dataclasses.replace(a, name=f"sym_{a.name}") for a in symbolic.args],
        )
        features_by_buffer = {concrete.name: concrete, symbolic.name: symbolic}
        fake_ops = [concrete, symbolic]  # group_features_by_bundle only reads `.name`
        with patch(
            "torch_spyre._inductor.fusion.estimate_bundles", return_value=[fake_ops]
        ):
            expr = sympy.sympify(
                predict_by_bundle(fake_ops, features_by_buffer, self._params())
            )
        self.assertFalse(
            self._leaked_symbols(expr),
            "a non-residency symbol leaked into the bundle-level cost",
        )


def _sym(name, **assumptions):
    """``name`` as an integer symbol of the current ``symbolics.sym``."""
    from torch_spyre._inductor.scratchpad import symbolics

    return symbolics.sym.symbol(name, integer=True, **assumptions)


class SymbolicMatmulSplitCostTest(TestCase):
    """A matmul whose CORE SPLITS -- not just ``is_lx`` -- are undecided symbols.

    ``CoOptimizingAllocator._extract_op_features`` builds the work slices from
    ``plan_solver.sym_core_divs``, so ``cost_features._matmul_features`` sees one
    ``sympy.Symbol`` per split and a matmul reaches ``predict_ops`` with symbolic
    ``m``/``n``/``k``, symbolic ``cores`` and a symbolic ``matmul_rows_per_core``.
    That is a DIFFERENT shape from ``SymbolicTiledFeatureTest``, which symbolises
    only ``is_lx``, and it is the shape ``work_division._matmul_split_cost``'s own
    ``is_symbolic`` guards were added for (#3810) -- nothing currently pins it.

    A symbolic split legitimately produces ``log(m)`` and ``1/(m*n*k)``, which the
    table lowering tabulates over the candidate divisions, so this runs the real
    lowering.
    """

    #: One symbol per split, exactly as ``plan_solver.sym_core_divs`` declares them.
    #: ``integer`` + ``positive`` lets sympy collapse ``Max(1, split)`` to ``split``
    #: and lets ``expand_log`` split ``log(a/split)``.
    #: Properties, built through ``symbolics.sym``, so that a test which installs
    #: an algebra gets them in its library, as ``plan_solver``'s are.
    M_SPLIT = property(lambda self: _sym("split_buf5_i0", positive=True))
    N_SPLIT = property(lambda self: _sym("split_buf5_i1", positive=True))
    K_SPLIT = property(lambda self: _sym("split_buf5_r0", positive=True))
    IS_LX = property(lambda self: _sym("is_lx_buf5", nonnegative=True))

    #: The candidate splits a ``CoreDivisionBuffer`` would offer: each split's value at
    #: each of its division's candidates.
    RAW_SPLITS = (1, 2, 4, 8, 16, 32)

    M, N, K, DTYPE_BYTES = 1024, 1024, 64, 2

    def _params(self):
        from torch_spyre._inductor.scratchpad.allocator import _COST_PARAMS

        return _COST_PARAMS

    def _matmul(self) -> OpFeatures:
        """The record ``_matmul_features`` emits under symbolic work slices.

        Note what is and is not symbolic: ``matmul_a_bytes``/``matmul_b_bytes`` are
        ``M*K`` / ``K*N`` and never touch a split, so they stay CONCRETE, which is
        what keeps ``_matmul_axes_for_split_cost`` able to recover ``K``.
        """
        # Aliased: the module header already binds this name, and a second
        # top-level binding here would be a redefinition.
        from torch_spyre._inductor.cost_model import ArgTraffic as _Arg

        m, n, k, db = self.M, self.N, self.K, self.DTYPE_BYTES
        args = [
            _Arg(
                "buf5",
                "output",
                self.IS_LX,
                m * n,
                dims=[m, n // 64, 64],
                logical=[m, n],
            ),
            _Arg(
                "arg0",
                "input",
                False,
                m * k,
                dims=[m, 1, 64],
                logical=[m, k],
            ),
            _Arg(
                "arg1",
                "input",
                False,
                k * n,
                dims=[k, n // 64, 64],
                logical=[k, n],
            ),
        ]
        return OpFeatures(
            name="bmm",
            is_reduction=True,
            out_elems=m * n,
            cores=self.M_SPLIT * self.N_SPLIT * self.K_SPLIT,
            dtype_bytes=db,
            args=args,
            reduction_cores=self.K_SPLIT,
            is_matmul=True,
            matmul_macs=m * n * k,
            matmul_rows_per_core=m / self.M_SPLIT,
            matmul_cols_per_core=n / self.N_SPLIT,
            matmul_a_bytes=m * k * db,
            matmul_b_bytes=k * n * db,
            matmul_m_split=self.M_SPLIT,
            matmul_n_split=self.N_SPLIT,
        )

    def test_the_extractor_max_is_symbolic_aware(self):
        """``cost_features`` SHADOWS the builtin ``max`` with the sympy-aware one.

        ``_matmul_features`` reduces the splits with ``max(1, readable.get(...))``.
        With ``builtins.max`` that raises ``cannot determine truth value of
        Relational``, its best-effort ``except Exception`` zeroes
        ``matmul_a_bytes``/``matmul_b_bytes``, and every matmul bundle then loses the
        graph's whole cost objective (see the counterfactual below). The import at
        the top of ``cost_features`` is the only thing preventing that, so pin it.
        """
        from torch_spyre._inductor import cost_features

        self.assertEqual(cost_features.max(1, self.M_SPLIT), self.M_SPLIT)
        self.assertEqual(cost_features.max(1, 3), 3)

    def test_symbolic_splits_still_resolve_the_matmul_axes(self):
        """``M``/``N``/``K``/``B`` come back CONCRETE; only the splits stay symbolic.

        ``M = matmul_rows_per_core * m_split`` cancels, so nothing symbolic reaches
        the ``round()`` calls in ``_matmul_axes_for_split_cost``.
        """
        from torch_spyre._inductor.cost_model import _matmul_axes_for_split_cost

        axes = _matmul_axes_for_split_cost(self._matmul())
        self.assertIsNotNone(axes)
        (_, b), (m_size, m), (n_size, n), (k_size, k), _ = axes
        self.assertEqual((m_size, n_size, k_size), (self.M, self.N, self.K))
        self.assertEqual({m, n, k}, {self.M_SPLIT, self.N_SPLIT, self.K_SPLIT})
        self.assertFalse(getattr(b, "free_symbols", set()))

    def test_single_batch_and_broadcast_inputs_use_shared_weight_cost(self):
        from torch_spyre._inductor.cost_model import _matmul_axes_for_split_cost

        mm = self._matmul()
        self.assertTrue(_matmul_axes_for_split_cost(mm)[-1])
        bmm = dataclasses.replace(mm, out_elems=4 * mm.out_elems)
        self.assertFalse(_matmul_axes_for_split_cost(bmm)[-1])
        inputs = [dataclasses.replace(a) for a in bmm.args]
        inputs[-1].broadcast = True
        self.assertTrue(
            _matmul_axes_for_split_cost(dataclasses.replace(bmm, args=inputs))[-1]
        )

    def test_a_symbolic_split_matmul_builds_a_cost_expression(self):
        expr = sympy.sympify(predict_ops([self._matmul()], self._params()))
        self.assertEqual(
            expr.free_symbols,
            {self.IS_LX, self.M_SPLIT, self.N_SPLIT, self.K_SPLIT},
        )
        # Not merely present: the objective has to MOVE with the division, or the
        # solver is optimizing a constant.
        self.assertNotEqual(expr.diff(self.M_SPLIT), 0)

    def test_the_symbolic_split_cost_expression_linearizes(self):
        """Run the real table lowering, not a structural proxy.

        ``sym_map``/``buffer_map`` mirror ``CpSatLayoutSolver._minimize_cost_expr``:
        the split variable in ``sym_map``, and a ``buffer_map`` entry giving its value
        at each candidate division.
        """
        expr = sympy.sympify(predict_ops([self._matmul()], self._params()))
        model, sym_map, buffer_map = self._cpsat_model()
        cp_cost = self._lower(model, sym_map, buffer_map, expr)
        # A constant would mean the objective collapsed rather than linearized.
        self.assertNotIsInstance(cp_cost, (int, float))
        self._solve(model, cp_cost)

    def _cpsat_model(self):
        """A CP-SAT model with the variables ``CpSatLayoutSolver._minimize_cost_expr``
        maps this matmul's symbols to: the split variables in ``sym_map``, and the
        ``buffer_map`` entries giving each split's value at each candidate
        division."""
        import types

        try:
            from ortools.sat.python import cp_model
        except ImportError:
            self.skipTest("the table lowering needs ortools")
        model = cp_model.CpModel()
        sym_map: dict = {}
        buffer_map: dict = {}
        for sym in (self.M_SPLIT, self.N_SPLIT, self.K_SPLIT):
            sym_map[sym.name] = model.new_int_var_from_domain(
                cp_model.Domain.FromValues(list(self.RAW_SPLITS)), sym.name
            )
            buffer = types.SimpleNamespace(
                division=model.new_int_var(
                    0, len(self.RAW_SPLITS) - 1, f"div_{sym.name}"
                )
            )
            buffer_map[sym.name] = (buffer, list(self.RAW_SPLITS))
        sym_map[self.IS_LX.name] = model.new_bool_var(self.IS_LX.name)
        return model, sym_map, buffer_map

    @staticmethod
    def _lower(model, sym_map, buffer_map, expr):
        from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
            lower_cost_with_tables,
        )

        return lower_cost_with_tables(model, sym_map, buffer_map, expr, cap=8192)

    def _solve(self, model, cp_cost):
        """The optimum of ``cp_cost`` over ``model``, which must be found."""
        from ortools.sat.python import cp_model

        model.minimize(cp_cost)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 30.0
        solver.parameters.num_workers = 1
        self.assertIn(solver.Solve(model), (cp_model.OPTIMAL, cp_model.FEASIBLE))
        return solver.ObjectiveValue()

    def test_symengine_builds_the_same_cost_expression(self):
        """The CP-SAT solver's algebra builds the objective in symengine
        (``symbolics.use_algebra`` around ``predict_bundles``). It must leave no
        sympy node behind, price every split and residency exactly as sympy does,
        and lower to the same optimum.

        The matmul is the case symengine needs help with: ``M`` is
        ``(m / split) * max(1, split)``, which only cancels to the concrete ``m``
        ``round`` needs if ``max(1, split)`` is ``split`` -- sympy's assumptions
        decide that, symengine's ``SymengineAlgebra.max`` the recorded ones."""
        import itertools

        from torch_spyre._inductor.cost_model import predict_bundles
        from torch_spyre._inductor.scratchpad import symbolics

        if not symbolics.available:
            self.skipTest("needs symengine 0.16 or later")
        algebra = symbolics.SymengineAlgebra()
        # One op, one bundle: estimate_bundles needs real IR operations.
        one_bundle = patch(
            "torch_spyre._inductor.fusion.estimate_bundles", lambda ops: [list(ops)]
        )
        with one_bundle, symbolics.use_algebra(algebra):
            features = {"buf5": self._matmul()}
            ((names, built),) = predict_bundles(
                [SimpleNamespace(name="buf5")], features, self._params()
            )
        self.assertEqual(names, ["buf5"])
        self.assertIsInstance(built, symbolics.symengine.Basic)
        self.assertFalse(
            any(isinstance(a, sympy.Basic) for a in sympy.preorder_traversal(built)),
            "a sympy node in a symengine objective",
        )
        reference = sympy.sympify(predict_ops([self._matmul()], self._params()))

        symbols = (self.M_SPLIT, self.N_SPLIT, self.K_SPLIT, self.IS_LX)
        as_sympy = sympy.sympify(built)
        by_name = {s.name: s for s in symbols}
        as_sympy = as_sympy.xreplace(
            {s: by_name[s.name] for s in as_sympy.free_symbols}
        )
        self.assertEqual(as_sympy.free_symbols, reference.free_symbols)
        built_at = sympy.lambdify(symbols, as_sympy, modules="math")
        reference_at = sympy.lambdify(symbols, reference, modules="math")
        for point in itertools.product(self.RAW_SPLITS[:4], repeat=3):
            for resident in (0, 1):
                self.assertAlmostEqual(
                    built_at(*point, resident),
                    reference_at(*point, resident),
                    delta=1e-9 * abs(reference_at(*point, resident)),
                    msg=f"splits {point}, is_lx {resident}",
                )

        model, sym_map, buffer_map = self._cpsat_model()
        with symbolics.use_algebra(algebra):
            built_optimum = self._solve(
                model, self._lower(model, sym_map, buffer_map, built)
            )
        model, sym_map, buffer_map = self._cpsat_model()
        reference_optimum = self._solve(
            model, self._lower(model, sym_map, buffer_map, reference)
        )
        # Each table entry is rounded to COST_SCALE units (1/1024 ns), and the
        # lowering multiplies a product's factors in its library's order:
        # sympy's as_ordered_factors, symengine's own. A float product can then
        # round to the neighbouring unit, so the optima may differ by a few
        # units in millions, never by a price.
        self.assertAlmostEqual(
            built_optimum, reference_optimum, delta=1e-6 * abs(reference_optimum)
        )

    def test_losing_the_matmul_bytes_costs_the_whole_objective(self):
        """The counterfactual that makes the two tests above load-bearing.

        This is the state a failed extraction leaves behind -- ``is_matmul`` with no
        operand bytes. ``_matmul_ns_upstream`` raises, and since ``predict_by_bundle``
        sums over every bundle, ONE such op drops the objective for the whole graph.
        """
        lost = dataclasses.replace(
            self._matmul(),
            matmul_a_bytes=0,
            matmul_b_bytes=0,
            matmul_rows_per_core=0.0,
            matmul_cols_per_core=0.0,
            matmul_m_split=1,
            matmul_n_split=1,
            reduction_cores=1,
        )
        with self.assertRaisesRegex(RuntimeError, "unresolvable axes"):
            predict_ops([lost], self._params())


class SymbolicTileCountCostTest(TestCase):
    """A candidate coarse tiling whose tile COUNT is an undecided symbol.

    ``extract_op_features(sym_tiling=...)`` hands ``predict_ops`` a
    ``tiles_output_dim`` that is a CONDITION (``tile > 1``) rather than a bool,
    since the solver may pick the candidate that leaves the axis untiled. Every
    branch on the flag goes through ``cost_model._select``; binding the symbol
    must then give exactly the cost of the matching concrete op -- untiled at
    1, output-tiled at 4.
    """

    TILE = sympy.Symbol("tile_buf0_o0", integer=True, positive=True)
    ROWS = 1024.0

    def _at(self, op: OpFeatures, count) -> OpFeatures:
        if isinstance(count, sympy.Basic):
            tiled = sympy.Gt(count, 1)
            rpc = sympy.Piecewise((self.ROWS / count, tiled), (0.0, True))
        else:
            tiled = count > 1
            rpc = self.ROWS / count if tiled else 0.0
        return dataclasses.replace(
            op, tiles_output_dim=tiled, loop_trip=count, tile_rows_per_core=rpc
        )

    def test_binding_the_tile_count_matches_the_concrete_cost(self):
        checked = 0
        for gname, bname, b in _entries():
            for raw in b["features"][:2]:
                if raw is None:
                    continue
                op = op_from_dict(raw)
                if op.tiles_output_dim or op.loop_trip > 1:
                    continue  # already committed-tiled: no candidate applies
                expr = sympy.sympify(predict_ops([self._at(op, self.TILE)]))
                for count in (1, 4):
                    want = float(predict_ops([self._at(op, count)]))
                    got = float(expr.xreplace({self.TILE: count}))
                    self.assertAlmostEqual(
                        got,
                        want,
                        delta=1e-6 * max(1.0, abs(want)),
                        msg=f"{gname}/{bname} at tile count {count}",
                    )
                checked += 1
        self.assertGreater(checked, 10)

    def test_reduction_rows_ranks_symbolic_per_tile_inputs(self):
        # A candidate tiling makes an undecided input's elems per-tile when
        # LX-resident; the governing-rows argmax used to compare those sympy
        # expressions and raise "cannot determine truth value of Relational".
        from torch_spyre._inductor.cost_model import _reduction_rows

        is_lx = sympy.Symbol("is_lx_buf1", integer=True, nonnegative=True)

        def arg(name, dims, logical, is_lx=False):
            elems = math.prod(dims)
            if isinstance(is_lx, sympy.Basic):
                elems = elems * (1 - is_lx) + elems / self.TILE * is_lx
            return ArgTraffic(
                name=name,
                role="input",
                is_lx=is_lx,
                elems=elems,
                dims=dims,
                logical=logical,
            )

        op = OpFeatures(
            name="sum",
            is_reduction=True,
            out_elems=64,
            cores=1,
            dtype_bytes=2,
            args=[
                arg("buf0", [16, 64], [16, 64], is_lx),
                arg("buf1", [256, 64], [256, 64], is_lx),
                arg("buf2", [1, 64], [1, 64]),
            ],
        )
        self.assertEqual(_reduction_rows(op), 256)


# ---------------------------------------------------------------------------
# The loop trip comes from the program model
# ---------------------------------------------------------------------------


def test_loop_trip_counts_a_non_member_in_a_built_body():
    from loop_stub_ops import _Op
    from test_loop_queries import _node

    from torch_spyre._inductor.cost_features import _loop_features
    from torch_spyre._inductor.loop_queries import LoopProgram

    op = _Op("clone")  # no loop_member: the membership answer is 1
    outer = _node("n1", [_node("n0", [op], trip=4)], trip=2)
    assert _loop_features(op, LoopProgram([outer]))[0] == 8


def test_loop_trip_without_a_program_keeps_a_pending_op_s_levels():
    from loop_stub_ops import _Op

    from torch_spyre._inductor.cost_features import _loop_features

    op = _Op("p", gid=(0, 1), counts=[2, 4])
    assert _loop_features(op, None)[0] == 8


def _built(*ops):
    """``ops`` collapsed into built nodes (facts recorded, chains set): the graph
    and its program."""
    from loop_stub_ops import _U

    from torch_spyre._inductor.loop_node import collapse
    from torch_spyre._inductor.loop_queries import LoopProgram

    graph = SimpleNamespace(operations=list(ops), graph_input_names=[])
    collapse(graph, inductions={0: _U[0]})
    return graph, LoopProgram(graph)


def test_loop_trip_without_a_program_raises_for_a_built_node_member():
    from loop_stub_ops import _Op

    from torch_spyre._inductor.cost_features import LoopProgramRequired, _loop_features
    from torch_spyre._inductor.loop_facts import in_built_node

    member = _Op("m", gid=(0,), counts=[4])
    _graph, program = _built(_Op("pre"), member)
    assert in_built_node(member)
    assert _loop_features(member, program)[0] == 4
    with pytest.raises(LoopProgramRequired, match="pass the LoopProgram"):
        _loop_features(member, None)
    # The allocator's best-effort handlers catch these; a missing program must not
    # hide behind them as an unpriced solve.
    assert not issubclass(LoopProgramRequired, (ValueError, RuntimeError, TypeError))


def test_a_stand_in_is_priced_as_the_op_it_stands_in_for():
    """A pricing view's copy of a graph op (``project_transport_read_copies``) is not
    in the program; its trip is asked of the op it stands in for, and without a
    program the built-node rule applies to that op."""
    import copy

    from loop_stub_ops import _Op

    from torch_spyre._inductor.cost_features import LoopProgramRequired, _loop_features

    member = _Op("m", gid=(0,), counts=[4])
    _graph, program = _built(_Op("pre"), member)
    stand_in = copy.copy(member)
    with pytest.raises(KeyError):
        _loop_features(stand_in, program)
    assert _loop_features(stand_in, program, stands_in_for=member)[0] == 4
    with pytest.raises(LoopProgramRequired, match="pass the LoopProgram"):
        _loop_features(_Op("pending"), None, stands_in_for=member)


def test_extract_op_features_forwards_the_program_to_the_loop_trip():
    """The real extractor, on a non-member placed in a built body: only the program
    sees the body's trips, so dropping its forwarding prices the op once."""
    import torch
    from loop_stub_ops import _Op

    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.loop_queries import LoopProgram

    class _Priced(_Op):
        """Just enough of an op for the extractor's sizes."""

        def get_dtype(self):
            return torch.float16

        def get_size(self):
            return [64]

        def get_layout(self):
            return SimpleNamespace()

    clone = _Priced("clone")  # no loop_member: membership alone would answer 1
    clone.name = "clone"
    member = _Op("m", gid=(0,), counts=[4])
    graph, _ = _built(_Op("pre"), member)
    graph.operations[1].body.insert(0, clone)
    program = LoopProgram(graph)
    assert program.executions_estimate(clone) == 4
    assert extract_op_features(clone, {}, program=program).loop_trip == 4
    assert extract_op_features(clone, {}).loop_trip == 1


if __name__ == "__main__":
    unittest.main()
