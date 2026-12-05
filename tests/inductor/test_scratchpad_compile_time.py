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
"""Scratchpad-planning compile-time paths must give the answers of the code
they replace: the one-step cost sum, the indexed single-writer check, the
cross-layer shared rewrite, cost-model reuse across identical bundles and
repeated-layer ties. No device: each test builds its inputs by hand."""

import types
import unittest
from unittest import mock

import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.cost_model import (
    ArgTraffic,
    OpFeatures,
    _predict_ops_renamed,
    predict_ops,
)
from torch_spyre._inductor.pass_utils import invalidate_op_read_writes
from torch_spyre._inductor.scratchpad import utils as sp_utils
from torch_spyre._inductor.scratchpad.allocator import _COST_PARAMS, _sum_cost_terms
from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
)

try:
    from ortools.sat.python import cp_model  # noqa: F401

    from torch_spyre._inductor.scratchpad import cpsat_expr_printer as printer
    from torch_spyre._inductor.scratchpad.ilp_solver_ortools import CpSatLayoutSolver

    _HAS_ORTOOLS = True
except ImportError:
    _HAS_ORTOOLS = False


class TestSumCostTerms(unittest.TestCase):
    def test_matches_the_sequential_sum_exactly(self):
        """``Add(*terms)`` builds the expression ``t0 + t1 + ...`` builds,
        including like terms with float coefficients combined in order."""
        x, y = sympy.symbols("split_buf1_d0 split_buf2_d0", positive=True)
        lx = sympy.Symbol("is_lx_buf1", integer=True, nonnegative=True)
        terms = [
            0.1 * x,
            sympy.Rational(1, 3) * x,
            0.2 * x,
            sympy.Max(x, 2 * y),
            sympy.Piecewise((3.5 / x, sympy.Ge(x, 2)), (7.0, True)),
            1.7 * (1 - lx),
            -0.3 * x,
            2,
            2.5,
        ]
        for start in (0, sympy.Integer(5), 1.25 * y):
            sequential = start
            for t in terms:
                sequential = sequential + t
            with self.subTest(start=start):
                self.assertEqual(
                    sympy.srepr(_sum_cost_terms(terms, start=start)),
                    sympy.srepr(sympy.sympify(sequential)),
                )

    def test_empty(self):
        self.assertEqual(_sum_cost_terms([]), 0)


def _bundle(first):
    """A two-op bundle over buffers ``buf{first}`` .. ``buf{first + 2}``: a
    pointwise reader of a graph input feeding a second op. Residency and core
    counts are solver symbols named after the buffers, as in planning."""

    def lx(n):
        return sympy.Symbol(f"is_lx_buf{n}", integer=True, nonnegative=True)

    def cores(n):
        return sympy.Symbol(f"split_buf{n}_d0", integer=True, positive=True)

    a, b, c = first, first + 1, first + 2
    elems, dtype = 64 * 4096, 2
    return [
        OpFeatures(
            name=f"add_{a}",
            is_reduction=False,
            out_elems=elems,
            cores=cores(b),
            dtype_bytes=dtype,
            args=[
                ArgTraffic(f"buf{b}", "output", lx(b), elems, is_boundary=False),
                ArgTraffic("arg0_1", "input", lx(a), elems, is_boundary=True),
            ],
        ),
        OpFeatures(
            name=f"mul_{b}",
            is_reduction=False,
            out_elems=elems,
            cores=cores(c),
            dtype_bytes=dtype,
            args=[
                ArgTraffic(f"buf{c}", "output", lx(c), elems, is_boundary=False),
                ArgTraffic(f"buf{b}", "input", lx(b), elems, is_boundary=False),
            ],
        ),
    ]


class TestCostModelReuse(unittest.TestCase):
    def test_a_repeated_bundle_prices_like_pricing_it_directly(self):
        """The second block's price comes from the first's, renamed; it must
        equal pricing the second block on its own, at every assignment."""
        memo: dict = {}
        first = _predict_ops_renamed(_bundle(0), _COST_PARAMS, memo)
        reused = _predict_ops_renamed(_bundle(10), _COST_PARAMS, memo)
        direct = predict_ops(_bundle(10), _COST_PARAMS)
        self.assertEqual(len(memo), 1)  # one shape, priced once
        self.assertEqual(reused.free_symbols, direct.free_symbols)
        self.assertNotEqual(first.free_symbols, direct.free_symbols)
        syms = sorted(direct.free_symbols, key=lambda s: s.name)
        for lx_value in (0, 1):
            for core_value in (1, 2, 8, 32):
                point = {
                    s: (lx_value if s.name.startswith("is_lx") else core_value)
                    for s in syms
                }
                with self.subTest(point=point):
                    self.assertAlmostEqual(
                        float(reused.subs(point)),
                        float(direct.subs(point)),
                        places=6,
                    )


class _FakeOp:
    """Just what the single-writer check reads off an operation."""

    def __init__(self, name, *, writes=(), mutates=(), aliases=(), raises=None):
        self.name = name
        self.writes = list(writes)
        self.mutates = list(mutates)
        self.aliases = list(aliases)
        self.raises = raises  # None, "decl" or "rw"

    def get_name(self):
        return self.name

    def get_mutation_names(self):
        if self.raises == "decl":
            raise NotImplementedError
        return self.mutates

    def get_inputs_that_alias_output(self):
        return self.aliases

    def get_read_writes(self):
        if self.raises == "rw":
            raise NotImplementedError
        return types.SimpleNamespace(
            writes=[types.SimpleNamespace(name=n) for n in self.writes]
        )


class TestSingleWriterIndex(unittest.TestCase):
    @staticmethod
    def _graph():
        ops = [
            _FakeOp("buf0", writes=["buf0"]),
            _FakeOp("buf1", writes=["buf1"]),
            _FakeOp("buf2", writes=["buf2", "buf0"]),  # second writer of buf0
            _FakeOp("buf3", writes=["buf3"], mutates=["buf1"]),
            _FakeOp("buf4", writes=["buf4"], aliases=["buf3"]),
            _FakeOp("buf5", writes=["buf5"]),
        ]
        return types.SimpleNamespace(operations=ops), ops

    def _assert_matches_scan(self, graph, ops, moved=()):
        for producer in ops:
            with self.subTest(producer=producer.name, moved=[m.name for m in moved]):
                self.assertEqual(
                    sp_utils.storage_has_single_writer(
                        graph, producer, transferred_mutations=moved
                    ),
                    sp_utils._storage_has_single_writer_scan(graph, producer, moved),
                )

    def test_agrees_with_the_full_scan(self):
        graph, ops = self._graph()
        self._assert_matches_scan(graph, ops)
        # A transferred mutation is exempt, as in the scan.
        self._assert_matches_scan(graph, ops, moved=(ops[3],))
        self._assert_matches_scan(graph, ops, moved=(ops[2], ops[4]))

    def test_raising_declarations_match_the_scan(self):
        for raises in ("decl", "rw"):
            graph, ops = self._graph()
            ops[5].raises = raises
            with self.subTest(raises=raises):
                self._assert_matches_scan(graph, ops)
                self._assert_matches_scan(graph, ops, moved=(ops[5],))

    def test_rebuilds_when_the_op_list_changes(self):
        graph, ops = self._graph()
        self.assertTrue(sp_utils.storage_has_single_writer(graph, ops[5]))
        graph.operations = ops + [_FakeOp("buf6", writes=["buf5"])]
        self.assertFalse(sp_utils.storage_has_single_writer(graph, ops[5]))

    def test_rebuilds_after_an_in_place_read_write_invalidation(self):
        graph, ops = self._graph()
        self.assertTrue(sp_utils.storage_has_single_writer(graph, ops[5]))
        ops[4].writes.append("buf5")  # changed on the same instance ...
        invalidate_op_read_writes(ops[4])  # ... and announced, as passes must
        self.assertFalse(sp_utils.storage_has_single_writer(graph, ops[5]))
        self._assert_matches_scan(graph, ops)


_TARGET_CORES = (4, 8, 16, 32)
_LADDER = (1, 2, 4, 8, 16, 32)


def _layered_buffers(layers):
    """``layers`` identical blocks of four chained buffers, one block every
    four time steps, each offered 1..32 cores on one axis and reading the
    buffer before it (any pair of divisions keeps the producer resident)."""
    any_pair = [(i, j) for i in range(len(_LADDER)) for j in range(len(_LADDER))]
    buffers = []
    for layer in range(layers):
        for pos in range(len(_TARGET_CORES)):
            n = layer * len(_TARGET_CORES) + pos
            parent = [f"buf{n - 1}"] if n else []
            buffers.append(
                CoreDivisionBuffer(
                    f"buf{n}",
                    64,
                    [n, n + 1],
                    core_divisions=[CoreDivision(splits={1: c}) for c in _LADDER],
                    parents=parent,
                    cd_parent_matches={p: any_pair for p in parent},
                )
            )
    return buffers


def _layered_cost(buffers):
    """One term per buffer with a unique optimum at its position's target core
    count (``t^2/c + c`` is minimal at ``c = t``), plus a residency price."""
    terms = []
    for i, b in enumerate(buffers):
        target = _TARGET_CORES[i % len(_TARGET_CORES)]
        terms.append(target * target / b.sym_cores + b.sym_cores)
        terms.append(100 * (1 - b.sym_is_lx))
    return sympy.Add(*terms)


def _plan(buffers):
    planned = CpSatLayoutSolver(
        buffers, size=1 << 20, alignment=1
    ).plan_layout_and_core_divisions(_layered_cost(buffers))
    return {
        b.name: (b.core_divisions[b.chosen_division].cores_used, b.address is None)
        for b in planned
    }


@unittest.skipUnless(_HAS_ORTOOLS, "needs ortools")
@mock.patch.object(config, "sencores", 32)
class TestSharedTermRewrite(unittest.TestCase):
    def test_same_plan_with_fewer_rewrites(self):
        """Per-shape sharing hands CP-SAT the objective the whole-expression
        rewrite does, and rewrites each shape once."""
        calls = []
        original = printer._SympyExprToCpSat._rewrite

        def counting(self, expr):
            calls.append(expr)
            return original(self, expr)

        plans = {}
        with mock.patch.object(printer._SympyExprToCpSat, "_rewrite", counting):
            for shared in (False, True):
                calls.clear()
                with config.patch({"cpsat_shared_term_rewrite": shared}):
                    plans[shared] = _plan(_layered_buffers(4))
                    plans[shared, "rewrites"] = len(calls)
        self.assertEqual(plans[True], plans[False])
        expected = {f"buf{i}": (_TARGET_CORES[i % 4], False) for i in range(16)}
        self.assertEqual(plans[True], expected)
        # 32 terms over 16 buffers in 4 positions: a handful of shapes.
        self.assertLess(plans[True, "rewrites"], 16)


@unittest.skipUnless(_HAS_ORTOOLS, "needs ortools")
@mock.patch.object(config, "sencores", 32)
class TestRepeatedLayerTies(unittest.TestCase):
    def test_tied_plan_is_the_untied_optimum_on_symmetric_layers(self):
        plans = {}
        for tie in (False, True):
            with config.patch({"cpsat_tie_repeated_layers": tie}):
                plans[tie] = _plan(_layered_buffers(4))
        self.assertEqual(plans[True], plans[False])

    def test_unrelated_same_shape_buffers_are_not_tied(self):
        """A run of independent buffers of one shape matches the signature
        stride too; without repeated dataflow they must stay free."""
        from torch_spyre._inductor.scratchpad import ilp_solver_ortools as m

        added = []
        original = m._tie_repeated_segments

        def spy(*args):
            added.append(original(*args))
            return added[-1]

        independent = [
            CoreDivisionBuffer(
                f"buf{i}",
                64,
                [i, i + 1],
                core_divisions=[CoreDivision(splits={1: c}) for c in _LADDER],
            )
            for i in range(16)
        ]
        with (
            config.patch({"cpsat_tie_repeated_layers": True}),
            mock.patch.object(m, "_tie_repeated_segments", spy),
        ):
            CpSatLayoutSolver(
                independent, size=1 << 20, alignment=1
            ).plan_layout_and_core_divisions(
                sympy.Add(*(b.sym_cores for b in independent))
            )
        self.assertEqual(added, [None])

    def test_term_keys_match_renamed_terms_in_any_argument_order(self):
        """Renaming can reorder an Add/Min's arguments (sympy sorts them by
        name); the key still matches. Different terms never do."""
        from torch_spyre._inductor.scratchpad.ilp_solver_ortools import _TermKeys

        a, b, x, y = sympy.symbols("a b x y", positive=True)
        keys = _TermKeys()
        # a -> y, b -> x: "2*a + 3*b" becomes "3*x + 2*y", listed in the
        # other order.
        rename = {a: y, b: x}
        for term, other in (
            (2 * a + 3 * b, 3 * x + 2 * y),
            (sympy.Min(a, 4 * b), sympy.Min(4 * x, y)),
        ):
            self.assertEqual(keys.of(term, rename), keys.of(other, {}))
        self.assertNotEqual(keys.of(2 * a + 3 * b, rename), keys.of(2 * x + 3 * y, {}))
        self.assertNotEqual(keys.of(a - b, rename), keys.of(x - y, {}))

    def test_ties_are_added_for_repeated_blocks_only(self):
        from torch_spyre._inductor.scratchpad import ilp_solver_ortools as m

        added = []
        original = m._tie_repeated_segments

        def spy(*args):
            added.append(original(*args))
            return added[-1]

        with (
            config.patch({"cpsat_tie_repeated_layers": True}),
            mock.patch.object(m, "_tie_repeated_segments", spy),
        ):
            _plan(_layered_buffers(4))  # 16 buffers in 4 identical blocks
            _plan(_layered_buffers(1))  # 4 buffers: nothing repeats
        self.assertIsNotNone(added[0])
        self.assertIsNone(added[1])


@unittest.skipUnless(_HAS_ORTOOLS, "needs ortools")
@mock.patch.object(config, "sencores", 32)
class TestLocalSearchWorkers(unittest.TestCase):
    def _ignored(self, skip, tie):
        from torch_spyre._inductor.scratchpad import ilp_solver_ortools as m

        seen = []
        original = m.CpSatLayoutSolver._solve_and_record

        def spy(self, solver, *args, **kwargs):
            seen.append(list(solver.parameters.ignore_subsolvers))
            return original(self, solver, *args, **kwargs)

        with (
            config.patch(
                {
                    "cpsat_skip_local_search_workers": skip,
                    "cpsat_tie_repeated_layers": tie,
                }
            ),
            mock.patch.object(m.CpSatLayoutSolver, "_solve_and_record", spy),
        ):
            plan = _plan(_layered_buffers(4))
        return seen, plan

    def test_skipped_only_on_a_tied_solve_and_same_plan(self):
        """The local-search workers are left out of a layer-tied solve when the
        knob is on (the default), kept when it is off or nothing is tied; the
        plan is the same in every case."""
        self.assertTrue(config.cpsat_skip_local_search_workers)
        names = ("fj", "fj_lin", "ls", "ls_lin")
        tied_on, plan_a = self._ignored(skip=True, tie=True)
        tied_off, plan_b = self._ignored(skip=False, tie=True)
        untied_on, plan_c = self._ignored(skip=True, tie=False)
        for name in names:
            self.assertTrue(all(name in ignored for ignored in tied_on))
            self.assertTrue(all(name not in ignored for ignored in tied_off))
            self.assertTrue(all(name not in ignored for ignored in untied_on))
        self.assertEqual(plan_a, plan_b)
        self.assertEqual(plan_a, plan_c)


if __name__ == "__main__":
    unittest.main()
