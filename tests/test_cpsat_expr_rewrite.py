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

"""The symbolic rewrite in front of the CP-SAT lowering of a cost objective, held to
sympy's own ``Basic.replace`` and ``Expr.round``. No device and no compile: each test
builds its expression by hand."""

import pytest
import sympy

pytest.importorskip("ortools.sat.python.cp_model")

from ortools.sat.python import cp_model

from torch_spyre._inductor.scratchpad import cpsat_expr_printer as printer


def _is_lx(name: str) -> sympy.Symbol:
    return sympy.Symbol(f"is_lx_{name}", integer=True, nonnegative=True)


def _split(name: str) -> sympy.Symbol:
    return sympy.Symbol(f"split_{name}", integer=True, positive=True)


def _repeated_layer_cost() -> sympy.Expr:
    """Two layers that price the same terms, with float coefficients inside Min/Max
    and a Piecewise: the shape the rewrite meets, repeated."""
    a, b, split = _is_lx("A"), _is_lx("B"), _split("A")
    layer = sympy.Max(
        1234.5678 * (1 - a), 0.3333333 * 9000.7 / split, 55.125
    ) + 2.5 * sympy.Min(777.77 * (1 - b), 4000.1 * (1 - a) + 0.1)
    gated = sympy.Piecewise((0.75 * layer, split <= 2), (1.25 * layer, True))
    return layer + gated + 3.5 * layer + sympy.log(sympy.Min(split, 8.0))


def _converter() -> printer._SympyExprToCpSat:
    return printer._SympyExprToCpSat(
        cp_model.CpModel(), {}, {"split_A": (None, [1, 2, 4, 8])}
    )


def _srepr_after_rewrite(expr: sympy.Expr) -> str:
    return sympy.srepr(_converter()._rewrite(expr))


def test_the_rewrite_is_what_sympys_replace_and_round_give(monkeypatch):
    expr = _repeated_layer_cost()
    rewritten = _srepr_after_rewrite(expr)
    monkeypatch.setattr(
        printer,
        "_replace_each_subtree_once",
        lambda node, query, value: node.replace(query, value),
    )
    monkeypatch.setattr(
        printer, "_scaled_round", lambda number, scale: (number * scale).round()
    )
    assert rewritten == _srepr_after_rewrite(expr)


def test_a_repeated_subtree_is_rewritten_once():
    x, y = sympy.symbols("x y")
    shared = sympy.Max(x * 2.5, y + 1)
    expr = shared + 3 * shared + sympy.Min(shared, y)
    calls = []

    def query(node):
        calls.append(node)
        return isinstance(node, sympy.Symbol)

    printer._replace_each_subtree_once(expr, query, lambda node: node + 1)
    assert len(calls) == len(set(calls))


def test_a_rebuilt_node_equal_to_a_changed_argument_skips_the_callback():
    # Basic.replace does not apply the callback to a node that became one of its own
    # changed arguments; the replacement here makes Add(x, 0) collapse to x + 1.
    x = sympy.Symbol("x")
    expr = sympy.Add(x, sympy.Mul(2, x, evaluate=False), evaluate=False)

    def query(node):
        return node == x

    def value(node):
        return x + 1

    assert printer._replace_each_subtree_once(expr, query, value) == expr.replace(
        query, value
    )


@pytest.mark.parametrize(
    "number",
    [
        sympy.Float(0.5),
        sympy.Float(0.5, 30),
        sympy.Float(1.0000049999),
        sympy.Float(2.675),
        sympy.Float(12345.678901),
        sympy.Rational(1, 3),
        sympy.Integer(7),
        sympy.Integer(0),
        sympy.Float(-0.00004),
    ],
)
def test_a_scaled_round_is_the_rounded_product(number):
    assert printer._scaled_round(number, 10000) == (number * 10000).round()
    assert printer._scaled_round(number, 10000) == (number * 10000).round()


def test_floats_of_different_precision_do_not_share_a_rounding():
    low, high = (
        sympy.Float("0.12345678901234567", 15),
        sympy.Float("0.12345678901234567", 40),
    )
    assert printer._scaled_round(low, 10**12) == (low * 10**12).round()
    assert printer._scaled_round(high, 10**12) == (high * 10**12).round()


def test_a_scalar_is_pushed_into_min_as_the_uncached_rewrite_does():
    x, y = _is_lx("A"), _is_lx("B")
    expr = sympy.Mul(2.5, sympy.Max(x, 3 * y), y, evaluate=False)
    expand = printer._SympyExprToCpSat._min_piecewise_expand
    assert sympy.srepr(expand(expr)) == sympy.srepr(expand.__wrapped__(expr))
    assert expand(expr) != expr
    assert expand(expr) is expand(expr)
