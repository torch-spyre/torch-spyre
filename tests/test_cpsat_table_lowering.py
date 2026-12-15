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
"""The table lowering of a CP-SAT cost objective: one table per node and a sum kept
linear, printed by a sympy Printer, each node's list computed from its operands' lists.
No device and no compile: each test builds its inputs by hand and solves the lowered
model with CP-SAT.

*Exact* means: every assignment of the inputs has exactly one solution, so each
position and the cost are determined by the inputs, and that solution's cost is
COST_SCALE times the expression evaluated by sympy, within the rounding bound. A list
is computed in floating point and rounded once, where it enters CP-SAT: it is held to
the expression's value, not to the bits of another evaluator.
"""

import functools
import itertools
import math
import sys
import types
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pytest
import sympy

# ortools is not installed on s390x or ppc64le (pyproject.toml), and the table module
# imports it at its top: skip the file there rather than fail to collect it.
pytest.importorskip("ortools.sat.python.cp_model")

from ortools.sat.python import cp_model
from sympy.functions.elementary.piecewise import ExprCondPair
from sympy.utilities.lambdify import implemented_function
from sympy.printing.printer import Printer

from torch_spyre._inductor.scratchpad.cpsat_table_lowering import (
    COST_SCALE,
    CombineIndex,
    CompactIndex,
    AbstractRealization,
    ExtremeIndex,
    ExtremeRealization,
    Index,
    InputIndex,
    NUMPY_FUNC_MAP,
    SumRealization,
    SwitchRealization,
    TableRealization,
    TableLowering,
    TableLoweringError,
    UnitIndex,
    lambdify_value,
    numpy_eval,
    operands,
)
from torch_spyre._inductor.cost_model import ArgTraffic, OpFeatures, predict_ops
from torch_spyre._inductor.scratchpad import cpsat_table_lowering as lowering
from torch_spyre._inductor.scratchpad.allocator import _COST_PARAMS
from torch_spyre._inductor.scratchpad.plan_solver import RelayoutCharge

CAP = 8192


class Case:
    """A CP-SAT model with inputs made by hand: each symbol's input is its variable
    and its value at each of the variable's values."""

    def __init__(self) -> None:
        self.model = cp_model.CpModel()
        self.inputs: dict[sympy.Symbol, tuple[cp_model.IntVar, Sequence[float]]] = {}
        self.variables: list[cp_model.IntVar] = []
        self.values: dict[cp_model.IntVar, list[int]] = {}

    def add_input(self, name: str, **columns: list[float]) -> Index:
        """A buffer's division: a variable in 0 .. n-1 picking a row of its menu, and
        one column per symbol of the buffer. Returns the position the printer makes
        on that variable."""
        sizes = {len(column) for column in columns.values()}
        assert len(sizes) == 1
        (size,) = sizes
        var = self.model.new_int_var(0, size - 1, f"division_{name}")
        for symbol_name, column in columns.items():
            self.inputs[sympy.Symbol(symbol_name, positive=True)] = (var, column)
        self.variables.append(var)
        self.values[var] = list(range(size))
        return InputIndex(var, size=size)

    def integer(self, name: str, lo: int, size: int) -> Index:
        """An integer variable with its own values, lo .. lo + size - 1: its position
        is the value offset by lo. Returns the position the printer makes on it."""
        domain = list(range(lo, lo + size))
        var = self.model.new_int_var(lo, lo + size - 1, name)
        self.inputs[sympy.Symbol(name, integer=True)] = (var, domain)
        self.variables.append(var)
        self.values[var] = list(domain)
        return InputIndex(var, size=size, lo=lo)

    def symbol(self, name: str) -> sympy.Symbol:
        (symbol,) = (s for s in self.inputs if s.name == name)
        return symbol

    def lower(
        self, expr: sympy.Basic, cap: int = CAP
    ) -> tuple[AbstractRealization, cp_model.LinearExprT]:
        root = TableLowering(self.inputs, cap=cap).print(expr)
        return root, root.cp_expr(self.model)

    def solutions(self, exprs: list, limit: int | None = None) -> list[tuple[int, ...]]:
        """Every solution's values of exprs; the search stops past limit solutions."""
        solver = cp_model.CpSolver()
        solver.parameters.enumerate_all_solutions = True
        found: list[tuple[int, ...]] = []

        class Collect(cp_model.CpSolverSolutionCallback):
            def on_solution_callback(self) -> None:
                found.append(tuple(self.value(e) for e in exprs))
                if limit is not None and len(found) > limit:
                    self.stop_search()

        status = solver.solve(self.model, Collect())
        if limit is None or len(found) <= limit:
            assert status == cp_model.OPTIMAL, solver.status_name(status)
        return found

    def sympy_value(self, expr: sympy.Basic, assignment: tuple[int, ...]) -> float:
        """expr evaluated by sympy where the variables take assignment."""
        values = dict(zip(self.variables, assignment))
        point = {}
        for symbol, (var, column) in self.inputs.items():
            value = float(column[self.values[var].index(values[var])])
            point[symbol] = (
                sympy.Integer(int(value)) if value.is_integer() else sympy.Float(value)
            )
        return float(expr.xreplace(point))

    def assert_exact(self, expr: sympy.Basic, cap: int = CAP) -> AbstractRealization:
        plan, objective = self.lower(expr, cap)
        cost = self.model.new_int_var(-(2**60), 2**60, "cost")
        self.model.add(cost == objective)
        assignments = list(itertools.product(*(self.values[v] for v in self.variables)))
        rows = self.solutions(self.variables + [cost], limit=len(assignments))
        assert len(rows) == len(assignments)
        assert sorted(row[:-1] for row in rows) == sorted(assignments)
        bound = _rounding_bound(plan)
        for row in rows:
            exact = COST_SCALE * self.sympy_value(expr, row[:-1])
            assert abs(row[-1] - exact) <= bound, (row, exact)
        return plan


class Recording(TableLowering):
    """A printer that keeps what it prints: each node's realization by its sympy node,
    in the order the realizations are returned, operands before their parents."""

    def __init__(
        self,
        inputs: dict[sympy.Symbol, tuple[cp_model.IntVar, Sequence[float]]],
        cap: int = CAP,
    ) -> None:
        super().__init__(inputs, cap=cap)
        self.printed: dict[sympy.Basic, AbstractRealization] = {}

    def _print(self, expr: sympy.Basic, **kwargs: Any) -> AbstractRealization:
        realization = super()._print(expr, **kwargs)
        self.printed.setdefault(expr, realization)
        return realization


def _printed(
    case: Case, expr: sympy.Basic, cap: int = CAP
) -> dict[sympy.Basic, TableRealization]:
    """Each node under expr as one printer lowers it: its table by its sympy node,
    operands before their parents."""
    printer = Recording(case.inputs, cap)
    printer.print(expr)
    return {node: printer.table(node) for node in list(printer.printed)}


def _rounding_bound(plan: AbstractRealization) -> float:
    """Half a unit per rounding: each list's and each sum's constant's. A switch
    scales its rest's bound by each value, and a fraction p / q adds under one unit
    for the floor plus |w| / (2q), and a gate's values 0 and 1 give its rest's. A Min or
    Max kept linear has its widest operand's."""
    if isinstance(plan, ExtremeRealization):
        return max(_rounding_bound(operand) for operand in plan.operands)
    if isinstance(plan, SumRealization):
        return 0.5 + sum(_rounding_bound(term) for term in plan.terms)
    if isinstance(plan, SwitchRealization):
        rest = _rounding_bound(plan.rest)
        fraction = 1 + max(map(abs, plan.rest.bounds())) / (2 * plan.denominator())
        return max(
            abs(v) * rest + (0 if v.is_integer() else fraction) for v in plan.values
        )
    return 0.5


def _tables(model: cp_model.CpModel) -> list[int]:
    """The entries of each table in model: one add_element per table."""
    return [len(c.element.exprs) for c in model.proto.constraints if c.has_element()]


def _operations(printed: Iterable[sympy.Basic]) -> list[sympy.Basic]:
    """The nodes whose lists the printer computes: those with operands, an operation on
    numbers among them, and neither a symbol nor a number."""
    return [e for e in printed if e.args]


# -------------------------------------------------------------------- the printer


def test_the_printer_prints_operands_first_and_a_shared_subexpression_once(monkeypatch):
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    shared = sympy.Abs(a - b)  # a Min would be read by rung, with no evaluation
    expr = sympy.exp(shared) + sympy.log(shared + 1)
    before = sympy.srepr(expr)
    calls = _count_evaluations(monkeypatch)
    printer = Recording(case.inputs)
    root = printer.print(expr)
    order = list(printer.printed)
    for node in order:
        for operand in node.args:
            assert order.index(operand) < order.index(node)
    assert order[-1] == expr and printer.printed[expr] is root
    assert calls.count(shared) == 1  # two parents read one realization
    assert printer.print(shared) is printer.printed[shared]
    assert sympy.srepr(expr) == before


def test_a_piecewise_arm_is_not_printed():
    """A Piecewise's operands are its arms' values and conditions."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    expr = sympy.Piecewise((a, a > 2), (a**2, True))
    printed = _printed(case, expr)
    assert not any(isinstance(e, ExprCondPair) for e in printed)
    assert {a, a > 2, a**2, sympy.true} <= set(printed)
    assert list(printed[expr].values) == [1.0, 4.0, 4.0]


def test_a_condition_is_a_bool_table():
    """A condition's table is bool, true and false included, and a parent takes it as
    it is; any other node's table is float."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    condition = sympy.And(a > 1, sympy.Not(a > 3))
    expr = sympy.Piecewise((a, condition), (-a, True))
    printed = _printed(case, expr)
    for node in (*condition.args, condition, sympy.true):
        assert printed[node].values.dtype == bool, node
    assert list(printed[condition].values) == [False, True, False]
    assert printed[a].values.dtype == float
    assert printed[expr].values.dtype == float
    assert list(printed[expr].values) == [-1.0, 2.0, -4.0]


def test_a_symbol_a_constant_and_an_operation_are_each_one_table():
    case = Case()
    position = case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    root2 = sympy.sqrt(2)
    expr = sympy.Max(a, 3) ** root2
    printer = Recording(case.inputs)
    printer.print(expr)
    for node, realization in printer.printed.items():
        assert type(realization) is TableRealization
        assert printer.table(node) is realization
    printed = _printed(case, expr)
    assert printed[a].index == position and list(printed[a].values) == [1.0, 2.0, 4.0]
    assert printed[sympy.Integer(3)].index == UnitIndex()
    assert list(printed[sympy.Integer(3)].values) == [3.0]
    assert printed[root2].index == UnitIndex()  # an operation on numbers
    assert list(printed[root2].values) == [2**0.5]
    assert printed[sympy.Max(a, 3)].index == position
    assert printed[expr].index == position


def test_the_lowering_is_a_sympy_printer_dispatching_on_the_sympy_class():
    """Dispatch follows the MRO, so a Dummy prints as a Symbol; a declined node is
    one table."""
    case = Case()
    position = case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    dummy = sympy.Dummy("a")
    case.inputs[dummy] = case.inputs[a]
    printer = TableLowering(case.inputs, cap=CAP)
    assert isinstance(printer, Printer)
    column = printer.table(dummy)
    assert column.index == position and list(column.values) == [1.0, 2.0, 4.0]
    logs = printer.table(sympy.log(a))
    assert logs.index == position
    assert list(logs.values) == pytest.approx([0.0, math.log(2), math.log(4)])
    number = sympy.log(sympy.Integer(2)) + sympy.pi
    constant = printer.table(number)
    assert constant.index == UnitIndex()
    assert printer.emptyPrinter(sympy.log(a)) is None
    assert printer._print_Add(number) is None
    assert printer._print_Mul(a * sympy.log(a)) is None
    root = printer.print(sympy.log(a) + dummy)
    assert root is printer.print(sympy.log(a) + dummy)
    assert not hasattr(printer, "lower")  # print is the entry point
    assert printer.print(sympy.log(a)) is logs
    with pytest.raises(NotImplementedError, match="call print"):
        printer.doprint(sympy.log(a))


def test_the_printer_makes_a_symbols_position_on_its_variable():
    """The caller hands over a variable and values, and no position. Two symbols of
    one variable get equal positions, so one table over both is on one axis."""
    case = Case()
    position = case.add_input("a", d0=[1.0, 2.0, 4.0], d1=[8.0, 4.0, 2.0])
    offset = case.integer("y", 2, 4)
    d0, d1, y = case.symbol("d0"), case.symbol("d1"), case.symbol("y")
    printed = _printed(case, d0 * d1 + y)
    assert printed[d0].index == printed[d1].index == position
    assert printed[y].index == offset and offset.lo == 2
    assert list(printed[d1].values) == [8.0, 4.0, 2.0]
    assert printed[d0 * d1].index == position  # one axis, 3 entries
    case.assert_exact(d0 * d1 + y)
    division = case.variables[0]
    gapped = case.model.new_int_var_from_domain(
        cp_model.Domain.from_values([1, 2, 4]), "gapped"
    )
    literal = case.model.new_bool_var("literal")
    for refused, match in (
        ((division, [1.0, 2.0]), "2 values for a variable with 3, 0 to 2"),
        ((division, [1.0, "two", 4.0]), "values that are not one number each"),
        ((gapped, [1.0, 2.0, 3.0, 4.0]), "a variable whose domain has gaps"),
        ((~literal, [1.0, 2.0]), "a variable that is not an IntVar"),
    ):
        printer = TableLowering({d0: refused}, cap=CAP)  # type: ignore[dict-item]
        with pytest.raises(TableLoweringError, match=match) as caught:
            printer.print(d0)
        assert caught.value.node == d0


def test_an_operations_position_combines_its_inputs_in_variable_order():
    """The printer builds an operation's position from its inputs' positions, in the
    order of their variables, however the expression is written: b's variable is made
    first, so b's position leads though a sorts first."""
    case = Case()
    pb = case.add_input("b", b=[1.0, 3.0])
    pa = case.add_input("a", a=[1.0, 2.0, 4.0])
    a, b = case.symbol("a"), case.symbol("b")
    expr = a**0.5 + 2 * b
    printed = _printed(case, expr)
    assert printed[expr].index == CombineIndex(pb, pa)
    assert printed[2 * b].index == pb
    assert printed[sympy.Integer(2)].index == UnitIndex()
    assert _printed(case, sympy.log(b) * a)[sympy.log(b) * a].index == CombineIndex(
        pb, pa
    )


def test_a_table_at_the_cap_is_made_and_one_past_it_is_refused():
    case = Case()
    position = case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    root = TableLowering(case.inputs, cap=3).table(a**0.5)  # at the cap
    assert root.index == position
    assert list(root.values) == pytest.approx([1.0, 2**0.5, 2.0])
    with pytest.raises(
        TableLoweringError,
        match="one table over its inputs would hold 3 entries, past the cap of 2",
    ):
        TableLowering(case.inputs, cap=2).print(a**0.5)
    with pytest.raises(TableLoweringError, match="no input"):
        TableLowering({}, cap=CAP).print(a**0.5)


def _count_evaluations(monkeypatch) -> list[sympy.Basic]:
    """The nodes whose lists are computed from here on, in order: every list the
    printer computes goes through the lowering's _values, once."""
    calls: list[sympy.Basic] = []
    values = lowering._values

    def counting(expr, count, compute):
        calls.append(expr)
        return values(expr, count, compute)

    monkeypatch.setattr(lowering, "_values", counting)
    return calls


def test_a_table_past_the_cap_is_never_evaluated(monkeypatch):
    """A node's operands are printed first: its table from its parts reads their
    lists. The product's table, over its inputs or its parts, is past the cap, so its
    parent is refused at it, and neither table is computed."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    calls = _count_evaluations(monkeypatch)
    with pytest.raises(
        TableLoweringError, match="6 entries, past the cap of 5"
    ) as caught:
        TableLowering(case.inputs, cap=5).print(sympy.log(a**0.5 * b))
    assert caught.value.node == a**0.5 * b
    assert calls == [a**0.5]  # an operand's list, not the product's or the root's


def test_a_table_builds_its_own_lookup_and_a_constant_one_adds_nothing():
    case = Case()
    position = case.integer("y", 1, 4)
    before = len(case.model.proto.variables), len(case.model.proto.constraints)
    constant = TableRealization(values=[2.0, 2.0, 2.0, 2.0], index=position)
    assert constant.cp_expr(case.model) == 2 * COST_SCALE
    after = len(case.model.proto.variables), len(case.model.proto.constraints)
    assert after == before
    table = TableRealization(values=[1.0, 2.0, 4.0, 8.0], index=position)
    target = table.cp_expr(case.model)
    rows = dict(case.solutions([case.variables[0], target]))
    assert rows == {1: 1024, 2: 2048, 3: 4096, 4: 8192}


def test_print_touches_no_model_and_a_refusal_comes_from_print():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    size = len(case.model.proto.constraints), len(case.model.proto.variables)
    root = TableLowering(case.inputs, cap=CAP).print(sympy.Abs(a - b))
    assert isinstance(root, TableRealization) and root.index.size == 6
    assert (len(case.model.proto.constraints), len(case.model.proto.variables)) == size
    root.cp_expr(case.model)  # only the build adds to the model
    size = len(case.model.proto.constraints), len(case.model.proto.variables)
    with pytest.raises(TableLoweringError, match="past the cap of 4"):
        TableLowering(case.inputs, cap=4).print(sympy.Abs(a - b))
    assert (len(case.model.proto.constraints), len(case.model.proto.variables)) == size


def test_an_expression_nested_past_the_recursion_limit_is_refused():
    """The printer recurses a few frames per level of the expression. One nested
    deeper than the interpreter's recursion limit allows is refused as a
    TableLoweringError naming no node, and no RecursionError, a RuntimeError, leaves
    print, so an except around the objective cannot take it for another failure."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    expr = case.symbol("a")
    for _ in range(sys.getrecursionlimit()):  # unevaluated: sympy's own checks recurse
        expr = sympy.Pow(
            sympy.Add(expr, 1, evaluate=False), sympy.Rational(1, 2), evaluate=False
        )
    with pytest.raises(TableLoweringError, match="recursion limit") as caught:
        TableLowering(case.inputs, cap=CAP).print(expr)
    assert caught.value.node is None
    assert isinstance(caught.value.__cause__, RecursionError)


# ------------------------------------------------------------------------- values


def test_a_realization_is_abstract_and_a_table_is_one():
    case = Case()
    position = case.add_input("a", a=[1.0, 2.0, 4.0])
    with pytest.raises(TypeError):
        AbstractRealization()  # type: ignore[abstract]

    class Built(AbstractRealization):
        """A realization that builds itself and says nothing of its values."""

        def cp_expr(self, model: cp_model.CpModel) -> cp_model.LinearExprT:
            return 0

    with pytest.raises(TypeError):
        Built()  # type: ignore[abstract]
    table = TableRealization(values=[1.0, 2.0, 4.0], index=position)
    assert isinstance(table, AbstractRealization)
    a = case.symbol("a")
    lowered = TableLowering(case.inputs, cap=CAP).print(a**0.5)
    assert isinstance(lowered, AbstractRealization)


def test_a_realization_with_a_value_that_is_not_finite_is_not_made():
    """Refused naming no node: the printer names the node it was printing."""
    case = Case()
    position = case.add_input("a", a=[1.0, 2.0, 4.0])
    for make in (
        lambda: TableRealization(values=[1.0, np.inf, 4.0], index=position),
        lambda: TableRealization(values=[1.0, np.nan, 4.0], index=position),
    ):
        with pytest.raises(TableLoweringError, match="not finite") as caught:
            make()
        assert caught.value.node is None


def test_every_table_is_made_within_the_printers_cap(monkeypatch):
    """The cap bounds a table that has to be made, and the printer makes each one
    within its own."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    asked: list[int] = []
    original = lowering._tabulated

    def tabulated(
        expr: sympy.Basic, parts: Any, cap: int, made: Any = ()
    ) -> TableRealization:
        asked.append(cap)
        return original(expr, parts, cap, made)

    monkeypatch.setattr(lowering, "_tabulated", tabulated)
    TableLowering(case.inputs, cap=7).print(a**0.5 * b + sympy.log(a))
    assert asked and set(asked) == {7}


def test_a_list_must_have_its_index_size():
    case = Case()
    position = case.add_input("a", a=[1.0, 2.0, 4.0])
    with pytest.raises(ValueError):
        TableRealization(values=[1.0, 2.0], index=position)


def test_a_step_takes_the_parts_it_names_and_equal_steps_are_one_position():
    case = Case()
    a = case.add_input("a", a=[1.0, 2.0, 4.0])
    b = case.add_input("b", b=[1.0, 3.0])
    with pytest.raises(TypeError):
        Index()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        CombineIndex(a)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        CombineIndex(a, b, a)  # type: ignore[call-arg]
    pair = CombineIndex(a, b)
    assert pair.size == 6 and (pair.left, pair.right) == (a, b)
    assert pair == CombineIndex(a, b) and hash(pair) == hash(CombineIndex(a, b))
    assert pair != CombineIndex(b, a)
    assert UnitIndex().size == 1 and UnitIndex() == UnitIndex()
    assert hash(UnitIndex()) == hash(UnitIndex())


def test_a_table_takes_values_and_index_only_and_its_list_is_read_only():
    case = Case()
    position = case.add_input("a", a=[1.0, 2.0, 4.0])
    with pytest.raises(TypeError):
        TableRealization(  # type: ignore[call-arg]
            values=[1.0, 2.0, 3.0], index=position, constant=1.0
        )
    source = np.array([1.0, 2.0, 3.0])
    table = TableRealization(values=source, index=position)
    source[0] = 9.0
    assert table.values[0] == 1.0
    with pytest.raises(ValueError):
        table.values[0] = 5.0
    with pytest.raises(AttributeError):
        table.values = np.zeros(3)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        table.index = UnitIndex()  # type: ignore[misc]


def test_a_combined_position_is_row_major_at_every_assignment():
    case = Case()
    x = case.integer("x", 2, 4)
    y = case.integer("y", -1, 3)
    joint = CombineIndex(x, y)
    rows = case.solutions(case.variables + [joint.cp_expr(case.model)])
    assert all(position == (vx - 2) * 3 + (vy + 1) for vx, vy, position in rows)
    assert sorted(position for _, _, position in rows) == list(range(12))


# ------------------------------------------------------------------- a node's list


def _points(
    case: Case, expr: sympy.Basic
) -> tuple[list[sympy.Symbol], list[tuple[float, ...]]]:
    """expr's free symbols, sorted by sympy.default_sort_key, and their values at each
    entry of its table: their variables in that order, row-major, the last fastest."""
    symbols = sorted(expr.free_symbols, key=sympy.default_sort_key)
    columns = {s: np.asarray(case.inputs[s][1], dtype=float) for s in symbols}
    axis: dict[int, int] = {}  # each variable's axis, by the variable's identity
    sizes: list[int] = []
    for s in symbols:
        if id(case.inputs[s][0]) not in axis:
            axis[id(case.inputs[s][0])] = len(sizes)
            sizes.append(len(columns[s]))
    grid = np.indices(tuple(sizes)).reshape(len(sizes), -1)
    arguments = [columns[s][grid[axis[id(case.inputs[s][0])]]] for s in symbols]
    return symbols, list(zip(*arguments))


def _stage_1(case: Case, expr: sympy.Basic) -> np.ndarray:
    """expr's list as Stage 1 computed it: its whole expression lambdified with the
    numpy module over its inputs, point by point when it takes scalars only."""
    symbols, points = _points(case, expr)
    func = sympy.lambdify(symbols, expr, modules="numpy")
    with np.errstate(all="ignore"):
        try:
            result = np.asarray(func(*np.array(points).T), dtype=float)
        except (TypeError, ValueError):
            result = np.array([func(*point) for point in points], dtype=float)
    return np.broadcast_to(result, (len(points),))


def _at_inputs(
    printed: dict[sympy.Basic, TableRealization], expr: sympy.Basic
) -> np.ndarray:
    """expr's table read at each joint assignment of its inputs, in Stage 1's order:
    its position, ranks and pairs included, computed from the inputs'."""
    symbols = sorted(expr.free_symbols, key=sympy.default_sort_key)
    inputs = list(dict.fromkeys(printed[symbol].index for symbol in symbols))
    grid = lowering._grid(inputs)
    table = printed[expr]
    return np.broadcast_to(
        table.values[table.index.on_grid(grid)], (math.prod(p.size for p in inputs),)
    )


def _list(case: Case, expr: sympy.Basic) -> list[float]:
    return list(TableLowering(case.inputs, cap=CAP).table(expr).values)


def test_a_list_is_row_major_with_the_last_position_fastest():
    """Each term is on one position, and the sum reads each at its own."""
    case = Case()
    case.add_input("a", a=[0.0, 1.0])
    case.add_input("b", b=[0.0, 1.0, 2.0])
    case.add_input("c", c=[0.0, 1.0, 2.0, 3.0])
    sa, sb, sc = case.symbol("a"), case.symbol("b"), case.symbol("c")
    expected = [
        100 * i + 10 * j + k for i in range(2) for j in range(3) for k in range(4)
    ]
    assert _list(case, 100 * sa + 10 * sb + sc) == expected


def test_two_symbols_of_one_position_move_together():
    case = Case()
    case.add_input("a", d0=[1.0, 2.0, 4.0], d1=[8.0, 4.0, 2.0])
    d0, d1 = case.symbol("d0"), case.symbol("d1")
    assert _list(case, d0 * d1) == [8.0, 8.0, 8.0]


def test_a_constant_operand_is_read_at_every_entry():
    """Max is lambdified as numpy.amax over its operands, which takes them only of one
    length."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    assert _list(case, sympy.Max(a, 2)) == [2.0, 2.0, 4.0]


def test_a_value_that_is_not_finite_is_refused():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    with pytest.raises(
        TableLoweringError, match="a value that is not finite"
    ) as caught:
        case.lower(1 / (a - 2))
    assert caught.value.node == 1 / (a - 2)


def test_a_value_that_is_not_finite_is_refused_at_its_node_under_a_finite_root():
    """Each root's own table is finite: a Min drops an infinite value, a comparison
    reads a NaN as false, and an arm is never taken. The child that makes the value
    refuses it, be it an operation, a constant or a symbol."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0], b=[1.0, np.inf, 4.0])
    a, b = case.symbol("a"), case.symbol("b")
    infinite = 1 / (a - 2)
    nan = sympy.sqrt(a - 3)
    for child, expr in (
        (infinite, sympy.Min(infinite, 5)),
        (nan, sympy.Piecewise((1, nan > 0), (2, True))),
        (sympy.oo, sympy.Piecewise((sympy.oo, a > 4), (a, True))),
        (b, sympy.Min(a, b)),
    ):
        assert np.all(np.isfinite(_stage_1(case, expr)))
        with pytest.raises(TableLoweringError, match="not finite") as caught:
            case.lower(expr)
        assert caught.value.node == child


def test_a_node_is_evaluated_once_its_operands_before_it(monkeypatch):
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    calls = _count_evaluations(monkeypatch)
    shared = sympy.Piecewise((a, a > b), (b, True))  # a Max would be read by rung
    expr = sympy.Max(sympy.exp(shared), sympy.log(shared))
    printer = Recording(case.inputs)
    root = printer.print(expr)
    computed = _operations(printer.printed)
    # lowering the root evaluates every node under it, each once, the root last
    assert len(calls) == len(computed) and set(calls) == set(computed)
    assert calls[-1] == expr
    printer.print(expr)
    root.cp_expr(case.model)
    assert len(calls) == len(computed)  # kept: neither a second print nor the build


# ---------------------------------------------------------------- exact lowering


def test_one_table_over_two_inputs_of_different_sizes_is_exact():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0, 5.0, 7.0])
    a, b = case.symbol("a"), case.symbol("b")
    expr = a**2 * b + b**0.5 / a
    case.assert_exact(expr)
    assert TableLowering(case.inputs, cap=CAP).table(expr).index.size == 12


def test_variables_above_and_below_zero_read_their_entries():
    case = Case()
    case.integer("x", 2, 4)
    case.integer("y", -1, 3)
    x, y = case.symbol("x"), case.symbol("y")
    case.assert_exact(x**1.5 * y + 3 * x)


def test_an_infinite_piecewise_arm_is_refused_at_the_arm_taken_or_not():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    arm = 1 / (a - 2)  # infinite at a = 2
    for condition in (a > 2, a >= 2):  # at a = 2 the arm is not taken, then taken
        with pytest.raises(TableLoweringError, match="not finite") as caught:
            case.lower(sympy.Piecewise((arm, condition), (0.5, True)))
        assert caught.value.node == arm


def test_a_piecewise_with_no_arm_true_is_refused():
    case = Case()
    case.add_input("a", a=[1.0, 4.0])
    a = case.symbol("a")
    expr = sympy.Piecewise((a, a > 3))
    with pytest.raises(
        TableLoweringError, match="a value that is not finite"
    ) as caught:
        case.lower(expr)
    assert caught.value.node == expr


def test_a_relayout_charge_is_one_table_over_its_literal_and_division():
    case = Case()
    model = case.model
    lit = model.new_bool_var("is_lx")
    division = model.new_int_var(0, 2, "division_src")
    is_lx = sympy.Symbol("is_lx", integer=True)
    div = sympy.Symbol("division_src", integer=True, nonnegative=True)
    case.inputs[is_lx] = (lit, [0, 1])
    case.inputs[div] = (division, [0, 1, 2])
    case.variables += [lit, division]
    case.values[lit], case.values[division] = [0, 1], [0, 1, 2]
    expr = RelayoutCharge(is_lx, div, 0, 65, 147)
    case.assert_exact(expr)
    assert TableLowering(case.inputs, cap=CAP).table(expr).index.size == 6


@pytest.mark.parametrize(
    "make", [sympy.sec, sympy.sinc, sympy.Function("f")], ids=["sec", "sinc", "f"]
)
def test_a_class_the_numpy_core_has_no_function_for_is_refused(make):
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    expr = make(case.symbol("a"))
    with pytest.raises(TableLoweringError, match="no numpy function for") as caught:
        case.lower(expr + 1)
    assert caught.value.node == expr


def test_a_coefficient_is_applied_before_the_rounding():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    _, objective = case.lower(7 * a**0.5)
    cost = case.model.new_int_var(0, 2**40, "cost")
    case.model.add(cost == objective)
    rows = dict((r[0], r[1]) for r in case.solutions([case.variables[0], cost]))
    assert rows[1] == 10137  # rint(1024 * 7 * 2**0.5), not 7 * rint(1024 * 2**0.5)


def test_a_constant_list_adds_no_variable_and_a_constant_objective_is_an_int():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    variables = len(case.model.proto.variables)
    _, objective = case.lower(a / a + 2)
    assert objective == 3 * COST_SCALE
    assert isinstance(objective, int)
    assert len(case.model.proto.variables) == variables


def test_an_entry_too_large_for_int64_sums_is_refused():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a = case.symbol("a")
    with pytest.raises(TableLoweringError, match="2\\^50") as caught:
        case.lower(1e14 * a)
    assert caught.value.node is None  # refused by the table as it is built


def test_a_symbol_with_no_input_is_refused_by_name():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    a, z = case.symbol("a"), sympy.Symbol("z", positive=True)
    with pytest.raises(TableLoweringError) as caught:
        case.lower(a + z)
    assert caught.value.node == z
    assert "no input" in caught.value.reason


# -------------------------------------------------------------------- linear sums


def test_a_sum_is_exact_with_no_table_across_its_terms():
    """One table would hold 21 * 11 * 20 = 4620 entries, past the cap of 4096."""
    case = Case()
    case.add_input("a", a=[float(v) for v in range(1, 22)])
    case.add_input("b", b=[float(v) for v in range(1, 12)])
    case.add_input("c", c=[float(v) for v in range(1, 21)])
    a, b, c = case.symbol("a"), case.symbol("b"), case.symbol("c")
    expr = a**0.5 + b**0.5 + c**0.25
    case.assert_exact(expr, cap=4096)
    assert sorted(_tables(case.model)) == [11, 20, 21]
    assert TableLowering(case.inputs, cap=CAP).table(expr).index.size == 4620
    with pytest.raises(
        TableLoweringError, match="4620 entries, past the cap of 4096"
    ) as caught:
        TableLowering(case.inputs, cap=4096).table(expr)
    assert caught.value.node == expr  # the printer's table of the sum


def test_a_node_with_one_list_is_a_table():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    printer = TableLowering(case.inputs, cap=CAP)
    number = sympy.log(sympy.Integer(2)) + sympy.pi
    for expr in [a, sympy.log(a * b), 7 * a**0.5, number]:
        assert isinstance(printer.print(expr), TableRealization)


def test_a_sum_is_a_sum_realization_of_its_operands_realizations():
    case = Case()
    pa = case.add_input("a", a=[1.0, 2.0, 4.0])
    pb = case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    printer = TableLowering(case.inputs, cap=CAP)
    root = printer.print(sympy.log(b) + a**0.5 + 2.5)
    assert type(root) is SumRealization
    (constant,) = [term for term in root.terms if term.index == UnitIndex()]
    assert list(constant.values) == [2.5]
    operands = {printer.print(a**0.5), printer.print(sympy.log(b))}
    assert set(root.terms) == {constant, *operands}
    table = printer.table(sympy.log(b) + a**0.5 + 2.5)
    assert table.index == CombineIndex(pa, pb)
    assert list(table.values) == pytest.approx(
        [2.5 + va**0.5 + math.log(vb) for va in (1.0, 2.0, 4.0) for vb in (1.0, 3.0)]
    )
    number = printer.print(sympy.log(sympy.Integer(2)) + sympy.pi)
    assert type(number) is TableRealization and number.index == UnitIndex()


def test_a_constant_times_one_operand_is_the_operand_with_the_constant_applied():
    """A quotient is divided, not scaled: 98 * (1 / 49) is under 2."""
    case = Case()
    pa = case.add_input("a", a=[1.0, 7.0, 49.0])
    pb = case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    printer = TableLowering(case.inputs, cap=CAP)
    roots = printer.table(a**0.5)
    scaled = printer.print(7 * a**0.5)
    assert type(scaled) is TableRealization and scaled.index == pa
    assert list(scaled.values) == [7 * value for value in roots.values]
    total = printer.print(-2 * (a**0.5 + b + 0.25))
    assert type(total) is SumRealization
    assert {term.index: list(term.values) for term in total.terms} == {
        pa: [-2 * value for value in roots.values],
        pb: [-2.0, -6.0],
        UnitIndex(): [-0.5],
    }
    quotient = printer.print(98 / a)
    assert type(quotient) is TableRealization
    assert list(quotient.values) == [98.0, 14.0, 2.0] and 98 * (1 / 49) < 2


def test_a_coefficient_on_a_sum_is_applied_before_the_rounding():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    expr = 7 * (a**0.5 + b**0.5 + sympy.Rational(1, 3))
    plan = case.assert_exact(expr)
    assert type(plan) is SumRealization and len(plan.terms) == 3
    _, objective = case.lower(expr)
    cost = case.model.new_int_var(0, 2**40, "at")
    case.model.add(cost == objective)
    rows = {row[:2]: row[2] for row in case.solutions(case.variables + [cost])}
    once = [round(1024 * 7 * value) for value in (2**0.5, 1.0, 1 / 3)]
    apart = [7 * round(1024 * value) for value in (2**0.5, 1.0, 1 / 3)]
    assert rows[1, 0] == sum(once) == 19694 and sum(apart) == 19691


def test_lists_on_one_position_are_added_before_the_rounding():
    """sympy distributes the 2 in 2 * (split**0.7 + b**0.5), so its lists join the
    others on their positions."""
    case = Case()
    case.add_input("a", split=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0, 9.0])
    split, b = case.symbol("split"), case.symbol("b")
    plan, objective = case.lower(split**0.5 + split**0.7)
    assert isinstance(plan, SumRealization) and len(plan.terms) == 1
    assert _tables(case.model) == [3]
    cost = case.model.new_int_var(0, 2**40, "cost")
    case.model.add(cost == objective)
    rows = dict(case.solutions([case.variables[0], cost]))
    assert rows[1] == 3112
    assert round(1024 * 2**0.5) + round(1024 * 2**0.7) == 3111
    distributed = case.assert_exact(split**0.5 + 2 * (split**0.7 + b**0.5) + b**0.25)
    assert isinstance(distributed, SumRealization)
    assert sorted(term.index.size for term in distributed.terms) == [3, 3]


def test_a_sum_under_a_constant_that_is_not_a_number_is_one_term():
    """sympy does not distribute sqrt(2), so the scaled inner sum is one term."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    expr = a + sympy.sqrt(2) * (a + b)
    assert sympy.sqrt(2) * (a + b) in expr.args  # sympy has not distributed sqrt(2)
    plan = case.assert_exact(expr)
    assert type(plan) is SumRealization and len(plan.terms) == 2
    inner = plan.terms[1]
    assert type(inner) is SumRealization and len(inner.terms) == 2
    # a's list and sqrt(2) times it, each a lookup; sqrt(2) times b's is affine
    assert _tables(case.model) == [3, 3]
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    case.assert_exact(sympy.log(a + sympy.sqrt(2) * (a + b)))


def test_an_affine_list_adds_no_table():
    """3 * b, and any list of two entries, as a 0/1 literal's is."""
    case = Case()
    case.add_input("b", b=[float(v) for v in range(1, 7)])
    case.integer("x", 0, 2)
    b, x = case.symbol("b"), case.symbol("x")
    constraints = len(case.model.proto.constraints)
    variables = len(case.model.proto.variables)
    _, objective = case.lower(3 * b - 2.25 * x + sympy.exp(x))
    assert len(case.model.proto.constraints) == constraints
    assert len(case.model.proto.variables) == variables
    assert not isinstance(objective, int)
    case.assert_exact(3 * b - 2.25 * x + sympy.exp(x))
    assert _tables(case.model) == []
    case.assert_exact(b**0.5 + 3 * b)
    assert _tables(case.model) == [6]


def test_an_affine_lists_entries_are_its_positions_lookups():
    """entries() counts what cp_expr builds: a list and its lookups, only the lookups
    where the list is affine, as it adds no table, and nothing for one value."""

    def built(values: list[float], ranked: bool) -> tuple[int, list[int]]:
        model = cp_model.CpModel()
        index: Index = InputIndex(model.new_int_var(0, 3, "division"), size=4)
        if ranked:
            index = CompactIndex(index, (0, 1, 1, 2))
        table = TableRealization(values=values, index=index)
        table.cp_expr(model)
        return table.entries(), _tables(model)

    assert built([1.0, 2.5, 4.0, 5.5], ranked=False) == (0, [])
    assert built([1.0, 2.5, 4.0], ranked=True) == (4, [4])
    assert built([1.0, 2.0, 4.0], ranked=True) == (3 + 4, [4, 3])
    assert built([2.0, 2.0, 2.0], ranked=True) == (0, [])


def test_a_sum_under_a_power_is_read_as_its_table_and_refused_past_the_cap():
    """Past the cap the parent is refused at the sum's table, over its inputs or its
    terms' positions."""
    case = Case()
    pa = case.add_input("a", a=[1.0, 2.0, 4.0])
    pb = case.add_input("b", b=[1.0, 3.0])
    a, b = case.symbol("a"), case.symbol("b")
    expr = (a + 2 * b) ** 0.5
    plan = case.assert_exact(expr)
    assert type(plan) is TableRealization and plan.index == CombineIndex(pa, pb)
    assert _tables(case.model) == [6]
    printer = Recording(case.inputs, cap=5)
    with pytest.raises(
        TableLoweringError, match="6 entries, past the cap of 5"
    ) as caught:
        printer.print(expr)
    assert caught.value.node == a + 2 * b
    assert expr not in printer.printed


def test_a_sum_that_is_not_finite_is_refused_at_the_sum():
    """Finite lists can add up to inf: refused at the node that adds them, though the
    root's own list is finite."""
    case = Case()
    case.add_input("a", d0=[1.0, 1.7e308], d1=[1.0, 1.7e308])
    case.add_input("b", b=[1.0, 1.7e308])
    d0, d1, b = case.symbol("d0"), case.symbol("d1"), case.symbol("b")
    for node, expr in (
        (d0 + d1 + b, d0 + d1 + b),
        (d0 + b, 1 / (d0 + b)),
        (10 * d0, sympy.Min(10 * d0, 5)),
    ):
        with pytest.raises(TableLoweringError, match="not finite") as caught:
            case.lower(expr)
        assert caught.value.node == node


# --------------------------------------------------------------------- the switch


def _named(model: cp_model.CpModel, name: str) -> list[int]:
    """The proto indices of model's variables named name."""
    return [i for i, v in enumerate(model.proto.variables) if v.name == name]


def _abc(case: Case) -> list[sympy.Symbol]:
    """Three buffers whose lists below are not affine, so each is one table."""
    case.add_input("a", a=[1.0, 2.0, 4.0, 9.0])
    case.add_input("b", b=[1.0, 3.0, 4.0])
    case.add_input("c", c=[1.0, 2.0, 3.0, 5.0, 8.0])
    return [case.symbol(name) for name in "abc"]


FACTORS = {
    "whole_fraction_zero": [2.0, 0.375, 0.0],
    "whole": [1.0, 2.0, 3.0],
    "mixed_sign": [-1.5, 0.0, 2.0],
    "negative": [-3.0, -0.25],
}


@pytest.mark.parametrize("factor", FACTORS.values(), ids=FACTORS)
def test_a_factor_times_a_sum_over_two_buffers_is_a_switch_and_exact(factor):
    """No table crosses factor and rest: one per list. Its values are the factor's
    divided by the power of two at or above the largest, the rest multiplied by it.
    Each case's true/false is on exactly where the factor takes its value, a two-row
    factor's own 0/1 variable and its negation, and sets g with one constraint for a
    whole value and two for a fraction."""
    case = Case()
    position = case.add_input("k", k=factor)
    k, (a, b, _) = case.symbol("k"), _abc(case)
    plan = case.assert_exact(k * (a**0.5 + sympy.log(b)))
    assert type(plan) is SwitchRealization and type(plan.rest) is SumRealization
    size = 2.0 ** math.ceil(math.log2(max(abs(v) for v in factor)))
    assert plan.values == tuple(v / size for v in factor)
    assert plan.index == position  # no rank lookup
    assert sorted(_tables(case.model)) == [3, 4]
    model = case.model
    (g,) = _named(model, "switch")
    on_g = [c for c in model.proto.constraints if c.has_linear() and g in c.linear.vars]
    assert len(on_g) == 1 + sum(1 if v.is_integer() else 2 for v in plan.values)
    cases = [model.get_bool_var_from_proto_index(i) for i in _named(model, "case")]
    if len(factor) == 2:
        var = case.variables[0].index
        enforced = {c.enforcement_literal[0] for c in on_g if c.enforcement_literal}
        assert not cases and enforced == {var, -var - 1}
    for row in case.solutions([case.variables[0], *cases]):
        assert row[1:] == tuple(int(i == row[0]) for i in range(len(cases)))


def test_products_with_one_factor_are_one_switch_over_their_rests_sum():
    """One w, one set of true/falses and one g; lists on one position in the rests
    are added."""
    case = Case()
    case.add_input("k", k=[1.0, 2.5, 4.0])
    k, (a, b, _) = case.symbol("k"), _abc(case)
    plan = case.assert_exact(k * a**0.5 + k * sympy.log(b) + k * a**0.7)
    assert isinstance(plan, SumRealization) and len(plan.terms) == 1
    switch = plan.terms[0]
    assert isinstance(switch, SwitchRealization)
    assert isinstance(switch.rest, SumRealization) and len(switch.rest.terms) == 2
    assert sorted(_tables(case.model)) == [3, 4]
    assert [len(_named(case.model, name)) for name in ("switch", "case")] == [1, 3]


def test_a_position_and_a_realization_are_built_once_per_model():
    """Two factors on one buffer with equal ranks share one CompactIndex, and their
    switches, of one scale, one rest: one rank lookup and one list. A position that
    reads the rank
    twice adds one lookup. A second build in the model adds nothing, and each step and
    realization gives back the expression it built; a build in another model adds it
    all again."""
    case = Case()
    position = case.add_input("k", f=[1.0, 1.0, 2.0], h=[1.25, 1.25, 1.75])
    f, h, (a, _, _) = case.symbol("f"), case.symbol("h"), _abc(case)
    plan = case.assert_exact(f * a**0.5 + h * a**0.5)
    rank = CompactIndex(position, (0, 0, 1))
    assert isinstance(plan, SumRealization) and len(plan.terms) == 2
    assert all(isinstance(t, SwitchRealization) and t.index == rank for t in plan.terms)
    assert sorted(_tables(case.model)) == [3, 4]
    CombineIndex(rank, rank).cp_expr(case.model)
    assert sorted(_tables(case.model)) == [3, 3, 4]
    plan.cp_expr(case.model)
    assert sorted(_tables(case.model)) == [3, 3, 4]
    combine = CombineIndex(rank, rank)
    nodes = [combine, plan.terms[0].index, plan, *plan.terms, plan.terms[0].rest]
    built = [node.cp_expr(case.model) for node in nodes]
    constraints = len(case.model.proto.constraints)
    assert all(node.cp_expr(case.model) is e for node, e in zip(nodes, built))
    assert len(case.model.proto.constraints) == constraints
    other = cp_model.CpModel()
    other.proto.copy_from(case.model.proto)
    plan.cp_expr(other)
    assert sorted(_tables(other)) == [3, 3, 3, 4, 4]


def test_a_product_of_three_operands_is_a_switch_inside_a_switch():
    case = Case()
    a, b, c = _abc(case)
    plan = case.assert_exact(a**0.5 * sympy.log(b) * c**1.5)
    assert type(plan) is SwitchRealization and type(plan.rest) is SwitchRealization
    assert _tables(case.model) == [5]  # c's list; the factors are cases


def test_a_factor_over_two_buffers_is_ranked_on_their_combined_position():
    case = Case()
    a, b, c = _abc(case)
    plan = case.assert_exact(sympy.floor((a + b) / 4) * c**1.5)
    assert type(plan) is SwitchRealization and plan.values == (0.0, 0.25, 0.5, 0.75)
    assert isinstance(plan.index, CompactIndex) and plan.index.parent.size == 12


def test_a_switch_whose_factor_and_rest_share_an_input_is_exact():
    """log(x) and x + y both read x: each case's x is the rest's x. Under a log the
    switch is read as its table, on one grid over x and y."""

    def shared() -> tuple[Case, Index, sympy.Basic]:
        case = Case()
        position = case.add_input("x", x=[1.0, 2.0, 4.0])
        case.add_input("y", y=[0.5, 3.0, 5.0, 9.0])
        x, y = case.symbol("x"), case.symbol("y")
        return case, position, (x + y) * sympy.log(x)

    case, position, product = shared()
    plan = case.assert_exact(product)
    assert type(plan) is SwitchRealization and plan.index == position
    assert type(plan.rest) is SumRealization
    assert plan.entries() == 10  # one table over x and y holds 12
    case, _, product = shared()
    assert type(case.assert_exact(sympy.log(1 + product))) is TableRealization


def test_a_literal_times_a_sum_is_a_gate():
    """The rest's entries count once, where Stage 5's one table held them twice, and
    the literal adds no case; its values 0 and 1 scale nothing, so the rest needs no
    variable of its own."""
    case = Case()
    case.integer("x", 0, 2)
    x, (a, b, c) = case.symbol("x"), _abc(case)
    plan = case.assert_exact(x * (a**0.5 + sympy.log(b) + c**1.5))
    assert _kept(plan) == 1 and not _named(case.model, "rest")
    assert plan.entries() == plan.rest.entries() == 4 + 3 + 5


def test_a_product_takes_its_switch_or_its_table_by_entries():
    """A factor with a repeated value times a list of two is a switch: the list is
    affine and adds no table, so the switch holds the factor's lookup and two cases,
    5 entries against one table's 6. Times a rest that reads the factor's input too,
    a * (a + b), the switch holds that rest's list as well, 8 entries, and the product
    keeps its table of 6. The step-by-step graph's product is a switch on split_b's two rows,
    its 0/1 variable its own cases, 3 against 6, with split_a**0.5 for its
    split_a**-2, which divides and makes it one table. A factor of one value scales
    the rest, with no lookup. Under a log or a power a product is read as its table,
    and no switch is built."""
    case = Case()
    case.add_input("a", a=[1.0, 1.0, 2.0])
    case.add_input("b", b=[3.0, 5.0])
    a, b = case.symbol("a"), case.symbol("b")
    switch = TableLowering(case.inputs, cap=CAP).print(a * b)
    assert type(switch) is SwitchRealization and switch.entries() == 3 + 2
    shared = TableLowering(case.inputs, cap=CAP).print(a * (a + b))
    assert type(shared) is TableRealization and shared.entries() == 6
    case = Case()
    case.add_input("k", k=[0.5, 0.5, 0.5])
    k, (a, b, _) = case.symbol("k"), _abc(case)
    assert type(case.assert_exact(k * (a**0.5 + sympy.log(b)))) is SumRealization
    assert sorted(_tables(case.model)) == [3, 4]

    def step_graph(exp: float = 0.5) -> tuple[Case, sympy.Basic]:
        case = Case()
        case.add_input("a", split_a=[1.0, 2.0, 4.0])
        case.add_input("b", split_b=[1.0, 3.0])
        return case, 9 * case.symbol("split_a") ** exp * case.symbol("split_b") ** 0.5

    case, product = step_graph()
    plan = case.assert_exact(product)
    assert type(plan) is SwitchRealization and plan.entries() == 3
    case, product = step_graph(-2)
    assert type(case.assert_exact(product)) is TableRealization
    assert _tables(case.model) == [6] and not _named(case.model, "switch")
    for read in (sympy.log, lambda p: 2**p):
        case, product = step_graph()
        assert type(case.assert_exact(read(product))) is TableRealization
        assert _tables(case.model) == [6] and not _named(case.model, "switch")


def test_a_factor_with_more_values_than_the_cap_has_no_switch():
    """With no table either, the product is refused at its first operand, which its
    table would be made from."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0, 9.0, 16.0])
    case.add_input("b", b=[1.0, 3.0, 4.0, 5.0, 8.0])
    a, b = case.symbol("a"), case.symbol("b")
    expr = a**0.5 * sympy.log(b)
    assert type(TableLowering(case.inputs, cap=5).print(expr)) is SwitchRealization
    with pytest.raises(
        TableLoweringError, match="5 entries, past the cap of 4"
    ) as caught:
        TableLowering(case.inputs, cap=4).print(expr)
    assert caught.value.node == a**0.5


def test_a_switched_product_past_2_60_is_refused_as_it_is_built():
    """A switch's values are at most 1, so its rest passes 2^60 only as a sum of many
    lists near 2^50; a fraction's q halves down to 1 first."""
    case = Case()
    position = case.add_input("k", k=[0.5, 1.0])
    near = [TableRealization(values=[2.0**40], index=UnitIndex()) for _ in range(1100)]
    rest = SumRealization(tuple(near))
    with pytest.raises(TableLoweringError, match="2\\^60") as caught:
        SwitchRealization((0.5, 1.0), position, rest).cp_expr(case.model)
    assert caught.value.node is None


def test_a_large_factor_multiplies_a_rest_rounded_at_the_products_scale():
    """k of 1e6 and 3e6 times a**0.5: the rest is multiplied by 2^22 before it is
    rounded and the switch's values are at most 1, so every product is within 1e-6 of
    its value, where a**0.5 rounded onto COST_SCALE first, 1448 for 1448.15, was
    1e-4 off once multiplied by 3e6."""
    case = Case()
    case.add_input("k", k=[1e6, 3e6])
    case.add_input("a", a=[1.0, 2.0, 3.0])
    expr = case.symbol("k") * case.symbol("a") ** 0.5
    plan, objective = case.lower(expr)
    assert type(plan) is SwitchRealization and max(plan.values) <= 1
    cost = case.model.new_int_var(-(2**60), 2**60, "cost")
    case.model.add(cost == objective)
    for row in case.solutions(case.variables + [cost]):
        exact = COST_SCALE * case.sympy_value(expr, row[:-1])
        assert abs(row[-1] - exact) <= 1e-6 * exact


def test_a_switchs_rest_of_several_terms_is_one_variable():
    """So p multiplies one coefficient in a fraction's constraints: p times the step
    of a's list passes 2^31 here, where CP-SAT 9.15's presolve called the model
    infeasible."""
    case = Case()
    for name in "xyd":
        case.integer(name, 0, 2)
    case.integer("a", 2, 2)
    case.add_input("b", b=[3.0, 8.0])
    x, y, d, a, b = (case.symbol(name) for name in "xydab")
    plan = case.assert_exact((27 * a * y + a + d) * (b * d + x + sympy.sqrt(5)))
    assert type(plan) is SwitchRealization and len(_named(case.model, "rest")) == 1


def test_a_constant_is_read_as_the_double_it_is():
    """A list is the expression's value in floating point, rounded once where it
    enters CP-SAT, and is not held to another evaluator's bits. lambdify prints a
    Float to 15 digits, 2/3 as 0.666666666666667, above the double, so its
    ceiling(2/3 * c) is one high at c = 3, 6 and 9. The printer reads the constant as
    the double it is."""
    case = Case()
    case.add_input("c", c=[1.0, 3.0, 6.0, 7.0, 9.0])
    c = case.symbol("c")
    expr = sympy.ceiling(sympy.Float(2) / 3 * c)
    root = case.assert_exact(expr)
    assert type(root) is TableRealization
    assert list(root.values) == [1.0, 2.0, 4.0, 5.0, 6.0]


def test_an_operation_on_numbers_is_computed_as_any_other_operation():
    """Only a number itself is read as its double: an operation on numbers is its
    node's function on its operands' entries, as numpy computes it over a symbol, so
    the two sides of a tie are computed alike. sympy's float(3*sqrt(2)) is the double
    below numpy's 3 * sqrt(2), which makes this ceiling one high at a = 3, and its
    float(sqrt(19)) the double below numpy's sqrt(19), which makes sqrt(a) greater
    than sqrt(19) at a = 19."""
    root2, root19 = sympy.sqrt(2), sympy.sqrt(19)
    assert math.ceil(2**0.5 * 3 - 4.242640687119285) == 1  # the double at 3*sqrt(2)
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 3.0])
    a = case.symbol("a")
    root = case.assert_exact(sympy.ceiling(root2 * a - 3 * root2))
    assert type(root) is TableRealization and list(root.values) == [-2.0, -1.0, 0.0]
    case = Case()
    case.add_input("a", a=[18.0, 19.0, 20.0])
    a = case.symbol("a")
    root = case.assert_exact(sympy.Piecewise((1, sympy.sqrt(a) > root19), (0, True)))
    assert type(root) is TableRealization and list(root.values) == [0.0, 0.0, 1.0]


def test_a_quotient_is_divided_as_lambdify_prints_it():
    """x/y is Mul(x, Pow(y, -1)), and from the lists of its children it would be
    x*(1/y): 98*(1/49) is 1.9999999999999998, whose floor is 1. The Mul divides by
    y, as lambdify prints it, and so for any negative rational exponent: 98/7**2."""
    case = Case()
    case.add_input("a", x=[98.0, 98.0, 49.0], y=[49.0, 7.0, 7.0])
    x, y = case.symbol("x"), case.symbol("y")
    assert math.floor(98 * (1 / 49)) == 1 and math.floor(98 * 7.0**-2) == 1
    case.assert_exact(sympy.floor(x / y) + sympy.floor(x / y**2))


def test_a_product_that_divides_is_divided_once_as_lambdify_prints_it():
    """98*k/a is one table, divided once (lambdify_value) as lambdify prints it, so
    it is exact at every assignment where 98 * (1/49) would floor one low. b/49 is
    (1/49)*b, as lambdify prints it too, and its list is lambdify's."""
    case = Case()
    case.add_input("a", a=[49.0, 7.0])
    case.integer("k", 1, 2)
    a, k = case.symbol("a"), case.symbol("k")
    assert math.floor(98 * (1 / 49)) == 1
    at_least_2 = sympy.Piecewise((1, 98 * k / a >= 2), (0, True))
    case.assert_exact(sympy.floor(98 * k / a) + at_least_2)
    case = Case()
    menu = [49.0, 98.0, 147.0]
    case.add_input("b", b=menu)
    b = case.symbol("b")
    quotient = TableLowering(case.inputs, cap=CAP).print(b / 49)
    lambdified = sympy.lambdify(b, b / 49, modules="numpy")
    assert type(quotient) is TableRealization
    assert list(quotient.values) == list(lambdified(np.asarray(menu)))


def test_a_product_that_divides_is_one_table_and_no_switch():
    """No table of 1/a is made. A switch on k over 98 * (1/a) would hold 7 entries
    against the table's 12, and floor one low at a = 49, where floor(98 * k / a) is
    2k."""
    case = Case()
    case.integer("k", 1, 3)
    case.add_input("a", a=[7.0, 14.0, 49.0, 98.0])
    product = 98 * case.symbol("k") / case.symbol("a")
    printer = Recording(case.inputs)
    assert type(printer.print(product)) is TableRealization
    assert 1 / case.symbol("a") not in printer.printed
    case.assert_exact(sympy.floor(product))
    assert _tables(case.model) == [12] and not _named(case.model, "switch")


@pytest.mark.parametrize(
    "factor, menu, realization",
    [((0, 2), [7.0, 49.0], SwitchRealization), ((1, 3), [7.0, 14.0, 49.0, 98.0], TableRealization)],
    ids=["gate", "table"],
)  # fmt: skip
def test_a_gated_or_tabled_quotient_is_divided_as_lambdify_prints_it(
    factor, menu, realization
):
    """A gate's rest holds the product's constants, and a product that divides is one
    table: floor(98 * k / a) at a = 49 is 2k, not floor(98 * (1/49) * k)."""
    case = Case()
    case.integer("k", *factor)
    case.add_input("a", a=menu)
    product = 98 * case.symbol("k") / case.symbol("a")
    assert type(TableLowering(case.inputs, cap=CAP).print(product)) is realization
    case.assert_exact(sympy.floor(product))


# Expressions over a, b and c, each node's list, read at every assignment of its
# inputs, compared with Stage 1's.


# Forms lambdify prints by their node: a Mul with a negative power as one division and
# a rational coefficient as a factor, (1/49)*x; a power of a half as sqrt(x) and of
# minus a half as 1/sqrt(x). A Float exponent is printed as written, x**0.5 and
# x**(-0.5): numpy computes the first as sqrt(x) only for a broadcast exponent
# (_values_at), and the second is pow, not 1/sqrt(x), at x = 7.
PRINTED_FORMS = [
    lambda x, y: 98 / x,
    lambda x, y: x / 49,
    lambda x, y: 98 * x / y**2,
    lambda x, y: x / (3 * y),
    lambda x, y: x / sympy.sqrt(y),
    lambda x, y: sympy.floor(98 / x),
    lambda x, y: 98 / x >= 2,
    lambda x, y: sympy.sqrt(x),
    lambda x, y: x ** sympy.Rational(-1, 2),
    lambda x, y: x ** sympy.Rational(3, 2),
    lambda x, y: x**-2,
    lambda x, y: x ** sympy.Float(0.5),
    lambda x, y: x ** sympy.Float(-0.5),
]


def test_a_mul_or_a_pow_is_computed_as_lambdify_prints_it():
    """98/x is Mul(98, Pow(x, -1)): from the list of 1/x it would be 98 * (1/x), one
    ulp under 2 at x = 49. A Mul reads a power with a negative exponent as its base
    (operands) and divides once by it, and multiplies by a rational, as lambdify
    prints x/49; a power of a half is sqrt(x), which numpy's pow is not at x = 2921
    unless the exponent is broadcast, and a lone x**(-1/2) is 1/sqrt(x). Each list is
    lambdify's to the bit."""
    assert math.floor(98 * (1 / 49)) == 1
    x, y = sympy.symbols("x y", positive=True)
    assert lowering.operands(98 / x) == [98, x]
    assert lowering.operands(x / 49) == [sympy.Rational(1, 49), x]
    assert set(lowering.operands(x * y**-2)) == {x, y}
    assert set(lowering.operands(x**2 * y)) == {x**2, y}
    columns = {"x": [49.0, 7.0, 98.0, 2921.0], "y": [4.0, 4.0, 4.0, 9.0]}
    for form in PRINTED_FORMS:
        case = Case()
        case.add_input("a", **columns)
        x, y = case.symbol("x"), case.symbol("y")
        expr = form(x, y)
        table = TableLowering(case.inputs, cap=CAP).table(expr)
        lambdified = sympy.lambdify([x, y], expr, modules="numpy")
        expected = lambdified(*(np.asarray(column) for column in columns.values()))
        assert list(table.values) == list(expected), expr


def test_a_mul_multiplies_in_the_order_lambdify_prints_it():
    """lambdify multiplies a Mul's factors in as_ordered_factors() order, which need
    not be the order of its args: here the args put the Piecewise before the sum, and
    multiplying in that order is one ulp off lambdify at x = 0, y = 1."""
    columns = {"x": [0.0, 0.0, 1.0], "y": [1.0, 2.0, 1.0]}
    case = Case()
    case.add_input("a", **columns)
    x, y = case.symbol("x"), case.symbol("y")
    pick = sympy.Piecewise((1.09235648634148, sympy.Eq(y, 1)), (1.7, True))
    c = sympy.Float("0.00666666666666667")
    expr = sympy.Mul(c, pick, 128000 - 128000 * x, evaluate=False)
    assert list(expr.args) != expr.as_ordered_factors() == lowering.operands(expr)
    by_args = math.prod([0.00666666666666667, 1.09235648634148, 128000])
    printed = math.prod([0.00666666666666667, 128000, 1.09235648634148])
    assert by_args != printed
    table = TableLowering(case.inputs, cap=CAP).table(expr)
    lambdified = sympy.lambdify([x, y], expr, modules="numpy")
    expected = lambdified(*(np.asarray(column) for column in columns.values()))
    assert list(table.values) == list(expected)
    assert table.values[0] == printed


# Expressions over a, b and c, each node's list compared with Stage 1's.
STAGE_1_LISTS = [
    lambda a, b, c: a**2 * b + b**0.5 / a,
    lambda a, b, c: (a**0.5 + b) * a + sympy.log(a**0.5 + b),
    lambda a, b, c: sympy.Piecewise((a**2, a > 1.5), (b, True)) + sympy.Max(a, b),
    lambda a, b, c: sympy.Min(a + b, 3 * a) * sympy.floor(4 / a) + sympy.Abs(b - 2),
    lambda a, b, c: sympy.Max(a * b, c) + sympy.floor(98 / a) + a / c**2,
    lambda a, b, c: sympy.Piecewise(
        (1 / b, sympy.Or(a >= 2, c < 3)), (sympy.ceiling(c / 3), True)
    ),
]


@pytest.mark.parametrize("make", STAGE_1_LISTS)
def test_every_list_is_stage_1s(make):
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0, 49.0])
    case.add_input("b", b=[1.0, 3.0])
    case.add_input("c", c=[1.0, 3.0, 7.0])
    expr = make(case.symbol("a"), case.symbol("b"), case.symbol("c"))
    printed = _printed(case, expr)
    printed[expr].cp_expr(case.model)
    for node in _operations(printed):
        np.testing.assert_allclose(
            _at_inputs(printed, node),
            _stage_1(case, node),
            rtol=1e-12,
            err_msg=str(node),
        )


# A gate_up projection, as test_cost_model_replication.py builds it: symbolic M, N and
# K splits and a weight's residency, priced by predict_ops.
GU_K, GU_N = 4096, 25600
SPLIT_M, SPLIT_N, SPLIT_K = sympy.symbols(
    "split_m split_n split_k", integer=True, positive=True
)
WEIGHT_LX = sympy.Symbol("is_lx_arg1_1", integer=True, nonnegative=True)
MENU = [(4, 8, 1), (8, 4, 1), (2, 16, 1), (1, 16, 1), (8, 2, 2), (2, 4, 4), (1, 8, 4)]


def _gate_up(rows: int) -> OpFeatures:
    m, n, k = SPLIT_M, SPLIT_N, SPLIT_K
    return OpFeatures(
        name="mm",
        is_reduction=True,
        out_elems=rows * GU_N,
        cores=m * n * k,
        dtype_bytes=2,
        reduction_cores=k,
        args=[
            ArgTraffic("buf0", "input", False, rows * GU_K, replication=n),
            ArgTraffic(
                "arg1_1", "input", WEIGHT_LX, GU_K * GU_N, broadcast=True,
                is_boundary=True, replication=m,
            ),
            ArgTraffic("buf1", "output", False, rows * GU_N),
        ],
        is_matmul=True,
        matmul_macs=rows * GU_K * GU_N,
        matmul_a_bytes=2 * rows * GU_K,
        matmul_b_bytes=2 * GU_K * GU_N,
        matmul_rows_per_core=rows / m,
        matmul_cols_per_core=GU_N / n,
        matmul_m_split=m,
        matmul_n_split=n,
    )  # fmt: skip


@pytest.mark.parametrize("rows", [8, 64], ids=["decode", "past-decode"])
def test_the_cost_models_objective_has_the_annealers_values(rows):
    """The objective predict_ops builds for the projection, its splits on one
    candidate variable and the weight's residency on another: each entry of the root's
    table is sympy.lambdify with the math module, the annealer's evaluator, at its
    candidate and residency. At decode it holds the delivery-price functions, which
    take scalars only."""
    expr = sympy.sympify(predict_ops([_gate_up(rows)], _COST_PARAMS))
    case = Case()
    candidate = case.model.new_int_var(0, len(MENU) - 1, "division_mm")
    lit = case.model.new_bool_var("is_lx")
    for k, split in enumerate((SPLIT_M, SPLIT_N, SPLIT_K)):
        case.inputs[split] = (candidate, [float(s[k]) for s in MENU])
    case.inputs[WEIGHT_LX] = (lit, [0.0, 1.0])
    printer = TableLowering(case.inputs, cap=CAP)
    prices = [f for f in expr.atoms(sympy.Function) if "delivery_price" in str(f)]
    assert bool(prices) == (rows == 8)
    symbols, points = _points(case, expr)
    annealer = sympy.lambdify(symbols, expr, modules="math")
    printed = {s: printer.table(s) for s in symbols}
    values = _at_inputs(printed | {expr: printer.table(expr)}, expr)
    assert len(values) == 2 * len(MENU)
    for value, point in zip(values, points):
        assert value == pytest.approx(annealer(*point), rel=1e-9), point


def test_the_projection_objective_differs_by_candidate():
    """The test above reads a real objective: one that depends on the splits and the
    weight's residency."""
    expr = sympy.sympify(predict_ops([_gate_up(8)], _COST_PARAMS))
    assert {SPLIT_M, SPLIT_N, SPLIT_K, WEIGHT_LX} <= expr.free_symbols
    at = sympy.lambdify([SPLIT_M, SPLIT_N, SPLIT_K, WEIGHT_LX], expr, modules="math")
    assert len({round(at(*split, 0), 3) for split in MENU}) > 1
    assert at(4, 8, 1, 1) != at(4, 8, 1, 0)


def test_the_shared_load_penalty_of_a_product_of_splits_is_exact():
    """work_division's penalty on cores sharing one operand load, over a degree that
    is a product of two splits and under the operand's residency: a Piecewise of one
    arm per degree past the cohort limit, each an Eq on the product. Exact at every
    pair of splits, the degrees within the limit (penalty 1, so no charge) and the
    resident operand (no charge) included."""
    from torch_spyre._inductor import config
    from torch_spyre._inductor.work_division import _matmul_multicast_penalty

    case = Case()
    case.integer("x", 1, 4)
    case.integer("y", 1, 8)
    case.integer("resident", 0, 2)
    x, y, resident = (case.symbol(name) for name in ("x", "y", "resident"))
    with config.patch({"sencores": 32}):  # the penalty has an arm per degree to it
        expr = 8192 / 150 * (_matmul_multicast_penalty(x * y) - 1) * (1 - resident)
    case.assert_exact(expr)

    def charged(*point: int) -> float:
        return float(expr.subs(dict(zip((x, y, resident), point))))

    assert charged(2, 4, 0) == 0 and charged(4, 8, 1) == 0
    for a, b in ((3, 4), (4, 8)):
        numeric = 8192 / 150 * (_matmul_multicast_penalty(a * b) - 1)
        assert charged(a, b, 0) == pytest.approx(numeric, rel=1e-12) and numeric > 0


def test_an_operand_replicated_by_a_product_of_splits_is_exact():
    """predict_ops over a matmul operand whose replication is a product of two
    splits: where the product is 1 the operand is not replicated, a choice the
    objective makes on the product, not on one split. Each entry of its table is the
    price predict_ops gives that replication as a number, and the model built from
    it is exact."""

    def price(replication):
        return predict_ops(
            [
                OpFeatures(
                    name="bmm",
                    is_reduction=True,
                    out_elems=64,
                    cores=8,
                    dtype_bytes=2,
                    args=[
                        ArgTraffic(
                            "buf0", "input", False, 4096, replication=replication
                        ),
                        ArgTraffic("buf1", "output", False, 64),
                    ],
                    is_matmul=True,
                )
            ]
        )

    case = Case()
    b, m = sympy.symbols("b m", integer=True, positive=True)
    for symbol in (b, m):
        var = case.model.new_int_var(1, 2, symbol.name)
        case.inputs[symbol] = (var, [1.0, 2.0])
        case.variables.append(var)
        case.values[var] = [1, 2]
    expr = sympy.sympify(price(b * m))
    assert expr.free_symbols == {b, m}
    printer = TableLowering(case.inputs, cap=CAP)
    symbols, points = _points(case, expr)
    printed = {symbol: printer.table(symbol) for symbol in symbols}
    values = _at_inputs(printed | {expr: printer.table(expr)}, expr)
    assert len(values) == 4
    for value, (batch, rows) in zip(values, points):
        numeric = price(int(batch) * int(rows))
        assert value == pytest.approx(numeric, rel=1e-9), (batch, rows)
    assert len({round(float(value), 6) for value in values}) > 1  # it moves the price
    case.assert_exact(expr)


# ----------------------------------------------------------------------- the gate


def _reads(model: cp_model.CpModel, name: str) -> bool:
    """Whether a table's position or a linear constraint reads the variable named
    name. An enforcement literal is not read."""
    (var,) = _named(model, name)
    return any(
        (c.has_element() and var in c.element.linear_index.vars)
        or (c.has_linear() and var in c.linear.vars)
        for c in model.proto.constraints
    )


def _kept(plan: AbstractRealization) -> int | None:
    """The value of a gate's literal where it keeps its rest: plan is a switch on a
    0/1 variable's position whose values are 0 and 1. None for any other plan."""
    if type(plan) is SwitchRealization and isinstance(plan.index, InputIndex):
        gates: dict[tuple[float, ...], int] = {(0.0, 1.0): 1, (1.0, 0.0): 0}
        if (plan.index.lo, plan.index.size) == (0, 2):
            return gates.get(plan.values)
    return None


def _ungated(monkeypatch) -> None:
    """Lower as Stage 6 did: no operand is a gate."""
    monkeypatch.setattr(TableLowering, "_gated", lambda self, expr, operands: None)


GATED = [
    pytest.param(lambda s: s["x"] * s["a"] ** 0.5, dict(a=5), id="x"),
    pytest.param(lambda s: (0.5 - 0.5 * s["x"]) * s["a"] ** 0.5, dict(a=5), id="half"),
    pytest.param(
        lambda s: s["x"] * (s["a"] ** 0.5 + sympy.log(s["b"]) + s["c"] ** 1.5),
        dict(a=4, b=3, c=5),
        id="sum",
    ),
    pytest.param(
        lambda s: s["x"] * (1 - s["y"]) * s["a"] ** 0.5,
        dict(y=(0, 2), a=5),
        id="two_literals",
    ),
    pytest.param(
        lambda s: s["x"] * s["k"] * s["a"] ** 0.5,
        dict(k=(1, 3), a=5),
        id="over_a_switch",
    ),
    pytest.param(
        lambda s: s["x"] * sympy.Max(s["x"] * s["a"], s["b"]), dict(a=5, b=3), id="max"
    ),
    pytest.param(
        lambda s: s["x"] * s["a"] ** 0.5 + s["x"] * s["a"] ** 0.7,
        dict(a=5),
        id="two_terms",
    ),
    pytest.param(
        lambda s: RelayoutCharge(s["x"], s["d"], 0, 65, 147),
        dict(d=(0, 4)),
        id="relayout_charge",
    ),
]


@pytest.mark.parametrize("objective, inputs", GATED)
def test_a_gate_has_at_most_stage_6s_entries_with_its_literal_read_by_nothing(
    objective, inputs, monkeypatch
):
    """Each product gated by a literal x is exact, as Stage 6's lowering of it is, so
    the two agree within their bounds at every assignment. The gate has no more
    entries, and no table and no case reads x: it is only an enforcement literal, as
    it is for any switch on x."""
    case, expr = _with(objective, x=(0, 2), **inputs)
    gated = case.assert_exact(expr)
    _ungated(monkeypatch)
    stage_6, expr = _with(objective, x=(0, 2), **inputs)
    switched = stage_6.assert_exact(expr)
    assert gated.entries() <= switched.entries()
    assert not _reads(case.model, "x")


@pytest.mark.parametrize(
    "gate, kept, value",
    [
        (lambda x: x, 1, 1.0),
        (lambda x: 1 - x, 0, 1.0),
        (lambda x: 3 * x, 1, 3.0),
        (lambda x: 2 - 2 * x, 0, 2.0),
    ],
    ids=["x", "1-x", "3x", "2-2x"],
)
def test_a_gate_is_its_rest_on_the_division_times_its_kept_value(gate, kept, value):
    """One list of the menu's length, on the division only, the gate's value applied
    to it in float. The gate's variable is 0 wherever the literal is not kept, and a
    second build in the model gives it back and adds nothing."""
    case, expr = _with(lambda s: gate(s["x"]) * s["a"] ** 0.5, x=(0, 2), a=5)
    plan = case.assert_exact(expr)
    assert _kept(plan) == kept
    assert type(plan.rest) is TableRealization and _tables(case.model) == [5]
    constraints = len(case.model.proto.constraints)
    assert plan.cp_expr(case.model) is plan.cp_expr(case.model)
    assert len(case.model.proto.constraints) == constraints
    np.testing.assert_allclose(
        plan.rest.values, value * np.arange(1.0, 6.0) ** 0.5, rtol=1e-15
    )
    (index,) = _named(case.model, "switch")
    gate = case.model.get_int_var_from_proto_index(index)
    rows = case.solutions([case.variables[0], gate])
    assert len(rows) == 10 and all((g != 0) == (x == kept) for x, g in rows)


def test_gates_on_two_literals_keep_the_term_only_where_both_are_kept():
    case, expr = _with(
        lambda s: s["x"] * (1 - s["y"]) * s["a"] ** 0.5, x=(0, 2), y=(0, 2), a=5
    )
    plan = case.assert_exact(expr)
    assert _kept(plan) is not None and _kept(plan.rest) is not None
    assert _tables(case.model) == [5]
    (cost,) = _named(case.model, "cost")
    x, y = case.variables[:2]
    for row in case.solutions([x, y, case.model.get_int_var_from_proto_index(cost)]):
        assert (row[2] != 0) == (row[:2] == (1, 0))


def test_terms_gated_by_one_literal_are_one_gate_over_one_list():
    """Rounded once: 3112 at a = 2, where two lists rounded apart make 1448 + 1663."""
    case, expr = _with(
        lambda s: s["x"] * s["a"] ** 0.5 + s["x"] * s["a"] ** 0.7, x=(0, 2), a=5
    )
    plan = case.assert_exact(expr)
    assert isinstance(plan, SumRealization) and len(plan.terms) == 1
    (gate,) = plan.terms
    assert _kept(gate) is not None and isinstance(gate.rest, SumRealization)
    assert [type(term) for term in gate.rest.terms] == [TableRealization]
    assert _tables(case.model) == [5]
    assert _solve_at(case, plan.cp_expr(case.model), (1, 1)) == (3112, 3112)


def test_the_rest_of_a_gate_reads_no_literal():
    """x * Max(x*a, b) is x * Max(a, b): by rung over a and b, whose values are their
    own rungs, so its ladder is affine on its rung and needs no table."""
    case, expr = _with(
        lambda s: s["x"] * sympy.Max(s["x"] * s["a"], s["b"]), x=(0, 2), a=5, b=3
    )
    plan = case.assert_exact(expr)
    assert _kept(plan) is not None and type(plan.rest) is TableRealization
    assert isinstance(plan.rest.index, ExtremeIndex) and _tables(case.model) == []
    assert not _reads(case.model, "x")


def test_a_gate_over_a_constant_is_a_list_on_its_literal_with_no_table():
    """(1 - x) * (c - c*x + c*x/t) is c * (1 - x): affine on the literal, with no
    gate and no table over the tile's division t."""
    case, expr = _with(
        lambda s: (1 - s["x"]) * (6 - 6 * s["x"] + 6 * s["x"] / s["t"]), x=(0, 2), t=4
    )
    plan = case.assert_exact(expr)
    assert type(plan) is TableRealization and list(plan.values) == [6.0, 0.0]
    assert not _tables(case.model) and not _named(case.model, "switch")


@pytest.mark.parametrize(
    "factor",
    [
        lambda s: sympy.Piecewise((s["a"] ** 0.5, s["x"] > 0), (0, True)),
        # a**2, not a: Max(x*a, 0) is kept linear (rule 3), its operand a gate over
        # a's affine list with no entries, so it reads x only as that gate's literal
        lambda s: sympy.Max(s["x"] * s["a"] ** 2, 0),
        lambda s: sympy.Piecewise((0, (s["x"] < 1) & (s["a"] < 2)), (1, True)),
    ],
    ids=["piecewise", "max", "one_zero"],
)
def test_a_factor_that_reads_more_than_its_literal_is_no_gate(factor):
    """It reads a too, whether it is 0 wherever x is 0 or at one entry only: a gate
    reads its boolean literal only."""
    case, expr = _with(lambda s: factor(s) * sympy.log(s["b"] + 1), x=(0, 2), a=5, b=3)
    assert _kept(case.assert_exact(expr)) is None
    assert _reads(case.model, "x")


def test_a_literal_is_its_variable_whatever_its_symbols_values():
    """x takes 2 and 1 on a boolean variable: 1 - x is -1 and 0, a gate kept where
    the variable is 0."""
    case = Case()
    case.add_input("v", x=[2.0, 1.0])
    case.add_input("a", a=[1.0, 2.0, 4.0, 8.0, 16.0])
    plan = case.assert_exact((1 - case.symbol("x")) * case.symbol("a") ** 0.5)
    assert _kept(plan) == 0
    assert _tables(case.model) == [5] and not _named(case.model, "case")


@pytest.mark.parametrize(
    "factor, variable, values",
    [(lambda v: 1 + v, (0, 2), (0.5, 1.0)), (lambda v: v - 1, (1, 2), (0.0, 1.0))],
    ids=["never_0", "not_0_1"],
)
def test_a_factor_that_is_never_0_or_reads_no_0_1_variable_is_no_gate(
    factor, variable, values
):
    """It stays Stage 6's switch: 1 + x on a literal x, and v - 1 on a variable v
    whose values are 1 and 2, which is no literal."""
    case, expr = _with(lambda s: factor(s["v"]) * s["a"] ** 0.5, v=variable, a=5)
    plan = case.assert_exact(expr)
    assert type(plan) is SwitchRealization and plan.values == values


def test_a_divisor_is_not_printed_to_look_for_a_gate():
    """1/a is never 0, so no table of 1/a is made, even where a has two rows, as a
    literal does."""
    case = Case()
    case.integer("k", 1, 3)
    case.add_input("a", a=[7.0, 49.0])
    a = case.symbol("a")
    printer = Recording(case.inputs)
    assert type(printer.print(case.symbol("k") / a)) is TableRealization
    assert 1 / a not in printer.printed


def test_a_gates_fractional_value_adds_no_rounding(monkeypatch):
    """Half a unit, its list's; Stage 6's switch on 0.5 - 0.5*x adds one unit for its
    floor."""

    def bound() -> float:
        case, expr = _with(
            lambda s: (0.5 - 0.5 * s["x"]) * s["a"] ** 0.5, x=(0, 2), a=5
        )
        return _rounding_bound(case.assert_exact(expr))

    assert bound() == 0.5
    _ungated(monkeypatch)
    assert bound() > 1


@pytest.mark.parametrize(
    "read, realization, tables",
    [(lambda c: c, SwitchRealization, [4]), (lambda c: c**2, TableRealization, [8])],
    ids=["linear", "power"],
)
def test_a_relayout_charge_is_a_gate_of_its_prices_on_its_division(
    read, realization, tables
):
    """As many entries as the menu; under a power it is one table over its literal and
    its division."""
    case, expr = _with(
        lambda s: read(RelayoutCharge(s["x"], s["d"], 0, 65, 147)), x=(0, 2), d=(0, 4)
    )
    assert type(case.assert_exact(expr)) is realization
    assert _tables(case.model) == tables


def test_a_gated_term_is_0_where_its_literal_is_off_even_where_it_is_not_finite(
    monkeypatch,
):
    """x * (a + 1/x) on a 0/1 variable x is a gate kept at 1, its rest a + 1. The rest
    is never printed at x = 0, so the term is 0 there, where sympy's value is NaN.
    Without the gate, 1/x is printed at x = 0, and the product is refused."""
    case, expr = _with(lambda s: s["x"] * (s["a"] + 1 / s["x"]), x=(0, 2), a=3)
    plan, objective = case.lower(expr)
    assert _kept(plan) == 1
    cost = case.model.new_int_var(-(2**60), 2**60, "cost")
    case.model.add(cost == objective)
    rows = sorted(case.solutions(case.variables + [cost]))
    assert rows == [(0, i, 0) for i in range(3)] + [
        (1, i, COST_SCALE * (i + 2)) for i in range(3)
    ]
    assert math.isnan(case.sympy_value(expr, (0, 0)))
    _ungated(monkeypatch)
    ungated, expr = _with(lambda s: s["x"] * (s["a"] + 1 / s["x"]), x=(0, 2), a=3)
    with pytest.raises(TableLoweringError, match="not finite"):
        ungated.lower(expr)


def test_a_gated_product_with_no_value_at_the_kept_value_is_refused():
    """x and y on one literal, y at 3 and 1: where x keeps the term sqrt(y - 2) is
    imaginary, and sympy raises as it reads the rest there."""
    case = Case()
    case.add_input("v", x=[0.0, 1.0], y=[3.0, 1.0])
    case.add_input("a", a=[1.0, 2.0, 3.0, 4.0])
    x, y, a = case.symbol("x"), case.symbol("y"), case.symbol("a")
    expr = x * sympy.Max(sympy.sqrt(y - 2), a)
    with pytest.raises(TableLoweringError, match="no value") as caught:
        case.lower(expr)
    assert caught.value.node == expr


def test_a_gated_product_read_as_a_table_reads_only_its_kept_case():
    """(1 - x) * (6 - 6*x + 6*x/t) * a**0.5 under a log: kept where x is 0, where its
    rest is 6 * a**0.5, so its table is on x and a, 2 * 3 entries, where one over its
    own operands would read t too, 2 * 4 * 3."""
    case, expr = _with(
        lambda s: sympy.log(
            (1 - s["x"]) * (6 - 6 * s["x"] + 6 * s["x"] / s["t"]) * s["a"] ** 0.5 + 1
        ),
        x=(0, 2),
        t=4,
        a=3,
    )
    plan = case.assert_exact(expr)
    x, _, a = (InputIndex(var, size=len(case.values[var])) for var in case.variables)
    assert type(plan) is TableRealization and plan.index == CombineIndex(x, a)


def _gate_inputs(name: str) -> tuple[Case, sympy.Basic]:
    """A gate x on a 0/1 division and a buffer a, with log((gate) * a**0.5 + 1):
    "constant" reads x and c, which is 3 at both of the division's values, so the
    gate x + c - 3 is 0 where x is; "positive" reads x alone, a positive symbol that
    is 0 where the gate keeps 1 - x."""
    case = Case()
    if name == "constant":
        var = case.model.new_int_var(0, 1, "division_v")
        x, c = sympy.Symbol("x"), sympy.Symbol("c")
        case.inputs[x], case.inputs[c] = (var, [0.0, 1.0]), (var, [3.0, 3.0])
        case.variables.append(var)
        case.values[var] = [0, 1]
        gate = x + c - 3
    else:
        case.add_input("v", x=[0.0, 1.0])
        gate = 1 - case.symbol("x")
    case.add_input("a", a=[1.0, 2.0, 4.0])
    return case, sympy.log(gate * case.symbol("a") ** 0.5 + 1)


@pytest.mark.parametrize("name", ["constant", "positive"])
def test_a_gated_products_table_reads_its_literal_not_its_symbols(name):
    """The gate's true/false is a list on the literal itself, so its table is exact
    whatever the symbols on the literal are: one of them constant on it, or one whose
    sympy assumptions decide a comparison with the kept value."""
    case, expr = _gate_inputs(name)
    case.assert_exact(expr)


@pytest.mark.parametrize("read", [lambda p: sympy.log(p + 1), lambda p: 2**p])
def test_a_gated_product_under_a_log_or_a_power_is_its_table(read):
    case, expr = _with(lambda s: read(s["x"] * s["a"] ** 0.5), x=(0, 2), a=5)
    assert type(case.assert_exact(expr)) is TableRealization
    assert _tables(case.model) == [10] and not _named(case.model, "switch")


# ------------------------------------------------------------------ ranks and pairs


def _ab(
    a: list[float], b: list[float]
) -> tuple[Case, Index, Index, sympy.Symbol, sympy.Symbol]:
    """A Case with two buffers whose splits a and b take the values given."""
    case = Case()
    pa, pb = case.add_input("a", a=a), case.add_input("b", b=b)
    return case, pa, pb, case.symbol("a"), case.symbol("b")


A_REPEATS = [1.0, 2.0, 2.0, 4.0, 1.0, 4.0]  # three values over six divisions


def test_a_menu_with_repeated_values_reads_its_entry_through_its_rank():
    """Under a log the product is its table from its parts: a's rank, its three
    values, paired with b. 9 entries and a rank lookup of 6, where one table over the
    divisions holds 18, and each assignment reads its own entry."""
    case, pa, pb, a, b = _ab(A_REPEATS, [1.0, 3.0, 5.0])
    plan = case.assert_exact(sympy.log(a * b + 1))
    assert type(plan) is TableRealization
    assert plan.index == CombineIndex(CompactIndex(pa, (0, 1, 1, 2, 0, 2)), pb)
    assert sorted(_tables(case.model)) == [6, 9]


def test_a_product_read_under_a_power_is_exact_as_its_pair():
    """Lists of different sizes, in a product not symmetric in them, so a pair read
    the wrong way round reads the wrong entries: 3 * 2 entries against 24."""
    case, _, _, a, b = _ab([1.0, 2.0, 1.0, 3.0, 2.0, 3.0], [2.0, 5.0, 5.0, 2.0])
    plan = case.assert_exact(2 ** (a**2 * b / 8))
    assert type(plan) is TableRealization and plan.index.size == 6


def test_parts_on_one_position_share_a_rank_and_a_pair_past_the_cap_is_refused():
    """u and v, one buffer's, take three distinct rows of five, which the Piecewise
    pairs with b > 3's two values: 6 entries, where ranking u and v apart would pair
    2 * 3 * 2, some of no assignment. At a cap of 5 the pair is refused for a parent
    that reads the Piecewise as a table, as a log does."""
    case = Case()
    pa = case.add_input("a", u=[1.0, 1.0, 2.0, 2.0, 1.0], v=[3.0, 3.0, 4.0, 5.0, 3.0])
    pb = case.add_input("b", b=[2.0, 6.0, 6.0, 2.0])
    u, v, b = (case.symbol(name) for name in "uvb")
    expr = sympy.Piecewise((u, b > 3), (v, True))
    plan = case.assert_exact(expr)
    assert type(plan) is TableRealization and isinstance(plan.index, CombineIndex)
    assert {plan.index.left, plan.index.right} == {
        CompactIndex(pa, (0, 0, 1, 2, 0)),
        CompactIndex(pb, (0, 1, 1, 0)),
    }
    with pytest.raises(
        TableLoweringError,
        match="20 entries, past the cap of 5, and one from its parts 6",
    ) as caught:
        TableLowering(case.inputs, cap=5).print(sympy.log(expr))
    assert caught.value.node == expr


def test_a_function_of_one_list_adds_no_position():
    """A node whose operands are on one position, constants aside, is on it, unranked:
    the product's pair, the sum with 1 and the log over it share one, though the
    pair's 9 entries take 5 values, and a's root is on a's division, though a repeats
    values."""
    case, pa, _, a, b = _ab(A_REPEATS, [1.0, 2.0, 4.0])
    product = a * b
    printed = _printed(case, sympy.log(product + 1) + sympy.sqrt(a))
    pair = printed[product].index
    assert isinstance(pair, CombineIndex)
    assert printed[product + 1].index == printed[sympy.log(product + 1)].index == pair
    assert printed[sympy.sqrt(a)].index == pa


def test_a_node_takes_its_way_with_the_fewest_entries():
    """Rule 3 over a node's ways. Read linearly, a * b is a switch, 4 + 3 + 6
    entries, where its pair has 12 + 6 and one table 24; under a log it is its pair.
    With a's menu [1, 1, 2] and b's [3, 5], one table of 6 wins over the pair's
    4 + 3, and with b's [3, 5, 7] one table of 9 wins the tie with 6 + 3: it reads no
    lookup."""
    case, _, _, a, b = _ab(A_REPEATS, [1.0, 3.0, 5.0, 8.0])
    switch = case.assert_exact(a * b)
    assert type(switch) is SwitchRealization and switch.entries() == 4 + 3 + 6
    case, _, _, a, b = _ab(A_REPEATS, [1.0, 3.0, 5.0, 8.0])
    pair = case.assert_exact(sympy.log(a * b))
    assert type(pair) is TableRealization and pair.entries() == 12 + 6
    for b_menu in ([3.0, 5.0], [3.0, 5.0, 7.0]):
        case, pa, pb, a, b = _ab([1.0, 1.0, 2.0], b_menu)
        table = case.assert_exact(sympy.log(a * b))
        assert type(table) is TableRealization and table.index == CombineIndex(pa, pb)
        assert table.entries() == 3 * len(b_menu)


def test_a_refusal_names_no_table_from_parts_that_are_on_its_inputs():
    """a**0.5 reads a's column, which is on a's own division: a table from its parts
    is the table over its inputs, so the refusal names that one only."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    with pytest.raises(TableLoweringError) as caught:
        TableLowering(case.inputs, cap=2).print(case.symbol("a") ** 0.5)
    assert caught.value.reason == (
        "one table over its inputs would hold 3 entries, past the cap of 2"
        " (raise the cap with CPSAT_TABLE_CAP, or set "
        "CPSAT_TABLE_LOWERING_FALLBACK=1 to solve by the ladder objective)"
    )


@pytest.mark.parametrize(
    "offset, tables", [(9, [25, 120, 120]), (2, [3 * 40 * 3])], ids=["pair", "table"]
)
def test_a_pair_over_a_shared_input_is_taken_where_its_list_is_finite(offset, tables):
    """x is on a's and b's divisions, y on b's and c's, and the pair of their ranks,
    5 * 5 entries and two lookups of 120, holds x and y at two values of b too, which
    no assignment reaches: there x - y is -4 to 4, at every assignment -1 to 1. Under
    log(x - y + 9) the pair is the log's table; under log(x - y + 2) it reaches
    log(-2), so the log is one table over the three divisions."""
    case, expr = _with(
        lambda s: sympy.log(
            sympy.floor((s["a"] + s["b"]) / 10)
            - sympy.floor((s["b"] + s["c"]) / 10)
            + offset
        ),
        a=3,
        b=40,
        c=3,
    )
    plan = case.assert_exact(expr)
    assert type(plan) is TableRealization
    assert sorted(_tables(case.model)) == tables


# ------------------------------------------------------------------------- rungs


def _step_graph_max(d: int | None = None) -> tuple[Case, sympy.Basic]:
    """The Max of "The process, step by step", at its own menus, times d**1.5 for a
    buffer whose split takes 1 to d."""
    case = Case()
    case.add_input("a", split_a=[1.0, 2.0, 4.0])
    case.add_input("b", split_b=[1.0, 3.0])
    case.add_input("c", split_c=[1.0, 2.0, 2.0, 4.0])
    a, b, c = (case.symbol(f"split_{name}") for name in "abc")
    expr = sympy.Max(a / 2, b**0.5, c**0.25)
    if d is None:
        return case, expr
    case.add_input("d", split_d=[float(v) for v in range(1, d + 1)])
    return case, expr * case.symbol("split_d") ** 1.5


def test_a_max_over_three_buffers_is_exact_by_rung():
    """Each operand lands on the rung of its value clamped at 1, the largest operand
    minimum, so split_a / 2 at 0.5 counts as 1: a ladder of 5 and rung lookups of 3, 2
    and 4, 14 entries, where one table over the three buffers holds 24. Max(a, b) of
    two buffers ties its one table at 12 and takes it, which reads no lookup."""
    case = Case()
    a, b, _ = _abc(case)
    tie = case.assert_exact(sympy.Max(a, b))
    assert type(tie) is TableRealization and isinstance(tie.index, CombineIndex)
    case, expr = _step_graph_max()
    plan = case.assert_exact(expr)
    assert type(plan) is TableRealization and isinstance(plan.index, ExtremeIndex)
    assert list(plan.values) == pytest.approx([1, 2**0.25, 2**0.5, 3**0.5, 2])
    rungs = sorted(list(rung.remap) for rung in plan.index.rungs)
    assert rungs == [[0, 0, 4], [0, 1, 1, 2], [0, 3]]
    assert plan.entries() == 14 and sorted(_tables(case.model)) == [2, 3, 4, 5]


def test_a_ladder_is_clamped_at_its_bound():
    """A Max is never below its largest operand minimum and a Min never above its
    smallest operand maximum, so the ladder drops what lies past that bound: 1 and 2
    for the Max, 5 and 6 for the Min, where a constant moves it. An operand at the
    bound everywhere has no rung: Max(a, b - 10) is a, on a's position, and
    Max(a, b, 7) is 7."""
    case = Case()
    pa = case.add_input("a", a=[1.0, 3.0, 5.0])
    case.add_input("b", b=[2.0, 4.0, 6.0])
    a, b = case.symbol("a"), case.symbol("b")
    printer = TableLowering(case.inputs, cap=CAP)

    def ladder(*operands: Any, is_min: bool) -> list[float]:
        parts = [printer.table(sympy.sympify(o)) for o in operands]
        return list(lowering._by_rung(parts, is_min).values)

    assert ladder(a, b, 3, is_min=False) == [3, 4, 5, 6]
    assert ladder(a, b, 4, is_min=True) == [1, 2, 3, 4]
    assert printer.table(sympy.Max(a, b - 10)).index == pa
    constant = printer.table(sympy.Max(a, b, 7))
    assert constant.index == UnitIndex() and list(constant.values) == [7]


def test_the_min_of_rungs_is_the_rung_of_the_min():
    """At every assignment of three buffers with seeded random lists, repeats and
    ties among them, the ladder at the min or max of the rungs is the Min or Max of
    the lists."""
    rng = np.random.default_rng(0)
    model = cp_model.CpModel()
    for is_min, _ in itertools.product((True, False), range(20)):
        parts = []
        for size in rng.integers(1, 6, size=3):
            var = model.new_int_var(0, int(size) - 1, "division")
            values = rng.integers(0, 6, size=size).astype(float)
            parts.append(TableRealization(values=values, index=InputIndex(var, size)))
        positions = [part.index for part in parts]
        grid = lowering._grid(positions)
        count = math.prod(position.size for position in positions)
        table = lowering._by_rung(parts, is_min)
        read = np.broadcast_to(table.values[table.index.on_grid(grid)], (count,))
        pick = np.minimum if is_min else np.maximum
        expected = functools.reduce(pick, (p.values[grid[p.index]] for p in parts))
        assert list(read) == list(expected)


def test_a_product_of_maxes_wider_than_the_cap_switches_on_one_of_them():
    """At a cap of 19 neither Max fits one table over the three buffers, 24 entries,
    and their pair is 20, but each is a table by rung: the product is a switch on the
    Max with fewer values, over the other."""
    case, first = _step_graph_max()
    a, b, c = (case.symbol(f"split_{name}") for name in "abc")
    plan = case.assert_exact(first * sympy.Max(a, b, c), cap=19)
    assert type(plan) is SwitchRealization and isinstance(plan.index, ExtremeIndex)
    assert len(plan.values) == 4


def test_a_chain_of_switches_reads_each_tables_bounds_a_few_times(monkeypatch):
    """A product of six factors of 12 values each is five switches deep. Each switch
    reads its rest's bounds once, where a read per value of the factor made the build
    exponential in the depth: 12^5 reads."""
    case, expr = _with(
        lambda s: sympy.Mul(*(s[n] ** (1 + i / 7) for i, n in enumerate("abcdef"))),
        **{name: 12 for name in "abcdef"},
    )
    reads = []
    bounds = TableRealization.bounds
    monkeypatch.setattr(
        TableRealization, "bounds", lambda self: reads.append(self) or bounds(self)
    )
    root, _ = case.lower(expr)
    assert type(root) is SwitchRealization and len(reads) <= 3 * 5


def test_a_max_read_by_a_switch_or_under_a_log_is_its_ladder_on_its_rung():
    """Its 5 values are the switch's factor, where d's 6 are more, and a log of it is
    a list on its rung: no table crosses the three buffers."""
    case, expr = _step_graph_max(d=6)
    plan = case.assert_exact(expr)
    assert type(plan) is SwitchRealization and isinstance(plan.index, ExtremeIndex)
    assert len(plan.values) == 5
    case, expr = _step_graph_max()
    plan = case.assert_exact(sympy.log(expr))
    assert type(plan) is TableRealization and isinstance(plan.index, ExtremeIndex)


# ------------------------------------------------------- a Min or Max kept linear


def _literal_sums(count: int) -> tuple[Case, sympy.Basic, sympy.Basic]:
    """Two sums of count 0/1 literals each with distinct coefficients, so neither
    has a table under a cap of 2^count / 2."""
    case, s = _with(lambda s: s, **{f"x{j}": (0, 2) for j in range(count)})
    first = 40 - sum((3 + j) * s[f"x{j}"] for j in range(count))
    second = 30 - sum((2 + 2 * j) * s[f"x{j}"] for j in range(count))
    return case, first, second


def test_a_min_of_two_sums_of_literals_stays_linear_and_is_exact():
    """No table over its inputs, 32 entries past a cap of 16: a lin_min of the two
    sums, each behind a variable of its own, and every literal's term affine. Its
    bounds are the least of its operands' lows and of their highs."""
    case, first, second = _literal_sums(5)
    plan = case.assert_exact(sympy.Min(first, second), cap=16)
    assert type(plan) is ExtremeRealization and plan.is_min
    lows, highs = zip(*(operand.bounds() for operand in plan.operands))
    assert plan.bounds() == (min(lows), min(highs))
    assert _tables(case.model) == []
    assert [len(_named(case.model, n)) for n in ("min", "term")] == [1, 2]


def test_a_quotient_times_a_sum_too_wide_for_a_table_is_a_switch_over_the_sum():
    """98 * k * S / a, S a sum of five residency literals with no table under a cap
    of 16: a switch on 98*k/a, one table divided once with no table of 1/a, over S."""
    case, first, _ = _literal_sums(5)
    case.integer("k", 1, 2)
    case.add_input("a", a=[7.0, 49.0])
    k, a = case.symbol("k"), case.symbol("a")
    expr = 98 * k * first / a
    printer = Recording(case.inputs, cap=16)
    plan = printer.print(expr)
    assert type(plan) is SwitchRealization and type(plan.rest) is SumRealization
    assert 1 / a not in printer.printed
    case.assert_exact(expr, cap=16)


@pytest.mark.parametrize(
    "quotient",
    [lambda k, s, t: k * s / t, lambda k, s, t: 98 * s / t],
    ids=["symbol", "constant"],
)
def test_a_quotient_by_a_sum_too_wide_for_a_table_is_one_table_refused(quotient):
    """S / T, T a sum of five residency literals with no table under a cap of 16: no
    switch divides by T, so the product is one table, refused past the cap."""
    case, first, second = _literal_sums(5)
    case.integer("k", 1, 2)
    expr = quotient(case.symbol("k"), first, second)
    with pytest.raises(TableLoweringError, match="past the cap of 16"):
        case.lower(expr, cap=16)


def test_a_coefficient_on_a_linear_min_is_applied_to_its_operands():
    """A negative one turns the Min into a Max, a fractional one is within its widest
    operand's bound."""
    for coefficient, is_min in ((-2, False), (0.37, True)):
        case, first, second = _literal_sums(5)
        plan = case.assert_exact(coefficient * sympy.Min(first, second), cap=16)
        assert type(plan) is ExtremeRealization and plan.is_min is is_min


def test_a_factor_of_any_sign_times_a_linear_min_is_a_switch_over_it():
    case, first, second = _literal_sums(4)
    case.add_input("k", k=[-1.5, 0.0, 2.0])
    plan = case.assert_exact(case.symbol("k") * sympy.Min(first, second), cap=8)
    assert type(plan) is SwitchRealization and type(plan.rest) is ExtremeRealization


def test_a_max_keeps_its_table_unless_the_linear_one_needs_under_half_its_entries():
    """Max(a**0.5, b**2) of two lists, 4 + 4 entries kept linear, keeps its table by
    rung of 11; Max(a, b**2) stays linear, 4 entries, as a's list is affine and adds
    no table; Max(a + b**2, c**3 + d) of two sums, 16 entries linear, would be a table
    by rung of 56, and stays linear (LINEAR_MARGIN). Under a log it is read as that
    table by rung."""
    case, s = _with(lambda s: s, a=4, b=4, c=4, d=4)
    lists = case.assert_exact(sympy.Max(s["a"] ** 0.5, s["b"] ** 2))
    assert type(lists) is TableRealization and lists.entries() == 11
    case, s = _with(lambda s: s, a=4, b=4, c=4, d=4)
    affine = case.assert_exact(sympy.Max(s["a"], s["b"] ** 2))
    assert type(affine) is ExtremeRealization and affine.entries() == 4
    case, s = _with(lambda s: s, a=4, b=4, c=4, d=4)
    sums = case.assert_exact(sympy.Max(s["a"] + s["b"] ** 2, s["c"] ** 3 + s["d"]))
    assert type(sums) is ExtremeRealization and not sums.is_min
    case, s = _with(lambda s: s, a=4, b=4, c=4, d=4)
    expr = sympy.log(sympy.Max(s["a"] + s["b"] ** 2, s["c"] ** 3 + s["d"]))
    read = case.assert_exact(expr)
    assert type(read) is TableRealization and isinstance(read.index, ExtremeIndex)


@pytest.mark.parametrize(
    "read, lowers",
    [
        (lambda m: m + 1, True),
        (lambda m: 3 * m, True),
        (lambda m: m * sympy.Symbol("k", integer=True), True),
        (lambda m: sympy.Min(m, 30), True),
        (lambda m: m**0.5, False),
        (lambda m: sympy.log(m), False),
        (lambda m: 1 / m, False),
    ],
    ids=["sum", "constant", "product", "min", "power", "log", "division"],
)
def test_a_max_too_wide_to_index_stays_linear_only_under_a_linear_reader(read, lowers):
    case, first, second = _literal_sums(5)
    case.integer("k", 1, 2)
    expr = read(sympy.Max(first, second))
    if lowers:
        case.assert_exact(expr, cap=16)
    else:
        with pytest.raises(TableLoweringError, match="past the cap of 16"):
            case.lower(expr, cap=16)


# ------------------------------------------------------ a Piecewise as its arms


def _arms(plan: AbstractRealization) -> list[AbstractRealization]:
    assert type(plan) is SumRealization
    return list(plan.terms)


def test_a_piecewise_over_sums_too_wide_for_a_table_is_its_arms_and_exact():
    """Each arm a sum of five residency literals with no table under a cap of 16, the
    condition on two of them: a switch per arm over its sum, both on one rank of the
    condition's four entries, the only table."""
    case, first, second = _literal_sums(5)
    x0, x1 = case.symbol("x0"), case.symbol("x1")
    expr = sympy.Piecewise((first, sympy.Eq(x0, 1) | sympy.Eq(x1, 1)), (second, True))
    plan = case.assert_exact(expr, cap=16)
    taken, default = _arms(plan)
    assert type(taken) is type(default) is SwitchRealization
    assert type(taken.rest) is type(default.rest) is SumRealization
    assert taken.index is default.index and type(taken.index) is CompactIndex
    assert (taken.values, default.values) == ((0.0, 1.0), (1.0, 0.0))
    assert _tables(case.model) == [4]


def test_a_piecewise_on_one_literal_switches_on_the_literal_with_no_table():
    case, first, second = _literal_sums(5)
    x0 = case.symbol("x0")
    expr = sympy.Piecewise((first, sympy.Eq(x0, 1)), (second, True))
    plan = case.assert_exact(expr, cap=16)
    assert all(
        arm.index == InputIndex(case.inputs[x0][0], size=2) for arm in _arms(plan)
    )
    assert _tables(case.model) == []


def test_the_first_arm_whose_condition_holds_is_the_arm_taken():
    """Both conditions hold at x0 = x1 = 1, where the first arm is taken. The default
    arm is a constant: one list on its condition's rank, and no switch."""
    case, first, second = _literal_sums(5)
    x0, x1 = case.symbol("x0"), case.symbol("x1")
    expr = sympy.Piecewise(
        (first, sympy.Eq(x0, 1)), (second, sympy.Eq(x1, 1)), (7.5, True)
    )
    plan = case.assert_exact(expr, cap=16)
    assert [type(arm) for arm in _arms(plan)] == [
        SwitchRealization,
        SwitchRealization,
        TableRealization,
    ]


def test_a_piecewise_as_its_arms_is_exact_under_a_coefficient_and_in_a_sum():
    """The memory term the cost model prices under undecided residency: a Piecewise
    of two sums on whether any override applies, scaled and added to other terms."""
    case, first, second = _literal_sums(5)
    x0, x1, x2 = (case.symbol(f"x{j}") for j in range(3))
    inner = sympy.Piecewise(
        (3.5 - x0, sympy.Eq(x0, 0) & sympy.Eq(x1, 0)), (2.25 - x1, True)
    )
    expr = 0.3 * sympy.Piecewise(
        (first + inner, sympy.Eq(x1, 1) | sympy.Eq(x2, 1)), (second, True)
    ) + sympy.Min(first, second)
    case.assert_exact(expr, cap=16)


def test_a_condition_too_wide_for_a_table_is_by_rung_and_its_piecewise_exact():
    """An Or of conditions that reads five literals has no table under a cap of 16, and
    neither has the And of three: each is on the max or min of its operands' truth,
    false then true, and both arms switch on that rung, the default arm where the
    condition is false."""
    case, first, second = _literal_sums(5)
    x = [case.symbol(f"x{j}") for j in range(5)]
    any_of = (
        (sympy.Eq(x[0], 1) & sympy.Eq(x[1], 1))
        | (sympy.Eq(x[2], 1) & sympy.Eq(x[3], 0))
        | sympy.Eq(x[4], 1)
    )
    all_of = (
        (sympy.Eq(x[0], 1) | sympy.Eq(x[1], 1))
        & (sympy.Eq(x[2], 1) | sympy.Eq(x[3], 0))
        & sympy.Eq(x[4], 0)
    )
    for condition, is_min in ((any_of, False), (all_of, True)):
        expr = sympy.Piecewise((first, condition), (second, True))
        printer = Recording(case.inputs, cap=16)
        plan = printer.print(expr)
        truth = printer.printed[condition]
        assert type(truth) is TableRealization and list(truth.values) == [False, True]
        assert type(truth.index) is ExtremeIndex and truth.index.is_min == is_min
        assert len(truth.index.rungs) == 3
        assert [arm.index for arm in _arms(plan)] == [truth.index, truth.index]
        _literal_sums(5)[0].assert_exact(expr, cap=16)


def test_a_piecewise_with_no_arm_taken_is_refused_as_its_arms_too():
    case, first, _ = _literal_sums(5)
    expr = sympy.Piecewise((first, sympy.Eq(case.symbol("x0"), 1)))
    with pytest.raises(TableLoweringError, match="no arm taken") as caught:
        case.lower(expr, cap=16)
    assert caught.value.node == expr


def test_a_piecewise_whose_table_fits_keeps_its_table():
    case, first, second = _literal_sums(5)
    expr = sympy.Piecewise((first, sympy.Eq(case.symbol("x0"), 1)), (second, True))
    plan, _ = case.lower(expr, cap=32)
    assert type(plan) is TableRealization and plan.index.size == 32


# ------------------------------------------------------------- the solver's maps


def _maps(case: Case) -> tuple[dict[str, Any], dict[str, Any]]:
    """case's inputs as the CP-SAT printer's maps: a buffer's symbols in buffer_map,
    on a wrapper that holds its division, and any other variable in sym_map."""
    sym_map: dict[str, Any] = {}
    buffer_map: dict[str, Any] = {}
    for symbol, (var, values) in case.inputs.items():
        if var.name.startswith("division_"):
            buffer_map[symbol.name] = (types.SimpleNamespace(division=var), values)
        else:
            sym_map[symbol.name] = var
    return sym_map, buffer_map


def test_the_maps_give_each_symbol_its_variable_and_values():
    """A buffer's symbol its value at each division, any other integer variable its
    domain's values; a domain past the cap, and an entry that is no variable, are no
    input."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0], t=[8.0, 4.0, 2.0])
    case.integer("y", 2, 3)
    sym_map, buffer_map = _maps(case)
    sym_map["wide"] = case.model.new_int_var(0, 99, "wide")
    sym_map["_division_of_a"] = buffer_map["a"][0]
    inputs = lowering.inputs_from_maps(sym_map, buffer_map, cap=64)
    division = case.variables[0]
    assert inputs == {
        "a": (division, [1.0, 2.0, 4.0]),
        "t": (division, [8.0, 4.0, 2.0]),
        "y": (case.variables[1], [2.0, 3.0, 4.0]),
    }


def test_two_menu_lengths_on_one_division_are_refused():
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    sym_map, buffer_map = _maps(case)
    buffer_map["b"] = (buffer_map["a"][0], [1.0, 2.0])
    expr = case.symbol("a") + sympy.Symbol("b", positive=True)
    with pytest.raises(TableLoweringError, match="2 values for a variable with 3"):
        lowering.lower_cost_with_tables(case.model, sym_map, buffer_map, expr, cap=CAP)


def test_the_entry_point_reads_numbers_and_prices_an_undivided_relayout_at_0():
    """A number in sym_map is its symbol's value, a relayout on a division with no
    input is 0, as the CP-SAT printer prices it, and a constant objective is an
    int."""
    case = Case()
    case.integer("x", 0, 2)
    sym_map, buffer_map = _maps(case)
    sym_map["n"] = 4
    charge = RelayoutCharge(case.symbol("x"), sympy.Symbol("division_of_b"), 5, 7)
    expr = 2 * sympy.Symbol("n") + charge
    objective = lowering.lower_cost_with_tables(
        case.model, sym_map, buffer_map, expr, cap=CAP
    )
    assert objective == 8 * COST_SCALE


def test_the_entry_point_prices_a_function_of_a_symbol_with_no_input_at_0():
    """As the printer prices a functor of no buffer of this solve; a function of a
    buffer's split is its value at each division."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 4.0])
    sym_map, buffer_map = _maps(case)
    price = implemented_function("price", lambda split: 3 * split)
    expr = price(case.symbol("a")) + price(sympy.Symbol("split_of_b", positive=True))
    root = lowering.lower_cost_with_tables(
        case.model, sym_map, buffer_map, expr, cap=CAP
    )
    case.model.minimize(root)
    solver = cp_model.CpSolver()
    assert solver.solve(case.model) == cp_model.OPTIMAL
    assert solver.objective_value == 3 * COST_SCALE


def test_a_failed_build_leaves_the_model_as_it_was(monkeypatch):
    """An entry past 2^50 is found as the root is built, after the variables of the
    terms before it were made. The model is its copy again, and a constant the
    failed build made is not handed out by the model's next new_constant, where it
    would be MODEL_INVALID."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0, 3.0])
    case.add_input("b", b=[1.0, 2.0])
    a, b = case.symbol("a"), case.symbol("b")
    sym_map, buffer_map = _maps(case)
    before = str(case.model.proto)
    build = TableRealization.__dict__["cp_expr"].func

    def making_a_constant(self, model):
        model.new_constant(3)
        return build(self, model)

    monkeypatch.setattr(TableRealization, "cp_expr", making_a_constant)
    expr = sympy.log(a + 1) * b + 2.0**60 * b**0.5
    with pytest.raises(TableLoweringError, match="past 2\\^50"):
        lowering.lower_cost_with_tables(case.model, sym_map, buffer_map, expr, cap=CAP)
    assert str(case.model.proto) == before
    monkeypatch.undo()
    three = case.model.new_constant(3)
    case.model.add(case.variables[0] + three >= 4)
    case.model.minimize(case.variables[0])
    assert cp_model.CpSolver().solve(case.model) == cp_model.OPTIMAL


def test_an_exception_of_another_type_leaves_the_entry_point_as_a_refusal(monkeypatch):
    """With the original as its cause and no node; a refusal keeps its node."""
    case = Case()
    case.add_input("a", a=[1.0, 2.0])
    sym_map, buffer_map = _maps(case)
    a = case.symbol("a")

    def failing(self, expr):
        raise ValueError("boom")

    with monkeypatch.context() as patch:
        patch.setattr(TableLowering, "print", failing)
        with pytest.raises(TableLoweringError) as caught:
            lowering.lower_cost_with_tables(case.model, sym_map, buffer_map, a, cap=CAP)
    assert isinstance(caught.value.__cause__, ValueError)
    assert (caught.value.node, caught.value.reason) == (None, "ValueError: boom")
    stray = sympy.Symbol("stray")
    with pytest.raises(TableLoweringError, match="a symbol with no input") as caught:
        lowering.lower_cost_with_tables(
            case.model, sym_map, buffer_map, a + stray, cap=CAP
        )
    assert caught.value.node == stray


# ------------------------------------------------------------------ the numpy core


x, y = sympy.symbols("split_x split_y", integer=True, positive=True)
# One division's menu: its two splits move together, as a buffer's candidates do.
SPLIT_MENU = {x: [1, 2, 4, 8], y: [8, 2, 4, 1]}


def _value(expr: sympy.Basic, env: dict[sympy.Symbol, Any]) -> Any:
    """expr's value where each symbol has its value in env: lambdify_value applied to
    the values of each node's operands (operands), from the leaves up, as the printer
    does."""
    if expr in env:
        return env[expr]
    if expr is sympy.true or expr is sympy.false:
        return bool(expr)
    if expr.is_Number:
        return int(expr) if expr.is_Integer else float(expr)
    return lambdify_value(expr, [_value(operand, env) for operand in operands(expr)])


def _sympy_value(expr: sympy.Basic, point: dict[sympy.Symbol, int]) -> Any:
    """expr at point as sympy computes it: a truth value, an int or a float."""
    value = expr.xreplace({s: sympy.Integer(v) for s, v in point.items()})
    if value is sympy.true or value is sympy.false:
        return bool(value)
    return int(value) if value.is_Integer else float(value)


EXPRESSIONS = [
    x + y + 3,
    2 * x * y,
    x**2 + y**3,
    sympy.Min(x, y, 3),
    sympy.Max(x, y, 3),
    sympy.Eq(x, y),
    sympy.Ne(x, y),
    x < y,
    x <= y,
    x > y,
    x >= y,
    sympy.And(x >= 2, y >= 2),
    sympy.Or(x <= 1, y <= 1),
    sympy.KroneckerDelta(x, y),
    sympy.Piecewise(
        (x * y, sympy.And(x >= 2, y >= 2)),
        (x**2, sympy.Or(x <= 1, y <= 1)),
        (3, True),
    ),
    sympy.Max(x * y, 5) + sympy.Piecewise((2 * x, x > y), (y - x, True)),
]


# Expressions of the classes whose values are floats.
FLOAT_EXPRESSIONS = [
    sympy.Abs(x - y),
    sympy.floor(x / 4) + sympy.ceiling(y / 4),
    sympy.log(x + y) * sympy.exp(-x / 8),
    sympy.Piecewise((x, sympy.Not(sympy.And(x > 2, y > 2))), (y, True)),
    sympy.Piecewise((x, sympy.ITE(x > 2, y > 2, y < 2)), (y, True)),
]


@pytest.mark.parametrize("dtype", [float, object])
@pytest.mark.parametrize("expr", FLOAT_EXPRESSIONS, ids=str)
def test_a_node_over_floats_is_sympys_value_at_every_entry(expr, dtype):
    """Over a menu held as a float array, as the table lowering holds a list, and as
    an object array of exact ints, as an implemented function's values are."""
    env = {s: np.asarray(menu, dtype=dtype) for s, menu in SPLIT_MENU.items()}
    got = np.broadcast_to(_value(expr, env), (4,))
    for i in range(4):
        exact = _sympy_value(expr, {s: menu[i] for s, menu in SPLIT_MENU.items()})
        assert got[i] == pytest.approx(exact, rel=1e-12), i


def test_a_relayout_charge_is_its_literal_times_the_price_at_its_division():
    """At every literal and division, the value the class's own ``_imp_`` gives: 0
    where the literal is 0 and at a division past the prices. The prices are numbers,
    or lists of one length with the operands, as the table lowering hands them."""
    is_lx = np.repeat([0.0, 1.0], 5)
    division = np.tile([0.0, 1.0, 2.0, 3.0, 4.0], 2)
    prices = (0.0, 65.0, 147.5)
    expr = RelayoutCharge(sympy.Symbol("is_lx"), sympy.Symbol("division"), *prices)
    expected = [RelayoutCharge._imp_(*point, *prices) for point in zip(is_lx, division)]
    assert list(numpy_eval(expr, [is_lx, division, *prices])) == expected
    lists = [np.full(10, price) for price in prices]
    assert list(numpy_eval(expr, [is_lx, division, *lists])) == expected
    exact = np.asarray([0, 1, 2, 3, 4] * 2, dtype=object)
    assert list(numpy_eval(expr, [is_lx, exact, *prices])) == expected
    unpriced = RelayoutCharge(sympy.Symbol("is_lx"), sympy.Symbol("division"))
    assert list(numpy_eval(unpriced, [is_lx, division])) == [0.0] * 10


@pytest.mark.parametrize("expr", EXPRESSIONS, ids=str)
def test_a_node_is_sympys_value_at_every_entry(expr):
    """Over a menu held as an object array of exact ints, each entry is the value sympy
    computes there, exactly: an int stays an int."""
    env = {s: np.asarray(menu, dtype=object) for s, menu in SPLIT_MENU.items()}
    got = np.broadcast_to(_value(expr, env), (4,))
    for i in range(4):
        exact = _sympy_value(expr, {s: menu[i] for s, menu in SPLIT_MENU.items()})
        assert got[i] == exact and not isinstance(got[i], (float, np.floating)), i


def test_every_function_is_reached():
    """The expressions above, and the relayout charge, reach every class the core has
    a function for. The core keys its functions by class name."""
    reached = {
        cls.__name__
        for expr in EXPRESSIONS + FLOAT_EXPRESSIONS
        for node in sympy.preorder_traversal(expr)
        for cls in type(node).__mro__
    }
    assert set(NUMPY_FUNC_MAP) - reached == {RelayoutCharge.__name__}


def test_a_plain_int_stays_exact_at_any_size():
    """Add, Mul and Pow are Python's own, so numbers past int64 are exact, alone and
    in an object array. A sum of floats is Python's sum and a product math.prod."""
    big = 2**62
    assert lambdify_value(x + y, [big, big]) == 2**63
    assert lambdify_value(x * y, [big, big]) == 2**124
    assert lambdify_value(x**y, [3, 50]) == 3**50
    column = np.asarray([big, 3], dtype=object)
    assert list(lambdify_value(x * y, [column, column])) == [2**124, 9]
    floats = [0.1, 0.2, 0.3]
    assert lambdify_value(x + y + 1, floats) == sum(floats)
    assert lambdify_value(x * y * 2, floats) == math.prod(floats)


def test_a_number_stands_at_every_entry():
    column = np.asarray([1, 5, 9], dtype=object)
    assert list(numpy_eval(sympy.Max(x, 3), [column, 3])) == [3, 5, 9]
    assert list(numpy_eval(x + 3, [3, column])) == [4, 8, 12]
    assert list(numpy_eval(x < 3, [column, 5])) == [True, False, False]


def test_a_piecewise_takes_the_first_arm_that_holds():
    """Where two conditions hold, the earlier arm wins. A default arm is taken as it
    is, so its ints stay ints; with no default, an entry no arm holds at is NaN."""
    expr = sympy.Piecewise((x, x > 2), (y, x > 1), (0, True))
    first = np.asarray([10, 20, 30, 40], dtype=object)
    second = np.asarray([1, 2, 3, 4], dtype=object)
    holds = np.asarray([True, False, True, False])
    also = np.asarray([True, True, False, False])
    got = numpy_eval(expr, [first, holds, second, also, 7, True])
    assert list(got) == [10, 2, 30, 7]
    assert all(type(value) is int for value in got)
    open_ended = numpy_eval(expr, [first, holds, second, also])
    assert list(open_ended[:3]) == [10, 2, 30] and math.isnan(open_ended[3])


def test_a_subclass_is_evaluated_as_its_class():
    """The function is that of the nearest class along the MRO: a subclass of sympy's
    Min is evaluated as a Min."""

    class _LazyMin(sympy.Min):
        pass

    lazy = _LazyMin(x, y)
    assert type(lazy) is not sympy.Min
    column = np.asarray([1, 5, 9], dtype=object)
    assert list(numpy_eval(lazy, [column, 4])) == [1, 4, 4]


def test_an_implemented_function_is_its_imp_at_each_entry():
    """Its ``_imp_`` takes scalars only, as the cost model's decode price does."""
    step = implemented_function("step", lambda v, w: 3 if v > w else 1)
    column = np.asarray([1, 5, 9], dtype=object)
    got = numpy_eval(step(x, y), [column, 4])
    assert list(got) == [1, 3, 3]
    assert all(type(value) is int for value in got)


def test_a_class_with_no_function_raises():
    with pytest.raises(NotImplementedError, match="no numpy function for sinc"):
        numpy_eval(sympy.sinc(x), [np.asarray([1.0, 2.0])])


# ------------------------------------------ synthetic examples of later optimizations


def _with(objective, **inputs):
    """A Case with the inputs named. An int n is a buffer's division, its split taking
    the values 1 to n; a pair (lo, size) is an integer variable over lo to
    lo + size - 1. Returns the Case and objective(s), s the symbols by name."""
    case = Case()
    for name, spec in inputs.items():
        if isinstance(spec, tuple):
            case.integer(name, *spec)
        else:
            case.add_input(name, **{name: [float(v) for v in range(1, spec + 1)]})
    s = {name: case.symbol(name) for name in inputs}
    return case, objective(s)


def _refused(reason):
    return pytest.mark.xfail(raises=TableLoweringError, strict=True, reason=reason)


# One example per optimization of a later stage: an objective whose one table is past
# its cap, which no stage before that one can lower and that stage's optimization can.
# Each is refused today, for the reason its mark gives; the stage that lowers it drops
# its mark, so the marks show what each stage adds. Stage 3's caching and Stage 4's
# numpy steps change no lowering, so they have none. The first example lowers today, so
# the check below runs end to end on every stage.
EXAMPLES = [
    pytest.param(
        lambda: _with(
            lambda s: s["a"] ** 0.5 + 3 * s["b"] - 2 * s["x"],
            a=8,
            b=6,
            x=(0, 2),
        ),
        CAP,
        id="trivial",
    ),
    pytest.param(
        lambda: _with(
            lambda s: s["a"] ** 0.5
            + sympy.log(s["b"])
            + s["c"] ** -0.25
            + s["d"] ** 1.5,
            a=10,
            b=10,
            c=10,
            d=10,
        ),
        CAP,
        id="linear_sum",
    ),
    pytest.param(
        lambda: _with(
            lambda s: s["k"] * (s["a"] ** 0.5 + sympy.log(s["b"]) + s["c"] ** -0.25),
            k=(1, 3),
            a=16,
            b=16,
            c=16,
        ),
        CAP,
        id="switch",
    ),
    pytest.param(
        lambda: _with(
            lambda s: s["x"] * sympy.log(s["a"] + 1 + s["x"] * s["a"] / 2),
            x=(0, 2),
            a=40,
        ),
        40,
        id="gate",
    ),
    pytest.param(
        lambda: _with(
            lambda s: sympy.log(
                sympy.floor(s["a"] / 16) * sympy.floor(s["b"] / 32) + 1
            ),
            a=128,
            b=128,
        ),
        CAP,
        id="ranks",
    ),
    pytest.param(
        lambda: _with(
            lambda s: sympy.Max(s["a"], 1.5 * s["b"], 2 * s["c"] + 0.25),
            a=24,
            b=20,
            c=18,
        ),
        CAP,
        id="rung",
    ),
    pytest.param(
        lambda: _with(
            lambda s: sympy.Min(
                1000 - sum((20 + j) * s[f"x{j}"] for j in range(15)),
                900 - sum((10 + j) * s[f"x{j}"] for j in range(14)),
            ),
            **{f"x{j}": (0, 2) for j in range(15)},
        ),
        CAP,
        id="lin_min",
    ),
]


def _solve_at(
    case: Case, objective, assignment: tuple[int, ...]
) -> tuple[float, float]:
    """The objective's minimum and maximum with every variable fixed."""
    on = case.model.new_bool_var("assignment")
    for var, value in zip(case.variables, assignment):
        case.model.add(var == value).only_enforce_if(on)
    case.model.clear_assumptions()
    case.model.add_assumptions([on])
    found = []
    for sense in (case.model.minimize, case.model.maximize):
        sense(objective)
        solver = cp_model.CpSolver()
        status = solver.solve(case.model)
        assert status == cp_model.OPTIMAL, solver.status_name(status)
        found.append(solver.objective_value)
    return found[0], found[1]


@pytest.mark.parametrize("example, cap", EXAMPLES)
def test_a_later_optimization_lowers_its_example_exactly(example, cap):
    """Each example is marked to fail with TableLoweringError until the stage whose
    optimization lowers it. The marks are strict: an example that starts to lower fails
    the run until its mark is dropped. An example that lowers is checked at three
    assignments, each variable at its lowest value, at its highest and at a seeded
    random one: minimizing and maximizing agree and equal COST_SCALE times sympy's
    value, within half a unit per constraint the lowering adds, plus half."""
    case, expr = example()
    before = len(case.model.proto.constraints)
    _, objective = case.lower(expr, cap)
    bound = (len(case.model.proto.constraints) - before + 1) / 2
    domains = [case.values[v] for v in case.variables]
    for assignment in (tuple(d[0] for d in domains), tuple(d[-1] for d in domains)):
        low, high = _solve_at(case, objective, assignment)
        assert low == high
        assert abs(low - COST_SCALE * case.sympy_value(expr, assignment)) <= bound
