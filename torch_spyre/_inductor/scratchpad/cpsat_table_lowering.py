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

"""A cost expression lowered to a CP-SAT objective from exact tables.

Every cost value is computed before the solve, in floating point, and CP-SAT only
works out which entry of a table applies: ``value == values[index]``. Three layers:

- values: ``Index``, a position, and ``AbstractRealization``, what a node is realized
  as: a list on a position or a linear form of its operands;
- the printer: ``TableLowering``, a ``Printer`` whose print of a node is the
  node's realization, over a sympy or a symengine expression alike: it builds and
  tests nodes through ``symbolics.sym``, the algebra the objective was built in. It prints a node's operands first, reads their tables, and
  computes the node's list on a position it builds from the node's inputs;
- the build: a realization's ``cp_expr`` rounds it onto ``COST_SCALE`` and adds it to
  the model. Each ``cp_expr`` but a leaf position's is a ``memoize_method``, so a
  position or realization held by several readers is built once per model. The memo
  holds every model a realization is built in for as long as the realization lives,
  and a printer and its realizations live for one objective. Only ``cp_expr``
  methods touch the model.

A sum stays linear, so no table crosses two of its terms. A product of several
operands is gated by one that reads a boolean literal only and is 0 at one of its
values: its rest is the product with the literal at the other, so no table reads the
literal, and it is a switch on the literal whose values are 0 and 1. A relayout
charge is gated by its literal too. Any other product that divides is one table,
divided once. Any other product is a switch on one of its operands where that has
fewer entries than its one table, so no table crosses that factor and the rest. A
Piecewise with no table over its inputs is the sum of its arms, each a switch on
whether it is the arm taken, so only its conditions are tabulated; an And or Or with
no table over its inputs is by rung on false and true, the min or max of its
operands' truth. Any
other node is a table, and a parent that reads a sum or a switch as a list reads the
node's table, which the printer makes from the node's operands' tables
(TableLowering.table). A table is over the node's inputs, over its operands'
positions, each ranked to its distinct values, or, for a Min or Max, by rung: its
ladder at the min or max of its operands' positions on it. It takes the way with the
fewest entries (rule 3), the next where that one's list is not finite, and is
refused when none fits the cap. Its list is the node computed from its operands'
tables as lambdify computes it (lambdify_value): a product and a power by their
structure, any other class by the numpy core's function of it (numpy_eval); a class
the core has no function for is refused. The CP-SAT layout solver lowers its cost
objective through ``lower_cost_with_tables``.
"""

from __future__ import annotations

import math
import operator
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, reduce
from typing import TYPE_CHECKING, Any, Self, TypeAlias, TypeGuard

import numpy as np
import sympy
from sympy.core.function import AppliedUndef
from sympy.printing.printer import Printer

from torch_spyre._inductor.scratchpad.plan_solver import RelayoutCharge
from torch_spyre._inductor.scratchpad.symbolics import Expr, sym

if TYPE_CHECKING:
    from ortools.sat.python import cp_model
else:
    try:
        from ortools.sat.python import cp_model
    except ImportError:  # pragma: no cover - only where ortools is not installed
        cp_model = None  # the solver never lowers then: CpSatLayoutSolver refuses

# One cost unit is COST_SCALE objective units: a table entry is
# rint(COST_SCALE * value).
COST_SCALE = 1024
# The largest table entry: a sum of thousands of entries stays inside int64.
MAX_ENTRY = 2**50
# A switch writes a fraction p / q, q <= MAX_DENOMINATOR, each p * w < MAX_PRODUCT.
MAX_DENOMINATOR = 2**24
MAX_PRODUCT = 2**60
# A Min or Max whose parent reads it linearly stays linear where that needs under
# 1/LINEAR_MARGIN of its table's entries (rule 3): a table searches faster on a near
# tie.
LINEAR_MARGIN = 2

# What CP-SAT takes as a linear expression: a LinearExpr, an IntVar or an int.
CpExpr: TypeAlias = "cp_model.LinearExprT"


class TableLoweringError(Exception):
    """An objective the tables cannot lower. ``node`` is the sympy node refused, or
    None when the refusal names none; ``reason`` says why.

    It subclasses none of RuntimeError, TypeError and ValueError, so an ``except``
    around the objective that catches those cannot turn it into a different solve.
    The CP-SAT solver catches it by name, and only where
    ``config.cpsat_table_lowering_fallback`` asks for its ladder objective instead.
    """

    def __init__(self, node: sympy.Basic | None, reason: str) -> None:
        super().__init__(reason if node is None else f"{reason}: {node}")
        self.node = node
        self.reason = reason


class memoize_method:
    """Descriptor that memoizes a method separately for each instance.

    The cache lives in the instance ``__dict__``, so it is freed with the
    instance and never shared between instances.
    """

    def __init__(self, func):
        self.func = func

    def __get__(self, instance, owner):
        if instance is None:
            return self
        bound_cache = cache(self.func.__get__(instance, owner))
        # Shadow the descriptor so later lookups hit the cached method directly.
        instance.__dict__[self.func.__name__] = bound_cache
        return bound_cache


# --------------------------------------------------------------------------- values


class Index(ABC):
    """A position: a map from the inputs' values to 0 .. size - 1. Each kind of step is
    a frozen dataclass holding the positions it is made from, so equal steps are one
    position."""

    size: int  # the number of positions

    @abstractmethod
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        """The position in model, its parts read through their cp_expr. A step's is a
        memoize_method, built once per model; a leaf's adds nothing to the model, so
        it is not."""

    @abstractmethod
    def entries(self) -> int:
        """The entries of the lookups it is read through."""

    @abstractmethod
    def inputs(self) -> tuple[InputIndex, ...]:
        """The input positions it is made from."""

    @abstractmethod
    def on_grid(self, grid: Mapping[Index, np.ndarray]) -> Any:
        """The position at every point of grid, which holds each input position's
        coordinate there: what cp_expr builds, computed."""


@dataclass(frozen=True)
class InputIndex(Index):
    """A leaf: a variable's own position, v - lo, for a variable whose values run from
    lo to lo + size - 1."""

    var: cp_model.IntVar
    size: int
    lo: int = 0

    def entries(self) -> int:
        return 0

    def inputs(self) -> tuple[InputIndex, ...]:
        return (self,)

    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        return self.var - self.lo if self.lo else self.var

    def on_grid(self, grid: Mapping[Index, np.ndarray]) -> Any:
        return grid[self]


@dataclass(frozen=True)
class UnitIndex(Index):
    """A leaf: the one position of a constant, on no input."""

    size: int = field(default=1, init=False)

    def entries(self) -> int:
        return 0

    def inputs(self) -> tuple[InputIndex, ...]:
        return ()

    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        return 0

    def on_grid(self, grid: Mapping[Index, np.ndarray]) -> Any:
        return 0


@dataclass(frozen=True)
class CombineIndex(Index):
    """left * right.size + right: linear, as right.size is a constant."""

    left: Index
    right: Index
    size: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", self.left.size * self.right.size)

    def entries(self) -> int:
        return self.left.entries() + self.right.entries()

    def inputs(self) -> tuple[InputIndex, ...]:
        return self.left.inputs() + self.right.inputs()

    @memoize_method
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        left = self.left.cp_expr(model)
        return left * self.right.size + self.right.cp_expr(model)

    def on_grid(self, grid: Mapping[Index, np.ndarray]) -> Any:
        return self.left.on_grid(grid) * self.right.size + self.right.on_grid(grid)


@dataclass(frozen=True)
class CompactIndex(Index):
    """remap[parent]: one lookup onto fewer positions, as an entry's value's rank."""

    parent: Index
    remap: tuple[int, ...]
    size: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", max(self.remap) + 1)

    def entries(self) -> int:
        return len(self.remap) + self.parent.entries()

    def inputs(self) -> tuple[InputIndex, ...]:
        return self.parent.inputs()

    @memoize_method
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        rank = model.new_int_var(0, self.size - 1, "rank")
        model.add_element(self.parent.cp_expr(model), list(self.remap), rank)
        return rank

    def on_grid(self, grid: Mapping[Index, np.ndarray]) -> Any:
        return np.asarray(self.remap)[self.parent.on_grid(grid)]


@dataclass(frozen=True)
class ExtremeIndex(Index):
    """The max of rungs, positions on one ascending ladder of size values, or their
    min where is_min: the ladder keeps order, so the Max of the rungs is the rung of
    the Max."""

    rungs: tuple[Index, ...]
    is_min: bool
    size: int

    def entries(self) -> int:
        return sum(rung.entries() for rung in self.rungs)

    def inputs(self) -> tuple[InputIndex, ...]:
        return tuple(i for rung in self.rungs for i in rung.inputs())

    @memoize_method
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        rung = model.new_int_var(0, self.size - 1, "rung")
        rungs = [r.cp_expr(model) for r in self.rungs]
        if self.is_min:
            model.add_min_equality(rung, rungs)
        else:
            model.add_max_equality(rung, rungs)
        return rung

    def on_grid(self, grid: Mapping[Index, np.ndarray]) -> Any:
        pick = np.minimum if self.is_min else np.maximum
        return reduce(pick, (rung.on_grid(grid) for rung in self.rungs))


def _read_only(values: Any, index: Index) -> np.ndarray:
    """values as a read-only list of index's size: bool when they are bool, as a
    condition's are, and float otherwise."""
    array = np.asarray(values)
    array = np.array(array, dtype=bool if array.dtype == bool else float)
    if array.shape != (index.size,):
        raise ValueError(
            f"a list of shape {array.shape} on an index of size {index.size}"
        )
    array.setflags(write=False)
    return array


def _steps_evenly(entries: Sequence[float] | np.ndarray) -> bool:
    """Whether entries are affine in their position, each the one before it plus one
    step, as one entry and any two are."""
    return len(np.unique(np.diff(np.asarray(entries)))) <= 1


def _rounded(values: Any) -> list[int]:
    """values rounded onto COST_SCALE."""
    scaled = np.rint(COST_SCALE * np.asarray(values, dtype=float))
    largest = float(np.max(np.abs(scaled)))
    if largest > MAX_ENTRY:
        raise TableLoweringError(
            None, f"a table entry of {largest:.3g}, past 2^50 = {MAX_ENTRY}"
        )
    return [int(v) for v in scaled]


class AbstractRealization(ABC):
    """How the printer builds a node into a model: a list on a position, a sum or a
    switch. It holds only finite values."""

    @abstractmethod
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        """The realization in model, in COST_SCALE units, its operands read through
        their cp_expr. Each kind's is a memoize_method: a realization that several
        readers hold is one expression per model."""

    @abstractmethod
    def scaled(self, factor: float) -> AbstractRealization:
        """factor times the realization, applied in float before any rounding."""

    @abstractmethod
    def bounds(self) -> tuple[int, int]:
        """Its lowest and highest value in a model."""

    @abstractmethod
    def entries(self) -> int:
        """The table entries it adds to a model, which a node's choice weighs."""

    def sum_key(self) -> Hashable:
        """In a sum, terms with one key are one term (joined). By default the
        realization itself: a term of its own."""
        return self

    def joined(self, others: Sequence[Self]) -> AbstractRealization:
        """It and others, which have its sum_key, as one term. By default others are
        itself again, so the term is it times their count."""
        return self.scaled(1 + len(others))


@dataclass(frozen=True, eq=False, kw_only=True)
class TableRealization(AbstractRealization):
    """values[index]: a read-only list, one value per entry of index: bool for a
    condition, float for any other node."""

    values: np.ndarray
    index: Index

    def __post_init__(self) -> None:
        values = _read_only(self.values, self.index)
        if not np.all(np.isfinite(values)):
            raise TableLoweringError(None, "a value that is not finite")
        object.__setattr__(self, "values", values)

    @memoize_method
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        """A constant or affine list adds no table; any other is one add_element."""
        entries = _rounded(self.values)
        if _steps_evenly(entries):
            step = entries[1] - entries[0] if len(entries) > 1 else 0
            if step == 0:
                return entries[0]
            return entries[0] + step * self.index.cp_expr(model)
        target = model.new_int_var_from_domain(
            cp_model.Domain.from_values(sorted(set(entries))), "table"
        )
        model.add_element(self.index.cp_expr(model), entries, target)
        return target

    def scaled(self, factor: float) -> TableRealization:
        with np.errstate(over="ignore"):  # inf is refused by TableRealization
            return TableRealization(values=factor * self.values, index=self.index)

    def bounds(self) -> tuple[int, int]:
        entries = _rounded(self.values)
        return min(entries), max(entries)

    def entries(self) -> int:
        """What cp_expr builds, read from its list rounded onto COST_SCALE: its list
        and its position's lookups, only the lookups where the list is affine, and
        nothing where it is one value."""
        rounded = np.rint(COST_SCALE * np.asarray(self.values, dtype=float))
        if not _steps_evenly(rounded):
            return len(self.values) + self.index.entries()
        return 0 if np.all(rounded == rounded[0]) else self.index.entries()

    def sum_key(self) -> Index:
        """Its position: lists on one position are added in float, one lookup and one
        rounding."""
        return self.index

    def joined(self, others: Sequence[Self]) -> TableRealization:
        with np.errstate(over="ignore"):  # inf is refused by TableRealization
            values = sum((other.values for other in others), self.values)
        return TableRealization(values=values, index=self.index)


@dataclass(frozen=True, eq=False)
class SumRealization(AbstractRealization):
    """sum(terms). A constant is a term on a UnitIndex."""

    terms: tuple[AbstractRealization, ...]

    @memoize_method
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        total = 0
        exprs = []
        for term in self.terms:
            expr = term.cp_expr(model)
            if isinstance(expr, int):
                total += expr
            else:
                exprs.append(expr)
        return cp_model.LinearExpr.sum(exprs) + total if exprs else total

    def scaled(self, factor: float) -> SumRealization:
        terms = tuple(term.scaled(factor) for term in self.terms)
        return SumRealization(terms)

    def bounds(self) -> tuple[int, int]:
        ends = [term.bounds() for term in self.terms]
        return sum(end[0] for end in ends), sum(end[1] for end in ends)

    def entries(self) -> int:
        return sum(term.entries() for term in self.terms)


@dataclass(frozen=True, eq=False)
class SwitchRealization(AbstractRealization):
    """values[index] * rest: a product on one of its factors (rule 4), or a gate on
    its 0/1 literal, values 0 and 1 (rule 5). The rest is collapsed once into w, and
    one true/false per value, on where index takes it, sets g to the value times w. No
    table crosses index and rest."""

    values: tuple[float, ...]
    index: Index
    rest: AbstractRealization

    @memoize_method
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        """A whole value is g == v * w; a fraction, p / q with q = denominator(), is
        the floor: q * g <= p * w <= q * g + q - 1. A rest of several terms that a
        value other than 0 or 1 multiplies is one variable w, so p multiplies one
        coefficient, not each term's: CP-SAT 9.15's presolve calls a model with p
        times a list's step past 2^31 infeasible."""
        scales = any(value not in (0.0, 1.0) for value in self.values)
        if scales:
            w = _one_variable(model, self.rest, "rest")
        else:
            w = self.rest.cp_expr(model)
        q = self.denominator()
        g = model.new_int_var(*self.bounds(), "switch")
        for value, case in zip(self.values, self._cases(model)):
            if value.is_integer():
                model.add(g == int(value) * w).only_enforce_if(case)
            else:
                p = round(value * q)
                model.add(q * g <= p * w).only_enforce_if(case)
                model.add(p * w <= q * g + q - 1).only_enforce_if(case)
        return g

    def _cases(self, model: cp_model.CpModel) -> list[cp_model.IntVar]:
        """One true/false per value, true where index takes it: a 0/1 literal's own
        variable and its negation, or new ones mapped onto index. A 0/1 variable is
        its own two cases on every switch on it, a gate (rule 5) or a product's
        switch on a factor that reads it (rule 4), so neither adds a case."""
        if _is_literal(self.index):
            return [self.index.var.negated(), self.index.var]
        cases = [model.new_bool_var("case") for _ in self.values]
        model.add_map_domain(self.index.cp_expr(model), cases)
        return cases

    def scaled(self, factor: float) -> SwitchRealization:
        rest = self.rest.scaled(factor)
        return SwitchRealization(self.values, self.index, rest)

    @memoize_method
    def bounds(self) -> tuple[int, int]:
        """Memoized, and its rest's read once: a switch inside a switch reads it
        again, so a chain of switches is otherwise exponential in its depth."""
        q = self.denominator()
        rest = self.rest.bounds()
        ends = [
            int(value) * end if value.is_integer() else round(value * q) * end // q
            for value in self.values
            for end in rest
        ]
        return min(ends), max(ends)

    def entries(self) -> int:
        """Its rest's, its index's lookups, and one per case a literal does not
        give."""
        cases = 0 if _is_literal(self.index) else len(self.values)
        return self.rest.entries() + cases + self.index.entries()

    def sum_key(self) -> tuple[Index, tuple[float, ...]]:
        """Its factor: switches on one factor are one switch over their rests' sum."""
        return self.index, self.values

    def joined(self, others: Sequence[Self]) -> SwitchRealization:
        rest = _sum([switch.rest for switch in (self, *others)])
        return SwitchRealization(self.values, self.index, rest)

    def denominator(self) -> int:
        """q: 1 when every value is whole, otherwise the largest power of two up to
        MAX_DENOMINATOR that keeps every p * w under MAX_PRODUCT."""
        widest = max(abs(end) for end in self.rest.bounds())
        q = 1 if all(v.is_integer() for v in self.values) else MAX_DENOMINATOR
        while max(abs(round(v * q)) for v in self.values) * widest >= MAX_PRODUCT:
            if q == 1:
                raise TableLoweringError(None, "a switched product past 2^60")
            q //= 2
        return q


@dataclass(frozen=True, eq=False)
class ExtremeRealization(AbstractRealization):
    """A Min (is_min) or Max kept linear: one lin_min or lin_max of its operands, each
    behind a variable of its own. Its parent reads it linearly, as a sum, a constant,
    a switch's rest, or another Min or Max kept linear does; any other parent reads
    its table."""

    is_min: bool
    operands: tuple[AbstractRealization, ...]

    @memoize_method
    def cp_expr(self, model: cp_model.CpModel) -> CpExpr:
        """Each operand one variable: a long sum inside lin_max made CP-SAT's presolve
        run out of memory."""
        operands = [_one_variable(model, o, "term") for o in self.operands]
        target = model.new_int_var(*self.bounds(), "min" if self.is_min else "max")
        if self.is_min:
            model.add_min_equality(target, operands)
        else:
            model.add_max_equality(target, operands)
        return target

    def scaled(self, factor: float) -> ExtremeRealization:
        """A negative factor turns a Min into a Max."""
        operands = tuple(operand.scaled(factor) for operand in self.operands)
        return ExtremeRealization(self.is_min == (factor >= 0), operands)

    def bounds(self) -> tuple[int, int]:
        ends = [operand.bounds() for operand in self.operands]
        pick = min if self.is_min else max
        return pick(lo for lo, _ in ends), pick(hi for _, hi in ends)

    def entries(self) -> int:
        """Its operands' entries only: rule 3 weighs table entries, and the variables
        and the one lin_min or lin_max it adds are not counted."""
        return sum(operand.entries() for operand in self.operands)


def _one_variable(
    model: cp_model.CpModel, realization: AbstractRealization, name: str
) -> CpExpr:
    """realization's expression in model as one variable, or the number it is."""
    expr = realization.cp_expr(model)
    if isinstance(expr, (int, cp_model.IntVar)):
        return expr
    var = model.new_int_var(*realization.bounds(), name)
    model.add(var == expr)
    return var


# --------------------------------------------------------------------- a node's list


def _values(expr: sympy.Basic, count: int, lists: list[np.ndarray]) -> np.ndarray:
    """expr's list of count values, computed from its operands' lists as lambdify
    computes it (lambdify_value): bool for a condition, float otherwise. A
    RecursionError is left to TableLowering.print."""
    dtype = bool if _is_condition(expr) else float
    with np.errstate(all="ignore"):
        try:
            result = np.asarray(lambdify_value(expr, lists), dtype=dtype)
        except RecursionError:
            raise
        except Exception as exc:
            raise TableLoweringError(
                expr, f"no value ({type(exc).__name__}: {exc})"
            ) from exc
    return np.broadcast_to(result, (count,)).astype(dtype)


def _combined(positions: Sequence[Index]) -> Index:
    """positions as one position, the last fastest; a UnitIndex for none."""
    index = positions[0] if positions else UnitIndex()
    for position in positions[1:]:
        index = CombineIndex(index, position)
    return index


def _grid(positions: Sequence[Index]) -> dict[Index, np.ndarray]:
    """Each position's coordinate at every joint assignment of positions, row-major,
    the last fastest."""
    shape = tuple(p.size for p in positions)
    return dict(zip(positions, np.indices(shape).reshape(len(shape), -1)))


def _values_at(
    table: TableRealization, index: Index, grid: Mapping[Index, np.ndarray]
) -> np.ndarray:
    """table's list at each entry of index; grid holds the coordinates of the
    positions index combines."""
    # On a UnitIndex too a constant is broadcast: numpy computes x**0.5 as sqrt(x)
    # only for a broadcast exponent, and both sides of a tie must take one path.
    if table.index == index and index != UnitIndex():
        return table.values
    at = grid[table.index] if table.index in grid else table.index.on_grid(grid)
    return np.broadcast_to(table.values[at], (index.size,))


def _compacted(parts: Sequence[TableRealization]) -> list[TableRealization]:
    """parts, where they are on two or more positions, each rewritten on its
    position's rank: one entry per unique row of the parts on that position
    (_compact_to_unique_rows). A single position is kept as it is, since its rank's
    lookup would be as long as the list it saves, and a constant stays a constant."""
    on: dict[Index, list[int]] = {}
    for i, part in enumerate(parts):
        if part.index != UnitIndex():
            on.setdefault(part.index, []).append(i)
    compacted = list(parts)
    if len(on) > 1:
        for index, members in on.items():
            rank, lists = _compact_to_unique_rows(
                index, [parts[i].values for i in members]
            )
            for i, values in zip(members, lists):
                compacted[i] = TableRealization(values=values, index=rank)
    return compacted


def _input_positions(parts: Sequence[TableRealization]) -> list[Index]:
    """The input positions parts are made from, ordered by variable; a UnitIndex for
    none."""
    inputs = {i for part in parts for i in part.index.inputs()}
    return sorted(inputs, key=lambda i: i.var.index) or [UnitIndex()]


def _own_positions(parts: Sequence[TableRealization]) -> list[Index]:
    """The positions parts are on, each once in the order met, constants skipped; a
    UnitIndex for none."""
    positions = (part.index for part in parts if part.index != UnitIndex())
    return list(dict.fromkeys(positions)) or [UnitIndex()]


def _size(positions: Sequence[Index]) -> int:
    return math.prod(position.size for position in positions)


def _layouts(
    parts: Sequence[TableRealization],
) -> list[tuple[list[Index], list[TableRealization]]]:
    """The layouts of a table from parts, each its positions and the parts read on
    them: over the parts' inputs, and over the positions of the parts compacted
    (_compacted) where those are not the inputs."""
    inputs = _input_positions(parts)
    layouts = [(inputs, list(parts))]
    compacted = _compacted(parts)
    if set(_own_positions(compacted)) != set(inputs):
        layouts.append((_own_positions(compacted), compacted))
    return layouts


def _tabulated(
    expr: sympy.Basic,
    parts: Sequence[TableRealization],
    cap: int,
    made: Sequence[TableRealization] = (),
) -> TableRealization:
    """expr's cheapest table from parts (_cheapest), refused where none fits cap."""
    table = _cheapest(expr, parts, cap, made)
    if table is None:
        over_inputs, *own = [_size(positions) for positions, _ in _layouts(parts)]
        raise TableLoweringError(
            None,
            f"one table over its inputs would hold {over_inputs} entries, past the cap "
            f"of {cap}"
            + "".join(f", and one from its parts {size}" for size in own)
            + " (raise the cap with CPSAT_TABLE_CAP, or set "
            "CPSAT_TABLE_LOWERING_FALLBACK=1 to solve by the ladder objective)",
        )
    return table


def _cheapest(
    expr: sympy.Basic,
    parts: Sequence[TableRealization],
    cap: int,
    made: Sequence[TableRealization] = (),
) -> TableRealization | None:
    """expr's table within cap from parts, its operands' tables, on one of its
    layouts (_layouts) or one of made, tables already made: the one with the fewest
    entries, its list's and its lookups' (rule 3), a layout over one made on a tie
    and the inputs over the compacted; None where none fits. A layout's list is
    expr computed from the parts' lists on it (_values), and only the layout taken is
    computed, but where its list is not finite the next is: a compacted layout whose
    positions share an input also holds rows no assignment reaches."""
    layouts = _layouts(parts)
    sizes = [_size(positions) for positions, _ in layouts]
    made = [table for table in made if table.index.size <= cap]
    fitting = sorted(
        (
            (_size(positions) + sum(p.entries() for p in positions), positions, read)
            for (positions, read), size in zip(layouts, sizes)
            if size <= cap
        ),
        key=lambda f: f[0],
    )
    cheapest = min(made, key=lambda table: table.entries(), default=None)
    for entries, positions, read in fitting:
        if cheapest is not None and cheapest.entries() < entries:
            break
        index, grid = _combined(positions), _grid(positions)
        lists = [_values_at(part, index, grid) for part in read]
        values = _values(expr, index.size, lists)
        if np.all(np.isfinite(values)):
            return TableRealization(values=values, index=index)
    if cheapest is not None:
        return cheapest
    if not fitting:
        return None
    return TableRealization(values=values, index=index)


def _by_rung(parts: Sequence[TableRealization], is_min: bool) -> TableRealization:
    """A Min (is_min) or Max of parts by rung (rule 1): its ladder, the values it can
    take ascending, at the min or max of each part's rung on it. A Max is never below
    its largest part's minimum, so a value under that bound is clamped to it, and a Min
    mirrors it. So a part on no input only sets the bound, and a part at the bound
    everywhere decides nothing. Parts on one position are one rung."""
    pick = np.minimum if is_min else np.maximum
    on: dict[Index, np.ndarray] = {}
    for part in parts:
        values = part.values
        on[part.index] = pick(on[part.index], values) if part.index in on else values
    ends = [values.max() if is_min else values.min() for values in on.values()]
    bound = min(ends) if is_min else max(ends)
    ladder = np.unique(np.concatenate([pick(values, bound) for values in on.values()]))
    still = len(ladder) - 1 if is_min else 0  # the rung that decides nothing
    rungs: list[Index] = []
    for index, values in on.items():
        remap = tuple(np.searchsorted(ladder, pick(values, bound)).tolist())
        if set(remap) != {still}:
            identity = remap == tuple(range(index.size))
            rungs.append(index if identity else CompactIndex(index, remap))
    if len(rungs) > 1:
        return TableRealization(
            values=ladder, index=ExtremeIndex(tuple(rungs), is_min, len(ladder))
        )
    return TableRealization(values=ladder, index=rungs[0] if rungs else UnitIndex())


# ------------------------------------------------------------------ the numpy core
# A node's value from its operands' values (numpy_eval): a number, a truth value, or
# a numpy array of them, one entry per position, every function working entry by
# entry and a number standing for itself at every entry.


def _pairwise(binary: Callable[[Any, Any], Any]) -> Callable[..., Any]:
    """An n-ary function from a binary numpy one, applied pairwise from the left."""
    return lambda *values: reduce(binary, values)


def _floats(function: Callable[..., Any]) -> Callable[..., Any]:
    """function over its operands as floats. numpy's log, exp and rint have no loop for
    an object column, which an implemented function's values are."""
    return lambda *values: function(*(np.asarray(v, dtype=float) for v in values))


def _piecewise(*parts: Any) -> Any:
    """A Piecewise from its arms' values and conditions, value then condition, in
    order: each entry takes the first arm whose condition holds, and NaN where none
    does. An arm that holds everywhere, as a default arm's ``True`` does, is taken as
    it is."""
    values, conditions = parts[0::2], parts[1::2]
    result = values[-1]
    if not np.all(conditions[-1]):
        result = np.where(conditions[-1], result, np.nan)
    for value, condition in zip(reversed(values[:-1]), reversed(conditions[:-1])):
        result = np.where(condition, value, result)
    return result


def _relayout_charge(is_lx: Any, division: Any, *prices: Any) -> Any:
    """``RelayoutCharge(is_lx, division, *prices)``: is_lx times the price at the
    division, 0 at a division past the prices, the division rounded to the nearest
    integer as the class's own ``_imp_`` rounds it."""
    index = _floats(np.rint)(division)
    priced = [index == i for i in range(len(prices))]
    return is_lx * (np.select(priced, prices, default=0.0) if priced else 0.0)


# Add and the relationals are Python's own: a numpy array takes them entry by entry.
# log and exp are numpy's over floats, so their operands are made floats first. A Mul
# and a Pow are lambdify_value's, by their nodes. Keyed by class name, which sympy and
# symengine share, so one map serves an objective built in either (symbolics): Eq is
# Equality, Ne Unequality, Lt StrictLessThan, and so on. symengine writes exp(x) as
# Pow(E, x), and Gt and Ge as StrictLessThan and LessThan with the sides swapped.
NUMPY_FUNC_MAP: dict[str, Callable[..., Any]] = {
    "Add": lambda *values: sum(values),
    "Abs": np.abs,
    "Min": _pairwise(np.minimum),
    "Max": _pairwise(np.maximum),
    "floor": np.floor,
    "ceiling": np.ceil,
    "log": _floats(np.log),
    "exp": _floats(np.exp),
    "Equality": operator.eq,
    "Unequality": operator.ne,
    "StrictLessThan": operator.lt,
    "LessThan": operator.le,
    "StrictGreaterThan": operator.gt,
    "GreaterThan": operator.ge,
    "And": _pairwise(np.logical_and),
    "Or": _pairwise(np.logical_or),
    "Not": np.logical_not,
    "ITE": np.where,
    "Piecewise": _piecewise,
    "KroneckerDelta": np.equal,
    RelayoutCharge.__name__: _relayout_charge,
}


def numpy_eval(expr: sympy.Basic, values: Sequence[Any]) -> Any:
    """expr's value from values, the values of operands(expr) in order. Its function
    is that of the first of its dispatch names (``sym.dispatch_names``: its class's,
    then along its MRO) that has one, or else an implemented function's ``_imp_``,
    which takes scalars, at each entry. Raises NotImplementedError, naming the class,
    when it has neither."""
    for name in sym.dispatch_names(expr):
        function = NUMPY_FUNC_MAP.get(name)
        if function is not None:
            return function(*values)
    imp = sym.implementation(expr)
    if imp is not None:
        return np.vectorize(imp, otypes=[object])(*values)
    raise NotImplementedError(f"no numpy function for {type(expr).__name__}: {expr}")


# ---------------------------------------------------------------------- the printer


@dataclass(frozen=True)
class _GateProduct:
    """A gated product's table (TableLowering._gated): on, the gate's placeholder, 1
    where the literal is at its kept value and 0 at the other, times kept, the product
    at the kept value. One product of exactly these two operands in either library,
    as ``Mul(on, kept, evaluate=False)`` is in sympy and nothing is in symengine,
    whose Mul flattens kept's factors into a wider table."""

    on: Expr
    kept: Expr


def _is_condition(expr: sympy.Basic) -> bool:
    """Whether expr is a condition: a relational, a logical operation, true or false,
    and not a symbol."""
    return isinstance(expr, sym.Boolean) and not isinstance(expr, sym.Symbol)


def divides(factor: sympy.Basic) -> bool:
    """Whether factor, a factor of a Mul, is one lambdify prints it dividing by: a
    power with a negative rational exponent. A rational coefficient is not: lambdify
    prints a/49 as (1/49)*a."""
    return (
        isinstance(factor, sym.Pow)
        and bool(factor.exp.is_Rational)
        and bool(factor.exp.is_negative)
    )


def factors(expr: sympy.Mul) -> Sequence[sympy.Basic]:
    """expr's factors in the order lambdify multiplies them (``sym.ordered_factors``):
    sympy's as_ordered_factors() for three or more, symengine's own order, its
    coefficient first."""
    return sym.ordered_factors(expr)


def operands(expr: Expr | _GateProduct) -> list[Expr]:
    """The nodes whose values lambdify_value(expr, ...) takes, in order: a Piecewise's
    arms' values and conditions, value then condition; a Mul's factors in the order
    lambdify multiplies them (factors), one it divides by (divides) as its base; a
    gated product's placeholder and product; any other node's arguments."""
    if isinstance(expr, _GateProduct):
        return [expr.on, expr.kept]
    if isinstance(expr, sym.Piecewise):
        return [part for pair in sym.piecewise_pairs(expr) for part in pair]
    if isinstance(expr, sym.Mul):
        return [factor.base if divides(factor) else factor for factor in factors(expr)]
    return list(expr.args)


def lambdify_value(expr: Expr | _GateProduct, values: Sequence[Any]) -> Any:
    """expr's value from values, the values of operands(expr) in order, as lambdify
    computes it: a Mul (_product) and a Pow (_power) by their structure, a gated
    product as its two operands' product, any other node by the numpy core's function
    of its class (numpy_eval)."""
    if isinstance(expr, _GateProduct):
        on, kept = values
        return on * kept
    if isinstance(expr, sym.Mul):
        return _product(expr, values)
    if isinstance(expr, sym.Pow):
        base, exp = values
        return _power(base, expr.exp, exp)
    return numpy_eval(expr, values)


def _power(base: Any, exp: sympy.Basic, value: Any) -> Any:
    """base raised to exp, a symbolic exponent of value value, as lambdify prints it: a
    power of minus a half is 1/sqrt(base). numpy computes base**0.5 as sqrt(base)
    itself, as value is broadcast (_values_at) or a Python float, but has no such path
    for -0.5."""
    if exp == sym.Rational(-1, 2):
        return 1 / np.sqrt(np.asarray(base, dtype=float))[()]
    return base**value


def _product(expr: sympy.Mul, values: Sequence[Any]) -> Any:
    """A Mul from the values of operands(expr), as lambdify prints it: the product of
    the factors it does not divide by, in its printed order, divided once by the
    product of the bases of those it does, each raised to minus its exponent. 98/a is
    2 at a = 49, where 98 * (1/a) is under 2; a/49 is (1/49) * a."""
    above: list[Any] = []
    below: list[Any] = []
    for factor, value in zip(factors(expr), values):
        if divides(factor):
            exp = -factor.exp
            below.append(_power(value, exp, int(exp) if exp.is_Integer else float(exp)))
        else:
            above.append(value)
    return math.prod(above) / math.prod(below) if below else math.prod(above)


class TableLowering(Printer):
    """A Printer whose print of a node is its realization, for an expression of the
    current algebra (``symbolics.sym``), sympy or symengine. A print method
    returns None to decline a node, which is then one table of its operands
    (_operation).

    inputs gives each symbol's variable and the symbol's value at each of the
    variable's values, lowest first; cap bounds one table's entries.
    A printer is for one set of inputs: it keeps each node's realization, so a shared
    subexpression is printed once.
    """

    def __init__(
        self,
        inputs: Mapping[sympy.Symbol, tuple[cp_model.IntVar, Sequence[float]]],
        *,
        cap: int,
    ) -> None:
        super().__init__()
        self.inputs = inputs
        self.cap = cap
        self._realizations: dict[sympy.Basic, AbstractRealization] = {}
        self._tables: dict[sympy.Basic, TableRealization] = {}
        # a gated product's table is its gate's: a Dummy whose table is 1 where the
        # literal is kept and 0 where it is not, times the product at the kept value
        self._gates: dict[sympy.Basic, _GateProduct] = {}
        # one instance per rank, so equal ranks are one lookup
        self._ranks: dict[Index, Index] = {}
        # one instance per rest and scale, so switches that share a rest share it
        self._scaled: dict[tuple[AbstractRealization, float], AbstractRealization] = {}

    def print(self, expr: sympy.Basic) -> AbstractRealization:
        """expr's realization; raises TableLoweringError for what cannot be lowered."""
        try:
            return self._print(expr)
        except RecursionError as exc:
            # No node: printing one this deep into the message would recurse too.
            raise TableLoweringError(
                None,
                "an expression nested too deep to print within the recursion limit "
                f"of {sys.getrecursionlimit()}",
            ) from exc

    def _print(self, expr: sympy.Basic, **kwargs: Any) -> AbstractRealization:
        """The algebra's dispatch (``sym.dispatch``), as sympy's printer dispatches,
        kept by node. A declined node is one table."""
        if expr not in self._realizations:
            try:
                realization = sym.dispatch(self, expr, **kwargs)
                if realization is None:
                    realization = self._operation(expr)
            except TableLoweringError as exc:
                if exc.node is not None:
                    raise
                raise TableLoweringError(expr, exc.reason) from exc
            self._realizations[expr] = realization
        return self._realizations[expr]

    def doprint(self, expr: sympy.Basic) -> str:
        """Refused: this printer's print of a node is a realization, not a string."""
        raise NotImplementedError("TableLowering prints realizations: call print")

    def _print_Symbol(self, expr: sympy.Symbol) -> AbstractRealization:
        """A symbol's column on its variable. A domain with gaps is refused."""
        if expr not in self.inputs:
            raise TableLoweringError(expr, "a symbol with no input")
        var, values = self.inputs[expr]
        if not isinstance(var, cp_model.IntVar):
            raise TableLoweringError(
                expr, f"a variable that is not an IntVar ({type(var).__name__})"
            )
        domain = list(var.proto.domain)  # its intervals, flattened: lowest first
        if len(domain) != 2:
            raise TableLoweringError(expr, "a variable whose domain has gaps")
        lo, hi = domain
        if len(values) != hi - lo + 1:
            raise TableLoweringError(
                expr,
                f"{len(values)} values for a variable with {hi - lo + 1}, {lo} to {hi}",
            )
        index = InputIndex(var, size=len(values), lo=lo)
        try:
            column = TableRealization(values=values, index=index)
        except (TypeError, ValueError) as exc:
            raise TableLoweringError(
                expr, f"values that are not one number each ({exc})"
            ) from exc
        return column

    def _print_Add(self, expr: sympy.Add) -> AbstractRealization | None:
        """A sum kept linear."""
        if not expr.free_symbols:
            return None
        operands = [self._print(operand) for operand in expr.args]
        return _sum(operands)

    def _print_Mul(self, expr: sympy.Mul) -> AbstractRealization | None:
        """A product of several operands is gated (_gated) where one of them is a
        gate, its constants in the gate's rest. Otherwise a product that divides
        (divides), 98*k/a, is declined: one table, divided once (lambdify_value) as
        lambdify prints it, and no table of 1/a, so 98*k/a is 2k at a = 49, where k
        times 98 * (1/49) is under 2k; where an operand has no table, it is a switch
        on that quotient of the others (_divided). Any other product of several
        operands is a switch (_switched), its constants applied to the rest. A constant
        times one operand is the operand scaled in float, as lambdify prints a/49:
        (1/49)*a, and any other product is declined."""
        constants = [factor for factor in factors(expr) if not factor.free_symbols]
        symbolic = [factor for factor in expr.args if factor.free_symbols]
        if len(symbolic) > 1:
            gated = self._gated(expr, expr.args)
            if gated is not None:
                return gated
        if any(divides(factor) for factor in expr.args):
            return self._divided(expr)
        if len(symbolic) == 1:
            realization: AbstractRealization | None = self._print(symbolic[0])
        else:
            realization = self._switched(expr, symbolic)
        if realization is None or not constants:
            return realization
        coefficient = math.prod(float(self.table(c).values[0]) for c in constants)
        return realization.scaled(coefficient)

    def _gated(
        self, expr: sympy.Basic, operands: Sequence[sympy.Basic]
    ) -> AbstractRealization | None:
        """expr, the product of operands, gated (_gate) by the first operand that is a
        gate. Its rest is the product with the gate's literal at its kept value, so
        nothing under the gate reads the literal. None when no operand is a gate."""
        for operand in operands:
            gate = self._literal(operand)
            if gate is not None:
                literal, kept = gate
                product = sym.Mul(*operands)
                try:  # the algebra evaluates the product at the kept value
                    kept_product = product.xreplace(self._at(product, literal, kept))
                except (TypeError, ValueError) as exc:
                    raise TableLoweringError(
                        expr, f"no value ({type(exc).__name__}: {exc})"
                    ) from exc
                rest = self._print(kept_product)
                on = sym.Dummy("kept")
                kept_where = np.where(np.arange(2) == kept, 1.0, 0.0)
                self._tables[on] = TableRealization(values=kept_where, index=literal)
                self._gates[expr] = _GateProduct(on, kept_product)
                return _gate(literal, kept, rest)
        return None

    def _literal(self, operand: sympy.Basic) -> tuple[InputIndex, int] | None:
        """The boolean literal that operand gates by, and its kept value: where operand
        reads that literal only and is 0 at exactly one of its values, as x, 1 - x and
        2 - 2*x are and 1 + x is not. None for any other operand."""
        positions = self._inputs(operand)
        one = len(positions) == 1 and not divides(operand)  # 1/a is never 0
        literal = positions[0] if one else None
        if literal is not None and _is_literal(literal):
            zero = self.table(operand).values == 0
            if np.count_nonzero(zero) == 1:
                return literal, int(zero[0])
        return None

    def _at(
        self, expr: sympy.Basic, literal: InputIndex, value: int
    ) -> dict[sympy.Basic, sympy.Number]:
        """Each of expr's symbols on literal, at its value where literal is value."""
        return {
            symbol: _number(self.table(symbol).values[value])
            for symbol in expr.free_symbols
            if self.table(symbol).index == literal
        }

    def _switched(
        self, expr: sympy.Basic, operands: Sequence[sympy.Basic]
    ) -> AbstractRealization | None:
        """expr, the product of operands, as a switch (_switch) on the operand with
        the fewest distinct values among those with a table (_has_table), the first in
        expr's order on a tie, over the others' product. None where no operand has a
        table or the product keeps its table."""
        tables = {
            operand: self.table(operand)
            for operand in operands
            if self._has_table(operand)
        }
        if not tables:
            return None
        factor = min(tables, key=lambda o: len(np.unique(tables[o].values)))
        return self._switch_on(expr, factor, [o for o in operands if o != factor])

    def _divided(self, expr: sympy.Mul) -> AbstractRealization | None:
        """A product that divides, declined where each of its operands (operands)
        has a table, or where one it divides by has none: no switch divides by a sum
        too wide for any table, so S / T is one table, refused past the cap. Otherwise
        a switch on the quotient of the factors whose operands have one, its table
        divided once, over the product of the others, as a sum of residency literals
        too wide for any table is: S / (d0 * d1)."""
        wide = [
            factor
            for factor, operand in zip(factors(expr), operands(expr))
            if operand.free_symbols and not self._has_table(operand)
        ]
        if not wide or any(divides(factor) for factor in wide):
            return None
        quotient = sym.Mul(*(factor for factor in expr.args if factor not in wide))
        return self._switch_on(expr, quotient, wide)

    def _switch_on(
        self, expr: sympy.Basic, factor: sympy.Basic, others: Sequence[sympy.Basic]
    ) -> AbstractRealization | None:
        """expr as a switch (_switch) on factor's table, ranked, over the product of
        others. A factor past 1 is divided by the power of two at or above its largest
        value, and the rest multiplied by it before it is rounded, both exactly: the
        rest is rounded at the product's scale, and the switch multiplies that rounding
        by values at most 1. A rest rounded at its own scale under a factor of 2e6 left
        a product of five Maxes 5e-4 off, and CP-SAT 9.15's presolve reported a wrong
        optimum on it."""
        table = self.table(factor)
        index, (ranked,) = _compact_to_unique_rows(table.index, [table.values])
        index = self._ranks.setdefault(index, index)
        values = tuple(ranked.tolist())
        rest = self._print(sym.Mul(*others))
        largest = max(abs(value) for value in values)
        if largest > 1:
            size = 2.0 ** math.ceil(math.log2(largest))
            values = tuple(value / size for value in values)
            if (rest, size) not in self._scaled:
                self._scaled[rest, size] = rest.scaled(size)
            rest = self._scaled[rest, size]
        positions = tuple(self._inputs(expr))
        return _switch(values, index, rest, positions, self.cap)

    def _print_Min(self, expr: sympy.Min) -> AbstractRealization | None:
        return self._extreme(expr, is_min=True)

    def _print_Max(self, expr: sympy.Max) -> AbstractRealization | None:
        return self._extreme(expr, is_min=False)

    def _extreme(
        self, expr: sympy.Basic, *, is_min: bool
    ) -> AbstractRealization | None:
        """A Min or Max as its cheapest table, by rung (_by_rung) among its layouts,
        or kept linear (ExtremeRealization, rule 3): where an operand has no table
        (_has_table), none of its tables fits the cap, or the linear one needs under
        1/LINEAR_MARGIN of its table's entries. A Min or Max kept linear keeps the
        table it weighed, for a parent that reads it as a table. Declined where it
        reads no symbol."""
        if not expr.free_symbols:
            return None
        operands = tuple(self._print(operand) for operand in expr.args)
        linear = ExtremeRealization(is_min, operands)
        if not all(self._has_table(operand) for operand in expr.args):
            return linear
        parts = [self.table(operand) for operand in expr.args]
        table = _cheapest(expr, parts, self.cap, (_by_rung(parts, is_min),))
        if table is None or LINEAR_MARGIN * linear.entries() < table.entries():
            if table is not None:
                self._tables[expr] = table
            return linear
        return table

    def _print_RelayoutCharge(self, expr: sympy.Function) -> AbstractRealization | None:
        """RelayoutCharge(is_lx, division, *prices), is_lx times the price at the
        division, gated (_gated) as that product over its prices, one list on the
        division. Declined where is_lx reads no variable or is no gate."""
        is_lx, *others = expr.args
        if not is_lx.free_symbols:
            return None
        return self._gated(expr, [is_lx, sym.rebuild(expr, [sym.Integer(1), *others])])

    def _print_Piecewise(self, expr: sympy.Piecewise) -> AbstractRealization | None:
        """A Piecewise with no table over its inputs within the cap is the sum of its
        arms, each kept where it is the arm taken (_where): where its condition holds
        and no earlier arm's does. Only the conditions are tabulated, so no table
        crosses an arm's value and the conditions, as a sum of residency literals
        under a condition on a few of them needs. Declined where one table over its
        inputs fits. Refused where no arm is taken at some assignment of the
        conditions' inputs, which is NaN in its table too."""
        if self._fits(expr):
            return None
        pairs = sym.piecewise_pairs(expr)
        conditions = [condition for _, condition in pairs]
        if not np.all(self.table(sym.Or(*conditions)).values):
            raise TableLoweringError(expr, "a Piecewise with no arm taken")
        arms = []
        for i, (value, condition) in enumerate(pairs):
            earlier = (sym.Not(c) for c in conditions[:i])
            arm = self._where(sym.And(condition, *earlier), value)
            if arm is not None:
                arms.append(arm)
        return _sum(arms)

    def _where(
        self, condition: sympy.Basic, value: sympy.Basic
    ) -> AbstractRealization | None:
        """value where condition holds and 0 where it does not: a switch on
        condition's table, ranked to false and true, over value. value itself where
        condition always holds, None where it never does, and one list on the
        condition's rank, with no switch, where value is a constant."""
        table = self.table(condition)
        holds = table.values.astype(float)
        index, (ranked,) = _compact_to_unique_rows(table.index, [holds])
        if len(ranked) == 1:
            return self._print(value) if ranked[0] else None
        index = self._ranks.setdefault(index, index)
        kept = self._print(value)
        if isinstance(kept, TableRealization) and kept.index == UnitIndex():
            return TableRealization(values=ranked * kept.values[0], index=index)
        return SwitchRealization(tuple(ranked.tolist()), index, kept)

    def _print_And(self, expr: sympy.And) -> AbstractRealization | None:
        return self._connective(expr, is_min=True)

    def _print_Or(self, expr: sympy.Or) -> AbstractRealization | None:
        return self._connective(expr, is_min=False)

    def _connective(
        self, expr: sympy.Basic, *, is_min: bool
    ) -> AbstractRealization | None:
        """An And (is_min) or Or with no table over its inputs within the cap, by rung
        (_by_rung) on the ladder false, true: the min or max of its operands' truth,
        so only its operands are tabulated. Declined where one table over its inputs
        fits."""
        if self._fits(expr):
            return None
        return _by_rung([self.table(operand) for operand in expr.args], is_min)

    def emptyPrinter(self, expr: sympy.Basic) -> None:
        """Any other node is declined. sympy's own returns str(expr)."""
        return None

    def _operation(
        self, expr: sympy.Basic, made: Sequence[TableRealization] = ()
    ) -> TableRealization:
        """expr as its table (_tabulated) of its operands' tables, or one of made:
        tables of expr the caller has built another way, as _extreme builds a Min or
        Max by rung, which _tabulated weighs against the layouts by their entries. An
        operation on numbers is computed the same way, on a UnitIndex, so sqrt(19)
        equals sqrt(a) at a = 19 (sympy's float is one double below)."""
        if not operands(expr):
            return TableRealization(values=[_constant(expr)], index=UnitIndex())
        parts = [self.table(operand) for operand in operands(expr)]
        return _tabulated(expr, parts, self.cap, made)

    def _fits(self, expr: sympy.Basic) -> bool:
        """Whether one table over expr's inputs is within the cap."""
        return math.prod(position.size for position in self._inputs(expr)) <= self.cap

    def _has_table(self, expr: sympy.Basic) -> bool:
        """Whether expr has a table within the cap: it is one, as a Max by rung over
        more inputs than one table holds is, or one over its inputs fits."""
        return isinstance(self._print(expr), TableRealization) or self._fits(expr)

    def _inputs(self, expr: sympy.Basic) -> list[Index]:
        """The positions of expr's inputs, in the order of its symbols."""
        symbols = sorted(expr.free_symbols, key=sym.sort_key)
        return list(dict.fromkeys(self.table(symbol).index for symbol in symbols))

    def table(self, expr: sympy.Basic) -> TableRealization:
        """expr's table within the cap, for a parent that computes its own list: its
        realization where that is a table, and otherwise its operation's (_operation),
        its gate's for a gated product (_gates). A refusal of that table names expr."""
        if expr not in self._tables:
            realization = self._print(expr)  # a Min or Max kept linear keeps its own
            if expr not in self._tables:
                try:
                    if isinstance(realization, TableRealization):
                        table = realization
                    else:
                        table = self._operation(self._gates.get(expr, expr))
                except TableLoweringError as exc:
                    raise TableLoweringError(expr, exc.reason) from exc
                self._tables[expr] = table
        return self._tables[expr]


def _sum(operands: Sequence[AbstractRealization]) -> SumRealization:
    """operands added, kept linear. Terms with one sum_key are joined into one: lists
    on one position, constants among them, added in float, one lookup and one
    rounding; switches on one factor, gates among them, one over their rests' sum.
    Any other operand, as sqrt(2) * (a + b) is (sympy distributes only a number),
    stays one term."""
    groups: dict[Hashable, list[AbstractRealization]] = {}
    for operand in operands:
        groups.setdefault(operand.sum_key(), []).append(operand)
    terms = (g[0] if len(g) == 1 else g[0].joined(g[1:]) for g in groups.values())
    return SumRealization(tuple(terms))


def _switch(
    values: tuple[float, ...],
    index: Index,
    rest: AbstractRealization,
    positions: tuple[Index, ...],
    cap: int,
) -> AbstractRealization | None:
    """values[index] * rest. A factor of one value is a constant on its inputs: it
    scales the rest. Otherwise the switch where one table over positions is past cap
    or has more entries (rule 3), and None where that table is kept. The table from
    the product's parts is not weighed: it pairs the factor's ranks with the rest's,
    which never has fewer entries than the switch."""
    if len(values) == 1:
        return rest.scaled(values[0])
    switch = SwitchRealization(values, index, rest)
    entries = math.prod(position.size for position in positions)
    return switch if entries > cap or switch.entries() < entries else None


def _gate(
    literal: InputIndex,
    kept: int,
    rest: AbstractRealization,
) -> AbstractRealization:
    """rest where literal is at kept and 0 at its other value (rule 5): a switch on
    literal whose values are 0 and 1. A rest of one value makes it one list on the
    literal, affine: no switch and no table. The product is printed at kept only, as
    its rest, so the term is 0 at the other value even where the product is not
    finite there: ``x * (a + 1/x)`` is 0 at x = 0, where sympy's value is NaN."""
    if isinstance(rest, TableRealization) and len(np.unique(rest.values)) == 1:
        values = np.where(np.arange(2) == kept, float(rest.values[0]), 0.0)
        return TableRealization(values=values, index=literal)
    return SwitchRealization((0.0, 1.0) if kept else (1.0, 0.0), literal, rest)


def _is_literal(index: Index) -> TypeGuard[InputIndex]:
    """Whether index is a 0/1 variable's own position, the true/false of two cases."""
    return isinstance(index, InputIndex) and (index.lo, index.size) == (0, 2)


def _number(value: float) -> sympy.Number:
    """value as a number of the current algebra: an Integer when it is whole."""
    return sym.Integer(int(value)) if float(value).is_integer() else sym.Float(value)


def _compact_to_unique_rows(
    index: Index, lists: Sequence[np.ndarray]
) -> tuple[Index, list[np.ndarray]]:
    """index compacted to the unique rows of lists, each a list on index, in the order
    of their first entries: the rank of each entry's row, a CompactIndex, or index
    itself when no row repeats; and each list's value at each rank."""
    rows = list(zip(*(values.tolist() for values in lists)))
    distinct = list(dict.fromkeys(rows))
    if len(distinct) == len(rows):
        return index, list(lists)
    rank = {row: i for i, row in enumerate(distinct)}
    remap = tuple(rank[row] for row in rows)
    return CompactIndex(index, remap), [np.asarray(column) for column in zip(*distinct)]


def _constant(expr: sympy.Basic) -> float | bool:
    """The value of a node with no operand: a number, or true or false as a bool."""
    if expr == sym.true or expr == sym.false:
        return bool(expr == sym.true)
    try:
        return float(expr)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TableLoweringError(expr, "a constant with no numeric value") from exc


def _intervals(var: cp_model.IntVar) -> list[tuple[int, int]]:
    """var's domain as its intervals, lowest first."""
    bounds = list(var.proto.domain)
    return list(zip(bounds[0::2], bounds[1::2]))


# ---------------------------------------------------------------- the solver's maps


def inputs_from_maps(
    sym_map: Mapping[str, Any], buffer_map: Mapping[str, Any], *, cap: int
) -> dict[str, tuple[cp_model.IntVar, list[float]]]:
    """Each symbol of the CP-SAT solver's two maps
    (``CpSatLayoutSolver._minimize_cost_expr``), by name, as its variable and its
    values: a buffer's symbol its value at each of its buffer's divisions
    (buffer_map), and any other integer variable its domain's values, a domain past
    cap no input."""
    inputs: dict[str, tuple[cp_model.IntVar, list[float]]] = {}
    for name, (wrapper, raw) in buffer_map.items():
        if wrapper is not None:
            inputs[name] = (wrapper.division, [float(value) for value in raw])
    for name, var in sym_map.items():
        if name in inputs or not isinstance(var, cp_model.IntVar):
            continue
        domain = [v for lo, hi in _intervals(var) for v in range(lo, hi + 1)]
        if len(domain) <= cap:
            inputs[name] = (var, [float(value) for value in domain])
    return inputs


def _functions(expr: Expr) -> list[Expr]:
    """expr's relayout charges and implemented functions, each once: the nodes
    ``lower_cost_with_tables`` prices 0 where they read no input. An implemented
    function is one with an ``_imp_`` (``sym.implementation``), as the cost model's
    ``ImplementedFunctionBase`` subclasses are in either library, or an undefined
    sympy function (``AppliedUndef``)."""
    found: list[Expr] = []
    seen: set[Expr] = set()
    stack = [expr]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if (
            sym.dispatch_names(node)[0] == RelayoutCharge.__name__
            or sym.implementation(node) is not None
            or isinstance(node, AppliedUndef)
        ):
            found.append(node)
            continue
        stack.extend(node.args)
    return found


def lower_cost_with_tables(
    model: cp_model.CpModel,
    sym_map: Mapping[str, Any],
    buffer_map: Mapping[str, Any],
    cost_expr: sympy.Basic,
    *,
    cap: int,
) -> CpExpr:
    """cost_expr as a CP-SAT objective in model, in COST_SCALE units, an int where it
    is constant. sym_map and buffer_map are the CP-SAT solver's
    (``CpSatLayoutSolver._minimize_cost_expr``): a number in sym_map is its symbol's
    value, and a relayout charge on a division with no input, a source this solve
    does not divide, and an implemented function of a symbol with no input, are 0.
    On any failure the model is as it was, a copy swapped back, and
    TableLoweringError is raised, from the original exception where that was of
    another type."""
    copy = model.clone()
    try:
        by_name = inputs_from_maps(sym_map, buffer_map, cap=cap)
        expr = sym.sympify(cost_expr)
        known: dict[sympy.Basic, sympy.Basic] = {
            symbol: _number(value)
            for symbol in expr.free_symbols
            if symbol.name not in by_name
            and isinstance(value := sym_map.get(symbol.name), (int, float))
        }
        for node in _functions(expr):
            if sym.dispatch_names(node)[0] == RelayoutCharge.__name__:
                division = node.args[1]
                if isinstance(division, sym.Symbol) and division.name not in by_name:
                    known[node] = sym.Integer(0)
            elif any(symbol.name not in by_name for symbol in node.free_symbols):
                known[node] = sym.Integer(0)
        expr = expr.xreplace(known)
        inputs = {s: by_name[s.name] for s in expr.free_symbols if s.name in by_name}
        return TableLowering(inputs, cap=cap).print(expr).cp_expr(model)
    except Exception as exc:
        model.proto.copy_from(copy.proto)
        model.rebuild_constant_map()  # else a constant of the failed build is reused
        if isinstance(exc, TableLoweringError):
            raise
        raise TableLoweringError(None, f"{type(exc).__name__}: {exc}") from exc
