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

"""The sympy and symengine sides of the CP-SAT cost objective.

The cost model (``cost_model.predict_ops``) builds the objective, and
``cpsat_table_lowering.TableLowering`` walks it into CP-SAT tables, as a sympy
expression or as a symengine one, with one implementation of each. Everything
that differs between the two libraries is here, behind the common interface of
:class:`SympyAlgebra` and :class:`SymengineAlgebra`, one of which is installed
as :data:`sym` for a scope (:func:`use_algebra`). Both libraries name their
classes and functions alike, and an algebra falls back to its library for any
name it does not define, so the cost model and the lowering build and test
nodes through :data:`sym` alone (``sym.Min``).

symengine is the faster to build in: the sympy constructors' evaluation of
Piecewise, Min/Max and relational nodes goes through sympy's assumptions
system, which was most of the objective's build time. The CP-SAT solver uses it
when symengine 0.16 or later, the first release with the SymPy-compatible API
this module uses, is installed and ``config.use_symengine`` is set. The
objective is lowered in the library it was built in: converting a symengine
objective to sympy re-evaluates every node and cost more than building it in
sympy.

:class:`SymengineAlgebra` fills in what sympy does implicitly and symengine
does not:

- symbols carry no assumptions: the integer, nonnegative and positive symbols
  are recorded when ``symbol`` creates one, and decide the Min, Max and
  Piecewise arms sympy would drop (``max(1, split)`` is ``split``);
- the args of a Piecewise alternate values and conditions instead of pairing
  them;
- a sympy function with an ``_imp_`` keeps it only on the sympy class it
  wraps, which a ``PyFunction`` holds.

symengine also stores ``a >= b`` as ``b <= a`` and writes ``exp(x)`` as
``Pow(E, x)``; the lowering computes both by their nodes, so neither needs a
case of its own.
"""

from __future__ import annotations

import functools
import itertools
import math
from contextlib import AbstractContextManager
from fractions import Fraction
from typing import Any, Callable, Mapping, Protocol, Sequence

import sympy
from sympy.logic.boolalg import Boolean as SympyBoolean
from sympy.printing.printer import Printer as SympyPrinter
from torch._inductor.virtualized import Virtualized

try:
    import symengine
    from symengine.lib.symengine_wrapper import Boolean as SymengineBoolean, PyFunction
    from symengine.printing import Printer as SymenginePrinter, _dispatch_names
except ImportError:  # pragma: no cover - symengine absent or too old
    symengine = None

# Number.round dates the API this module uses, released in symengine 0.16:
# replace() as in sympy, printing.Printer, rel_op/lhs/rhs, func and
# is_Piecewise. Detected rather than read from the version, so a source build
# that has it counts.
available = symengine is not None and hasattr(symengine.Number, "round")


# What ``sym.sympify`` raises for a value symengine cannot express, for the
# callers that fall back on it. Never raised when symengine is absent.
SympifyError: type[Exception] = (
    symengine.SympifyError
    if symengine is not None
    else type("SympifyError", (Exception,), {})
)


def _interval_mul(
    a: tuple[float, float], b: tuple[float, float]
) -> tuple[float, float]:
    """The bounds of a product of values within bounds ``a`` and ``b``. A
    bound of 0 times an infinite one counts as 0, so a factor that is 0
    throughout makes the product 0."""
    ends = [0.0 if x == 0 or y == 0 else x * y for x in a for y in b]
    return min(ends), max(ends)


def _sum(bounds: list[float], unknown: float) -> float:
    """The sum of bounds, or ``unknown`` (the side's infinity) when they hold
    both infinities, on which ``math.fsum`` raises."""
    if math.inf in bounds and -math.inf in bounds:
        return unknown
    return math.fsum(bounds)


def _power(base: float, exponent: float) -> float:
    """``base ** exponent`` for a nonnegative base, infinities included."""
    if base == 0:
        return math.inf if exponent < 0 else 0.0
    if math.isinf(base):
        return 0.0 if exponent < 0 else math.inf
    return base**exponent


def _number_bounds(number) -> tuple[float, float]:
    """The closest floats ``(lo, hi)`` with ``lo <= number <= hi``, for a real
    symengine number: both are ``float(number)`` when it is exact, and a
    rational it rounds is held between it and the next float the other way."""
    value = float(number)
    if not number.is_Rational or math.isinf(value):
        return value, value
    numer, denom = number.as_numer_denom()
    exact = Fraction(int(numer), int(denom))
    lo = hi = value
    if Fraction(value) > exact:
        lo = math.nextafter(value, -math.inf)
    elif Fraction(value) < exact:
        hi = math.nextafter(value, math.inf)
    return lo, hi


def _contains_piecewise(expr) -> bool:
    """Whether a Piecewise is ``expr`` or among its subexpressions."""
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, symengine.Piecewise):
            return True
        stack.extend(node.args)
    return False


class Expr(Protocol):
    """A node of a cost expression, sympy's or symengine's: what the table
    lowering reads of one. ``sympy.Basic`` and ``symengine.Basic`` both have it;
    anything else the lowering asks of a node, it asks of the algebra
    (:data:`sym`), which knows its library."""

    @property
    def args(self) -> tuple[Any, ...]: ...

    @property
    def free_symbols(self) -> Any: ...

    def xreplace(self, rule: Mapping[Any, Any]) -> Any: ...


class _Algebra:
    """What the cost model and ``cpsat_table_lowering`` need from the library
    they work in.

    ``symbol`` creates a symbol with its assumptions. The cost model
    (``cost_model.predict_ops``, through :data:`sym`) uses ``piecewise_fold``,
    ``as_coeff_Mul``, ``is_infinite``, ``max``, ``min``, ``piecewise``,
    ``lazy_min`` and ``implemented``, which stand in for sympy calls or methods
    symengine lacks. The table lowering uses ``dispatch``, ``dispatch_names``,
    ``piecewise_pairs``, ``implementation``, ``ordered_factors``, ``sort_key``,
    ``rebuild`` and ``Boolean``. Any other name is the library's (``_lib``),
    such as ``sympify``, ``Min``, ``log`` or ``true``."""

    _lib: Any

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._lib, name)


class SympyAlgebra(_Algebra):
    """:class:`_Algebra` for sympy."""

    _lib = sympy

    piecewise_fold = staticmethod(sympy.piecewise_fold)

    @staticmethod
    def as_coeff_Mul(expr):
        return expr.as_coeff_Mul()

    @staticmethod
    def is_infinite(expr) -> bool:
        return expr.is_infinite is True

    # The cost model's Max, Min and Piecewise (``sym.max``, ``sym.min``,
    # ``sym.piecewise``): constructors that simplify as sympy's do, which
    # SymengineAlgebra mirrors. ``Max``/``Min``/``Piecewise`` are the classes.
    max = staticmethod(sympy.Max)
    min = staticmethod(sympy.Min)
    piecewise = staticmethod(sympy.Piecewise)
    symbol = staticmethod(sympy.Symbol)

    @staticmethod
    def lazy_min(*args):
        """``Min`` without sympy's dominance check, which goes through the
        assumptions system (see ``cost_model._lazy_min``)."""
        return sympy.Min(*args, evaluate=False)

    @staticmethod
    def implemented(cls, *args):
        """``cls(*args)`` for an ``ImplementedFunctionBase`` subclass."""
        return cls(*args)

    @staticmethod
    def dispatch(printer, expr, **kwargs):
        """``printer``'s ``_print_<name>`` method for ``expr``."""
        return SympyPrinter._print(printer, expr, **kwargs)

    @staticmethod
    def piecewise_pairs(expr) -> list:
        """The ``(value, condition)`` pairs of a Piecewise, as tuples."""
        return [tuple(pair) for pair in expr.args]

    @staticmethod
    def implementation(expr) -> Callable | None:
        """The ``_imp_`` of a function node, if it has one."""
        return getattr(expr, "_imp_", None)

    # A condition's class: a relational, a logical operation, true or false. A
    # sympy Symbol is one too, which ``cpsat_table_lowering._is_condition`` allows for.
    Boolean = SympyBoolean

    @staticmethod
    def dispatch_names(expr) -> list[str]:
        """The class names ``dispatch`` tries for ``expr``, most specific first."""
        return [cls.__name__ for cls in type(expr).__mro__]

    @staticmethod
    def ordered_factors(expr) -> Sequence:
        """A Mul's factors in the order lambdify multiplies them,
        ``as_ordered_factors()``, for three or more: two give the same product
        either way, and the sort costs."""
        return expr.as_ordered_factors() if len(expr.args) > 2 else expr.args

    sort_key = staticmethod(sympy.default_sort_key)

    @staticmethod
    def rebuild(expr, args):
        """``expr``'s function applied to ``args``."""
        return expr.func(*args)


class SymengineAlgebra(_Algebra):
    """:class:`_Algebra` for symengine. It keeps the assumptions of the
    symbols it creates (:meth:`symbol`), which symengine symbols do not
    carry."""

    _lib = symengine
    # A condition's class; symengine's module does not export it.
    Boolean = SymengineBoolean if symengine is not None else None

    def __init__(self) -> None:
        self._integer: set[str] = set()
        self._nonnegative: set[str] = set()
        self._positive: set[str] = set()
        self._assumptions: dict[str, tuple[bool, bool, bool]] = {}

    def symbol(self, name, integer=False, nonnegative=False, positive=False):
        """``sympy.Symbol(name, ...)``: a symengine symbol, its assumptions
        recorded here. A name can be asked for again with the same
        assumptions, and is then the same symbol; with others it raises
        ``ValueError``: sympy would make a second, distinct symbol, but a
        symengine symbol is its name, so the two would be one under the
        assumptions of both."""
        assumptions = (bool(integer), bool(nonnegative or positive), bool(positive))
        previous = self._assumptions.setdefault(name, assumptions)
        if previous != assumptions:
            raise ValueError(
                f"symbol {name!r} already created with other assumptions "
                f"(integer, nonnegative, positive): {previous} != {assumptions}"
            )
        if integer:
            self._integer.add(name)
        if nonnegative or positive:
            self._nonnegative.add(name)
        if positive:
            self._positive.add(name)
        return symengine.Symbol(name)

    def piecewise_fold(self, expr):
        """``sympy.piecewise_fold``: ``expr`` with every Piecewise it contains
        lifted to the top, as one Piecewise whose arms are the products of the
        arms of the Piecewises it combined, under the conjunction of their
        conditions; nested Piecewise values are flattened the same way. sympy
        groups arms with identical conditions first, which can make its result
        shorter, never different in value. A Piecewise inside a condition is
        not lifted, by sympy either; lifting it would mean splitting the
        condition over that Piecewise's arms. None of the cost model's do
        hold one, and one that does raises ``NotImplementedError`` rather
        than be left behind in a condition the lowering cannot table."""
        expr = symengine.sympify(expr)
        if not expr.args:
            return expr
        if isinstance(expr, symengine.Piecewise):
            pairs = []
            for value, cond in self.piecewise_pairs(expr):
                if _contains_piecewise(cond):
                    raise NotImplementedError(
                        f"piecewise_fold: a Piecewise in the condition {cond}"
                    )
                value = self.piecewise_fold(value)
                if isinstance(value, symengine.Piecewise):
                    pairs.extend(
                        (v, symengine.And(c, cond))
                        for v, c in self.piecewise_pairs(value)
                    )
                else:
                    pairs.append((value, cond))
            return self.piecewise(*pairs)
        args = [self.piecewise_fold(a) for a in expr.args]
        if not any(isinstance(a, symengine.Piecewise) for a in args):
            return expr.func(*args)
        options = [
            self.piecewise_pairs(a)
            if isinstance(a, symengine.Piecewise)
            else [(a, symengine.true)]
            for a in args
        ]
        pairs = []
        for combination in itertools.product(*options):
            values, conds = zip(*combination)
            pairs.append((expr.func(*values), symengine.And(*conds)))
        return self.piecewise(*pairs)

    @staticmethod
    def as_coeff_Mul(expr):
        """sympy's ``Expr.as_coeff_Mul``: the numeric factor of ``expr`` and the
        rest."""
        expr = symengine.sympify(expr)
        if expr.is_Number:
            return expr, symengine.Integer(1)
        if isinstance(expr, symengine.Mul) and expr.args[0].is_Number:
            return expr.args[0], symengine.Mul(*expr.args[1:])
        return symengine.Integer(1), expr

    @staticmethod
    def is_infinite(expr) -> bool:
        return any(expr == inf for inf in (symengine.oo, -symengine.oo, symengine.zoo))

    def _bounds(self, expr) -> tuple[float, float]:
        """Bounds ``(lo, hi)`` of ``expr`` from the recorded assumptions, each
        possibly infinite: for a number and a symbol, and for a sum, product,
        power to a number, floor, ceiling, Max or Min of such. sympy decides
        ``floor(1/split) <= 8`` true for a positive integer ``split`` the same
        way, and the cost model counts on it: an arm it drops can be infinite
        where the other arms are taken (``work_division._matmul_execution_cost``
        divides by a per-core M tile that is 0 there)."""
        se = symengine
        unknown = (-math.inf, math.inf)
        if expr.is_Number:
            if not expr.is_real:
                return unknown
            return _number_bounds(expr)
        if expr.is_Symbol:
            if expr.name in self._positive:
                return (1.0 if expr.name in self._integer else 0.0), math.inf
            if expr.name in self._nonnegative:
                return 0.0, math.inf
            return unknown
        if isinstance(expr, se.Add):
            parts = [self._bounds(arg) for arg in expr.args]
            return (
                _sum([p[0] for p in parts], -math.inf),
                _sum([p[1] for p in parts], math.inf),
            )
        if isinstance(expr, se.Mul):
            lo, hi = 1.0, 1.0
            for arg in expr.args:
                lo, hi = _interval_mul((lo, hi), self._bounds(arg))
            return lo, hi
        if isinstance(expr, se.Pow) and expr.args[1].is_Number:
            exponent = float(expr.args[1])
            lo, hi = self._bounds(expr.args[0])
            if lo > 0 or (lo == 0 and exponent > 0):
                ends = sorted((_power(lo, exponent), _power(hi, exponent)))
                return ends[0], ends[1]
            return unknown
        if isinstance(expr, (se.floor, se.ceiling)):
            (arg,) = expr.args
            lo, hi = self._bounds(arg)
            rnd = math.floor if isinstance(expr, se.floor) else math.ceil
            return (
                lo if math.isinf(lo) else float(rnd(lo)),
                hi if math.isinf(hi) else float(rnd(hi)),
            )
        if isinstance(expr, (se.Max, se.Min)):
            parts = [self._bounds(arg) for arg in expr.args]
            pick = max if isinstance(expr, se.Max) else min
            return pick(p[0] for p in parts), pick(p[1] for p in parts)
        return unknown

    def _lower_bound(self, expr) -> float | None:
        """A lower bound of ``expr`` from the recorded assumptions
        (:meth:`_bounds`); ``None`` when there is none."""
        lo = self._bounds(expr)[0]
        return None if math.isinf(lo) else lo

    def _settled(self, args, is_max: bool):
        """The args of ``Max(*args)`` (``is_max``) or ``Min(*args)`` without
        those that cannot be its value. Of the numbers only the largest (for
        ``Max``) or the smallest (for ``Min``) is kept. For ``Max`` that number
        is dropped too when the recorded assumptions show some symbolic
        argument is at least it; for ``Min`` a symbolic argument is dropped
        when they show it is at least that number. sympy does this through its
        assumptions (``Max(1, s)`` is ``s`` for a positive integer ``s``), and
        the cost model counts on it: ``max(1, split)`` cancels against a
        ``1/split`` into a number it rounds."""
        args = [symengine.sympify(a) for a in args]
        numbers = [a for a in args if a.is_Number]
        symbolic = [a for a in args if not a.is_Number]
        if not numbers or not symbolic:
            return args
        bounds = [self._lower_bound(s) for s in symbolic]
        if is_max:
            top = functools.reduce(lambda a, b: b if b > a else a, numbers)
            # An upper bound of top, so that ``b >= top_hi`` proves ``>= top``
            # for a number float() rounds down.
            top_hi = _number_bounds(top)[1]
            if any(b is not None and b >= top_hi for b in bounds):
                return symbolic
            return [top] + symbolic
        bottom = functools.reduce(lambda a, b: b if b < a else a, numbers)
        bottom_hi = _number_bounds(bottom)[1]
        kept = [s for s, b in zip(symbolic, bounds) if b is None or b < bottom_hi]
        return kept + [bottom]

    def _decided(self, cond):
        """``cond`` as ``true`` or ``false`` when the recorded assumptions decide
        it, as sympy decides ``split <= 0`` false for a positive ``split``;
        otherwise ``cond``. Only a relational is decided, from the bounds of
        the difference of its sides (:meth:`_bounds`)."""
        se = symengine
        if not isinstance(cond, (se.LessThan, se.StrictLessThan, se.Equality)):
            return cond
        lo, hi = self._bounds(se.expand(cond.lhs - cond.rhs))  # lhs - rhs
        if isinstance(cond, se.Equality):
            return se.false if lo > 0 or hi < 0 else cond
        strict = isinstance(cond, se.StrictLessThan)
        if lo >= 0 if strict else lo > 0:
            return se.false
        if hi < 0 if strict else hi <= 0:
            return se.true
        return cond

    def piecewise(self, *pairs):
        """``sympy.Piecewise`` as it evaluates its arms: a false arm and any arm
        after a true one are dropped, as is an arm whose condition an earlier
        arm already had; adjacent arms with equal values become one arm under
        the disjunction of their conditions; and a single arm left under a true
        condition is its value. A relational condition is first decided from
        the recorded assumptions where it can be (:meth:`_decided`), as sympy
        decides it from the symbols'. symengine's ``Piecewise`` does none of this.
        The cost model builds arms per calibrated core count, many priced
        alike: without the merging, the objectives of an MLP and an attention
        graph carried 60% more Piecewise arms than through sympy."""
        kept: list = []
        seen = set()
        for value, cond in pairs:
            value = symengine.sympify(value)
            cond = self._decided(symengine.sympify(cond))
            if cond == symengine.false or cond in seen:
                continue
            seen.add(cond)
            if kept and kept[-1][0] == value:
                kept[-1] = (value, symengine.Or(kept[-1][1], cond))
            else:
                kept.append((value, cond))
            if kept[-1][1] == symengine.true:
                break
        if len(kept) == 1 and kept[0][1] == symengine.true:
            return kept[0][0]
        return symengine.Piecewise(*kept)

    def max(self, *args):
        """``symengine.Max``, after dropping all numbers but the largest, and
        that one too when the recorded assumptions show some symbolic argument
        is at least it (:meth:`_settled`).
        ``Max`` stays the class, as the table lowering tests nodes against it."""
        return symengine.Max(*self._settled(args, is_max=True))

    def min(self, *args):
        """``symengine.Min``, after dropping all numbers but the smallest, and
        the symbolic arguments the recorded assumptions show are at least it
        (:meth:`_settled`)."""
        return symengine.Min(*self._settled(args, is_max=False))

    # A lazy sympy Min skips an assumptions-based dominance check; symengine's
    # Min has none to skip.
    lazy_min = staticmethod(symengine.Min) if available else None

    def implemented(self, cls, *args):
        """``cls(*args)`` for an ``ImplementedFunctionBase`` subclass: built in
        sympy, the only library that can hold a Python function class, then
        converted, as the table lowering finds it in a converted objective."""
        return self.sympify(cls(*args))

    @staticmethod
    def dispatch(printer, expr, **kwargs):
        """``printer``'s ``_print_<name>`` method for ``expr``, chosen as
        sympy's printer chooses it."""
        return SymenginePrinter._print(printer, expr, **kwargs)

    @staticmethod
    def piecewise_pairs(expr) -> list:
        args = expr.args
        return list(zip(args[0::2], args[1::2]))

    @staticmethod
    def implementation(expr) -> Callable | None:
        """The ``_imp_`` of a function converted from sympy, which keeps the
        sympy object it wraps."""
        if isinstance(expr, PyFunction):
            return getattr(type(expr.pyobject()), "_imp_", None)
        return None

    @staticmethod
    def dispatch_names(expr) -> list[str]:
        """The class names ``dispatch`` tries for ``expr``, most specific first:
        for a function converted from sympy, its sympy class's name first."""
        return _dispatch_names(expr)

    @staticmethod
    def ordered_factors(expr) -> Sequence:
        """A Mul's factors as symengine holds them, its coefficient first."""
        return expr.args

    @staticmethod
    def sort_key(symbol) -> str:
        """sympy's ``default_sort_key`` order for symbols: by name."""
        return symbol.name

    @staticmethod
    def rebuild(expr, args):
        """``expr``'s function applied to ``args``. A function converted from
        sympy is rebuilt in sympy, the only library that holds its class, and
        converted back."""
        if isinstance(expr, PyFunction):
            cls = type(expr.pyobject())
            return symengine.sympify(cls(*(sympy.sympify(a) for a in args)))
        return expr.func(*args)


# The library the cost model builds its symbolic expressions in and the CP-SAT
# table lowering walks them in, as Inductor's ``V.ops`` is the handler its
# codegen calls: ``sym.piecewise(...)``, ``sym.Eq(...)``. sympy by default;
# :func:`use_algebra` installs another for a scope. Constructors and type tests
# read it; arithmetic on expressions stays in the library of its operands, so
# an input in another library must be converted to it first
# (``lower_cost_with_tables`` does, with ``sym.sympify``). A sympy operand mixed
# in is not an error: ``sympy_expr * symengine_expr`` is a sympy expression and
# ``symengine_expr * sympy_expr`` a symengine one.
sym: Virtualized[_Algebra] = Virtualized("spyre_symbolic_algebra", SympyAlgebra)


def use_algebra(algebra: _Algebra) -> AbstractContextManager[None]:
    """Make ``algebra`` the :data:`sym` of this thread for a ``with`` block."""
    return sym._set_handler(algebra)
