# Copyright 2025 The Torch-Spyre Authors.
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

# Helper methods to handle views

from dataclasses import dataclass, astuple, field
import functools
import math
import sympy
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, cast
from torch.utils._sympy.functions import ModularIndexing, FloorDiv

from torch._inductor.utils import clear_on_fresh_cache
from torch._inductor.virtualized import V

from .errors import Unsupported


def _mixed_radix_digits(expr, var, var_range, mods):
    """Describe an exact quotient/remainder digit chain for ``var``.

    A flattened loop variable commonly reaches a pre-flatten view as adjacent
    mixed-radix digits, for example ``Mod(hd, 128)`` and
    ``Mod(FloorDiv(hd, 128), 32)`` for a flattened ``H*D`` axis. Multiple Mods
    are safe in that case: each digit addresses a distinct tensor dimension.

    Return the digits in low-to-high order, or ``None`` when the expressions
    overlap, leave a gap, or do not cover the variable's full range. Keeping
    this recognition deliberately strict preserves rejection of ambiguous
    combinations such as ``Mod(x, 4) + Mod(x, 6)``.
    """
    term = expr.xreplace(dict.fromkeys(expr.free_symbols - {var}, 0))
    var_terms = [addend for addend in sympy.Add.make_args(term) if addend.has(var)]
    if len(var_terms) != len(mods):
        return None

    digits = []
    for node in mods:
        containing = [addend for addend in var_terms if addend.has(node)]
        if len(containing) != 1:
            return None
        addend = containing[0]
        if len([m for m in addend.atoms(sympy.Mod) if m.has(var)]) != 1:
            return None

        base, modulus = node.args
        if base == var:
            divisor = sympy.S.One
        elif isinstance(base, FloorDiv) and base.args[0] == var:
            divisor = base.args[1]
        else:
            return None

        coeff = sympy.simplify(addend / node)
        if (
            coeff.has(var)
            or coeff.is_Rational is not True
            or coeff <= 0
            or (coeff.numerator != 1 and coeff.denominator != 1)
        ):
            return None
        if any(not value.is_Integer or value <= 0 for value in (divisor, modulus)):
            return None
        digits.append(
            {
                "node": node,
                "modulus": modulus,
                "divisor": divisor,
                "coeff": coeff,
            }
        )

    digits.sort(key=lambda digit: int(digit["divisor"]))
    if digits[0]["divisor"] != 1:
        return None
    for low, high in zip(digits, digits[1:]):
        if sympy.simplify(low["divisor"] * low["modulus"] - high["divisor"]) != 0:
            return None
    if sympy.simplify(digits[-1]["divisor"] * digits[-1]["modulus"] - var_range) != 0:
        return None
    return digits


def find_repeat_vars(index_exprs, var_ranges):
    repeat_info = {}
    for var, var_range in var_ranges.items():
        for expr in index_exprs:
            all_mods = expr.find(sympy.Mod)
            mods = []
            for m in all_mods:
                if m.has(var):
                    mods.append(m)
            if len(mods) > 1:
                digits = _mixed_radix_digits(expr, var, var_range, mods)
                if digits is None:
                    raise Unsupported(
                        f"variable {var} (range {var_range}) appears in multiple Mod "
                        f"expressions {mods} and cannot be mapped to coordinates."
                    )
                repeat_info[var] = {"kind": "mixed_radix", "digits": digits}
                break
            if len(mods) == 0:
                continue
            node = mods[0]
            base, modulus = node.args
            if not sympy.simplify(modulus < var_range):
                continue

            vars_in_expr = expr.free_symbols
            term = expr.xreplace(dict.fromkeys(vars_in_expr - {var}, 0))

            if term == node:
                repeat_info[var] = {
                    "modulus": modulus,
                    "node": node,
                    "kind": "mod",
                }
                break
            if isinstance(term, sympy.Mul):
                coeff = sympy.S.One
                found = False
                for arg in term.args:
                    if not found and arg == node:
                        found = True
                    else:
                        coeff *= arg
                if found:
                    repeat_info[var] = {
                        "modulus": modulus,
                        "node": node,
                        "kind": "mul_mod",
                        "coeff": coeff,
                    }
                    break

    return repeat_info


def convert_modular_indexing(expr: sympy.Expr) -> sympy.Expr:
    """
    ModularIndexing(a, b, c) represents (a // b) % c
    If b == 1: Mod(a, c)
    Otherwise: Mod(FloorDiv(a, b), c)
    """
    if isinstance(expr, ModularIndexing):
        base, divisor, modulus = expr.args
        if divisor == 1:
            # ModularIndexing(a, 1, c) is the same as a mod c
            return sympy.Mod(base, modulus)
        else:
            # ModularIndexing(a, b, c) is the same as floor(a / b) mod c
            return sympy.Mod(FloorDiv(base, divisor), modulus)
    elif isinstance(expr, (sympy.Add, sympy.Mul)):
        new_args = [convert_modular_indexing(arg) for arg in expr.args]
        return expr.func(*new_args)
    else:
        return expr


# NOTE: deliberately a local copy of pass_utils.concretize_expr. A module-level
# import would cycle, because pass_utils imports compute_coordinates from here,
# so the helper it needs is imported inside the function instead. The two must
# agree on how a symbol resolves, both preferring a declared ceiling over the
# warm-up hint: a comparison here that picks its branch at one size while the
# geometry around it is built at another is a silent wrong answer. This copy
# also handles the sympy.oo sentinels that only the algorithms below produce,
# which is why it is not a thin forwarder.
def _concretize_for_cmp(expr):
    """Return a concrete numeric value for use in comparison operators only.

    Used for branching decisions inside ``compute_coordinates`` and
    ``align_tensors`` (e.g. choosing which dimension a loop variable maps to).
    The coordinate *output* expressions stay symbolic.

    Returns a Python ``int`` for ordinary values, and ``math.inf`` /
    ``-math.inf`` for sympy infinities (used as ``limit=sympy.oo`` sentinels
    in ``add_term`` when the index has a non-zero storage offset, e.g. for
    slice / split ops).  ``int(sympy.oo)`` would raise; ``math.inf`` works
    correctly in ``<`` / ``>`` comparisons against ints and sympy values.

    A symbol from a ``tensor.to("spyre", dynamic=...)`` declaration resolves to
    its declared maximum rather than to this call's hint, so a branch taken here
    matches the geometry ``concretize_expr`` builds around it. A symbol that went
    dynamic by ``mark_dynamic`` alone is not declared and still takes the hint.

    TODO(issue#1373): once these algorithms use sympy predicates or
    SizeVarAllocator guards, this function can be removed.
    """
    if isinstance(expr, int):
        return expr
    if isinstance(expr, sympy.Integer):
        return int(expr)
    # sympy.oo / -sympy.oo cannot be cast to int; preserve as Python infinity.
    if expr == sympy.oo:
        return math.inf
    if expr == -sympy.oo:
        return -math.inf
    if isinstance(expr, float):
        return expr  # passthrough (incl. math.inf); avoids int(math.inf) error
    if hasattr(expr, "free_symbols") and expr.free_symbols:
        # Local import: pass_utils imports compute_coordinates from this module,
        # so a module-level import would cycle. build_alignment_inputs below
        # reaches for the same helper the same way.
        from .pass_utils import declared_max_or_none

        at_max = declared_max_or_none(expr)
        if at_max is not None:
            return at_max
        return V.graph.sizevars.optimization_hint(expr)
    return int(expr)


def _decompose_constant_offset(
    offset: sympy.Expr,
    size: Sequence[sympy.Expr],
    stride: Sequence[sympy.Expr],
    coordinates: list[sympy.Expr],
) -> bool:
    """Attribute a constant storage offset to device coordinates positionally.

    A storage offset is a fixed host-flat position, i.e. a mixed-radix number in
    the layout's strides.  We peel it greedily from the largest stride down
    (``digit = remaining // stride[d]``), so a whole-dimension offset lands
    entirely on that dimension.  This is unlike ``add_term``'s per-dim modular
    split, which assumes the strides form a clean nested radix
    (``stride[outer] == stride[inner] * size[inner]``).  A padded layout breaks
    that assumption -- e.g. an fp16 base whose row width is not a multiple of the
    64-element stick has row stride 100 but a stick pair spanning 128, so the
    modular split leaks ``offset % 64`` onto the stick coordinate.  Positional
    peeling keeps the stick coordinate offset-free.

    Mutates ``coordinates`` in place and returns True on success.  Returns False
    without touching ``coordinates`` if the offset cannot be fully peeled (never
    expected for a valid host position), so the caller can fall back to
    ``add_term``.
    """
    digits = _constant_offset_digits(offset, size, stride)
    if digits is None:
        return False
    for d, digit in digits:
        coordinates[d] += digit
    return True


def _constant_offset_digits(
    offset: sympy.Expr,
    size: Sequence[sympy.Expr],
    stride: Sequence[sympy.Expr],
) -> "list[tuple[int, sympy.Expr]] | None":
    """Peel ``offset`` into ``(dim, digit)`` pairs, largest stride first.

    Returns None if the offset cannot be fully peeled.  See
    ``_decompose_constant_offset``.
    """
    n = len(size)
    dims = sorted(
        (d for d in range(n) if size[d] > 1 and stride[d] > 0),
        key=lambda d: stride[d],
        reverse=True,
    )
    remaining = offset
    digits: list[tuple[int, sympy.Expr]] = []
    for d in dims:
        if remaining < stride[d]:
            continue
        digit = remaining // stride[d]
        digits.append((d, digit))
        remaining -= digit * stride[d]
    if remaining != 0:
        return None
    return digits


def _has_misaligned_step(index, vars, var_ranges, size, stride) -> bool:
    """Whether a linear ``index`` has a variable whose step is not a multiple of
    the largest stride not exceeding it.

    ``96 * a + b`` over strides ``[64, 128, 1]`` is such an index: ``96 * a``
    lands on the 64 stride with a remainder of 32 for odd ``a``.
    """
    if index.atoms(sympy.Mod, sympy.floor, FloorDiv, ModularIndexing):
        return False
    for var in vars:
        if var not in var_ranges:
            continue
        term = index.xreplace(dict.fromkeys(vars - {var}, 0))
        step = sympy.sympify(term.xreplace({var: 1}))
        if term != var * step or not (step.is_Integer and step > 0):
            continue
        range_val = _concretize_for_cmp(var_ranges[var])
        if range_val <= 1:
            continue
        primary = max(
            (
                _concretize_for_cmp(stride[d])
                for d in range(len(size))
                if size[d] > 1 and 0 < _concretize_for_cmp(stride[d]) <= int(step)
            ),
            default=0,
        )
        if primary and int(step) % primary:
            return True
    return False


def _minimal_wrap_chain(strides: list) -> list:
    """Reduce strides (descending) to the wrap chain used by the coordinate modulo.

    ``Mod(Mod(x, a), b) == Mod(x, b)`` when ``b`` divides ``a``, so a stride that a
    later, smaller one divides adds nothing and is dropped.  This is done here
    instead of relying on sympy, which folds the chain wrongly (it turns
    ``Mod(64*Mod(d0, 12), 256)`` into ``64*Mod(Mod(d0, 12)**2, 4)``).  Shared by
    the per-variable and the whole-index coordinate paths.
    """
    wraps: list = []
    for s in strides:
        if wraps and wraps[-1] % s == 0:
            wraps[-1] = s
        else:
            wraps.append(s)
    return wraps


def compute_coordinates(
    size: Sequence[sympy.Expr],
    stride: Sequence[sympy.Expr],
    var_ranges: dict[sympy.Symbol, sympy.Expr],
    index: sympy.Expr,
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    repeat_info_out: "dict[sympy.Symbol, dict] | None" = None,
) -> list[sympy.Expr]:
    """
    Compute an array of coordinate expressions from an index expression.

    Stride and index must be relative to the same storage (both host or device).
    Stride values<=0 are ignored.

    ``size`` and ``stride`` must be concrete (int) values—callers such as
    ``host_coordinates`` concretize them before calling.  ``var_ranges``
    may contain symbolic expressions (e.g. a dynamic batch dimension); the
    algorithm concretizes range values only for comparison logic, while the
    output coordinate expressions remain symbolic.

    Raises ``Unsupported`` if ``index`` walks a dimension backwards (a loop
    variable with a negative coefficient, as produced by ``prims.rev``): a
    device coordinate can only ascend.

    Memoized on its arguments when they alone decide the result
    (:func:`_coordinates_memo_key`): the planner asks the same question over and
    over, and a Gemma 4 cold start made 196,594 calls with 6,047 distinct
    arguments, 40 of its 42 s recomputing an answer it already had. Each call
    gets its own list, and ``repeat_info_out`` gets copies of the repeat info.
    A call that raises is not memoized; it is rerun uncached, so its side
    effects and error are exactly those of :func:`_compute_coordinates_uncached`.
    """
    key = _coordinates_memo_key(size, stride, var_ranges, index, indirect_sizes)
    if key is not None:
        try:
            coordinates, repeat_info = _compute_coordinates_memo(*key)
        except Exception:  # noqa: BLE001 - rerun uncached below to raise as before
            pass
        else:
            if repeat_info_out is not None:
                repeat_info_out.update(_copy_containers(repeat_info))
            return list(coordinates)
    return _compute_coordinates_uncached(
        size, stride, var_ranges, index, indirect_sizes, repeat_info_out
    )


def _coordinates_memo_key(size, stride, var_ranges, index, indirect_sizes):
    """:func:`compute_coordinates`' memo key, or ``None`` when its result may
    depend on more than its arguments.

    A symbolic range, or an index symbol that is neither an iteration nor an
    indirect variable (a dynamic size), reaches ``_concretize_for_cmp``, which
    branches on ``V.graph``'s size hint for it: the same arguments can then
    map differently in another graph. Such calls are not memoized. The ranges
    keep their order, as ``find_repeat_vars`` walks them in order.
    """
    concrete = (int, sympy.Integer)
    if not all(isinstance(r, concrete) for r in var_ranges.values()):
        return None
    known = set(var_ranges)
    if indirect_sizes is not None:
        if not all(isinstance(r, concrete) for r in indirect_sizes.values()):
            return None
        known |= set(indirect_sizes)
    if not getattr(index, "free_symbols", set()) <= known:
        return None
    return (
        tuple(size),
        tuple(stride),
        tuple(var_ranges.items()),
        index,
        None if indirect_sizes is None else tuple(indirect_sizes.items()),
    )


@clear_on_fresh_cache
@functools.lru_cache(maxsize=1 << 16)
def _compute_coordinates_memo(size, stride, var_ranges, index, indirect_sizes):
    """The coordinates (as a tuple) and repeat info for one memo key."""
    repeat_info: dict = {}
    coordinates = _compute_coordinates_uncached(
        list(size),
        list(stride),
        dict(var_ranges),
        index,
        None if indirect_sizes is None else dict(indirect_sizes),
        repeat_info,
    )
    return tuple(coordinates), repeat_info


def _copy_containers(value):
    """``value`` with its dicts, lists and tuples copied; the sympy leaves are
    immutable and shared. Callers edit the repeat info they are handed
    (``pass_utils`` snapshots its entries with ``dict(info)``)."""
    if isinstance(value, dict):
        return {k: _copy_containers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_containers(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_containers(v) for v in value)
    return value


def _compute_coordinates_uncached(
    size: Sequence[sympy.Expr],
    stride: Sequence[sympy.Expr],
    var_ranges: dict[sympy.Symbol, sympy.Expr],
    index: sympy.Expr,
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    repeat_info_out: "dict[sympy.Symbol, dict] | None" = None,
) -> list[sympy.Expr]:
    """:func:`compute_coordinates` without the memo."""
    assert all(isinstance(s, (int, sympy.Integer)) for s in stride), (
        f"compute_coordinates requires concrete strides, got {stride}"
    )
    assert all(isinstance(s, (int, sympy.Integer)) for s in size), (
        f"compute_coordinates requires concrete sizes, got {size}"
    )

    # Python ints keep the comparisons below (n^2 of them here, and n per term in
    # add_term) out of sympy's relational machinery; sympy arithmetic in the
    # output expressions promotes them back.
    size = [int(s) for s in size]
    stride = [int(s) for s in stride]

    # A constant index (a rank-0 access) may arrive as a bare int; the code
    # below relies on the sympy API (``free_symbols``, ``xreplace``).
    index = sympy.sympify(index)
    # Convert ModularIndexing expressions to sympy.Mod before processing
    index = convert_modular_indexing(index)
    repeat_info = find_repeat_vars([index], var_ranges)
    if repeat_info_out is not None:
        repeat_info_out.update(repeat_info)

    n = len(size)
    # compute coordinate expressions
    coordinates = [sympy.S.Zero] * n

    def add_term(var, step, limit):
        # Concretize step and limit for comparison logic only.  The symbolic
        # ``step`` and ``limit`` are still used in the coordinate *output*
        # expressions (``var * step // st``), preserving symbolic output.
        # TODO(issue#1373): replace with sympy predicates to avoid concretization.
        concrete_step = _concretize_for_cmp(step)
        concrete_limit = _concretize_for_cmp(limit)

        # ``limit`` below ``step`` means the access walks the dimension
        # backwards (the index carries a term like ``N - 1 - var``, as
        # ``prims.rev`` / ``Tensor.flip`` produces).  Every dim test below
        # compares a non-negative ``stride[dim]`` against ``concrete_step``, so
        # a descending term can match no dim and would be dropped from
        # ``coordinates`` entirely -- silently yielding the coordinate for
        # ``var == 0`` at every iteration.  Device coordinates can only ascend,
        # so reject it loudly instead (see issue #3558).
        #
        # Testing ``limit - step`` rather than ``step``'s sign isolates the
        # direction from any additive constant folded into both: for a term
        # ``a*var + b`` over range ``R``, ``limit - step == a*(R - 1)``, so the
        # comparison sees ``a``'s sign alone.
        if concrete_limit < concrete_step:
            raise Unsupported(
                f"index term for {var} runs backwards (step {step}, limit "
                f"{limit}): reversed traversal of a tensor dimension cannot "
                f"be expressed as a device coordinate"
            )

        def _wrap_and_project(target_stride):
            # Wrap by every larger stride the variable's range crosses, from the
            # largest down, then project onto ``target_stride``.  Wrapping by the
            # next larger stride alone is exact only when the strides divide each
            # other; for [8, 65] (strides 64, 65, 1) the stick coordinate must
            # also be wrapped by the row stride 65: Mod(Mod(c0, 65), 64).
            enclosing = sorted(
                {
                    _concretize_for_cmp(stride[j])
                    for j in range(n)
                    if size[j] > 1
                    and _concretize_for_cmp(stride[j]) > target_stride
                    and _concretize_for_cmp(stride[j]) < concrete_limit
                },
                reverse=True,
            )
            # Mod(Mod(x, a), b) == Mod(x, b) when b divides a, so a stride that a
            # later one divides adds nothing.  Dropping it keeps the chain minimal
            # and does not rely on sympy folding it: sympy turns
            # Mod(64*Mod(d0, 12), 256) into 64*Mod(Mod(d0, 12)**2, 4), which is
            # wrong.
            term = var * step
            for s in _minimal_wrap_chain(enclosing):
                term = term % s
            return term // target_stride

        # find primary dim with largest stride less than or equal to step
        primary_stride = 0
        primary_dim = -1
        for dim in range(n):
            if size[dim] == 1:
                continue  # ignore dim with size 1
            st = _concretize_for_cmp(stride[dim])
            if st <= concrete_step and st > primary_stride:
                # found candidate primary dim
                primary_stride = st
                primary_dim = dim
            elif st > concrete_step and st < concrete_limit:
                # var range intersects dim, add term
                coordinates[dim] += _wrap_and_project(st)
        # add term for primary dim
        if primary_stride > 0:
            coordinates[primary_dim] += _wrap_and_project(primary_stride)

    free_vars = index.free_symbols
    offset = index.xreplace(dict.fromkeys(free_vars, 0))
    offset_digits: list[tuple[int, sympy.Expr]] = []

    if offset > 0:
        index = index - offset
        # A concrete offset is decomposed positionally so a padded layout does
        # not leak a modular residual onto the stick coordinate (see
        # _decompose_constant_offset).  Symbolic offsets, or an offset that
        # cannot be fully peeled, fall back to add_term's original behavior.
        digits = _constant_offset_digits(offset, size, stride)
        if digits is None:
            add_term(var=offset, step=sympy.S.One, limit=sympy.oo)
        else:
            offset_digits = digits
            for d, digit in digits:
                coordinates[d] += digit
    widen_for_offset = False
    gate_exact = True
    if offset_digits:
        last = index.xreplace(
            {
                v: int(var_ranges[v]) - 1
                for v in free_vars
                if v in var_ranges and isinstance(var_ranges[v], (int, sympy.Integer))
            }
        )
        extent = max(
            (int(sz) * int(st) for sz, st in zip(size, stride) if st > 0), default=0
        )
        widen_for_offset = (
            isinstance(last, (int, sympy.Integer)) and last + offset < extent
        )
        # ``last`` puts every var at its largest value at once, which is the
        # index's maximum only when every term is linear in its var (so
        # monotone). A repeat var such as Mod(v, m) with m < range peaks below
        # its last value, so the gate can pass while the true maximum runs
        # past the extent into a stick's tail. Then an in-bounds carry cannot
        # be told apart from a read of the tail, and nothing is widened.
        var_terms = [
            (v, index.xreplace(dict.fromkeys(free_vars - {v}, 0))) for v in free_vars
        ]
        gate_exact = all(t == v * t.xreplace({v: 1}) for v, t in var_terms)

    def offset_needs_carry(step, max_pos) -> bool:
        """Whether the offset pushes a term past the dims it walks.

        The term's positions run up to ``max_pos`` (multiples of ``step``) and
        walk the dims whose stride lies in [step, max_pos], which together
        cover positions below the largest ``stride * size`` among them. The
        offset digits on those dims add ``digit * stride``. A carry is needed
        only if the term fits that coverage on its own but not with the offset:
        - an offset that stays inside the coverage needs none, including a
          padded stick's tail (e.g. a 100-wide row in 2 sticks covers 128);
        - a term that already runs past the coverage without the offset reads
          past its dims (a padded layout's gap) independently of the offset,
          and keeps the pre-widening behaviour.
        """
        c_step, c_max = _concretize_for_cmp(step), _concretize_for_cmp(max_pos)
        walked_dims = [
            d for d in range(n) if size[d] > 1 and c_step <= stride[d] <= c_max
        ]
        if not walked_dims:
            return False
        coverage = max(stride[d] * size[d] for d in walked_dims)
        walked = sum(
            (digit * stride[d] for d, digit in offset_digits if d in walked_dims),
            sympy.S.Zero,
        )
        return c_max < coverage <= c_max + walked

    def other_spans(var: sympy.Symbol) -> list[tuple[int, float]]:
        """``(step, last position)`` of each other loop var's own term.

        A var walks a dim when its positions reach that dim, so a carry into
        the dim must not happen if any of these spans overlaps it.  A term that
        is not linear in its var (a Mod, a floor, a product of vars) has no
        single step to bound, so it is treated as walking every dim.
        """
        spans: list[tuple[int, float]] = []
        for other in free_vars - {var}:
            rng = var_ranges.get(other)
            if not isinstance(rng, (int, sympy.Integer)) or int(rng) <= 1:
                continue
            other_term = index.xreplace(dict.fromkeys(free_vars - {other}, 0))
            other_step = other_term.xreplace({other: 1})
            if (
                isinstance(other_step, (int, sympy.Integer))
                and other_step > 0
                and other_term == other * other_step
            ):
                spans.append((int(other_step), int(other_step) * (int(rng) - 1)))
            else:
                spans.append((1, float("inf")))
        return spans

    if not repeat_info and _has_misaligned_step(
        index, free_vars, var_ranges, size, stride
    ):
        # A step that is not a whole number of the stride it lands on leaves a
        # remainder that carries into the smaller dims, and the carry depends on
        # the other variables too, so the coordinates cannot be built one
        # variable at a time.  Decompose the whole index position instead.
        limit = sum(
            _concretize_for_cmp(
                index.xreplace({v: 1, **dict.fromkeys(free_vars - {v}, 0)})
            )
            * (_concretize_for_cmp(var_ranges[v]) - 1)
            for v in free_vars
            if v in var_ranges
        )
        for dim in range(n):
            st = _concretize_for_cmp(stride[dim])
            if size[dim] == 1 or st <= 0 or st > limit:
                continue
            term = index
            for enclosing in _minimal_wrap_chain(
                sorted(
                    {
                        _concretize_for_cmp(stride[j])
                        for j in range(n)
                        if size[j] > 1 and st < _concretize_for_cmp(stride[j]) <= limit
                    },
                    reverse=True,
                )
            ):
                term = term % enclosing
            coordinates[dim] += term // st
        return coordinates

    for var in free_vars:
        # Skip symbols that are not loop variables (e.g. size symbols
        # injected by dynamic shapes that appear in the index expression
        # but are not iteration variables).
        if var not in var_ranges:
            # Indirect index variables (tmp0/indirect0) are not loop vars.
            # Skip if indirect_sizes not provided — allows pre-scheduler
            # code that doesn't yet support indirect access to proceed.
            if indirect_sizes is not None and var in indirect_sizes:
                range_val = indirect_sizes[var]
            elif indirect_sizes is not None:
                raise Unsupported(
                    f"indirect symbol {var} not found in indirect_sizes {indirect_sizes}"
                )
            else:
                continue
        else:
            range_val = var_ranges[var]

        # Skip vars with trivial range.  For symbolic ranges we cannot
        # statically determine triviality, so we assume they are non-trivial.
        if isinstance(range_val, (int, sympy.Integer)) and int(range_val) <= 1:
            continue

        if var in repeat_info:
            info = repeat_info[var]
            if info["kind"] == "mod":
                repeat_terms = [(info["node"], sympy.S.One, info["modulus"])]
            elif info["kind"] == "mul_mod":
                coeff = info["coeff"]
                repeat_terms = [(info["node"], coeff, coeff * info["modulus"])]
            elif info["kind"] == "mixed_radix":
                repeat_terms = [
                    (digit["node"], digit["coeff"], digit["coeff"] * digit["modulus"])
                    for digit in info["digits"]
                ]
            else:
                repeat_terms = []
            # Repeat terms are not widened for the offset (pre-widening
            # behaviour).
            for node, rstep, rlimit in repeat_terms:
                add_term(var=node, step=rstep, limit=rlimit)
            continue

        # isolate current var
        term = index.xreplace(dict.fromkeys(free_vars - {var}, 0))

        mods_with_var = [m for m in term.atoms(sympy.Mod) if m.has(var)]
        if len(mods_with_var) > 1:
            raise Unsupported(
                f"variable {var} (range {range_val}) appears in multiple Mod "
                f"expressions {mods_with_var} and cannot be mapped to coordinates."
            )

        # compute index({var=1}) and index({var=var_ranges[var]})
        step = term.xreplace({var: 1})
        limit = term.xreplace({var: range_val})
        if sympy.sympify(step).is_positive and term == var * step:
            # A positive linear term reaches step * (range_val - 1), not
            # step * range_val. Keep an exclusive upper bound for add_term's
            # strict comparisons so a value exactly at a boundary still
            # produces the required modulo and carry. Other expressions keep
            # the existing bound; their last value need not be their maximum.
            limit = step * (range_val - 1) + 1
            # The offset's digits on the dims this var walks shift its range:
            # a slice of rows [1, 3) over a merged (A, 2) dim fits in the inner
            # dim on its own but carries into the outer one once the offset is
            # added. Widen the limit by that part of the offset so add_term
            # emits the carry terms, which normalize_coordinates then fuses
            # back into one ``var + offset`` coordinate. A carry only means
            # something for an in-bounds access, and only into dims no other
            # var walks: a padded layout reads a row's tail past its end, and
            # carrying that into the next row's dim would mix two vars.
            # Widen only when the offset actually pushes this var past the
            # dims it walks (see offset_needs_carry), and only when the
            # in-bounds gate is exact; otherwise keep the un-widened
            # coordinates (the pre-widening behaviour).
            concrete_step = _concretize_for_cmp(step)
            widen = (
                widen_for_offset
                and gate_exact
                and offset_needs_carry(step, step * (range_val - 1))
            )
            spans = other_spans(var) if widen else []
            unwidened_limit = limit
            # Fixed point on ``limit``: widening by the digits on the walked
            # dims can bring a further dim (and its digit) into range, so
            # repeat until the widened limit stops changing.
            while widen:
                concrete_limit = _concretize_for_cmp(limit)
                walked_offset = sum(
                    (
                        digit * stride[d]
                        for d, digit in offset_digits
                        if concrete_step <= stride[d] < concrete_limit
                    ),
                    sympy.S.Zero,
                )
                widened = step * (range_val - 1) + 1 + walked_offset
                if widened == limit:
                    break
                concrete_widened = _concretize_for_cmp(widened)
                newly_walked = [
                    d
                    for d in range(n)
                    if size[d] > 1 and concrete_limit <= stride[d] < concrete_widened
                ]
                # The carry cannot be expressed safely when the wrap onto a new
                # dim is not a coordinate (floor(step * var / stride) with a
                # stride that is not a whole number of steps, as on a padded
                # layout), or when it would land on a dim another var walks
                # (its positions [step, last] overlap the dim's range
                # [stride, stride * size), including the dim its own step lands
                # in). Then keep the un-widened limit, the pre-widening
                # behaviour, rather than raise: compute_coordinates also runs on
                # candidate layouts over iteration ranges padded to a stick, where
                # an apparent carry can come from the padded tail iterations
                # alone, and rejecting there would fail compiles that work.
                if any(stride[d] % concrete_step for d in newly_walked) or any(
                    lo < stride[d] * size[d] and last_pos >= stride[d]
                    for d in newly_walked
                    for lo, last_pos in spans
                ):
                    limit = unwidened_limit
                    break
                limit = widened

        add_term(var=var, step=step, limit=limit)

    # NOTE: indirect_access_subs substitution is NOT applied here. It is deferred to
    # after align_tensors() so that indirect symbols are decomposed as regular variables.
    # The substitution is applied in simplify_op_spec() after align_tensors completes.
    return coordinates


def _is_range_subset(expr: sympy.Expr, coord: sympy.Expr, v: sympy.Symbol) -> bool:
    """
    Return True if the set of values expr can produce (as v varies) is a subset
    of the values coord can produce.

    Handles two cases:
    - coord == v: coord is unbounded, so any expr in v is a subset.
    - coord == Mod(v, b) and expr == Mod(v, a) with a <= b: [0,a-1] ⊆ [0,b-1].

    Both coord and expr can have optional constant offsets, but they must match.
    """
    if expr.free_symbols == {v} and coord.free_symbols == {v}:
        # Strip constant offsets if both have them
        expr_offset = expr.xreplace({v: 0})
        coord_offset = coord.xreplace({v: 0})
        if expr_offset != coord_offset:
            return False
        expr = expr - expr_offset
        coord = coord - coord_offset

    if coord == v:
        return True
    if (
        isinstance(coord, sympy.Mod)
        and isinstance(expr, sympy.Mod)
        and coord.args[0] == v
        and expr.args[0] == v
    ):
        coord_mod = coord.args[1]
        expr_mod = expr.args[1]
        return bool(sympy.Le(expr_mod, coord_mod))
    return False


def matching_dim(coords: list[sympy.Expr], expr: sympy.Expr) -> Optional[int]:
    """
    Given a coordinate array and an expression, determine if there is a unique
    dimension in coords whose possible values are a superset of expr's possible
    values (both expressed in the single free variable of expr).  Return None if
    expr does not have exactly one free variable or if there is not exactly one
    matching dimension in coords.

    .. deprecated::
        Does not handle factorized layouts where a variable spans multiple host
        dims. New code should use ``_host_size_stride_for_expr`` in
        ``pass_utils.py`` instead, which resolves factorized expressions via
        ``_factorized_chain``.
    """
    if len(expr.free_symbols) != 1:
        return None
    v = next(iter(expr.free_symbols))
    dims = [d for d, e in enumerate(coords) if _is_range_subset(expr, e, v)]
    if len(dims) != 1:
        return None
    else:
        return dims[0]


@dataclass(order=True)
class Term:
    """
    A term num*(var%mod)//den + offset in a coordinate expression.
    Includes the size of the dimension the expression is intended for.
    Constant including zero is represented as Term(None, None, None, None, dim_size, offset).
    """

    num: sympy.Expr | None  # numerator
    den: sympy.Expr | None  # denominator
    var: sympy.Expr | None  # variable
    mod: sympy.Expr | None  # modulo
    dim_size: sympy.Expr
    offset: sympy.Expr = sympy.S.Zero  # offset
    # ``(true, covered)`` when this term is the outer part of a split dim whose
    # extent the split does not divide: the parts cover ``covered`` elements of
    # a device dim that holds ``true``, so every stride outside it must be
    # scaled by ``true / covered`` (issue #6738).
    pitch: "tuple[int, int] | None" = field(default=None, compare=False)
    # True when this term is an inner part of a split dim and the slice start
    # landed on it (x[16:272].view(4, 64, 64): row ``c1 + 16`` of a 64-row
    # group).  Its device dim is then read whole from a nonzero start, which
    # codegen must keep as an address offset (issue #6738).
    split_start: bool = field(default=False, compare=False)

    @staticmethod
    def from_coordinate(term, var, var_range, dim_size):
        """Convert one single-variable coordinate term to ``Term``.

        ``Mod(FloorDiv(var, divisor), radix)`` is one digit of a
        mixed-radix decomposition. Its equivalent normalized form is
        ``(var % (divisor * radix)) // divisor``; retaining both bounds is
        essential when ``align_tensors`` splits the original loop variable.
        """
        coeff = sympy.S.One
        body = term
        if term.func == sympy.Mul and term.args[0].is_rational:
            coeff, body = term.args
            # TODO: handle non-unit fractions
            # https://github.com/torch-spyre/torch-spyre/issues/1353
            assert coeff.numerator == 1 or coeff.denominator == 1, (
                f"Unsupported coordinate expression {term}"
            )

        divisor = sympy.S.One
        modulus = var_range
        if body == var:
            pass  # plain variable: keep divisor 1 and modulus var_range
        elif isinstance(body, FloorDiv) and body.args[0] == var:
            divisor = body.args[1]
        elif body.func == sympy.Mod:
            base, radix = body.args
            if base == var:
                modulus = radix
            elif isinstance(base, FloorDiv) and base.args[0] == var:
                divisor = base.args[1]
                modulus = divisor * radix
            else:
                raise Unsupported(
                    f"Unsupported modular coordinate expression {body} for {var}"
                )
        else:
            raise Unsupported(f"Unsupported coordinate expression {term}")

        return Term(
            coeff.numerator,
            coeff.denominator * divisor,
            var,
            modulus,
            dim_size,
        )


def stick_dims_from_size(device_size: Sequence, elems_per_stick: int) -> list[int]:
    """Indices of the stick device dims for a ``device_size``, outermost first.

    A stick dimension is a device dim of size > 1 whose row-major stride, computed
    from ``device_size``, is below ``elems_per_stick``. The stick dims of a valid
    layout hold exactly one stick: their sizes multiply to ``elems_per_stick`` and
    each stride divides it. A standard layout has one stick dim; a QFP8WT layout
    ``[.., N/64, K/2, 64, 2]`` has two.

    Returns an empty list when no device dim has size > 1 (a degenerate layout
    with nothing to be a stick). A caller that needs a stick position anyway
    uses the last dim.

    This only classifies dims. Checking that a layout's stick dims hold exactly
    one stick is validation, done by ``pass_utils.stick_dims``. This helper accepts
    partial and mixed-radix sticks. ``align_tensors_pure`` accepts a multi-dim run
    only when it is trailing and each dim is one term with ``den == 1`` (see
    ``_check_multi_dim_stick_run``).
    """
    size = [int(s) for s in device_size]
    stride = [1] * len(size)
    for i in range(len(size) - 2, -1, -1):
        stride[i] = stride[i + 1] * size[i + 1]
    dims = [
        i
        for i, (d_size, d_stride) in enumerate(zip(size, stride))
        # A dim whose extent reaches past one stick spans several sticks, so it is
        # an outer dim, e.g. the 256 of [.., 256, 1, 64] with 128 per stick.
        if d_size > 1 and d_stride < elems_per_stick
        if d_stride * d_size <= elems_per_stick
    ]
    return dims


def validate_stick_dims(device_size: Sequence, elems_per_stick: int) -> list[int]:
    """``stick_dims_from_size``, rejecting a layout whose stick dims are malformed.

    A valid layout's stick dims hold exactly one stick: each stride divides the
    stick size, and their sizes multiply to it. A single stick dim may hold only
    part of a stick (a sub-stick layout such as ``[.., 256, 64]`` at 128 per
    stick). Raises ``Unsupported`` otherwise.
    """
    dims = stick_dims_from_size(device_size, elems_per_stick)
    size = [int(s) for s in device_size]
    stride = [1] * len(size)
    for i in range(len(size) - 2, -1, -1):
        stride[i] = stride[i + 1] * size[i + 1]
    for i in dims:
        if elems_per_stick % stride[i] != 0:
            raise Unsupported(
                f"stick dimension {i} of {size} has stride {stride[i]}, which "
                f"does not divide the stick size {elems_per_stick}"
            )
    stick_elems = math.prod(size[i] for i in dims)
    partial = len(dims) == 1 and elems_per_stick % stick_elems == 0
    if dims and stick_elems != elems_per_stick and not partial:
        raise Unsupported(
            f"stick dimensions {dims} of {size} hold {stick_elems} elements, "
            f"expected a full stick of {elems_per_stick}"
        )
    return dims


def normalize_coordinates(
    var_ranges: dict[sympy.Symbol, sympy.Expr],
    size: Sequence[sympy.Expr],
    coordinates: Sequence[sympy.Expr],
    synthetic_var_fn: Callable[[], sympy.Symbol],
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    compare_value: Callable[[sympy.Expr], int | float] = _concretize_for_cmp,
    stick_dims: Sequence[int] | None = None,
) -> list[Term]:
    """
    Normalize coordinate expressions obtained from compute_coordinates.

    If mod is absent from term assume term does not overflow dim_size.
    Assume num or den is 1.

    Break each expression into list of terms.
    If expr has no mod, use var_range instead.

    Split dimension into n dimensions if expression has n>1 terms.
    Split dim_size into n according to iteration range of each term.
    Fuse contiguous dimensions if corresponding terms can be fused.  Size-1
    device dims with a constant zero coordinate are dropped, and do not stop
    the dims on either side of them from fusing.
    """

    # Device dims of the stick run; they are never split as outer tiles.
    stick_set = set(stick_dims) if stick_dims is not None else {len(size) - 1}

    # terms in non-increasing stride order
    terms = []

    for dim_idx, (coordinate, dim_size) in enumerate(zip(coordinates, size)):
        # sympy uses floor to encode integer divisions, remove
        expr = coordinate.replace(sympy.floor, lambda x: x)
        free_vars = expr.free_symbols
        offset = expr.xreplace(dict.fromkeys(free_vars, sympy.S.Zero))

        if len(free_vars) == 0:
            if dim_size > 1 and dim_idx not in stick_set:
                # A non-stick dimension with no variables but size > 1 indicates an elided
                # dimension with offset/gap. Create a new variable to restore this dimension.
                var = synthetic_var_fn()
                var_ranges[var] = 1
                num = den = mod = sympy.S.One
                terms.append(Term(num, den, var, mod, dim_size, offset))
            else:
                # A constant coordinate on a stick-run dim is valid: the offset
                # is the HBM base address baked into the device coordinate by the
                # layout engine.  Keep it in the Term so downstream code can use it
                # as a constant address contribution.  Any other size-1 dim must
                # have a zero offset: such a term is dropped when fusing, so a
                # nonzero offset would be silently lost.
                assert dim_idx in stick_set or offset == 0
                terms.append(Term(None, None, None, None, dim_size, offset))
            continue
        # If any free symbols are not loop vars, check if they're indirect symbols
        # with known sizes (from indirect_sizes). If so, treat them like loop vars.
        if not free_vars.issubset(var_ranges.keys()):
            unknown_vars = free_vars - var_ranges.keys()
            if not (
                indirect_sizes is not None
                and unknown_vars.issubset(indirect_sizes.keys())
            ):
                # Symbols with unknown ranges: pass the raw coordinate through
                # as an opaque offset on a var=None term.
                terms.append(Term(None, None, None, None, dim_size, offset=coordinate))
                continue
        dim_terms = []  # terms for current dimension
        for var in free_vars:
            # Resolve the range for this variable: loop var from var_ranges, or indirect from indirect_sizes
            if var in var_ranges:
                var_range = var_ranges[var]
            elif indirect_sizes is not None and var in indirect_sizes:
                var_range = indirect_sizes[var]
            else:
                raise Unsupported(
                    f"Variable {var} in coordinate {expr} has no entry in var_ranges or indirect_sizes"
                )

            # extract term for each var
            term = expr.xreplace(dict.fromkeys(free_vars - {var}, 0)) - offset
            dim_terms.append(Term.from_coordinate(term, var, var_range, dim_size))
        # sort dim_terms in increasing (num, mod) order so that z + offset
        # vars (num=1, mod=1) always sort before real iteration vars (num=1, mod=N)
        # when num is equal
        dim_terms.sort(
            key=lambda t: (
                compare_value(t.num),
                compare_value(t.mod),
            )
        )

        for dim_term in dim_terms[::-1]:
            dim_term.offset = offset // dim_term.num
            offset %= dim_term.num
        for dim_term in dim_terms[:-1]:
            if dim_term.offset != 0:
                dim_term.split_start = True
        # Whatever is left is smaller than the smallest stride; it is placed
        # inside the gap dim realized for that term below.
        residual_offset = offset

        # split dims with n>1 terms
        split_dim_terms = []

        cum_size = 1
        # Save original numerators before the loop resets them to 1.
        # dim_terms[i].num is the flat-index step for variable i.  The
        # device-dimension range for variable i equals the ratio of
        # consecutive steps: original_nums[i+1] // original_nums[i].
        # Using dim_terms[i+1].num directly (which has already been reset
        # to 1 for lower terms) would give the next variable's raw step,
        # producing inflated dim_sizes and spurious backGaps when 3+ vars
        # share a single flat device dimension (e.g. ho*96+kh*24+wo*4+kw).
        original_nums: list[sympy.Expr] = [cast(sympy.Expr, t.num) for t in dim_terms]
        # for all terms but the last
        for i in range(0, len(dim_terms) - 1):
            # range of variable i = step[i+1] / step[i]
            dim_terms[i].dim_size = original_nums[i + 1] // original_nums[i]
            # set numerator of next term to 1
            dim_terms[i + 1].num = 1
            # compute cumulative dim_size of all terms up to current term
            cum_size *= dim_terms[i].dim_size
            # append corrected term
            split_dim_terms.append(dim_terms[i])
        # Set last dim_size to the residual size and append.
        #
        # The residual is a FLOOR, so when ``cum_size`` does not divide the axis
        # extent it can land BELOW the range of the variable this term carries --
        # and that range must be representable in the device dim, or the outermost
        # loop positions have no slot at all.
        #
        # A windowed read with stride > kernel is where this is problematic.  A pool
        # over a 128-wide axis at ``k=5 s=10`` has the coordinate ``10*c0 + c3`` with
        # ``c0`` over 13 output positions: the inner term takes ``dim_size`` 10 (the
        # stride), leaving a residual of ``128 // 10 == 12`` for ``c0``.  Output
        # position 12 -- reading columns 120..124, which fit inside the axis --
        # then has nowhere to live, the input device_size becomes
        # ``[1, 12, 10, 12, 10, 64]`` covering only 120 of 128 columns, and the
        # emitted per-core addresses advance 1181 pixels per output row instead of
        # 1280 (issue: gapped pools wrong when ``W_in % stride >= kernel``).
        # ``s=9`` escapes only by luck: ``128 // 9 == 14`` already equals c0's range.
        #
        # The clamp below raises the residual only up to the number of positions
        # the term actually carries, so the floor stands wherever it is already
        # sufficient (every exactly-tiling and every ``s <= k`` geometry is
        # untouched: ``s=9`` keeps 14, ``s=5`` keeps 25) and the extent never falls
        # below the loop range it must hold.  Deliberately NOT a plain
        # ``ceil(dim_size / cum_size)``: that inflates the extent past the range
        # whenever the axis does not divide evenly (``ceil(128/9) == 15`` against a
        # range of 14), re-introducing the spurious-backGap class of bug the
        # comment above warns about.
        # Pairs with _pool_spatial_pitch_scale in codegen/superdsc.py: this
        # clamp raises the split residual so the loop range fits; that function
        # scales the strides spanning the (outer, window) pair.
        residual = dim_size // cum_size
        last = dim_terms[-1]
        # Only a dim that was actually SPLIT can have a floored residual.  With a
        # single term ``cum_size`` is 1, so ``residual`` is the declared size
        # itself -- authoritative by construction, and legitimately SMALLER than
        # the coordinate span when the layout has a gap (a 3-wide dim addressed by
        # ``floor(Mod(c1,256)/64)``, whose span is 4: 3*64 < 256).  Clamping there
        # would destroy the gap; see test_fusion_declined_when_pair_is_not_dense.
        if len(dim_terms) > 1 and last.mod is not None and last.den is not None:
            try:
                # Positions this term carries is ``ceil(mod / den)``, NOT ``mod``:
                # with a divisor present (a mixed-radix digit such as
                # ``floor(c1/128)`` over a 2048-range var) ``mod`` is the whole
                # variable range and only ``mod // den`` of it lands on this dim.
                # Clamping to ``mod`` there inflated a 16-wide dim to 2048 and
                # broke five coordinate fusion tests.
                # A Mod digit's ``mod`` is its radix, which can exceed the
                # variable's range (``Mod(c0, 16)`` over 13 positions); the term
                # then carries only ``ceil(range / den)`` positions, so cap at
                # the range or the clamp would over-declare the extent.
                carried = int(last.mod)
                var_range = var_ranges.get(last.var)
                if var_range is not None:
                    carried = min(carried, int(var_range))
                span = -(-carried // int(last.den))
                if int(residual) < span:
                    residual = sympy.Integer(span)
            except (TypeError, ValueError):
                # Symbolic residual, range or divisor (dynamic shapes): leave the
                # floor alone rather than emit an unresolvable Max().
                pass
        dim_terms[-1].dim_size = residual
        # The residual is a floor: when the parts do not divide the dim (a
        # [272, ...] dim read as 4 x 64), they cover fewer elements than the
        # dim holds, and every stride outside it, which is built from the
        # sizes inside, comes out short (issue #6738).  Record the true and
        # covered extents so codegen can scale those strides.
        if len(dim_terms) > 1:
            try:
                true_extent, covered = int(dim_size), int(residual * cum_size)
            except (TypeError, ValueError):
                pass  # symbolic sizes: leave the floor alone
            else:
                if 0 < covered < true_extent:
                    dim_terms[-1].pitch = (true_extent, covered)
        split_dim_terms.append(dim_terms[-1])

        # accumulate terms in reverse order to ensure non-increasing device strides
        terms += reversed(split_dim_terms)

        # The innermost term is the only one that can still carry num > 1 (the
        # loop above resets num for every other term): its variable steps over
        # ``num`` elements of the device dim per iteration, e.g. ``2*d1`` from a
        # stick-aligned slice of a stick dim that a view split in two, or from
        # ``x[..., ::2, :]``.  Realize that stride as an explicit inner gap dim
        # of size ``num`` so the address arithmetic stays exact:
        #
        # - the term's own extent must then be counted in iterations of its
        #   variable.  For a lone term ``dim_size`` is still in device units,
        #   so divide it by ``num`` -- leaving it inflates the dim, and with it
        #   every outer stride (issue #4050: output row l read input row 2*l).
        #   With several terms the split loop already sized it in iterations.
        # - the gap dim is a non-stick dim of size > 1 whose coordinate is the
        #   constant residual offset below the stride (``1`` for ``2*d1 + 1``,
        #   ``0`` for ``2*d1``).  Like the elided-dimension case above, it needs
        #   a synthetic size-1 variable to hang off even when the offset is 0:
        #   a variable-free gap dim is misaddressed by the backend, which then
        #   reads a tiled ``[sticks, rows, 64]`` source in row-major order.
        #
        # The stick dim (last coordinate) is left alone: within-stick strides
        # are not representable and are rejected downstream.
        inner = split_dim_terms[0]
        if inner.num > 1 and dim_idx not in stick_set:
            stride = inner.num
            inner.num = sympy.S.One
            if len(split_dim_terms) == 1:
                if inner.dim_size % stride != 0:
                    # An incomplete final group is addressable on the outermost
                    # physical axis: rounding its descriptive extent does not
                    # change any enclosing stride. Keep the iteration count
                    # unchanged, and prove that every selected coordinate is
                    # inside the original allocation before adding the gap.
                    count = var_ranges.get(inner.var)
                    start = stride * inner.offset + residual_offset
                    if not (
                        all(s == 1 for s in size[:dim_idx])
                        and count is not None
                        and sympy.sympify(count).is_Integer
                        and count > 0
                        and coordinate == stride * inner.var + start
                        and start >= 0
                        and start + stride * (count - 1) < dim_size
                    ):
                        raise Unsupported(
                            f"strided coordinate {coordinate} walks a dim of size "
                            f"{dim_size} in steps of {stride}, which does not divide it"
                        )
                    inner.dim_size = (inner.dim_size + stride - 1) // stride
                else:
                    inner.dim_size //= stride
            var = synthetic_var_fn()
            var_ranges[var] = 1
            terms.append(
                Term(
                    sympy.S.One,
                    sympy.S.One,
                    var,
                    sympy.S.One,
                    stride,
                    residual_offset,
                )
            )
        elif residual_offset != 0:
            # Only a within-stick stride can get here (``2*d + 1`` on the stick
            # dim); there is no gap dim to place the residual in.
            raise Unsupported(
                f"coordinate {coordinate} on dim {dim_idx} has offset "
                f"{residual_offset} below its stride, which cannot be addressed"
            )

    # fuse contiguous dimensions when possible
    # never fuse last dimension = stick dimension!
    # The stick dims' terms are never fused into the terms before them: a
    # multi-dim stick (QFP8WT's [64, 2]) would otherwise merge its 64-wide dim
    # into the N tile beside it.
    n_stick = max(1, len(stick_set))
    body, stick_tail = terms[:-n_stick], terms[-n_stick:]
    if not body:
        return list(stick_tail)
    fused_terms = []
    fused_term = body[0]
    # Whether a transparent placeholder term was skipped since ``fused_term``
    # was last (re)set.  A placeholder is a size-1 device dim with a constant
    # zero coordinate, e.g. the squeezed ``seq`` dim that
    # ``get_generic_stick_layout`` puts *between* ``H`` and the non-stick half
    # of ``D`` for a ``[B, H, 1, D]`` attention output.  It occupies no space
    # and is discarded by the flush guards below, but because this scan only
    # compares neighbouring list entries it would flush the pending term and
    # break a fusion run between two dims that ``compute_coordinates`` already
    # treats as stride-adjacent (``next_stride`` ignores ``size == 1`` dims).
    # Splitting an otherwise contiguous axis that way makes ``align_tensors``
    # mint an extra loop variable for it, and for a matmul that produces a
    # second reduction dim, which the backend cannot schedule (a bmm contracts
    # exactly one dim; deeptools aborts with ``out_reuse_dim.size() == 1``).
    skipped_placeholder = False
    for term in body[1:]:
        if term.var is None and term.dim_size == 1 and term.offset == 0:
            skipped_placeholder = True
            continue
        if (
            fused_term.num == 1
            # A term whose dim is wider than its parts cover keeps its own
            # device dim, so the strides outside it can be scaled (#6738).
            and fused_term.pitch is None
            and term.pitch is None
            and fused_term.var == term.var
            and fused_term.den == term.mod
            # Fusing *across* a placeholder must not change the address that
            # any (dim, coordinate) pair encodes.  It provably does not when
            # the pair is densely packed (``den == term.den * term.dim_size``)
            # and the inner term skips no elements (``num == 1``); the outer
            # offset is then rescaled exactly below.  Adjacent terms keep the
            # historical predicate unchanged, but their outer offset is
            # rescaled below too: the rescale applies to both kinds of fusion.
            and (
                not skipped_placeholder
                or (term.num == 1 and fused_term.den == term.den * term.dim_size)
            )
        ):
            # fuse terms.  The outer offset counts outer steps, each of
            # fused_term.den // term.den inner steps (the inner digit's extent),
            # so it is rescaled into inner steps before the two add:
            # floor(c/40) + 1 and Mod(c, 40) + 24 fuse into c + 64, not c + 25
            # (issue #6795).
            inner_extent = cast(sympy.Expr, fused_term.den) // cast(
                sympy.Expr, term.den
            )
            fused_term.offset = fused_term.offset * inner_extent + term.offset
            fused_term.num = term.num
            fused_term.den = term.den
            fused_term.dim_size *= term.dim_size
        else:
            if fused_term.dim_size > 1 or fused_term.var is not None:
                fused_terms.append(fused_term)
            fused_term = term
        skipped_placeholder = False
    if fused_term.dim_size > 1 or fused_term.var is not None:
        fused_terms.append(fused_term)
    # the stick dims' terms, unfused
    fused_terms.extend(stick_tail)

    return fused_terms


@dataclass(frozen=True)
class AlignmentInputs:
    """Everything tensor alignment needs, captured without hidden graph state."""

    iteration_space: dict[sympy.Symbol, tuple[sympy.Expr, int]]
    tensors: list[dict[str, Any]]
    indirect_sizes: dict[sympy.Symbol, int] | None
    repeat_info: dict[sympy.Symbol, dict]
    concrete_ranges: dict[sympy.Symbol, int | float]
    restored_ranges: dict[sympy.Symbol, sympy.Expr | int | float]
    # Stick variables of an indirect index operand whose work division counts
    # entries, not sticks: each core may own fewer entries than one stick.
    entry_vars: frozenset[sympy.Symbol] = frozenset()


class UnalignedStickSplit(Unsupported):
    """A global alignment boundary cuts through one tensor's physical stick."""

    def __init__(
        self,
        tensor_index: int,
        variable: sympy.Symbol,
        boundary: int,
        stick_size: int,
        hint: str | None = None,
    ) -> None:
        self.tensor_index = tensor_index
        self.variable = variable
        self.boundary = boundary
        self.stick_size = stick_size
        message = (
            "tensor alignment boundary "
            f"{boundary} for {variable} cuts tensor {tensor_index}'s "
            f"physical stick of {stick_size} elements"
        )
        # Call-site-specific guidance, e.g. SpyreKernel._check_indirect_index_step
        # naming the documented remedy for its own checks, rather than leaving the
        # reader only this generic, internal-symbol-name message. Omitted by other
        # call sites, whose alignment failures aren't tied to one documented fix.
        if hint:
            message = f"{message}. {hint}"
        super().__init__(message)


def build_alignment_inputs(
    iteration_space: Dict[sympy.Symbol, Tuple[sympy.Expr, int]],
    tensors: list[Dict[str, Any]],
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    repeat_info: "dict[sympy.Symbol, dict] | None" = None,
    entry_vars: "frozenset[sympy.Symbol] | None" = None,
) -> AlignmentInputs:
    """Snapshot explicit inputs for a repeatable, side-effect-free alignment."""

    from .pass_utils import finite_upper_or_none

    concrete_ranges = {
        var: _concretize_for_cmp(value) for var, (value, _) in iteration_space.items()
    }
    restored_ranges: dict[sympy.Symbol, sympy.Expr | int | float] = {}
    for var, (value, _) in iteration_space.items():
        if (
            hasattr(value, "free_symbols")
            and value.free_symbols
            and finite_upper_or_none(value) is None
        ):
            restored_ranges[var] = concrete_ranges[var]
        else:
            restored_ranges[var] = value

    return AlignmentInputs(
        iteration_space=dict(iteration_space),
        tensors=[
            {
                "size": list(tensor["size"]),
                "coordinates": list(tensor["coordinates"]),
                "elems_per_stick": tensor["elems_per_stick"],
            }
            for tensor in tensors
        ],
        indirect_sizes=dict(indirect_sizes) if indirect_sizes is not None else None,
        repeat_info={
            symbol: dict(info) for symbol, info in (repeat_info or {}).items()
        },
        concrete_ranges=concrete_ranges,
        restored_ranges=restored_ranges,
        entry_vars=frozenset(entry_vars or ()),
    )


def _concrete_alignment_value(expr: sympy.Expr) -> int | float:
    if hasattr(expr, "free_symbols") and expr.free_symbols:
        raise Unsupported(f"alignment input is not concrete: {expr}")
    if expr == sympy.oo:
        return math.inf
    if expr == -sympy.oo:
        return -math.inf
    return int(expr)


def _check_multi_dim_stick_run(size: Sequence, run: list[int]) -> None:
    """Reject a multi-dim stick run that alignment cannot express.

    Alignment maps the last ``len(run)`` terms onto the run dims one to one, so
    the run must be the trailing, contiguous device dims. A one-dim run is not
    checked here.
    """
    n = len(run)
    if n > 1 and run != list(range(len(size) - n, len(size))):
        raise Unsupported(
            f"stick dims {run} of {list(size)} are not the trailing device dims; "
            "alignment supports a multi-dim stick only as a trailing run"
        )


def _check_multi_dim_stick_terms(
    size: Sequence, run: list[int], terms: "list[Term]"
) -> None:
    """Check the stick-run terms are one per run dim, each with ``den == 1``.

    The aligned coordinate of a run dim is ``var % dim_size + offset``, which
    drops ``den``; it is only right for ``den == 1``.
    """
    n = len(run)
    if n <= 1:
        return
    tail = terms[-n:]
    for dim, term in zip(run, tail):
        ok = term.dim_size == size[dim] and (
            term.var is None or (term.den == 1 and term.num == 1)
        )
        if not ok:
            raise Unsupported(
                f"stick dim {dim} of {list(size)} normalizes to {term}; alignment "
                "supports a multi-dim stick only when each dim is one term with "
                "den == 1 (partial and mixed-radix multi-dim sticks are not "
                "supported)"
            )


def _collect_splits(
    all_terms: list[list[Term]],
    stick_counts: list[int],
    repeat_info: dict,
    splits: dict,
) -> None:
    """Add the split points (den and mod) of every term in ``all_terms`` to
    ``splits``, leaving out the stick sizes of each tensor's trailing stick run.

    A variable's stick sizes come from its trailing stick-run terms. Their
    den/mod are the stick's own extent, not split points. This covers every
    stick dim of the tensor (a QFP8WT weight has one per dim), not only the
    innermost one.
    """
    for i, terms in enumerate(all_terms):
        own_sizes: dict[sympy.Symbol, set[int]] = {}
        for term in terms[len(terms) - stick_counts[i] :]:
            if term.var is not None:
                own_sizes.setdefault(term.var, set()).add(int(term.dim_size))
        for term in terms:
            if term.var is None:
                continue
            # Only constant terms have den/mod None, and they have var None.
            assert term.den is not None and term.mod is not None
            own = own_sizes.get(term.var, set())
            if int(term.den) not in own:
                splits.setdefault(term.var, set()).add(term.den)
            if int(term.mod) not in own or term.var in repeat_info.keys():
                splits.setdefault(term.var, set()).add(term.mod)


def _split_coverage_error(
    splits: dict,
    var_ranges: dict,
    indirect_sizes: "dict[sympy.Symbol, int] | None",
) -> "str | None":
    """Why the loops cut from a variable's splits would not reach every value
    of the variable, or ``None`` when they do.

    Each segment of a split chain becomes a loop of ``split[i + 1] // split[i]``
    iterations, so a boundary that does not divide the next one drops the last,
    partial group: ``reshape(2, 320)[:, :256]`` over a 40-wide dim splits ``c1``
    at ``{1, 40, 256}`` into 40 x 6 = 240 iterations and never touches the last
    16 elements (issue #6795).
    """
    for var, split in splits.items():
        if len(split) < 2:
            continue
        if var in var_ranges:
            var_range = var_ranges[var]
        elif indirect_sizes is not None and var in indirect_sizes:
            var_range = indirect_sizes[var]
        else:
            continue
        try:
            points = [int(s) for s in sorted(split)]
            var_range = int(var_range)
        except (TypeError, ValueError):
            continue  # a symbolic or unbounded split cannot be checked
        covered = points[0]
        for low, high in zip(points, points[1:]):
            covered *= high // low
        if covered < min(var_range, points[-1]):
            return (
                f"variable {var} (range {var_range}) splits at {points}, whose "
                f"loops reach only {covered} of its values: a boundary that does "
                "not divide the next one leaves a partial group"
            )
    return None


def _offset_wrap_error(
    terms: list[Term],
    var_ranges: dict,
    repeat_info: dict,
) -> "str | None":
    """Why a non-stick term that wraps and carries an offset cannot be read, or
    ``None`` when no term does.

    A coordinate ``Mod(v, m) + o`` built from a linear index (``v + 64`` read
    over a 40-wide dim gives ``Mod(c1, 40) + 24``) needs the carry of
    ``Mod(v + o, m)``: past ``m - o`` it should wrap into the next dim, but it
    runs into the padding of this one instead (issue #6795).  A repeat variable
    is exempt: there the index itself holds ``Mod(v, m) + o``, which is exact.
    The stick term is left to ``_check_stick_expr_supported``.
    """
    for term in terms[:-1]:
        if (
            term.var is None
            or term.mod is None
            or term.var in repeat_info
            or not isinstance(term.offset, (int, sympy.Integer))
            or term.offset == 0
            or term.var not in var_ranges
        ):
            continue
        try:
            wraps = int(term.mod) < int(var_ranges[term.var])
        except (TypeError, ValueError):
            continue  # symbolic modulus or range
        if wraps:
            return (
                f"coordinate of {term.var} wraps at {term.mod} below its range "
                f"{var_ranges[term.var]} and has offset {term.offset}; the carry "
                "into the next dim cannot be expressed"
            )
    return None


def _alignment_error(
    all_terms: list[list[Term]],
    splits: dict,
    var_ranges: dict,
    repeat_info: dict,
    indirect_sizes: "dict[sympy.Symbol, int] | None",
) -> "str | None":
    """Why these terms cannot be aligned without reading the wrong elements
    (issue #6795), or ``None`` when they can."""
    for terms in all_terms:
        error = _offset_wrap_error(terms, var_ranges, repeat_info)
        if error is not None:
            return error
    return _split_coverage_error(splits, var_ranges, indirect_sizes)


def align_tensors_pure(
    inputs: AlignmentInputs,
) -> tuple[
    dict[sympy.Symbol, tuple[sympy.Expr, int]],
    list[dict[str, list]],
    dict[sympy.Symbol, tuple[tuple[sympy.Symbol, int], ...]],
]:
    """
    Transform tensor coordinates using only the supplied immutable snapshot.
    """

    # Concretize range values for the algorithm: align_tensors performs
    # sorting, math.gcd, and integer division that require concrete ints.
    # Coordinate *expressions* remain symbolic (they reference loop variable
    # Symbols, not range values).

    iteration_space = inputs.iteration_space
    tensors = inputs.tensors
    indirect_sizes = inputs.indirect_sizes
    repeat_info = inputs.repeat_info
    var_ranges = dict(inputs.concrete_ranges)

    # work division for each variable
    op_it_space_splits = {var: val[1] for var, val in iteration_space.items()}

    new_vars: list[sympy.Symbol] = []
    _synthetic_var_idx: int = 0

    # return a synthetic variable, creating a new variable unless _synthetic_var_idx has been reset
    # there is no need for distinct synthetic variables for dimensions of size 1 across tensors
    def synthetic_var():
        nonlocal _synthetic_var_idx
        if _synthetic_var_idx < len(new_vars):
            var = new_vars[_synthetic_var_idx]
        else:
            var = sympy.symbols(f"z{len(new_vars)}")
            new_vars.append(var)
        _synthetic_var_idx += 1
        return var

    all_terms = []  # terms for each tensor
    stick_dim = []  # stick var for each tensor
    stick_size = []  # stick size for each tensor
    stick_counts = []  # number of trailing device dims in each tensor's stick run

    for tensor in tensors:
        _synthetic_var_idx = 0  # reuse synthetic_var across tensors
        # A degenerate all-size-1 tensor has no stick dim; its last dim stands in.
        run = stick_dims_from_size(tensor["size"], tensor["elems_per_stick"]) or [
            len(tensor["size"]) - 1
        ]
        _check_multi_dim_stick_run(tensor["size"], run)
        terms = normalize_coordinates(
            var_ranges,
            tensor["size"],
            tensor["coordinates"],
            synthetic_var,
            indirect_sizes,
            _concrete_alignment_value,
            stick_dims=run,
        )
        _check_multi_dim_stick_terms(tensor["size"], run, terms)
        stick_dim.append(terms[-1].var)
        stick_size.append(terms[-1].dim_size)
        stick_counts.append(len(run))
        all_terms.append(terms)

    _synthetic_var_idx = len(new_vars)  # do not reuse synthetic vars after this point

    # for each variable collect bounds (den and mod) for all terms involving variable
    # exclude the sick_size resulting from tiling the stick dimension
    # Collect all variables that appear in terms (loop vars + indirect symbols).
    # dict.fromkeys preserves insertion order; set() does not. This matters for two
    # reasons: (1) frontend determinism; (2) backend workaround — the backend is
    # sensitive to iteration_space dim label order even though semantically it
    # should not be. The restored size-1 loops (the synthetic vars) come after the
    # original loops. For a matmul, simplify_op_spec moves them in front of K.
    all_vars = dict.fromkeys(var_ranges.keys())
    for terms in all_terms:
        for term in terms:
            if term.var is not None:
                all_vars[term.var] = None

    splits: dict[sympy.Symbol, sympy.Expr] = {var: set() for var in all_vars}
    _collect_splits(all_terms, stick_counts, repeat_info, splits)

    # per tensor, per variable: the stick sizes of its trailing stick run
    stick_extents: list[dict[sympy.Symbol, set[int]]] = []
    for i, terms in enumerate(all_terms):
        extents: dict[sympy.Symbol, set[int]] = {}
        for term in terms[len(terms) - stick_counts[i] :]:
            if term.var is not None:
                extents.setdefault(term.var, set()).add(int(term.dim_size))
        stick_extents.append(extents)

    # Insert restored size-1 dimensions with offset/gap to the other tensors
    for var in new_vars:
        assert var_ranges[var] == 1
        for terms in all_terms:
            if not any(term.var == var for term in terms):
                new_term = Term(sympy.S.One, sympy.S.One, var, sympy.S.One, sympy.S.One)
                terms.insert(0, new_term)

    # sort splits
    splits = {var: sorted(val) for var, val in splits.items()}

    # When a tensor has the canonical pair of an outer-stick coordinate and an
    # innermost stick coordinate for the same variable, every interior boundary
    # must fall between physical sticks.  A boundary inside a stick cannot be
    # represented as a device dimension: the outer-stick adjustment below would
    # truncate it to zero (for example 16 // 32), or to an incorrect nonzero
    # extent (for example 48 // 32).  Do not apply this restriction merely
    # because the innermost coordinate uses the variable: arbitrary coordinate
    # expressions in preceding dimensions can legally split it at other points.
    # The final boundary is the logical range endpoint, so a partial last stick
    # (for example 7 int32 elements in a 32-element stick) remains valid.
    for tensor_index, (terms, var, physical_stick_size) in enumerate(
        zip(all_terms, stick_dim, stick_size)
    ):
        if var is None:
            # A constant/broadcast innermost coordinate has no stick loop to split.
            continue
        has_outer_stick_coordinate = any(
            term.var == var and term.den == physical_stick_size for term in terms[:-1]
        )
        if not has_outer_stick_coordinate:
            continue
        for boundary_expr in splits[var][1:-1]:
            boundary = _concrete_alignment_value(boundary_expr)
            if boundary % int(physical_stick_size) != 0:
                raise UnalignedStickSplit(
                    tensor_index,
                    var,
                    int(boundary),
                    int(physical_stick_size),
                )

    # After the stick-split check, so a caller that recovers from
    # UnalignedStickSplit (_materialize_unaligned_scatter_source) still sees it.
    error = _alignment_error(all_terms, splits, var_ranges, repeat_info, indirect_sizes)
    if error is not None:
        raise Unsupported(error)

    # create new vars, var ranges, and work division for each variable
    # with one var per segment (split[i], split[i+1])
    new_var_ranges = {}
    new_op_it_space_splits = {}
    remap = {}  # map old var to new vars in splits order
    work_division_remap = {}
    for var, split in splits.items():
        div = op_it_space_splits[var] if var in op_it_space_splits else 1
        if len(split) > 1:
            new_var_ranges[var] = split[1] // split[0]
            remap[var] = [var]  # reuse variable name for 1st segment
            for i in range(1, len(split) - 1):
                new_var = synthetic_var()  # create new variable
                new_var_ranges[new_var] = split[i + 1] // split[i]
                remap[var].append(new_var)

            bases = {}
            # distribute work division for old var to new vars
            for v in reversed(remap[var]):
                # Re-intersect the committed split against the basis work
                # division used for this var.
                if v == var and v in inputs.entry_vars:
                    # An indirect index's entry dim divides by entries: a core
                    # may own fewer than one stick of them.
                    basis = new_var_ranges[v]
                elif v == var and v in stick_dim:
                    # Stick var: stick count. The element range would drop a
                    # legal split when the size is not a multiple of it
                    # (e.g. gcd(2, 67) == 1).
                    eps = int(stick_size[stick_dim.index(v)])
                    basis = (int(new_var_ranges[v]) + eps - 1) // eps  # stick count
                else:
                    # Non-stick var (or synthetic sub-dim): element range.
                    basis = new_var_ranges[v]
                bases[v] = int(basis)
                new_op_it_space_splits[v] = math.gcd(div, basis)
                div //= new_op_it_space_splits[v]
            work_division_remap[var] = tuple((v, bases[v]) for v in remap[var])
        else:
            # no splits keep existing var, range, and work division
            # may happen with a single stick since the stick size is omitted
            # Symbolic ranges are restored after this loop (see restored_ranges).
            # var can be a loop var or an indirect symbol (e.g. a scatter's tmp0,
            # which is only in indirect_sizes), so do not index var_ranges first.
            if var in var_ranges:
                new_var_ranges[var] = var_ranges[var]
            elif indirect_sizes is not None and var in indirect_sizes:
                new_var_ranges[var] = indirect_sizes[var]
            else:
                raise Unsupported(
                    f"Variable {var} has no range in var_ranges or indirect_sizes"
                )
            new_op_it_space_splits[var] = (
                op_it_space_splits[var] if var in op_it_space_splits else 1
            )
            work_division_remap[var] = ((var, 1),)
    # create new tensors with new sizes and coordinate expressions matching new vars
    new_tensors = []
    for j, terms in enumerate(all_terms):
        size: list[sympy.Expr] = []
        coordinates = []
        # (number of device dims outside the term, true, covered) for each term
        # whose split does not cover its dim (Term.pitch).
        pitches: list[tuple[int, int, int]] = []
        # Device dims read from a start a split handed to them (Term.split_start).
        split_starts: list[int] = []
        n_stick = stick_counts[j]
        for term in terms[:-n_stick]:
            if term.pitch is not None:
                pitches.append((len(size), *term.pitch))
            if term.split_start:
                split_starts.append(len(size))
            # Term.pitch is not part of the coordinate.
            num, den, var, mod, dim_size, offset = astuple(term)[:6]
            # for each term except last one (stick dim)
            if var is None:
                # offset holds either 0 (broadcast/scalar dim) or an IndirectAccess
                # (indirect load access) that must pass through unchanged.
                size.append(dim_size)
                coordinates.append(offset)
                continue
            # A stick term of this tensor's run is not a split point (see the split
            # table): its den/mod are the stick's extent, so it has no segment.
            stick_term = den not in splits[var] and den in stick_extents[j].get(
                var, set()
            )
            # decompose dimension according to splits and tiling of stick dim
            low = 0 if stick_term else splits[var].index(den)
            if mod in splits[var]:
                high = splits[var].index(mod)
            else:
                # A mod that is not a split point cannot be decomposed, and dropping
                # it would lose the mod. This includes (x % 64) // 64 on a stick.
                raise Unsupported(
                    f"coordinate for {var} has mod {mod} that is not a split point "
                    f"{sorted(splits[var])}"
                )
            if low == high:
                size.append(dim_size)
                coordinates.append(var + offset)
            elif splits[var][low] == den:
                # ``offset`` counts steps of this term's dim, each ``den``
                # elements of ``var``; the segments below divide elements.
                # Without this, floor(c1/40) + 1 lost its row: 1 // 40 == 0
                # (issue #6795).  The outer stick dim (low forced to 0) keeps
                # its offset in sticks for the adjustment after the loop.
                offset *= den
            for i in reversed(range(low, high)):
                if i == splits[var].index(mod) - 1:
                    # upper bound of iteration range is dim_size * den
                    size.append(dim_size * den // splits[var][i])
                else:
                    # upper bound of iteration range is split
                    size.append(splits[var][i + 1] // splits[var][i])
                coordinates.append(remap[var][i] + offset // splits[var][i])
                offset %= splits[var][i]
            if stick_term:
                # outer stick dim: the tile's extent is its own stick count
                size[-1] //= den
                (offset, rest) = coordinates[-1].as_coeff_Add()
                coordinates[-1] = rest // den + offset
            # normalize_coordinates realizes any stride (num > 1) on a
            # non-stick dim as an explicit gap term, so nothing is left here.
            assert num == 1, f"unexpected stride {num} on non-stick term for {var}"
        # add the stick run, outermost first; a standard stick is one term. A
        # multi-dim run was checked to have den == 1 per term, so ``var % dim_size``
        # is the whole coordinate.
        for num, den, var, mod, dim_size, offset in [
            astuple(term)[:6] for term in terms[-n_stick:]
        ]:
            size.append(dim_size)
            coordinates.append(
                (var % dim_size if var is not None else sympy.S.Zero) + offset
            )
        new_tensor: dict = {"size": size, "coordinates": coordinates}
        if pitches:
            new_tensor["pitches"] = pitches
        if split_starts:
            new_tensor["split_starts"] = split_starts
        new_tensors.append(new_tensor)

    # decide the desired rank for all tensors
    rank = 0
    for i, t in enumerate(new_tensors):
        not_found = 1
        n_stick = stick_counts[i]
        if stick_dim[i] is None:
            for c, s in zip(t["coordinates"][:-n_stick], t["size"][:-n_stick]):
                if c == 0 and s == 1:
                    not_found = 0
                    break
            # if no candidate outer stick dim, add 1 to desired rank
            rank = max(rank, len(t["size"]) + not_found)
        else:
            for c, s in zip(t["coordinates"][:-n_stick], t["size"][:-n_stick]):
                if stick_dim[i] in c.free_symbols or (s == 1 and c == 0):
                    not_found = 0
                    break
            # if no candidate outer stick dim, add 1 to desired rank
            rank = max(rank, len(t["size"]) + not_found)

    # extend each tensor to the common rank with outer dims of size 1
    for t in new_tensors:
        gap = rank - len(t["size"])
        t["size"] = [sympy.S.One] * gap + t["size"]
        t["coordinates"] = [sympy.S.Zero] * gap + t["coordinates"]
        # Every device dim outside a split that does not cover its dim gets its
        # stride scaled by true / covered (issue #6738); see Term.pitch.
        pitches = t.pop("pitches", None)
        if pitches:
            pitch_scale: dict[int, tuple[int, int]] = {}
            for n_outer, true_extent, covered in pitches:
                for axis in range(gap + n_outer):
                    num, den = pitch_scale.get(axis, (1, 1))
                    num, den = num * true_extent, den * covered
                    # Lowest terms: the scale is part of the kernel identity.
                    g = math.gcd(num, den)
                    pitch_scale[axis] = (num // g, den // g)
            t["pitch_scale"] = pitch_scale
        split_starts = t.pop("split_starts", None)
        if split_starts:
            t["split_start_axes"] = frozenset(gap + axis for axis in split_starts)

    # ensure stick dim var occurs twice if it occurs once using a dim of size 1
    for t in new_tensors:
        free_vars = t["coordinates"][-1].free_symbols
        if len(free_vars) == 1:
            stick_dim_var = next(iter(free_vars))
            found = False
            for i in range(len(t["coordinates"]) - 1):
                free_vars = t["coordinates"][i].free_symbols
                if stick_dim_var in free_vars:
                    found = True
                    continue
            if not found:
                for i in range(len(t["coordinates"]) - 1):
                    if t["size"][i] == 1 and t["coordinates"][i] == 0:
                        t["coordinates"][i] = stick_dim_var // t["size"][-1]
                        t["coordinates"][-1] = stick_dim_var % t["size"][-1]
                        break
    # Restore original symbolic expressions wherever the algorithm left the
    # concretized value unchanged (i.e. no splits were applied to that dim).
    # Only restore when the symbol carries a finite bound (e.g. the user
    # passed mark_dynamic(max=...)) -- downstream passes need a bound to size
    # buffers/loops. Auto-dynamic symbols (Dynamo promoting an int on retrace,
    # with no finite max) have no such bound, so fall back to the concretized
    # size-hint instead of propagating an unbounded symbol.
    for var, restored_expr in inputs.restored_ranges.items():
        if var not in new_var_ranges or new_var_ranges[var] != var_ranges[var]:
            continue
        new_var_ranges[var] = restored_expr

    # Iteration space should only contain loop variables, not indirect symbols.
    # Filter out any indirect symbols that were added during normalization.
    indirect_syms = set(indirect_sizes.keys()) if indirect_sizes else set()
    new_iteration_space = {
        k: (v, new_op_it_space_splits[k])
        for k, v in new_var_ranges.items()
        if k not in indirect_syms
    }

    return new_iteration_space, new_tensors, work_division_remap


def align_tensors(
    iteration_space: Dict[sympy.Symbol, Tuple[sympy.Expr, int]],
    tensors: list[Dict[str, Any]],
    indirect_sizes: "dict[sympy.Symbol, int] | None" = None,
    repeat_info: "dict[sympy.Symbol, dict] | None" = None,
    entry_vars: "frozenset[sympy.Symbol] | None" = None,
) -> tuple[
    dict[sympy.Symbol, tuple[sympy.Expr, int]],
    list[dict[str, list]],
    dict[sympy.Symbol, tuple[tuple[sympy.Symbol, int], ...]],
]:
    """Build explicit alignment inputs, then run the pure implementation."""

    return align_tensors_pure(
        build_alignment_inputs(
            iteration_space, tensors, indirect_sizes, repeat_info, entry_vars
        )
    )


def tiling_expr_to_device_expr(
    device_size: Sequence[sympy.Expr],
    stride_map: Sequence[sympy.Expr],
    index: sympy.Expr,
) -> sympy.Expr:
    """
    Convert a tile offset expression (index) to a device layout (device_size and
    stride_map)
    """

    assert all(isinstance(s, (int, sympy.Integer)) for s in device_size), (
        f"tiling_expr_to_device_expr requires a concrete device_size, got {device_size}"
    )
    assert all(isinstance(s, (int, sympy.Integer)) for s in stride_map), (
        f"tiling_expr_to_device_expr requires a concrete stride_map, got {stride_map}"
    )

    out = sympy.S.Zero
    n = len(stride_map)
    free_vars = index.free_symbols
    terms = index.args if isinstance(index, sympy.Add) else (index,)
    for var in free_vars:
        # step must be var's own coefficient, not index's value at var=1 --
        # those only coincide when index has zero constant term. `index` can
        # legitimately carry one here: _index_tile_advance builds it from
        # dep.index, which bakes in literal offsets from Python-level slicing
        # (e.g. key[..., start:end, :] for KV-block >= 1 contributes a
        # constant +start*row_stride term alongside the tiled-dim symbol).
        # Evaluating at var=1 folded that unrelated constant straight into
        # the per-level advance coefficient (issue: S=128 flash-attention,
        # second head-tile group's second KV block reading the wrong head).
        # Isolate var's own additive term first (mirrors coeff_through_floor
        # in pass_utils.py -- not reused directly to avoid a views<->pass_utils
        # import cycle), then take its coefficient, looking through one
        # floor() layer since a term can be floor(k*var/d).
        own_term = next((t for t in terms if var in t.free_symbols), sympy.S.Zero)
        if isinstance(own_term, sympy.floor):
            step = own_term.args[0].coeff(var)
        else:
            step = own_term.coeff(var)
        j = tile_step_device_dim(device_size, stride_map, step)
        out += var * math.prod(device_size[j + 1 : n]) * step // stride_map[j]
    return out


def tile_step_device_dim(
    device_size: Sequence[sympy.Expr],
    stride_map: Sequence[sympy.Expr],
    step: sympy.Expr,
) -> int:
    """The device dim one tile step of ``step`` host elements advances.

    The dim with the largest stride not above ``step``, among dims of more than
    one element; ``-1`` (the stick) when none qualifies. The whole step lands on
    this one dim, so a loop whose trips together advance past its extent
    (``step * trips > stride_map[j] * device_size[j]``) would need to carry into
    an outer device dim, which one per-trip coefficient cannot express.
    """
    j = -1
    for i in range(len(stride_map)):
        if (
            device_size[i] > 1
            and stride_map[i] > (stride_map[j] if j != -1 else 0)
            and stride_map[i] <= step
        ):
            j = i
    return j


def tile_advance_refusal(
    device_size: Sequence[Any],
    stride_map: Sequence[Any],
    step: sympy.Expr,
    trips: Any,
    name: str,
) -> str | None:
    """Why a loop's per-trip advance of ``name`` cannot be addressed, or ``None``.

    ``tiling_expr_to_device_expr`` puts a level's whole per-trip step of ``step``
    host elements on one device dim (:func:`tile_step_device_dim`), as one
    coefficient per level, over ``trips`` trips. Two cases cannot be expressed that
    way, and the trips would read the wrong elements:

    - the step lands on the stick, the last device dim: a later trip would start
      inside a stick, which is not addressable (a tile of the stick dim smaller
      than a stick);
    - ``step * trips`` exceeds the dim's extent: a later trip would have to carry
      into an outer device dim, as for a dim that a reshape merged from several
      dims whose blocks the device lays out apart (the batch of
      ``x.reshape(-1, K)`` for a ``[N, H, W, K]`` ``x``).

    Codegen refuses these (``spyre_kernel._check_tile_advance_is_expressible``)
    and read-copy elision declines a direct read that has one, from this one
    predicate. ``None`` also when nothing here can decide: a trip count that is not
    a known integer above 1, a step that is not a positive integer, or a dim
    whose size or stride is symbolic.
    """
    if not (isinstance(trips, int) and trips > 1 and step.is_Integer and step > 0):
        return None
    dim = tile_step_device_dim(device_size, stride_map, step)
    if dim < 0 or not (
        sympy.sympify(stride_map[dim]).is_Integer
        and sympy.sympify(device_size[dim]).is_Integer
    ):
        return None
    extent = f"device dim {dim} ({int(device_size[dim])} x {int(stride_map[dim])})"
    if dim == len(device_size) - 1:
        # TODO(#7275): lay the tiled dim out of the stick, or tile whole sticks.
        return (
            f"tile loop over {name}: a step of {int(step)} elements lands inside "
            f"the stick, {extent}; a tile of the stick dim needs whole sticks"
        )
    if int(step) * trips > int(stride_map[dim]) * int(device_size[dim]):
        # TODO(#7275): carry the advance into the outer device dim with a second
        # loop level (an outer level over the block, an inner one over its tiles).
        return (
            f"tile loop over {name}: {trips} trips of {int(step)} elements overrun "
            f"{extent}; a tiled dim merged from several device dims needs a tile "
            "that covers whole blocks of its outer dim"
        )
    return None
