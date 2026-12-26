# Copyright 2025-2026 The Torch-Spyre Authors.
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

"""Catch guards that split a declared dynamic range, at the first compile.

A declaration ``x.to("spyre", dynamic={0: {"min", "max", "granularity"}})``
promises one program for every legal size ``min, min + granularity, ..., max``.
A guard that is False for some legal size breaks that promise: those sizes
compile a second program later, silently. This check runs right after each
Spyre compile, tests every guard on a declared size against every legal size,
and reports the ones that reject any.

``TORCH_SPYRE_NARROWING_CHECK`` sets what a report does, the same for every
guard: ``warn`` (default) warns and lets the compile through, ``error`` stops
the compile, ``off`` skips the check. An unknown value falls back to ``warn``
with a logged warning.

``refuse_one_tile_minimum`` runs before the compile and catches one such split
by its cause: a loop over a declared dim other than the outermost one, whose
declared minimum is a single tile. It always raises, whatever the mode.
"""

import os
import warnings

import torch
from torch._guards import TracingContext
from torch.utils._pytree import tree_leaves

from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre.ops.warning_types import DeclaredRangeNarrowedWarning

logger = get_inductor_logger("narrowing_check")

MODE_ENV = "TORCH_SPYRE_NARROWING_CHECK"
_MODES = ("warn", "error", "off")
_DEFAULT_MODE = "warn"

# Unknown mode values already warned about, so each is logged once.
_warned_modes: set[str] = set()


class DeclaredRangeNarrowedError(RuntimeError):
    """A guard rejects sizes in a declared range, in ``error`` mode."""


def _mode():
    """The mode from the environment; an unknown value falls back to warn.

    A bad value must not fail a compile, so it is logged once instead.
    """
    mode = os.environ.get(MODE_ENV, _DEFAULT_MODE).lower()
    if mode in _MODES:
        return mode
    if mode not in _warned_modes:
        _warned_modes.add(mode)
        logger.warning(
            "%s=%r is not one of %s; using %s",
            MODE_ENV,
            mode,
            ", ".join(_MODES),
            _DEFAULT_MODE,
        )
    return _DEFAULT_MODE


def declared_symbols(declared):
    """Map each declared symbol's name to its legal sizes.

    ``declared`` is ``{symbol name: (min, max, granularity)}``, as
    ``_declared_dims_of`` returns it for this compile.
    """
    return {
        name: list(range(lo, hi + 1, granularity))
        for name, (lo, hi, granularity) in declared.items()
    }


def rejected_sizes(expr, sym_legal):
    """Return the legal sizes ``expr`` is False for.

    Returns ``[]`` when every legal size passes, and ``None`` when the guard is
    not on exactly one declared symbol or cannot be evaluated. An unevaluable
    guard is skipped: the check must never be the reason a compile fails.
    """
    if len(expr.free_symbols) != 1:
        return None
    (sym,) = expr.free_symbols
    if str(sym) not in sym_legal:
        return None
    bad = []
    for n in sym_legal[str(sym)]:
        try:
            if not bool(expr.xreplace({sym: n})):
                bad.append(n)
        except Exception:  # noqa: BLE001
            return None
    return bad


def _where(sloc):
    """The user line behind a guard, or PyTorch's location if there is none."""
    return sloc.maybe_user_loc or str(sloc).strip("()")


def check_declared_ranges(declared):
    """Report guards that split a declared range. Call after the compile.

    ``declared`` is what ``_declared_dims_of`` returned for this compile.
    """
    mode = _mode()
    if mode == "off":
        return
    # The guards come from the TracingContext of this compile. It is per thread, so
    # this relies on the backend compile running on Dynamo's thread; if that ever
    # changed, the check would find no guards.
    ctx = TracingContext.try_get()
    shape_env = getattr(getattr(ctx, "fake_mode", None), "shape_env", None)
    if shape_env is None:
        return
    sym_legal = declared_symbols(declared)
    if not sym_legal:
        return

    reports = []
    for guard in shape_env.guards:
        bad = rejected_sizes(guard.expr, sym_legal)
        if bad:
            reports.append(
                f"Warning! guard {guard.expr} causes a recompile for dim values "
                f"{bad} (at: {_where(guard.sloc)})"
            )
    if not reports:
        return
    if mode == "error":
        raise DeclaredRangeNarrowedError("\n".join(reports))
    for report in reports:
        warnings.warn(report, DeclaredRangeNarrowedWarning, stacklevel=2)


def _expr_of(size):
    """The sympy expression behind a SymInt, or None for a plain int."""
    return size.node.expr if isinstance(size, torch.SymInt) else None


def one_tile_minimum_message(count, name, contract):
    """Why a loop of ``count`` trips needs a larger declared minimum, or None.

    ``count`` is the trip count as an expression in the declared symbol ``name``
    alone, and ``contract`` the symbol's ``(min, max, granularity)``. None when
    the loop has two trips or more at the minimum, or when ``count`` cannot be
    evaluated.
    """
    lo, hi, granularity = contract
    (sym,) = count.free_symbols

    def trips(n):
        return int(count.xreplace({sym: n}))

    try:
        trips_at_min = trips(lo)
        if trips_at_min >= 2:
            return None
        two_tiles = next(
            (n for n in range(lo, hi + 1, granularity) if trips(n) >= 2), None
        )
    except (TypeError, ValueError):
        return None
    fix = (
        f"Declare min={two_tiles} or more for this dimension"
        if two_tiles is not None
        else "Declare a min and max of at least two tiles for this dimension"
    )
    return (
        f"a loop over a declared dimension (min={lo}, max={hi}, "
        f"granularity={granularity}) that is not the outermost dimension of the "
        f"tensor, when the declared minimum gives {trips_at_min} tile(s). With "
        "one tile, the strides of the tiled view coincide, so PyTorch guards on "
        "the size and one compiled graph cannot serve the whole range. "
        f"{fix}, and call it with at least two tiles"
    )


def _one_tile_minimum_of(leaf, declared):
    """The message for one scanned tensor, or None if its declaration is fine."""
    count = _expr_of(leaf.shape[0]) if leaf.dim() else None
    if count is None or len(count.free_symbols) != 1:
        return None
    (sym,) = count.free_symbols
    if str(sym) not in declared:
        return None
    # A dim outside the tiled one has the declared size in its stride. A loop
    # over the outermost dim has none, and is fine with one tile.
    for size, stride in zip(leaf.shape[1:], leaf.stride()[1:]):
        if isinstance(size, int) and size == 1:
            continue
        expr = _expr_of(stride)
        if expr is not None and sym in expr.free_symbols:
            return one_tile_minimum_message(count, str(sym), declared[str(sym)])
    return None


def refuse_one_tile_minimum(gm, declared):
    """Refuse a loop over an inner declared dim whose minimum is one tile.

    ``for_each_tile`` over L of ``[B, L, H]`` scans a view of shape
    ``[L // T, T, B, H]``. At exactly one tile (``L == T``) the stride of the
    tile count equals the stride of B. PyTorch's view and contiguity checks
    compare the two, so they add a guard on L that is true at one tile and false
    above it, and the other sizes compile a second graph. With a minimum of two
    tiles the guard is false for every legal size.

    ``gm`` is Dynamo's graph, whose ``scan`` nodes carry the scanned tensors as
    fake tensors, and ``declared`` is what ``_declared_dims_of`` returned for it.

    Raises:
        Unsupported: the declared minimum is below two tiles.
    """
    if not declared:
        return
    for module in gm.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if node.op != "call_function" or node.target is not (
                torch.ops.higher_order.scan
            ):
                continue
            # scan(combine_fn, init, xs, additional_inputs)
            xs = node.args[2] if len(node.args) > 2 else node.kwargs.get("xs", ())
            for arg in tree_leaves(xs):
                leaf = getattr(arg, "meta", {}).get("example_value")
                if not isinstance(leaf, torch.Tensor):
                    continue
                message = _one_tile_minimum_of(leaf, declared)
                if message is not None:
                    raise Unsupported(message)
