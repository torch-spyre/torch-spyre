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

"""The objective a joint solve minimizes on the Spyre card
(:func:`spyre_v1_cost`, ``Hardware.cost``): the bundles the builder priced,
a charge per relayout copy, then the tie-breaks. Every term is over the
symbols of :class:`Sym`, which each engine binds."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Union

import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.optimizer.graph import GraphNode, SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.nodes import ComputeNode
from torch_spyre._inductor.optimizer.steps import Relayout, RelayoutCharge, Restickify
from torch_spyre._inductor.optimizer.symbols import Sym

if TYPE_CHECKING:
    from torch_spyre._inductor.cost_model import OpFeatures

# The allocator's: the objective was built there, and its warning keeps the
# logger it was raised under.
logger = get_inductor_logger("scratchpad.allocator")

#: The nodes the builder prices: a kernel's output.
Kernel = Union[ComputeNode, Restickify]


def relayout_charge(copy: Relayout) -> sympy.Expr:
    """The relayout group's objective contribution: the fitted shuffle price of
    the source's chosen division, charged once, only while the copy is
    resident.

    ``RelayoutCharge(is_lx_copy, division_source, price_0, ..., price_n)``, the
    table of prices in nanoseconds (rounded to the objective's integer unit)
    indexed by the source's division, 0 where a division is unpriced. Every
    argument is a symbol an engine already binds (``Sym.is_lx``,
    ``Sym.division``) or a constant, so it lowers wherever the rest of the
    objective does; see :class:`RelayoutCharge` for why it is one node rather
    than a sum of deltas.
    """
    prices = copy.cost_by_source_division
    table = [
        sympy.Integer(round(prices.get(i, 0.0)))
        for i in range(max(prices, default=-1) + 1)
    ]
    return RelayoutCharge(
        Sym.is_lx(copy.name), Sym.division(copy.relayout_parent), *table
    )


def _features(node: Kernel) -> "OpFeatures":
    assert node.features is not None, node.name
    return node.features


def bundle_terms(graph: SpyreOptimizationGraph) -> list[tuple[list[str], sympy.Expr]]:
    """One ``(names, latency)`` per bundle of ``graph``, in schedule order: the
    bundle's nodes and their price over the solver's residency and split
    symbols. Scored one bundle at a time, not as a single whole-graph kernel:
    bundle membership decides input dedup, the arity derate and the underfill
    derate, so a graph that fuses into several kernels is mispriced when scored
    flat. The cost-expression dump (``SPYRE_DUMP_COST_EXPR_FILE``) records
    these terms."""
    from torch_spyre._inductor.cost_model import price_bundles
    from torch_spyre._inductor.optimizer.pricing import COST_PARAMS

    assert graph.bundles is not None
    prices = price_bundles(
        [[_features(node) for node in bundle] for bundle in graph.bundles],
        COST_PARAMS,
    )
    return [
        ([node.name for node in bundle], price)
        for bundle, price in zip(graph.bundles, prices)
    ]


def idle_core_tiebreak(nodes: Sequence[GraphNode]) -> sympy.Expr:
    """``CostParams.idle_core_tiebreak_ns`` for every core each of ``planned``'
    ops leaves idle, over the same split symbols the cost model prices.

    The cost model has no core-count term for most ops, so plans that differ
    only in an op's cores tie and the solver could return any of them. This
    term is too small to outweigh a difference the model does price, so it
    only orders those ties, toward more cores. An op whose division is
    already decided contributes a constant, and a node with no division
    to choose contributes nothing."""
    from torch_spyre._inductor.optimizer.pricing import COST_PARAMS

    per_core = COST_PARAMS.idle_core_tiebreak_ns
    if per_core <= 0:
        return sympy.Integer(0)
    return sympy.sympify(
        sum(
            per_core * (config.sencores - Sym.cores(node))
            for node in nodes
            if node.core_divisions
        )
    )


def extra_tile_tiebreak(nodes: Sequence[GraphNode]) -> sympy.Expr:
    """``CostParams.extra_tile_tiebreak_ns`` for every trip past the first of
    each tiled axis of ``planned``' ops, over the tile-count symbols the cost
    model prices.

    The cost model is flat in the tile count where every input follows the
    tiled dim, so tilings that differ only in their count tie, and the
    solver could return any of them. This term is too small to outweigh a
    difference the model does price, or the idle-core term, so it only orders
    those ties, toward fewer tiles. It is for the span-overflow menus, which
    never offer untiled: under ``auto_coarse_tiling`` it would also favour
    leaving an op untiled. A node with no tiling to choose contributes a
    constant, or nothing."""
    from torch_spyre._inductor.optimizer.pricing import COST_PARAMS

    per_trip = COST_PARAMS.extra_tile_tiebreak_ns
    if per_trip <= 0:
        return sympy.Integer(0)
    return sympy.sympify(
        sum(
            per_trip * (count - 1)
            for node in nodes
            for count in Sym.tile_counts(node).values()
        )
    )


def planner_tiling_tiebreak(nodes: Sequence[Kernel]) -> sympy.Expr:
    """``CostParams.planner_tiling_tiebreak_ns`` for each of ``nodes`` that
    takes a tiling other than the first on its span-overflow menu. It orders
    the ties the extra-tile term leaves, such as the same count on two dims,
    which the solver would otherwise break by whichever search worker finishes
    first.

    The first on the menu is the planner's tiling, unless
    ``_tiling_refusal`` refused it (an axis that lowers to no loop, or no
    legal core split per tile). Then it is the first of the other tilings,
    and the plan is still deterministic."""
    from torch_spyre._inductor.optimizer.pricing import COST_PARAMS

    rate = COST_PARAMS.planner_tiling_tiebreak_ns
    return sympy.sympify(
        sum(
            rate
            * (
                1
                - sum(
                    sympy.KroneckerDelta(Sym.division(node.name), i)
                    for i, division in enumerate(node.core_divisions)
                    if division.tiling == menu[0]
                )
            )
            for node in nodes
            if (menu := node.span_overflow_menu) is not None
            and node.core_divisions
            and len(menu) > 1
        )
    )


def _kernels(graph: SpyreOptimizationGraph) -> list[Kernel]:
    return [
        node for node in graph.planned if isinstance(node, (ComputeNode, Restickify))
    ]


def core_tiebreak(graph: SpyreOptimizationGraph) -> sympy.Expr:
    """The idle-core tie-break over ``graph``'s priced nodes, in its order."""
    return idle_core_tiebreak(
        [node for node in _kernels(graph) if node.features is not None]
    )


def tile_tiebreak(graph: SpyreOptimizationGraph) -> sympy.Expr:
    """The tie-break among the tilings of ``graph``'s span-overflow menus, by
    name: among plans priced equally, an op takes the fewest tiles, then the
    tiling first on its menu (the planner's, when the solve did not refuse
    it)."""
    nodes = sorted(
        (node for node in _kernels(graph) if node.span_overflow_menu is not None),
        key=lambda node: node.name,
    )
    return extra_tile_tiebreak(nodes) + planner_tiling_tiebreak(nodes)


def spyre_v1_cost(graph: SpyreOptimizationGraph) -> sympy.Expr | None:
    """The objective of ``graph`` on the Spyre card, or None where there is
    none to solve by: the builder priced nothing, or pricing failed.

    The bundle terms, in schedule order, then one charge per relayout copy (a
    source and one destination view, however many consumers share it), by
    name, then the idle-core and tiling tie-breaks, which only order plans the
    terms before them price equally.

    A failure costs the objective, not correctness, in both engines: CP-SAT
    falls back to its lexicographic solve and the annealer to its memory-only
    objective. Nothing downstream reports that, so it is logged here with the
    traceback, since the message alone ("cannot determine truth value of
    Relational") names no op, bundle or term, and re-raised unless
    ``_cpsat_warn_on_cost_expr``: without that escape hatch a TypeError from
    ordinary drift, say a signature change or a None in a term, is a silent
    objective loss no test can fail on. TypeError is caught because a cost-model
    branch over an undecided ``is_lx``/``output_split`` raises "cannot determine
    truth value of Relational" (issue #4233).
    """
    error = graph.cost_error
    cost = None
    if error is None and graph.bundles is not None:
        try:
            cost = sympy.sympify(sum(term for _, term in bundle_terms(graph)))
        except (ValueError, RuntimeError, TypeError) as e:
            error = e
    if error is not None:
        logger.warning(
            "cost objective unavailable (%s: %s); the solver falls back to its "
            "own objective",
            type(error).__name__,
            error,
            exc_info=error,
        )
        if not config._cpsat_warn_on_cost_expr:
            raise error
        return None
    if cost is None:
        return None
    # One RelayoutCharge node per copy, over symbols every engine binds (is_lx,
    # division), so the objective stays self-describing and the rewrite passes
    # never expand it.
    for copy in sorted(
        (node for node in graph.planned if isinstance(node, Relayout)),
        key=lambda node: node.name,
    ):
        cost = cost + relayout_charge(copy)
    return cost + core_tiebreak(graph) + tile_tiebreak(graph)
