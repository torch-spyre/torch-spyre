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
"""The cost function of the ``SPYRE_V1`` hardware."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import sympy

from torch_spyre._inductor import config
from torch_spyre._inductor.optimizer.cost_inputs import CostInputs
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.symbols import Sym

if TYPE_CHECKING:
    from torch_spyre._inductor.cost_model import CostParams
    from torch_spyre._inductor.scratchpad.plan_solver import (
        LifetimeBoundBuffer,
        RelayoutCopyBuffer,
    )


def relayout_charge(copy: "RelayoutCopyBuffer") -> sympy.Expr:
    """The fitted shuffle price of a relayout copy, charged once, only while the
    copy is resident, indexed by its source's chosen division.

    One term per relayout copy (a source and one destination view, however many
    consumers share it): the fitted shuffle cost of the source's chosen division,
    charged while the copy is resident. The table holds nanoseconds rounded to the
    objective's integer unit, 0 where a division is unpriced. It is one
    :class:`RelayoutCharge` node per copy rather than a sum of deltas, over symbols
    every engine binds (is_lx, division), so the objective stays self-describing
    and the rewrite passes never expand it.
    """
    # The graph layer imports no solver, and the hardware imports this module.
    from torch_spyre._inductor.scratchpad.plan_solver import RelayoutCharge

    prices = copy.cost_by_source_division
    table = [
        sympy.Integer(round(prices.get(i, 0.0)))
        for i in range(max(prices, default=-1) + 1)
    ]
    return RelayoutCharge(
        Sym.is_lx(copy.name), Sym.division(copy.relayout_parent), *table
    )


def idle_core_tiebreak(
    buffers: Sequence["LifetimeBoundBuffer"], params: "CostParams"
) -> sympy.Expr:
    """``params.idle_core_tiebreak_ns`` for every core each of ``buffers``' ops
    leaves idle, over the same split symbols the cost model prices.

    The cost model has no core-count term for most ops, so plans that differ only in
    an op's cores tie and the solver could return any of them. This term is too
    small to outweigh a difference the model does price, so it only orders those
    ties, toward more cores. An op whose division is already decided contributes a
    constant, and a buffer with no division to choose contributes nothing."""
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionBuffer

    per_core = params.idle_core_tiebreak_ns
    if per_core <= 0:
        return sympy.Integer(0)
    return sympy.sympify(
        sum(
            per_core * (config.sencores - buf.sym_cores)
            for buf in buffers
            if isinstance(buf, CoreDivisionBuffer)
        )
    )


def extra_tile_tiebreak(
    buffers: Sequence["LifetimeBoundBuffer"], params: "CostParams"
) -> sympy.Expr:
    """``params.extra_tile_tiebreak_ns`` for every trip past the first of each
    tiled axis of ``buffers``' ops, over the tile-count symbols the cost model
    prices.

    The cost model is flat in the tile count where every input follows the tiled
    dim, so tilings that differ only in their count tie, and the solver could
    return any of them. This term is too small to outweigh a difference the model
    does price, or the idle-core term, so it only orders those ties, toward fewer
    tiles. It is for the span-overflow menus, which never offer untiled: under
    ``auto_coarse_tiling`` it would also favour leaving an op untiled. A buffer
    with no tiling to choose contributes a constant, or nothing."""
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionBuffer

    per_trip = params.extra_tile_tiebreak_ns
    if per_trip <= 0:
        return sympy.Integer(0)
    return sympy.sympify(
        sum(
            per_trip * (count - 1)
            for buf in buffers
            if isinstance(buf, CoreDivisionBuffer)
            for count in buf.sym_tile_counts.values()
        )
    )


def planner_tiling_tiebreak(inputs: CostInputs) -> sympy.Expr:
    """``params.planner_tiling_tiebreak_ns`` for each op on a span-overflow menu
    that takes a tiling other than the first on its menu. It orders the ties the
    extra-tile term leaves, such as the same count on two dims, which the solver
    would otherwise break by whichever search worker finishes first.

    The first on the menu is the planner's tiling, unless ``_tiling_refusal``
    refused it (an axis that lowers to no loop, or no legal core split per tile).
    Then it is the first of the other tilings, and the plan is still
    deterministic."""
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionBuffer

    menus = inputs.span_overflow_menus
    rate = inputs.params.planner_tiling_tiebreak_ns
    return sympy.sympify(
        sum(
            rate
            * (
                1
                - sum(
                    sympy.KroneckerDelta(buf.sym_division, i)
                    for i, division in enumerate(buf.core_divisions)
                    if division.tiling == menus[buf.name][0]
                )
            )
            for buf in inputs.span_overflow_buffers()
            if isinstance(buf, CoreDivisionBuffer) and len(menus[buf.name]) > 1
        )
    )


def core_tiebreak(inputs: CostInputs) -> sympy.Expr:
    """The idle-core tie-break over the priced ops."""
    return idle_core_tiebreak(inputs.priced_buffers(), inputs.params)


def tile_tiebreak(inputs: CostInputs) -> sympy.Expr:
    """The tie-breaks of the span-overflow menus: among plans priced equally, an op
    takes the fewest tiles, then the tiling first on its menu (the planner's, when
    the solve did not refuse it)."""
    return extra_tile_tiebreak(
        inputs.span_overflow_buffers(), inputs.params
    ) + planner_tiling_tiebreak(inputs)


def spyre_v1_cost(graph: SpyreOptimizationGraph, inputs: CostInputs) -> sympy.Expr:
    """The priced objective in nanoseconds: the bundle terms, one relayout charge
    per copy, then the idle-core tie-break, which ranks the plans the terms
    before it price equally by how many cores their ops use, and last the tile
    tie-breaks, which rank the tilings of the span-overflow menus the same way,
    toward the fewest tiles and then the planner's.

    Every hardware's cost function takes the graph. This one reads nothing from it
    yet: what it prices depends on the division menus and on the solver's buffers,
    so it comes in ``inputs`` until the menus are on the graph.
    """
    from torch_spyre._inductor.scratchpad.plan_solver import RelayoutCopyBuffer

    del graph
    cost = sympy.sympify(sum(term for _, term in inputs.bundle_terms))
    for copy in sorted(
        (b for b in inputs.buffers if isinstance(b, RelayoutCopyBuffer)),
        key=lambda b: b.name,
    ):
        cost = cost + relayout_charge(copy)
    return cost + core_tiebreak(inputs) + tile_tiebreak(inputs)
