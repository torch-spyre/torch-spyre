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

"""The solver's core-division lists, read from the division menus on the graph."""

from torch_spyre._inductor.scratchpad.plan_solver import CoreDivision
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.nodes import OpNode
from torch_spyre._inductor.scratchpad.sog.solve_facts import (
    DivisionMenu,
    DivisionOption,
)
from torch_spyre._inductor.scratchpad.sog.steps import Restickify


def core_division(option: DivisionOption) -> CoreDivision:
    """The solver's division for a menu option, its splits in the option's order."""
    return CoreDivision(
        splits=dict(option.splits),
        reduction_syms=option.reduction_symbols,
        tiling=option.tiling,
        tile_splits=option.tile_splits,
    )


def menus_by_name(graph: SpyreOptimizationGraph) -> dict[str, DivisionMenu]:
    """Each op's division menu by name, in program order; ops without one are
    absent."""
    menus: dict[str, DivisionMenu] = {}
    for entry in graph.order:
        if (
            isinstance(entry, (OpNode, Restickify))
            and entry.name is not None
            and entry.division_menu is not None
        ):
            menus[entry.name] = entry.division_menu
    return menus


def division_lists(
    graph: SpyreOptimizationGraph,
) -> tuple[dict[str, list[CoreDivision]], set[str]]:
    """The divisions the solve chooses from for each op, in the menu's order, and
    the ops whose menu is the whole legal space."""
    menus = menus_by_name(graph)
    divisions = {
        name: [core_division(option) for option in menu.candidates]
        for name, menu in menus.items()
    }
    return divisions, {name for name, menu in menus.items() if menu.is_complete}


def menu_indices(graph: SpyreOptimizationGraph) -> dict[str, list[int]]:
    """For each op, the entry of its full menu that each division the solve chooses
    from came from, in the order the solve is handed them."""
    return {
        name: list(range(len(menu.candidates)))
        for name, menu in menus_by_name(graph).items()
    }


def pending_pin_menus(graph: SpyreOptimizationGraph) -> dict[str, DivisionMenu]:
    """The menus of the ops the solve may still pin, in program order."""
    return {
        name: menu
        for name, menu in menus_by_name(graph).items()
        if menu.pin_index is not None
    }
