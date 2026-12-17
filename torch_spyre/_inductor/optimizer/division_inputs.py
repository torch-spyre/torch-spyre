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

from collections.abc import Mapping
from typing import NamedTuple

from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.nodes import OpNode
from torch_spyre._inductor.optimizer.solve_facts import DivisionMenu, DivisionOption
from torch_spyre._inductor.optimizer.steps import Restickify
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionAndTiling


class DivisionMap(NamedTuple):
    """Every op's core-division candidates, and which of those lists are the
    whole legal space.

    A generated division has to be one the enumeration would have carried, so a
    solver may only generate for an op in ``enumerated``. An op pinned to its
    committed division (an offset-mutation component) or one whose candidates
    came from the pruning heuristic is deliberately narrower than its legal
    space, and is absent. ``menu_indices`` gives the entry of each op's full menu
    that each of its divisions came from, ``None`` where the lists are the menus.
    """

    divisions: dict[str, list[CoreDivisionAndTiling]]
    enumerated: set[str]
    menu_indices: dict[str, list[int]] | None = None


def core_division(option: DivisionOption) -> CoreDivisionAndTiling:
    """The solver's division for a menu option, its splits in the option's order."""
    return CoreDivisionAndTiling(
        splits=dict(option.splits),
        reduction_syms=option.reduction_symbols,
        tiling=option.tiling,
        tile_splits=option.tile_splits,
    )


def menus_by_name(graph: SpyreOptimizationGraph) -> dict[str, DivisionMenu]:
    """Each op's division menu by name, in program order; an op without one is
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


def division_map(menus: Mapping[str, DivisionMenu]) -> DivisionMap:
    """The divisions the solve chooses from for each menu, in the menu's order, and
    the ops whose menu is the whole legal space. The lists are the caller's to edit."""
    return DivisionMap(
        {
            name: [core_division(option) for option in menu.candidates]
            for name, menu in menus.items()
        },
        {name for name, menu in menus.items() if menu.is_complete},
        {name: list(range(len(menu.candidates))) for name, menu in menus.items()},
    )


def pending_pin_menus(graph: SpyreOptimizationGraph) -> dict[str, DivisionMenu]:
    """The menus of the ops the solve may still pin, in program order."""
    return {
        name: menu
        for name, menu in menus_by_name(graph).items()
        if menu.pin_index is not None
    }
