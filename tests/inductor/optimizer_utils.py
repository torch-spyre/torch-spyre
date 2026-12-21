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

"""Run part of the optimizer on a test's graph, with an LX budget and a solver
type the test names instead of the configured ones."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1, Hardware
from torch_spyre._inductor.optimizer.optimizer import (
    BuildOptions,
    Decide,
    Optimizer,
)
from torch_spyre._inductor.optimizer.solver.solver_type import SolverType


def card(size: int) -> Hardware:
    """The Spyre card with ``size`` bytes of LX per core to plan over."""
    return replace(SPYRE_V1, lx_capacity=lambda: size)


def built_options(
    graph: Any, solver: SolverType, size: int, menus: Mapping[str, Any] | None = None
) -> Decide:
    """The state that decides ``graph``'s plan: its boxes built, nothing solved."""
    state = BuildOptions(graph, card(size), solver, menus=menus or {}).run()
    assert isinstance(state, Decide)
    return state


def build_options(
    graph: Any, solver: SolverType, size: int, menus: Mapping[str, Any] | None = None
) -> SpyreOptimizationGraph:
    """What ``solver`` would decide over: ``graph``'s boxes, nothing solved."""
    return built_options(graph, solver, size, menus).graph


def plan(
    graph: Any, solver: SolverType, size: int, menus: Mapping[str, Any] | None = None
) -> None:
    """Plan ``graph`` with ``solver`` and write the plan to it, over the
    decisions already pinned on it. Runs no span-overflow planner: ``menus`` are
    the tilings to pick from."""
    Optimizer.run_from(BuildOptions(graph, card(size), solver, menus=menus or {}))
