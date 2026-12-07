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

"""The protocols a solver family implements, the settings and solution it shares, and
the lookup that makes a family for a card."""

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

import sympy
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor import config
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.logging_utils import get_inductor_logger, warn_once
from torch_spyre._inductor.scratchpad.lx_relayout import ChosenRelayout
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivision
from torch_spyre._inductor.scratchpad.sog.flags import Optimization, Restriction, Rule
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.hardware import Hardware
from torch_spyre._inductor.scratchpad.sog.steps import Step
from torch_spyre._inductor.scratchpad.sog.tiling import TileSpec

logger = get_inductor_logger("scratchpad.family")

# What a rule is called in a provenance entry when no rule can be named for it.
UNATTRIBUTED = "unattributed"


@dataclass(frozen=True)
class Provenance:
    """Which rule or pinned field the model's constraints ``first`` to
    ``first + count - 1`` came from, and the node or edge they are about."""

    subject: str
    rule: str
    first: int
    count: int


@dataclass(frozen=True)
class Pruned:
    """A table a rule cut down: ``kept`` of its ``of`` entries were left."""

    subject: str
    rule: str
    table: str
    kept: int
    of: int


@dataclass(frozen=True)
class PlacementBox:
    """One thing to place in LX: a node, a step or a buffer the solve adds, over the
    program steps it is live."""

    name: str
    start: int
    end: int
    footprint: int
    entry: Any = None  # the graph's OpNode or Step; None for a box the solve adds


class Encoding(Protocol):
    """What every model records and ``optimize`` and ``check_decisions`` read."""

    provenance: list[Provenance]
    pruned: list[Pruned]
    symbols: dict[str, Any]
    boxes: list[PlacementBox]
    capacity: int


@dataclass(frozen=True)
class SolveSettings:
    """How hard a family tries: the time it may take, the workers it may use, and
    whether the run must repeat."""

    time_limit_seconds: float | None = None
    workers: int = 1
    deterministic: bool = False

    @classmethod
    def from_config(cls) -> "SolveSettings":
        import torch

        return cls(
            time_limit_seconds=config.cpsat_time_limit_seconds,
            workers=config.get_cpu_count(),
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )

    @property
    def search_workers(self) -> int:
        return 1 if self.deterministic else self.workers


@dataclass(kw_only=True)
class NodeDecision:
    """What the solve decided for one box. Offsets and footprints are in bytes."""

    name: str
    address: int | None = None  # None: not resident
    footprint: int | None = None  # per-core bytes placed
    division: int | None = None  # index into the node's menu
    appended_division: "CoreDivision | None" = None  # a division the menu lacks
    splits: dict[sympy.Symbol, int] | None = None
    tiling: TileSpec | None = None
    view: PerCoreView | None = None
    start_time: int = 0
    end_time: int = 0
    in_place_parents: tuple[str, ...] = ()
    is_output: bool = False
    spill_reason: str | None = None
    relayouts: dict[str, ChosenRelayout] = field(default_factory=dict)
    synthetic: bool = False  # a relayout copy: not an entry of the graph


@dataclass(kw_only=True)
class Solution:
    """What ``Family.solve`` returns: how the solve ended and the decisions."""

    status: str
    objective: float | None = None
    decisions: dict[str, NodeDecision] = field(default_factory=dict)
    merged: tuple[tuple[str, str], ...] = ()  # (parent, child) pairs placed in place
    stats: dict[str, Any] = field(default_factory=dict)
    message: str = ""

    @property
    def has_plan(self) -> bool:
        return self.status in ("OPTIMAL", "FEASIBLE")


class Family(Protocol):
    """One solver family for one card: it encodes the graph, solves the model and
    reads the plan back onto the graph."""

    ENCODES: ClassVar[Restriction]
    RULES: ClassVar[Rule]
    STEPS: ClassVar[frozenset[type[Step]]]
    OPTIMIZATIONS: ClassVar[Optimization]
    hardware: Hardware

    @classmethod
    def decides_lx_relayouts(cls) -> bool:
        """Places the copy of an LX relayout and writes the relayouts it fires onto
        the consumers it serves; the builder enumerates candidates only for it."""
        ...

    @classmethod
    def generates_divisions(cls) -> bool:
        """Generates each op's candidate divisions from its split space rather than
        choosing among the menu."""
        ...

    @classmethod
    def chooses_tilings(cls) -> bool:
        """Chooses each op's coarse tiling together with its division."""
        ...

    @classmethod
    def tilings_from_menu(cls) -> bool:
        """Takes each op's tilings off the menu rather than generating its own."""
        ...

    @classmethod
    def linear_cost_only(cls) -> bool:
        """Minimizes only a cost expression that lowers to linear terms, so the
        objective must avoid the cost model's fractional powers."""
        ...

    def encode(
        self,
        graph: SpyreOptimizationGraph,
        inputs: Sequence[Any],
        cost_expr: sympy.Expr | None,
    ) -> Encoding: ...

    def solve(self, encoding: Any, settings: SolveSettings) -> Solution: ...

    def read_back(
        self,
        solution: Solution,
        graph: SpyreOptimizationGraph,
        lowering: GraphLowering,
    ) -> None: ...


FAMILIES: dict[str, Callable[[Hardware], Family]] = {}


def register_family(solver: str, family: Callable[[Hardware], Family]) -> None:
    """Make ``family`` the one ``family_for`` gives for ``config.layout_solver``
    value ``solver``."""
    FAMILIES[solver] = family


def family_for(solver: str, hardware: Hardware) -> Family:
    """The family for a ``config.layout_solver`` value, made for ``hardware``.

    ``"cpsat"`` without ortools gives the ``"simulated_annealing"`` family.
    """
    ortools_family = importlib.import_module(
        "torch_spyre._inductor.scratchpad.sog.ortools_family"
    )
    importlib.import_module("torch_spyre._inductor.scratchpad.sa_cooptimizer")
    if solver not in FAMILIES:
        raise ValueError(
            f"Invalid layout_solver config option '{solver}': expected "
            + " or ".join(repr(name) for name in sorted(FAMILIES))
            + "."
        )
    if solver == "cpsat" and ortools_family.cp_model is None:
        # Once per process: this runs for every compile.
        warn_once(
            logger,
            "cpsat_unavailable",
            "cpsat layout solver unavailable (%s); falling back to the "
            "simulated_annealing family.",
            ortools_family._CP_MODEL_IMPORT_ERROR or "ortools is not installed",
        )
        solver = "simulated_annealing"
    return FAMILIES[solver](hardware)
