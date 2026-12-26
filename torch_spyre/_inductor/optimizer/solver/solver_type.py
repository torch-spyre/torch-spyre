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

"""How a compile's plan is decided (:class:`SolverType`): by a greedy placement
routine or by a solver family, and which decisions that leaves to the solve."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from torch._inductor.graph import GraphLowering

from torch_spyre._inductor import config
from torch_spyre._inductor.logging_utils import get_inductor_logger, warn_once
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.solver.greedy import best_fit, first_fit
from torch_spyre._inductor.optimizer.solver.sa_cooptimizer import SAFamily

if TYPE_CHECKING:
    from torch_spyre._inductor.optimizer.solver.ilp_solver_ortools import OrToolsFamily

logger = get_inductor_logger("scratchpad.allocator")

#: A solver family: the engine that solves what the generated graph leaves open.
#: An instance is single-use, built over the graph it solves.
Family: TypeAlias = "type[OrToolsFamily] | type[SAFamily]"
#: A greedy placement routine (:mod:`torch_spyre._inductor.optimizer.solver.greedy`):
#: it decides every node of the graph of a lowering, whose loops the program
#: describes, leaving nothing to a family.
Placement: TypeAlias = Callable[
    [SpyreOptimizationGraph, GraphLowering, LoopProgram], None
]

#: The greedy placement routines, by ``config.layout_solver`` name.
PLACEMENTS: dict[str, Placement] = {"bestfit": best_fit, "firstfit": first_fit}


@dataclass(frozen=True)
class SolverType:
    """Who decides the plan, and which decisions the graph generation leaves to
    it. Exactly one of ``family`` and ``placement`` is set."""

    #: The family that solves the graph.
    family: Family | None = None
    #: The greedy routine that places every node instead.
    placement: Placement | None = None
    #: Whether work division is left to the solve (``divide_later``) wherever
    #: the solve can enumerate it; otherwise every division is pinned first.
    divides_work: bool = False
    #: Whether LX is saved and restored around opaque device calls
    #: (:class:`~torch_spyre._inductor.scratchpad.lx_context_switching.LxContextSwitchingPass`)
    #: once the plan is applied.
    switches_context: bool = False

    def __post_init__(self) -> None:
        if (self.family is None) == (self.placement is None):
            raise ValueError("a solver type is a family or a placement routine")
        if self.divides_work and self.family is None:
            raise ValueError("a placement routine cannot choose work divisions")

    @property
    def name(self) -> str:
        """The family's class name, or the placement routine's function name."""
        decides = self.family or self.placement
        assert decides is not None
        return decides.__name__

    @property
    def generates_divisions(self) -> bool:
        """Whether the solve generates divisions from each op's split space
        rather than choosing among an enumerated menu, so the graph must carry
        the space (``GraphNode.division_space``). The annealer does.

        A family that indexes the menu ignores the space, and building it costs
        a span probe and a coordinate query per op, so it is built only for one
        that reads it.
        """
        return self.family is not None and self.family.generates_divisions()

    @property
    def tilings_from_menu(self) -> bool:
        """Whether the solve picks each op's coarse tiling off its menu of
        divisions, as CP-SAT does."""
        return self.family is not None and not self.family.generates_divisions()

    @property
    def chooses_tilings(self) -> bool:
        """Whether the solve generates coarse tilings off the split space: the
        annealer, with ``config.auto_coarse_tiling`` on."""
        return config.auto_coarse_tiling and self.generates_divisions

    @property
    def plans_span_overflow(self) -> bool:
        """Whether the solve picks the span-overflow tilings, so that the graph
        generation pins none and the planner runs for the solve instead.

        This is the one switch for who runs the planner. Span-overflow tiling
        must be on, and the solve must take menus of tilings: that is CP-SAT.
        For the annealer and the greedy routines the generation pins the
        planner's tilings. Work division must be left to the solve as well,
        because the solve's tilings are applied after work division.
        """
        return (
            not config.ignore_span_overflow_hints
            and self.divides_work
            and self.tilings_from_menu
        )


def family_for(layout_solver: str) -> Family | None:
    """The family that solves for ``layout_solver`` (a ``config.layout_solver``
    name), or None when a placement routine (:data:`PLACEMENTS`) decides every
    address.

    ``"cpsat"`` is :class:`OrToolsFamily`, or None (first-fit placement) when
    ortools is unavailable; ``"simulated_annealing"`` is :class:`SAFamily`.
    ``ilp_solver_ortools`` imports without ortools and leaves ``cp_model``
    ``None``; it is imported lazily so every non-cpsat path skips it.
    """
    if layout_solver == "simulated_annealing":
        return SAFamily
    if layout_solver != "cpsat":
        if layout_solver in PLACEMENTS:
            return None
        raise ValueError(
            f"Invalid layout_solver config option '{layout_solver}'. "
            "Valid options are: "
            f"{', '.join(['cpsat', *PLACEMENTS, 'simulated_annealing'])}."
        )
    from torch_spyre._inductor.optimizer.solver import ilp_solver_ortools

    if ilp_solver_ortools.cp_model is not None:
        return ilp_solver_ortools.OrToolsFamily
    # Once per process: this runs for every compile.
    warn_once(
        logger,
        "cpsat_unavailable",
        "cpsat layout solver unavailable (%s); falling back to first-fit placement.",
        ilp_solver_ortools._CP_MODEL_IMPORT_ERROR or "ortools is not installed",
    )
    return None


def configured_solver() -> SolverType | None:
    """The solver type config asks for, or None when LX planning is off.

    * Without ``co_optimizing_lx_planning`` every work division is pinned
      before planning: the configured greedy routine places every node, or else
      the family solves over the pinned divisions.
    * With it the family also chooses the work divisions left to it. A greedy
      routine cannot, so asking it to raises ``ValueError``.
    """
    if not config.lx_planning:
        return None
    family = family_for(config.layout_solver)
    # Context switching replaces PR3683's blanket "never keep a buffer in LX
    # across an extern kernel" guard with a real fix (bracket the risky call
    # with a dump and restore per buffer). Both are gated by the same flag --
    # see the comments on residency._extern_kernel_in_live_range's two call
    # sites -- so nothing is switched exactly when that guard is active.
    switches = config.enable_lx_context_switching
    if config.co_optimizing_lx_planning:
        if family is None:
            raise ValueError(
                f"co_optimizing_lx_planning=True with layout_solver="
                f"'{config.layout_solver}' has no core-division-capable "
                "solver to co-optimize with (this requires layout_solver="
                "'cpsat' with ortools installed, or "
                "layout_solver='simulated_annealing'). Set "
                "co_optimizing_lx_planning=False (or "
                "CO_OPTIMIZING_LX_PLANNING=0) to use placement-only solving."
            )
        return SolverType(
            family=family,
            divides_work=True,
            # The annealer's co-optimizing solve switches no context.
            switches_context=switches and family is not SAFamily,
        )
    if family is not None:
        return SolverType(family=family, switches_context=switches)
    return SolverType(
        placement=PLACEMENTS.get(config.layout_solver, first_fit),
        switches_context=switches,
    )
