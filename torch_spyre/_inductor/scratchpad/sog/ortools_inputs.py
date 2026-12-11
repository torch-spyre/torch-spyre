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

"""The only place the OR-Tools family reads or writes the allocator's buffers: it
turns them into the plain facts the model is built from, and writes a solution back
onto them."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import sympy

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.scratchpad.lx_relayout import RelayoutCandidate
from torch_spyre._inductor.scratchpad.plan_solver import (
    BufferType,
    CoreDivision,
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
    RelayoutCopyBuffer,
    SolveError,
    _check_in_place_relationships,
    ceil_div,
)
from torch_spyre._inductor.scratchpad.sog.family import (
    Family,
    SolveSettings,
    Solution,
)
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph


@dataclass(frozen=True, kw_only=True)
class BufferFacts:
    """Everything the model reads about one buffer. ``size`` is in alignment units, as
    are the per-core footprints."""

    name: str
    size: int
    uses: tuple[int, ...]
    start_time: int
    end_time: int
    first_use_is_read: bool
    read_count: int
    in_place_parents: tuple[str, ...]
    untiled_bar: str | None
    boundary: BufferType | None
    view: PerCoreView | None
    core_divisions: tuple[CoreDivision, ...] = ()
    per_core: tuple[int, ...] = ()
    parents: tuple[str, ...] = ()
    cd_parent_matches: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    cd_parent_relayouts: dict[str, tuple[RelayoutCandidate, ...]] = field(
        default_factory=dict
    )
    sym_is_lx: sympy.Symbol
    sym_division: sympy.Symbol | None = None
    sym_core_divs: dict[Any, sympy.Symbol] = field(default_factory=dict)
    sym_tile_counts: dict[Any, sympy.Symbol] = field(default_factory=dict)
    # Per output range a tiling may divide unevenly (#741 stage 2): its padding
    # symbol, and the padding under each core division
    # (``CoreDivisionBuffer.padding``).
    sym_paddings: dict[int, sympy.Symbol] = field(default_factory=dict)
    paddings: dict[int, tuple[int, ...]] = field(default_factory=dict)
    # The full buffer's size, in alignment units, under each core division: an
    # uneven tiling pads it (``CoreDivisionBuffer.padded_size``).
    copy_sizes: tuple[int, ...] = ()
    is_relayout_copy: bool = False
    relayout_parent: str = ""
    group_key: tuple[str, int] = ("", -1)
    cost_by_source_division: dict[int, float] = field(default_factory=dict)
    copy_candidates: tuple[RelayoutCandidate, ...] = ()

    def candidates_for(self, consumer: str) -> list[RelayoutCandidate]:
        return [c for c in self.copy_candidates if c.consumer == consumer]


def buffer_facts(buffer: LifetimeBoundBuffer, alignment: int) -> BufferFacts:
    """The facts the model reads about ``buffer``, scaled into alignment units."""
    assert isinstance(buffer, CoreDivisionBuffer)
    units = ceil_div(buffer.size, alignment)
    scaled = replace(buffer, size=units)
    common: dict[str, Any] = dict(
        name=buffer.name,
        size=units,
        uses=tuple(buffer.uses),
        start_time=buffer.start_time,
        end_time=buffer.end_time,
        first_use_is_read=buffer.first_use_is_read,
        read_count=buffer.read_count,
        in_place_parents=tuple(buffer.in_place_parents),
        untiled_bar=buffer.untiled_bar,
        boundary=getattr(buffer, "boundary", None),
        view=buffer.lx_view,
        sym_is_lx=buffer.sym_is_lx,
    )
    common.update(
        core_divisions=tuple(buffer.core_divisions),
        per_core=tuple(
            scaled.per_core_size(i) for i in range(len(buffer.core_divisions))
        ),
        parents=tuple(buffer.parents),
        cd_parent_matches=dict(buffer.cd_parent_matches),
        cd_parent_relayouts={
            parent: tuple(candidates)
            for parent, candidates in buffer.cd_parent_relayouts.items()
        },
        sym_division=buffer.sym_division,
        sym_core_divs=buffer.sym_core_divs,
        sym_tile_counts=buffer.sym_tile_counts,
        sym_paddings=buffer.sym_paddings,
        paddings={
            dim: tuple(buffer.padding(dim, cd.tiling) for cd in buffer.core_divisions)
            for dim in buffer.sym_paddings
        },
        copy_sizes=tuple(scaled.padded_size(cd.tiling) for cd in buffer.core_divisions),
    )
    if isinstance(buffer, RelayoutCopyBuffer):
        common.update(
            is_relayout_copy=True,
            relayout_parent=buffer.relayout_parent,
            group_key=buffer.group_key,
            cost_by_source_division=buffer.cost_by_source_division,
            copy_candidates=tuple(buffer.candidates),
        )
    return BufferFacts(**common)


def exclusion_reason(buffer: LifetimeBoundBuffer, capacity_bytes: int) -> str | None:
    """Why ``buffer`` may not reside in LX, or ``None``. A tiling the solve may
    choose lifts an untiled bar, so the bar is not a reason here."""
    if buffer.residency_reason is not None:
        return buffer.residency_reason
    if buffer.min_footprint > capacity_bytes:
        return (
            f"min footprint {buffer.min_footprint} B > LX capacity {capacity_bytes} B"
        )
    return None


def prepare_buffers(
    buffers: Sequence[LifetimeBoundBuffer], capacity_bytes: int, alignment: int
) -> tuple[list[BufferFacts], dict[str, str]]:
    """The facts of every buffer and the reason each barred buffer may not reside;
    each reason is also written to its buffer's ``spill_reason``."""
    assert all(b.address is None for b in buffers), (
        "Buffers cannot be previously or partially planned"
    )
    _check_in_place_relationships(buffers)
    reasons: dict[str, str] = {}
    for buffer in buffers:
        buffer.spill_reason = exclusion_reason(buffer, capacity_bytes)
        if buffer.spill_reason is not None:
            reasons[buffer.name] = buffer.spill_reason
    return [buffer_facts(b, alignment) for b in buffers], reasons


def write_decisions(solution: Solution, buffers: Sequence[LifetimeBoundBuffer]) -> None:
    """Write what the solve decided onto the buffers it was made from."""
    for buffer in buffers:
        decision = solution.decisions[buffer.name]
        buffer.address = decision.address
        buffer.spill_reason = decision.spill_reason
        if isinstance(buffer, CoreDivisionBuffer):
            if decision.appended_division is not None:
                buffer.core_divisions.append(decision.appended_division)
                assert decision.division == len(buffer.core_divisions) - 1
            buffer.chosen_division = decision.division
            buffer.chosen_relayouts = dict(decision.relayouts)


def plan_buffers(
    family: Family,
    graph: SpyreOptimizationGraph,
    buffers: Sequence[LifetimeBoundBuffer],
    cost_expr: sympy.Expr | None = None,
    settings: SolveSettings | None = None,
) -> Solution:
    """Encode ``buffers`` with ``family``, solve, and write the decisions onto the
    buffers. A plan needs every buffer to carry a menu of divisions."""
    assert all(len(getattr(b, "core_divisions", ())) != 0 for b in buffers), (
        "All buffers must have at least 1 valid core division"
    )
    encoding = family.encode(graph, buffers, cost_expr)
    solution = family.solve(encoding, settings or SolveSettings.from_config())
    if not solution.has_plan:
        raise SolveError(solution.message)
    write_decisions(solution, buffers)
    return solution


@dataclass
class BufferedFamily:
    """The family bound to the buffers one allocator pass hands it. The allocator's
    ``_solve`` hook reads ``buffers`` and asks the family to plan them."""

    family: Family
    graph: SpyreOptimizationGraph
    buffers: list[LifetimeBoundBuffer]
    solution: Solution | None = None
