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

"""Decodes the plan today's allocator produced onto the optimization graph, so the
check can judge it. It goes when the last solver becomes a family; it writes only
the fields the builder left undecided."""

from collections.abc import Sequence
from typing import Any


from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivisionBuffer,
    LifetimeBoundBuffer,
)
from torch_spyre._inductor.optimizer.graph import (
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.work_division import CoreDivision
from torch_spyre._inductor.optimizer.hardware import Hardware
from torch_spyre._inductor.optimizer.nodes import ComputeNode, OpNode
from torch_spyre._inductor.optimizer.steps import (
    Restickify,
    Step,
)
from torch_spyre._inductor.scratchpad.utils import round_up_to_alignment


def _fill(entry: OpNode | Step, **values: Any) -> None:
    """Set each field that is still undecided; a pinned one keeps its value."""
    for name, value in values.items():
        if getattr(entry, name) is None:
            setattr(entry, name, value)


def _footprint(buffer: LifetimeBoundBuffer, alignment: int) -> int | None:
    """The per-core bytes the solver placed for ``buffer``, in its aligned form."""
    if isinstance(buffer, CoreDivisionBuffer) and buffer.core_divisions:
        if buffer.chosen_division is None:
            return None
        return round_up_to_alignment(
            buffer.per_core_size(buffer.chosen_division), alignment
        )
    return round_up_to_alignment(buffer.size, alignment)


def _core_division(node: ComputeNode | Restickify, buffer: CoreDivisionBuffer):
    """The chosen division as a split of the node's axes."""
    assert buffer.chosen_division is not None
    division = buffer.core_divisions[buffer.chosen_division]
    by_symbol = {axis.symbol: axis for axis in node.axes}
    assert set(division.splits) <= set(by_symbol), (
        f"{node.name}: the division splits {set(division.splits) - set(by_symbol)}, "
        "which are not axes of its node"
    )
    return CoreDivision(
        tuple(
            (axis, int(division.splits[axis.symbol]))
            for axis in node.axes
            if division.splits.get(axis.symbol, 1) > 1
        )
    ), division.tiling


def _read_buffer(
    entry: OpNode | Step, buffer: LifetimeBoundBuffer, alignment: int
) -> bool:
    """Write what the solver decided for one buffer; whether it chose a tiling."""
    resident = buffer.address is not None
    _fill(entry, resident=resident)
    if resident:
        _fill(
            entry,
            offset=buffer.address,
            footprint=_footprint(buffer, alignment),
        )
    tiled = False
    if (
        isinstance(buffer, CoreDivisionBuffer)
        and buffer.chosen_division is not None
        and isinstance(entry, (ComputeNode, Restickify))
    ):
        split, tiling = _core_division(entry, buffer)
        _fill(entry, core_division=split)
        if isinstance(entry, ComputeNode) and entry.tiling is None:
            entry.tiling = tiling
            tiled = not tiling.is_untiled
    return tiled


def read_back_allocation(
    graph: SpyreOptimizationGraph,
    hardware: Hardware,
    allocation: Sequence[LifetimeBoundBuffer],
) -> None:
    """Write the solver's plan onto ``graph``: residency, address and size per
    buffer, and the chosen division and tiling."""
    entries: dict[str, OpNode | Step] = {n.name: n for n in graph.nodes}
    entries.update(
        {s.name: s for s in graph.order if isinstance(s, Step) and s.name is not None}
    )
    for buffer in allocation:
        entry = entries.get(buffer.name)
        if entry is not None:
            _read_buffer(entry, buffer, hardware.alignment)
