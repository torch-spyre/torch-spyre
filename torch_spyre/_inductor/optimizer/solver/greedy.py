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

"""The greedy placement routines, :func:`first_fit` and :func:`best_fit`
(``config.layout_solver`` ``"firstfit"`` and ``"bestfit"``).

Each decides every node of the planner's graph where every work division is
committed (not ``divides_later``): an LX address for each node it places, and a
``spill_reason`` for each other one, so the graph leaves nothing open
(``under_constrained``) and no family solves.

A routine places each node by its committed division: an op output takes its
per-core footprint, a cloned graph input its device size over the cores its
readers split it across. A node may reside only when it passes the residency
checks for a committed division (``division_is_fixed``): a core-division
mismatch between its users, a read by a restickify that could cross cores,
and, for an input, a clone that cannot own the view its readers accepted, each
keep it in HBM. A node takes a parent's slot in place only when both may reside,
their footprints match and its users agree on its division. The nodes are then
packed by :func:`~torch_spyre._inductor.optimizer.solver.firstfit_bestfit_solver._fit`
in the order of the graph's op outputs, then its inputs.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Optional

from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor.optimizer.carries import mutation_target_names
from torch_spyre._inductor.optimizer.graph import (
    GraphNode,
    SpyreOptimizationGraph,
    connect,
)
from torch_spyre._inductor.optimizer.memory_block import MemoryBlock
from torch_spyre._inductor.optimizer.nodes import InputNode
from torch_spyre._inductor.optimizer.residency import (
    input_residency_reason,
    residency_reasons,
)
from torch_spyre._inductor.optimizer.steps import Relayout
from torch_spyre._inductor.optimizer.solver import firstfit_bestfit_solver as fit
from torch_spyre._inductor.scratchpad.graph_editor import (
    input_clone_view_failure,
    preview_input_clone,
)
from torch_spyre._inductor.scratchpad.utils import (
    get_buffer_users,
    get_ncores_for_buffers,
    liveness,
    mem_usage_by_buf,
    partial_lx_read_names,
    served_reads_by_buffer,
)

if TYPE_CHECKING:
    from torch._inductor.graph import GraphLowering

    from torch_spyre._inductor.loop_queries import LoopProgram

__all__ = ["best_fit", "first_fit"]

#: The ``spill_reason`` of a node nothing accesses, which no routine places.
NOT_ACCESSED = "not accessed"
#: The ``spill_reason`` of a relayout copy: a greedy routine fires none.
NO_RELAYOUT = "relayout copy (fired only by a solve)"


def first_fit(
    graph: SpyreOptimizationGraph,
    lowering: "GraphLowering",
    program: "LoopProgram",
) -> None:
    """Decide every node of ``graph``, placing each in the first gap that fits."""
    _place(graph, lowering, program, fit.first_fit)


def best_fit(
    graph: SpyreOptimizationGraph,
    lowering: "GraphLowering",
    program: "LoopProgram",
) -> None:
    """Decide every node of ``graph``, placing each in the gap that leaves the
    smallest remainder."""
    _place(graph, lowering, program, fit.best_fit)


def _place(
    graph: SpyreOptimizationGraph,
    lowering: "GraphLowering",
    program: "LoopProgram",
    pack: Callable[[SpyreOptimizationGraph], list[GraphNode]],
) -> None:
    """Pack a footprint for each node of ``graph`` that may reside with
    ``pack``, and pin each node's address or ``spill_reason``."""
    assert not graph.divides_later, (
        "a greedy routine places committed divisions; work division was left "
        "to the solve"
    )
    reasons, sizes = _committed_residency(graph, lowering, program)
    mem_usage = mem_usage_by_buf(lowering)
    ops = [b for b in graph.planned if b.name in mem_usage and b.memory_block.uses]
    inputs = [b for b in graph.planned if isinstance(b, InputNode)]
    footprints = {
        b.name: GraphNode(
            MemoryBlock(
                b.name,
                sizes[b.name],
                list(b.memory_block.uses),
                first_use_is_read=b.memory_block.first_use_is_read,
                lifetime=b.memory_block.lifetime,
            )
        )
        for b in (*ops, *inputs)
        if reasons[b.name] is None
    }
    for b in ops:
        child = footprints.get(b.name)
        if child is None or mem_usage[b.name].get("core_div_mismatch", False):
            continue
        child.in_place = tuple(
            connect(footprints[edge.parent.name], child)
            for edge in b.in_place
            if edge.parent.name in footprints
            and footprints[edge.parent.name].memory_block.size
            == child.memory_block.size
        )
    pack(
        SpyreOptimizationGraph.of_nodes(
            footprints.values(), graph.capacity, graph.hardware
        )
    )
    for b in graph.planned:
        placed = footprints.get(b.name)
        if placed is not None:
            b.memory_block.address, b.memory_block.spill_reason = (
                placed.memory_block.address,
                placed.memory_block.spill_reason,
            )
        elif isinstance(b, Relayout):
            b.memory_block.spill_reason = NO_RELAYOUT
        else:
            b.memory_block.spill_reason = reasons.get(b.name) or NOT_ACCESSED


def _committed_residency(
    graph: SpyreOptimizationGraph,
    lowering: "GraphLowering",
    program: "LoopProgram",
) -> tuple[dict[str, Optional[str]], dict[str, int]]:
    """Why each op output and each cloned input of ``graph`` may not reside
    under its committed division, if it may not, and its per-core footprint."""
    uses_by_buffer = liveness(program)
    served_reads = served_reads_by_buffer(program)
    ncores, ncores_reasons, lx_views = get_ncores_for_buffers(lowering)
    mem_usage = mem_usage_by_buf(lowering)
    reasons = residency_reasons(
        lowering,
        list(mem_usage),
        division_is_fixed=True,
        uses_by_buffer=uses_by_buffer,
        served_reads=served_reads,
        program=program,
        ncores=ncores,
        ncores_reasons=ncores_reasons,
    )
    # An unsized (-1) or core-div-mismatched (negative) entry is always barred,
    # so its footprint is never used; clamp it so a nonsense size can never
    # look placeable.
    sizes = {name: max(0, info["size_per_core"]) for name, info in mem_usage.items()}
    inputs = [b.name for b in graph.planned if isinstance(b, InputNode)]
    if not inputs:
        return reasons, sizes
    mutated_buffers = mutation_target_names(lowering)
    partial_lx_reads = partial_lx_read_names(lowering)
    buffer_users = get_buffer_users(lowering)
    for name in inputs:
        reason = input_residency_reason(
            lowering,
            name,
            uses_by_buffer[name],
            served_reads=served_reads.get(name, 0),
            partial_lx_reads=partial_lx_reads,
            span=program.live_interval(name),
            mutated_buffers=mutated_buffers,
            ncores=ncores,
            ncores_reasons=ncores_reasons,
            division_is_fixed=True,
        )
        buffer = lowering.get_buffer(name)
        if reason is None:
            # The readers accepted this view through their own loops; the
            # clone writes it through a loop over the input's own shape.
            failure = input_clone_view_failure(
                preview_input_clone(lowering, buffer, buffer_users[name]),
                lx_views[name],
            )
            if failure is not None:
                reason = f"clone ownership: {failure}"
        reasons[name] = reason
        sizes[name] = _input_size(buffer, ncores.get(name, -1))
    return reasons, sizes


def _input_size(buffer: Any, num_cores: int) -> int:
    """A cloned input's per-core footprint: its device size over the cores its
    readers split it across; 0 when it has none (its reason bars it)."""
    dev_layout = getattr(getattr(buffer, "layout", None), "device_layout", None)
    if dev_layout is None or num_cores < 1:
        return 0
    return get_device_size_in_bytes(dev_layout) // num_cores
