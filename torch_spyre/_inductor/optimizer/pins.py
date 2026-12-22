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

"""The decisions taken before the solve: pinned on the nodes of the
optimization graph (``GraphNode.pins``), and applied to the lowering. A pin replaces
the one before it.

The optimizer (:func:`~.optimizer.optimize`) makes a graph of the lowering and
hands it from step to step. The layout passes share another for their layout
pins, which the pre-scheduling pipeline (``passes.CustomPreSchedulingPasses``)
makes for each run and hands to each of them. Whoever makes a graph passes it on
as an argument: none is kept on the lowering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional

from torch_spyre._inductor.optimizer.graph import (
    GraphNode,
    Pin,
    PinSource,
    SpyreOptimizationGraph,
)

if TYPE_CHECKING:
    import sympy
    from torch._inductor.dependencies import Dep

    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.optimizer.steps import Restickify


def pinned_layout(
    graph: SpyreOptimizationGraph, op: object
) -> Optional["SpyreTensorLayout"]:
    """The device layout pinned for ``op``'s output (an op, or a graph input's
    ``TensorBox``), ``None`` while there is none."""
    node = graph.find(op)
    pin = None if node is None else node.pins.layout
    return None if pin is None else pin.value


def pin_restickify(
    node: GraphNode,
    read: "Dep",
    target: "FixedTiledLayout",
    source: PinSource,
    *,
    index: "Optional[sympy.Expr]" = None,
    occurrence: int = 0,
) -> "Restickify":
    """Pin on ``node`` a restickify into ``target`` of the buffer its op's
    ``read`` reads, for the ``occurrence``-th load at ``index``, or for every
    load when that is ``None``; return the step."""
    from torch_spyre._inductor.optimizer.memory_block import MemoryBlock
    from torch_spyre._inductor.optimizer.steps import Restickify

    step = Restickify(
        MemoryBlock(read.name, 0, []),
        target=target,
        index=index,
        occurrence=occurrence,
    )
    step.pins.layout = Pin(target.device_layout, source)
    node.pins.restickifies.append((read, step))
    return step


def divide_later(graph: SpyreOptimizationGraph, nodes: Iterable[GraphNode]) -> None:
    """Leave the division of ``nodes`` to the joint solve, and of every op a
    tiling adds from here on."""
    graph.divides_later = True
    for node in nodes:
        node.pins.divide_later = True


def pin_division(node: GraphNode, splits: Optional[dict["sympy.Symbol", int]]) -> None:
    """Pin ``splits`` as ``node``'s division (``None``: it has none) and apply
    it to the node's op."""
    node.pins.divide_later = False
    node.pins.division = None if splits is None else dict(splits)
    apply_division(node)


def apply_division(node: GraphNode) -> None:
    """Commit ``node``'s pinned division to its op's iteration space."""
    from torch_spyre._inductor.pass_utils import commit_iteration_space_ownership

    if node.pins.division is not None:
        commit_iteration_space_ownership(node.op, node.pins.division)


def decide_division(node: GraphNode) -> None:
    """Divide ``node``'s op now if its division was left to the solve and
    nothing has decided it since, as work division would have
    (``work_division.division``)."""
    from torch_spyre._inductor.work_division import division

    if node.pins.divide_later:
        # Taken off first, as work division did: an op whose division raises
        # is not left to the solve any more.
        node.pins.divide_later = False
        pin_division(node, division(node))


def decide_left_divisions(graph: SpyreOptimizationGraph) -> None:
    """Divide, in program order, every op whose division the solve left
    undecided."""
    if graph.divides_later:
        for node in graph.nodes:
            decide_division(node)
