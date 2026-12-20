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

"""The optimization graph of one compile, kept on the lowering: the passes
before LX planning pin their decisions on its nodes (``Box.pins``) and apply
them to the lowering where main applied them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional

from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.optimizer.graph import Box, SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1

if TYPE_CHECKING:
    import sympy
    from torch._inductor.graph import GraphLowering

_GRAPH_ATTR = "_spyre_optimization_graph"


def build_optimization_graph(lowering: "GraphLowering") -> list[Box]:
    """Pre-scheduling pass, and the step after each change to the program's
    ops: ``lowering``'s optimization graph, a node per op in program order,
    each with its facts. Returns the nodes this build added."""
    from torch_spyre._inductor.work_division import divisible

    graph = built_graph(lowering)
    if graph is None:
        graph = SpyreOptimizationGraph([], 0, SPYRE_V1)
        setattr(lowering, _GRAPH_ATTR, graph)
    known = {id(op) for op in graph._ops}
    graph._ops = list(all_ops(lowering.operations))
    added = [graph.node(op) for op in graph._ops if id(op) not in known]
    for node in added:
        node.divisible = divisible(node.op)
    return added


def built_graph(lowering: object) -> Optional[SpyreOptimizationGraph]:
    """``lowering``'s optimization graph, or ``None`` when none was made."""
    graph = getattr(lowering, _GRAPH_ATTR, None)
    return graph if isinstance(graph, SpyreOptimizationGraph) else None


def optimization_graph(lowering: "GraphLowering") -> SpyreOptimizationGraph:
    """``lowering``'s optimization graph, built here for a caller that runs a
    pass on its own."""
    graph = built_graph(lowering)
    if graph is None:
        build_optimization_graph(lowering)
        graph = built_graph(lowering)
        assert graph is not None
    return graph


def divide_later(graph: SpyreOptimizationGraph, nodes: Iterable[Box]) -> None:
    """Leave the division of ``nodes`` to the joint solve, and of every op a
    tiling adds from here on."""
    graph.divides_later = True
    for node in nodes:
        node.pins.divide_later = True


def pin_division(node: Box, splits: Optional[dict["sympy.Symbol", int]]) -> None:
    """Pin ``splits`` as ``node``'s division (``None``: it has none) and apply
    it to the node's op."""
    node.pins.divide_later = False
    node.pins.division = None if splits is None else dict(splits)
    apply_division(node)


def apply_division(node: Box) -> None:
    """Commit ``node``'s pinned division to its op's iteration space."""
    from torch_spyre._inductor.pass_utils import commit_iteration_space_ownership

    if node.pins.division is not None:
        commit_iteration_space_ownership(node.op, node.pins.division)


def decide_division(node: Box) -> None:
    """Divide ``node``'s op now if its division was left to the solve and
    nothing has decided it since, as work division would have
    (``work_division.division``)."""
    from torch_spyre._inductor.work_division import division

    if node.pins.divide_later:
        # Taken off first, as work division did: an op whose division raises
        # is not left to the solve any more.
        node.pins.divide_later = False
        pin_division(node, division(node))


def decide_left_divisions(lowering: "GraphLowering") -> None:
    """Divide, in program order, every op whose division the solve left
    undecided."""
    graph = built_graph(lowering)
    if graph is not None and graph.divides_later:
        build_optimization_graph(lowering)
        for node in graph.nodes:
            decide_division(node)
