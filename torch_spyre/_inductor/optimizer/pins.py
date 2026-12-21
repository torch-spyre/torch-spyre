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

"""The optimization graph of a lowering: decisions taken before the solve are
pinned on its nodes (``Box.pins``) and on its reads (a
:class:`~.steps.Restickify` step on a :class:`~.graph.DataEdge`), and applied to
the lowering. A pin replaces the one before it.

The optimizer (:func:`~.optimizer.optimize`) builds one
(:func:`build_optimization_graph`) and hands it from step to step. The layout
passes share another for their layout pins, kept on the lowering
(:func:`synced_graph`), which the optimizer drops first.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional

from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.optimizer.graph import (
    Box,
    connect,
    DataEdge,
    Pin,
    PinSource,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.hardware import target_hardware

if TYPE_CHECKING:
    import sympy
    from torch._inductor.dependencies import Dep
    from torch._inductor.graph import GraphLowering

    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.optimizer.steps import Restickify

_GRAPH_ATTR = "_spyre_optimization_graph"


def build_optimization_graph(lowering: "GraphLowering") -> SpyreOptimizationGraph:
    """A new optimization graph of ``lowering``, for its ops as they are now
    (:func:`sync_graph`)."""
    graph = SpyreOptimizationGraph([], 0, target_hardware())
    sync_graph(graph, lowering)
    return graph


def sync_graph(graph: SpyreOptimizationGraph, lowering: "GraphLowering") -> list[Box]:
    """Bring ``graph`` up to date with ``lowering``'s ops, before the first
    decision and after each change to them: a node per op in program order, each
    with its facts and joined to what it reads. Returns the nodes this added."""
    from torch_spyre._inductor.work_division import divisible

    known = {id(op) for op in graph._ops}
    graph._ops = list(all_ops(lowering.operations))
    added = [graph.node(op) for op in graph._ops if id(op) not in known]
    for node in added:
        node.divisible = divisible(node.op)
    # A solve's build keeps the reads it gave its boxes until the next one
    # clears it.
    if not graph.boxes:
        live = {id(op) for op in graph._ops}
        for node in list(graph._nodes.values()):
            if id(node.op) not in live:
                _join(node, [])
        for node in graph.nodes:
            _join(node, _reads(lowering, graph, node))
    return added


def _reads(
    lowering: "GraphLowering", graph: SpyreOptimizationGraph, node: Box
) -> list[tuple[Box, "Dep"]]:
    """Each read of ``node``'s op of a buffer or graph input, in read order,
    with the node it reads."""
    from torch_spyre._inductor.pass_utils import op_read_writes

    reads = []
    for dep in op_read_writes(node.op).reads:
        source = lowering.name_to_buffer.get(dep.name)
        if source is None:
            source = lowering.graph_inputs.get(dep.name)
        if source is not None:
            reads.append((graph.node(source), dep))
    return reads


def _join(node: Box, reads: list[tuple[Box, "Dep"]]) -> None:
    """Make ``reads`` ``node``'s reads; a read it keeps keeps its steps."""
    if [(edge.parent, edge.dep) for edge in node.reads()] == reads:
        return
    for edge in node.reads():
        edge.parent.out.edges.remove(edge)
    node.in_ports = []
    for parent, dep in reads:
        connect(parent, node).dep = dep


def pinned_layout(
    lowering: "GraphLowering", op: object
) -> Optional["SpyreTensorLayout"]:
    """The device layout pinned for ``op``'s output (an op, or a graph input's
    ``TensorBox``), ``None`` while there is none."""
    node = _graph(lowering).find(op)
    pin = None if node is None else node.pins.layout
    return None if pin is None else pin.value


def pin_restickify(
    read: DataEdge,
    target: "FixedTiledLayout",
    source: PinSource,
    *,
    index: "Optional[sympy.Expr]" = None,
    occurrence: int = 0,
) -> "Restickify":
    """Pin on ``read`` a restickify of its parent into ``target``, for the
    ``occurrence``-th load at ``index``, or for every load when that is
    ``None``; return the step."""
    from torch_spyre._inductor.optimizer.steps import Restickify

    step = Restickify(
        read.parent.name, 0, [], target=target, index=index, occurrence=occurrence
    )
    step.pins.layout = Pin(target.device_layout, source)
    read.steps.append(step)
    return step


def _graph(lowering: "GraphLowering") -> SpyreOptimizationGraph:
    graph = built_graph(lowering)
    if graph is None:
        graph = SpyreOptimizationGraph([], 0, target_hardware())
        setattr(lowering, _GRAPH_ATTR, graph)
    return graph


def synced_graph(lowering: "GraphLowering") -> SpyreOptimizationGraph:
    """The graph the layout passes share on ``lowering``, up to date with its
    ops."""
    graph = _graph(lowering)
    sync_graph(graph, lowering)
    return graph


def node_of(lowering: "GraphLowering", op: object) -> Box:
    """``op``'s node (an op, or a graph input's ``TensorBox``), made on first use."""
    return _graph(lowering).node(op)


def built_graph(lowering: object) -> Optional[SpyreOptimizationGraph]:
    """The graph the layout passes share on ``lowering``, or ``None`` when none
    was made."""
    graph = getattr(lowering, _GRAPH_ATTR, None)
    return graph if isinstance(graph, SpyreOptimizationGraph) else None


def drop_optimization_graph(lowering: "GraphLowering") -> None:
    """Forget the graph the layout passes shared on ``lowering``, if any."""
    if built_graph(lowering) is not None:
        delattr(lowering, _GRAPH_ATTR)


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


def decide_left_divisions(
    graph: SpyreOptimizationGraph, lowering: "GraphLowering"
) -> None:
    """Divide, in program order, every op whose division the solve left
    undecided."""
    if graph.divides_later:
        sync_graph(graph, lowering)
        for node in graph.nodes:
            decide_division(node)
