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

"""Judges a decided optimization graph, with no solver. It reads graph data only and
returns what it finds."""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.optimizer.flags import Optimization, Rule, has
from torch_spyre._inductor.pass_utils import concretize_expr
from torch_spyre._inductor.optimizer.graph import (
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.hardware import Hardware
from torch_spyre._inductor.optimizer.nodes import (
    ComputeNode,
    InputNode,
    OpNode,
    ScatterNode,
)
from torch_spyre._inductor.optimizer.steps import (
    CopyOut,
    Memory,
    Restickify,
    Step,
)


@dataclass(frozen=True)
class Violation:
    """One rule a decided graph breaks: the rule, the node or step it breaks it on,
    and what is wrong."""

    rule: str
    subject: str
    detail: str


Check = Callable[[SpyreOptimizationGraph, Hardware], list[Violation]]


def _steps(graph: SpyreOptimizationGraph) -> dict[Step, str]:
    """Every step of the graph with a name to report it by."""
    found: dict[Step, str] = {
        step: step.name or type(step).__name__
        for step in graph.order
        if isinstance(step, Step)
    }
    for edge in graph.data_edges:
        for step in edge.steps:
            if step not in found:
                src, dst = edge.src.node, edge.dst.node
                found[step] = (
                    f"{type(step).__name__}({src and src.name}->{dst and dst.name})"
                )
    return found


def _entries(graph: SpyreOptimizationGraph) -> Iterator[tuple[OpNode | Step, str]]:
    """Every node and step with the name to report it by."""
    for node in graph.nodes:
        yield node, node.name
    yield from _steps(graph).items()


def _split_holders(
    graph: SpyreOptimizationGraph,
) -> Iterator[tuple[ComputeNode | Restickify, str]]:
    """Every node and step that has a work division of its own."""
    for entry, subject in _entries(graph):
        if isinstance(entry, (ComputeNode, Restickify)):
            yield entry, subject


def _is_chosen_tiled(node: OpNode) -> bool:
    """A tiling the solve chose, not one a ``for_each_tile`` loop wrote."""
    tiling = getattr(node, "tiling", None)
    return tiling is not None and not tiling.is_untiled and not node.loop_path


def _split_in_domain(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    found = []
    for holder, subject in _split_holders(graph):
        if holder.core_division is None or holder.split_domain is None:
            continue
        for axis, domain in holder.split_domain.items():
            factor = holder.core_division.factor(axis)
            if factor not in domain:
                found.append(
                    Violation(
                        "split_in_domain",
                        subject,
                        f"{axis.symbol} is split {factor} ways; the legal factors "
                        f"are {domain}",
                    )
                )
    return found


def _core_budget(graph: SpyreOptimizationGraph, hardware: Hardware) -> list[Violation]:
    return [
        Violation(
            "core_budget",
            subject,
            f"uses {holder.core_division.cores_used} cores of {hardware.cores}",
        )
        for holder, subject in _split_holders(graph)
        if holder.core_division is not None
        and holder.core_division.cores_used > hardware.cores
    ]


def _residency(graph: SpyreOptimizationGraph, hardware: Hardware) -> list[Violation]:
    found = []
    for entry, subject in _entries(graph):
        if entry.resident and (entry.footprint is None or entry.offset is None):
            found.append(
                Violation(
                    "residency",
                    subject,
                    f"is resident with offset {entry.offset} and footprint "
                    f"{entry.footprint}",
                )
            )
        if entry.resident is False and entry.offset is not None:
            found.append(
                Violation(
                    "residency",
                    subject,
                    f"is not resident but has offset {entry.offset}",
                )
            )
    return found


def _resident_boxes(
    graph: SpyreOptimizationGraph,
) -> Iterator[tuple[OpNode | Step, str, int, int]]:
    """Every resident entry that has an address and a size, as (entry, subject,
    offset, footprint)."""
    for entry, subject in _entries(graph):
        if entry.resident and entry.offset is not None and entry.footprint is not None:
            yield entry, subject, entry.offset, entry.footprint


def _lx_fit(graph: SpyreOptimizationGraph, hardware: Hardware) -> list[Violation]:
    return [
        Violation(
            "lx_fit",
            subject,
            f"occupies [{offset}, {offset + footprint}) of {hardware.lx_bytes} bytes",
        )
        for _, subject, offset, footprint in _resident_boxes(graph)
        if offset < 0 or offset + footprint > hardware.lx_bytes
    ]


def _restickify_where_stick_differs(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    return [
        Violation(
            "restickify_where_stick_differs",
            subject,
            f"keeps {step.write_stick_axis.symbol} in the stick",
        )
        for step, subject in _steps(graph).items()
        if isinstance(step, Restickify)
        and step.write_stick_axis is not None
        and step.read_stick_axis is step.write_stick_axis
    ]


def _reads_locally(step: Step, view: PerCoreView | None) -> bool:
    """A restickify that slices its read as its resident source is sliced reads
    only its own core's bytes, which is what the cross-frame hazard rules out."""
    return (
        isinstance(step, Restickify)
        and step.read_view is not None
        and view is not None
        and step.read_view.same_partition(view)
    )


def _steps_read_their_input(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    """Walks each edge's steps by position: each accepts what the one before wrote,
    and changes only what its kind names. A restickify may change the view its new
    layout implies."""
    names = _steps(graph)
    found = []
    for edge in graph.data_edges:
        producer = edge.src.node
        if producer is None or producer.layout is None:
            continue
        layout, view = producer.layout, producer.view
        memory = Memory.LX if producer.resident else Memory.HBM
        for step in sorted(edge.steps, key=lambda s: s.position or 0):
            subject = names[step]
            if not step.accepts(layout, view, memory) and not _reads_locally(
                step, view
            ):
                found.append(
                    Violation(
                        "steps_read_their_input", subject, f"cannot read {memory.value}"
                    )
                )
            if (
                "layout" not in step.CHANGES
                and step.layout is not None
                and step.layout.device_layout != layout.device_layout
            ):
                found.append(
                    Violation("steps_read_their_input", subject, "changes the layout")
                )
            if (
                not {"view", "layout"} & step.CHANGES
                and step.view is not None
                and not (view is not None and step.view.same_partition(view))
            ):
                found.append(
                    Violation("steps_read_their_input", subject, "changes the view")
                )
            new_layout, new_view = step.output(layout, view)
            layout, view = new_layout, new_view
            memory = (
                Memory.HBM
                if "memory" in step.CHANGES
                else Memory.LX
                if step.resident
                else Memory.HBM
            )
    return found


def _consumer_reads_the_edge_view(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    found = []
    for edge in graph.data_edges:
        steps = sorted(edge.steps, key=lambda s: s.position or 0)
        source = steps[-1] if steps else edge.src.node
        if source is None or not source.resident or edge.dst.view is None:
            continue
        expected = edge.read_view()
        if expected is not None and not edge.dst.view.same_partition(expected):
            consumer = edge.dst.node
            found.append(
                Violation(
                    "consumer_reads_the_edge_view",
                    f"{consumer.name if consumer else '?'}.{edge.dst.name}",
                    f"reads {edge.dst.view} but {source.name or 'its producer'} "
                    f"holds {expected}",
                )
            )
    return found


ALWAYS: tuple[Check, ...] = (
    _split_in_domain,
    _core_budget,
    _residency,
    _lx_fit,
    _restickify_where_stick_differs,
    _steps_read_their_input,
    _consumer_reads_the_edge_view,
)


def _reduction_splits(holder: ComputeNode | Restickify) -> int:
    """How many of the split axes leave partial results to combine. The planner does
    not count a scatter's entry axes either (``output_coord_vars``)."""
    assert holder.core_division is not None
    entries = holder.entry_axes if isinstance(holder, ScatterNode) else ()
    return sum(
        1
        for axis, _ in holder.core_division.factors
        if axis.reduction and axis not in entries
    )


def _one_reduction_split(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    return [
        Violation(
            "ONE_REDUCTION_SPLIT",
            subject,
            f"splits {_reduction_splits(holder)} reduction axes",
        )
        for holder, subject in _split_holders(graph)
        if holder.core_division is not None and _reduction_splits(holder) > 1
    ]


def _cuts_a_stick(node: ComputeNode) -> bool:
    """Whether the node's tiles end inside a stick. The dim's full size comes from
    the axes that walk it, because applying a tiling divides the layout's size. A dim
    of unknown size counts as cut."""
    assert node.tiling is not None and node.stick is not None
    count = node.tiling.count_for((node.stick, False))
    if count == 1:
        return False
    extents = [
        concretize_expr(axis.extent)
        for axis, dim in node.out.axis_map.items()
        if dim == node.stick
    ]
    if not extents or node.layout is None:
        return True
    tile, rest = divmod(math.prod(extents), count)
    return rest != 0 or tile % node.layout.device_layout.elems_per_stick() != 0


def _tiles_off_stick(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    """A tiling the solve chose never cuts a stick. The solve's own tilings leave the
    stick dim alone; the planner's, from a span-overflow menu, may tile it into whole
    sticks. One a ``for_each_tile`` loop wrote is the program's, and is not judged."""
    return [
        Violation(
            "TILES_OFF_STICK",
            node.name,
            f"its tiles cut a stick of dim {node.stick}",
        )
        for node in graph.nodes
        if isinstance(node, ComputeNode)
        and node.tiling is not None
        and _is_chosen_tiled(node)
        and node.stick is not None
        and _cuts_a_stick(node)
    ]


def _cut_nodes(graph: SpyreOptimizationGraph) -> Iterator[ComputeNode]:
    for node in graph.nodes:
        out = node.out_port()
        if (
            isinstance(node, ComputeNode)
            and out is not None
            and any(isinstance(step, CopyOut) for e in out.edges for step in e.steps)
        ):
            yield node


def _resident_tile_unreduced(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    return [
        Violation(
            "RESIDENT_TILE_UNREDUCED",
            node.name,
            "is resident, copied out per tile, and splits a reduction",
        )
        for node in _cut_nodes(graph)
        if node.resident
        and node.core_division is not None
        and _reduction_splits(node) > 0
    ]


def _copy_out_in_hbm(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    return [
        Violation("COPY_OUT_IN_HBM", subject, "is resident")
        for step, subject in _steps(graph).items()
        if isinstance(step, CopyOut) and step.resident
    ]


RULE_CHECKS: dict[Rule, Check] = {
    Rule.ONE_REDUCTION_SPLIT: _one_reduction_split,
    Rule.TILES_OFF_STICK: _tiles_off_stick,
    Rule.RESIDENT_TILE_UNREDUCED: _resident_tile_unreduced,
    Rule.COPY_OUT_IN_HBM: _copy_out_in_hbm,
}


def _uses_core_split(graph: SpyreOptimizationGraph) -> list[str]:
    return [
        subject
        for holder, subject in _split_holders(graph)
        if holder.core_division is not None and holder.core_division.cores_used > 1
    ]


def _uses_residency(graph: SpyreOptimizationGraph) -> list[str]:
    return [subject for entry, subject in _entries(graph) if entry.resident]


def _uses_prefetch(graph: SpyreOptimizationGraph) -> list[str]:
    return [
        node.name
        for node in graph.nodes
        if isinstance(node, InputNode) and node.resident
    ]


def _uses_coarse_tiling(graph: SpyreOptimizationGraph) -> list[str]:
    return [
        node.name
        for node in graph.nodes
        if isinstance(node, ComputeNode)
        and node.tiling is not None
        and not node.tiling.is_untiled
    ]


OPTIMIZATION_USES: dict[Optimization, Callable[[SpyreOptimizationGraph], list[str]]] = {
    Optimization.CORE_SPLIT: _uses_core_split,
    Optimization.LX_RESIDENCY: _uses_residency,
    Optimization.PREFETCH: _uses_prefetch,
    Optimization.COARSE_TILING: _uses_coarse_tiling,
}


def _unavailable_optimizations(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    return [
        Violation(f"optimization:{axis.name}", subject, "the card does not offer it")
        for axis, uses in OPTIMIZATION_USES.items()
        if not has(hardware.optimizations, axis)
        for subject in uses(graph)
    ]


def check_decisions(
    graph: SpyreOptimizationGraph, hardware: Hardware
) -> list[Violation]:
    """Every rule the decided fields of ``graph`` break on ``hardware``, with no
    solver. A field the plan has not decided is not judged."""
    found: list[Violation] = []
    for check in ALWAYS:
        found.extend(check(graph, hardware))
    for rule, check in RULE_CHECKS.items():
        if has(hardware.rules, rule):
            found.extend(check(graph, hardware))
    found.extend(_unavailable_optimizations(graph, hardware))
    return found
