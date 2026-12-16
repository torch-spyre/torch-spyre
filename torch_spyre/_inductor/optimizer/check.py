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

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from torch_spyre._inductor.optimizer.flags import Optimization, Rule, has
from torch_spyre._inductor.optimizer.graph import (
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.hardware import Hardware
from torch_spyre._inductor.optimizer.nodes import (
    ComputeNode,
    OpNode,
    ScatterNode,
)
from torch_spyre._inductor.optimizer.steps import (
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


ALWAYS: tuple[Check, ...] = (
    _split_in_domain,
    _core_budget,
    _restickify_where_stick_differs,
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


RULE_CHECKS: dict[Rule, Check] = {
    Rule.ONE_REDUCTION_SPLIT: _one_reduction_split,
}


def _uses_core_split(graph: SpyreOptimizationGraph) -> list[str]:
    return [
        subject
        for holder, subject in _split_holders(graph)
        if holder.core_division is not None and holder.core_division.cores_used > 1
    ]


OPTIMIZATION_USES: dict[Optimization, Callable[[SpyreOptimizationGraph], list[str]]] = {
    Optimization.CORE_SPLIT: _uses_core_split,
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
