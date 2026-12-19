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

"""Boxes and graphs for solver tests, as the allocator builds them."""

from collections.abc import Iterable
from dataclasses import replace
from typing import Optional

from torch_spyre._inductor.optimizer.builder import connect
from torch_spyre._inductor.optimizer.graph import Box, DataEdge, SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.nodes import ComputeNode, InputNode


def box(*args, **fields) -> Box:
    """A box with :class:`Box`'s fields: a graph input's (:class:`InputNode`)
    when ``first_use_is_read``, else an op output's (:class:`ComputeNode`)."""
    cls = InputNode if fields.get("first_use_is_read") else ComputeNode
    return cls(*args, **fields)


def edge(
    parent: Box, child: Box, *, in_place: bool = False, drained: bool = False
) -> DataEdge:
    """A read of ``parent`` by ``child``; with ``in_place`` also the next of
    ``child``'s in-place parents."""
    joined = connect(parent, child, drained=drained)
    if in_place:
        child.in_place = (*child.in_place, joined)
    return joined


def in_place(child: Box, *parents: Box) -> Box:
    """``child`` reading each of ``parents`` and allowed to take its slot in
    place, in that order. Returns ``child``."""
    for parent in parents:
        edge(parent, child, in_place=True)
    return child


def graph_of(
    boxes: Iterable[Box], size: int, alignment: Optional[int] = None
) -> SpyreOptimizationGraph:
    """A graph of ``boxes`` with ``size`` bytes of LX, on the Spyre card, or
    on one like it with another ``alignment``."""
    hardware = SPYRE_V1 if alignment is None else replace(SPYRE_V1, alignment=alignment)
    return SpyreOptimizationGraph(list(boxes), size, hardware)
