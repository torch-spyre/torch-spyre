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

"""Apply a solved plan to the lowering.

The solve leaves its decisions on the graph's boxes: an LX ``address`` and the
committed ``lx_view`` for each resident box, and on a loop carry its planned
``drain``. The checks here read them off the boxes and their edges.
"""

from collections.abc import Collection, Iterable
from typing import Any, Optional

from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.optimizer.graph import Box
from torch_spyre._inductor.scratchpad.boundary_clones import DrainPlan


def _lx_span(buffer: Any) -> Optional[int]:
    """Bytes ``buffer`` holds at its LX address: its chosen division's per-core
    footprint for a buffer with candidate divisions (whose ``size`` is the
    total), else ``size``; ``None`` when no division was chosen.  The span
    ``_stage_collective_outputs`` reserves for a placed buffer."""
    if getattr(buffer, "core_divisions", None):
        if buffer.chosen_division is None:
            return None
        return buffer.per_core_size(buffer.chosen_division)
    return buffer.size


def _in_place_handoff_children(
    boxes: Iterable[Box], parents: Collection[str]
) -> dict[str, str]:
    """Map each parent in ``parents`` to the solved box that took its LX
    address in place.

    No solver records the in-place merges it made, but every solver shows one
    the same way: the child gets exactly the parent's address.  A declared
    parent and child overlap in time at the handoff tick, so without a merge
    every solver keeps them in disjoint bytes.  A child here therefore has an
    address, lists the parent's edge in ``in_place``, and has the same address
    as that parent.

    The input-clone hoist is only as safe as that premise, so it is checked
    here rather than trusted: a declared child at another address whose bytes
    overlap its parent's raises ``RuntimeError``, as do two children at one
    input's address (an input has at most one declared child, the op of its
    last read).  A new or changed solver that broke the premise would
    otherwise make a hoisted clone read overwritten bytes on trip 2.

    Push passes the graph inputs as ``parents``: only an input clone can be
    hoisted.  ``boxes`` are the ones the solve placed, so the names match the
    graph's and the addresses are the solve's.  Between the solve and push an
    address is only newly assigned, in bytes disjoint from every placed buffer
    (``_stage_collective_outputs``); nothing renames a box or edits
    ``in_place`` after the build.
    """
    children: dict[str, str] = {}
    for child in boxes:
        if child.address is None:
            continue
        for edge in child.in_place:
            parent = edge.parent
            if parent.name not in parents or parent.address is None:
                continue
            if parent.address != child.address:
                parent_span, child_span = _lx_span(parent), _lx_span(child)
                if (
                    parent_span is not None
                    and child_span is not None
                    and child.address < parent.address + parent_span
                    and parent.address < child.address + child_span
                ):
                    raise RuntimeError(
                        f"in-place child {child.name} at "
                        f"[{child.address:#x}, +{child_span:#x}) partly overlaps "
                        f"its parent {parent.name} at "
                        f"[{parent.address:#x}, +{parent_span:#x}): a solve "
                        "either merges a declared pair at one address or keeps "
                        "it in disjoint bytes"
                    )
                continue
            if parent.name in children:
                raise RuntimeError(
                    f"in-place parent {parent.name} has two children at its "
                    f"address: {children[parent.name]} and {child.name}"
                )
            children[parent.name] = child.name
    return children


def _assert_drain_plan_committed(
    lowering: GraphLowering, storage: Box, plan: DrainPlan
) -> None:
    """Fail-fast checks for a planned drain the solver committed to LX.

    Reaching this function means the pre-solve plan was accepted and the
    solver chose the storage resident, so every fact below must hold; a
    failure is an internal error, not a decline (all refusal happens before
    the solve, in :func:`validated_drain_plans`, and the HBM fallback simply
    never gets here).  The ownership check recomputes the carry edge's
    admitted ``(storage, update)`` division pairs from the chosen divisions --
    the same geometry ``constrain_residency`` gated on -- so a resident
    storage whose update does not actually match its slicing can never emit a
    drain.
    """
    # Local import: the allocator imports this module.
    from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator

    if plan.anchor_op not in lowering.operations:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: lowered anchor "
            f"{plan.anchor_op.get_name()} is no longer in graph.operations; "
            "the plan was validated pre-solve, so this is an internal error"
        )
    if getattr(plan.loop_origin, "graph", None) is not lowering.graph:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: retained FX loop origin "
            f"{plan.loop_origin} is not in the current lowering graph"
        )
    storage_op = lowering.get_buffer(plan.storage_name)
    update_op = lowering.try_get_buffer(plan.update_name)
    if update_op is None or update_op not in lowering.operations:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: tagged update "
            f"{plan.update_name} is missing from graph.operations"
        )
    if (
        getattr(storage_op, "iteration_space_ownership", None) is None
        or getattr(update_op, "iteration_space_ownership", None) is None
    ):
        raise AssertionError(
            f"drain plan for {plan.storage_name}: committed physical "
            "ownership is missing on the storage or its update"
        )
    update = next(
        (e.child for e in storage.out.edges if e.child.name == plan.update_name),
        None,
    )
    if update is None or not storage.core_divisions or not update.core_divisions:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: storage or update is not a "
            "core-division solver buffer"
        )
    if storage.chosen_division is None or update.chosen_division is None:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: solver left the storage or "
            "update division unchosen"
        )
    edge = CoOptimizingAllocator._loop_carry_update_edge(
        update_op, lowering.try_get_buffer, {}, graph=lowering
    )
    pairs = (
        edge.match_pairs(storage.core_divisions, update.core_divisions)
        if edge is not None
        else []
    )
    if (storage.chosen_division, update.chosen_division) not in pairs:
        raise AssertionError(
            f"drain plan for {plan.storage_name}: committed divisions "
            f"({storage.chosen_division}, "
            f"{update.chosen_division}) are not an admitted carry pair"
        )
