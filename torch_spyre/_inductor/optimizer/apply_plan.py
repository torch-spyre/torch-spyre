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

"""Apply a solved plan to the lowering (:func:`apply_plan`).

The solve leaves its decisions on the graph's boxes: an LX ``address`` and the
committed ``lx_view`` for each resident box, a ``spill_reason`` for the others,
and on a loop carry its planned ``drain``. :func:`apply_plan` reads them off
``graph.boxes`` and their edges and writes them into the lowering: input and
output clones, post-loop drains, each buffer's LX allocation, then the relayouts
the solve committed.
"""

import logging
from collections.abc import Collection, Iterable, Mapping
from typing import Any, Optional

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, Operation, TensorBox

from torch_spyre._inductor import timing_recorder
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.optimizer.graph import Box, SpyreOptimizationGraph
from torch_spyre._inductor.pass_utils import PerCoreView, op_short_name
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    _clear_loop_membership_metadata,
    _hoisted_input_clone_entry,
)
from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
from torch_spyre._inductor.scratchpad.lx_relayout import (
    LXRelayoutPlan,
    materialize_lx_relayouts,
)
from torch_spyre._inductor.scratchpad.utils import get_buffer_users
from torch_spyre._inductor.work_division_constraints import (
    JOINT_TILING_AND_DIVISION_ATTR,
)

# The allocator's logger: the pinning log keeps the name it is filtered by.
logger = get_inductor_logger("scratchpad.allocator")


def apply_plan(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    *,
    accepted_lx_relayouts: list[LXRelayoutPlan],
    collective_output_stages: Mapping[str, tuple[Operation, ...]],
) -> None:
    """Write the solved ``graph`` into ``lowering``: the spill reasons, then the
    allocation (:func:`_push_allocation`), then the pinning log.

    ``accepted_lx_relayouts`` are the relayouts the solve committed, and
    ``collective_output_stages`` each staged matmul result's collective (first)
    and every later access.
    """
    with timing_recorder.stage("stage:Scratchpad:spill_reasons"):
        reasons = _spill_reasons(graph, lowering)
    with timing_recorder.stage("stage:Scratchpad:push_allocation"):
        _push_allocation(
            graph, lowering, accepted_lx_relayouts, collective_output_stages
        )
    with timing_recorder.stage("stage:Scratchpad:log_pinning"):
        _log_lx_pinning(lowering, reasons)


def _spill_reasons(
    graph: SpyreOptimizationGraph, lowering: GraphLowering
) -> dict[str, str]:
    """Why each buffer is not in LX, for the pinning log.

    The ``spill_reason`` the solve left on a box is authoritative. An op a
    coarse tiling added to the lowering was never in the solve, and the log
    reads an op with no reason as resident, so each one gets a reason here.
    """
    reasons = {
        b.name: b.spill_reason for b in graph.boxes if b.spill_reason is not None
    }
    if any(
        getattr(op, JOINT_TILING_AND_DIVISION_ATTR, False)
        for op in all_ops(lowering.operations)
    ):
        planned = {b.name for b in graph.boxes}
        for op in all_ops(lowering.operations):
            if op.name not in planned:
                reasons.setdefault(op.name, "added by coarse tiling")
    return reasons


def _log_lx_pinning(lowering: GraphLowering, reasons: Mapping[str, str]) -> None:
    """Log the final LX pinning decision for every op in the graph."""
    # Skip the per-op getattr walk unless DEBUG is on.
    if not logger.isEnabledFor(logging.DEBUG):
        return
    for op in all_ops(lowering.operations):
        reason = reasons.get(op.name, "lx")
        logger.debug(
            "lx_pinning: %s (%s) → %s",
            op.name,
            op_short_name(op),
            reason,
        )


def _push_allocation(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    accepted_lx_relayouts: list[LXRelayoutPlan],
    collective_output_stages: Mapping[str, tuple[Operation, ...]],
) -> None:
    """Push the allocation into the code generation. This includes cloning graph inputs and
    graph outputs:

    - A graph input B that is allocated into LX means that it is cloned; call the clone C. The
    downstream users of B are now made to use C. The LX allocation is effectuated by assigning
    it to C.

    - A graph output B that is allocated into LX means that it is cloned; call the clone C.
    Nothing changes for the downstream users. The LX allocation is effectuated by assigning it
    to B itself. The graph is made to have C as its output.

    - A buffer that is neither a graph input nor a graph output gets the LX allocation assigned
    to itself.  If it is a loop carry whose drain plan names a collective, a post-loop clone C
    is also inserted and the collective is made to read C."""
    outputs = set(lowering.get_output_names())
    inputs = set(lowering.graph_input_names)

    buffer_users = get_buffer_users(lowering)
    graph_editor = GraphEditor(lowering)
    # Whether any input clone may be hoisted. Push inserts clones and rewires
    # their readers; it never adds a loop, so a graph with no loop here has
    # none later and no clone can be hoisted.
    graph_has_loops = False
    if any(
        b.address is not None and b.name in inputs and buffer_users[b.name]
        for b in graph.boxes
    ):
        first = LoopProgram(lowering)
        graph_has_loops = any(first.loops_of(op) for op in first.ops())
    # The solved buffer that took each input's LX address in place: the
    # hoist asks the allocation, not the graph (#7053).
    handoff = _in_place_handoff_children(graph.boxes, inputs)

    for b in graph.boxes:
        if b.address is None or b.name.startswith("__spyre_lx_relayout__:"):
            continue

        buf = lowering.get_buffer(b.name)
        if b.name in inputs:
            # A loop-invariant input clone runs once, before the counted
            # loop its consumers run in, instead of on every trip.
            # A fresh program per clone: the previous clone's push edited
            # the graph.
            hoist_before = None
            users = buffer_users[b.name]
            if users and graph_has_loops:
                hoist_before = _hoisted_input_clone_entry(
                    lowering,
                    b.name,
                    users,
                    program=LoopProgram(lowering),
                    handoff_child=handoff.get(b.name),
                )
            new_buffer = graph_editor.push_allocation_with_clone(
                buf,
                buffer_users[b.name],
                input=True,
                lx_view=b.lx_view,
                lower_before=hoist_before,
            )
            if hoist_before is not None:
                _clear_loop_membership_metadata(new_buffer)
            _set_one_allocation(new_buffer, b.address, b.lx_view)

        elif b.name in outputs:
            if b.drain is not None:
                # Post-loop materialization of a resident carry that is
                # also the graph output.  The plan was validated before the
                # solve and the solver committed this buffer to LX, so
                # every fact it relies on must still hold here: a missing
                # anchor or ownership is an internal error, never a late
                # fallback that would return the pre-loop value.
                _assert_drain_plan_committed(lowering, b, b.drain)
                new_buffer = graph_editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=b.drain.loop_origin,
                    lower_anchor=b.drain.anchor_op,
                )
                # Drain-only metadata hygiene: the clone copied the
                # storage's attributes, but it is neither a loop member nor
                # a carry.  That the drain's scheduler node is in no loop is
                # asserted by the captured-order test; here the op-level
                # absence is exact.
                _clear_loop_membership_metadata(new_buffer)
                if b.drain.collective is not None:
                    # An in-place collective's result is the output: it and
                    # every later access move onto the drain with it.
                    graph_editor.replace_post_loop_accesses(
                        b.drain.post_loop_accesses, b.name, new_buffer
                    )
            else:
                new_buffer = graph_editor.push_allocation_with_clone(
                    buf, buffer_users[b.name], input=False
                )
            _set_one_allocation(buf, b.address, b.lx_view)
            graph_editor.change_graph_output(buf, new_buffer)

        else:
            accesses = collective_output_stages.get(b.name)
            if accesses is not None:
                # The result has private, disjoint frontend storage. Keep
                # the collective's required HBM operand and its mutation
                # on a separate ordinary clone with identical addressing.
                # The in-place result lives in that operand, so the wait
                # and every later reader move onto the clone too.
                drained = graph_editor.push_allocation_with_clone(
                    buf,
                    list(accesses),
                    input=False,
                    private=True,
                    lower_anchor=buf,
                )
                graph_editor.replace_post_loop_accesses(accesses, b.name, drained)
            if b.drain is not None and b.drain.collective is not None:
                # The collective needs an HBM operand: give it a post-loop
                # copy of the resident carry, exactly like the graph-output
                # drain above, and leave the carry itself in LX.
                _assert_drain_plan_committed(lowering, b, b.drain)
                drained = graph_editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=b.drain.loop_origin,
                    lower_anchor=b.drain.anchor_op,
                )
                _clear_loop_membership_metadata(drained)
                graph_editor.replace_post_loop_accesses(
                    b.drain.post_loop_accesses, b.name, drained
                )
            _set_one_allocation(buf, b.address, b.lx_view)

    # Keep graph mutation last and in pre-scheduling: solver retries require
    # the original graph, and post-grad no-op elimination has already run.
    materialize_lx_relayouts(lowering, accepted_lx_relayouts)


def _set_one_allocation(
    buf: TensorBox | ComputedBuffer,
    address: int,
    lx_view: PerCoreView | None,
) -> None:
    if lx_view is None:
        raise RuntimeError(
            f"LX placement for {buf.get_name()} has no accepted physical ownership"
        )
    layout = buf.get_layout()
    layout.allocation["lx"] = address
    layout.lx_view = lx_view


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
