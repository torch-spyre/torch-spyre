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

"""Writes a solved optimization graph into the ``GraphLowering``: the offsets, the
clones that carry them, and the relayout copies. It keeps no map from the builder:
it finds each op by the node's name."""

from collections.abc import Mapping

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import Operation

from torch_spyre._inductor import timing_recorder
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    _clear_loop_membership_metadata,
    _hoisted_input_clone_entry,
    assert_drain_plan_applicable,
)
from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
from torch_spyre._inductor.scratchpad.lx_relayout import materialize_lx_relayouts
from torch_spyre._inductor.optimizer.check import RuleViolation, check_decisions
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import Hardware
from torch_spyre._inductor.scratchpad.utils import get_buffer_users


def apply_plan(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    hardware: Hardware,
    drain_plans: Mapping[str, DrainPlan],
) -> None:
    """Write the plan ``graph`` holds into ``lowering``, in place.

    It checks every decision first, and only then writes the offsets, the clones
    that carry them, and the relayout copies. A plan the check rejects raises
    ``RuleViolation``, which fails the compile.
    """
    with timing_recorder.stage("stage:Scratchpad:apply_plan"):
        with timing_recorder.stage("stage:Scratchpad:check_plan"):
            violations = check_decisions(graph, hardware)
        if violations:
            raise RuleViolation(violations)
        _write_offsets_and_clones(graph, lowering, GraphEditor(lowering), drain_plans)
        materialize_lx_relayouts(
            lowering, [step.plan for step in graph.relayouts if step.plan is not None]
        )


def _ops_by_name(lowering: GraphLowering) -> dict[str, Operation]:
    return {op.get_name(): op for op in all_ops(lowering.operations)}


def _write_offsets_and_clones(
    graph: SpyreOptimizationGraph,
    lowering: GraphLowering,
    editor: GraphEditor,
    drain_plans: Mapping[str, DrainPlan],
) -> None:
    """Write each resident node's and step's offset and view into its buffer's
    layout, cloning at the graph's boundaries:

    - A graph input B in LX is cloned; call the clone C. The downstream users of B
      are now made to use C. The LX allocation is effectuated by assigning it to C.
    - A graph output B in LX is cloned; call the clone C. Nothing changes for the
      downstream users. The LX allocation is effectuated by assigning it to B
      itself. The graph is made to have C as its output.
    - Any other buffer gets the LX allocation assigned to itself. If it is a loop
      carry whose drain plan names a collective, or a staged collective operand, a
      clone C in HBM is inserted after the loop (or before the collective) and the
      collective and the accesses after it read C.
    """
    outputs = set(lowering.get_output_names())
    inputs = set(lowering.graph_input_names)
    buffer_users = get_buffer_users(lowering)
    ops = _ops_by_name(lowering)
    nodes = {node.name: node for node in graph.nodes}
    resident = [entry for entry in graph.order if entry.resident]
    # Whether any input clone may be hoisted. The writes below insert clones and
    # rewire their readers; they never add a loop, so a graph with no loop here has
    # none later and no clone can be hoisted.
    graph_has_loops = False
    if any(e.name in inputs and buffer_users.get(e.name or "") for e in resident):
        first = LoopProgram(lowering)
        graph_has_loops = any(first.loops_of(op) for op in first.ops())

    for entry in resident:
        name = entry.name
        assert name is not None and entry.offset is not None
        buf = lowering.get_buffer(name)
        if name in inputs:
            # A loop-invariant input clone runs once, before the counted loop its
            # consumers run in, instead of on every trip. A fresh program per
            # clone: the previous clone's insert edited the graph.
            hoist_before = None
            users = buffer_users[name]
            if users and graph_has_loops:
                hoist_before = _hoisted_input_clone_entry(
                    lowering,
                    name,
                    users,
                    program=LoopProgram(lowering),
                    handoff_child=nodes[name].handoff_child,
                )
            new_buffer = editor.push_allocation_with_clone(
                buf,
                users,
                input=True,
                lx_view=entry.view,
                lower_before=hoist_before,
            )
            if hoist_before is not None:
                _clear_loop_membership_metadata(new_buffer)
            editor.set_allocation(new_buffer, entry.offset, entry.view)

        elif name in outputs:
            drain_plan = drain_plans.get(name)
            if drain_plan is not None:
                # Post-loop materialization of a resident carry that is also the
                # graph output. The plan was validated before the solve and the
                # solver committed this buffer to LX, so every fact it relies on
                # must still hold here: a missing anchor or ownership is an
                # internal error, never a late fallback that would return the
                # pre-loop value.
                assert_drain_plan_applicable(lowering, drain_plan)
                new_buffer = editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=drain_plan.loop_origin,
                    lower_anchor=drain_plan.anchor_op,
                )
                # Drain-only metadata hygiene: the clone copied the storage's
                # attributes, but it is neither a loop member nor a carry.
                _clear_loop_membership_metadata(new_buffer)
                if drain_plan.collective is not None:
                    # An in-place collective's result is the output: it and every
                    # later access move onto the drain with it.
                    editor.replace_post_loop_accesses(
                        drain_plan.post_loop_accesses, name, new_buffer
                    )
            else:
                new_buffer = editor.push_allocation_with_clone(
                    buf, buffer_users[name], input=False
                )
            editor.set_allocation(buf, entry.offset, entry.view)
            editor.change_graph_output(buf, new_buffer)

        else:
            node = nodes.get(name)
            if node is not None and node.drain_readers:
                # The result has private, disjoint frontend storage. Keep the
                # collective's required HBM operand and its mutation on a separate
                # ordinary clone with identical addressing. The in-place result
                # lives in that operand, so the wait and every later reader move
                # onto the clone too.
                accesses = tuple(ops[reader] for reader in node.drain_readers)
                drained = editor.push_allocation_with_clone(
                    buf,
                    list(accesses),
                    input=False,
                    private=True,
                    lower_anchor=buf,
                )
                editor.replace_post_loop_accesses(accesses, name, drained)
            drain_plan = drain_plans.get(name)
            if drain_plan is not None and drain_plan.collective is not None:
                # The collective needs an HBM operand: give it a post-loop copy of
                # the resident carry, exactly like the graph-output drain above,
                # and leave the carry itself in LX.
                assert_drain_plan_applicable(lowering, drain_plan)
                drained = editor.push_allocation_with_clone(
                    buf,
                    [],
                    input=False,
                    private=True,
                    after_fx=drain_plan.loop_origin,
                    lower_anchor=drain_plan.anchor_op,
                )
                _clear_loop_membership_metadata(drained)
                editor.replace_post_loop_accesses(
                    drain_plan.post_loop_accesses, name, drained
                )
            editor.set_allocation(buf, entry.offset, entry.view)
