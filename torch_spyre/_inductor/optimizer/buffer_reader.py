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


"""What the LX solve reads of the lowering's buffers: the checks that say whether a
buffer may reside in LX, may take a read's slot in place, or is read without a core
slice."""

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import sympy
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Operation,
)

from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor import config
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_node import all_ops, flat_view
from torch_spyre._inductor.padding import is_restickify_op
from torch_spyre._inductor.pass_utils import (
    _per_core_view_on_buf,
    concretize_expr,
    indirect_info_from_op,
    is_topk,
    op_read_writes,
    op_short_name,
)
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.scratchpad.utils import (
    OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE,
    clone_at_graph_boundaries,
    get_op_pointwise_inputs,
    is_loop_carry_storage,
)

_TOPK_LX_SCAN_LIMIT = 1024


def handoff_child_start(name: str, live_ranges: Mapping[str, tuple[int, int]]) -> int:
    """The tick ``name`` is born at as an in-place child: the first tick of its
    lifetime ``live_ranges[name]``, a loop's start when a loop widens it."""
    return live_ranges[name][0]


def handoff_parent_end(name: str, live_ranges: Mapping[str, tuple[int, int]]) -> int:
    """The tick ``name`` dies at as an in-place parent: the inclusive last tick of
    its lifetime ``live_ranges[name]`` (whose end is exclusive), a loop's end when
    a loop widens it."""
    return live_ranges[name][1] - 1


def mutation_target_names(graph: GraphLowering) -> set[str]:
    return {
        op.layout.target.get_name()
        for op in all_ops(graph.operations)
        if isinstance(op.layout, MutationLayoutSHOULDREMOVE)
    }


def read_after_mutation(graph: GraphLowering, name: str, uses: list[int]) -> bool:
    """Whether an op reads graph input ``name`` after another op mutates it.

    An input clone is made once, before the first consumer, and every consumer is
    pointed at it. A read that follows an in-place write to the input would then
    see the value from before that write.
    """
    mutators = []
    operations = flat_view(graph.operations)
    for i, op in enumerate(operations):
        try:
            if name in op.get_mutation_names():
                mutators.append(i)
        except (AttributeError, NotImplementedError):
            continue
    return bool(mutators) and any(u > mutators[0] and u not in mutators for u in uses)


def is_long_topk(op: Any) -> bool:
    """True for a topk scanning at least ``_TOPK_LX_SCAN_LIMIT`` elements."""
    if not is_topk(op):
        return False
    scanned = concretize_expr(sympy.Mul(*op.data.get_reduction_size()))
    return scanned >= _TOPK_LX_SCAN_LIMIT


def planned_lx_buffer_names(
    plans: Sequence[LXRelayoutPlan],
) -> frozenset[str]:
    return frozenset(
        name for plan in plans for name in (plan.source_name, plan.destination_name)
    )


def op_output_good_for_lx_reuse(
    op: Any, planned_lx_buffers: frozenset[str] = frozenset()
) -> bool:
    if not isinstance(op, ComputedBuffer):
        return False
    if isinstance(op.layout, MutationLayoutSHOULDREMOVE):
        return False
    # A CPU-resident ComputedBuffer has a plain FixedLayout
    # with no device_layout and can never be LX-pinned.
    if not isinstance(op.layout, FixedTiledLayout):
        return False
    if is_long_topk(op):
        # TODO(#6652): a topk output kept in LX can be wrong once the topk
        # scans 1024 or more elements; drop this guard when that is fixed.
        return False
    # A planned source intentionally bypasses the profitability denylist:
    # the relayout planner has already applied its stricter structural gates.
    return (
        is_loop_carry_storage(op)
        or config.allow_all_ops_in_lx_planning
        or op_short_name(op) not in OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE
        or op.get_name() in planned_lx_buffers
    )


def read_count(uses: list[int]) -> int:
    """Reads residency would serve from LX. The first use is never one of
    them: it is either the producer's write (an intermediate) or the clone-in
    read a graph input cannot avoid.

    Deliberately not ``LifetimeBoundBuffer.read_count``, which counts the
    buffer's reads and so includes an input's clone-in; this is the savings,
    which discounts it in both cases (as ``spill_cost`` does)."""
    return max(0, len(uses) - 1)


def is_index_or_indirectly_accessed(
    graph: GraphLowering,
    name: str,
    uses: list[int],
    op: Optional[Operation],
) -> bool:
    """True if ``name`` is an index tensor, or is itself accessed
    indirectly (a gather/scatter value tensor), on either side of its
    lifetime: as ``op``'s own indirect write (a Scatter target), or as a
    read/index operand of any consumer in ``uses``.

    Both the index tensor and the tensor it indexes into must stay off
    the scratchpad and resolve from HBM instead.
    """
    if isinstance(op, ComputedBuffer):
        writes = op_read_writes(op).writes
        if any(isinstance(dep, MemoryDep) and dep.is_indirect() for dep in writes):
            return True
    operations = flat_view(graph.operations)
    for u in uses:
        consumer = operations[u]
        if not isinstance(consumer, ComputedBuffer):
            continue
        index_names, _, _ = indirect_info_from_op(consumer)
        if name in index_names:
            return True
        reads = op_read_writes(consumer).reads
        if any(
            dep.name == name and isinstance(dep, MemoryDep) and dep.is_indirect()
            for dep in reads
        ):
            return True
    return False


def untiled_residency_bar(
    name: str, uses: list[int], graph_output_names: set[str]
) -> Optional[str]:
    """Why ``name`` cannot reside while its op is untiled, among the reasons
    a tiling removes: a tiled op is always read from LX (by a consumer in
    its nest, or by the copy that drains each tile into the full buffer),
    and a tiled graph output hands the boundary to that full buffer."""
    if name in graph_output_names and not clone_at_graph_boundaries():
        # The value must land back in HBM.
        return "graph output (no clone)"
    if read_count(uses) == 0:
        # Only the producer's write touches it, so residency saves nothing.
        return "no consumer reads it from LX"
    return None


def op_inputs_good_for_lx_inplace(op: Any) -> list[str]:
    # An op with no FX origin target (one a pass built) is never reused in
    # place. The index check below is what proves a reuse safe; this guard
    # only keeps such ops out until their reuse is tested.
    if getattr(getattr(op, "origin_node", None), "target", None) is None:
        return []
    # A pointwise ATen target can consume a transposed/broadcast view after
    # lowering. Its tag does not prove element-for-element storage reuse.
    return get_op_pointwise_inputs(op)


def restickify_barrier(
    graph: GraphLowering,
    name: str,
    uses: Sequence[int],
    *,
    lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
) -> Optional[str]:
    """The ``residency_reason`` for a buffer a restickify *reads*, else ``None``.

    Restickify moves the stick dimension: its per-core read frame and write
    frame are transposes, so a per-core (LX) slice of the OUTPUT can need
    bytes from another core's slice of the INPUT. The hazard is one-sided --
    it only bites when the input is core-sliced in LX -- so only a buffer a
    restickify reads is barred. The restickify's own output (the use whose op
    *is* this buffer's producer) is a normal core-local write and takes the
    ordinary residency path. ``is_restickify_op`` shares the coordinate
    predicate used by codegen, so residency never depends on an operation's
    display name.

    Only the placement path (``division_is_fixed=True``) calls this: it
    has one committed division per op and no other mechanism to catch a
    cross-core restickify read. The joint path skips it -- the solver's
    own per-candidate residency gate (``_cd_parent_matches`` /
    ``constrain_residency``) subsumes it there, correctly, over every
    division the solver could actually choose (see the call sites for
    why testing it here, against whatever division the op happens to
    carry pre-solve, is not just redundant but wrong; issue #4655).
    """
    operations = flat_view(graph.operations)
    readers = [
        operations[u]
        for u in uses
        if operations[u].name != name and is_restickify_op(operations[u], graph)
    ]
    if not readers:
        return None
    if not config.lx_planner_relayout:
        return "read by restickify (cross-frame barrier)"
    if all(
        restickify_read_is_core_local(
            graph,
            name,
            reader,
            lx_relayout_plans=lx_relayout_plans,
        )
        for reader in readers
    ):
        return None
    return "read by restickify (local-read proof failed)"


def restickify_read_is_core_local(
    graph: GraphLowering,
    name: str,
    reader: Operation,
    *,
    lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
) -> bool:
    """Whether ``reader`` consumes exactly ``name``'s same-core slice.

    The proof compares complete physical owner maps. A relayout destination
    is synthetic until allocation commits, so in that case the plan's
    certified destination view is the ownership the private copy provides.
    """

    reads = [
        dep
        for dep in op_read_writes(reader).reads
        if isinstance(dep, MemoryDep) and dep.name == name
    ]
    if len(reads) != 1 or reads[0].is_indirect():
        return False
    read_view, partial, representable = _per_core_view_on_buf(reader, reads[0], name)
    if partial or not representable:
        return False

    planned_views = [
        plan.destination_view
        for plan in lx_relayout_plans
        if plan.source_name == name and reader.get_name() in plan.consumer_names
    ]
    if planned_views:
        return all(
            read_view.same_partition(planned_view) for planned_view in planned_views
        )

    producer = next(
        (op for op in all_ops(graph.operations) if op.get_name() == name), None
    )
    if not isinstance(producer, ComputedBuffer):
        return False
    writes = [
        dep
        for dep in op_read_writes(producer).writes
        if isinstance(dep, MemoryDep) and dep.name == name
    ]
    if len(writes) != 1 or writes[0].is_indirect():
        return False
    write_view, write_partial, write_representable = _per_core_view_on_buf(
        producer, writes[0], name
    )
    return (
        not write_partial
        and write_representable
        and write_view.same_partition(read_view)
    )


def inplace_edge_ok(
    *,
    child_pointwise_inputs: list[str],
    parent_name: str,
    child_device_layout: Any,
    parent_device_layout: Any,
    child_start: int,
    parent_end: int,
    child_size_per_core: Optional[int] = None,
    parent_size_per_core: Optional[int] = None,
    child_core_div_mismatch: bool = False,
    division_invariant: bool = False,
) -> bool:
    """Whether ``parent_name`` may be reused in place by the child buffer.

    The child (which writes at ``child_start``) reuses the parent's storage,
    so the parent must die exactly as the child is born. The conditions:

    - the parent is a pointwise-eligible read input of the child;
    - matching device layout (so the storage can alias);
    - single handoff tick (``parent_end == child_start``: the same op that reads
      the parent as its last use writes the child), the invariant the solvers'
      in-place relaxation relies on (see ``_check_in_place_relationships``).
      Callers pass the ticks of each buffer's lifetime, loops included
      (``_handoff_child_start`` / ``_handoff_parent_end`` over
      :func:`buffer_lifetimes`), so a buffer kept live across a loop never
      qualifies;
    - matching per-core footprint and no core-division mismatch on the child.

    With ``division_invariant`` the last condition (per-core size + core-div) is
    skipped: those depend on a core division the joint solver has not chosen
    yet, so it enforces them itself (``eff_size`` equality + the
    ``cd_parent_matches`` gate). Only the first three (division-invariant)
    preconditions are checked.

    This is the sole definition of a legal in-place edge, shared by
    ``_determine_in_place`` / ``_build_bound_buffers`` (placement path) and
    ``_determine_in_place_division_invariant`` / ``_build_cd_bound_buffers``
    (co-optimizing path), so they cannot drift.
    """
    base_ok = (
        parent_name in child_pointwise_inputs
        and child_device_layout == parent_device_layout
        and parent_end == child_start
    )
    if division_invariant:
        return base_ok
    return (
        base_ok
        and child_size_per_core == parent_size_per_core
        and not child_core_div_mismatch
    )


def input_footprint(graph: GraphLowering, name: str, ncores: dict[str, int]) -> int:
    """Per-core LX footprint of a cloned graph input, or 0 when it has no
    computable one (in which case ``input_residency_reason`` has already
    barred it, so the value is never used)."""
    layout = getattr(graph.get_buffer(name), "layout", None)
    dev_layout = getattr(layout, "device_layout", None)
    num_cores = ncores.get(name, -1)
    if dev_layout is None or num_cores < 1:
        return 0
    return get_device_size_in_bytes(dev_layout) // num_cores
