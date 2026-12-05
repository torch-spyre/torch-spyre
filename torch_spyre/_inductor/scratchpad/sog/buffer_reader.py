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

"""What the LX solve reads of each buffer, read once from the lowering."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Optional, cast

from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Operation,
    ReinterpretView,
)

from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor import config
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.padding import is_restickify_op
from torch_spyre._inductor.pass_utils import (
    _per_core_view_on_buf,
    indirect_info_from_op,
    op_read_writes,
    op_short_name,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    _extern_kernel_in_live_range,
    _multi_output_extern_kernel_in_live_range,
)
from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
from torch_spyre._inductor.scratchpad.lx_relayout import (
    LXRelayoutPlan,
    local_lx_subrange_source,
    prefix_lx_gather_source,
)
from torch_spyre._inductor.scratchpad.residency_rules import buffer_residency_reason
from torch_spyre._inductor.scratchpad.sog.solve_facts import (
    BufferFacts,
    DrainFacts,
    SolveFacts,
    SolveReadOptions,
)
from torch_spyre._inductor.scratchpad.utils import (
    OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE,
    _get_buffer_user_deps,
    _is_read_advancing_anywhere,
    _is_tiled_advancing,
    _would_produce_lx_back_gap,
    buffer_not_read_in_full,
    calculate_liveness,
    clone_at_graph_boundaries,
    counted_loop_lifetime_overrides,
    get_ncores_for_buffers,
    get_op_pointwise_inputs,
    is_empty_tiled_layout,
    mem_usage_by_buf,
)
from torch_spyre._inductor.scratchpad.utils import (
    is_loop_carry_storage as _is_loop_carry_storage,
)


def handoff_child_start(
    name: str,
    lifetimes: dict[str, list[int]],
    lifetime_start_overrides: dict[str, int],
) -> int:
    """First tick of ``name`` as an in-place child, widened to a loop's start."""
    first = lifetimes[name][0]
    return min(first, lifetime_start_overrides.get(name, first))


def handoff_parent_end(
    name: str,
    lifetimes: dict[str, list[int]],
    lifetime_end_overrides: dict[str, int],
) -> int:
    """Inclusive last tick of ``name`` as an in-place parent, widened to a loop's
    end (the override is exclusive)."""
    last = lifetimes[name][-1]
    return max(last, lifetime_end_overrides.get(name, last + 1) - 1)


def mutation_target_names(graph: GraphLowering) -> set[str]:
    return {
        op.layout.target.get_name()
        for op in graph.operations
        if isinstance(op.layout, MutationLayoutSHOULDREMOVE)
    }


def read_after_mutation(graph: GraphLowering, name: str, uses: list[int]) -> bool:
    """Whether an op reads graph input ``name`` after another op mutates it.

    An input clone is made once, before the first consumer, and every consumer is
    pointed at it. A read that follows an in-place write to the input would then
    see the value from before that write.
    """
    mutators = []
    for i, op in enumerate(graph.operations):
        try:
            if name in op.get_mutation_names():
                mutators.append(i)
        except (AttributeError, NotImplementedError):
            continue
    return bool(mutators) and any(u > mutators[0] and u not in mutators for u in uses)


def planned_lx_buffer_names(plans: Sequence[LXRelayoutPlan]) -> frozenset[str]:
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
    # A planned source intentionally bypasses the profitability denylist:
    # the relayout planner has already applied its stricter structural gates.
    return (
        _is_loop_carry_storage(op)
        or config.allow_all_ops_in_lx_planning
        or op_short_name(op) not in OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE
        or op.get_name() in planned_lx_buffers
    )


def op_inputs_good_for_lx_inplace(op: Any) -> list[str]:
    target = getattr(getattr(op, "origin_node", None), "target", None)
    if target is None:
        return []
    # A pointwise ATen target can consume a transposed/broadcast view after
    # lowering. Its tag does not prove element-for-element storage reuse.
    return get_op_pointwise_inputs(op)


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
    for u in uses:
        consumer = graph.operations[u]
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
    own per-candidate residency gate (``read_division_pairs`` /
    ``constrain_residency``) subsumes it there, correctly, over every
    division the solver could actually choose (see the call sites for
    why testing it here, against whatever division the op happens to
    carry pre-solve, is not just redundant but wrong; issue #4655).
    """
    readers = [
        graph.operations[u]
        for u in uses
        if graph.operations[u].name != name
        and is_restickify_op(graph.operations[u], graph)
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

    producer = next((op for op in graph.operations if op.get_name() == name), None)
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
      Callers pass ticks widened by counted-loop lifetime overrides
      (``handoff_child_start`` / ``handoff_parent_end``), so a buffer kept
      live across a loop never qualifies;
    - matching per-core footprint and no core-division mismatch on the child.

    With ``division_invariant`` the last condition (per-core size + core-div) is
    skipped: those depend on a core division the joint solver has not chosen
    yet, so it enforces them itself (``eff_size`` equality + the
    ``cd_parent_matches`` gate). Only the first three (division-invariant)
    preconditions are checked.

    This is the sole definition of a legal in-place edge, shared by the
    placement path (``_determine_in_place``) and the co-optimizing path
    (``_determine_in_place_division_invariant`` and the allocator's
    ``_build_cd_bound_buffers``), so they cannot drift.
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


@dataclass
class _BufferResidencyChecks:
    """Facts for one synchronous residency check, before any graph edit.

    Cached facts belong to this call only. Later solver passes create a new
    adapter; they must not reuse it after changing graph or layout metadata.
    """

    graph: GraphLowering
    name: str
    uses: list[int]
    op: Optional[Operation]
    mutated_buffers: set[str]
    graph_output_names: set[str]
    reinterpret_output_names: set[str]
    ncores: dict[str, int]
    ncores_reasons: dict[str, str]
    division_is_fixed: bool
    buf_user_deps: dict[str, list[tuple[Operation, MemoryDep]]]
    planned_lx_buffers: frozenset[str]
    lx_relayout_plans: Sequence[LXRelayoutPlan]
    drain_plans: Collection[str]
    tileable: bool
    decides_lx_relayouts: bool
    _loop_carry: bool = False

    def op_allowed(self) -> Optional[str]:
        if self.op is None or not op_output_good_for_lx_reuse(
            self.op, self.planned_lx_buffers
        ):
            return "op not allowed"
        return None

    def sized(self) -> Optional[str]:
        if not hasattr(getattr(self.op, "layout", None), "device_layout"):
            return "unsized (no device layout)"
        return None

    def empty(self) -> Optional[str]:
        if is_empty_tiled_layout(cast(ComputedBuffer, self.op).layout):
            return "empty tensor"
        return None

    def mutation(self) -> Optional[str]:
        self._loop_carry = not self.division_is_fixed and _is_loop_carry_storage(
            self.op
        )
        return "mutation target" if self.name in self.mutated_buffers else None

    def loop_carry(self) -> bool:
        return self._loop_carry

    def advancing(self) -> Optional[str]:
        if _is_tiled_advancing(self.op) or _is_read_advancing_anywhere(
            self.name, self.buf_user_deps
        ):
            return "tiled (advancing)"
        return None

    def restickify(self) -> Optional[str]:
        if self.division_is_fixed:
            return restickify_barrier(
                self.graph,
                self.name,
                self.uses,
                lx_relayout_plans=self.lx_relayout_plans,
            )
        return None

    def extern(self) -> Optional[str]:
        if not config.enable_lx_context_switching and _extern_kernel_in_live_range(
            self.graph, self.uses
        ):
            return "extern kernel user or live across extern kernel"
        return None

    def multi_output_extern(self) -> Optional[str]:
        if (
            config.enable_lx_context_switching
            and _multi_output_extern_kernel_in_live_range(self.graph, self.uses)
        ):
            return "live across multi-output extern kernel"
        return None

    def indirect(self) -> Optional[str]:
        if is_index_or_indirectly_accessed(self.graph, self.name, self.uses, self.op):
            return "index tensor or indirectly accessed"
        return None

    @cached_property
    def _cloned_output(self) -> bool:
        return self.name in self.graph_output_names and clone_at_graph_boundaries()

    def reinterpret_output(self) -> Optional[str]:
        if self._cloned_output and self.name in self.reinterpret_output_names:
            return "graph output is a ReinterpretView"
        return None

    def mutated_output(self) -> Optional[str]:
        if self._cloned_output and self.name in self.mutated_buffers:
            return "graph output mutated after production"
        return None

    def drain(self) -> bool:
        return self.name in self.drain_plans

    @cached_property
    def _prefix_gather(self) -> bool:
        return (
            config.lx_planner_relayout
            and not config.ktir_emitter
            and prefix_lx_gather_source(self.graph, self.name, self.uses)
            and (
                (
                    not self.division_is_fixed
                    and self.decides_lx_relayouts
                    and config.lx_solver_relayout
                )
                or (
                    self.division_is_fixed
                    and any(
                        plan.source_name == self.name for plan in self.lx_relayout_plans
                    )
                )
            )
        )

    def partial_read(self) -> Optional[str]:
        # Keep the original evaluation point, even when the read is complete.
        _ = self._prefix_gather
        return (
            "partial/offset read"
            if buffer_not_read_in_full(self.graph, self.name)
            else None
        )

    def prefix_gather(self) -> bool:
        return self._prefix_gather

    def local_subrange(self) -> bool:
        return local_lx_subrange_source(self.graph, self.name, self.uses)

    def core_division(self) -> Optional[str]:
        if self.division_is_fixed and self.ncores.get(self.name, -1) < 0:
            reason = self.ncores_reasons.get(self.name, "core div mismatch")
            return f"core div mismatch: {reason}"
        return None

    def untiled(self) -> Optional[str]:
        if not self.tileable:
            return untiled_residency_bar(self.name, self.uses, self.graph_output_names)
        return None

    def back_gap(self) -> Optional[str]:
        if _would_produce_lx_back_gap(self.graph, self.name, self.uses):
            return "lx back gap"
        return None


def residency_reason(
    graph: GraphLowering,
    name: str,
    uses: list[int],
    op: Optional[Operation],
    *,
    mutated_buffers: set[str],
    graph_output_names: set[str],
    reinterpret_output_names: set[str],
    ncores: dict[str, int],
    ncores_reasons: dict[str, str],
    division_is_fixed: bool,
    buf_user_deps: dict[str, list[tuple[Operation, MemoryDep]]],
    planned_lx_buffers: frozenset[str] = frozenset(),
    lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
    drain_plans: Collection[str] = (),
    tileable: bool = False,
    decides_lx_relayouts: bool = False,
) -> Optional[str]:
    """The first check ``name`` fails, or ``None`` if it clears them all.

    Order matters. The unsized and op-kind guards come first because
    everything below assumes a placeable ``ComputedBuffer``; the back-gap
    probe comes last because it touches ``device_layout`` and is the most
    expensive. The graph-wide facts (``mutated_buffers``,
    ``graph_output_names``, ``ncores`` ...) are computed once per solve and
    passed in, so this stays O(1) in the graph.

    Args:
        graph: The lowered graph.
        name: Buffer name (an op name -- graph inputs go through
            :func:`input_residency_reason`).
        uses: ``name``'s liveness (the op indices where it is accessed).
        op: ``name``'s producing op, or ``None`` if it has none.
        division_is_fixed: True on the placement path, where each op's core
            division was committed upstream and a mismatch between a buffer's
            users is fatal. False on the joint path, where the solver chooses
            the division and its slicing gate decides instead.
        buf_user_deps: every buffer's ``(op, dep)`` users, from
            :func:`_get_buffer_user_deps`, for the read-side advancing check.
        tileable: the solve may tile ``name``'s op, which skips the
            :func:`untiled_residency_bar` checks; the solver applies them.
        decides_lx_relayouts: the solve itself decides relayouts.
    """
    return buffer_residency_reason(
        _BufferResidencyChecks(
            graph,
            name,
            uses,
            op,
            mutated_buffers,
            graph_output_names,
            reinterpret_output_names,
            ncores,
            ncores_reasons,
            division_is_fixed,
            buf_user_deps,
            planned_lx_buffers,
            lx_relayout_plans,
            drain_plans,
            tileable,
            decides_lx_relayouts,
        )
    )


def input_residency_reason(
    graph: GraphLowering,
    name: str,
    uses: list[int],
    *,
    mutated_buffers: Collection[str],
    ncores: Optional[dict[str, int]] = None,
    ncores_reasons: Optional[dict[str, str]] = None,
    division_is_fixed: bool,
) -> Optional[str]:
    """The residency verdict for a *graph input*, which is pinned by cloning
    it into LX rather than by placing it directly.

    An input has no producing op, so the op-kind checks do not apply; what
    does apply is that the clone must be substitutable at every use, and that
    residency has to beat the clone-in transfer it costs. An input read only
    once is already in HBM and would need one transfer to clone, so pinning
    it saves nothing -- which ``read_count`` (first use excluded) states
    directly.

    An input the graph writes in place is refused: the write lands in HBM, so
    the clone would be stale for every later read.

    ``ncores``/``ncores_reasons`` are consulted only on the placement path
    (``division_is_fixed``); the joint path defers the core division to the
    solver and passes neither.
    """
    if not clone_at_graph_boundaries():
        return "graph input (no clone)"
    if name in mutated_buffers:
        return "mutation target"
    if is_empty_tiled_layout(getattr(graph.try_get_buffer(name), "layout", None)):
        return "empty tensor"
    if read_count(uses) == 0:
        return "no consumer reads it from LX"
    if is_index_or_indirectly_accessed(graph, name, uses, None):
        return "index tensor or indirectly accessed"
    # See the matching comment in _BufferResidencyChecks.extern: kept behind
    # config.enable_lx_context_switching rather than deleted, so the
    # PR3683 guard and LxContextSwitchingPass's dump/restore can be
    # compared during rollout.
    if not config.enable_lx_context_switching and _extern_kernel_in_live_range(
        graph, uses
    ):
        return "extern kernel user or live across extern kernel"
    if not GraphEditor.all_uses_are_rewritable(graph, uses):
        return "use is not rewritable to the clone"
    if buffer_not_read_in_full(graph, name):
        return "partial/offset read"
    if read_after_mutation(graph, name, uses):
        return "read after in-place mutation"
    if division_is_fixed:
        # See the matching comment in restickify_barrier: on the
        # joint path this is redundant with (and less accurate than) the
        # solver's own per-candidate residency gate.
        restickify = restickify_barrier(graph, name, uses)
        if restickify is not None:
            return restickify
    if division_is_fixed and (ncores or {}).get(name, -1) < 0:
        reason = (ncores_reasons or {}).get(name, "core div mismatch")
        return f"core div mismatch: {reason}"
    if _would_produce_lx_back_gap(graph, name, uses):
        return "lx back gap"
    return None


def _placement_in_place_candidates(
    graph: GraphLowering,
    mem_usage: dict,
    lifetimes: dict[str, list[int]],
    reasons: dict[str, Optional[str]],
    lifetime_start_overrides: dict[str, int],
    lifetime_end_overrides: dict[str, int],
) -> dict[str, list[str]]:
    """In-place reuse candidates: ``buf -> [inputs whose slot it may take]``.

    Only buffers that may actually reside are considered on either side of
    the pair. A barred buffer has no LX slot to hand over or inherit, so
    pairing with one is meaningless -- and it would let two unsized (-1)
    sentinels match each other on size.
    """
    allow_inplace: dict[str, list[str]] = {}
    in_place_allowed = {
        op.name: op_inputs_good_for_lx_inplace(op) for op in graph.operations
    }
    for buf_name, info in mem_usage.items():
        allow_inplace[buf_name] = []
        if not in_place_allowed.get(buf_name):
            continue
        if reasons.get(buf_name) is not None or not lifetimes.get(buf_name):
            continue
        out_start = handoff_child_start(buf_name, lifetimes, lifetime_start_overrides)
        out_ten_layout = graph.get_buffer(buf_name).get_layout().device_layout
        out_size = info["size_per_core"]
        for input_buf in info["op_inputs"]:
            if input_buf not in mem_usage or not lifetimes[input_buf]:
                continue
            if reasons.get(input_buf) is not None:
                continue
            in_ten_layout = graph.get_buffer(input_buf).get_layout().device_layout
            if inplace_edge_ok(
                child_pointwise_inputs=in_place_allowed[buf_name],
                parent_name=input_buf,
                child_size_per_core=out_size,
                parent_size_per_core=mem_usage[input_buf]["size_per_core"],
                child_device_layout=out_ten_layout,
                parent_device_layout=in_ten_layout,
                child_start=out_start,
                parent_end=handoff_parent_end(
                    input_buf, lifetimes, lifetime_end_overrides
                ),
                child_core_div_mismatch=info["core_div_mismatch"],
            ):
                allow_inplace[buf_name].append(input_buf)
    return allow_inplace


def _division_invariant_in_place_candidates(
    graph: GraphLowering,
    mem_usage: dict,
    lifetimes: dict[str, list[int]],
    lifetime_start_overrides: dict[str, int],
    lifetime_end_overrides: dict[str, int],
) -> dict[str, list[str]]:
    """Co-opt in-place candidates: keep only the *division-invariant*
    preconditions here and defer the division-dependent ones to the solver.

    The per-core size match and core-division compatibility depend on the
    division the ILP has not yet chosen, so they are enforced in the solver
    (``eff_size`` equality + the ``cd_parent_matches`` gate). What stays as a
    pre-filter is division-invariant: lifetime adjacency
    (``in_end == out_start``, the single-tick-handoff invariant the solver's
    no-overlap relaxation relies on but cannot re-derive) and identical device
    layouts (required for the storage to alias).
    """
    allow_inplace: dict[str, list[str]] = {}
    in_place_allowed = {
        op.name: op_inputs_good_for_lx_inplace(op) for op in graph.operations
    }
    for buf_name, info in mem_usage.items():
        allow_inplace[buf_name] = []
        if not in_place_allowed[buf_name]:
            continue
        # Unplaceable producers (e.g. a ``MultiOutputLayout`` tuple op like
        # max-with-indices) carry no ``device_layout``: their storage cannot
        # alias an input, so skip rather than raise ``AttributeError``.
        out_layout = graph.get_buffer(buf_name).layout
        if not hasattr(out_layout, "device_layout"):
            continue
        out_start = handoff_child_start(buf_name, lifetimes, lifetime_start_overrides)
        out_ten_layout = out_layout.device_layout
        for input_buf in info["op_inputs"]:
            # Graph inputs / constants now appear in ``op_inputs`` but are not
            # solver buffers, so they can't be in-place aliasing parents (the
            # solver's ``_check_in_place_relationships`` would fail to resolve
            # them). Skip them, matching the base allocator's guard.
            if input_buf not in mem_usage or not lifetimes[input_buf]:
                continue
            in_layout = graph.get_buffer(input_buf).layout
            if not hasattr(in_layout, "device_layout"):
                continue
            in_ten_layout = in_layout.device_layout
            # The division-invariant edge gate (layout match + single handoff
            # tick; per-core size and core-division deferred to the solver). The
            # ``division_invariant`` mode also applies the per-input
            # pointwise-eligibility test (``input_buf in in_place_allowed``): for
            # pointwise-tagged ops that is every read (a no-op), but for a
            # non-tagged Pointwise op it drops an input read at a different index
            # than the output write -- which must not be aliased over the output.
            if inplace_edge_ok(
                child_pointwise_inputs=in_place_allowed[buf_name],
                parent_name=input_buf,
                child_device_layout=out_ten_layout,
                parent_device_layout=in_ten_layout,
                child_start=out_start,
                parent_end=handoff_parent_end(
                    input_buf, lifetimes, lifetime_end_overrides
                ),
                division_invariant=True,
            ):
                allow_inplace[buf_name].append(input_buf)
    return allow_inplace


def input_clone_in_place_inputs(graph: GraphLowering) -> dict[str, tuple[str, ...]]:
    """Each op's graph inputs it reads pointwise, in the device layout it writes: the
    division-invariant part of taking the slot of an input's clone in place. Multi-
    output ops carry no single device layout and take no slot."""
    graph_inputs = set(graph.graph_input_names)
    inputs: dict[str, tuple[str, ...]] = {}
    for op in graph.operations:
        out_layout = graph.get_buffer(op.name).layout
        if not hasattr(out_layout, "device_layout"):
            continue
        inputs[op.name] = tuple(
            name
            for name in op_inputs_good_for_lx_inplace(op)
            if name in graph_inputs
            and hasattr(graph.get_buffer(name).layout, "device_layout")
            and graph.get_buffer(name).layout.device_layout == out_layout.device_layout
        )
    return inputs


class _Reader:
    """One read of the lowering's buffers for a solve."""

    def __init__(
        self,
        lowering: GraphLowering,
        division_is_fixed: bool,
        options: SolveReadOptions,
        drain_plans: Mapping[str, DrainPlan],
    ) -> None:
        self.lowering = lowering
        self.division_is_fixed = division_is_fixed
        self.options = options
        self.drain_plans = drain_plans
        self.lifetimes = calculate_liveness(lowering)
        self.starts, self.ends = counted_loop_lifetime_overrides(lowering)
        self.mem_usage = mem_usage_by_buf(lowering)
        self.mutated = mutation_target_names(lowering)
        self.output_names = set(lowering.get_output_names())
        self.reinterpret_output_names = {
            go.get_name()
            for go in lowering.graph_outputs
            if isinstance(go, ReinterpretView)
            or isinstance(getattr(go, "data", None), ReinterpretView)
        }
        self.op_by_name = {op.name: op for op in lowering.operations}
        self.buf_user_deps = _get_buffer_user_deps(lowering)
        self._input_reasons: dict[str, Optional[str]] = {}
        self.ncores: dict[str, int] = {}
        self.ncores_reasons: dict[str, str] = {}
        self.lx_views: dict = {}
        self.planned: frozenset[str] = frozenset()
        if division_is_fixed:
            self.ncores, self.ncores_reasons, self.lx_views = get_ncores_for_buffers(
                lowering
            )
            self._apply_relayout_plans()
            self.planned = planned_lx_buffer_names(options.lx_relayout_plans)

    def _apply_relayout_plans(self) -> None:
        for plan in self.options.lx_relayout_plans:
            name = plan.source_name
            if name not in self.mem_usage:
                continue
            self.ncores[name] = plan.source_view.num_cores or plan.num_cores
            self.ncores_reasons.pop(name, None)
            self.lx_views[name] = plan.source_view
            # Only sources exist in the graph here. Each private destination
            # receives its own view and bound in the conversion. Shared sources
            # keep the largest packed footprint; ordinary buffers keep
            # mem_usage_by_buf's equal-share size unchanged.
            self.mem_usage[name]["size_per_core"] = max(
                self.mem_usage[name]["size_per_core"], plan.source_footprint_bytes
            )
            self.mem_usage[name]["core_div_mismatch"] = False

    def _reason(self, name: str, *, tileable: bool) -> Optional[str]:
        return residency_reason(
            self.lowering,
            name,
            self.lifetimes.get(name, []),
            self.op_by_name.get(name),
            mutated_buffers=self.mutated,
            graph_output_names=self.output_names,
            reinterpret_output_names=self.reinterpret_output_names,
            ncores=self.ncores,
            ncores_reasons=self.ncores_reasons,
            division_is_fixed=self.division_is_fixed,
            buf_user_deps=self.buf_user_deps,
            planned_lx_buffers=self.planned,
            lx_relayout_plans=(
                self.options.lx_relayout_plans if self.division_is_fixed else ()
            ),
            drain_plans=self.drain_plans if not self.division_is_fixed else (),
            tileable=tileable,
            decides_lx_relayouts=self.options.decides_lx_relayouts,
        )

    def _reverse_in_place_parents(self, in_place: dict[str, list[str]]) -> None:
        """Let a graph input's last consumer reuse the clone's LX slot in place.

        The op at the clone's last-use tick both reads the clone and writes its
        own output, so the single-handoff-tick invariant holds for that consumer
        alone (enforced by ``inplace_edge_ok``'s ``parent_end == child_start``
        check). Only when the clone can actually reside and the consumer is a
        built candidate with matching per-core size, device layout, a pointwise
        producer, and no core-division mismatch is there anything safe to merge.
        """
        graph = self.lowering
        for input_name in graph.graph_input_names:
            uses = self.lifetimes.get(input_name, [])
            if not uses or self.input_reason(input_name) is not None:
                continue
            consumer_op = graph.operations[uses[-1]]
            consumer = consumer_op.name
            if (
                consumer not in self.mem_usage
                or not self.lifetimes.get(consumer)
                or input_name in in_place[consumer]
            ):
                continue
            # A multi-output op (e.g. max/aminmax) carries a MultiOutputLayout with
            # no single ``device_layout``, so it cannot alias one input clone in
            # place.
            consumer_layout = graph.get_buffer(consumer).get_layout()
            input_layout = graph.get_buffer(input_name).layout
            if not hasattr(consumer_layout, "device_layout") or not hasattr(
                input_layout, "device_layout"
            ):
                continue
            if inplace_edge_ok(
                child_pointwise_inputs=op_inputs_good_for_lx_inplace(consumer_op),
                parent_name=input_name,
                child_size_per_core=max(0, self.mem_usage[consumer]["size_per_core"]),
                parent_size_per_core=self.input_footprint(input_name),
                child_device_layout=consumer_layout.device_layout,
                parent_device_layout=input_layout.device_layout,
                child_start=handoff_child_start(consumer, self.lifetimes, self.starts),
                parent_end=handoff_parent_end(input_name, self.lifetimes, self.ends),
                child_core_div_mismatch=self.mem_usage[consumer]["core_div_mismatch"],
            ):
                in_place[consumer].append(input_name)

    def input_reason(self, name: str) -> Optional[str]:
        if name not in self._input_reasons:
            self._input_reasons[name] = input_residency_reason(
                self.lowering,
                name,
                self.lifetimes.get(name, []),
                mutated_buffers=self.mutated,
                ncores=self.ncores,
                ncores_reasons=self.ncores_reasons,
                division_is_fixed=self.division_is_fixed,
            )
        return self._input_reasons[name]

    def input_footprint(self, name: str) -> int:
        return input_footprint(self.lowering, name, self.ncores)

    def read(self) -> SolveFacts:
        graph = self.lowering
        operations = graph.operations
        tick_of = {op.name: i for i, op in enumerate(operations)}
        reasons = {name: self._reason(name, tileable=False) for name in self.mem_usage}
        if self.division_is_fixed:
            in_place = _placement_in_place_candidates(
                graph, self.mem_usage, self.lifetimes, reasons, self.starts, self.ends
            )
            self._reverse_in_place_parents(in_place)
        else:
            in_place = _division_invariant_in_place_candidates(
                graph, self.mem_usage, self.lifetimes, self.starts, self.ends
            )
        held = {
            name for name, plan in self.drain_plans.items() if plan.collective is None
        }
        facts = SolveFacts(
            output_names=frozenset(self.output_names),
            operation_count=len(operations),
            drains={
                name: DrainFacts(
                    plan.update_name,
                    frozenset(op.get_name() for op in plan.post_loop_accesses)
                    if plan.collective is not None
                    else frozenset(),
                )
                for name, plan in self.drain_plans.items()
            },
        )
        clone_inputs = (
            {} if self.division_is_fixed else input_clone_in_place_inputs(graph)
        )
        for name, info in self.mem_usage.items():
            uses = self.lifetimes.get(name, [])
            bar = untiled_residency_bar(name, uses, self.output_names)
            facts.buffers[name] = BufferFacts(
                tick=tick_of[name],
                uses=tuple(uses),
                read_names=tuple(info["op_inputs"]),
                size=info["size"],
                size_per_core=info["size_per_core"],
                lx_view=self.lx_views.get(name),
                start_override=self.starts.get(name),
                end_override=self.ends.get(name),
                drain_held=name in held,
                residency_reason=reasons[name],
                tiled_residency_reason=(
                    reasons[name]
                    if bar is None or self.division_is_fixed
                    else self._reason(name, tileable=True)
                ),
                untiled_bar=bar,
                in_place_parents=tuple(in_place.get(name, ())),
                in_place_input_clones=clone_inputs.get(name, ()),
            )
        for name in graph.graph_input_names:
            uses = self.lifetimes.get(name, [])
            layout = getattr(graph.try_get_buffer(name), "layout", None)
            device_layout = getattr(layout, "device_layout", None)
            facts.buffers[name] = BufferFacts(
                uses=tuple(uses),
                size=-1
                if device_layout is None
                else get_device_size_in_bytes(device_layout),
                size_per_core=self.input_footprint(name)
                if self.division_is_fixed and uses
                else -1,
                lx_view=self.lx_views.get(name),
                start_override=self.starts.get(name),
                end_override=self.ends.get(name),
                residency_reason=self.input_reason(name),
            )
        return facts


def read_solve_facts(
    lowering: GraphLowering,
    *,
    division_is_fixed: bool,
    options: SolveReadOptions,
    drain_plans: Mapping[str, DrainPlan],
) -> SolveFacts:
    """Read what the solve needs of every buffer from the lowering, once."""
    return _Reader(lowering, division_is_fixed, options, drain_plans).read()
