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

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Optional, cast

import sympy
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
from torch_spyre._inductor.loop_node import all_ops, flat_view, is_loop_carry_storage
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.optimizer.solve_facts import (
    BufferFacts,
    SolveFacts,
    SolveReadOptions,
)
from torch_spyre._inductor.padding import is_restickify_op
from torch_spyre._inductor.pass_utils import (
    _per_core_view_on_buf,
    concretize_expr,
    indirect_info_from_op,
    is_topk,
    op_read_writes,
    op_short_name,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    DrainPlan,
    validated_drain_plans,
    _collective_accesses_buffer,
    _extern_kernel_in_live_range,
    _multi_output_extern_kernel_in_live_range,
)
from torch_spyre._inductor.scratchpad.coarse_tiling import _symbolic_extent_reason
from torch_spyre._inductor.scratchpad.graph_editor import (
    GraphEditor,
    input_clone_view_failure,
    preview_input_clone,
)
from torch_spyre._inductor.scratchpad.lx_relayout import (
    LXRelayoutPlan,
    local_lx_subrange_source,
    prefix_lx_gather_source,
)
from torch_spyre._inductor.scratchpad.residency_rules import buffer_residency_reason
from torch_spyre._inductor.scratchpad.utils import (
    OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE,
    _is_read_advancing_anywhere,
    _is_tiled_advancing,
    _get_buffer_user_deps,
    _would_produce_lx_back_gap,
    buffer_lifetimes,
    buffer_not_read_in_full,
    clone_at_graph_boundaries,
    get_buffer_users,
    get_ncores_for_buffers,
    get_op_pointwise_inputs,
    is_empty_tiled_layout,
    liveness,
    mem_usage_by_buf,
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
        index_names = indirect_info_from_op(consumer).names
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
    own per-candidate residency gate (``read_division_pairs`` /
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
    ``read_solve_facts`` (placement path) and
    ``joint_in_place_candidates`` / ``_build_cd_bound_buffers``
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


def input_clone_in_place_inputs(graph: GraphLowering) -> dict[str, tuple[str, ...]]:
    """Each op's graph inputs it reads pointwise, in the device layout it writes: the
    division-invariant part of taking the slot of an input's clone in place. Multi-
    output ops carry no single device layout and take no slot."""
    graph_inputs = set(graph.graph_input_names)
    inputs: dict[str, tuple[str, ...]] = {}
    for op in all_ops(graph.operations):
        out_layout = graph.get_buffer(op.get_name()).layout
        if not hasattr(out_layout, "device_layout"):
            continue
        inputs[op.get_name()] = tuple(
            name
            for name in op_inputs_good_for_lx_inplace(op)
            if name in graph_inputs
            and hasattr(graph.get_buffer(name).layout, "device_layout")
            and graph.get_buffer(name).layout.device_layout == out_layout.device_layout
        )
    return inputs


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


@dataclass
class _BufferResidencyChecks:
    """Facts for one synchronous residency check, before any graph edit.

    Cached facts belong to this call only. Later solver passes create a new
    adapter; they must not reuse it after changing graph or layout metadata.
    """

    graph: GraphLowering
    name: str
    uses: list[int]
    # The program's live interval: what the extern checks span.
    span: tuple[int, int] | None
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
        self._loop_carry = not self.division_is_fixed and is_loop_carry_storage(self.op)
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
            self.graph, self.span
        ):
            return "extern kernel user or live across extern kernel"
        return None

    def multi_output_extern(self) -> Optional[str]:
        if (
            config.enable_lx_context_switching
            and _multi_output_extern_kernel_in_live_range(self.graph, self.span)
        ):
            return "live across multi-output extern kernel"
        return None

    def collective(self) -> Optional[str]:
        if config.enable_lx_context_switching and _collective_accesses_buffer(
            self.graph, self.uses
        ):
            return "read by a collective"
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
    span: tuple[int, int] | None,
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
    ``graph_output_names``, ``ncores`` ...) are computed once per solve by
    :func:`residency_reasons` and passed in, so this stays O(1) in the graph.

    Args:
        graph: The lowered graph.
        name: Buffer name (an op name -- graph inputs go through
            :func:`input_residency_reason`).
        uses: ``name``'s liveness (the op indices where it is accessed).
        op: ``name``'s producing op, or ``None`` if it has none.
        span: ``name``'s :meth:`LoopProgram.live_interval`, which the
            extern-kernel checks span.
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
            span,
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
    span: tuple[int, int] | None,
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
    it saves nothing -- which ``_read_count`` (first use excluded) states
    directly.

    An input the graph writes in place is refused: the write lands in HBM, so
    the clone would be stale for every later read.

    ``ncores``/``ncores_reasons`` are consulted only on the placement path
    (``division_is_fixed``); the joint path defers the core division to the
    solver and passes neither.  ``span`` is the input's
    :meth:`LoopProgram.live_interval`, which the extern-kernel check spans.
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
    # See the matching comment in residency_reason: kept behind
    # config.enable_lx_context_switching rather than deleted, so the
    # PR3683 guard and LxContextSwitchingPass's dump/restore can be
    # compared during rollout.
    if not config.enable_lx_context_switching and _extern_kernel_in_live_range(
        graph, span
    ):
        return "extern kernel user or live across extern kernel"
    if not GraphEditor.all_uses_are_rewritable(graph, uses):
        return "use is not rewritable to the clone"
    if buffer_not_read_in_full(graph, name):
        return "partial/offset read"
    if read_after_mutation(graph, name, uses):
        return "read after in-place mutation"
    if division_is_fixed:
        # See the matching comment in residency_reason: on the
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


def residency_reasons(
    graph: GraphLowering,
    names: "list[str] | set[str]",
    *,
    division_is_fixed: bool,
    uses_by_buffer: dict[str, list[int]],
    program: LoopProgram,
    ncores: Optional[dict[str, int]] = None,
    ncores_reasons: Optional[dict[str, str]] = None,
    planned_lx_buffers: frozenset[str] = frozenset(),
    lx_relayout_plans: Sequence[LXRelayoutPlan] = (),
    drain_plans: Collection[str] = (),
    tileable: Collection[str] = (),
    decides_lx_relayouts: bool = False,
) -> dict[str, Optional[str]]:
    """:func:`residency_reason` over ``names``, as ``name -> reason``.

    Computes the graph-wide facts the per-buffer check needs once, here, and
    passes them down -- there is no shared context object.
    ``uses_by_buffer`` is the caller's (both callers have it) and ``ncores``
    is accepted so a caller that already has it skips recomputing; ``ncores``
    is built only on the placement path, since the joint path's slicing gate
    decides core division and ``residency_reason`` skips that check
    when ``division_is_fixed`` is False.  The flat uses (``uses_by_buffer``)
    feed the read-count, indirect-access and back-gap checks; each buffer's
    span for the extern-kernel checks is ``program.live_interval(name)``.
    """
    op_by_name = {op.name: op for op in all_ops(graph.operations)}
    mutated_buffers = mutation_target_names(graph)
    graph_output_names = set(graph.get_output_names())
    reinterpret_output_names = {
        go.get_name()
        for go in graph.graph_outputs
        if isinstance(go, ReinterpretView)
        or isinstance(getattr(go, "data", None), ReinterpretView)
    }
    if division_is_fixed and ncores is None:
        ncores, ncores_reasons, _ = get_ncores_for_buffers(graph)
    ncores = ncores or {}
    ncores_reasons = ncores_reasons or {}
    buf_user_deps = _get_buffer_user_deps(graph)
    return {
        name: residency_reason(
            graph,
            name,
            uses_by_buffer.get(name, []),
            op_by_name.get(name),
            span=program.live_interval(name),
            mutated_buffers=mutated_buffers,
            graph_output_names=graph_output_names,
            reinterpret_output_names=reinterpret_output_names,
            ncores=ncores,
            ncores_reasons=ncores_reasons,
            division_is_fixed=division_is_fixed,
            buf_user_deps=buf_user_deps,
            planned_lx_buffers=planned_lx_buffers,
            lx_relayout_plans=lx_relayout_plans,
            drain_plans=drain_plans,
            tileable=name in tileable,
            decides_lx_relayouts=decides_lx_relayouts,
        )
        for name in names
    }


def placement_in_place_candidates(
    graph: GraphLowering,
    mem_usage: dict,
    uses_by_buffer: dict[str, list[int]],
    reasons: dict[str, Optional[str]],
    live_ranges: Mapping[str, tuple[int, int]],
) -> dict[str, list[str]]:
    """In-place reuse candidates: ``buf -> [inputs whose slot it may take]``.

    Only buffers that may actually reside are considered on either side of
    the pair. A barred buffer has no LX slot to hand over or inherit, so
    pairing with one is meaningless -- and it would let two unsized (-1)
    sentinels match each other on size.
    """
    allow_inplace: dict[str, list[str]] = {}
    in_place_allowed = {
        op.name: op_inputs_good_for_lx_inplace(op) for op in all_ops(graph.operations)
    }
    for buf_name, info in mem_usage.items():
        allow_inplace[buf_name] = []
        if not in_place_allowed.get(buf_name):
            continue
        if reasons.get(buf_name) is not None or not uses_by_buffer.get(buf_name):
            continue
        out_start = handoff_child_start(buf_name, live_ranges)
        out_ten_layout = graph.get_buffer(buf_name).get_layout().device_layout
        out_size = info["size_per_core"]
        for input_buf in info["op_inputs"]:
            if input_buf not in mem_usage or not uses_by_buffer[input_buf]:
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
                parent_end=handoff_parent_end(input_buf, live_ranges),
                child_core_div_mismatch=info["core_div_mismatch"],
            ):
                allow_inplace[buf_name].append(input_buf)
    return allow_inplace


def read_solve_facts(
    graph: GraphLowering, options: SolveReadOptions, *, division_is_fixed: bool
) -> SolveFacts:
    """Read what the solve needs of every buffer from the lowering, once.

    With ``division_is_fixed`` the committed work divisions are read as they stand: a
    mismatch between a buffer's users bars it. Otherwise the solve chooses each
    division, so only what holds under every division is read.
    """
    if division_is_fixed:
        return _read_placement_facts(graph, options)
    return _read_joint_facts(graph, options)


def _read_placement_facts(
    graph: GraphLowering, options: SolveReadOptions
) -> SolveFacts:
    program = options.program
    plans = options.lx_relayout_plans
    program.check_current(graph, where="read_solve_facts")
    uses_by_buffer = liveness(program)
    live_ranges = buffer_lifetimes(program)
    ncores, ncores_reasons, lx_views = get_ncores_for_buffers(graph)
    mem_usage = mem_usage_by_buf(graph)
    for plan in plans:
        name = plan.source_name
        if name not in mem_usage:
            continue
        ncores[name] = plan.source_view.num_cores or plan.num_cores
        ncores_reasons.pop(name, None)
        lx_views[name] = plan.source_view
        # Only sources exist in the graph here. Each private destination
        # receives its own view and bound in append_lx_relayout_destinations.
        # Shared sources keep the largest packed footprint; ordinary buffers
        # keep mem_usage_by_buf's equal-share size unchanged.
        mem_usage[name]["size_per_core"] = max(
            mem_usage[name]["size_per_core"], plan.source_footprint_bytes
        )
        mem_usage[name]["core_div_mismatch"] = False

    # Divisions are already committed on this path, so a core-division
    # mismatch between a buffer's users is fatal and is checked here.
    reasons = residency_reasons(
        graph,
        list(mem_usage),
        division_is_fixed=True,
        uses_by_buffer=uses_by_buffer,
        program=program,
        ncores=ncores,
        ncores_reasons=ncores_reasons,
        planned_lx_buffers=planned_lx_buffer_names(plans),
        lx_relayout_plans=plans,
        decides_lx_relayouts=options.decides_lx_relayouts,
    )
    in_place = placement_in_place_candidates(
        graph, mem_usage, uses_by_buffer, reasons, live_ranges
    )

    operations = list(all_ops(graph.operations))
    mutated_buffers = mutation_target_names(graph)
    buffer_users: Optional[dict[str, list[Operation]]] = None
    input_facts: dict[str, BufferFacts] = {}
    for input_name in graph.graph_input_names:
        uses = uses_by_buffer.get(input_name, [])
        if not uses:
            continue
        reason = input_residency_reason(
            graph,
            input_name,
            uses,
            span=program.live_interval(input_name),
            mutated_buffers=mutated_buffers,
            ncores=ncores,
            ncores_reasons=ncores_reasons,
            division_is_fixed=True,
        )
        if reason is None:
            # The readers accept the view; can the clone, over its own shape?
            buffer_users = buffer_users or get_buffer_users(graph)
            failure = input_clone_view_failure(
                preview_input_clone(
                    graph, graph.get_buffer(input_name), buffer_users[input_name]
                ),
                lx_views[input_name],
            )
            if failure is not None:
                reason = f"clone ownership: {failure}"
        clone_size = input_footprint(graph, input_name, ncores)
        input_facts[input_name] = BufferFacts(
            uses=tuple(uses),
            lifetime=live_ranges[input_name],
            size_per_core=clone_size,
            lx_view=lx_views.get(input_name),
            residency_reason=reason,
        )

        # Reverse-parent edge (issue #3212): let the input clone's last consumer
        # reuse the clone's LX slot in place. The op at the clone's last-use tick
        # both reads the clone and writes its own output, so the
        # single-handoff-tick invariant holds for that consumer alone (enforced
        # by ``inplace_edge_ok``'s ``parent_end == child_start`` check). Only
        # when the clone can actually reside (``reason is None``) and the
        # consumer is a built candidate with matching per-core size, device
        # layout, a pointwise producer, and no core-division mismatch is there
        # anything safe to merge.
        if reason is not None:
            continue
        consumer_op = operations[uses[-1]]
        consumer = consumer_op.name
        if (
            consumer not in mem_usage
            or not uses_by_buffer.get(consumer)
            or input_name in in_place[consumer]
        ):
            continue
        # A multi-output op (e.g. max/aminmax) carries a MultiOutputLayout with no
        # single ``device_layout``, so it cannot alias one input clone in place.
        consumer_layout = graph.get_buffer(consumer).get_layout()
        input_layout = graph.get_buffer(input_name).layout
        if not hasattr(consumer_layout, "device_layout") or not hasattr(
            input_layout, "device_layout"
        ):
            continue
        if inplace_edge_ok(
            child_pointwise_inputs=op_inputs_good_for_lx_inplace(consumer_op),
            parent_name=input_name,
            child_size_per_core=max(0, mem_usage[consumer]["size_per_core"]),
            parent_size_per_core=clone_size,
            child_device_layout=consumer_layout.device_layout,
            parent_device_layout=input_layout.device_layout,
            child_start=handoff_child_start(consumer, live_ranges),
            parent_end=handoff_parent_end(input_name, live_ranges),
            child_core_div_mismatch=mem_usage[consumer]["core_div_mismatch"],
        ):
            in_place[consumer].append(input_name)

    facts = SolveFacts()
    for tick, op in enumerate(operations):
        name = op.name
        info = mem_usage[name]
        facts.buffers[name] = BufferFacts(
            tick=tick,
            uses=tuple(uses_by_buffer.get(name, ())),
            lifetime=live_ranges.get(name),
            size_per_core=info["size_per_core"],
            lx_view=lx_views.get(name),
            residency_reason=reasons.get(name),
            in_place_parents=tuple(in_place.get(name, ())),
        )
    facts.buffers.update(input_facts)
    return facts


def joint_in_place_candidates(
    graph: GraphLowering,
    mem_usage: dict,
    uses_by_buffer: dict[str, list[int]],
    live_ranges: Mapping[str, tuple[int, int]],
) -> dict[str, list[str]]:
    """In-place candidates for a solve that chooses the division: keep only the
    *division-invariant* preconditions here and defer the division-dependent ones to
    the solver.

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
        op.name: op_inputs_good_for_lx_inplace(op) for op in all_ops(graph.operations)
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
        out_start = handoff_child_start(buf_name, live_ranges)
        out_ten_layout = out_layout.device_layout
        for input_buf in info["op_inputs"]:
            # Graph inputs / constants appear in ``op_inputs`` but are not solver
            # buffers, so they can't be in-place aliasing parents (the solver's
            # ``_check_in_place_relationships`` would fail to resolve them).
            if input_buf not in mem_usage or not uses_by_buffer[input_buf]:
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
                parent_end=handoff_parent_end(input_buf, live_ranges),
                division_invariant=True,
            ):
                allow_inplace[buf_name].append(input_buf)
    return allow_inplace


def extend_drained_lifetimes(
    live_ranges: dict[str, tuple[int, int]],
    drain_plans: Mapping[str, DrainPlan],
    graph_end: int,
) -> None:
    """Extend each graph-output drain storage's lifetime to the graph exit, in place.

    All solver intervals are pre-insertion indices and ``graph_end =
    len(graph.operations)`` is the exclusive end every pre-insertion op lies
    before.  Extending a storage's end to ``graph_end`` means no solver buffer
    can share its address after its birth (a sharer would have to be dead
    strictly before the fill), which is what makes the post-solve drain read
    safe regardless of where the scheduler eventually places it.  This only
    removes reuse; it adds no unpriced occupancy and no cost term.

    A collective drain is not extended: the collective reads the storage, so
    the storage already lives until the collective, which must run after the
    drain it reads.  Extending it would hold every layer's carry in LX to the
    graph exit.
    """

    for planned_name, plan in drain_plans.items():
        if plan.collective is not None or planned_name not in live_ranges:
            continue
        start, end = live_ranges[planned_name]
        live_ranges[planned_name] = (start, max(end, graph_end))


def _read_joint_facts(graph: GraphLowering, options: SolveReadOptions) -> SolveFacts:
    program = options.program
    program.check_current(graph, where="read_solve_facts")
    uses_by_buffer = liveness(program)
    live_ranges = buffer_lifetimes(program)
    mem_usage = mem_usage_by_buf(graph)
    # Validated once, here: the residency gate and the lifetime extension must
    # consume the same plans, and re-deriving them after the solve could disagree
    # with what residency admitted.
    drain_plans = validated_drain_plans(graph, division_is_fixed=False, program=program)
    names = list(mem_usage)
    # The only ops a menu may tile: enumeration refuses an op with a symbolic extent.
    # The tiled verdict of any other op is never asked for, and its back-gap check
    # would need the extents as ints.
    tileable = {
        op.name
        for op in all_ops(graph.operations)
        if isinstance(op, ComputedBuffer) and _symbolic_extent_reason(op) is None
    }

    # Every buffer is handed to the solver so it participates in the slicing match,
    # but participation is not residency. This allocator *chooses* each op's core
    # division, so pre-rejecting a buffer whose users disagree under the
    # upstream-committed division would be premature: the solver's
    # ``cd_parent_matches`` slicing gate decides that instead.
    def reasons(names: list[str], tileable: Collection[str]) -> dict[str, str | None]:
        return residency_reasons(
            graph,
            names,
            division_is_fixed=False,
            uses_by_buffer=uses_by_buffer,
            program=program,
            drain_plans=drain_plans,
            tileable=tileable,
            decides_lx_relayouts=options.decides_lx_relayouts,
        )

    # A tiled op only skips the untiled-residency bar, so its verdict differs from
    # the untiled one only where that one refuses: ask again for those alone. The
    # back-gap check under each verdict builds the op's iteration space.
    untiled = reasons(names, ())
    again = [name for name in names if untiled[name] is not None and name in tileable]
    verdicts = {False: untiled, True: {**untiled, **reasons(again, tileable)}}
    in_place = joint_in_place_candidates(graph, mem_usage, uses_by_buffer, live_ranges)

    # A planned drain is a new post-solve op that reads the carry storage after the
    # loop, so a graph-output storage must stay live to the graph exit. This is
    # inside the solve, so the extension only removes reuse and stays priced: it
    # adds no cost term and no capacity.
    if drain_plans:
        extend_drained_lifetimes(live_ranges, drain_plans, len(graph.operations))
    output_names = frozenset(graph.get_output_names())
    facts = SolveFacts(drain_plans=drain_plans, output_names=output_names)
    clone_inputs = (
        input_clone_in_place_inputs(graph) if clone_at_graph_boundaries() else {}
    )
    for tick, op in enumerate(all_ops(graph.operations)):
        name = op.name
        uses = uses_by_buffer[name]
        facts.buffers[name] = BufferFacts(
            tick=tick,
            uses=tuple(uses),
            lifetime=live_ranges[name],
            size=mem_usage[name]["size"],
            read_names=tuple(mem_usage[name]["op_inputs"]),
            residency_reason=verdicts[False][name],
            tiled_residency_reason=verdicts[True][name],
            in_place_parents=tuple(in_place[name]),
            untiled_bar=untiled_residency_bar(name, uses, set(output_names)),
            in_place_input_clones=clone_inputs.get(name, ()),
        )
    if clone_at_graph_boundaries():
        mutated_buffers = mutation_target_names(graph)
        for name in graph.graph_input_names:
            uses = uses_by_buffer.get(name, [])
            reason = input_residency_reason(
                graph,
                name,
                uses,
                span=program.live_interval(name),
                mutated_buffers=mutated_buffers,
                division_is_fixed=False,
            )
            facts.buffers[name] = BufferFacts(
                uses=tuple(uses),
                lifetime=live_ranges.get(name),
                size=-1
                if reason is not None
                else get_device_size_in_bytes(
                    graph.get_buffer(name).layout.device_layout
                ),
                residency_reason=reason,
            )
    return facts
