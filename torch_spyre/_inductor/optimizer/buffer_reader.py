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
from torch_spyre._inductor.loop_node import all_ops, flat_view
from torch_spyre._inductor.loop_queries import LoopProgram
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
    _collective_accesses_buffer,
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
from torch_spyre._inductor.scratchpad.utils import (
    OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE,
    _is_read_advancing_anywhere,
    _is_tiled_advancing,
    _get_buffer_user_deps,
    _would_produce_lx_back_gap,
    buffer_not_read_in_full,
    clone_at_graph_boundaries,
    get_ncores_for_buffers,
    get_op_pointwise_inputs,
    is_empty_tiled_layout,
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
