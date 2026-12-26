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

"""Which buffers may reside in LX, and why the others may not."""

from collections.abc import Collection, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from functools import cached_property
from typing import (
    Any,
    cast,
    Optional,
)

import sympy
from torch._inductor.ir import (
    ComputedBuffer,
    MutationLayoutSHOULDREMOVE,
    Operation,
    ReinterpretView,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    concretize_expr,
    indirect_info_from_op,
    op_read_writes,
    _per_core_view_on_buf,
    is_topk,
    op_short_name,
)
from torch_spyre._inductor.scratchpad.residency_rules import buffer_residency_reason
from torch_spyre._inductor.scratchpad.utils import (
    clone_at_graph_boundaries,
    get_op_pointwise_inputs,
    buffer_not_read_in_full,
    is_empty_tiled_layout,
    get_ncores_for_buffers,
    _is_tiled_advancing,
    _is_read_advancing_anywhere,
    _get_buffer_user_deps,
    _would_produce_lx_back_gap,
    OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE,
)
from torch_spyre._inductor.scratchpad.graph_editor import (
    GraphEditor,
)
from torch_spyre._inductor.scratchpad.boundary_clones import (
    _collective_accesses_buffer,
    _extern_kernel_in_live_range,
    _multi_output_extern_kernel_in_live_range,
)
from torch_spyre._inductor.ir import FixedTiledLayout

from torch_spyre._inductor import config
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_node import (
    all_ops,
    flat_view,
    is_loop_carry_storage as _is_loop_carry_storage,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.padding import is_restickify_op
from torch_spyre._inductor.scratchpad.lx_relayout import (
    prefix_lx_gather_source,
    local_lx_subrange_source,
)
from torch_spyre._inductor.optimizer.carries import mutation_target_names


logger = get_inductor_logger("scratchpad.allocator")


_TOPK_LX_SCAN_LIMIT = 1024


def _is_long_topk(op: Any) -> bool:
    """True for a topk scanning at least ``_TOPK_LX_SCAN_LIMIT`` elements."""
    if not is_topk(op):
        return False
    scanned = concretize_expr(sympy.Mul(*op.data.get_reduction_size()))
    return scanned >= _TOPK_LX_SCAN_LIMIT


def _op_output_good_for_lx_reuse(op: Any) -> bool:
    if not isinstance(op, ComputedBuffer):
        return False
    if isinstance(op.layout, MutationLayoutSHOULDREMOVE):
        return False
    # A CPU-resident ComputedBuffer has a plain FixedLayout
    # with no device_layout and can never be LX-pinned.
    if not isinstance(op.layout, FixedTiledLayout):
        return False
    if _is_long_topk(op):
        # TODO(#6652): a topk output kept in LX can be wrong once the topk
        # scans 1024 or more elements; drop this guard when that is fixed.
        return False
    return (
        _is_loop_carry_storage(op)
        or config.allow_all_ops_in_lx_planning
        or op_short_name(op) not in OP_OUTPUT_NOT_GOOD_FOR_LX_REUSE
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
    drain_plans: Collection[str]
    tileable: bool
    # The reads residency would serve (``served_reads_by_buffer``).
    served_reads: int
    _loop_carry: bool = False

    def op_allowed(self) -> Optional[str]:
        if self.op is None or not _op_output_good_for_lx_reuse(self.op):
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
            return _restickify_barrier(self.graph, self.name, self.uses)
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
        if _is_index_or_indirectly_accessed(self.graph, self.name, self.uses, self.op):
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
            and not self.division_is_fixed
            and config.lx_solver_relayout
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
            return untiled_residency_bar(
                self.name,
                served_reads=self.served_reads,
                graph_output_names=self.graph_output_names,
            )
        return None

    def back_gap(self) -> Optional[str]:
        if _would_produce_lx_back_gap(self.graph, self.name, self.uses):
            return "lx back gap"
        return None


def _output_residency_reason(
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
    drain_plans: Collection[str] = (),
    tileable: bool = False,
    served_reads: int,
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
        division_is_fixed: True for a greedy placement routine, which
            places each op's committed core division, so a mismatch between
            a buffer's users is fatal. False for the graph build, where the
            solver chooses the division and its slicing gate decides instead.
        buf_user_deps: every buffer's ``(op, dep)`` users, from
            :func:`_get_buffer_user_deps`, for the read-side advancing check.
        tileable: the solve may tile ``name``'s op, which skips the
            :func:`untiled_residency_bar` checks; the solver applies them.
        served_reads: the reads residency would serve ``name``
            (:func:`served_reads_by_buffer`).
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
            drain_plans,
            tileable,
            served_reads,
        )
    )


def untiled_residency_bar(
    name: str, *, served_reads: int, graph_output_names: set[str]
) -> Optional[str]:
    """Why ``name`` cannot reside while its op is untiled, among the reasons
    a tiling removes: a tiled op is always read from LX (by a consumer in
    its nest, or by the copy that drains each tile into the full buffer),
    and a tiled graph output hands the boundary to that full buffer."""
    if name in graph_output_names and not clone_at_graph_boundaries():
        # The value must land back in HBM.
        return "graph output (no clone)"
    if served_reads == 0:
        # Only the producer's write touches it, so residency saves nothing.
        return "no consumer reads it from LX"
    return None


def input_residency_reason(
    graph: GraphLowering,
    name: str,
    uses: list[int],
    *,
    served_reads: int,
    partial_lx_reads: AbstractSet[str],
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
    it saves nothing -- which ``served_reads`` (:func:`served_reads_by_buffer`,
    clone-in excluded) states directly. A read inside a loop that re-reads
    the same data every trip is served on every trip.

    An input the graph writes in place is refused: the write lands in HBM, so
    the clone would be stale for every later read.

    ``ncores``/``ncores_reasons`` are consulted only for a greedy placement
    routine (``division_is_fixed``); the graph build defers the core
    division to the solver and passes neither.  ``span`` is the input's
    :meth:`LoopProgram.live_interval`, which the extern-kernel check spans.
    """
    if not clone_at_graph_boundaries():
        return "graph input (no clone)"
    if name in mutated_buffers:
        return "mutation target"
    if is_empty_tiled_layout(getattr(graph.try_get_buffer(name), "layout", None)):
        return "empty tensor"
    if served_reads == 0:
        return "no consumer reads it from LX"
    if _is_index_or_indirectly_accessed(graph, name, uses, None):
        return "index tensor or indirectly accessed"
    # See the matching comment in _output_residency_reason: kept behind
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
    # TODO(#7370): one full-read rule for the gate and the post-solve judge.
    # Until then the judge's rule (``partial_lx_reads``) also refuses an
    # input that only the served count admits; an input the flat count
    # admits is judged as before, so the co-optimizing path, which counts
    # flat (#7373), is unchanged.
    # The flat count serves no read (one use) here, so only the served
    # count, which passed above, admits this input.
    if name in partial_lx_reads and len(uses) <= 1:
        return "partial/offset read"
    if _read_after_mutation(graph, name, uses):
        return "read after in-place mutation"
    if division_is_fixed:
        # See the matching comment in _output_residency_reason: in the
        # graph build this is redundant with (and less accurate than) the
        # solver's own per-candidate residency gate.
        restickify = _restickify_barrier(graph, name, uses)
        if restickify is not None:
            return restickify
    if division_is_fixed and (ncores or {}).get(name, -1) < 0:
        reason = (ncores_reasons or {}).get(name, "core div mismatch")
        return f"core div mismatch: {reason}"
    if _would_produce_lx_back_gap(graph, name, uses):
        return "lx back gap"
    return None


def _read_after_mutation(graph: GraphLowering, name: str, uses: list[int]) -> bool:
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


def _is_index_or_indirectly_accessed(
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


def residency_reasons(
    graph: GraphLowering,
    names: "list[str] | set[str]",
    *,
    division_is_fixed: bool,
    uses_by_buffer: dict[str, list[int]],
    served_reads: Mapping[str, int],
    program: LoopProgram,
    ncores: Optional[dict[str, int]] = None,
    ncores_reasons: Optional[dict[str, str]] = None,
    drain_plans: Collection[str] = (),
    tileable: Collection[str] = (),
) -> dict[str, Optional[str]]:
    """:func:`_output_residency_reason` over ``names``, as ``name -> reason``.

    Computes the graph-wide facts the per-buffer check needs once, here, and
    passes them down -- there is no shared context object.
    ``uses_by_buffer`` is the caller's (both callers have it) and ``ncores``
    is accepted so a caller that already has it skips recomputing; ``ncores``
    is built only for a greedy placement routine, since the solver's slicing gate
    decides core division and ``_output_residency_reason`` skips that check
    when ``division_is_fixed`` is False.  The flat uses (``uses_by_buffer``)
    feed the indirect-access and back-gap checks, ``served_reads``
    (:func:`served_reads_by_buffer` of the same program) the read count; each
    buffer's span for the extern-kernel checks is
    ``program.live_interval(name)``.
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
        name: _output_residency_reason(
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
            drain_plans=drain_plans,
            tileable=name in tileable,
            served_reads=served_reads.get(name, 0),
        )
        for name in names
    }


def op_inputs_good_for_lx_inplace(op: Any) -> list[str]:
    # An op with no FX origin target (one a pass built) is never reused in
    # place. The index check below is what proves a reuse safe; this guard
    # only keeps such ops out until their reuse is tested.
    if getattr(getattr(op, "origin_node", None), "target", None) is None:
        return []
    # A pointwise ATen target can consume a transposed/broadcast view after
    # lowering. Its tag does not prove element-for-element storage reuse.
    return get_op_pointwise_inputs(op)


def _restickify_barrier(
    graph: GraphLowering,
    name: str,
    uses: Sequence[int],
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

    Only a greedy placement routine (``division_is_fixed=True``) calls
    this: it has one committed division per op and no other mechanism to
    catch a cross-core restickify read. The graph build skips it -- the solver's
    own per-candidate residency gate (``parent_matches`` /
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
    if all(_restickify_read_is_core_local(graph, name, reader) for reader in readers):
        return None
    return "read by restickify (local-read proof failed)"


def _restickify_read_is_core_local(
    graph: GraphLowering,
    name: str,
    reader: Operation,
) -> bool:
    """Whether ``reader`` consumes exactly ``name``'s same-core slice.

    The proof compares complete physical owner maps.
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
