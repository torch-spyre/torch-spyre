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

from collections.abc import Collection, Mapping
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
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.pass_utils import (
    concretize_expr,
    indirect_info_from_op,
    is_topk,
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
    buffer_lifetimes,
    clone_at_graph_boundaries,
    get_op_pointwise_inputs,
    is_empty_tiled_layout,
    liveness,
    mem_usage_by_buf,
)
from torch_spyre._inductor.scratchpad.utils import (
    is_loop_carry_storage as _is_loop_carry_storage,
)


def loop_widenings(program: LoopProgram) -> tuple[dict[str, int], dict[str, int]]:
    """Where each buffer's lifetime (:func:`buffer_lifetimes`) reaches past its
    flat uses, as ``(starts, ends)``: ``starts[name]`` is the lifetime's first
    slot where it is before the first use, and ``ends[name]`` its exclusive end
    where it is after the last use.  A loop widens a lifetime so: a value born
    outside a loop and read inside it stays alive through that loop (the back
    edge), a carry through its own loop, and a write that advances through the
    loop it advances in.  Call ``program.check_current(graph, ...)`` first where
    the graph may have changed since the program was built."""
    starts: dict[str, int] = {}
    ends: dict[str, int] = {}
    for name, (start, end) in buffer_lifetimes(program).items():
        uses = program.uses(name)
        if start < uses[0]:
            starts[name] = start
        if end > uses[-1] + 1:
            ends[name] = end
    return starts, ends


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


_TOPK_LX_SCAN_LIMIT = 1024


def _is_long_topk(op: Any) -> bool:
    """True for a topk scanning at least ``_TOPK_LX_SCAN_LIMIT`` elements."""
    if not is_topk(op):
        return False
    scanned = concretize_expr(sympy.Mul(*op.data.get_reduction_size()))
    return scanned >= _TOPK_LX_SCAN_LIMIT


def op_output_good_for_lx_reuse(op: Any) -> bool:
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


def inplace_edge_ok(
    *,
    child_pointwise_inputs: list[str],
    parent_name: str,
    child_device_layout: Any,
    parent_device_layout: Any,
    child_start: int,
    parent_end: int,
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
      live across a loop never qualifies.

    The per-core footprint and the core division depend on the division the solve
    chooses, so the solve matches them itself (``cd_parent_matches``).
    """
    return (
        parent_name in child_pointwise_inputs
        and child_device_layout == parent_device_layout
        and parent_end == child_start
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
    buf_user_deps: dict[str, list[tuple[Operation, MemoryDep]]]
    drain_plans: Collection[str]
    tileable: bool
    _loop_carry: bool = False

    def op_allowed(self) -> Optional[str]:
        if self.op is None or not op_output_good_for_lx_reuse(self.op):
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
        self._loop_carry = _is_loop_carry_storage(self.op)
        return "mutation target" if self.name in self.mutated_buffers else None

    def loop_carry(self) -> bool:
        return self._loop_carry

    def advancing(self) -> Optional[str]:
        if _is_tiled_advancing(self.op) or _is_read_advancing_anywhere(
            self.name, self.buf_user_deps
        ):
            return "tiled (advancing)"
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
    buf_user_deps: dict[str, list[tuple[Operation, MemoryDep]]],
    drain_plans: Collection[str] = (),
    tileable: bool = False,
) -> Optional[str]:
    """The first check ``name`` fails, or ``None`` if it clears them all.

    Order matters. The unsized and op-kind guards come first because
    everything below assumes a placeable ``ComputedBuffer``; the back-gap
    probe comes last because it touches ``device_layout`` and is the most
    expensive. The graph-wide facts (``mutated_buffers``,
    ``graph_output_names`` ...) are computed once per solve and
    passed in, so this stays O(1) in the graph.

    Args:
        graph: The lowered graph.
        name: Buffer name (an op name -- graph inputs go through
            :func:`input_residency_reason`).
        uses: ``name``'s liveness (the op indices where it is accessed).
        op: ``name``'s producing op, or ``None`` if it has none.
        span: ``name``'s :meth:`LoopProgram.live_interval`, which the
            extern-kernel checks span.
        buf_user_deps: every buffer's ``(op, dep)`` users, from
            :func:`_get_buffer_user_deps`, for the read-side advancing check.
        tileable: the solve may tile ``name``'s op, which skips the
            :func:`untiled_residency_bar` checks; the solver applies them.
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
            buf_user_deps,
            drain_plans,
            tileable,
        )
    )


def input_residency_reason(
    graph: GraphLowering,
    name: str,
    uses: list[int],
    *,
    span: tuple[int, int] | None,
    mutated_buffers: Collection[str],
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
        graph, span
    ):
        return "extern kernel user or live across extern kernel"
    if not GraphEditor.all_uses_are_rewritable(graph, uses):
        return "use is not rewritable to the clone"
    if buffer_not_read_in_full(graph, name):
        return "partial/offset read"
    if read_after_mutation(graph, name, uses):
        return "read after in-place mutation"
    if _would_produce_lx_back_gap(graph, name, uses):
        return "lx back gap"
    return None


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
            # The edge gate also applies the per-input pointwise-eligibility test
            # (``input_buf in in_place_allowed``): for pointwise-tagged ops that is
            # every read (a no-op), but for a non-tagged Pointwise op it drops an
            # input read at a different index than the output write -- which must
            # not be aliased over the output.
            if inplace_edge_ok(
                child_pointwise_inputs=in_place_allowed[buf_name],
                parent_name=input_buf,
                child_device_layout=out_ten_layout,
                parent_device_layout=in_ten_layout,
                child_start=out_start,
                parent_end=handoff_parent_end(
                    input_buf, lifetimes, lifetime_end_overrides
                ),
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
        options: SolveReadOptions,
        drain_plans: Mapping[str, DrainPlan],
        program: LoopProgram,
    ) -> None:
        self.lowering = lowering
        self.options = options
        self.drain_plans = drain_plans
        program.check_current(lowering, where="read_solve_facts")
        self.program = program
        self.lifetimes = liveness(program)
        self.starts, self.ends = loop_widenings(program)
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

    def _reason(self, name: str, *, tileable: bool) -> Optional[str]:
        return residency_reason(
            self.lowering,
            name,
            self.lifetimes.get(name, []),
            self.op_by_name.get(name),
            span=self.program.live_interval(name),
            mutated_buffers=self.mutated,
            graph_output_names=self.output_names,
            reinterpret_output_names=self.reinterpret_output_names,
            buf_user_deps=self.buf_user_deps,
            drain_plans=self.drain_plans,
            tileable=tileable,
        )

    def input_reason(self, name: str) -> Optional[str]:
        if name not in self._input_reasons:
            self._input_reasons[name] = input_residency_reason(
                self.lowering,
                name,
                self.lifetimes.get(name, []),
                span=self.program.live_interval(name),
                mutated_buffers=self.mutated,
            )
        return self._input_reasons[name]

    def read(self) -> SolveFacts:
        graph = self.lowering
        operations = graph.operations
        tick_of = {op.name: i for i, op in enumerate(operations)}
        reasons = {name: self._reason(name, tileable=False) for name in self.mem_usage}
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
        clone_inputs = input_clone_in_place_inputs(graph)
        for name, info in self.mem_usage.items():
            uses = self.lifetimes.get(name, [])
            bar = untiled_residency_bar(name, uses, self.output_names)
            facts.buffers[name] = BufferFacts(
                tick=tick_of[name],
                uses=tuple(uses),
                read_names=tuple(info["op_inputs"]),
                size=info["size"],
                start_override=self.starts.get(name),
                end_override=self.ends.get(name),
                drain_held=name in held,
                residency_reason=reasons[name],
                tiled_residency_reason=(
                    reasons[name] if bar is None else self._reason(name, tileable=True)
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
                start_override=self.starts.get(name),
                end_override=self.ends.get(name),
                residency_reason=self.input_reason(name),
            )
        return facts


def read_solve_facts(
    lowering: GraphLowering,
    *,
    options: SolveReadOptions,
    drain_plans: Mapping[str, DrainPlan],
    program: LoopProgram,
) -> SolveFacts:
    """Read what the solve needs of every buffer from the lowering, once."""
    return _Reader(lowering, options, drain_plans, program).read()
