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


"""Per-op core-division menus, read from the lowering for the optimization graph."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Optional

import sympy
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    Operation,
    Pointwise,
    Reduction,
    Scan,
)

from torch_spyre._inductor import config
from torch_spyre._inductor.constants import (
    BATCH_MATMUL_FP8_OP,
    KEEP_BY_INDEX_OP,
    MASK_BY_INDEX_OP,
    POOL_OPS,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_facts import is_looped
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.padding import is_restickify_op
from torch_spyre._inductor.pass_utils import (
    indirect_access_subs_from_op,
    is_cpu_host_buffer,
    op_read_writes,
    op_short_name,
)
from torch_spyre._inductor.read_copy_elision import ReadCopyElisionRecord
from torch_spyre._inductor.scratchpad.coarse_tiling import MAX_SEARCH_TILE_DEPTH
from torch_spyre._inductor.scratchpad.lx_relayout import core_domain_rejection
from torch_spyre._inductor.scratchpad.plan_solver import SolveError
from torch_spyre._inductor.scratchpad.sog.solve_facts import (
    DivisionMenu,
    DivisionOption,
)
from torch_spyre._inductor.scratchpad.sog.tiling import TileSpec
from torch_spyre._inductor.scratchpad.utils import (
    dep_has_constant_offset,
    ops_in_offset_mutation_component,
)
from torch_spyre._inductor.work_division import (
    build_residency_edge,
    divided_copy_of_deferred_op,
    deferred_work_division,
    enumerate_work_division_candidates,
    has_resolved_work_div_hint,
    hard_domain_violation,
    work_division_splits_are_legal,
    _core_division,
)

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivision

logger = get_inductor_logger("scratchpad.allocator")


def _is_windowed_pool(op: Operation) -> bool:
    """True for a windowed pool (avgpoolfwd) reduction op.

    Its output spatial split cannot be re-chosen by the joint solver without
    risking a mis-addressed per-core input; see the pin in ``_division_map``.
    """
    return (
        isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type in POOL_OPS
    )


def _is_indirect_access_op(op: Operation) -> bool:
    """True for a gather (``index``) or scatter (``index_put``) op.

    An indirect op accesses one operand through a runtime index
    (``IndirectAccess``): a gather reads ``src[idx]``, a scatter writes
    ``dest[idx]``. The work-division pass parallelizes these on the index-entry
    dim and never on the shared table/destination data dim (splitting the shared
    base is silently wrong). The joint solver does not preserve that split: a
    scatter's entry dim reaches ``_core_division`` as a reduction split (write
    coeff 0 through IndirectAccess) which the solver then avoids, and a gather's
    entry split is a plain tie the memory-only objective breaks toward a single
    core -- both drop the multicore entry-dim parallelism. Pin every indirect op
    to its fixed (work-division) division so co-optimization keeps the entry
    split, mirroring the keep_by_index pin. Correctness is unchanged either way
    (the shared data dim is never split); this restores the expected parallelism.
    """
    return isinstance(op, ComputedBuffer) and bool(indirect_access_subs_from_op(op))


def _reads_offset_slice(op: Operation) -> bool:
    """True for an op that reads an input at a constant (slice) offset.

    A sliced read -- ``exp(x[:, :, 32:96])`` reads its operand at index
    ``... + 32`` -- carries a non-zero constant term in the read index.
    Splitting the sliced dim across cores mis-addresses the per-core slice: the
    sliced dim is a non-stick device coordinate offset into a wider operand dim
    (``d2 + 32`` into a 128-wide dim in the restickified operand), so a per-core
    sub-range lands at a span the DSM read address cannot express -- silent ~44%
    error on ``exp(x[:, :, 32:96])`` over 128x192x256. The work-division pass
    picks a safe division for these ops (it never split the offset dim); the
    joint solver does, so pin the op to that fixed division, mirroring the
    keep_by_index pin. Correctness is unchanged (the fixed division is what the
    non-co-optimized path uses); only the offending split is removed. Blocking
    the offset dim alone is not enough -- it forces the solver onto a different
    unsafe split for a sliced reduction -- so the whole op is pinned. Indirect
    (data-dependent) offsets are handled by ``_is_indirect_access_op``.

    Shares ``dep_has_constant_offset`` with ``_writes_at_constant_offset``, the
    write-side detector behind ``ops_in_offset_mutation_component``: both ask the
    same question of a dep, so they must answer it the same way (in particular,
    per-core/coarse-tile shifts are symbolic and are not offsets).
    """
    if not isinstance(op, ComputedBuffer):
        return False
    return any(dep_has_constant_offset(dep) for dep in op_read_writes(op).reads)


def _fused_layout_group_ops(
    graph: GraphLowering, seed_reasons: dict[str, str]
) -> dict[str, str]:
    """Map each op in a fused layout group to the pin reason of its seed.

    ``seed_reasons`` maps a seed reduction type to the reason string reported
    when its group is pinned; every op in that seed's group inherits it.

    A group is one seed reduction plus the input producers it reads (one hop
    back) and the consumers of its output (one hop forward): the tightly coupled
    neighbours the work-division pass slices into a single mutually compatible
    per-core division. The joint solver, free to divide each op independently,
    can hand the group's members incompatible divisions and corrupt the shared
    per-core addressing/scheduling, so the caller pins the whole group to its
    fixed (work-division) division (except an fp8 consumer that
    :meth:`CoOptimizingAllocator._seed_aligned_division` aligns to its matmul).
    Two op kinds need this identical treatment:

    * ``keepbyindex`` / ``maskbyindex`` reproduce a fragile multi-stick search
      layout that its
      input restickifies and output clones carry too; an output clone splitting
      the search axis while the reduction keeps it whole drops the second search
      stick's kept values (silently wrong, ~2-3% of a 6x17x4x128 dim-3
      keep_by_index). Its own unsafe splits are separately blocked by
      ``sog.rules._keep_by_index_adjacent_unsplit``.
    * ``batchmatmulfp8`` fuses the fp8 quantize of its operands and the
      dequant/bias of its output into one SDSC bundle; leaving the matmul
      single-core-in-LX (``{}``) while its operands split aborts DeepTools L3
      scheduling (``distributeElemArrToTemporalLoops: Not enough elements to
      distribute``, a 4x128 @ 128x1024 fp8 scaled_mm). Only the fused neighbours
      need it -- the quantize chain feeding the operand producers is a separate
      bundle -- and a plain fp16 batchmatmul (no fused quantize) is not seeded.

    Both seeds are scanned in one pass, so adding a seed costs no extra graph
    walk.
    """
    seeds = [
        op
        for op in graph.operations
        if isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type in seed_reasons
    ]
    if not seeds:
        return {}
    # Reason per seed name, so producers and consumers inherit it below.
    reason_of_seed = {op.name: seed_reasons[op.data.reduction_type] for op in seeds}
    group: dict[str, str] = dict(reason_of_seed)
    # Producers of each seed's input buffers (restickifies / fp8 quantize).
    for seed in seeds:
        for dep in op_read_writes(seed).reads:
            if isinstance(dep, MemoryDep):
                group.setdefault(dep.name, reason_of_seed[seed.name])
    # Consumers of any seed output (output clones / dequant / bias-add).
    for op in graph.operations:
        if not isinstance(op, ComputedBuffer):
            continue
        for dep in op_read_writes(op).reads:
            if isinstance(dep, MemoryDep) and dep.name in reason_of_seed:
                group.setdefault(op.name, reason_of_seed[dep.name])
                break
    return group


def _fp8_matmul_consumer_seeds(graph: GraphLowering) -> dict[str, list[Operation]]:
    """Map each op that reads a ``batchmatmulfp8`` output to the seeds it reads.

    These are the one-hop consumers of :func:`_fused_layout_group_ops`'s fp8
    groups, minus any op whose own output an fp8 seed reads: that op is also an
    operand producer of that seed, and operand producers keep their pin.
    """
    seeds = {
        op.get_name(): op
        for op in graph.operations
        if isinstance(op, ComputedBuffer)
        and isinstance(op.data, Reduction)
        and op.data.reduction_type == BATCH_MATMUL_FP8_OP
    }
    if not seeds:
        return {}
    seed_inputs = {
        dep.name
        for seed in seeds.values()
        for dep in op_read_writes(seed).reads
        if isinstance(dep, MemoryDep)
    }
    result: dict[str, list[Operation]] = {}
    for op in graph.operations:
        if (
            not isinstance(op, ComputedBuffer)
            or op.get_name() in seeds
            or op.get_name() in seed_inputs
        ):
            continue
        read: dict[str, Operation] = {}
        for dep in op_read_writes(op).reads:
            if isinstance(dep, MemoryDep) and dep.name in seeds:
                read.setdefault(dep.name, seeds[dep.name])
        if read:
            result[op.get_name()] = list(read.values())
    return result


def _fixed_core_division(op: Operation) -> CoreDivision:
    """The op's committed symbol-keyed division, or a one-core division."""
    ownership = getattr(op, "iteration_space_ownership", None)
    return _core_division(op, ownership.work_slices if ownership is not None else {})


def _legal_fixed_division(
    op: Operation, fixed: list[CoreDivision], reason: str
) -> list[CoreDivision]:
    """Return upstream division when it satisfies hard constraints."""
    division = fixed[0]
    if not isinstance(op, ComputedBuffer) or _split_option_is_legal(
        op, division.splits
    ):
        logger.debug("keep upstream division for %s: %s", op.name, reason)
        return fixed
    raise Unsupported(_hard_domain_violation(op, division.splits, division, "fixed"))


def _split_option_is_legal(op: Operation, splits: dict[sympy.Symbol, int]) -> bool:
    """Return whether symbol-keyed splits satisfy hard domains."""
    return not isinstance(op, ComputedBuffer) or work_division_splits_are_legal(
        op, splits
    )


def _hard_domain_violation(
    op: Operation,
    splits: dict[sympy.Symbol, int],
    division: Optional[CoreDivision],
    split_kind: str = "chosen",
) -> str:
    """The ``Unsupported`` message for ``splits`` failing ``op``'s hard domains."""
    assert isinstance(op, ComputedBuffer), "only a ComputedBuffer has hard domains"
    described = (
        f"division {division.label}, tiling {division.tiling.label}, "
        if division is not None
        else ""
    )
    return hard_domain_violation(op, splits, described, split_kind)


def _op_read_span_is_evaluable(op: Operation) -> bool:
    """True when the read-distance filter can compute concrete post-tile spans.

    The span math needs a ``ComputedBuffer`` with a ``FixedTiledLayout`` whose
    ``device_layout`` is fully static (integer sizes, strides, stride map, stick
    size). For anything else -- a symbolic shape, a layout without
    ``device_layout`` -- the filter cannot prove a violation, so it leaves the
    option set untouched (fail open) rather than dropping candidates it cannot
    evaluate.
    """
    from torch_spyre._inductor.wsr.span_overflow_hint_analysis import (
        _layout_has_static_span_metadata,
    )

    if not isinstance(op, ComputedBuffer):
        return False
    try:
        layout = op.get_layout()
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False
    if getattr(layout, "device_layout", None) is None:
        return False
    try:
        return _layout_has_static_span_metadata(layout)
    except (AttributeError, TypeError, ValueError):
        return False


def _spec_within_read_distance(
    op: ComputedBuffer, spec: TileSpec, max_cores: int
) -> bool:
    """True when tiling ``op`` by ``spec`` keeps every per-core read span within
    ``MAX_SPAN_BYTES`` (the MVLOC read-distance limit).

    Reuses ``_remaining_span_candidates_after_tile`` -- the post-tile span
    validator the span-overflow planner uses -- so a candidate is admitted only
    when it leaves no overflowing span, exactly as ``_search_min_cost_tile_plan``
    requires. The untiled ``spec`` (no axes) validates the op's own full-size
    read, so an op whose untiled read already overflows fails here.

    ``max_cores`` matches the planner's ``config.sencores`` gate, so the two
    agree on what "fits". Fails open: any evaluation error (e.g. a post-tile
    layout that cannot be reconstructed for this candidate) keeps the spec
    rather than dropping a possibly-valid tiling.

    The validator divides exactly, so a spec whose count does not divide an
    output range (#741 stage 2) is judged by the untiled op instead. That is
    sound: each tile runs the op's indices over an extent of ``ceil(N /
    count)``, at most the untiled op's ``N``, through the same strides, so
    none of its reads spans further than the untiled op's (a tile's offset,
    the last one's into padding included, moves where a read starts, not how
    far it reaches), and it writes a smaller buffer of its own, so no span
    grows. An uneven count is therefore never offered to relieve a span, only
    to shrink a working set.
    """
    from torch_spyre._inductor.wsr.loop_tiling_common import is_uneven_tiling
    from torch_spyre._inductor.wsr.span_overflow_hint_analysis import (
        _remaining_span_candidates_after_tile,
    )

    if any(
        not axis.is_reduction
        and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
        for axis in spec.axes
    ):
        return _spec_within_read_distance(op, TileSpec(), max_cores)

    split_by_host_dim = {
        axis.host_dim: axis.count for axis in spec.axes if not axis.is_reduction
    }
    k_split = next((axis.count for axis in spec.axes if axis.is_reduction), None)
    try:
        remaining = _remaining_span_candidates_after_tile(
            op, max_cores, split_by_host_dim, k_split=k_split
        )
    except (
        Unsupported,
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
    ):
        return True
    return not remaining


def _drop_read_distance_violations(
    op: Operation, options: list[TileSpec], max_cores: int
) -> list[TileSpec]:
    """Drop every discovered tiling whose per-core span exceeds the read-distance
    limit, raising ``Unsupported`` when none fit.

    The CP-SAT discovery path (``auto_coarse_tiling``) enumerates tilings with no
    span term in its cost model, so a chosen ``TileSpec`` is never otherwise
    checked against ``MAX_SPAN_BYTES``. This applies the span-overflow planner's
    own gate to the discovered option set: a coarse tiling only shrinks a
    per-core span, so an op under no pressure loses nothing, but the untiled
    option (and any tiling that fails to bring an overflowing read back under the
    limit) is removed for an op whose full-size read overflows -- the solve is
    then forced to pick a tiling that fits. When *no* candidate satisfies the
    limit it raises rather than returning an empty set, matching
    ``_search_min_cost_tile_plan``: an op that cannot be tiled to fit must abort,
    not fall through to an over-span plan.

    Ops whose span is not statically evaluable are returned unchanged (fail
    open): the filter only drops what it can prove violates the limit.
    """
    if not _op_read_span_is_evaluable(op):
        return options
    surviving = [
        spec for spec in options if _spec_within_read_distance(op, spec, max_cores)
    ]
    if not surviving:
        from torch_spyre._inductor.work_division import MAX_SPAN_BYTES

        raise Unsupported(
            f"Cannot tile {op.get_name()}: no discovered coarse tiling keeps the "
            "per-core read span within the read-distance limit of "
            f"{MAX_SPAN_BYTES / (1024**2):.3f} MB; the untiled read and every "
            "candidate tiling overflow it."
        )
    return surviving


class DivisionPins:
    """Which ops the joint solve must keep at their fixed core division, and why.

    The joint solve normally picks each op's core split itself. For some ops any
    split other than the one work division gives them is wrong code or a
    scheduling hazard, so the solve keeps that one: the op is pinned.
    ``reason(op)`` says why an op is pinned, or returns ``None`` when the solve
    may pick its split. ``DivisionMenus.build`` gives a pinned op its fixed
    division as its only candidate, and the span-overflow menu filter
    (``coarse_tiling._op_refusal``) gives a pinned op no tiling, since the solve
    cannot tile an op it must keep at the fixed division of the untiled op.

    Each guard detects a distinct wrong-code or scheduling hazard the joint
    solver would hit by re-slicing the op, and all share the one remedy: keep
    the fixed division. A resolved user work_div hint takes the same remedy,
    last so a hazard guard's reason is the one logged: work division already
    committed the hint, and the pin is whole-op, so unhinted dims keep their
    committed split of 1. When work division was left to the solve, a pin
    divides the op first (``_upstream_core_division``).
    """

    FP8_GROUP = "fp8 matmul layout group"

    def __init__(
        self, graph: GraphLowering, *, allow_deferred_read_candidates: bool
    ) -> None:
        self._graph = graph
        self._allow_deferred_read_candidates = allow_deferred_read_candidates
        self._offset_mutation_ops = ops_in_offset_mutation_component(graph)
        self._layout_group_reason = _fused_layout_group_ops(
            graph,
            {
                KEEP_BY_INDEX_OP: "keep_by_index layout group",
                MASK_BY_INDEX_OP: "mask_by_index layout group",
                BATCH_MATMUL_FP8_OP: self.FP8_GROUP,
            },
        )

    def reason(self, op: Operation) -> Optional[str]:
        if is_cpu_host_buffer(op):
            return "cpu/host buffer"
        if op.name in self._offset_mutation_ops:
            return "offset mutation forward closure"
        if _is_windowed_pool(op):
            return "windowed pool"
        if op.name in self._layout_group_reason:
            return self._layout_group_reason[op.name]
        if _is_indirect_access_op(op):
            return "indirect access entry split"
        if _reads_offset_slice(op):
            return "offset slice read"
        if (
            is_restickify_op(op, self._graph)
            and hasattr(op, "_read_copy_elision_record")
            and not (
                self._allow_deferred_read_candidates
                and config.read_copy_elision
                and isinstance(op._read_copy_elision_record, ReadCopyElisionRecord)
            )
        ):
            # The preparation path may provisionally enumerate ordinary
            # legal candidates, but retains them only after proving and
            # pricing the direct read in the actual allocation context.
            # Other callers and unrecognized records keep the fixed pin.
            return "deferred direct graph-input read"
        if isinstance(op, ComputedBuffer) and getattr(op, "shard_pinned_splits", None):
            return "shard plan"
        if (
            not config.ignore_work_division_hints
            and isinstance(op, ComputedBuffer)
            and has_resolved_work_div_hint(op)
        ):
            return "user work_div hint"
        return None


def division_option(division: "CoreDivision") -> DivisionOption:
    """``division`` as plain data, its splits in the order the division holds them."""
    return DivisionOption(
        splits=tuple(division.splits.items()),
        reduction_symbols=division.reduction_syms,
        tiling=division.tiling,
        tile_splits=division.tile_splits,
    )


class DivisionMenus:
    """Every op's core-division menu, with the pins the joint solve keeps.

    ``tilings_from_menu`` offers coarse tilings on the menu, as the solver asks;
    ``pin_all`` leaves every op the one division work division committed. Nothing
    here commits a division to the lowering: an op whose work division was left to
    the solve is read through a copy that carries the division work division would
    commit.
    """

    def __init__(self, *, tilings_from_menu: bool, pin_all: bool = False) -> None:
        self.pin_all = pin_all
        self._tilings_from_menu = tilings_from_menu
        self._committed_ops: dict[str, Operation] = {}

    def _committed_op(self, graph: GraphLowering | None, op: Operation) -> Operation:
        """``op`` carrying its committed division: itself, or for an op work division
        left to the solve, a copy carrying the division it would commit."""
        if graph is None or op.get_name() not in deferred_work_division(graph):
            return op
        name = op.get_name()
        if name not in self._committed_ops:
            self._committed_ops[name] = divided_copy_of_deferred_op(op)
        return self._committed_ops[name]

    def _upstream_core_division(
        self, graph: GraphLowering | None, op: Operation
    ) -> "CoreDivision":
        """The op's committed division, for a pin."""
        return _fixed_core_division(self._committed_op(graph, op))

    def build(
        self,
        graph: GraphLowering,
        *,
        allow_deferred_read_candidates: bool = False,
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
        program: LoopProgram | None = None,
    ) -> dict[str, DivisionMenu]:
        """Per-op core-division menus for the joint-division solve.

        Every op gets at least one ``CoreDivision`` so the slicing-match gate can
        constrain it. Pointwise / Reduction ops get the enumerated candidates;
        every other op falls back to its committed symbol-keyed division. No
        op-kind pre-filter -- residency is
        gated per buffer (``buffer_residency_reason``) and by the solver, so ineligible
        ops still participate as producers/consumers in the match.

        Constant-offset writes, their storage aliases and their forward
        dependency closure keep their committed division. This protects offset
        address arithmetic even in HBM, where residency edges do not constrain
        division choices. Upstream producers remain free to optimize. See
        ``utils.ops_in_offset_mutation_component``. As with every fixed pin,
        an illegal committed division raises ``Unsupported`` rather than
        bypassing hard work-division constraints.

        An op in ``span_overflow_menus`` gets divisions of its menu's tilings
        only; any other candidate for it raises ``SolveError``.

        Whatever the path, every candidate returned is within the ``sencores`` budget
        -- asserted here because nothing downstream re-checks it (issue #4387).

        A restickify that may read a graph input directly keeps its menu and also
        names the division it is pinned to if the solve cannot price that read
        (``DivisionMenu.pin_index``).

        ``program`` is ``graph``'s (built here when omitted); the for_each_tile
        regions are read from it.
        """
        max_cores = config.sencores
        menus = span_overflow_menus or {}
        # Tilings are offered per op (``_tiling_candidates``), but whether an op
        # sits inside a for_each_tile region, and who reads its output, are
        # graph-level facts.
        self._prescribed_ops: frozenset[str] = frozenset()
        self._readers_by_name: dict[str, list[Operation]] = {}
        if config.auto_coarse_tiling and self._tilings_from_menu:
            from torch_spyre._inductor.scratchpad.coarse_tiling import (
                prescribed_regions,
            )

            if program is None:
                program = LoopProgram(graph)
            program.check_current(graph, where="DivisionMenus.build")
            self._prescribed_ops = frozenset(
                name for region in prescribed_regions(program) for name in region.names
            )
            for reader in graph.operations:
                for name in {dep.name for dep in reader.get_read_writes().reads}:
                    self._readers_by_name.setdefault(name, []).append(reader)

        pins = DivisionPins(
            graph, allow_deferred_read_candidates=allow_deferred_read_candidates
        )
        fp8_consumer_seeds = _fp8_matmul_consumer_seeds(graph)
        prep_cache: dict = {}
        result: dict[str, DivisionMenu] = {}
        for op in graph.operations:
            reason = pins.reason(op)
            menu = menus.get(op.name)

            aligned: Optional[CoreDivision] = None
            is_enumeration = False
            if self.pin_all:
                reason = reason or "divisions pinned"
            elif reason == DivisionPins.FP8_GROUP and op.name in fp8_consumer_seeds:
                aligned = self._seed_aligned_division(
                    op,
                    fp8_consumer_seeds[op.name],
                    max_cores,
                    prep_cache,
                    graph,
                    menu,
                )
            if aligned is not None:
                divs = [aligned]
            elif reason is not None:
                divs = _legal_fixed_division(
                    self._committed_op(graph, op),
                    [self._upstream_core_division(graph, op)],
                    reason,
                )
            else:
                divs, is_enumeration = self._enumerate_core_divisions(
                    op, max_cores, graph, menu
                )
            if not divs:
                raise Unsupported(f"{op.name}: no legal core-division candidates.")
            if menu is not None and any(d.tiling not in menu for d in divs):
                # The menu filter gives a pinned op no menu, so only a
                # disagreement gets here: the graph changed after the filter ran
                # (the groups the solve cannot take were tiled in between). Left
                # untiled, the op would keep a span the hardware cannot address,
                # so fail the solve. Its fallback tiles every group left to the
                # solve with the planner's tilings.
                logger.warning(
                    "%s: core-division candidates off its span-overflow menu; "
                    "falling back to the planner's tilings and no LX plan",
                    op.name,
                )
                raise SolveError(f"{op.name}: candidates off its span-overflow menu")
            # The core budget is an invariant of the MENU, not of its consumers: both
            # engines pin an op's split symbols to one enumerated candidate, so nothing
            # downstream re-checks the product -- and `_matmul_split_cost`'s own budget
            # guard no-ops on symbolic splits, scoring an over-budget division NEGATIVE.
            # A minimizing solve then finds it maximally attractive rather than
            # rejecting it (issue #4387). So check the menu itself, unconditionally: it
            # is one product per candidate.
            over = [d for d in divs if d.cores_used > max_cores]
            assert not over, (
                f"{op.name}: enumerated core divisions over the {max_cores}-core "
                f"budget: "
                + ", ".join(f"{d.label} ({d.cores_used} cores)" for d in over)
            )
            options = tuple(division_option(d) for d in divs)
            pin_index = pin_violation = None
            if allow_deferred_read_candidates and (
                is_restickify_op(op, graph) and hasattr(op, "_read_copy_elision_record")
            ):
                pin = self._upstream_core_division(graph, op)
                if divs != [pin]:
                    pin_index = len(options)
                    options += (division_option(pin),)
                    if not _split_option_is_legal(
                        self._committed_op(graph, op), pin.splits
                    ):
                        pin_violation = _hard_domain_violation(
                            self._committed_op(graph, op), pin.splits, pin, "fixed"
                        )
            result[op.name] = DivisionMenu(
                options,
                pin_reason=reason,
                is_complete=is_enumeration,
                pin_index=pin_index,
                pin_violation=pin_violation,
            )

        return result

    def _seed_aligned_division(
        self,
        op: Operation,
        seeds: list[Operation],
        max_cores: int,
        prep_cache: dict,
        graph: GraphLowering | None = None,
        tiling_menu: Sequence[TileSpec] | None = None,
    ) -> Optional[CoreDivision]:
        """A division for an fp8 matmul consumer that slices the matmul output
        the way the matmul does, or ``None`` to keep the consumer's fixed one.

        Work division sizes the matmul on its FP8 sticks and the consumer on its
        fp16 sticks, so the two fixed divisions can differ (M=1, N=14336: 28 vs
        32 cores). The fp8 layout group pins both, and when no relayout can
        bridge the two core domains the matmul output can never be LX-resident.
        In that case only, the consumer takes the most-cores candidate of its
        ordinary menu whose view of the output matches the matmul's.

        With ``graph``, both fixed divisions are the ones work division commits,
        dividing either op first if its work division was deferred
        (:func:`_upstream_core_division`). ``tiling_menu`` is the consumer's
        span-overflow menu, if it has one.
        """
        if len(seeds) != 1:
            return None
        seed = seeds[0]
        edge = build_residency_edge(
            seed.name, seed, op, op_read_writes(op).reads, None, prep_cache
        )
        if edge is None:
            return None
        seed_div = self._upstream_core_division(graph, seed)
        fixed = self._upstream_core_division(graph, op)
        op = self._committed_op(graph, op)
        if edge.match_pairs([seed_div], [fixed]):
            return None
        src, dst = seed_div.cores_used, fixed.cores_used
        if core_domain_rejection(src, dst) is None and dst % src == 0:
            return None
        menu, _ = self._enumerate_core_divisions(op, max_cores, graph, tiling_menu)
        menu = [
            d
            for d in menu
            if d.cores_used <= max_cores and _split_option_is_legal(op, d.splits)
        ]
        pairs = edge.match_pairs([seed_div], menu)
        matched = sorted({j for _, j in pairs})
        if not matched:
            return None
        aligned = max((menu[j] for j in matched), key=lambda d: d.cores_used)
        logger.debug(
            "align %s to fp8 matmul %s: %s -> %s",
            op.name,
            seed.name,
            fixed.label,
            aligned.label,
        )
        return aligned

    def _enumerate_core_divisions(
        self,
        op: Operation,
        max_cores: int,
        graph: GraphLowering | None = None,
        tiling_menu: Sequence[TileSpec] | None = None,
    ) -> tuple[list[CoreDivision], bool]:
        """Enumerate and deduplicate symbol-keyed candidates for one operation,
        with whether they are the *whole* legal cross product.

        Operations without an enumerable concrete iteration space retain their
        committed division, and say so (see :class:`_DivisionMap`); with
        ``graph``, one whose work division was deferred is divided first (see
        :func:`_upstream_core_division`). Deduplication uses local symbol names
        only within this operation; cross-operation compatibility is derived
        from ``PerCoreView`` instead.

        An op with a span-overflow menu (``tiling_menu``) is offered the menu's
        tilings, whatever ``auto_coarse_tiling`` says. Every other op is offered
        :meth:`_tiling_candidates`.
        """

        def fixed() -> list[CoreDivision]:
            # Only a pin reads the committed division, so a deferred op is
            # divided here, never for a menu the solve chooses from.
            return [self._upstream_core_division(graph, op)]

        if not isinstance(op, ComputedBuffer) or not isinstance(
            op.data, (Pointwise, Scan, Reduction)
        ):
            return fixed(), False
        tilings: Sequence[TileSpec]
        if tiling_menu is not None:
            # A span-overflow menu holds no untiled option, so the op's untiled
            # frame (whose span floors may be illegal) is never enumerated.
            tilings = tiling_menu
            candidates = []
        else:
            try:
                candidates = enumerate_work_division_candidates(op, max_cores)
            except Unsupported as exc:
                return (
                    _legal_fixed_division(
                        self._committed_op(graph, op), fixed(), str(exc)
                    ),
                    False,
                )
            tilings = self._tiling_candidates(op, max_cores)
        cds: list[CoreDivision] = []
        seen: set[tuple] = set()
        # Each tiling option gets its own division enumeration: the legal split
        # set is tiling-relative -- a tiled dim has fewer/other divisors and a
        # smaller per-core span. The untiled option reuses the already-enumerated
        # `candidates`; a non-empty option re-enumerates on the tiled frame.
        # Divisions are symbol-keyed and a tiling rescales indices without
        # renaming loop symbols, so both frames' keys are directly comparable.
        for tiling in tilings:
            tile_splits: tuple[tuple[sympy.Symbol, int], ...] = ()
            if tiling.is_untiled:
                tiled_candidates = candidates
            else:
                from torch_spyre._inductor.scratchpad.coarse_tiling import (
                    try_resolve_tile_axis_loop_vars,
                )

                loop_vars, reason = try_resolve_tile_axis_loop_vars(op, tiling)
                if loop_vars is None:
                    logger.debug(
                        "skip tiling %s for %s: %s", tiling.label, op.name, reason
                    )
                    continue
                tile_splits = tuple(
                    (sym, axis.count) for sym, axis in zip(loop_vars, tiling.axes)
                )
                try:
                    tiled_candidates = enumerate_work_division_candidates(
                        op, max_cores, tiling=tiling
                    )
                except Unsupported as exc:
                    logger.debug(
                        "skip tiled division for %s under %s: %s",
                        op.name,
                        tiling.label,
                        exc,
                    )
                    continue
            for candidate in tiled_candidates:
                division = _core_division(op, candidate, tiling, tile_splits)
                key = (
                    tuple(
                        sorted(
                            division.splits.items(),
                            key=lambda item: str(item[0]),
                        )
                    ),
                    division.reduction_syms,
                    tiling,
                )
                if key not in seen:
                    seen.add(key)
                    cds.append(division)
        if cds:
            return cds, True
        return (
            _legal_fixed_division(
                self._committed_op(graph, op), fixed(), "no enumerable candidate"
            ),
            False,
        )

    def _tiling_candidates(self, op: Operation, max_cores: int) -> list[TileSpec]:
        """Coarse-tiling options to pair with ``op``'s divisions.

        Unless ``auto_coarse_tiling`` is on and the solver takes its tilings off
        this menu (``tilings_from_menu()``) the only option is the untiled
        ``TileSpec``, so enumeration and every downstream plan stay
        bit-identical to today. When it does, the op is offered the
        output-axis tilings it could take, minus any whose per-core read span
        would still exceed the read-distance limit (``MAX_SPAN_BYTES``); the
        untiled option is dropped too when the op's own full-size read
        overflows, and an op with no fitting tiling raises ``Unsupported`` (see
        :func:`_drop_read_distance_violations`).

        Filtered by op kind:

        - **Restickify** offers nothing: no tiling form is correct
          post-stickification.
        - **Everything else** -- pointwise, reduction, *and matmul* -- offers only
          output-axis tilings (``is_clean``). That single filter, plus the
          enumerator's refusal to emit the stick (innermost) dim, already drops
          the numerically fragile forms for every op kind, so matmul needs no
          guard of its own: a matmul's K/reduction axis is not an output axis and
          is excluded (reduction tiling routes through the accumulator/combine
          path, ~2 orders off CPU -- see ``_mlp_case``), and its N/stick dim is
          never emitted. What remains for a matmul is row/M-axis output tiling,
          which is correct and backend-accepted (see
          ``test_hint_matmul_row_tiling``), so a discovered tiling on that axis
          is honored the same as for any other op.

        (The ``_resize_device_layout`` gap #3218 that rejects a tile-sized read
        copy is confined to the span-overflow path, where a matmul feeds a
        differently-shaped consumer -- a separate mechanism, still xfailed, not
        reached by the ordinary M-axis output tiling offered here.)

        An op already tiled (``is_looped`` -- by the ``spyre_hint`` pass
        pre-stickification, a ``for_each_tile`` loop, or a prior apply) is left
        untouched, so the solve never re-tiles or un-tiles it, and so is every
        other op inside a ``for_each_tile`` region (``_prescribed_ops``): the
        user's loop covers it even where no level stamped it. The solve reads no
        hints of its own.
        """
        untiled = [TileSpec()]
        if not (config.auto_coarse_tiling and self._tilings_from_menu):
            return untiled
        if is_looped(op):
            return untiled
        if op.get_operation_name() in getattr(self, "_prescribed_ops", ()):
            return untiled
        if op_short_name(op) == "restickify":
            return untiled
        from torch_spyre._inductor.wsr.enumerate_tilings import enumerate_tile_options

        try:
            # enumerate_tile_options returns untiled first; the is_clean filter
            # keeps it and the output-only specs, preserving that order.
            readers = getattr(self, "_readers_by_name", {}).get(op.get_name(), ())
            options = [
                t
                for t in enumerate_tile_options(
                    op, max_dims=MAX_SEARCH_TILE_DEPTH, readers=readers
                )
                if t.is_clean
            ]
        except Unsupported:
            options = list(untiled)

        # Discovery offers the op tilings the solve is free to pick, but
        # the CP-SAT cost model carries no span term, so a discovered TileSpec is
        # never otherwise checked against the hardware read-distance limit
        # (MAX_SPAN_BYTES) the span-overflow planner enforces. Drop any candidate
        # whose per-core read span would still overflow that limit -- including
        # the untiled option when the op's own full-size read overflows -- so the
        # solve can never choose a tiling that reintroduces the very span
        # violation coarse tiling exists to prevent, and abort when none fit.
        return _drop_read_distance_violations(op, options, max_cores)
