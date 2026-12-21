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

"""The core divisions and coarse tilings each op may take."""

from typing import (
    TYPE_CHECKING,
    NamedTuple,
    Optional,
)

import sympy
from torch._inductor.ir import (
    ComputedBuffer,
    Operation,
    Reduction,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    indirect_info_from_op,
    is_cpu_host_buffer,
    op_read_writes,
)
from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor.work_division import (
    has_resolved_work_div_hint,
    work_division_context_for_op,
    work_division_splits_are_legal,
    _core_division,
)
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.optimizer.graph import (
    Box,
    SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.hardware import (
    span_limit,
)
from torch_spyre._inductor.optimizer.pins import decide_division
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
    TileSpec,
)
from torch_spyre._inductor.scratchpad.utils import (
    ops_in_offset_mutation_component,
    dep_has_constant_offset,
)
from torch_spyre._inductor.constants import (
    BATCH_MATMUL_FP8_OP,
    KEEP_BY_INDEX_OP,
    MASK_BY_INDEX_OP,
    POOL_OPS,
)

from torch_spyre._inductor import config
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_node import (
    all_ops,
)
from torch_spyre._inductor.read_copy_elision import (
    ReadCopyElisionRecord,
)
from torch_spyre._inductor.padding import is_restickify_op
from torch_spyre._inductor.wsr.coarse_tile import _uneven_output_dim
from torch_spyre._inductor.wsr.loop_tiling_common import is_uneven_tiling
from torch_spyre._inductor.wsr.tile_prediction import predict_frame

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads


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
    return isinstance(op, ComputedBuffer) and bool(indirect_info_from_op(op).markers)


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
    :meth:`ScratchpadAllocator._seed_aligned_division` aligns to its matmul).
    Two op kinds need this identical treatment:

    * ``keepbyindex`` / ``maskbyindex`` reproduce a fragile multi-stick search
      layout that its
      input restickifies and output clones carry too; an output clone splitting
      the search axis while the reduction keeps it whole drops the second search
      stick's kept values (silently wrong, ~2-3% of a 6x17x4x128 dim-3
      keep_by_index). Its own unsafe splits are separately blocked by
      ``Restriction.KEEP_BY_INDEX_ADJACENT_UNSPLIT``.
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
        for op in all_ops(graph.operations)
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
    for op in all_ops(graph.operations):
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
        for op in all_ops(graph.operations)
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
    for op in all_ops(graph.operations):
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


class _DivisionPins:
    """Which ops the joint solve must keep at their fixed core division, and why.

    The joint solve normally picks each op's core split itself. For some ops any
    split other than the one work division gives them is wrong code or a
    scheduling hazard, so the solve keeps that one: the op is pinned.
    ``reason(op)`` says why an op is pinned, or returns ``None`` when the solve
    may pick its split. ``_division_map`` gives a pinned op its fixed division as
    its only candidate, and the span-overflow menu filter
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


def fixed_core_division(op: Operation) -> CoreDivisionAndTiling:
    """The op's committed symbol-keyed division, or a one-core division."""
    ownership = getattr(op, "iteration_space_ownership", None)
    return _core_division(op, ownership.work_slices if ownership is not None else {})


def _upstream_core_division(
    graph: SpyreOptimizationGraph | None, op: Operation
) -> CoreDivisionAndTiling:
    """:func:`fixed_core_division`, for a pin.

    When work division was left to the joint solve (``divide_later``),
    ``op`` has no split from it yet, so divide it first: a pinned op keeps the
    split work division would have committed. Without ``graph``, nothing is
    divided.
    """
    if graph is not None:
        decide_division(graph.node(op))
    return fixed_core_division(op)


def legal_fixed_division(
    op: Operation, fixed: list[CoreDivisionAndTiling], reason: str
) -> list[CoreDivisionAndTiling]:
    """Return upstream division when it satisfies hard constraints."""
    division = fixed[0]
    if not isinstance(op, ComputedBuffer) or split_option_is_legal(op, division.splits):
        logger.debug("keep upstream division for %s: %s", op.name, reason)
        return fixed
    raise Unsupported(hard_domain_violation(op, division.splits, division, "fixed"))


def split_option_is_legal(op: Operation, splits: dict[sympy.Symbol, int]) -> bool:
    """Return whether symbol-keyed splits satisfy hard domains."""
    return not isinstance(op, ComputedBuffer) or work_division_splits_are_legal(
        op, splits
    )


def hard_domain_violation(
    op: Operation,
    splits: dict[sympy.Symbol, int],
    division: Optional[CoreDivisionAndTiling],
    split_kind: str = "chosen",
) -> str:
    """The ``Unsupported`` message for ``splits`` failing ``op``'s hard domains."""
    assert isinstance(op, ComputedBuffer), "only a ComputedBuffer has hard domains"
    ctx = work_division_context_for_op(op)
    assert ctx is not None, "an op with no context passes every hard domain"
    failed = []
    if not ctx.obeys_op_constraints(splits):
        failed.append("op constraints")
    if not ctx.meets_span_floors(splits):
        failed.append(f"span floors {ctx.span_min_splits}")
    if not ctx.representable_by_index_coeff(splits):
        failed.append("scheduler coefficient-keyed transport")
    chosen = (
        f"division {division.label}, tiling {division.tiling.label}, "
        if division is not None
        else ""
    )
    return (
        f"{op.name}: {split_kind} split {splits} violates hard domain "
        f"(fails {' and '.join(failed)}; {chosen}"
        f"ranges {[str(r) for r in op.data.ranges]})"
    )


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
    the span limit (the MVLOC read-distance limit).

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
    checked against the span limit. This applies the span-overflow planner's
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
        raise Unsupported(
            f"Cannot tile {op.get_name()}: no discovered coarse tiling keeps the "
            "per-core read span within the read-distance limit of "
            f"{span_limit() / (1024**2):.3f} MB; the untiled read and every "
            "candidate tiling overflow it."
        )
    return surviving


def uneven_tile_sizes(op: ComputedBuffer, buffer: Box) -> dict[TileSpec, int]:
    """``Box.tile_sizes`` for ``op``'s output: the device bytes
    of one tile under each tiling the solve may choose -- one on the menu, or
    one the SA co-optimizer may generate from the division space -- whose count
    does not divide the output range it tiles (#741 stage 2). Each tile is
    ``ceil(extent / count)`` long, which ``size / count`` would understate;
    the bytes are read off the tile layout ``predict_frame`` predicts, the one
    the apply builds, so ``check_priced_footprints`` agrees with them.
    """
    sizes: dict[TileSpec, int] = {}
    for tiling in _solvable_tilings(buffer):
        if not any(
            not axis.is_reduction
            and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
            for axis in tiling.axes
        ):
            continue
        frame = predict_frame(op, tiling)
        if frame is not None:
            sizes[tiling] = get_device_size_in_bytes(frame.layout.device_layout)
    return sizes


def _solvable_tilings(buffer: Box) -> list[TileSpec]:
    """Every tiling the solve may choose for ``buffer``: one on its menu, or
    one the SA co-optimizer may generate from its division space (every spec
    the space admits, nested ones included)."""
    tilings = dict.fromkeys(cd.tiling for cd in buffer.core_divisions)
    space = buffer.division_space
    if space is not None and space.tiling is not None:
        tilings.update(dict.fromkeys(space.tiling.enumerate()))
    return list(tilings)


def uneven_padded_extents(
    op: ComputedBuffer, buffer: Box
) -> dict[int, tuple[int, int]]:
    """``Box.padded_extents`` for ``op``'s output: for each
    output range a tiling the solve may choose divides unevenly (#741 stage 2),
    the range's extent and the device extent of the dim it tiles. That dim is
    the one ``padded_full_device_layout`` grows (``_uneven_output_dim``); a
    range with none cannot be tiled unevenly, so it is left out."""
    dims = dict.fromkeys(
        axis.host_dim
        for tiling in _solvable_tilings(buffer)
        for axis in tiling.axes
        if not axis.is_reduction
        and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
    )
    layout = op.get_layout()
    device_layout = getattr(layout, "device_layout", None)
    if device_layout is None:
        return {}
    extents: dict[int, tuple[int, int]] = {}
    for dim in dims:
        device_dim, _ = _uneven_output_dim(op, dim, device_layout)
        if device_dim is None:
            continue
        extents[dim] = (
            int(op.data.ranges[dim]),
            int(device_layout.device_size[device_dim]),
        )
    return extents


def tile_reads(
    graph: GraphLowering, op: ComputedBuffer, op_by_name: dict[str, Operation]
) -> dict[str, "TileReads"]:
    """The :class:`TileReads` of ``op``'s reads (``DataEdge.tile_reads``):
    one per computed buffer it reads, by name."""
    # Local import: ``coarse_tiling`` imports this module.
    from torch_spyre._inductor.scratchpad.coarse_tiling import TileReads

    return {
        name: TileReads(graph, producer, op)
        for name in sorted({read.name for read in op.get_read_writes().reads})
        if isinstance(producer := op_by_name.get(name), ComputedBuffer)
    }


class DivisionMap(NamedTuple):
    """Every op's core-division candidates, and which of those lists are the
    whole legal space.

    A generated division has to be one the enumeration would have carried, so a
    solver may only generate for an op in ``enumerated``. An op pinned to its
    committed division (an offset-mutation component) or one whose candidates
    came from the pruning heuristic is deliberately narrower than its legal
    space, and is absent.
    """

    divisions: dict[str, list[CoreDivisionAndTiling]]
    enumerated: set[str]
