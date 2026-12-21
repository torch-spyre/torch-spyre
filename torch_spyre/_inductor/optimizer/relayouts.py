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

"""The LX relayouts a solve may fire: copies of a resident buffer that reslice it
for a consumer whose division does not match."""

import logging
import math
from collections.abc import Mapping, Sequence
from typing import (
    Any,
    Optional,
)

from torch._inductor.ir import (
    Operation,
)
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    PerCoreView,
    op_read_writes,
)
from torch_spyre._inductor.core_mapping import CompletedReduction
from torch_spyre._inductor.work_division import (
    _completed_reduction_for_div,
)
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
)

from torch_spyre._inductor import config
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_facts import (
    is_looped,
)
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.scratchpad.lx_relayout import (
    _unsupported_relayout_transition_reason,
    core_domain_rejection,
    completed_reduction_pair_price,
    grouped_gather_rejection,
    partition_footprint,
    RelayoutCandidate,
    RelayoutPrice,
    solver_relayout_edge_context,
    solver_relayout_pair_price,
    prefix_lx_contraction_axis,
    local_lx_subrange_geometry,
    local_lx_subrange_certificate,
    work_division_from_view,
)
from torch_spyre._inductor.op_spec import TensorWorkDivision
from torch_spyre._inductor.optimizer.matches import views_for_divisions
from torch_spyre._inductor.optimizer.pricing import COST_PARAMS


logger = get_inductor_logger("scratchpad.allocator")


def _is_coarse_tiled(op: Any) -> bool:
    return is_looped(op)


def _sibling_pinned_divisions(
    parent: str,
    parent_op: Any,
    cd_parent_matches: Optional[dict[str, list[tuple[int, int]]]],
) -> frozenset[int]:
    """Consumer divisions another parent already matches for free, which
    ``_cap_relayout_groups`` keeps past the cap.

    Only for a coarse-tiled parent, the edges solver_relayout_edge_context's
    same-tile-group exception admits. Elsewhere a sibling usually matches most
    consumer divisions, and pinning them all would leave the edge uncapped.
    """
    if not _is_coarse_tiled(parent_op):
        return frozenset()
    return frozenset(
        j
        for other_parent, pairs in (cd_parent_matches or {}).items()
        if other_parent != parent
        for _, j in pairs
    )


def _intern_view_group(groups: dict[object, int], view: PerCoreView) -> int:
    """Group index of ``view`` among ``groups``, keyed by physical ownership.

    A dict keyed on ``PerCoreView`` interns by structural equality, so two slot
    spellings of one partition (``core_id`` and ``core_id % 4`` over four cores)
    would become two groups and the solver would price two shuffles where one
    copy serves both consumers. ``groups`` is keyed by the view's
    :attr:`~PerCoreView.partition_key` instead, which every spelling of one
    partition shares, so the lookup agrees with ``same_partition``.
    """
    key: object = view.partition_key
    if key is None:
        # Matches no view, not even an identical one: a group of its own.
        key = object()
    index = groups.get(key)
    if index is None:
        index = len(groups)
        groups[key] = index
    return index


def _cap_relayout_groups(
    parent: str,
    consumer: str,
    candidates: list[RelayoutCandidate],
    consumer_divs: list[CoreDivisionAndTiling],
    consumer_costs: dict[int, float] | None = None,
    pinned_consumer_divisions: frozenset[int] = frozenset(),
) -> list[RelayoutCandidate]:
    """Keep the candidates of the ``config.lx_solver_relayout_groups_per_edge``
    cheapest destination views of one (source, consumer) edge, retaining
    coverage of a fully replicated operand when one is available.

    Each distinct consumer read partition is its own
    relayout group, and every group becomes a copy buffer the solver must
    place, though the consumer will read through at most one of them. A
    group is ranked by copy plus consumer execution cost, not copy cost
    alone: a cheap copy can feed an expensive matmul division. This is a
    shortlist estimate, not the whole-graph objective. A full replica
    serves consumer divisions that do not split this operand at all.
    Partial views can crowd it out under this isolated-op estimate even
    when the whole graph chooses such a division to preserve its other
    LX handoffs. Reserve one of the existing slots for the cheapest full
    replica if a slot remains after sibling-pinned groups; never add an
    unpriced pair or increase the cap for a replica. Ties favor more
    consumer cores, the solver's existing preference. Dropping a group only
    removes an option:
    a consumer division without a copy is treated exactly like an unpriced
    pair (match for free or spill), and every fired relayout is still
    certified at materialization.

    ``pinned_consumer_divisions`` (divisions another parent already
    matches for free, per ``parent_matches``) are kept regardless of
    cost rank: cost alone can't see that reaching one of them lets every
    parent land on the same division, so the cap must not drop it.
    """
    cap = config.lx_solver_relayout_groups_per_edge
    if cap <= 0 or not candidates:
        return candidates
    by_group: dict[int, list[RelayoutCandidate]] = {}
    for candidate in candidates:
        by_group.setdefault(candidate.group, []).append(candidate)
    if len(by_group) <= cap:
        return candidates

    pinned_groups = {
        group
        for group, members in by_group.items()
        if any(c.consumer_division in pinned_consumer_divisions for c in members)
    }

    def rank(item: tuple[int, list[RelayoutCandidate]]) -> tuple:
        group, members = item
        best = min(
            c.cost_ns
            + (
                consumer_costs[c.consumer_division]
                if consumer_costs is not None
                else 0.0
            )
            for c in members
        )
        cores = max(consumer_divs[c.consumer_division].cores_used for c in members)
        return (best, -cores, group)

    ranked = sorted(by_group.items(), key=rank)
    remaining = max(cap - len(pinned_groups), 0)
    unpinned = [group for group, _ in ranked if group not in pinned_groups]
    cost_kept = set(unpinned[:remaining])
    kept = pinned_groups | cost_kept
    full_replica = next(
        (
            group
            for group, members in ranked
            if members[0].destination_view.split_product == 1
            and members[0].destination_num_cores > 1
        ),
        None,
    )
    if (
        config.lx_extended_ownership
        and full_replica is not None
        and full_replica not in kept
        and cost_kept
    ):
        kept.remove(unpinned[remaining - 1])
        kept.add(full_replica)
    logger.debug(
        "[lx solver relayout] %s -> %s: keeping %d of %d destination views"
        " (%d pinned by a sibling parent match)",
        parent,
        consumer,
        len(kept),
        len(by_group),
        len(pinned_groups),
    )
    return [c for c in candidates if c.group in kept]


def _relayout_consumer_costs(
    consumer_op, consumer_divs, parent, candidates, *, program: LoopProgram
):
    """Reuse the execution model to shortlist copies feeding this consumer.

    Price this input in LX and the remaining arguments in HBM. The solver
    still decides their actual placement and prices complete bundles.
    Extract once per consumer division, not once per source/destination pair.
    """
    from torch_spyre._inductor.cost_model import predict_ops
    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.optimizer.solver.sa_cooptimizer import _work_slices

    is_lx = {dep.name: False for dep in op_read_writes(consumer_op).reads}
    is_lx[consumer_op.get_name()] = False
    is_lx[parent] = True
    candidate_work_slices = [
        _work_slices(consumer_op, division) for division in consumer_divs
    ]
    # The same op under every division: what its reads alone decide (their
    # device coordinates and contiguous axes) is memoized by the feature
    # extractor, so only the division-dependent part is recomputed.
    return {
        j: float(
            predict_ops(
                [
                    extract_op_features(
                        consumer_op,
                        _work_slices(consumer_op, consumer_divs[j]),
                        program=program,
                        is_lx=is_lx,
                        candidate_work_slices=candidate_work_slices,
                    )
                ],
                params=COST_PARAMS,
            )
        )
        for j in sorted({c.consumer_division for c in candidates})
    }


def parent_relayouts(
    graph: GraphLowering,
    consumer_op: Optional[Operation],
    consumer_divs: list[CoreDivisionAndTiling],
    parent_names: list[str],
    divisions: dict[str, list[CoreDivisionAndTiling]],
    op_by_name: dict[str, Operation],
    prep_cache: dict,
    residency_by_buf: dict[str, Optional[str]],
    cd_parent_matches: Optional[dict[str, list[tuple[int, int]]]] = None,
    *,
    capacity: int,
    carry_writers: Mapping[str, Sequence[str]],
    pair_costs: dict[tuple, Optional[RelayoutPrice]],
    view_groups: dict[str, dict[object, int]],
    program: LoopProgram,
) -> dict[str, list[RelayoutCandidate]]:
    """Priced relayout candidates for each divided producer this op reads.

    Sibling of :func:`parent_matches`: where that method records the
    division pairs whose per-core views are EQUAL (residency is free), this
    one records the pairs whose views DIFFER but are relayout-compatible -
    the producer could stay LX-resident by paying a shuffle - as
    :class:`RelayoutCandidate` records priced by the fitted relayout law. The division-independent edge gates (single non-indirect
    write, activation source, pointwise-or-matmul consumer, ...) mirror
    ``collect_lx_relayout_plans``, with one addition that only this path
    has: the sum after a counted loop may read a copy of the loop's carry
    (``solver_relayout_edge_context``). A carry that another op writes
    after the loop is no source. ``carry_writers`` is what
    ``add_carry_writer_edges`` returns; it is a required argument, so the
    writers are recorded before any candidate is built. The per-pair gates
    (permutation compatibility, projectable ownership on both frames, the
    law's fitted split range) live in ``solver_relayout_pair_price``. Gated
    on ``config.lx_planner_relayout`` and ``config.lx_solver_relayout``.

    ``cd_parent_matches`` (the caller's own ``parent_matches`` result)
    gives a coarse-tiled parent's cap-and-rank step the other parents'
    already-free divisions, so it won't drop the one group that would let
    this parent join them.

    ``pair_costs`` caches ``solver_relayout_pair_price`` by geometry for the
    whole plan; the caller owns it.

    ``view_groups`` is the plan's interning table of destination views,
    per parent, shared by every consumer's call in one plan so that two
    consumers reading the same view of a parent share one group. The caller
    owns it; it is a required argument so a call cannot silently start a
    fresh table and split a group.

    ``program`` is the graph's; it scales a candidate's copy cost by how
    often the parent runs.
    """
    if (
        not config.lx_planner_relayout
        or not config.lx_solver_relayout
        or config.ktir_emitter
    ):
        return {}
    if consumer_op is None:
        return {}
    relayouts: dict[str, list[RelayoutCandidate]] = {}
    for parent in parent_names:
        if parent not in op_by_name:
            continue
        # The source must be residency-eligible: a relayout keeps it in LX.
        if residency_by_buf.get(parent, "not in graph") is not None:
            continue
        # One copy serves every reader of its view. A carry that another op
        # writes after the loop (the copy-back of an in-place collective)
        # has readers before and after that write, so it is no source.
        if parent in carry_writers:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "relayout source %s declined for %s: written after its loop by %s",
                    parent,
                    consumer_op.get_name(),
                    ", ".join(carry_writers[parent]),
                )
            continue
        parent_op = op_by_name[parent]
        padded_axis = prefix_lx_contraction_axis(parent_op, consumer_op)
        context = solver_relayout_edge_context(
            graph, parent_op, consumer_op, parent, op_by_name, program=program
        )
        if context is None:
            continue
        write_dep, read_dep, prod_coords, cons_coords, prod_space, cons_space = context
        local_subrange = (
            local_lx_subrange_geometry(graph, parent_op, consumer_op) is not None
        )
        parent_divs = divisions[parent]
        # Same per-candidate view screens as parent_matches: the source
        # gets LX-pinned exactly like a matched producer, so the same
        # coherence bars apply (unrepresentable slicing). A partial-reduction
        # write is the exception: a matmul's finished value is offered only
        # as the source of a completed-reduction copy. Movement is checked
        # on the complete per-core views.
        prod_views: list[Optional[PerCoreView]] = []
        prod_reductions: list[Optional[CompletedReduction]] = []
        for cd, (view, partial, repr_ok) in zip(
            parent_divs,
            views_for_divisions(parent_op, write_dep, parent, parent_divs, prep_cache),
        ):
            reduction = None
            if repr_ok and partial:
                # A split reduction leaves its finished value on one core of
                # each reduction group. The copy reads only those cores, so
                # the source stays pinned for it. No consumer reads the
                # buffer directly. A local subrange of the result is not
                # certified after a completed-reduction copy.
                if not local_subrange and config.lx_completed_reduction_relayout:
                    reduction = _completed_reduction_for_div(
                        parent_op, write_dep, parent, cd, prep_cache
                    )
            prod_views.append(
                view if repr_ok and (not partial or reduction is not None) else None
            )
            prod_reductions.append(reduction)
        cons_views: list[Optional[PerCoreView]] = [
            view if repr_ok else None
            for view, _partial, repr_ok in views_for_divisions(
                consumer_op, read_dep, parent, consumer_divs, prep_cache
            )
        ]
        device_dims = list(parent_op.layout.device_layout.device_size)
        out_elems = math.prod(device_dims)
        dtype_bytes = parent_op.get_dtype().itemsize

        # Ownership must project into loop symbols on both frames (the
        # committed path's work_division_from_view gates), cached per view:
        # several candidates often induce the same view. The projected
        # division is kept (not just a bool) because the transition gate
        # below compares source and destination divisions for equality.
        projected: dict[tuple, Optional[TensorWorkDivision]] = {}

        def _projected(view, coords, space, frame) -> Optional[TensorWorkDivision]:
            key = (view, frame)
            if key not in projected:
                try:
                    projected[key] = work_division_from_view(
                        view, device_dims, coords, space
                    )
                except ValueError:
                    projected[key] = None
            return projected[key]

        # A coarse-tiled CANDIDATE can never host a relayout, for the same
        # reasons a coarse-tiled op cannot in general (a tiled candidate's
        # buffer is per-tile scratch). The loop-membership edge gate covers
        # hint-materialized tiling decided before the solve; once the
        # unified-tiling work (#3923) makes tiling a per-candidate solver
        # choice, cd.tiling is the only marker. Written via getattr so it
        # is inert until that lands.
        def _candidate_tiled(cd) -> bool:
            tiling = getattr(cd, "tiling", None)
            return tiling is not None and not getattr(tiling, "is_untiled", True)

        # solver_relayout_edge_context's same-tile-group exception admits a
        # coarse-tiled parent/consumer pair: that candidate's copy runs
        # once per loop trip, not once total, so its price must scale by
        # how often the parent runs or the solver sees an under-priced
        # option that could out-rank a correctly-priced alternative whose
        # real total cost is actually lower (cyang49's PR #5057 review).
        # The program answers for a parent placed in a body, member or not.
        loop_trip_count = program.executions_estimate(parent_op)

        # The per-core LX span of a view (#3440's reservation for a relayout
        # member). Unavailable (non-standard arrangement, an unsplittable
        # stick axis) is a decline, as on the committed path: without a
        # size the copy cannot be placed, so the pair is never offered.
        spans: dict[PerCoreView, Optional[int]] = {}

        def _span(view: PerCoreView) -> Optional[int]:
            if view not in spans:
                try:
                    spans[view] = partition_footprint(parent_op.layout, view)
                except (TypeError, ValueError) as exc:
                    logger.debug(
                        "[lx solver relayout] %s: span unavailable for view %s: %s",
                        parent,
                        dict(view.work_slice_dims),
                        exc,
                    )
                    spans[view] = None
            return spans[view]

        candidates: list[RelayoutCandidate] = []
        # Destination views are interned per parent across every consumer
        # of this solve: two consumers whose candidates land on the same
        # physical view of the same parent share one group, hence one
        # shuffle (interned by ownership, so spelling cannot split a group).
        parent_groups = view_groups.setdefault(parent, {})
        for i, pv in enumerate(prod_views):
            if pv is None or _candidate_tiled(parent_divs[i]):
                continue
            reduction = prod_reductions[i]
            for j, cv in enumerate(cons_views):
                # Physical ownership, not structural equality: two slot
                # spellings of one partition are a match, never a shuffle.
                if cv is None or (reduction is None and pv.same_partition(cv)):
                    continue
                if (
                    padded_axis is not None
                    and dict(cv.work_slice_dims).get(padded_axis, 1) != 1
                ):
                    # Uniform tail gaps apply only to a full K row. A K
                    # split would require ragged ownership/offset support.
                    continue
                if (
                    local_subrange
                    and local_lx_subrange_certificate(
                        graph, parent_op, consumer_op, cv, cv
                    )
                    is None
                ):
                    continue
                if _candidate_tiled(consumer_divs[j]):
                    continue
                ncores = parent_divs[i].cores_used
                dst_cores = consumer_divs[j].cores_used
                # The committed collector's consumer rules (#3440): the core
                # domains, then the gather rule on the destination view; the
                # geometric half is movement_supported's, inside the pair cost.
                # A split-reduction source takes the completed-reduction
                # route rules in its pair cost instead.
                if reduction is None:
                    if core_domain_rejection(ncores, dst_cores):
                        continue
                    if grouped_gather_rejection(consumer_op, ncores, cv):
                        continue
                if _projected(pv, prod_coords, prod_space, "prod") is None:
                    continue
                # The relayout copy iterates the producer's shape, so the
                # destination view must also project on the producer frame
                # (materialize_lx_relayouts commits it there and raises).
                if _projected(cv, prod_coords, prod_space, "prod") is None:
                    continue
                # The shuffle iterates the physical producer domain. Its
                # source 832-column partitions cannot project into the
                # later logical-K=3200 frame (800 columns per quarter).
                # Certify both copy operands on the domain they execute;
                # the unsplit-K reader's view was checked independently.
                copy_coords, copy_space, copy_frame = (
                    (prod_coords, prod_space, "prod")
                    if padded_axis is not None or local_subrange
                    else (cons_coords, cons_space, "cons")
                )
                src_division = _projected(pv, copy_coords, copy_space, copy_frame)
                dst_division = _projected(cv, copy_coords, copy_space, copy_frame)
                if src_division is None or dst_division is None:
                    continue
                # Distinct per-core views that collapse to one logical work
                # division would codegen as a plain identity copy with the
                # cross-core movement silently omitted (#3926); the solver
                # must never be offered such a pair. A completed reduction
                # is exempt: its source cores are named explicitly.
                if (
                    reduction is None
                    and _unsupported_relayout_transition_reason(
                        src_division, dst_division
                    )
                    is not None
                ):
                    continue
                source_span, destination_span = _span(pv), _span(cv)
                if (
                    source_span is None
                    or destination_span is None
                    or destination_span > capacity
                ):
                    continue
                # The same (source view, destination view, cores, tensor
                # geometry) recurs across structurally identical ops (the
                # unrolled KV blocks of attention).
                key = (
                    pv,
                    cv,
                    reduction,
                    ncores,
                    dst_cores,
                    tuple(device_dims),
                    out_elems,
                    dtype_bytes,
                )
                if key not in pair_costs:
                    if reduction is None:
                        pair_costs[key] = solver_relayout_pair_price(
                            pv,
                            cv,
                            ncores,
                            device_dims,
                            out_elems,
                            dtype_bytes,
                            destination_num_cores=dst_cores,
                        )
                    else:
                        pair_costs[key] = completed_reduction_pair_price(
                            pv,
                            cv,
                            reduction,
                            ncores,
                            device_dims,
                            out_elems,
                            dtype_bytes,
                            destination_num_cores=dst_cores,
                        )
                price = pair_costs[key]
                if price is None:
                    continue
                # An ordinary relayout is offered only at a price the law was
                # fitted for: a gather into a matmul's replicated operand
                # measured well above it outside that range. A copy of a
                # finished split reduction has no fitted price; it is offered
                # at the law's estimate, which measured within 2% of the HBM
                # path it replaces on the replicated matmul-operand geometry
                # (see the PR description).
                if reduction is None and not price.fitted:
                    continue
                # pair_costs is a plan-wide cache keyed on geometry alone
                # (shared across parents), so the trip multiplier is
                # applied to this candidate's own cost, never written
                # back into the cached value.
                cost = price.ns * loop_trip_count
                candidates.append(
                    RelayoutCandidate(
                        parent=parent,
                        consumer=consumer_op.get_name(),
                        source_division=i,
                        consumer_division=j,
                        group=_intern_view_group(parent_groups, cv),
                        source_view=pv,
                        destination_view=cv,
                        cost_ns=cost,
                        source_footprint_bytes=source_span,
                        destination_footprint_bytes=destination_span,
                        reduction=reduction,
                    )
                )
        consumer_costs = None
        cap = config.lx_solver_relayout_groups_per_edge
        if cap > 0 and len({c.group for c in candidates}) > cap:
            try:
                consumer_costs = _relayout_consumer_costs(
                    consumer_op,
                    consumer_divs,
                    parent,
                    candidates,
                    program=program,
                )
            except (ValueError, RuntimeError, TypeError) as exc:
                logger.warning(
                    "relayout shortlist consumer cost unavailable for %s: %s; "
                    "using copy cost only",
                    consumer_op.get_name(),
                    exc,
                )
        sibling_pinned = _sibling_pinned_divisions(parent, parent_op, cd_parent_matches)
        candidates = _cap_relayout_groups(
            parent,
            consumer_op.get_name(),
            candidates,
            consumer_divs,
            consumer_costs,
            sibling_pinned,
        )
        if candidates:
            relayouts[parent] = candidates
            logger.debug(
                "[lx solver relayout] %s -> %s: %d priced candidate pair(s), "
                "cheapest %.1f ns",
                parent,
                consumer_op.get_name(),
                len(candidates),
                min(c.cost_ns for c in candidates),
            )
    return relayouts
