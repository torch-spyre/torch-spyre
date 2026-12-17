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

"""The relayout options of each producer and consumer, read from the lowering once
the menus exist, with the views they are interned by and the priced shortlist of a
consumer.

An option indexes the menus of its two ops, where a menu that may be pinned lists its
pin last, so the solve keeps the options of the entries it keeps (``solver_inputs``).
"""

import math
from collections.abc import Mapping
from typing import Any, Optional

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import Operation

from torch_spyre._inductor import config
from torch_spyre._inductor.core_mapping import CompletedReduction, PerCoreView
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_facts import is_looped
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.op_spec import TensorWorkDivision
from torch_spyre._inductor.optimizer.division_pairs import views_for_divisions
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.optimizer.division_inputs import core_division
from torch_spyre._inductor.optimizer.solve_facts import (
    DivisionMenu,
    RelayoutEdge,
    RelayoutOption,
    RelayoutPricing,
    SolveFacts,
)
from torch_spyre._inductor.pass_utils import op_read_writes
from torch_spyre._inductor.scratchpad.lx_relayout import (
    RelayoutPrice,
    _unsupported_relayout_transition_reason,
    completed_reduction_pair_price,
    core_domain_rejection,
    grouped_gather_rejection,
    local_lx_subrange_certificate,
    local_lx_subrange_geometry,
    partition_footprint,
    prefix_lx_contraction_axis,
    solver_relayout_edge_context,
    solver_relayout_pair_price,
    work_division_from_view,
)
from torch_spyre._inductor.scratchpad.boundary_clones import _drained_accesses
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionAndTiling
from torch_spyre._inductor.work_division import _completed_reduction_for_div

logger = get_inductor_logger("scratchpad.relayout_edges")


def is_coarse_tiled(op: Any) -> bool:
    return is_looped(op)


def intern_view_group(groups: dict[object, int], view: PerCoreView) -> int:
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


def relayout_consumer_costs(
    consumer_op,
    consumer_divs,
    parent,
    candidates,
    cost_params: CostParams,
    *,
    program: LoopProgram,
):
    """Reuse the execution model to shortlist copies feeding this consumer.

    Price this input in LX and the remaining arguments in HBM. The solver
    still decides their actual placement and prices complete bundles.
    Extract once per consumer division, not once per source/destination pair.
    """
    from torch_spyre._inductor.cost_model import predict_ops
    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices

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
                params=cost_params,
            )
        )
        for j in sorted({c.consumer_division for c in candidates})
    }


def read_relayout_edge(
    graph: GraphLowering,
    consumer_op: Operation,
    parent: str,
    consumer_divs: list[CoreDivisionAndTiling],
    parent_divs: list[CoreDivisionAndTiling],
    op_by_name: dict[str, Operation],
    prep_cache: dict,
    pair_costs: dict[tuple, Optional[RelayoutPrice]],
    capacity_bytes: int,
    cost_params: CostParams,
    *,
    program: LoopProgram,
    consumer_chosen: int | None = None,
) -> RelayoutEdge | None:
    """The relayout options of ``consumer_op``'s read of ``parent``, over the two
    ops' divisions, in the order ``(parent division, consumer division)``; ``None``
    where there is none.

    Sibling of the division pairs, which record the divisions whose per-core views
    are EQUAL (residency is free): this records those whose views DIFFER but are
    relayout-compatible, so the producer could stay LX-resident by paying a shuffle,
    priced by the fitted relayout law. The division-independent edge gates (single
    non-indirect write, activation source, pointwise-or-matmul consumer, ...) mirror
    ``collect_lx_relayout_plans``, with one addition that only this path has: the sum
    after a counted loop may read a copy of the loop's carry
    (``solver_relayout_edge_context``). The per-pair gates (permutation
    compatibility, projectable ownership on both frames, the law's fitted split
    range) live in ``solver_relayout_pair_price``. ``capacity_bytes`` is the per-core
    LX a destination must fit.

    ``pair_costs`` caches ``solver_relayout_pair_price`` by geometry; the caller owns
    it. ``program`` is the graph's; it scales an option's copy cost by how often the
    parent runs.

    Where the consumer's menu also lists a division the solve may only take later (a
    pin, last), ``consumer_chosen`` is the number of leading divisions it chooses from
    now (default: all). The shortlist is priced over those alone, and for every one of
    them any producer division reaches, so it is complete for whichever producer
    divisions the solve keeps.
    """
    parent_op = op_by_name[parent]
    padded_axis = prefix_lx_contraction_axis(parent_op, consumer_op)
    context = solver_relayout_edge_context(
        graph, parent_op, consumer_op, parent, op_by_name, program=program
    )
    if context is None:
        return None
    write_dep, read_dep, prod_coords, cons_coords, prod_space, cons_space = context
    local_subrange = (
        local_lx_subrange_geometry(graph, parent_op, consumer_op) is not None
    )
    # Same per-candidate view screens as producer_division_pairs: the source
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

    options: list[RelayoutOption] = []
    # The destination views the options land on, by physical ownership: the
    # edge's groups, which the shortlist is only needed past a cap on.
    view_groups: dict[object, int] = {}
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
                and local_lx_subrange_certificate(graph, parent_op, consumer_op, cv, cv)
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
                and _unsupported_relayout_transition_reason(src_division, dst_division)
                is not None
            ):
                continue
            source_span, destination_span = _span(pv), _span(cv)
            if (
                source_span is None
                or destination_span is None
                or destination_span > capacity_bytes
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
            # pair_costs is a cache keyed on geometry alone
            # (shared across parents), so the trip multiplier is
            # applied to this candidate's own cost, never written
            # back into the cached value.
            cost = price.ns * loop_trip_count
            intern_view_group(view_groups, cv)
            options.append(
                RelayoutOption(
                    source_division=i,
                    consumer_division=j,
                    source_view=pv,
                    destination_view=cv,
                    cost_ns=cost,
                    source_footprint_bytes=source_span,
                    destination_footprint_bytes=destination_span,
                    reduction=reduction,
                )
            )

    if not options:
        return None
    consumer_costs = None
    cap = config.lx_solver_relayout_groups_per_edge
    consumers = len(consumer_divs) if consumer_chosen is None else consumer_chosen
    chosen = [option for option in options if option.consumer_division < consumers]
    chosen_groups: dict[object, int] = {}
    for option in chosen:
        intern_view_group(chosen_groups, option.destination_view)
    if cap > 0 and len(chosen_groups) > cap:
        try:
            consumer_costs = relayout_consumer_costs(
                consumer_op,
                consumer_divs[:consumers],
                parent,
                chosen,
                cost_params,
                program=program,
            )
        except (ValueError, RuntimeError, TypeError) as exc:
            logger.warning(
                "relayout shortlist consumer cost unavailable for %s: %s; "
                "using copy cost only",
                consumer_op.get_name(),
                exc,
            )
    return RelayoutEdge(tuple(options), is_coarse_tiled(parent_op), consumer_costs)


def read_relayout_edges(
    lowering: GraphLowering,
    menus: Mapping[str, DivisionMenu],
    facts: SolveFacts,
    pricing: RelayoutPricing,
    *,
    program: LoopProgram,
) -> dict[str, dict[str, RelayoutEdge]]:
    """The relayout options of every producer a consumer reads, over the full
    ``menus``, keyed by consumer and then by producer in the order the consumer reads
    them. A producer the solve can never keep in LX has none. ``program`` is the
    lowering's.

    An option indexes the menus of its two ops, where a menu that may be pinned lists
    its pin last, so the solve keeps the options of the entries it keeps
    (``solver_inputs``).
    """
    return _RelayoutReader(lowering, menus, facts, pricing, program).read()


class _RelayoutReader:
    def __init__(
        self,
        lowering: GraphLowering,
        menus: Mapping[str, DivisionMenu],
        facts: SolveFacts,
        pricing: RelayoutPricing,
        program: LoopProgram,
    ) -> None:
        self.lowering = lowering
        self.facts = facts
        self.pricing = pricing
        self.program = program
        self.op_by_name = {op.get_name(): op for op in all_ops(lowering.operations)}
        self.divisions = {
            name: [core_division(option) for option in menu.options]
            for name, menu in menus.items()
        }
        # How many leading entries of a menu the solve chooses from while no pin is
        # taken, and the ops whose menu tiles one of them.
        self.chosen = {name: len(menu.candidates) for name, menu in menus.items()}
        self.tileable = {
            name
            for name, menu in menus.items()
            if any(not option.tiling.is_untiled for option in menu.candidates)
        }
        # The reads no relayout serves: a collective's read of a drained carry reads
        # the drain instead, and a carry's own writers and readers through an
        # update are tied to its storage by ownership, which a copy cannot satisfy.
        drained = _drained_accesses(facts.drain_plans)
        self.unserved = {
            (consumer, storage)
            for storage, consumers in drained.items()
            for consumer in consumers
        }
        pairs = facts.pairs
        self.unserved.update(
            (writer, write.storage_name) for writer, write in pairs.carry_writes.items()
        )
        self.unserved.update(
            (consumer, storage)
            for consumer, storages in pairs.carry_reads.items()
            for storage in storages
        )
        self.prep_cache: dict = {}
        # Relayout prices by geometry, shared by every edge of this read.
        self.pair_costs: dict[tuple, Optional[RelayoutPrice]] = {}

    def _may_reside(self, name: str) -> bool:
        """The verdict the solve takes for the op: the tiled one where its menu
        tiles it, as ``residency_by_buffer`` does."""
        buffer = self.facts.buffers[name]
        reason = (
            buffer.tiled_residency_reason
            if name in self.tileable
            else buffer.residency_reason
        )
        return reason is None

    def read(self) -> dict[str, dict[str, RelayoutEdge]]:
        relayouts: dict[str, dict[str, RelayoutEdge]] = {}
        for name, buffer in self.facts.buffers.items():
            if buffer.tick is None or name not in self.divisions:
                continue
            consumer_op = self.op_by_name[name]
            edges = {}
            for parent in dict.fromkeys(buffer.read_names):
                if (
                    parent not in self.op_by_name
                    or parent not in self.divisions
                    or (name, parent) in self.unserved
                    or not self._may_reside(parent)
                ):
                    continue
                edge = read_relayout_edge(
                    self.lowering,
                    consumer_op,
                    parent,
                    self.divisions[name],
                    self.divisions[parent],
                    self.op_by_name,
                    self.prep_cache,
                    self.pair_costs,
                    self.pricing.capacity_bytes,
                    self.pricing.cost_params,
                    program=self.program,
                    consumer_chosen=self.chosen[name],
                )
                if edge is not None:
                    edges[parent] = edge
            if edges:
                relayouts[name] = edges
        return relayouts
