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
the menus exist.

An option indexes the menus of its two ops, where a menu that may be pinned lists its
pin last, so the solve keeps the options of the entries it keeps (``solver_inputs``).
"""

import math
from collections.abc import Mapping
from typing import Any, Optional

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import Operation

from torch_spyre._inductor import config
from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_facts import is_looped
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.op_spec import TensorWorkDivision
from torch_spyre._inductor.pass_utils import op_read_writes
from torch_spyre._inductor.scratchpad.lx_relayout import (
    _unsupported_relayout_transition_reason,
    core_domain_rejection,
    grouped_gather_rejection,
    local_lx_subrange_certificate,
    local_lx_subrange_geometry,
    partition_footprint,
    prefix_lx_contraction_axis,
    solver_relayout_edge_context,
    solver_relayout_pair_cost,
    work_division_from_view,
)
from torch_spyre._inductor.scratchpad.sog.division_inputs import core_division
from torch_spyre._inductor.scratchpad.sog.division_pairs import views_for_divisions
from torch_spyre._inductor.scratchpad.sog.solve_facts import (
    DivisionMenu,
    RelayoutEdge,
    RelayoutOption,
    RelayoutPricing,
    SolveFacts,
)

logger = get_inductor_logger("scratchpad.relayout_edges")


def _is_coarse_tiled(op: Any) -> bool:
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
    from torch_spyre._inductor.cost_features import (
        extract_op_features,
        feature_memo,
    )
    from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices

    is_lx = {dep.name: False for dep in op_read_writes(consumer_op).reads}
    is_lx[consumer_op.get_name()] = False
    is_lx[parent] = True
    candidate_work_slices = [
        _work_slices(consumer_op, division) for division in consumer_divs
    ]
    # The same op under every division: what its reads alone decide is
    # derived once (``feature_memo``), and nothing here mutates the graph.
    with feature_memo():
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


def read_relayout_edges(
    lowering: GraphLowering,
    menus: Mapping[str, DivisionMenu],
    facts: SolveFacts,
    pricing: RelayoutPricing,
    *,
    program: LoopProgram,
) -> dict[str, dict[str, RelayoutEdge]]:
    """The relayout options of every producer a consumer reads, over the full
    ``menus``; empty where the solve does not decide relayouts. A producer the solve
    can never keep in LX has none. ``program`` is the lowering's; it scales an
    option's copy cost by how often the producer runs."""
    if not config.lx_solver_relayout or config.ktir_emitter:
        return {}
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
        # Relayout prices by geometry, shared by every edge of this read.
        self.pair_costs: dict[tuple, Optional[float]] = {}
        self.op_by_name = {op.get_name(): op for op in lowering.operations}
        self.divisions = {
            name: [core_division(option) for option in menu.options]
            for name, menu in menus.items()
        }
        self.prep_cache: dict = {}

    def _may_reside(self, name: str) -> bool:
        buffer = self.facts.buffers[name]
        return buffer.residency_reason is None or buffer.tiled_residency_reason is None

    def read(self) -> dict[str, dict[str, RelayoutEdge]]:
        relayouts = {}
        for name, buffer in self.facts.buffers.items():
            if buffer.tick is None:
                continue
            edges = {}
            for parent in dict.fromkeys(buffer.read_names):
                if parent not in self.op_by_name or not self._may_reside(parent):
                    continue
                edge = self._edge(self.op_by_name[name], parent)
                if edge is not None:
                    edges[parent] = edge
            if edges:
                relayouts[name] = edges
        return relayouts

    def _edge(self, consumer_op: Operation, parent: str) -> Optional[RelayoutEdge]:
        graph = self.lowering
        parent_op = self.op_by_name[parent]
        padded_axis = prefix_lx_contraction_axis(parent_op, consumer_op)
        context = solver_relayout_edge_context(
            graph, parent_op, consumer_op, parent, self.op_by_name, program=self.program
        )
        if context is None:
            return None
        write_dep, read_dep, prod_coords, cons_coords, prod_space, cons_space = context
        local_subrange = (
            local_lx_subrange_geometry(graph, parent_op, consumer_op) is not None
        )
        parent_divs = self.divisions[parent]
        consumer_divs = self.divisions[consumer_op.get_name()]
        # Same per-candidate view screens as read_division_pairs: the source
        # gets LX-pinned exactly like a matched producer, so the same
        # coherence bars apply (partial-reduction write, unrepresentable
        # slicing). Movement is checked on the complete per-core views.
        prod_views: list[Optional[PerCoreView]] = [
            view if repr_ok and not partial else None
            for view, partial, repr_ok in views_for_divisions(
                parent_op, write_dep, parent, parent_divs, self.prep_cache
            )
        ]
        cons_views: list[Optional[PerCoreView]] = [
            view if repr_ok else None
            for view, _partial, repr_ok in views_for_divisions(
                consumer_op, read_dep, parent, consumer_divs, self.prep_cache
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
        loop_trip_count = self.program.executions_estimate(parent_op)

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
        view_groups: dict[object, int] = {}
        for i, pv in enumerate(prod_views):
            if pv is None or _candidate_tiled(parent_divs[i]):
                continue
            for j, cv in enumerate(cons_views):
                # Physical ownership, not structural equality: two slot
                # spellings of one partition are a match, never a shuffle.
                if cv is None or pv.same_partition(cv):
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
                # must never be offered such a pair.
                if (
                    _unsupported_relayout_transition_reason(src_division, dst_division)
                    is not None
                ):
                    continue
                source_span, destination_span = _span(pv), _span(cv)
                if (
                    source_span is None
                    or destination_span is None
                    or destination_span > self.pricing.capacity_bytes
                ):
                    continue
                # The same (source view, destination view, cores, tensor
                # geometry) recurs across structurally identical ops (the
                # unrolled KV blocks of attention).
                key = (
                    pv,
                    cv,
                    ncores,
                    dst_cores,
                    tuple(device_dims),
                    out_elems,
                    dtype_bytes,
                )
                if key not in self.pair_costs:
                    self.pair_costs[key] = solver_relayout_pair_cost(
                        pv,
                        cv,
                        ncores,
                        device_dims,
                        out_elems,
                        dtype_bytes,
                        destination_num_cores=dst_cores,
                    )
                cost = self.pair_costs[key]
                if cost is None:
                    continue
                # pair_costs is a read-wide cache keyed on geometry alone
                # (shared across parents), so the trip multiplier is
                # applied to this candidate's own cost, never written
                # back into the cached value.
                cost = cost * loop_trip_count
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
                    )
                )
        if not options:
            return None
        consumer_costs = None
        cap = config.lx_solver_relayout_groups_per_edge
        if cap > 0 and len(view_groups) > cap:
            try:
                consumer_costs = relayout_consumer_costs(
                    consumer_op,
                    consumer_divs,
                    parent,
                    options,
                    self.pricing.cost_params,
                    program=self.program,
                )
            except (ValueError, RuntimeError, TypeError) as exc:
                logger.warning(
                    "relayout shortlist consumer cost unavailable for %s: %s; "
                    "using copy cost only",
                    consumer_op.get_name(),
                    exc,
                )
        return RelayoutEdge(tuple(options), _is_coarse_tiled(parent_op), consumer_costs)
