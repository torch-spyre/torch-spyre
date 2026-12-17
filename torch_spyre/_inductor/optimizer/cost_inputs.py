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
"""What the cost function reads that is not on the graph yet.

Everything here depends on the division menu or on the solver's buffers, so it is
read from the allocator's own inputs and the lowering. ``CostInputs.from_lowering``
is a lowering read that the builder takes over once the menus are on the graph.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import sympy

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer

from torch_spyre._inductor import config
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.loop_node import flat_view
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.tiling import TileAxis, TileSpec

if TYPE_CHECKING:
    from torch_spyre._inductor.cost_model import CostParams
    from torch_spyre._inductor.loop_queries import LoopProgram
    from torch_spyre._inductor.scratchpad.plan_solver import LifetimeBoundBuffer

logger = get_inductor_logger("optimizer.cost_inputs")


@dataclass(frozen=True)
class CostInputs:
    """The solver's buffers and what is priced over them: the symbolic features of
    each priced op, keyed by buffer name, and the price of each estimated bundle
    (see ``predict_bundles``). ``span_overflow_menus`` holds the tilings the solve
    picks from for the ops on a span-overflow menu."""

    buffers: Sequence["LifetimeBoundBuffer"]
    op_features: Mapping[str, Any]
    bundle_terms: list[tuple[list[str], Any]]
    params: "CostParams"
    span_overflow_menus: Mapping[str, tuple[TileSpec, ...]]

    @staticmethod
    def from_lowering(
        graph: GraphLowering,
        optimization_graph: SpyreOptimizationGraph,
        buffers: Sequence["LifetimeBoundBuffer"],
        params: "CostParams",
        *,
        program: "LoopProgram",
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> "CostInputs":
        """``program`` is ``graph``'s; an op in ``span_overflow_menus`` is priced
        with its menu's tilings (see :func:`extract_menu_op_features`).

        Scored one estimated bundle at a time, not as a single whole-graph kernel:
        bundle membership decides input dedup, the arity derate and the underfill
        derate, so a graph that fuses into several kernels is mispriced when scored
        flat. Feature extraction and the bundle prices are built here, together,
        because either can raise (see the caller's fallback)."""
        from torch_spyre._inductor.cost_model import predict_bundles
        from torch_spyre._inductor.optimizer.solver_inputs import op_buffer_names

        menus = span_overflow_menus or {}
        bufmap = {buf.name: buf for buf in buffers}
        pricing_ops = pricing_operations(graph, buffers)
        pricing_by_name = {op.get_name(): op for op in pricing_ops}
        # The pricing view swaps a projected direct read in for its consumer
        # (``project_transport_read_copies``). The program holds the graph's op,
        # so a stand-in's trip is asked of the op of the same name here.
        operations = flat_view(graph.operations)
        graph_op_by_name = {op.get_name(): op for op in operations}
        # Built once, not per op: every op's residency lookup is against this
        # whole-graph map, and rebuilding it per op turns an O(buffers) cost into
        # O(ops * buffers) on the full graph.
        is_lx = {name: buf.sym_is_lx for name, buf in bufmap.items()}
        # Keyed by buffer name, which is what ``predict_bundles`` needs to match
        # features to the ops in each estimated bundle. The graph's op facts key
        # on ``op.name`` over ``graph.operations``, so every feature here belongs
        # to an op the grouping will see.
        feature_names = [
            name
            for name in op_buffer_names(optimization_graph)
            if isinstance(graph.get_buffer(name), ComputedBuffer)
            and name in bufmap
            and name in pricing_by_name
        ]
        # Logged, not asserted: a buffer absent from ``graph.operations`` drops
        # out of the objective without failing anything, so it has to be visible,
        # but it is not worth killing a plan over. Empty today.
        unscored = set(feature_names) - {getattr(op, "name", None) for op in operations}
        if unscored:
            logger.debug(
                "cost objective omits %d buffer(s) absent from graph.operations: %s",
                len(unscored),
                sorted(unscored),
            )
        features = {
            name: extract_menu_op_features(
                graph,
                name,
                bufmap,
                is_lx,
                program=program,
                op=pricing_by_name[name],
                stands_in_for=stood_in_for(pricing_by_name[name], graph_op_by_name),
                menu=menus.get(name),
            )
            for name in feature_names
        }
        terms = predict_bundles(pricing_ops, features, params=params)
        return CostInputs(buffers, features, terms, params, menus)

    def priced_buffers(self) -> list["LifetimeBoundBuffer"]:
        """The buffers of the priced ops, in feature order."""
        bufmap = {buf.name: buf for buf in self.buffers}
        return [bufmap[name] for name in self.op_features]

    def span_overflow_buffers(self) -> list["LifetimeBoundBuffer"]:
        """The buffers of the ops on a span-overflow menu, by name."""
        bufmap = {buf.name: buf for buf in self.buffers}
        return [
            bufmap[name] for name in sorted(self.span_overflow_menus) if name in bufmap
        ]


def pricing_operations(graph: GraphLowering, buffers: Sequence["LifetimeBoundBuffer"]):
    """The graph's ops as the cost prices them: a direct read that the plan may
    project onto the consumer stands in for it (``project_transport_read_copies``)."""
    from torch_spyre._inductor.read_copy_elision import project_transport_read_copies
    from torch_spyre._inductor.scratchpad.plan_solver import RelayoutCopyBuffer

    return project_transport_read_copies(
        graph,
        {buf.name: [cd.splits for cd in buf.core_divisions] for buf in buffers},
        relayout_sources={
            buf.relayout_parent
            for buf in buffers
            if isinstance(buf, RelayoutCopyBuffer)
        },
    )


def stood_in_for(op: Any, graph_op_by_name: Mapping[str, Any]) -> Any:
    """The graph's op that pricing-view op ``op`` stands in for (a projected direct
    read from ``project_transport_read_copies`` keeps its consumer's name), or
    ``None`` when ``op`` is the graph's own. A stand-in runs where that op runs;
    the program holds only the graph's op."""
    original = graph_op_by_name.get(op.get_name())
    return None if original is None or original is op else original


def extract_menu_op_features(
    graph,
    output_name,
    buffers,
    is_lx,
    *,
    program: "LoopProgram",
    op=None,
    stands_in_for=None,
    menu=None,
):
    """Build symbolic OpFeatures for one ComputedBuffer op (best-effort).

    Same extraction as dump_cost_model.extract_op_features, but keyed off
    each buffer's *symbolic* core-division vars (sym_core_divs) instead of
    concrete values, so the resulting OpFeatures can be fed to
    predict_ops() to build a cost expression over the solver's own
    decision variables. The extractor reads each arg's symbolic residency
    from ``is_lx`` (built once by the caller over all of ``buffers``, not
    per op); ``buffers`` itself supplies this op's own candidate divisions.

    Candidate coarse tilings enter the same way: each tiled axis's
    symbolic count (``sym_tile_counts``) is keyed on the op's own loop
    variable for that axis. With no tiled candidate there are none, and the
    extractor reads the op's committed tiling (its enclosing loops) as before.
    An op with a span-overflow ``menu`` is priced tiled whatever
    ``auto_coarse_tiling`` says: with its concrete tile counts when the menu
    holds one tiling, so the expression keeps no tile-count symbol, and by
    the same symbolic counts when it holds several. An output axis a
    candidate may tile unevenly also carries its padded extent over the
    device extent, ``1 + padding / device`` over the padding symbol
    (``sym_paddings``): the extra output the last tile computes and
    writes (#741 stage 2).

    ``program`` is the graph's; ``stands_in_for`` is the graph's op when
    ``op`` is a pricing view's stand-in for it (see ``extract_op_features``).
    """
    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionAndTiling
    from torch_spyre._inductor.scratchpad.coarse_tiling import (
        try_resolve_tile_axis_loop_vars,
    )
    from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices
    from torch_spyre._inductor.work_division import _reduction_syms

    op = graph.get_buffer(output_name) if op is None else op
    buffer = buffers[output_name]
    division = CoreDivisionAndTiling(
        splits=buffer.sym_core_divs,
        reduction_syms=_reduction_syms(op, buffer.sym_core_divs),
    )
    ws = _work_slices(op, division)
    sym_tiling: dict = {}
    sym_padding: dict = {}
    if menu is not None and len(menu) == 1:
        (only,) = menu
        loop_vars, reason = try_resolve_tile_axis_loop_vars(op, only)
        if loop_vars is None:
            raise Unsupported(reason)
        for var, axis in zip(loop_vars, only.axes):
            sym_tiling[var] = sym_tiling.get(var, 1) * axis.count
            if not axis.is_reduction and axis.host_dim in buffer.padded_extents:
                _, device = buffer.padded_extents[axis.host_dim]
                padded = buffer.padded_extent(axis.host_dim, only)
                sym_padding[var] = sympy.Rational(padded, device)
    elif menu is not None or config.auto_coarse_tiling:
        for (host_dim, is_reduction), symbol in buffer.sym_tile_counts.items():
            spec = TileSpec((TileAxis(host_dim, 1, is_reduction),))
            loop_vars, reason = try_resolve_tile_axis_loop_vars(op, spec)
            if loop_vars is None:
                raise Unsupported(reason)
            (var,) = loop_vars
            sym_tiling[var] = sym_tiling.get(var, 1) * symbol
            padding = buffer.sym_paddings.get(host_dim)
            if not is_reduction and padding is not None:
                _, device = buffer.padded_extents[host_dim]
                sym_padding[var] = 1 + padding / device
    return extract_op_features(
        op,
        ws,
        program=program,
        stands_in_for=stands_in_for,
        is_lx=is_lx,
        sym_tiling=sym_tiling or None,
        sym_padding=sym_padding or None,
        candidate_work_slices=[
            _work_slices(op, candidate) for candidate in buffer.core_divisions
        ],
    )
