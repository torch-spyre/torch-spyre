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
from functools import cached_property
from typing import TYPE_CHECKING, Any

import sympy

from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer

from torch_spyre._inductor import config
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.scratchpad.sog.graph import SpyreOptimizationGraph
from torch_spyre._inductor.scratchpad.sog.tiling import TileAxis, TileSpec

if TYPE_CHECKING:
    from torch_spyre._inductor.cost_model import CostParams
    from torch_spyre._inductor.loop_queries import LoopProgram
    from torch_spyre._inductor.scratchpad.plan_solver import LifetimeBoundBuffer

logger = get_inductor_logger("scratchpad.sog.cost_inputs")


@dataclass(frozen=True)
class CostInputs:
    """The solver's buffers, the pricing ops, and the symbolic features of each
    priced op, keyed by buffer name. ``span_overflow_names`` names the ops whose
    tiling the solve picks from a span-overflow menu."""

    buffers: Sequence["LifetimeBoundBuffer"]
    pricing_operations: Sequence[Any]
    op_features: Mapping[str, Any]
    params: "CostParams"
    span_overflow_names: frozenset[str] = frozenset()

    @staticmethod
    def from_lowering(
        graph: GraphLowering,
        optimization_graph: SpyreOptimizationGraph,
        buffers: Sequence["LifetimeBoundBuffer"],
        pricing_operations: Sequence[Any],
        params: "CostParams",
        *,
        program: "LoopProgram",
        span_overflow_menus: Mapping[str, tuple[TileSpec, ...]] | None = None,
    ) -> "CostInputs":
        """``program`` is ``graph``'s; an op in ``span_overflow_menus`` is priced
        with its menu's tilings (see :func:`extract_menu_op_features`)."""
        from torch_spyre._inductor.scratchpad.sog.solver_inputs import op_buffer_names

        menus = span_overflow_menus or {}
        bufmap = {buf.name: buf for buf in buffers}
        pricing_by_name = {op.get_name(): op for op in pricing_operations}
        # The pricing view swaps a projected direct read in for its consumer
        # (``project_transport_read_copies``). The program holds the graph's op,
        # so a stand-in's trip is asked of the op of the same name.
        graph_op_by_name = {op.get_name(): op for op in graph.operations}
        # Built once, not per op: every op's residency lookup is against this
        # whole-graph map.
        is_lx = {name: buf.sym_is_lx for name, buf in bufmap.items()}
        # Keyed by buffer name, which is what ``predict_bundles`` needs to match
        # features to the ops in each estimated bundle.
        feature_names = [
            name
            for name in op_buffer_names(optimization_graph)
            if isinstance(graph.get_buffer(name), ComputedBuffer)
            and name in bufmap
            and name in pricing_by_name
        ]
        # Logged, not asserted: a buffer absent from ``graph.operations`` drops
        # out of the objective without failing anything.
        unscored = set(feature_names) - {
            getattr(op, "name", None) for op in graph.operations
        }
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
        return CostInputs(
            buffers, pricing_operations, features, params, frozenset(menus)
        )

    @cached_property
    def bundle_terms(self) -> list[tuple[list[str], Any]]:
        """One price term per estimated bundle (see :func:`predict_bundles`), built
        on first use and shared by every reader of these inputs."""
        from torch_spyre._inductor.cost_model import predict_bundles

        return predict_bundles(
            self.pricing_operations, self.op_features, params=self.params
        )

    def priced_buffers(self) -> list["LifetimeBoundBuffer"]:
        """The buffers of the priced ops, in feature order."""
        bufmap = {buf.name: buf for buf in self.buffers}
        return [bufmap[name] for name in self.op_features]

    def span_overflow_buffers(self) -> list["LifetimeBoundBuffer"]:
        """The buffers of the ops on a span-overflow menu, by name."""
        bufmap = {buf.name: buf for buf in self.buffers}
        return [
            bufmap[name] for name in sorted(self.span_overflow_names) if name in bufmap
        ]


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
    from torch_spyre._inductor.scratchpad.plan_solver import CoreDivision
    from torch_spyre._inductor.scratchpad.coarse_tiling import (
        try_resolve_tile_axis_loop_vars,
    )
    from torch_spyre._inductor.scratchpad.sa_cooptimizer import _work_slices
    from torch_spyre._inductor.work_division import _reduction_syms

    op = graph.get_buffer(output_name) if op is None else op
    buffer = buffers[output_name]
    if len(buffer.core_divisions) == 1 and not buffer.sym_tile_counts:
        # One candidate leaves nothing to rank: price it by its own splits.
        (division,) = buffer.core_divisions
    else:
        division = CoreDivision(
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
