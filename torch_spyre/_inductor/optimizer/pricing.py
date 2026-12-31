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

"""How LX planning calls the cost model: its parameters, and the view of the
program it prices, where a removable read copy is a direct read."""

from collections.abc import Mapping
from typing import Any

from torch._inductor.ir import Operation

from torch_spyre._inductor.cost_model import CostParams
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor.optimizer.steps import Relayout
from torch_spyre._inductor.optimizer.symbols import Sym

#: The cost model as LX planning prices with it.
COST_PARAMS = CostParams(
    # we need a expression of both compute, mem_t
    # whereas the default gives max(compute, mem_t)
    # which optimizes compute only when there's a matmul
    overlap_gamma=0.46,
    use_bundled_cost_model=False,
    # The coarse underfill and LX-spill derates: zero exponents drop the tile height
    # from both (``rpc**0 == 1``) and the 1.0 cap pins the underfill there, so each
    # derate is exactly 1. The annealer can price their fractional powers of a
    # symbolic tile height, and so can CP-SAT now that its objective is lowered from
    # tables, but the derates mislead: the underfill derate divides a whole bundle's
    # memory term by the efficiency of its smallest tile, which over-prices a tile
    # several times over on real decoder blocks.
    coarse_underfill_exp=0.0,
    coarse_underfill_col_exp=0.0,
    coarse_underfill_cap=1.0,
    lx_spill_exp=0.0,
    mm_spill_ws_exp=0.0,
    # The loop-invariant re-read: ``read_bytes`` charges a tiled matmul's invariant
    # operand once per iteration through its ``loop_factor``. With the separate
    # re-read term off, ``predict_ops`` keeps those repeats in the base read ``R``
    # at the peak rate (see ``cost_model._loop_reread_base_bytes``) instead of
    # pricing them with the fitted ``loop_reread_scale`` term.
    loop_reread_scale=0.0,
)


def stood_in_for(op: Any, graph_op_by_name: Mapping[str, Any]) -> Any:
    """The graph's op that pricing-view op ``op`` stands in for (a projected direct
    read from ``project_transport_read_copies`` keeps its consumer's name), or
    ``None`` when ``op`` is the graph's own. A stand-in runs where that op runs;
    the program holds only the graph's op."""
    original = graph_op_by_name.get(op.get_name())
    return None if original is None or original is op else original


def direct_read_candidates_priced(
    op,
    divisions,
    buffers,
    *,
    program: LoopProgram,
    stands_in_for: Operation | None,
) -> bool:
    """Whether every candidate division of ``op``, the projected direct read
    standing in for ``stands_in_for`` (the graph's op), has a transport
    price. The trip is asked of ``stands_in_for``: ``program`` does not hold
    ``op``."""
    from torch_spyre._inductor.cost_model import transport_dma_cost_available
    from torch_spyre._inductor.cost_features import extract_op_features
    from torch_spyre._inductor.optimizer.solver.sa_cooptimizer import _work_slices

    if op is None or not any(buf.name == op.get_name() for buf in buffers):
        return False
    is_lx = {buf.name: Sym.is_lx(buf.name) for buf in buffers}
    return all(
        transport_dma_cost_available(
            extract_op_features(
                op,
                _work_slices(op, division),
                program=program,
                stands_in_for=stands_in_for,
                is_lx=is_lx,
            ),
            COST_PARAMS,
        )
        for division in divisions
    )


def pricing_operations(graph, buffers):
    from torch_spyre._inductor.read_copy_elision import (
        project_transport_read_copies,
    )

    return project_transport_read_copies(
        graph,
        {buf.name: [cd.splits for cd in buf.core_divisions] for buf in buffers},
        relayout_sources={
            buf.relayout_parent for buf in buffers if isinstance(buf, Relayout)
        },
    )
