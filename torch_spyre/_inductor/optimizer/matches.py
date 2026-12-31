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

"""Which divisions of the ops that share a buffer agree on how they slice it, so
that the buffer can reside in LX."""

import math
from typing import (
    Callable,
    Optional,
)

from torch._inductor.ir import (
    Operation,
)
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering

from torch_spyre._inductor.pass_utils import (
    PerCoreView,
    op_read_writes,
)
from torch_spyre._inductor.work_division import (
    ResidencyEdge,
    build_residency_edge,
    _view_for_div,
)
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
)

from torch_spyre._inductor.logging_utils import get_inductor_logger
from torch_spyre._inductor.scratchpad.lx_relayout import (
    prefix_lx_contraction_axis,
    local_lx_read_geometry,
)


logger = get_inductor_logger("scratchpad.allocator")


def views_for_divisions(
    op, dep, buf_name, divs: list[CoreDivisionAndTiling], prep_cache: dict
):
    """Per-core views of ``buf_name`` for each candidate division of ``op``.

    The candidate-invariant prep is computed once and shared through
    ``prep_cache``, so cost scales with the op rather than its candidate
    count. A tiled division is reported unrepresentable: these views pair
    clones and relayout copies on core ownership alone, and a tiled
    candidate would also have to agree tile by tile.
    """
    return [
        _view_for_div(op, dep, buf_name, cd, prep_cache)
        if not cd.tile_splits
        else (PerCoreView((), (), num_cores=cd.cores_used), False, False)
        for cd in divs
    ]


def clone_divisions_and_matches(
    input_name: str,
    consumers: list[Operation],
    divisions: dict[str, list[CoreDivisionAndTiling]],
    prep_cache: dict,
    *,
    clone_view_failure: Callable[[PerCoreView], Optional[str]] | None = None,
) -> tuple[list[CoreDivisionAndTiling], dict[str, list[tuple[int, int]]]]:
    """Determine the core divisions which are applicable to the clone
    node based on the read per core views of the clone's consumers.

    A consumer's view is how that consumer slices the input through its own
    loop. The clone writes the same slices through a loop over the input's
    own shape, and ``clone_view_failure`` says why it cannot for a given
    view (``None`` when it can). A view the clone cannot own is offered to
    no consumer: the push would otherwise fail on it after the solve, when
    the LX address is already assigned (issue #7013).

    A consumer that *broadcast-reads* the input -- its view covers fewer
    cores than its division runs, because it splits an axis the input does
    not have -- is skipped. There is no single-base LX broadcast, so the
    cores without a local copy would read stale scratchpad; the same
    predicate rejects the buffer in ``get_ncores_for_buffers``, and by then
    the division is committed and ``apply_plan`` can only raise. This is
    the whole broadcast defense on this edge: unlike a producer-consumer
    edge, a clone has no write-view of its own for
    ``ResidencyEdge.match_pairs`` to compare against, since the clone's
    view *is* the consumer's.

    The applicable core divisions are found and returned as a list of
    ``CoreDivisionAndTiling`` objects. The mapping such that the clone output
    per core view matches a given op's read per core view is returned
    where the mapping exists for each consumer. When solved the parent
    output per core view must match that of all consumers to be placed.
    This forces correctness at solve time rather than pre-pruning by
    finding the intersection of core divisions.
    """
    clone_divs: list[CoreDivisionAndTiling] = []
    clone_views: list[PerCoreView] = []
    unowned_views: list[PerCoreView] = []
    matches: dict[str, list[tuple[int, int]]] = {}
    for consumer in consumers:
        cname = consumer.get_name()
        consumer_divs = divisions[cname]
        rw = op_read_writes(consumer)
        read_dep = next(
            (r for r in rw.reads if r.name == input_name and isinstance(r, MemoryDep)),
            None,
        )
        write = next((w for w in rw.writes if isinstance(w, MemoryDep)), None)
        if read_dep is None or write is None:
            matches[cname] = []
            continue
        views = views_for_divisions(
            consumer, read_dep, input_name, consumer_divs, prep_cache
        )
        pairs: list[tuple[int, int]] = []
        for j, (view, _, repr_ok) in enumerate(views):
            if not repr_ok:
                continue
            # ``num_cores`` is the division's core count; the split product
            # is what the view covers. They differ exactly on a broadcast
            # read (see the docstring).
            if math.prod(f for _, f in view.work_slice_dims) != view.num_cores:
                continue
            k = next(
                (
                    idx
                    for idx, candidate in enumerate(clone_views)
                    if candidate.same_partition(view)
                ),
                None,
            )
            if k is None:
                if any(v.same_partition(view) for v in unowned_views):
                    continue
                failure = clone_view_failure(view) if clone_view_failure else None
                if failure is not None:
                    logger.debug(
                        "[lx input clone] %s: clone cannot own view %s read by %s: %s",
                        input_name,
                        dict(view.work_slice_dims),
                        cname,
                        failure,
                    )
                    unowned_views.append(view)
                    continue
                cd = consumer_divs[j]
                per_sym = cd.splits
                # Project onto the input: a consumer split on an axis the
                # input lacks (e.g. a matmul's free dim) does not slice the
                # input, so it must not count toward the clone's cores.
                # Otherwise the cores_used check below cannot reject a
                # broadcast read.
                read_syms = read_dep.index.free_symbols
                k = len(clone_divs)
                clone_divs.append(
                    CoreDivisionAndTiling.create(
                        splits={
                            sym: split
                            for sym, split in per_sym.items()
                            if split > 1 and sym in read_syms
                        },
                        # A clone op cannot have a reduction split.
                        reduction_syms=frozenset(),
                    )
                )
                clone_views.append(view)
            # No core-count check here: ``same_partition`` already demands
            # equal core counts, and the guard above ties each view's count
            # to its division's.
            pairs.append((k, j))
        matches[cname] = pairs
    # An empty ``clone_divs`` means no consumer matched the clone under any
    # division, so it has no valid core division. Return it empty rather than
    # fabricating a whole-buffer fallback that no consumer matches: the caller
    # drops such a clone (it can never reside), keeping it out of the solver's
    # >=1-division invariant.
    return clone_divs, matches


def parent_residency_edges(
    consumer_op: Optional[Operation],
    parent_names: list[str],
    op_by_name: dict[str, Operation],
    prep_cache: dict,
    residency_by_buf: dict[str, Optional[str]],
    *,
    graph: GraphLowering | None = None,
) -> dict[str, ResidencyEdge]:
    """One :class:`ResidencyEdge` per divided producer this op reads, which
    decides both which candidate pairs are compatible and which producers
    are excluded from matching altogether. A producer with no entry can host
    no residency for this consumer at all."""
    if consumer_op is None:
        return {}
    consumer_reads = op_read_writes(consumer_op).reads
    edges: dict[str, ResidencyEdge] = {}
    for parent in parent_names:
        if parent not in op_by_name:
            continue
        # A padded contraction is legal only through the separately
        # certified physical-width copy, never a direct slicing match.
        if prefix_lx_contraction_axis(op_by_name[parent], consumer_op) is not None:
            continue
        edge = build_residency_edge(
            parent,
            op_by_name[parent],
            consumer_op,
            consumer_reads,
            residency_by_buf.get(parent, "not in graph"),
            prep_cache,
            local_read_geometry=local_lx_read_geometry(
                graph, op_by_name[parent], consumer_op
            )
            if graph is not None
            else None,
        )
        if edge is not None:
            edges[parent] = edge
    return edges


def parent_matches(
    edges: dict[str, ResidencyEdge],
    consumer_divs: list[CoreDivisionAndTiling],
    divisions: dict[str, list[CoreDivisionAndTiling]],
) -> dict[str, list[tuple[int, int]]]:
    """Physical slicing-match pairs for each divided producer this op reads:
    the pair-table materialization of :func:`parent_residency_edges`.

    The pairing is the per-core-view comparison ``get_ncores_for_buffers``
    uses -- correct across reductions/reshapes, where a coeff-keyed
    signature would conflate axes.
    """
    return {
        parent: edge.match_pairs(
            divisions[parent],
            consumer_divs,
        )
        for parent, edge in edges.items()
    }
