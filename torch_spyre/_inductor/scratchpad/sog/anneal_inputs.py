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

"""The one place the SA family reads the allocator's buffers: it turns each
``CoreDivisionBuffer`` into the plain record the annealer moves over.

What the annealer used to ask the lowering at solve time is answered here, once:
each op's divisions and tilings as a table of the legal split maps, each edge's
compatible pairs and the division across it for each division, and which pairs of
tilings read a producer tile by tile."""

import itertools
import math
from collections.abc import Sequence
from dataclasses import replace

from torch_spyre._inductor.scratchpad.plan_solver import (
    CoreDivision,
    CoreDivisionBuffer,
    RelayoutCopyBuffer,
)
from torch_spyre._inductor.scratchpad.sa_cooptimizer import (
    AnnealBox,
    AnnealNode,
    DivisionSpace,
    NodeSymbols,
    TileAlignment,
    ViewTables,
    _canonical_key,
    _split_key,
)
from torch_spyre._inductor.scratchpad.sog.tiling import TileSpec
from torch_spyre._inductor.work_division import OpSplitSpace, ResidencyEdge

_UNTILED = TileSpec()


def _legal_split_maps(space: OpSplitSpace, tiling: TileSpec) -> list[tuple[int, ...]]:
    """Every split map ``space`` admits under ``tiling``, as a factor per axis.

    The factors are drawn from the tiling's own domains, and a partial product
    past the core budget is cut off, since the budget is one of the things
    legality asks."""
    domains = space.factor_domains_at(tiling)
    axes = space.axes
    budget = space.context.max_cores
    found: list[tuple[int, ...]] = []

    def extend(prefix: tuple[int, ...]) -> None:
        if len(prefix) == len(axes):
            if space.admits(dict(zip(axes, prefix)), tiling):
                found.append(prefix)
            return
        for factor in domains[axes[len(prefix)]]:
            if budget is None or math.prod(prefix) * factor <= budget:
                extend((*prefix, factor))

    extend(())
    return found


def _division_space(space: OpSplitSpace) -> DivisionSpace:
    """``space`` as plain data: the tilings the op may take, and under each the
    legal factors per axis and the legal split maps."""
    admitted = [_UNTILED]
    if space.tiling is not None:
        admitted += [
            spec
            for spec in space.tiling.enumerate()
            if not spec.is_untiled and space.admits_tiling(spec)
        ]
    return DivisionSpace(
        axes=tuple(space.axes),
        output_axes=space.output_axes,
        domains={
            spec: {
                axis: tuple(factors)
                for axis, factors in space.factor_domains_at(spec).items()
            }
            for spec in admitted
        },
        legal={spec: frozenset(_legal_split_maps(space, spec)) for spec in admitted},
        tiling_neighbours={
            spec: tuple(
                option for option in space.tiling_options(spec) if option in admitted
            )
            for spec in admitted
        },
        tile_counts=None
        if space.tiling is None
        else {dim: tuple(counts) for dim, counts in space.tiling.output_counts.items()},
    )


def _reachable_divisions(
    space: OpSplitSpace, plain: DivisionSpace, menu: Sequence[CoreDivision]
) -> list[CoreDivision]:
    """The divisions a search over ``plain`` can hold: every legal one, and the
    op's menu, which holds the division it starts from and the ones a relayout
    names, whether or not they are legal."""
    divisions = {_canonical_key(division): division for division in menu}
    for tiling, legal in plain.legal.items():
        for factors in legal:
            division = space.division(dict(zip(plain.axes, factors)), tiling)
            divisions.setdefault(_canonical_key(division), division)
    return list(divisions.values())


def _specs(buffer: CoreDivisionBuffer) -> list[TileSpec]:
    """The tilings ``buffer``'s op can be under: untiled, and those of its menu and
    of its split space."""
    specs = {_UNTILED}
    specs.update(division.tiling for division in buffer.core_divisions)
    if buffer.division_space is not None and buffer.division_space.tiling is not None:
        specs.update(
            spec
            for spec in buffer.division_space.tiling.enumerate()
            if buffer.division_space.admits_tiling(spec)
        )
    return list(specs)


def _view_tables(
    edge: ResidencyEdge,
    parent: CoreDivisionBuffer,
    child: CoreDivisionBuffer,
    parent_plain: DivisionSpace,
    child_plain: DivisionSpace,
    alignment: TileAlignment | None,
) -> ViewTables:
    """What :class:`ResidencyEdge` answers for ``parent -> child``, for every
    division either end can hold."""
    assert parent.division_space is not None and child.division_space is not None
    parents = _reachable_divisions(
        parent.division_space, parent_plain, parent.core_divisions
    )
    children = _reachable_divisions(
        child.division_space, child_plain, child.core_divisions
    )

    def carried(division: CoreDivision) -> CoreDivision:
        if alignment is None or alignment.aligned(division.tiling, division.tiling):
            return division
        return replace(division, tiling=_UNTILED)

    parent_by_splits = {_split_key(_canonical_key(d)): d for d in parents}
    child_by_splits = {_split_key(_canonical_key(d)): d for d in children}
    parent_keys, child_keys = list(parent_by_splits), list(child_by_splits)
    pairs = edge.compatible_split_pairs(
        [parent_by_splits[key].splits for key in parent_keys],
        [child_by_splits[key].splits for key in child_keys],
    )
    return ViewTables(
        pairs=frozenset((parent_keys[i], child_keys[j]) for i, j in pairs),
        down={
            _canonical_key(division): edge.consumer_division_for(
                carried(division), child.division_space
            )
            for division in parents
        },
        up={
            _canonical_key(division): edge.parent_division_for(
                carried(division), parent.division_space
            )
            for division in children
        },
    )


def _tile_alignment(
    buffer: CoreDivisionBuffer, parent: CoreDivisionBuffer, name: str
) -> TileAlignment:
    """Which pairs of tilings, ``parent``'s then ``buffer``'s, read ``name`` tile by
    tile."""
    reads = buffer.tile_reads[name]
    return TileAlignment(
        frozenset(
            (producer, consumer)
            for producer, consumer in itertools.product(_specs(parent), _specs(buffer))
            if reads.aligned(producer, consumer)
        )
    )


def anneal_nodes(buffers: Sequence[CoreDivisionBuffer]) -> list[AnnealNode]:
    """One plain record per buffer, in order. This is the only place the annealer's
    inputs read the buffers' lowering-backed fields."""
    by_name = {buffer.name: buffer for buffer in buffers}
    plain = {
        buffer.name: _division_space(buffer.division_space)
        for buffer in buffers
        if buffer.division_space is not None
    }
    nodes = []
    for buffer in buffers:
        tile_reads = {
            name: _tile_alignment(buffer, by_name[name], name)
            for name in buffer.tile_reads
            if name in by_name
        }
        views = {
            name: _view_tables(
                edge,
                by_name[name],
                buffer,
                plain[name],
                plain[buffer.name],
                tile_reads.get(name),
            )
            for name, edge in buffer.residency_edges.items()
            if name in plain and buffer.name in plain
        }
        nodes.append(
            AnnealNode(
                box=AnnealBox(
                    name=buffer.name,
                    uses=tuple(buffer.uses),
                    first_use_is_read=buffer.first_use_is_read,
                    in_place_parents=tuple(buffer.in_place_parents),
                    residency_reason=buffer.residency_reason,
                    lifetime=buffer.lifetime,
                    lx_view=buffer.lx_view,
                ),
                size=buffer.size,
                boundary=buffer.boundary,
                parents=tuple(buffer.parents),
                op_position=buffer.op_position,
                divisions=tuple(buffer.core_divisions),
                symbols=NodeSymbols(
                    buffer.sym_is_lx,
                    buffer.sym_division,
                    buffer.sym_core_divs,
                    buffer.sym_tile_counts,
                    buffer.sym_paddings,
                ),
                space=plain.get(buffer.name),
                pairs={
                    name: tuple((int(a), int(b)) for a, b in matches)
                    for name, matches in buffer.cd_parent_matches.items()
                },
                views=views,
                tile_reads=tile_reads,
                relayout_parent=buffer.relayout_parent
                if isinstance(buffer, RelayoutCopyBuffer)
                else None,
                candidates=tuple(buffer.candidates)
                if isinstance(buffer, RelayoutCopyBuffer)
                else (),
                tile_sizes=dict(buffer.tile_sizes),
                padded_extents=dict(buffer.padded_extents),
            )
        )
    return nodes
