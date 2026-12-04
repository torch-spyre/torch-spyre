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

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TileAxis:
    """One coarse-tiling level.

    ``host_dim`` is a *positional* index: into ``op_out_coords(op)`` for an
    output axis, or into the op's ordered reduction loop variables (see
    :func:`wsr.coarse_tile.reduction_loop_vars`) for a reduction axis.
    ``is_reduction`` selects which frame ``host_dim`` indexes. ``count`` is the
    split factor -- how many equal tiles the axis is cut into.
    """

    host_dim: int
    count: int
    is_reduction: bool = False


@dataclass(frozen=True)
class TileSpec:
    """An ordered, outermost-first tuple of :class:`TileAxis` levels.

    Ordered -- where the core-division splits are dicts and so order-free --
    because tile levels *nest*: swapping two levels is a different plan. Frozen
    and hashable. The empty spec is *untiled*, and is the inert default every
    :class:`CoreDivision` carries unless a solver chose otherwise.
    """

    axes: tuple[TileAxis, ...] = ()

    @property
    def is_untiled(self) -> bool:
        return not self.axes

    @property
    def depth(self) -> int:
        """Number of nested tile levels."""
        return len(self.axes)

    @property
    def tile_count(self) -> int:
        """Total number of loop tiles across every level (all axes)."""
        return math.prod(a.count for a in self.axes)

    @property
    def level_counts(self) -> tuple[int, ...]:
        """Trip count of each level, outermost first: the loop nest alone,
        without the dims it tiles. ``host_dim`` is positional in each op's own
        output, so two specs can be equal and tile different dims of a buffer
        they share, or differ and tile the same one. Ops therefore share a loop
        group on equal nests (``derive_tiling_groups``), and whether a consumer
        reads its producer tile by tile is checked per edge."""
        return tuple(a.count for a in self.axes)

    @property
    def output_tile_count(self) -> int:
        """Product of the split factors over output (non-reduction) axes only.

        This is the factor by which a tiled op's own per-tile scratch shrinks,
        and so the factor :attr:`CoreDivisionBuffer.min_footprint` divides by. A
        reduction-tiled level does *not* shrink that buffer -- the op's own
        output is the accumulator, which keeps the full output extent -- so
        reduction axes are excluded here even though they count in
        :attr:`tile_count`.
        """
        return math.prod(a.count for a in self.axes if not a.is_reduction)

    def count_for(self, key: tuple[int, bool]) -> int:
        """Total split factor this spec puts on the axis ``key``, a
        ``(host_dim, is_reduction)`` pair; 1 for an axis it does not tile."""
        return math.prod(
            a.count for a in self.axes if (a.host_dim, a.is_reduction) == key
        )

    @property
    def is_clean(self) -> bool:
        """True when no reduction axis is tiled, so every tile produces a
        finished slice of the output rather than a partial accumulation.

        Landed with stage 1 and removed again by #4519 as unused; the
        solver-driven tiling path in ``CoOptimizingAllocator._tiling_candidates``
        is the caller that makes it live, and it is the single filter that keeps
        reduction tilings (numerically fragile on e.g. softmax's max/sum) out of
        the candidate menu."""
        return not any(a.is_reduction for a in self.axes)

    @property
    def label(self) -> str:
        if not self.axes:
            return "untiled"
        return "/".join(
            f"{'~' if a.is_reduction else ''}d{a.host_dim}:{a.count}" for a in self.axes
        )
