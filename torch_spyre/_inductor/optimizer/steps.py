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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, ClassVar

from torch_spyre._inductor.core_mapping import PerCoreView
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.optimizer.division_frame import (
    CoarseTileLocal,
    DivisionFrame,
)
from torch_spyre._inductor.optimizer.flags import Restriction

if TYPE_CHECKING:
    from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
    from torch_spyre._inductor.work_division import Axis, CoreDivision
    from torch_spyre._inductor.optimizer.solve_facts import DivisionMenu
    from torch_spyre._inductor.optimizer.tiling import TileSpec


class Memory(Enum):
    LX = "lx"
    HBM = "hbm"


@dataclass(eq=False, kw_only=True)
class Step(ABC):
    """One transform on a data edge. Never instantiated; each kind subclasses it.

    ``layout`` and ``view`` are what the step writes; ``None`` keeps the input's.
    ``position`` is the step's place on its edge, ``None`` for the solve to decide.
    ``name`` is the op's buffer name when the step was already an op. ``footprint``
    is the per-core bytes the solve placed, ``None`` while undecided. ``live_from``
    and ``live_until`` are the steps its lifetime starts at and is held to when that
    is not its first write and last read.
    """

    CHOSEN: ClassVar[bool]  # chosen by the solve, or forced
    LOCATIONS: ClassVar[frozenset[Memory]]  # where it may live
    CHANGES: ClassVar[frozenset[str]]  # what it changes: "layout", "view", "memory"
    resident: bool | None = None
    offset: int | None = None
    footprint: int | None = None
    live_from: int | None = None
    live_until: int | None = None
    pinned: bool = False
    position: int | None = None
    layout: FixedTiledLayout | None = None
    view: PerCoreView | None = None
    name: str | None = None

    @abstractmethod
    def accepts(
        self, layout: FixedTiledLayout, view: PerCoreView | None, memory: Memory
    ) -> bool:
        """Whether the step may read an input with this layout and view from memory."""

    @abstractmethod
    def output(
        self, layout: FixedTiledLayout, view: PerCoreView | None
    ) -> tuple[FixedTiledLayout, PerCoreView | None]:
        """The layout and view the step writes from the ones it reads."""


@dataclass(eq=False, kw_only=True)
class CopyOut(Step):
    CHOSEN = False
    LOCATIONS = frozenset({Memory.HBM})
    CHANGES = frozenset({"memory"})

    def accepts(
        self, layout: FixedTiledLayout, view: PerCoreView | None, memory: Memory
    ) -> bool:
        return True

    def output(
        self, layout: FixedTiledLayout, view: PerCoreView | None
    ) -> tuple[FixedTiledLayout, PerCoreView | None]:
        return layout, view


@dataclass(eq=False, kw_only=True)
class Restickify(Step):
    # A pinned restickify op the builder turned into a step is judged by the same
    # rule a pointwise node is.
    RESTRICTIONS: ClassVar[Restriction] = (
        Restriction.RESTICKIFY_PADDING_UNSPLIT
        | Restriction.ALIGNED_OWNERSHIP
        | Restriction.OVERLAPPING_WINDOW_UNSPLIT
        | Restriction.COARSE_TILE_LOCAL_UNSPLIT
    )
    CHOSEN = False
    LOCATIONS = frozenset({Memory.LX, Memory.HBM})
    CHANGES = frozenset({"layout"})
    # The op's iteration axes and its committed division; ``core_division`` is None when
    # the solve decides it. ``split_domain`` is the factors each axis may take.
    axes: tuple["Axis", ...] = ()
    core_division: "CoreDivision | None" = None
    split_domain: "dict[Axis, tuple[int, ...]] | None" = None
    # The coarse tiling the solve gave the op. The SA co-optimizer may tile a
    # restickify; ``None`` until the plan is read.
    tiling: "TileSpec | None" = None
    # How the op slices what it reads: a core-sliced resident source is safe to
    # read when this is the source's own partition.
    read_view: PerCoreView | None = None
    # The axis that walks the stick dim of what the op reads and of what it writes.
    read_stick_axis: "Axis | None" = None
    write_stick_axis: "Axis | None" = None
    # The divisions the solve chooses from, when the builder was asked for them.
    division_menu: "DivisionMenu | None" = None
    # What the op was divided by, for the rules that judge its split.
    division_frame: DivisionFrame | None = None
    # The coarse-tile dims the op's loops tile; ``None`` for an op in no loop, or one
    # whose tiling and division were chosen together.
    coarse_tile_local: CoarseTileLocal | None = None

    def accepts(
        self, layout: FixedTiledLayout, view: PerCoreView | None, memory: Memory
    ) -> bool:
        # A resident source sliced across cores is the cross-frame hazard.
        return not (memory is Memory.LX and view is not None and view.split_product > 1)

    def output(
        self, layout: FixedTiledLayout, view: PerCoreView | None
    ) -> tuple[FixedTiledLayout, PerCoreView | None]:
        return (
            layout if self.layout is None else self.layout,
            view if self.view is None else self.view,
        )


@dataclass(eq=False, kw_only=True)
class Relayout(Step):
    CHOSEN = True
    LOCATIONS = frozenset({Memory.LX, Memory.HBM})
    CHANGES = frozenset({"view"})
    # Lets a completed-reduction route read only the last core of each K group.
    reduction_split: int | None = None
    # What materializing the copy needs: the source it reads, the consumers it
    # serves, and both ends' views, addresses and footprints.
    plan: "LXRelayoutPlan | None" = None

    def accepts(
        self, layout: FixedTiledLayout, view: PerCoreView | None, memory: Memory
    ) -> bool:
        return memory is Memory.LX

    def output(
        self, layout: FixedTiledLayout, view: PerCoreView | None
    ) -> tuple[FixedTiledLayout, PerCoreView | None]:
        return layout, view if self.view is None else self.view
