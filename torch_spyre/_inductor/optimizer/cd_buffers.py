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


"""What the joint solve's buffers are built from: whether the solver generates
divisions and chooses tilings, an op's split space, and the uneven tile sizes
and padded extents a tiled buffer is priced by."""

from collections.abc import Sequence
from typing import Any, Optional

from torch._inductor.ir import ComputedBuffer, Operation

from torch_spyre._C import get_device_size_in_bytes
from torch_spyre._inductor import config
from torch_spyre._inductor.optimizer.tiling import TileSpec
from torch_spyre._inductor.scratchpad.coarse_tiling import MAX_SEARCH_TILE_DEPTH
from torch_spyre._inductor.scratchpad.plan_solver import CoreDivisionBuffer
from torch_spyre._inductor.work_division import OpSplitSpace, build_op_split_space
from torch_spyre._inductor.wsr.coarse_tile import _uneven_output_dim
from torch_spyre._inductor.wsr.loop_tiling_common import is_uneven_tiling
from torch_spyre._inductor.wsr.tile_prediction import predict_frame


def _uneven_tile_sizes(
    op: ComputedBuffer, buffer: CoreDivisionBuffer
) -> dict[TileSpec, int]:
    """``CoreDivisionBuffer.tile_sizes`` for ``op``'s output: the device bytes
    of one tile under each tiling the solve may choose -- one on the menu, or
    one the SA co-optimizer may generate from the division space -- whose count
    does not divide the output range it tiles (#741 stage 2). Each tile is
    ``ceil(extent / count)`` long, which ``size / count`` would understate;
    the bytes are read off the tile layout ``predict_frame`` predicts, the one
    the apply builds, so ``apply_plan``'s footprint check agrees with them.
    """
    sizes: dict[TileSpec, int] = {}
    for tiling in _solvable_tilings(buffer):
        if not any(
            not axis.is_reduction
            and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
            for axis in tiling.axes
        ):
            continue
        frame = predict_frame(op, tiling)
        if frame is not None:
            sizes[tiling] = get_device_size_in_bytes(frame.layout.device_layout)
    return sizes


def _solvable_tilings(buffer: CoreDivisionBuffer) -> list[TileSpec]:
    """Every tiling the solve may choose for ``buffer``: one on its menu, or
    one the SA co-optimizer may generate from its division space (every spec
    the space admits, nested ones included)."""
    tilings = dict.fromkeys(cd.tiling for cd in buffer.core_divisions)
    space = buffer.division_space
    if space is not None and space.tiling is not None:
        tilings.update(dict.fromkeys(space.tiling.enumerate()))
    return list(tilings)


def _uneven_padded_extents(
    op: ComputedBuffer, buffer: CoreDivisionBuffer
) -> dict[int, tuple[int, int]]:
    """``CoreDivisionBuffer.padded_extents`` for ``op``'s output: for each
    output range a tiling the solve may choose divides unevenly (#741 stage 2),
    the range's extent and the device extent of the dim it tiles. That dim is
    the one ``padded_full_device_layout`` grows (``_uneven_output_dim``); a
    range with none cannot be tiled unevenly, so it is left out."""
    dims = dict.fromkeys(
        axis.host_dim
        for tiling in _solvable_tilings(buffer)
        for axis in tiling.axes
        if not axis.is_reduction
        and is_uneven_tiling(op.data.ranges[axis.host_dim], axis.count)
    )
    layout = op.get_layout()
    device_layout = getattr(layout, "device_layout", None)
    if device_layout is None:
        return {}
    extents: dict[int, tuple[int, int]] = {}
    for dim in dims:
        device_dim, _ = _uneven_output_dim(op, dim, device_layout)
        if device_dim is None:
            continue
        extents[dim] = (
            int(op.data.ranges[dim]),
            int(device_layout.device_size[device_dim]),
        )
    return extents


def solver_generates_divisions(layout_planning: Any) -> bool:
    """Whether the solver the allocator feeds generates divisions at all
    (``generates_divisions()``).

    The others read ``core_divisions`` and ``cd_parent_matches`` exactly as
    before and would never look at a space. Building one is not free -- a
    ``WorkDivisionContext`` and a factor domain per axis, per buffer -- so an
    engine that would ignore the answer does not pay for it.
    """
    return layout_planning.generates_divisions()


def solver_chooses_tilings(layout_planning: Any) -> bool:
    """Whether the solver this allocator feeds picks coarse tilings that
    this allocator applies: off the split space of a solver that generates
    its divisions. CP-SAT takes its tilings off the menu instead
    (``tilings_from_menu()``); ``apply_plan`` applies either.
    """
    return (
        config.auto_coarse_tiling
        and layout_planning.chooses_tilings()
        and layout_planning.generates_divisions()
    )


def division_space(
    op: Operation,
    readers: Sequence[ComputedBuffer] = (),
    *,
    chooses_tilings: bool,
) -> Optional[OpSplitSpace]:
    """The op's split space; ``readers`` are the ops reading its output.

    The tiling half is attached only for the solver that can use it (see
    :func:`solver_chooses_tilings`): deriving it costs a stick-alignment
    analysis per output dim, so an engine that would ignore the answer does
    not pay for it.
    """
    # Local: enumerate_tilings imports scratchpad.coarse_tiling, which
    # imports this module.
    from torch_spyre._inductor.wsr.enumerate_tilings import build_tiling_space

    tiling = (
        build_tiling_space(op, max_dims=MAX_SEARCH_TILE_DEPTH, readers=readers)
        if chooses_tilings
        else None
    )
    return build_op_split_space(op, config.sencores, tiling=tiling)
