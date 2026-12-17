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

import functools
import operator
from enum import Flag, auto
from typing import TypeVar

_F = TypeVar("_F", bound=Flag)


class Restriction(Flag):
    """What is special about an op kind, named by the node class's RESTRICTIONS."""

    WHOLE_STICKS = auto()  # a stuck axis splits in whole sticks
    PADDED_REDUCTION_UNSPLIT = auto()  # a stuck padded reduction stays on one core
    MATMUL_STICKS = auto()  # port x stuck on K, port y on N, the output on N
    POINTWISE_STICKS = auto()  # inputs that index the output's stick axis stick on it;
    # broadcast dims are exempt
    INDIRECT_ACCESS = auto()  # a gather table's or scatter destination's data dims
    # stay unsplit; so does an entry dim whose last index stick is partial
    SCAN_AXIS_UNSPLIT = auto()  # the dim a scan runs along stays on one core
    ENCODED_K_UNSPLIT = auto()  # K stays unsplit when a port is QFP8WT or STAGGERED_EA
    KEEP_BY_INDEX_K_SPLIT = auto()  # an index-only K axis takes the smallest split that
    # leaves a core few enough results
    KEEP_BY_INDEX_SEARCH_UNSPLIT = auto()  # the full-search output axis stays whole
    KEEP_BY_INDEX_ADJACENT_UNSPLIT = auto()  # the output dim enclosing a multi-stick
    # search axis stays whole
    WINDOW_UNSPLIT = auto()  # a pool's or convolution's kernel window stays on one core
    STRIDED_SPATIAL_UNSPLIT = auto()  # a strided window's output spatial dims stay
    # whole while config.disable_conv2d_spatial_split is set
    MULTI_AXIS_REDUCTION_UNSPLIT = auto()  # a plain reduction over several axes splits
    # none of them
    RESTICKIFY_PADDING_UNSPLIT = auto()  # the stick dim of an unaligned restickify
    # stays on one core
    ALIGNED_OWNERSHIP = auto()  # a split keeps every core's share one contiguous
    # block after tensor alignment
    OVERLAPPING_WINDOW_UNSPLIT = auto()  # no core sweeps the overlap of an unfold-style
    # read
    DIRECT_READ_SOURCE_UNSPLIT = auto()  # a prospective direct read keeps whole
    # sticks on every core
    COARSE_TILE_LOCAL_UNSPLIT = auto()  # a dim a coarse-tile loop tiles stays whole
    TOPK_SPLITS = auto()  # the reduction axes stay unsplit; the K axis splits only
    # in the factors that leave a core few enough results


class PortFact(Flag):
    """What is special about the tensor or read behind one operand."""

    QFP8WT = auto()  # the tensor is QFP8WT (a 2x64 stick)
    STAGGERED_EA = auto()  # FP32_TO_DL16 or DL16_TO_FP32: elements reordered in a stick
    OVERLAPPING_READ = auto()  # the read overlaps itself, as in x.unfold
    DIRECT_READ_SOURCE = auto()  # a staged copy whose read may later go straight to a
    # graph input


class Rule(Flag):
    """What is special about a card, rather than about arithmetic."""

    ONE_REDUCTION_SPLIT = auto()  # at most one reduction axis is split
    TILES_OFF_STICK = auto()  # no tile of an output axis cuts a stick
    RESIDENT_TILE_UNREDUCED = auto()  # a copied-out tile that stays resident has no
    # reduction split
    COPY_OUT_IN_HBM = auto()  # a copy-out lives in HBM


class Optimization(Flag):
    """A decision axis the solve may use."""

    CORE_SPLIT = auto()  # work division across cores
    LX_RESIDENCY = auto()  # keeping a buffer in LX
    IN_PLACE = auto()  # in-place overwrite
    PREFETCH = auto()  # LX prefetch of a graph input
    COARSE_TILING = auto()  # coarse tiles and their nests


def every(flag_type: type[_F]) -> _F:
    """All the members of ``flag_type`` together, as a card that has them all."""
    return functools.reduce(operator.or_, flag_type)


def union(a: _F | None, b: _F | None) -> _F | None:
    """The members either of ``a`` and ``b`` holds; None when neither holds one."""
    if a is None:
        return b
    if b is None:
        return a
    return a | b


def common(a: _F | None, b: _F | None) -> _F | None:
    """The members ``a`` and ``b`` both hold; None when they share none."""
    if a is None or b is None:
        return None
    return (a & b) or None


def has(flags: _F | None, member: _F) -> bool:
    """Whether ``flags`` holds ``member``; None holds nothing."""
    return flags is not None and member in flags
