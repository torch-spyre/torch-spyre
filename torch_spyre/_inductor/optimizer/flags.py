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

"""The flags a graph class names to say what is special about its op kind."""

from enum import Flag, auto


class Restriction(Flag):
    """A work-division rule a node or step class carries in its ``RESTRICTIONS``.
    ``optimizer/rules.py`` holds the rule each flag names."""

    PADDED_REDUCTION_UNSPLIT = auto()  # a padded reduction stick var stays on one
    # core
    ENCODED_K_UNSPLIT = auto()  # K stays unsplit when a port is QFP8WT or
    # STAGGERED_EA
    QFP8WT_UNSPLIT = auto()  # a QFP8WT port's second stick dim and batch dims stay
    # unsplit
    TOPK_SPLITS = auto()  # a top-k's search axes stay unsplit, and its K axis splits
    # only to factors that leave a core few enough results
    SCAN_AXIS_UNSPLIT = auto()  # the dim a prefix scan runs along stays unsplit
    KEEP_BY_INDEX_K_SPLIT = auto()  # an index-only K axis splits to the fewest
    # cores that leave a core at most four results
    KEEP_BY_INDEX_SEARCH_UNSPLIT = auto()  # the full-search output axis stays
    # unsplit
    KEEP_BY_INDEX_ADJACENT_UNSPLIT = auto()  # the output dim laid out just outside
    # a multi-stick search axis stays unsplit
    REDUCTION_WINDOW_UNSPLIT = auto()  # a pool's or conv's kernel window stays on
    # one core
    STRIDED_SPATIAL_UNSPLIT = auto()  # a strided window's output spatial dims stay
    # unsplit while the config forbids splitting them
    PADDED_POOL_SPATIAL = auto()  # a padded pool's padded output spatial dims stay
    # unsplit, or split only to more outputs per core than the pad
    PADDED_CONV_SPATIAL = auto()  # a padded depthwise conv's channel and padded
    # output spatial dims stay unsplit
    MULTI_AXIS_REDUCTION_UNSPLIT = auto()  # a plain reduction over several axes
    # splits none of them; a cross-shard ring reduction only its shard dim
    RESTICKIFY_PADDING_UNSPLIT = auto()  # an unaligned restickify copy keeps its
    # source stick dim on one core
    ALIGNED_OWNERSHIP = auto()  # a split keeps each core's share of a dim one
    # contiguous block after tensor alignment, and divides one segment of a
    # reduced dim
    OVERLAPPING_WINDOW = auto()  # an overlapping (unfold-style) read splits so no
    # core sweeps an overlap
    DIRECT_READ_SOURCE_STICKS = auto()  # a looped staged copy that may become a
    # direct graph-input read splits the input's stick dim on whole sticks
    COARSE_TILE_LOCAL_UNSPLIT = auto()  # a dim a coarse-tile loop tiles stays
    # unsplit, unless a user work_div hint names it
    INDIRECT_ACCESS = auto()  # a gather table's or scatter destination's data dims
    # stay unsplit, as does an entry dim whose last index stick is partial


class PortFact(Flag):
    """What is special about the tensor behind one operand."""

    QFP8WT = auto()  # the tensor is QFP8WT (a 2x64 stick)
    STAGGERED_EA = auto()  # FP32_TO_DL16 or DL16_TO_FP32: elements reordered in a
    # stick
