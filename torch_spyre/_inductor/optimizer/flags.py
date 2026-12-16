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


def has(flags: _F | None, member: _F) -> bool:
    """Whether ``flags`` holds ``member``; None holds nothing."""
    return flags is not None and member in flags
