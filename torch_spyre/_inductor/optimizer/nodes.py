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

"""The program's ops as graph nodes. Each node is the box of the op's output."""

from dataclasses import dataclass
from typing import ClassVar

from torch_spyre._inductor.optimizer.flags import Restriction
from torch_spyre._inductor.optimizer.graph import Box


@dataclass
class OpNode(Box):
    """A graph input or an op of the program, as the box of its output. Never
    instantiated: every node is a concrete subclass, which
    :class:`~torch_spyre._inductor.optimizer.hardware.OpFactory` picks."""

    #: The work-division rules of ``optimizer/rules.py`` the op kind is held to.
    RESTRICTIONS: ClassVar[Restriction] = Restriction(0)


@dataclass
class InputNode(OpNode):
    """A graph input. As a box it is the input's LX clone, so every use of it is
    a read (``first_use_is_read``)."""


@dataclass
class ComputeNode(OpNode):
    """An op that runs as a Spyre kernel (a ``ComputedBuffer``)."""

    RESTRICTIONS: ClassVar[Restriction] = Restriction.PADDED_REDUCTION_UNSPLIT


@dataclass
class OpaqueNode(OpNode):
    """An op that is no ``ComputedBuffer`` (an extern kernel, a fallback): the
    solve has no kernel to divide, and its output has no device size."""
