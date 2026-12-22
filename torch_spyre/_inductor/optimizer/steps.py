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

"""Steps: boxes that sit on a data edge instead of being an op of their own."""

from dataclasses import dataclass

from torch_spyre._inductor.optimizer.graph import Box


@dataclass
class Step(Box):
    """A box on the data edge from a producer to the consumers that read it.
    Never instantiated: every step is a concrete subclass."""


@dataclass
class Restickify(Step):
    """A restickify the pre-pass inserted (``insert_restickify``). Its
    ``name`` is the op's, for the commit and the logs; as a box it is placed
    and divided like a node's."""
