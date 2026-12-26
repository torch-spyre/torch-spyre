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

"""A card for the optimizer to plan for, with an LX budget the test names."""

from __future__ import annotations

from dataclasses import replace

from torch_spyre._inductor.optimizer.hardware import SPYRE_V1, Hardware


def card(size: int) -> Hardware:
    """The Spyre card with ``size`` bytes of LX per core to plan over."""
    return replace(SPYRE_V1, lx_capacity=lambda: size)
