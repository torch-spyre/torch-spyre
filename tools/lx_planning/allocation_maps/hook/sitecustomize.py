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

"""Load the optional LX allocation hook for the capture child process."""

from __future__ import annotations

import os

_hook = None
if os.environ.get("SPYRE_GRAPH_CAPTURE_DIR"):
    import _spyre_allocation_capture as _hook

__all__ = ["_hook"]
