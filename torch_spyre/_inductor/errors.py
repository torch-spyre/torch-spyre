# Copyright 2025 The Torch-Spyre Authors.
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


class Unsupported(RuntimeError):
    def __init__(self, thing) -> None:
        super().__init__(f"Spyre backend does not support: {thing}")


class InvalidGraphError(AssertionError):
    """A pre-scheduling pass left the GraphLowering ill formed.

    Raised by the operation-order checks in ``passes.py`` and by the
    invariant validator (``graph_validation.GraphValidationError``, a
    subclass), so callers can catch every graph-validation failure as one
    type. Lives here, not in ``passes.py``, so ``graph_validation`` can
    subclass it without an import cycle.
    """
