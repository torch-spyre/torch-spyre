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

"""How a solve that ends without a plan says so."""


class SolveError(Exception):
    """Raised when a solver is unable to find a solution"""


class InfeasiblePlan(SolveError):
    """Raised when the solve proved that no plan meets the constraints.

    Keeping every buffer in HBM is always a legal choice, so the proof never comes
    from LX capacity: a decision pinned before the solve breaks a rule that holds
    wherever the data lives. No plan, one that keeps every buffer in HBM included,
    can meet the constraints, so the compile fails.
    """
