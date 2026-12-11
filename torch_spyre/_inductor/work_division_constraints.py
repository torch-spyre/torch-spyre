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

"""Tensor-layout predicates the work-division passes read, and the topk
K-split rule the rules and ``spyre_topk`` share.

The rules that restrict an op's split live on its node, in
``scratchpad/sog/rules.py``.
"""

import typing

from sympy import divisors

from torch_spyre._C import ElementArrangement

from . import config
from .constants import TOPK_MAX_K_PER_CORE

if typing.TYPE_CHECKING:
    # Deferred to avoid a circular import: work_division.py imports from this
    # module, so TensorDep can only be used here as a string annotation.
    from .work_division import TensorDep


def _has_ea_tensor(
    tds: "list[TensorDep]", eas: "frozenset[ElementArrangement]"
) -> bool:
    """True if any tensor's device layout carries one of ``eas``.

    Layouts without an ``element_arrangement`` (the plain, non-EA case) simply
    do not match.
    """
    return any(
        hasattr(td.layout.device_layout, "element_arrangement")
        and td.layout.device_layout.element_arrangement in eas
        for td in tds
    )


def has_qfp8wt_tensor(tds: "list[TensorDep]") -> bool:
    """True if any tensor carries the QFP8WT (2D stick) element arrangement."""
    return _has_ea_tensor(tds, frozenset({ElementArrangement.QFP8WT}))


def legal_topk_k_splits(k: int) -> frozenset[int]:
    """Core counts that split ``k`` topk results with at most four per core.

    Shared by the topk and keep_by_index constraints and by ``spyre_topk``,
    which pads an unsplittable search dim up to a size this accepts.
    """
    return frozenset(
        split
        for split in divisors(k)
        if split <= config.sencores and k // split <= TOPK_MAX_K_PER_CORE
    )
