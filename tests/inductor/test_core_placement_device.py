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

"""Device numerics for physical core placement.

Each case runs the same compiled op under dense and clamshell placement with
a logical core budget below the card size, and compares the result with CPU.
A wrong core-to-slice or core-to-tensor mapping gives wrong values here; the
structure tests in ``test_codegen.py`` and ``test_work_division_hint.py`` do
not see that.
"""

from unittest.mock import patch

import pytest
import torch
from utils_inductor import cached_randn, compare_with_cpu

import torch_spyre._inductor.codegen.superdsc as superdsc_module
from torch_spyre._inductor import config

PLACEMENTS = [
    pytest.param("dense", 8, id="dense-8"),
    pytest.param("clamshell", 8, id="clamshell-8"),
    pytest.param("dense", 24, id="dense-24"),
    pytest.param("clamshell", 24, id="clamshell-24"),
]


def _pointwise(a, b):
    return a + b


def _matmul(a, w):
    return a @ w


def _sum_rows(a):
    # A split reduction: partial sums from several cores are combined.
    return a.sum(dim=0)


def _matmul_chain(a, w, bias):
    # The consumer reads the matmul result from LX when LX planning keeps it
    # there, so a producer and a consumer must agree on the placement.
    return torch.relu(a @ w) + bias


CASES = [
    pytest.param(_pointwise, [(256, 512), (256, 512)], 1.0, id="pointwise"),
    # Matmul operands use a smaller scale so that outputs have unit variance
    # (256 products of two 0.25-scale values) and the fp16 accumulation error
    # of the largest outputs stays far below the tolerance.
    pytest.param(_matmul, [(128, 256), (256, 512)], 0.25, id="matmul"),
    pytest.param(_sum_rows, [(512, 256)], 1.0, id="split-reduction"),
    pytest.param(_matmul_chain, [(128, 256), (256, 512), (128, 512)], 0.25, id="chain"),
]


@pytest.mark.parametrize("mode, sencores", PLACEMENTS)
@pytest.mark.parametrize("fn, shapes, scale", CASES)
def test_placement_matches_cpu(fn, shapes, scale, mode, sencores):
    inputs = [
        cached_randn(shape, differentiation=(fn.__name__, i), scale=scale)
        for i, shape in enumerate(shapes)
    ]
    resolved = []
    real = superdsc_module._core_placement

    def record(logical_cores):
        placement = real(logical_cores)
        resolved.append(placement)
        return placement

    with (
        config.patch(
            {
                "sencores": sencores,
                "sencores_physical": 32,
                "core_placement_mode": mode,
                "lx_planning": True,
                "allow_all_ops_in_lx_planning": True,
            }
        ),
        patch.object(superdsc_module, "_core_placement", record),
    ):
        torch._inductor.codecache.FxGraphCache.clear()
        # A misrouted slice or tensor changes results by about their own
        # magnitude, far more than this tolerance.
        compare_with_cpu(fn, *inputs, atol=0.1, rtol=0.1)

    assert resolved, "no operation reached SDSC emission"
    shifted = [p for p in resolved if p.shift != 0]
    if mode == "clamshell":
        # Without a shifted operation the test would pass on dense placement.
        assert shifted, "clamshell run placed every operation densely"
    else:
        assert not shifted
