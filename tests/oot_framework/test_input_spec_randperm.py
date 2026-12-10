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

"""Unit tests for InputTensorSpec with init: "randperm" building on card-enabled runners."""

from __future__ import annotations

import torch

from oot_framework.oot_test_config_models import InputTensorSpec


class TestRandpermInitBuild:
    def test_distinct_values_and_reproducibility(self):
        """init: randperm produces distinct elements within [low, high) and is seed-reproducible."""
        spec = InputTensorSpec(
            shape=[512],
            dtype="int64",
            init="randperm",
            init_args={"high": 197632},
        )
        t1 = spec.build(seed=123)
        t2 = spec.build(seed=123)
        t3 = spec.build(seed=456)

        assert t1.shape == torch.Size([512])
        assert t1.dtype == torch.int64
        assert len(torch.unique(t1)) == 512
        assert torch.equal(t1, t2)
        assert not torch.equal(t1, t3)
        assert t1.min().item() >= 0
        assert t1.max().item() < 197632

    def test_int32_and_nonzero_low(self):
        """init: randperm supports int32 and non-zero low bounds."""
        spec_i32 = InputTensorSpec(
            shape=[10],
            dtype="int32",
            init="randperm",
            init_args={"low": 50, "high": 100},
        )
        t_i32 = spec_i32.build(seed=789)

        assert t_i32.dtype == torch.int32
        assert len(torch.unique(t_i32)) == 10
        assert t_i32.min().item() >= 50
        assert t_i32.max().item() < 100

    def test_strided_tensor_build(self):
        """init: randperm supports strided tensors when backing buffer fits."""
        spec_strided = InputTensorSpec(
            shape=[4],
            stride=[2],
            dtype="int64",
            init="randperm",
            init_args={"high": 20},
        )
        t_strided = spec_strided.build(seed=101)

        assert t_strided.shape == torch.Size([4])
        assert t_strided.stride() == (2,)
        assert len(torch.unique(t_strided)) == 4
