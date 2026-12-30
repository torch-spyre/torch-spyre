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
"""Tests for the split_multi_ops worklist and its materialized constants."""

import collections

import torch

import utils_inductor
from utils_inductor import cached_randn
from torch_spyre._inductor import split_multi_ops as smo


class TestConstantKey:
    def test_nan_finds_its_own_entry(self):
        # NaN != NaN, so a (nan, dtype) tuple key never found itself and the
        # NaN constant stayed inline in the body that was split.
        constant_map = {smo._constant_key(float("nan"), torch.float16): "buf0"}
        assert smo._constant_key(float("nan"), torch.float16) in constant_map

    def test_nan_keys_are_per_dtype(self):
        assert smo._constant_key(float("nan"), torch.float16) != smo._constant_key(
            float("nan"), torch.float32
        )

    def test_other_values_are_kept(self):
        assert smo._constant_key(-1.0e4, torch.float16) == (-1.0e4, torch.float16)

    def test_negative_zero_is_not_zero(self):
        # -0.0 == 0.0 and they hash equal, so a (value, dtype) key handed a
        # where(m, x, -0.0) fill the buffer of a 0.0 constant in the same body.
        assert smo._constant_key(-0.0, torch.float16) != smo._constant_key(
            0.0, torch.float16
        )
        constant_map = {smo._constant_key(0.0, torch.float16): "buf0"}
        assert smo._constant_key(-0.0, torch.float16) not in constant_map


class TestWorklist:
    def test_split_op_is_not_split_again(self, monkeypatch):
        """Each operation is traced once, even after a split replaces it.

        A split swaps the op it splits for a new object of the same name. The
        worklist used to track ops by id(), so it took the replacement for an
        op the split added and split it again. masked_fill_ of an empty fp16
        tensor has a NaN constant in its body that was never redirected, so
        every round split the op again and added another wrapper, until the
        replay of its inner_fn raised RecursionError. The loop stopped only when
        a new op reused the id() of a freed one, which depended on the tests
        that ran before. Holding every replaced op here keeps its id() in use,
        so a regression fails every time.
        """
        replaced = []
        traced = collections.Counter()
        orig_replace = smo.replace_computed_buffer_body
        orig_trace = smo._trace_inner_fn

        def keep_replaced(op, *args, **kwargs):
            replaced.append(op)
            return orig_replace(op, *args, **kwargs)

        def count_traces(op):
            traced[op.get_operation_name()] += 1
            return orig_trace(op)

        monkeypatch.setattr(smo, "replace_computed_buffer_body", keep_replaced)
        monkeypatch.setattr(smo, "_trace_inner_fn", count_traces)

        mask = cached_randn((4, 0), dtype=torch.float16) > 0
        x = cached_randn((4, 0), dtype=torch.float16)

        # The split happens in the eager kernel of masked_fill_, which is
        # compiled too. Caches are off: a cached graph would skip
        # split_multi_ops.
        with torch._inductor.config.patch(force_disable_caches=True):
            utils_inductor.compare_with_cpu(
                lambda mask, x: x.masked_fill_(mask, 0.0),
                mask,
                x,
                run_compile=False,
                clone_inputs=True,
            )

        assert replaced, "split_multi_ops did not split the masked_fill_ body"
        assert traced and max(traced.values()) == 1, dict(traced)
