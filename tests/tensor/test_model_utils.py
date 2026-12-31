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

# Owner(s): ["module: spyre"]

import os
import threading
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import torch
import torch.nn as nn
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

from torch_spyre.model_utils import (
    UPLOAD_LAYOUTS,
    _dma_to_spyre_default,
    _dma_to_spyre_dim_order_swapped,
    _dma_to_spyre_indirect_access,
    dma_moe_expert_weight_to_spyre,
    dma_moe_per_expert_scale_to_spyre,
    install_module_tensor,
    load_model_to_spyre,
    module_overrides_apply,
    module_tensor_layout,
    patch_module_to_for_spyre,
    start_upload_thread,
    upload_module_tensor,
    upload_thread_count,
)

# fp16 lands on device as DLFLOAT16 (SEN169_FP16, 9 mantissa bits), so a
# round-trip is never bit-exact: 2**-10 half-ULP, and fp16 subnormals come
# back halved (abs error <= 3.1e-5).
DLFLOAT16_RTOL = 2e-3
DLFLOAT16_ATOL = 1e-4


def _spyre_available() -> bool:
    """Return True iff a physical Spyre device is accessible."""
    try:
        from torch_spyre.constants import DEVICE_NAME

        torch.zeros(1, dtype=torch.float16, device=DEVICE_NAME)
        return True
    except Exception:
        return False


#: Decorator: skip the test when no Spyre hardware is present.
requires_spyre = unittest.skipUnless(_spyre_available(), "requires Spyre hardware")


def _fake_dma(t, target_dtype=None):
    """Stand-in for a DMA helper: a host copy with the dtype it asks for."""
    return t.detach().to(target_dtype or t.dtype, copy=True)


class _AppliesItself(nn.Module):
    """Overrides ``_apply``, so the walk hands its subtree to it."""

    def _apply(self, fn, recurse=True):
        return super()._apply(fn, recurse)


def _model_with_int_tensors() -> nn.Module:
    """Floating and integer parameters and buffers, at the root and under a
    submodule that overrides ``_apply``."""
    model = nn.Module()
    model.own = _AppliesItself()
    for module in (model, model.own):
        module.scale = nn.Parameter(torch.ones(64, dtype=torch.float32))
        module.index = nn.Parameter(
            torch.arange(64, dtype=torch.int32), requires_grad=False
        )
        module.register_buffer("inv_freq", torch.ones(64, dtype=torch.float32))
        module.register_buffer("position_ids", torch.arange(64))
    return model


@instantiate_parametrized_tests
class TestLoadModelToSpyre(TestCase):
    """Tests for torch_spyre.model_utils (issue #1339)."""

    def setUp(self):
        torch.manual_seed(0xAFFE)

    # ── core layout (issue #1339) ──────────────────────────────────

    @requires_spyre
    def test_linear_weight_has_dim_order_swapped(self):
        """A 2D Linear weight gets stickified on dim 0 (out_features).
        For a (1024, 4096) weight, that's 1024/64 = 16 sticks on dim 0.
        """
        from torch_spyre._C import get_spyre_tensor_layout

        w = torch.randn(1024, 4096, dtype=torch.float16)
        dev = _dma_to_spyre_dim_order_swapped(w)
        layout = get_spyre_tensor_layout(dev)
        self.assertEqual(layout.device_size[0], 16)

    @requires_spyre
    def test_dim_order_rejects_non_2d(self):
        """The dim_order helper only accepts 2D weights."""
        with self.assertRaises(AssertionError):
            _dma_to_spyre_dim_order_swapped(torch.randn(4, dtype=torch.float16))

    @requires_spyre
    def test_dma_helpers_accept_an_explicit_device(self):
        """All DMA helpers target another device and restore current."""
        from torch_spyre._C import get_spyre_tensor_layout

        if torch.spyre.device_count() < 2:
            self.skipTest("requires at least two Spyre devices")

        previous = torch.spyre.current_device()
        device = torch.device("spyre", (previous + 1) % torch.spyre.device_count())
        # The runtime currently initializes one stream-pool device per process,
        # so exercise allocation/layout placement without starting a second
        # device's DMA stream. Existing single-device tests cover the copies.
        with mock.patch("torch_spyre.model_utils.copy_tensor") as copy_tensor:
            default = _dma_to_spyre_default(
                torch.randn(128, 256, dtype=torch.float16), device=device
            )
            linear = _dma_to_spyre_dim_order_swapped(
                torch.randn(128, 256, dtype=torch.float16), device=device
            )
            embedding = _dma_to_spyre_indirect_access(
                torch.randn(1000, 256, dtype=torch.float16), device=device
            )
            expert = dma_moe_expert_weight_to_spyre(
                torch.randn(3, 64, 128, dtype=torch.float16), device=device
            )
            scale = dma_moe_per_expert_scale_to_spyre(
                torch.arange(3, dtype=torch.float16), device=device
            )

        self.assertEqual(copy_tensor.call_count, 5)

        self.assertEqual(default.device, device)
        self.assertEqual(linear.device, device)
        self.assertEqual(
            list(get_spyre_tensor_layout(linear).device_size), [2, 256, 64]
        )
        self.assertEqual(embedding.device, device)
        self.assertEqual(
            list(get_spyre_tensor_layout(embedding).device_size), [1000, 4, 64]
        )
        self.assertEqual(expert.device, device)
        self.assertEqual(
            list(get_spyre_tensor_layout(expert).device_size), [3, 64, 2, 64]
        )
        self.assertEqual(scale.device, device)
        self.assertEqual(list(get_spyre_tensor_layout(scale).device_size), [3, 1, 64])
        self.assertEqual(torch.spyre.current_device(), previous)

    @requires_spyre
    def test_low_level_layout_allocation_uses_explicit_device(self):
        """The layout allocator targets its device without changing the caller's."""
        from torch_spyre._C import SpyreTensorLayout, spyre_empty_with_layout

        if torch.spyre.device_count() < 2:
            self.skipTest("requires at least two Spyre devices")

        previous = torch.spyre.current_device()
        device_index = (previous + 1) % torch.spyre.device_count()
        device = torch.device("spyre", device_index)
        layout = SpyreTensorLayout([128, 256], torch.float16)

        tensor = spyre_empty_with_layout(
            (128, 256), (256, 1), torch.float16, layout, device=device
        )

        self.assertEqual(tensor.device, device)
        self.assertEqual(torch.spyre.current_device(), previous)

    @requires_spyre
    def test_dma_helpers_accept_an_integer_device(self):
        """Integer destinations are normalized before entering the C++ binding."""
        device_index = torch.spyre.current_device()
        linear = _dma_to_spyre_dim_order_swapped(
            torch.randn(128, 256, dtype=torch.float16), device=device_index
        )
        self.assertEqual(linear.device, torch.device("spyre", device_index))

    # ── embedding gather-optimal (indirect-access) layout ──────────

    @requires_spyre
    def test_embedding_has_indirect_access_layout(self):
        """A 2D Embedding table gets device dims [rows, D // eps, eps] with the
        vocab dim outermost. For a (1000, 256) fp16 table, eps=64, so the
        device layout is [1000, 4, 64]."""
        from torch_spyre._C import get_spyre_tensor_layout

        w = torch.randn(1000, 256, dtype=torch.float16)
        dev = _dma_to_spyre_indirect_access(w)
        layout = get_spyre_tensor_layout(dev)
        self.assertEqual(list(layout.device_size), [1000, 4, 64])
        # device_size only checks the block shape; round-trip through the
        # layout so a wrong stride_map entry (correct shape, scrambled data)
        # fails loudly instead of passing silently.
        torch.testing.assert_close(
            dev.cpu(), w, rtol=DLFLOAT16_RTOL, atol=DLFLOAT16_ATOL
        )

    @requires_spyre
    def test_embedding_stick_size_is_dtype_aware(self):
        """elems_per_stick is 32 at fp32, so a (1000, 256) fp32 table splits
        into 256/32 = 8 sticks, not 4."""
        from torch_spyre._C import get_spyre_tensor_layout

        w = torch.randn(1000, 256, dtype=torch.float32)
        dev = _dma_to_spyre_indirect_access(w)
        layout = get_spyre_tensor_layout(dev)
        self.assertEqual(list(layout.device_size), [1000, 8, 32])
        # Round-trip so a wrong stride_map entry fails loudly, not just a
        # device_size check (the fp32 stick split is 8x32, not 4x64). fp32 maps
        # to IEEE_FP32, so this round-trip is lossless -- defaults suffice.
        torch.testing.assert_close(dev.cpu(), w)

    @requires_spyre
    def test_embedding_non_tiling_hidden_dim_warns_and_falls_back(self):
        """A hidden dim that isn't a multiple of the stick size warns and
        returns None so the caller uses the default layout."""
        w = torch.randn(1000, 100, dtype=torch.float16)  # 100 % 64 != 0
        with self.assertWarns(UserWarning):
            dev = _dma_to_spyre_indirect_access(w)
        self.assertIsNone(dev)

    @requires_spyre
    def test_indirect_access_rejects_non_2d(self):
        """The indirect-access helper only accepts 2D tables."""
        with self.assertRaises(AssertionError):
            _dma_to_spyre_indirect_access(torch.randn(4, dtype=torch.float16))

    @requires_spyre
    def test_moe_expert_weight_layout(self):
        from torch_spyre._C import get_spyre_tensor_layout

        weight = torch.randn(3, 64, 128, dtype=torch.float16)
        device_weight = dma_moe_expert_weight_to_spyre(weight)

        layout = get_spyre_tensor_layout(device_weight)
        self.assertEqual(list(layout.device_size), [3, 64, 2, 64])
        torch.testing.assert_close(
            device_weight.cpu(), weight, rtol=DLFLOAT16_RTOL, atol=DLFLOAT16_ATOL
        )

    @requires_spyre
    def test_moe_per_expert_scale_layout(self):
        from torch_spyre._C import get_spyre_tensor_layout

        scale = torch.arange(3, dtype=torch.float16)
        device_scale = dma_moe_per_expert_scale_to_spyre(scale)

        self.assertEqual(device_scale.shape, (3, 64))
        layout = get_spyre_tensor_layout(device_scale)
        self.assertEqual(list(layout.device_size), [3, 1, 64])
        torch.testing.assert_close(device_scale.cpu(), scale[:, None].expand(-1, 64))

    @requires_spyre
    def test_load_model_routes_embedding_through_indirect_access(self):
        """An nn.Embedding table lands on Spyre with the indirect-access layout
        (vocab dim outermost), not the default layout."""
        from torch_spyre._C import get_spyre_tensor_layout

        model = nn.Embedding(1000, 256, dtype=torch.float16)
        load_model_to_spyre(model)

        self.assertEqual(model.weight.device.type, "spyre")
        layout = get_spyre_tensor_layout(model.weight)
        self.assertEqual(list(layout.device_size), [1000, 4, 64])

    @requires_spyre
    def test_load_model_embedding_non_tiling_falls_back(self):
        """An embedding whose hidden dim doesn't tile still loads (default
        layout) and warns."""
        model = nn.Embedding(1000, 100, dtype=torch.float16)
        with self.assertWarns(UserWarning):
            load_model_to_spyre(model)
        self.assertEqual(model.weight.device.type, "spyre")

    # ── routing ────────────────────────────────────────────────────

    @requires_spyre
    def test_load_model_routes_linear_weight_through_dim_order(self):
        """Linear weight ends up on Spyre with dim_order layout;
        other params (bias) use default layout."""
        from torch_spyre._C import get_spyre_tensor_layout

        model = nn.Linear(64, 128, dtype=torch.float16)
        load_model_to_spyre(model)

        self.assertEqual(model.weight.device.type, "spyre")
        self.assertEqual(model.bias.device.type, "spyre")
        # Linear weight: device_size[0] = out_features/64 = 128/64 = 2
        weight_layout = get_spyre_tensor_layout(model.weight)
        self.assertEqual(weight_layout.device_size[0], 2)

    @requires_spyre
    def test_load_model_handles_layernorm(self):
        """Non-Linear params/buffers reach Spyre via the default path."""
        model = nn.LayerNorm(128, dtype=torch.float16)
        load_model_to_spyre(model)
        self.assertEqual(model.weight.device.type, "spyre")
        self.assertEqual(model.bias.device.type, "spyre")

    # ── _apply is honored (matches nn.Module.to semantics) ─────────

    @requires_spyre
    def test_submodule_apply_override_keeps_params_on_cpu(self):
        """A child that overrides _apply governs its own subtree: its params
        stay on CPU while a sibling Linear still gets the dim_order layout."""
        from torch_spyre._C import get_spyre_tensor_layout

        class KeepOnCpu(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(8, 4, dtype=torch.float16))

            def _apply(self, fn, recurse=True):
                return self

        class Root(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(64, 128, dtype=torch.float16)
                self.keep = KeepOnCpu()

        model = Root()
        load_model_to_spyre(model)

        self.assertEqual(model.keep.weight.device.type, "cpu")
        self.assertEqual(model.lin.weight.device.type, "spyre")
        self.assertEqual(get_spyre_tensor_layout(model.lin.weight).device_size[0], 2)

    @requires_spyre
    def test_instance_apply_override_keeps_params_on_cpu(self):
        """An instance-level _apply monkeypatch (the runner's Attention pattern)
        is honored just like a class-level override."""
        model = nn.Linear(8, 8, dtype=torch.float16)
        model._apply = lambda fn, recurse=True, _m=model: _m
        load_model_to_spyre(model)
        self.assertEqual(model.weight.device.type, "cpu")

    # ── dtype contract (PR #2258) ──────────────────────────────────

    @parametrize(
        "src_dtype,target_dtype",
        [
            (torch.float32, torch.float16),
            (torch.float16, torch.bfloat16),
            (torch.float32, torch.bfloat16),
            (torch.bfloat16, torch.float16),
        ],
    )
    @requires_spyre
    def test_explicit_dtype_is_honored(self, src_dtype, target_dtype):
        """model.to('spyre', dtype=X) puts every param on device as X.
        copy_tensor (PR #2258) converts during the DMA."""
        model = nn.Linear(64, 128, dtype=src_dtype)
        load_model_to_spyre(model, dtype=target_dtype)
        for p in model.parameters():
            self.assertEqual(p.device.type, "spyre")
            self.assertEqual(p.dtype, target_dtype)

    @requires_spyre
    def test_dtype_none_preserves_source(self):
        """Without dtype, each tensor keeps its source dtype on device."""
        model = nn.Linear(64, 128, dtype=torch.float32)
        load_model_to_spyre(model)
        self.assertEqual(model.weight.dtype, torch.float32)
        self.assertEqual(model.bias.dtype, torch.float32)

    @requires_spyre
    def test_unsupported_dtype_raises(self):
        """Dtypes that map to DataFormats.INVALID are rejected."""
        model = nn.Linear(4, 4)
        with self.assertRaises(ValueError):
            load_model_to_spyre(model, dtype=torch.complex64)

    # ── idempotency ────────────────────────────────────────────────

    # ── parameter identity (matches nn.Module.to) ──────────────────

    @requires_spyre
    def test_parameter_keeps_its_object(self):
        """A caller holding a parameter sees the device tensor after the move, and a
        later in-place write (a weight reload) reaches the module. A vLLM attention
        impl holds its sinks this way; a new Parameter would leave it the host copy."""

        class Tagged(nn.Parameter):
            pass

        model = nn.Linear(64, 128, dtype=torch.float16)
        model.sinks = Tagged(torch.randn(8, dtype=torch.float16), requires_grad=False)
        model.sinks.weight_loader = "loader"
        held_weight, held_sinks = model.weight, model.sinks
        load_model_to_spyre(model)

        self.assertIs(model.weight, held_weight)
        self.assertIs(model.sinks, held_sinks)
        self.assertEqual(held_sinks.device.type, "spyre")
        self.assertIsInstance(held_sinks, Tagged)
        self.assertEqual(held_sinks.weight_loader, "loader")
        self.assertTrue(held_weight.requires_grad)
        self.assertFalse(held_sinks.requires_grad)

        new = torch.full((8,), 3.0, dtype=torch.float16)
        held_sinks.data.copy_(new.to("spyre"))
        torch.testing.assert_close(model.sinks.cpu(), new)

    @parametrize("num_threads", [1, 8])
    @requires_spyre
    def test_tied_weights_stay_tied(self, num_threads):
        """An embedding table shared with the LM head stays one tensor, as with
        ``nn.Module.to``, uploaded once in the layout of the module listed first,
        however many threads upload."""
        from torch_spyre._C import get_spyre_tensor_layout

        model = nn.Module()
        model.embed = nn.Embedding(256, 128, dtype=torch.float16)
        model.head = nn.Linear(128, 256, bias=False, dtype=torch.float16)
        model.head.weight = model.embed.weight
        host = model.embed.weight.detach().clone()
        load_model_to_spyre(model, num_threads=num_threads)

        self.assertIs(model.embed.weight, model.head.weight)
        # Indirect-access layout: vocab outermost.
        self.assertEqual(
            get_spyre_tensor_layout(model.embed.weight).device_size[0], 256
        )
        torch.testing.assert_close(
            model.embed.weight.cpu(), host, rtol=DLFLOAT16_RTOL, atol=DLFLOAT16_ATOL
        )

        # The LM head still computes correctly from the shared indirect-layout table.
        x = torch.randn(4, 128, dtype=torch.float16)
        expected = x.float() @ host.float().t()
        torch.testing.assert_close(
            model.head(x.to("spyre")).cpu().float(), expected, atol=1e-1, rtol=5e-2
        )

    @requires_spyre
    def test_parameter_with_a_cpp_weakref_is_replaced_with_a_warning(self):
        """The impl swap refuses a parameter with a C++ weakref. That one falls back to a
        new Parameter, as before, instead of failing the load with the model half moved.
        A tied holder gets the same new Parameter, so the tie and the forward hold."""
        model = nn.Module()
        model.embed = nn.Embedding(256, 128, dtype=torch.float16)
        model.head = nn.Linear(128, 256, bias=False, dtype=torch.float16)
        model.head.weight = model.embed.weight
        held = model.embed.weight
        ref = torch._C._WeakTensorRef(held)  # noqa: F841 -- kept alive through the move
        with self.assertLogs("spyre.inductor.model_utils", "WARNING") as logs:
            load_model_to_spyre(model)

        self.assertIsNot(model.embed.weight, held)
        self.assertIs(model.head.weight, model.embed.weight)
        self.assertEqual(model.head.weight.device.type, "spyre")
        self.assertIn("could not keep embed.weight", "".join(logs.output))

    def test_tied_parameter_is_listed_once(self):
        from torch_spyre.model_utils import _transfer_module

        model = nn.Module()
        model.embed = nn.Embedding(16, 8)
        model.head = nn.Linear(8, 16, bias=False)
        model.head.weight = model.embed.weight
        uploads = []
        with self.assertLogs("spyre.inductor.model_utils", "WARNING") as logs:
            _transfer_module(model, None, uploads)
        self.assertEqual(
            [(u.module, u.name) for u in uploads], [(model.embed, "weight")]
        )
        self.assertEqual(uploads[0].ties, [(model.head, "weight")])
        self.assertIn("head.weight is tied to embed.weight", "".join(logs.output))

    @requires_spyre
    def test_load_model_idempotent(self):
        """Second call on an already-loaded model is a no-op
        (params already on Spyre are skipped)."""
        model = nn.Linear(64, 128, dtype=torch.float16)
        load_model_to_spyre(model)
        ptr = model.weight.data_ptr()
        load_model_to_spyre(model)
        self.assertEqual(model.weight.data_ptr(), ptr)

    # ── upload from several threads ────────────────────────────────

    def test_upload_thread_count(self):
        """The default is min(8, torch's threads); any count is kept in 1..16,
        below the 32 pool streams the threads take one each."""
        for torch_threads, expected in ((3, 3), (64, 8)):
            with mock.patch("torch.get_num_threads", return_value=torch_threads):
                self.assertEqual(upload_thread_count(), expected)
                self.assertEqual(upload_thread_count(None), expected)
        self.assertEqual(upload_thread_count(3), 3)
        self.assertEqual(upload_thread_count(0), 1)
        self.assertEqual(upload_thread_count(64), 16)

    def test_private_names_still_work(self):
        """hf-adapters imports these private names; they stay for one release,
        and the thread helpers are the public functions under the old names."""
        from torch_spyre import model_utils

        self.assertIs(model_utils._upload_thread_count, upload_thread_count)
        self.assertIs(model_utils._start_upload_thread, start_upload_thread)
        for name in (
            "_dma_to_spyre_default",
            "_dma_to_spyre_dim_order_swapped",
            "_dma_to_spyre_indirect_access",
        ):
            self.assertTrue(callable(getattr(model_utils, name)), name)

    def test_start_upload_thread_sets_device_and_stream(self):
        """An upload thread gets the caller's device and a stream of its own."""
        from torch_spyre import model_utils

        with (
            mock.patch.object(model_utils, "set_device") as set_device,
            mock.patch.object(
                model_utils, "get_stream_from_pool", return_value="stream"
            ) as get_stream,
            mock.patch.object(model_utils, "set_current_stream") as set_stream,
        ):
            start_upload_thread(3)
        set_device.assert_called_once_with(3)
        get_stream.assert_called_once_with(torch.device("spyre", 3), 0)
        set_stream.assert_called_once_with("stream")

    # ── per-tensor upload API (issue #7239) ────────────────────────

    def test_module_tensor_layout_follows_the_load_rules(self):
        """The layout is chosen from the module type and the name, as
        ``load_model_to_spyre`` chooses it."""
        linear = nn.Linear(64, 128, dtype=torch.float16)
        linear.register_buffer("scale", torch.ones(4))
        fp8 = torch.zeros(128, 64).to(torch.float8_e4m3fn)
        embed = nn.Embedding(1000, 256, dtype=torch.float16)
        norm = nn.LayerNorm(64, dtype=torch.float16)
        cases = [
            (linear, "weight", linear.weight, {}, "linear"),
            (linear, "bias", linear.bias, {}, "other"),
            (linear, "scale", linear.scale, {}, "buffer"),
            (linear, "weight", fp8, {"use_fp8_weights": True}, "fp8_kernel"),
            # Without the flag an fp8 Linear weight is still a Linear weight.
            (linear, "weight", fp8, {}, "linear"),
            # The fp8 path is for Linear weights only.
            (norm, "weight", fp8[0], {"use_fp8_weights": True}, "other"),
            (embed, "weight", embed.weight, {}, "embedding"),
            (norm, "weight", norm.weight, {}, "other"),
            # A 1D Linear "weight" is not a matmul weight.
            (linear, "weight", torch.ones(64), {}, "other"),
        ]
        for module, name, tensor, kwargs, expected in cases:
            with self.subTest(module=type(module).__name__, name=name, kw=kwargs):
                got = module_tensor_layout(module, name, tensor, **kwargs)
                self.assertEqual(got, expected)
                self.assertIn(got, UPLOAD_LAYOUTS)

    def test_module_tensor_layout_embedding_stick_size_uses_dtype(self):
        """The embedding check uses the target dtype: 288 tiles into fp32
        sticks of 32 but not into fp16 sticks of 64."""
        embed = nn.Embedding(16, 288, dtype=torch.float32)
        self.assertEqual(
            module_tensor_layout(embed, "weight", embed.weight), "embedding"
        )
        with self.assertWarns(UserWarning):
            got = module_tensor_layout(
                embed, "weight", embed.weight, dtype=torch.float16
            )
        self.assertEqual(got, "other")

    def test_module_tensor_layout_rejects_an_unknown_name(self):
        with self.assertRaisesRegex(ValueError, "no parameter or buffer named 'w'"):
            module_tensor_layout(nn.Linear(4, 4), "w", torch.ones(4, 4))

    def test_upload_module_tensor_calls_the_layout_helper(self):
        """Each layout goes through its DMA helper with the target dtype; an
        fp8 weight is passed transposed and keeps its dtype. The result is not
        put into the module."""
        from torch_spyre import model_utils

        linear = nn.Linear(64, 128, dtype=torch.float16)
        embed = nn.Embedding(1000, 256, dtype=torch.float16)
        fp8 = torch.zeros(128, 64).to(torch.float8_e4m3fn)
        helpers = {
            name: mock.patch.object(model_utils, name, return_value=mock.sentinel.dev)
            for name in (
                "_dma_to_spyre_fp8_kernel",
                "_dma_to_spyre_dim_order_swapped",
                "_dma_to_spyre_indirect_access",
                "_dma_to_spyre_default",
            )
        }
        mocks = {name: patch.start() for name, patch in helpers.items()}
        self.addCleanup(mock.patch.stopall)
        held = linear.weight

        f16 = torch.float16
        self.assertIs(
            upload_module_tensor(linear, "weight", linear.weight, torch.bfloat16),
            mock.sentinel.dev,
        )
        upload_module_tensor(embed, "weight", embed.weight)
        upload_module_tensor(linear, "bias", linear.bias, f16)
        upload_module_tensor(
            linear, "weight", fp8, torch.bfloat16, use_fp8_weights=True
        )

        (arg,), kw = mocks["_dma_to_spyre_dim_order_swapped"].call_args
        self.assertTrue(torch.equal(arg, linear.weight))
        self.assertFalse(arg.requires_grad)
        self.assertEqual(kw, {"target_dtype": torch.bfloat16})
        (arg,), kw = mocks["_dma_to_spyre_indirect_access"].call_args
        self.assertTrue(torch.equal(arg, embed.weight))
        self.assertEqual(kw, {"target_dtype": f16})
        (arg,), kw = mocks["_dma_to_spyre_default"].call_args
        self.assertTrue(torch.equal(arg, linear.bias))
        self.assertEqual(kw, {"target_dtype": f16})
        (arg,), kw = mocks["_dma_to_spyre_fp8_kernel"].call_args
        self.assertEqual(arg.shape, (64, 128))
        self.assertEqual(kw, {})
        self.assertIs(linear.weight, held)
        self.assertEqual(linear.weight.device.type, "cpu")

    def test_upload_module_tensor_chooses_the_layout_for_its_own_dtype(self):
        """288 tiles into fp32 sticks but not into fp16 sticks. An fp32 table
        uploaded at fp16 gets the default layout, with no warning from the
        upload and no error, whatever layout was asked for before."""
        from torch_spyre import model_utils

        embed = nn.Embedding(16, 288, dtype=torch.float32)
        self.assertEqual(
            module_tensor_layout(embed, "weight", embed.weight), "embedding"
        )
        with (
            mock.patch.object(model_utils, "_dma_to_spyre_default") as default,
            mock.patch.object(model_utils, "_dma_to_spyre_indirect_access") as gather,
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error")
            upload_module_tensor(embed, "weight", embed.weight, torch.float16)
        self.assertEqual(default.call_args.kwargs, {"target_dtype": torch.float16})
        gather.assert_not_called()

    def test_upload_module_tensor_chooses_fp8_from_its_own_flag(self):
        """An fp8 Linear weight uploaded with ``use_fp8_weights`` gets the fp8
        layout even if the caller asked for the layout without the flag."""
        from torch_spyre import model_utils

        linear = nn.Linear(64, 128, dtype=torch.float16)
        fp8 = torch.zeros(128, 64).to(torch.float8_e4m3fn)
        self.assertEqual(module_tensor_layout(linear, "weight", fp8), "linear")
        with (
            mock.patch.object(model_utils, "_dma_to_spyre_fp8_kernel") as kernel,
            mock.patch.object(model_utils, "_dma_to_spyre_dim_order_swapped") as swap,
        ):
            upload_module_tensor(linear, "weight", fp8, use_fp8_weights=True)
        kernel.assert_called_once()
        swap.assert_not_called()

    def test_upload_as_embedding_that_does_not_tile_raises(self):
        """The indirect-access helper returns None for a table that does not
        tile; that is an error, not a None device tensor."""
        from torch_spyre import model_utils

        with (
            mock.patch.object(
                model_utils, "_dma_to_spyre_indirect_access", return_value=None
            ),
            self.assertRaisesRegex(ValueError, "embed.weight: hidden dim 100 does not"),
        ):
            model_utils._upload_as(
                "embedding", torch.ones(4, 100), torch.float16, "embed.weight"
            )

    def test_upload_module_tensor_rejects_an_unsupported_dtype(self):
        linear = nn.Linear(64, 128)
        with self.assertRaisesRegex(ValueError, "no Spyre device representation"):
            upload_module_tensor(linear, "weight", linear.weight, torch.complex64)

    def test_dtype_applies_to_floating_tensors_only(self):
        """As in ``nn.Module.to``, an integer parameter or buffer keeps its
        dtype: per tensor, in the walk, and under an ``_apply`` override."""
        from torch_spyre import model_utils

        model = _model_with_int_tensors()
        expected = {
            "scale": torch.float16,
            "index": torch.int32,
            "inv_freq": torch.float16,
            "position_ids": torch.int64,
        }
        with (
            mock.patch.object(model_utils, "_ensure_spyre_runtime"),
            mock.patch.object(model_utils, "_dma_to_spyre_default", _fake_dma),
        ):
            for name, dtype in expected.items():
                dev = upload_module_tensor(
                    model, name, getattr(model, name), torch.float16
                )
                self.assertEqual(dev.dtype, dtype, name)
            load_model_to_spyre(model, dtype=torch.float16, num_threads=1)
        for name, dtype in expected.items():
            self.assertEqual(getattr(model, name).dtype, dtype, name)
            self.assertEqual(getattr(model.own, name).dtype, dtype, f"own.{name}")
        self.assertFalse(model.index.requires_grad)

    @requires_spyre
    def test_integer_tensors_keep_dtype_and_values_on_spyre(self):
        """The same on the device, where the values must survive too."""
        model = _model_with_int_tensors()
        dev = upload_module_tensor(
            model, "position_ids", model.position_ids, torch.float16
        )
        self.assertEqual(dev.dtype, torch.int64)
        self.assertTrue(torch.equal(dev.cpu(), torch.arange(64)))

        load_model_to_spyre(model, dtype=torch.float16)
        for module in (model, model.own):
            for t in (*module._parameters.values(), *module._buffers.values()):
                self.assertEqual(t.device.type, "spyre")
            self.assertEqual(module.scale.dtype, torch.float16)
            self.assertEqual(module.inv_freq.dtype, torch.float16)
            self.assertEqual(module.index.dtype, torch.int32)
            self.assertEqual(module.position_ids.dtype, torch.int64)
            self.assertTrue(
                torch.equal(module.index.cpu(), torch.arange(64, dtype=torch.int32))
            )
            self.assertTrue(torch.equal(module.position_ids.cpu(), torch.arange(64)))

    def test_module_overrides_apply_checks_the_whole_path(self):
        """An override anywhere from the model to the target counts, both ends
        included; one beside or below the path does not."""

        def build(override=None):
            model = nn.Module()
            model.mid = nn.Module()
            model.mid.leaf = nn.Linear(4, 4)
            model.side = _AppliesItself()
            if override is not None:
                module = model.get_submodule(override)
                module._apply = lambda fn, recurse=True: module
            return model

        self.assertFalse(module_overrides_apply(build(), "mid.leaf"))
        for override in ("", "mid", "mid.leaf"):
            with self.subTest(override=override):
                self.assertTrue(module_overrides_apply(build(override), "mid.leaf"))
        self.assertFalse(module_overrides_apply(build("mid.leaf"), "mid"))
        # A class-level override, and the default path: the module alone.
        self.assertTrue(module_overrides_apply(build(), "side"))
        self.assertTrue(module_overrides_apply(_AppliesItself()))
        self.assertFalse(module_overrides_apply(build("mid")))
        with self.assertRaises(AttributeError):
            module_overrides_apply(build(), "mid.nope")

    def test_install_module_tensor_keeps_a_parameter_and_replaces_a_buffer(self):
        """A parameter stays the same object, with its class, attributes and
        requires_grad; a buffer is replaced."""

        class Tagged(nn.Parameter):
            pass

        model = nn.Linear(4, 4, bias=False)
        model.sinks = Tagged(torch.zeros(8), requires_grad=False)
        model.sinks.weight_loader = "loader"
        model.register_buffer("scale", torch.zeros(3))
        held_weight, held_sinks = model.weight, model.sinks

        got = install_module_tensor(model, "weight", torch.full((4, 4), 2.0))
        install_module_tensor(model, "sinks", torch.full((8,), 3.0))
        new_scale = torch.full((3,), 4.0)
        self.assertIs(install_module_tensor(model, "scale", new_scale), new_scale)

        self.assertIs(got, held_weight)
        self.assertIs(model.weight, held_weight)
        self.assertTrue(model.weight.requires_grad)
        torch.testing.assert_close(model.weight.data, torch.full((4, 4), 2.0))
        self.assertIs(model.sinks, held_sinks)
        self.assertIsInstance(model.sinks, Tagged)
        self.assertEqual(model.sinks.weight_loader, "loader")
        self.assertFalse(model.sinks.requires_grad)
        torch.testing.assert_close(model.sinks.data, torch.full((8,), 3.0))
        self.assertIs(model.scale, new_scale)

    def test_install_module_tensor_replaces_a_refused_parameter_in_its_ties(self):
        """A parameter whose impl swap is refused (a C++ weakref) is replaced in
        the module and in each tied slot, with a warning naming the path."""
        model = nn.Module()
        model.embed = nn.Embedding(16, 8)
        model.head = nn.Linear(8, 16, bias=False)
        model.head.weight = model.embed.weight
        held = model.embed.weight
        ref = torch._C._WeakTensorRef(held)  # noqa: F841 -- kept alive through the swap
        with self.assertLogs("spyre.inductor.model_utils", "WARNING") as logs:
            got = install_module_tensor(
                model.embed,
                "weight",
                torch.ones(16, 8),
                ties=[(model.head, "weight")],
                path="embed.weight",
            )
        self.assertIsNot(got, held)
        self.assertIs(model.embed.weight, got)
        self.assertIs(model.head.weight, got)
        self.assertTrue(got.requires_grad)
        self.assertIn("could not keep embed.weight", "".join(logs.output))

    def test_install_module_tensor_rejects_an_empty_or_unknown_slot(self):
        model = nn.Linear(4, 4, bias=False)
        with self.assertRaisesRegex(ValueError, "Linear.bias is None"):
            install_module_tensor(model, "bias", torch.ones(4))
        with self.assertRaisesRegex(ValueError, "no parameter or buffer named"):
            install_module_tensor(model, "scale", torch.ones(4))

    def test_load_model_uses_the_per_tensor_api(self):
        """The walk chooses each layout with ``module_tensor_layout``, uploads
        with ``upload_module_tensor`` and puts the results in with
        ``install_module_tensor``, ties included, so the model path and a
        per-tensor caller share one implementation. The log counts each tensor
        under its layout."""
        from torch_spyre import model_utils

        model = nn.Module()
        model.embed = nn.Embedding(1000, 256, dtype=torch.float16)
        model.head = nn.Linear(256, 1000, bias=False, dtype=torch.float16)
        model.head.weight = model.embed.weight
        model.norm = nn.LayerNorm(256, dtype=torch.float16)
        model.register_buffer("pos", torch.arange(4))

        chosen, uploaded, installed = [], [], []
        real_layout = model_utils.module_tensor_layout
        real_upload = model_utils.upload_module_tensor
        real_install = model_utils.install_module_tensor

        def layout(module, name, *args):
            chosen.append((name, real_layout(module, name, *args)))
            return chosen[-1][1]

        def upload(*args, path):
            uploaded.append(path)
            return real_upload(*args, path=path)

        def install(module, name, dev, **kwargs):
            installed.append((module, name, kwargs))
            return real_install(module, name, dev, **kwargs)

        with (
            mock.patch.object(model_utils, "_ensure_spyre_runtime"),
            mock.patch.object(model_utils, "_dma_to_spyre_default", _fake_dma),
            mock.patch.object(model_utils, "_dma_to_spyre_indirect_access", _fake_dma),
            mock.patch.object(model_utils, "module_tensor_layout", layout),
            mock.patch.object(model_utils, "upload_module_tensor", upload),
            mock.patch.object(model_utils, "install_module_tensor", install),
            self.assertLogs("spyre.inductor.model_utils", "INFO") as logs,
        ):
            load_model_to_spyre(model, num_threads=1)

        self.assertEqual(
            chosen,
            [
                ("weight", "embedding"),
                ("weight", "other"),
                ("bias", "other"),
                ("pos", "buffer"),
            ],
        )
        self.assertEqual(uploaded, ["embed.weight", "norm.weight", "norm.bias", "pos"])
        self.assertIn(
            "0 Linear weights (dim_order=[1,0]), 0 FP8 KERNEL weights, "
            "1 Embedding tables (indirect-access layout), 2 other params and "
            "1 buffers",
            logs.output[-1],
        )
        by_slot = {(id(m), n): kw for m, n, kw in installed}
        self.assertEqual(len(installed), 4)  # embed (tied), norm x2, pos
        self.assertEqual(
            by_slot[(id(model.embed), "weight")],
            {"ties": [(model.head, "weight")], "path": "embed.weight"},
        )
        self.assertEqual(by_slot[(id(model), "pos")]["path"], "pos")
        self.assertIs(model.head.weight, model.embed.weight)

    @requires_spyre
    def test_per_tensor_upload_matches_load_model_to_spyre(self):
        """Uploading each tensor on a pool of upload threads with the public
        API gives the same layouts and bytes as ``load_model_to_spyre``."""
        import copy

        from torch_spyre._C import get_spyre_tensor_layout

        model = nn.Sequential(
            nn.Embedding(1000, 256, dtype=torch.float16),
            nn.Linear(256, 128, dtype=torch.float16),
            nn.LayerNorm(128, dtype=torch.float16),
        )
        model.register_buffer("scale", torch.randn(64, dtype=torch.float16))
        whole = copy.deepcopy(model)
        per_tensor = copy.deepcopy(model)
        load_model_to_spyre(whole)

        slots = [
            (module, name, tensor)
            for module in per_tensor.modules()
            for name, tensor in [
                *module._parameters.items(),
                *module._buffers.items(),
            ]
            if tensor is not None
        ]
        held = [t for _, _, t in slots if isinstance(t, nn.Parameter)]
        with ThreadPoolExecutor(
            upload_thread_count(4),
            initializer=start_upload_thread,
            initargs=(torch.spyre.current_device(),),
        ) as pool:
            futures = [
                (module, name, pool.submit(upload_module_tensor, module, name, tensor))
                for module, name, tensor in slots
            ]
            for module, name, future in futures:
                install_module_tensor(module, name, future.result())

        self.assertEqual(
            [id(p) for p in held], [id(p) for p in per_tensor.parameters()]
        )
        a = dict(whole.state_dict())
        b = dict(per_tensor.state_dict())
        self.assertEqual(a.keys(), b.keys())
        for name in a:
            self.assertEqual(b[name].device.type, "spyre", name)
            self.assertEqual(
                get_spyre_tensor_layout(a[name]),
                get_spyre_tensor_layout(b[name]),
                name,
            )
            host_a = a[name].cpu().view(torch.int16)
            host_b = b[name].cpu().view(torch.int16)
            self.assertTrue(torch.equal(host_a, host_b), name)

    def test_aliased_submodule_is_listed_once(self):
        """A module reachable by two paths, like ``torch.compile``'s
        ``_orig_mod``, is uploaded once."""
        from torch_spyre.model_utils import _transfer_module

        backbone = nn.Module()
        backbone.big = nn.Linear(8, 8)
        backbone.norm = nn.LayerNorm(8)
        model = nn.Module()
        model.backbone = backbone
        model.shared_big = backbone.big
        model.compiled_norm = nn.Module()
        model.compiled_norm._orig_mod = backbone.norm
        uploads = []
        _transfer_module(model, None, uploads)
        listed = [(id(u.module), u.name) for u in uploads]
        self.assertEqual(len(listed), 4)  # weight and bias of each
        self.assertEqual(len(set(listed)), 4)

    def test_modules_that_compare_equal_are_both_listed(self):
        """The visited set uses identity: two modules under different parents
        whose class overrides ``__eq__`` and ``__hash__`` are both uploaded, as
        ``nn.Module.to`` moves both. (Equal siblings are one child to
        ``named_children``, and so to ``nn.Module.to`` as well.)"""
        from torch_spyre.model_utils import _transfer_module

        class SameLinear(nn.Linear):
            def __eq__(self, other):
                return isinstance(other, SameLinear)

            def __hash__(self):
                return 0

        model = nn.Module()
        model.first = nn.Module()
        model.first.proj = SameLinear(8, 8)
        model.second = nn.Module()
        model.second.proj = SameLinear(8, 8)
        uploads = []
        _transfer_module(model, None, uploads)
        self.assertEqual(len(uploads), 4)  # weight and bias of each

    def test_embedding_fallback_warning_points_at_the_caller(self):
        """However deep the embedding is, the warning names the caller's file,
        not a frame inside the recursive walk."""
        from torch_spyre.model_utils import _transfer_module

        table = nn.Embedding(1000, 100, dtype=torch.float16)  # 100 % 64 != 0
        model = nn.Sequential(nn.Sequential(table))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _transfer_module(model, None, [])
        self.assertEqual(
            [os.path.basename(w.filename) for w in caught],
            [os.path.basename(__file__)],
        )

    def test_embedding_fallback_warns_while_walking(self):
        """The fallback warning comes from the caller's thread, before any
        upload runs, so ``assertWarns`` around a threaded load is reliable."""
        from torch_spyre.model_utils import _transfer_module

        model = nn.Embedding(1000, 100, dtype=torch.float16)  # 100 % 64 != 0
        uploads = []
        with self.assertWarns(UserWarning):
            _transfer_module(model, None, uploads)
        self.assertEqual(len(uploads), 1)

    def test_results_are_put_in_as_uploads_finish(self):
        """Each result goes into its module on the caller's thread, the list of
        uploads is emptied, and a failed upload is raised."""
        from torch_spyre import model_utils

        modules = [nn.Linear(4, 4, bias=False) for _ in range(6)]
        caller = threading.get_ident()
        put_on = []
        real_put = model_utils._put_upload

        def put(*args):
            put_on.append(threading.get_ident())
            real_put(*args)

        def uploads_for(fail_at=None):
            out = []
            for i, m in enumerate(modules):

                def run(i=i, m=m):
                    if i == fail_at:
                        raise RuntimeError("upload failed")
                    return m.weight.data + 1

                path = f"{i}.weight"
                out.append(model_utils._Upload(m, "weight", path, "linear", run, []))
            return out

        with (
            mock.patch.object(model_utils, "start_upload_thread"),
            mock.patch.object(model_utils, "current_device", return_value=0),
            mock.patch.object(model_utils, "_put_upload", side_effect=put),
        ):
            uploads = uploads_for()
            counts = {"linear": 0}
            before = [(m.weight, m.weight.detach().clone()) for m in modules]
            model_utils._run_uploads(uploads, counts, 4)
            self.assertEqual(uploads, [])
            self.assertEqual(counts["linear"], 6)
            self.assertEqual(set(put_on), {caller})
            for m, (param, old) in zip(modules, before):
                self.assertIs(m.weight, param)
                torch.testing.assert_close(m.weight.data, old + 1)

            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                model_utils._run_uploads(uploads_for(fail_at=3), {"linear": 0}, 4)

    @requires_spyre
    def test_threaded_upload_matches_serial_upload(self):
        """Uploading from 8 threads gives the same device layout and the same
        bytes (copied back to the host) as uploading from 1 thread."""
        import copy

        from torch_spyre._C import get_spyre_tensor_layout

        layers = [nn.Linear(256, 128, dtype=torch.float16) for _ in range(6)]
        model = nn.Sequential(
            nn.Embedding(1000, 256, dtype=torch.float16),
            *layers,
            nn.LayerNorm(128, dtype=torch.float16),
        )
        model.register_buffer("scale", torch.randn(64, dtype=torch.float16))
        serial = copy.deepcopy(model)
        threaded = copy.deepcopy(model)

        load_model_to_spyre(serial, num_threads=1)
        load_model_to_spyre(threaded, num_threads=8)

        a = dict(serial.state_dict())
        b = dict(threaded.state_dict())
        self.assertEqual(a.keys(), b.keys())
        for name in a:
            self.assertEqual(b[name].device.type, "spyre", name)
            self.assertEqual(
                get_spyre_tensor_layout(a[name]),
                get_spyre_tensor_layout(b[name]),
                name,
            )
            host_a = a[name].cpu().view(torch.int16)
            host_b = b[name].cpu().view(torch.int16)
            self.assertTrue(torch.equal(host_a, host_b), name)

    # ── nn.Module.to() patch ───────────────────────────────────────

    @requires_spyre
    def test_patch_module_to_is_idempotent(self):
        original = nn.Module.to
        try:
            patch_module_to_for_spyre()
            first = nn.Module.to
            patch_module_to_for_spyre()  # second call should no-op
            self.assertIs(nn.Module.to, first)
            self.assertTrue(getattr(nn.Module.to, "_spyre_patched", False))
        finally:
            nn.Module.to = original

    @requires_spyre
    def test_model_to_spyre_applies_optimal_layout(self):
        """End-to-end: model.to('spyre') routes through the patched
        nn.Module.to and lands the Linear weight with dim_order layout."""
        from torch_spyre._C import get_spyre_tensor_layout

        original = nn.Module.to
        try:
            patch_module_to_for_spyre()
            model = nn.Linear(64, 128, dtype=torch.float16)
            model.to("spyre")
            self.assertEqual(model.weight.device.type, "spyre")
            layout = get_spyre_tensor_layout(model.weight)
            self.assertEqual(layout.device_size[0], 2)  # 128/64
        finally:
            nn.Module.to = original


if __name__ == "__main__":
    run_tests()
