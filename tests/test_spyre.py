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

# Owner(s): ["module: cpp"]

import functools
import math
import os
import warnings
from contextlib import contextmanager

import psutil
import pytest
import regex as re
import torch
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    set_warn_always_context,
    subtest,
)

# 0-dim scalar roundtrip: shared dtype × factory lambdas (used by parametrized fill test).
_SCALAR_ROUNDTRIP_DTYPE_CASES = [
    (torch.int8, lambda fn: fn((), dtype=torch.float32).to(dtype=torch.int8)),
    (torch.bool, lambda fn: fn((), dtype=torch.bool)),
    (torch.int64, lambda fn: fn((), dtype=torch.int64)),
    (
        torch.float8_e4m3fn,
        lambda fn: fn((), dtype=torch.float32).to(dtype=torch.float8_e4m3fn),
    ),
    (torch.float16, lambda fn: fn((), dtype=torch.float16)),
    (torch.float32, lambda fn: fn((), dtype=torch.float32)),
]

# The add is correct, but int8 goes through a CPU fallback for the conversion to
# float32, which warns, and the helper asserts no warning (#5364).
_SCALAR_ADD_XFAIL_TO_DTYPE = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the int8 to float32 conversion falls back to the CPU and warns, "
    "and the test asserts no warning (#5364)",
)

# Same #5364 CPU-fallback warn as int8, now that uint8 host transfers work:
# "conversion from torch.uint8 to torch.float32 is falling back to cpu".
_SCALAR_ADD_XFAIL_UINT8_TO_DTYPE = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the uint8 to float32 conversion falls back to the CPU and warns, "
    "and the test asserts no warning (#5364)",
)


def _expect_raise(match):
    """Decorator: the test passes only if it raises with a message matching ``match``."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with pytest.raises(Exception, match=match):
                return fn(*args, **kwargs)

        return wrapper

    return decorator


def _queue_matmuls():
    """Queue enough device work that the next DMA runs well after its call returns."""
    a = torch.randn(2048, 2048, dtype=torch.float16).to("spyre")
    matmul = torch.compile(lambda x: x @ x, dynamic=False)
    matmul(a)
    torch.accelerator.synchronize()
    for _ in range(40):
        matmul(a)


# TODO: ISSUE: https://github.com/torch-spyre/torch-spyre/issues/1474 (DataFormats.SEN143_FP8)
# A missing feature, not a design limit: scalar eager add is rejected for SEN143_FP8
# today; when #1474 lands this fails and the case has to go back to a normal one.
_SCALAR_ADD_RAISES_FP8 = _expect_raise(r"add on DataFormats\.SEN143_FP8")
# TODO: ISSUE: https://github.com/torch-spyre/torch-spyre/issues/925
_SCALAR_ADD_SKIP_INT = pytest.mark.skip(
    reason="Spyre backend does not support int32/int16 dtype - causes segfault/crash in data format converter"
)

_SCALAR_ADD_FALLBACK_FULL_WARN = r"torch\.ops\.spyre\.full is falling back to cpu"


@instantiate_parametrized_tests
class TestSpyre(TestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0xAFFE)

    def test_initializes(self):
        self.assertEqual(torch._C._get_privateuse1_backend_name(), "spyre")

    def test_autograd_init(self):
        # Make sure autograd is initialized
        torch.ones(2, requires_grad=True, device="spyre").sum().backward()

        pid = os.getpid()
        task_path = f"/proc/{pid}/task"
        all_threads = psutil.Process(pid).threads()

        all_thread_names = set()

        for t in all_threads:
            with open(f"{task_path}/{t.id}/comm") as file:
                thread_name = file.read().strip()
            all_thread_names.add(thread_name)

        for i in range(torch.spyre.device_count()):
            self.assertIn(f"pt_autograd_{i}", all_thread_names)

    def test_empty_factory(self):
        a = torch.empty(50, device="spyre", dtype=torch.float16)
        self.assertEqual(a.device.type, "spyre")

        a.fill_(3.5)

        a_cpu = a.cpu()
        self.assertTrue(a_cpu.eq(3.5).all())

    @parametrize(
        "view",
        [
            subtest(lambda t: t[8:16], name="rows_middle"),
            subtest(lambda t: t[:8], name="rows_leading"),
            subtest(lambda t: t[56:], name="rows_trailing"),
            subtest(lambda t: t[3], name="one_row"),
            subtest(lambda t: t[:, 32:], name="cols_trailing"),
            subtest(lambda t: t[:, :32], name="cols_leading"),
            subtest(lambda t: t[::2], name="strided"),
            # Not a tracked view: no base to compare with, so the layout's
            # element count is what catches it.
            subtest(lambda t: t[8:16].detach(), name="detached_rows_middle"),
            subtest(lambda t: t[:8].detach(), name="detached_rows_leading"),
            # A tracked view of an untracked partial tensor: its base is the
            # detached slice, so the base itself must be checked too.
            subtest(lambda t: t[8:16].detach().view(-1), name="detached_rows_flat"),
            subtest(lambda t: t[8:16].detach()[:], name="detached_rows_full_slice"),
            subtest(lambda t: t[8:16].detach().t(), name="detached_rows_transposed"),
            # Broadcast: the base's offset and element count, but only row 0.
            subtest(lambda t: t[:1].expand(64, 64), name="broadcast_row"),
        ],
    )
    @parametrize("op", [subtest("fill", name="fill"), subtest("zero", name="zero")])
    def test_fill_partial_view_rejected(self, view, op):
        # The device fill writes whole sticks of the storage, so a fill of a
        # partial or broadcast view would overwrite elements outside it. It
        # must raise and leave the tensor untouched.
        expected = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
        d = expected.to("spyre")
        with self.assertRaisesRegex(
            RuntimeError, "view of a Spyre tensor is not supported yet"
        ):
            if op == "fill":
                view(d).fill_(3.0)
            else:
                view(d).zero_()
        self.assertTrue(torch.equal(d.cpu(), expected))

    @parametrize(
        "mode",
        [
            subtest(torch.no_grad, name="no_grad"),
            subtest(torch.inference_mode, name="inference_mode"),
        ],
    )
    def test_fill_views_without_autograd(self, mode):
        # Under no_grad, views are still tracked (the base check applies); under
        # inference_mode they are not (the layout check applies). Either way a
        # partial view must be rejected and a whole-tensor view must fill.
        expected = torch.arange(64 * 64, dtype=torch.float32).reshape(64, 64)
        with mode():
            d = expected.to("spyre")
            for view in (lambda t: t[8:16], lambda t: t[8:16].detach().view(-1)):
                with self.assertRaisesRegex(
                    RuntimeError, "partial view of a Spyre tensor"
                ):
                    view(d).fill_(3.0)
            self.assertTrue(torch.equal(d.cpu(), expected))
            d.view(-1).fill_(3.0)
            self.assertTrue(torch.equal(d.cpu(), torch.full((64, 64), 3.0)))
            d.t().zero_()
            self.assertTrue(torch.equal(d.cpu(), torch.zeros(64, 64)))

    @parametrize("op", [subtest("fill", name="fill"), subtest("zero", name="zero")])
    def test_fill_dtype_view_rejected(self, op):
        # view(dtype) shares the storage but not the device layout, so it has
        # no layout to check the fill against. It must raise (not crash) and
        # leave the tensor unchanged.
        expected = (torch.arange(64 * 64) % 1024).reshape(64, 64).to(torch.float16)
        d = expected.to("spyre")
        v = d.view(torch.uint8)
        with self.assertRaisesRegex(RuntimeError, "without a device layout"):
            if op == "fill":
                v.fill_(0)
            else:
                v.zero_()
        self.assertTrue(torch.equal(d.cpu(), expected))

    @parametrize(
        "dtype",
        [
            subtest(torch.float16, name="fp16"),
            subtest(torch.float8_e4m3fn, name="fp8"),
        ],
    )
    def test_zero_dtype_view_of_kv_layout_page_rejected(self, dtype):
        # spyre-inference zeroed KV-cache pages (a layout with valid_elements)
        # through p.view(torch.uint8).zero_(), which segfaulted in the fill
        # guard. It must raise, and zero_() of the page itself must work.
        from torch_spyre._C import (
            SpyreTensorLayout,
            get_device_dtype,
            get_elem_in_stick,
        )

        num_blocks, kv_heads, block_size, head_size = 2, 2, 64, 128
        eps = get_elem_in_stick(dtype)
        num_pages = num_blocks * kv_heads
        layout = SpyreTensorLayout(
            device_size=[num_pages, block_size, (head_size + eps - 1) // eps, eps],
            stride_map=[block_size * head_size, head_size, eps, 1],
            device_dtype=get_device_dtype(dtype),
            valid_elements={(0,): num_pages, (1,): block_size, (2, 3): head_size},
        )
        p = torch.empty(
            (num_blocks, kv_heads, block_size, head_size),
            dtype=dtype,
            device=torch.device("spyre"),
            device_layout=layout,
        )
        with self.assertRaisesRegex(RuntimeError, "without a device layout"):
            p.view(torch.uint8).zero_()
        p.zero_()
        self.assertTrue((p.cpu().view(torch.uint8) == 0).all())

    @parametrize("direction", [subtest("d2h", name="d2h"), subtest("h2d", name="h2d")])
    def test_copy_dtype_view_rejected(self, direction):
        # view(dtype) shares the storage but not the device layout, so a copy
        # has no layout to read. It must raise (not crash) and leave the tensor
        # unchanged.
        expected = (torch.arange(64 * 64) % 1024).reshape(64, 64).to(torch.float16)
        d = expected.to("spyre")
        v = d.view(torch.uint8)
        with self.assertRaisesRegex(RuntimeError, "without a device layout"):
            if direction == "d2h":
                v.cpu()
            else:
                v.copy_(torch.zeros(v.shape, dtype=torch.uint8))
        self.assertTrue(torch.equal(d.cpu(), expected))

    @parametrize(
        "view",
        [
            subtest(lambda v: v[2:10], name="slice"),
            subtest(lambda v: v[::2], name="strided_slice"),
            subtest(lambda v: v[3], name="select"),
            subtest(lambda v: v.t(), name="t"),
            subtest(lambda v: v.transpose(0, 1), name="transpose"),
            subtest(lambda v: v.view(-1), name="view"),
            subtest(lambda v: v.unsqueeze(0), name="unsqueeze"),
            subtest(lambda v: v.expand(2, 64, 128), name="expand"),
            subtest(lambda v: v.as_strided((8, 8), (128, 1)), name="as_strided"),
        ],
    )
    def test_view_of_dtype_view_rejected(self, view):
        # A view of a dtype view has no layout to start from (#6751). It used
        # to segfault (slices, expand) or raise std::bad_array_new_length.
        expected = (torch.arange(64 * 64) % 1024).reshape(64, 64).to(torch.float16)
        d = expected.to("spyre")
        with self.assertRaisesRegex(
            RuntimeError, "a view of a Spyre tensor without a device layout"
        ):
            view(d.view(torch.uint8))
        self.assertTrue(torch.equal(d.cpu(), expected))

    @parametrize(
        "size", [subtest((32, 128), name="shrink"), subtest((128, 128), name="grow")]
    )
    def test_resize_of_dtype_view_rejected(self, size):
        expected = (torch.arange(64 * 64) % 1024).reshape(64, 64).to(torch.float16)
        d = expected.to("spyre")
        with self.assertRaisesRegex(
            RuntimeError, "resize_ of a Spyre tensor without a device layout"
        ):
            d.view(torch.uint8).resize_(*size)
        self.assertTrue(torch.equal(d.cpu(), expected))

    @parametrize(
        "target",
        [subtest("tensor", name="tensor"), subtest("parameter", name="parameter")],
    )
    def test_data_assignment_of_dtype_view_rejected(self, target):
        # t.data = v copies v's layout in SpyreTensorImpl::shallow_copy_from;
        # a dtype view has none (a Parameter target segfaulted).
        expected = (torch.arange(64 * 64) % 1024).reshape(64, 64).to(torch.float16)
        d = expected.to("spyre")
        t = torch.zeros(64, 128, dtype=torch.uint8).to("spyre")
        if target == "parameter":
            t = torch.nn.Parameter(t, requires_grad=False)
        with self.assertRaisesRegex(
            RuntimeError, "a .data assignment of a Spyre tensor without a device layout"
        ):
            t.data = d.view(torch.uint8)
        self.assertTrue(torch.equal(d.cpu(), expected))
        self.assertTrue((t.cpu() == 0).all())

    def test_layout_query_of_dtype_view_rejected(self):
        from torch_spyre._C import get_spyre_tensor_layout

        d = torch.zeros(64, 64, dtype=torch.float16).to("spyre")
        with self.assertRaisesRegex(
            RuntimeError,
            "get_spyre_tensor_layout of a Spyre tensor without a device layout",
        ):
            get_spyre_tensor_layout(d.view(torch.uint8))
        get_spyre_tensor_layout(d)  # the original tensor still has one

    @parametrize(
        "dtype",
        [
            subtest(torch.float16, name="fp16"),
            subtest(torch.float8_e4m3fn, name="fp8"),
        ],
    )
    def test_copy_dtype_view_of_kv_layout_page_rejected(self, dtype):
        # Copying a uint8 view of a KV-cache page (a layout with
        # valid_elements) segfaulted in spyre_copy_from. It must raise, and
        # the page itself must still copy to the CPU.
        from torch_spyre._C import (
            SpyreTensorLayout,
            get_device_dtype,
            get_elem_in_stick,
        )

        num_blocks, kv_heads, block_size, head_size = 2, 2, 64, 128
        eps = get_elem_in_stick(dtype)
        num_pages = num_blocks * kv_heads
        layout = SpyreTensorLayout(
            device_size=[num_pages, block_size, (head_size + eps - 1) // eps, eps],
            stride_map=[block_size * head_size, head_size, eps, 1],
            device_dtype=get_device_dtype(dtype),
            valid_elements={(0,): num_pages, (1,): block_size, (2, 3): head_size},
        )
        p = torch.empty(
            (num_blocks, kv_heads, block_size, head_size),
            dtype=dtype,
            device=torch.device("spyre"),
            device_layout=layout,
        )
        p.zero_()
        with self.assertRaisesRegex(RuntimeError, "without a device layout"):
            p.view(torch.uint8).cpu()
        self.assertTrue((p.cpu().view(torch.uint8) == 0).all())

    @parametrize(
        "view",
        [
            subtest(lambda t: t, name="base"),
            subtest(lambda t: t[0:64], name="full_slice"),
            subtest(lambda t: t.view(-1), name="flat"),
            subtest(lambda t: t.t(), name="transposed"),
            subtest(lambda t: t.unsqueeze(0), name="unsqueezed"),
            # A detached whole tensor is not a view, but its views are: the
            # root check must accept them.
            subtest(lambda t: t.detach().view(-1), name="detached_flat"),
            subtest(lambda t: t.detach().t(), name="detached_transposed"),
        ],
    )
    def test_fill_whole_tensor_view(self, view):
        d = torch.zeros(64, 64).to("spyre")
        view(d).fill_(3.0)
        self.assertTrue(d.cpu().eq(3.0).all())
        view(d).zero_()
        self.assertTrue(d.cpu().eq(0.0).all())

    @parametrize(
        "shape, dtype",
        [
            subtest(((64, 50), torch.float32), name="padded_fp32"),
            subtest(((3, 7), torch.float16), name="padded_fp16"),
            subtest(((), torch.float32), name="scalar"),
        ],
    )
    def test_fill_whole_tensor_padded_layouts(self, shape, dtype):
        d = torch.zeros(shape, dtype=dtype).to("spyre")
        d.fill_(3.0)
        self.assertTrue(d.cpu().eq(3.0).all())

    @parametrize(
        "shape",
        [
            subtest((64, 64), name="aligned"),
            subtest((3, 7), name="padded"),
            subtest((2, 4, 16, 128), name="kv_page_shape"),
        ],
    )
    def test_zero_float8(self, shape):
        # The device fill has no fp8 value->pattern conversion; zero_ must still
        # work (all-zero bytes) and must zero every element of a nonzero tensor.
        ones = torch.ones(shape).to(torch.float8_e4m3fn)
        d = ones.to("spyre")
        d.zero_()
        out = d.cpu()
        self.assertEqual(out.dtype, torch.float8_e4m3fn)
        self.assertTrue(
            torch.equal(out.view(torch.uint8), torch.zeros(shape).to(torch.uint8))
        )

    @staticmethod
    def _head_major_kv_layout(
        num_rows, block_size, head_size, dtype, valid_elements=None
    ):
        # The layout spyre-inference uses for its paged KV cache
        # (head_major_kv_layout): the folded (block, kv_head) row stays whole at
        # device dim 0, and head_size is split into sticks.
        from torch_spyre._C import (
            SpyreTensorLayout,
            get_device_dtype,
            get_elem_in_stick,
        )

        eps = get_elem_in_stick(dtype)
        sticks = (head_size + eps - 1) // eps
        return SpyreTensorLayout(
            device_size=[num_rows, block_size, sticks, eps],
            stride_map=[block_size * head_size, head_size, eps, 1],
            device_dtype=get_device_dtype(dtype),
            valid_elements=valid_elements or {},
        )

    @parametrize(
        "dtype",
        [
            subtest(torch.float16, name="fp16"),
            subtest(torch.float8_e4m3fn, name="fp8"),
        ],
    )
    @parametrize(
        "head_size", [subtest(64, name="head64"), subtest(128, name="head128")]
    )
    @parametrize(
        "with_valid_elements",
        [subtest(False, name="unknown_valid"), subtest(True, name="valid_elements")],
    )
    def test_zero_kv_cache_device_layout(self, dtype, head_size, with_valid_elements):
        # spyre-inference allocates its KV cache pages with
        # torch.empty(..., device_layout=...) and zeroes them with zero_(). The
        # cache is then read back whole, so every element must be zero.
        num_blocks, kv_heads, block_size = 3, 2, 16
        shape = (num_blocks, kv_heads, block_size, head_size)
        rows = num_blocks * kv_heads
        # Per device dim group, the unpadded extent: rows, block, and head_size
        # across the (stick, element-in-stick) pair, which pads head_size up to
        # whole sticks. The fill guard compares the product with numel().
        valid = (
            {(0,): rows, (1,): block_size, (2, 3): head_size}
            if with_valid_elements
            else None
        )
        layout = self._head_major_kv_layout(rows, block_size, head_size, dtype, valid)

        # Allocation path used by allocate_pages: uninitialised, then zeroed.
        page = torch.empty(
            shape, dtype=dtype, device=torch.device("spyre"), device_layout=layout
        )
        self.assertIs(page.zero_(), page)
        out = page.cpu()
        self.assertEqual(out.shape, shape)
        self.assertTrue(out.float().eq(0).all())

        # Same layout, starting from nonzero data so the fill is observable
        # (an empty tensor may already read as zero).
        host = torch.ones(shape).to(dtype)
        page = host.to("spyre", device_layout=layout)
        self.assertTrue(page.cpu().float().eq(1).all())
        page.zero_()
        self.assertTrue(page.cpu().float().eq(0).all())

    def test_zero_kv_cache_valid_elements_partial_rejected(self):
        # Complement of the above: with valid_elements set, zero_ of a page
        # slice of the cache is still a partial view and must be rejected.
        shape = (3, 2, 16, 128)
        layout = self._head_major_kv_layout(
            6, 16, 128, torch.float8_e4m3fn, {(0,): 6, (1,): 16, (2, 3): 128}
        )
        page = (
            torch.ones(shape).to(torch.float8_e4m3fn).to("spyre", device_layout=layout)
        )
        with self.assertRaisesRegex(
            RuntimeError, "view of a Spyre tensor is not supported yet"
        ):
            page[1].zero_()
        self.assertTrue(page.cpu().float().eq(1).all())

    def test_fill_float8_nonzero_rejected(self):
        # Only zero is supported (no fp8 fill pattern); it must fail cleanly and
        # leave the tensor untouched.
        d = torch.ones(64, 64).to(torch.float8_e4m3fn).to("spyre")
        with self.assertRaisesRegex(RuntimeError, "only supported with the value 0"):
            d.fill_(1.0)
        self.assertTrue(d.cpu().float().eq(1.0).all())

    @parametrize(
        "view",
        [
            subtest(lambda t: t, name="base"),
            subtest(lambda t: t[0:70], name="full_slice"),
            subtest(lambda t: t.t(), name="transposed"),
        ],
    )
    @parametrize("op", [subtest("fill", name="fill"), subtest("zero", name="zero")])
    def test_fill_whole_reserved_tensor(self, view, op):
        # A max-reserved tensor's storage is sized for 630 rows; filling its
        # current 70 rows is a whole-tensor fill and must work.
        reserve = {0: {"min": 70, "max": 630, "granularity": 70}}
        d = torch.ones(70, 64).to("spyre", dynamic=reserve)
        if op == "fill":
            view(d).fill_(3.0)
            self.assertTrue(d.cpu().eq(3.0).all())
        else:
            view(d).zero_()
            self.assertTrue(d.cpu().eq(0.0).all())

    def test_fill_partial_view_of_reserved_tensor_rejected(self):
        reserve = {0: {"min": 70, "max": 630, "granularity": 70}}
        expected = torch.arange(70 * 64, dtype=torch.float32).reshape(70, 64)
        d = expected.to("spyre", dynamic=reserve)
        with self.assertRaisesRegex(RuntimeError, "partial view of a Spyre tensor"):
            d[10:20].fill_(3.0)
        self.assertTrue(torch.equal(d.cpu(), expected))

    @parametrize(
        "factory",
        [
            subtest(
                lambda: torch.empty((64, 64), dtype=torch.float16, pin_memory=True),
                name="empty",
            ),
            subtest(
                lambda: torch.empty_strided(
                    (64, 64),
                    (1, 64),
                    dtype=torch.float16,
                    pin_memory=True,
                ),
                name="empty_strided",
            ),
        ],
    )
    def test_cpu_factory_pin_memory(self, factory):
        cpu = factory()

        self.assertEqual(cpu.device.type, "cpu")
        self.assertTrue(cpu.is_pinned())

        expected = (torch.arange(cpu.numel(), dtype=torch.int64) % 31).to(cpu.dtype)
        cpu.copy_(expected.reshape(cpu.shape))
        actual = cpu.to("spyre").cpu()
        torch.testing.assert_close(actual, cpu, rtol=0, atol=0)

    def test_cpu_pin_memory_method_and_interior_view(self):
        values = (torch.arange(4128, dtype=torch.int64) % 31).to(torch.float16)
        base = values.pin_memory()
        view = base[17:4113]

        self.assertTrue(base.is_pinned())
        self.assertTrue(view.is_pinned())
        self.assertEqual(
            view.data_ptr(),
            base.data_ptr() + 17 * base.element_size(),
        )

    def test_explicit_pinned_d2h(self):
        expected = (torch.arange(4096, dtype=torch.int64) % 31).to(torch.float16)
        source = expected.to("spyre")
        destination = torch.empty_like(expected, pin_memory=True)

        destination.copy_(source, non_blocking=True)
        torch.accelerator.synchronize()

        self.assertTrue(destination.is_pinned())
        torch.testing.assert_close(destination, expected, rtol=0, atol=0)

    def test_pageable_d2h_remains_supported(self):
        expected = (torch.arange(4096, dtype=torch.int64) % 31).to(torch.float16)
        source = expected.to("spyre")
        destination = torch.empty_like(expected, pin_memory=False)

        destination.copy_(source, non_blocking=True)
        torch.accelerator.synchronize()

        self.assertFalse(destination.is_pinned())
        torch.testing.assert_close(destination, expected, rtol=0, atol=0)

    @parametrize(
        "view",
        [
            subtest(lambda d: d[:4096].reshape(1, 4096).expand(4, 4096), name="expand"),
            subtest(lambda d: d.reshape(64, 128)[:, 32:96], name="mid_stick_slice"),
        ],
    )
    def test_non_blocking_staged_d2h(self, view):
        # These views are not copied directly: the DMA lands in a host buffer
        # and the view's elements are converted into dst on the host. A
        # non-blocking copy must still wait for the DMA before that host step,
        # or dst receives the buffer's stale contents and nothing fixes it
        # later.
        src = ((torch.arange(8192, dtype=torch.int64) % 31) + 1).to(torch.float16)
        dev = src.to("spyre")
        expected = view(src)
        for _ in range(5):
            destination = torch.zeros_like(expected)
            destination.copy_(view(dev), non_blocking=True)
            torch.accelerator.synchronize()
            torch.testing.assert_close(destination, expected, rtol=0, atol=0)

    # The DCI-skip optimization must reject anything that is not a dense
    # same-format copy: for each layout below, dci_is_identity_copy has to
    # keep the conversion descriptor, and a round trip through the device
    # must reproduce the view's values exactly. (If the predicate wrongly
    # accepted the layout, the raw DMA would move storage bytes a plain
    # memcpy would — including bytes before a storage offset or stride
    # gaps — and the comparison would fail.)
    #
    # These run in same-format dtypes (int8, fp32): fp16/bf16 host and
    # device formats differ, so their DCIs are rejected at the dataformat
    # check before the offset/stride/broadcast logic is ever reached and
    # would not exercise the layout rejection at all. The expanded source
    # below is the one exception: since the issue 6543 fix it no longer
    # keeps its conversion (see the test).

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_pinned_h2d_storage_offset_view_keeps_conversion(self, dtype):
        base = (torch.arange(8192, dtype=torch.int64) % 31).to(dtype)
        pinned = base.pin_memory()
        view = pinned[37:8101]  # non-zero storage offset + partial slice

        dev = view.to("spyre")
        torch.testing.assert_close(dev.cpu(), view, rtol=0, atol=0)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_pinned_h2d_strided_view_keeps_conversion(self, dtype):
        base = (torch.arange(4096, dtype=torch.int64) % 31).to(dtype)
        pinned = base.pin_memory()
        view = pinned.view(64, 64)[:, ::2]  # stride gaps between rows

        dev = view.to("spyre")
        torch.testing.assert_close(dev.cpu(), view, rtol=0, atol=0)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_pinned_h2d_broadcast_strides_materialized_dense(self, dtype):
        # Before the issue 6543 fix this view kept its conversion
        # descriptor: the broadcast (zero) stride is a layout
        # dci_is_identity_copy must reject. spyre_copy_from now
        # materializes a CPU source with a stride-0 dim (size > 1) via
        # contiguous() before the DMA, so the source arrives dense — and
        # pageable, since .contiguous() of a pinned view is not pinned —
        # and the identity raw-DMA path is the correct one. That also
        # makes the stride-0 guard in dci_is_identity_copy unreachable
        # from this test: what it protects now is the materialization
        # itself.
        row = (torch.arange(64, dtype=torch.int64) % 31).to(dtype)
        pinned = row.pin_memory()
        view = pinned.unsqueeze(0).expand(32, 64)  # broadcast (zero) stride

        dev = view.to("spyre")
        torch.testing.assert_close(dev.cpu(), view, rtol=0, atol=0)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_pinned_h2d_into_device_slice_keeps_conversion(self, dtype):
        # The device side is the strided side here: a copy into a device slice
        # must keep its DCI, since a raw DMA would write storage-base-relative
        # bytes instead of the slice's. The offset is stick-aligned (128
        # elements is a whole stick for both int8 and fp32) so the test does
        # not depend on the pre-existing mid-stick int8 slice bug, which is
        # flex-version dependent.
        pinned = (torch.arange(4096, dtype=torch.int64) % 31).to(dtype).pin_memory()
        dev = torch.zeros(8192, dtype=dtype, device="spyre")

        dev[128:4224].copy_(pinned)
        torch.testing.assert_close(dev[128:4224].cpu(), pinned, rtol=0, atol=0)
        torch.testing.assert_close(
            dev[:128].cpu(), torch.zeros(128, dtype=dtype), rtol=0, atol=0
        )

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_pinned_d2h_from_device_slice_keeps_conversion(self, dtype):
        # Mirror of the above: reading a device slice out into a pinned host
        # tensor must also keep the conversion for the device-side offset.
        # Stick-aligned offset, same rationale as above.
        dev = (torch.arange(8192, dtype=torch.int64) % 31).to(dtype).to("spyre")
        y = torch.empty(4096, dtype=dtype, pin_memory=True)

        y.copy_(dev[128:4224])
        torch.testing.assert_close(y, dev[128:4224].cpu(), rtol=0, atol=0)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_slice_copy_into_same_size_host_buffer(self, dtype):
        # Regression test: the identity-copy skip must compare the copied
        # region, not the host storage size. y is exactly as large as the
        # device allocation, but only y[:4096] is the copy destination -- a
        # whole-allocation raw DMA here would overwrite y[4096:] with device
        # data (silent corruption).
        src = ((torch.arange(8192, dtype=torch.int64) % 31) + 1).to(dtype)
        dev = src.to("spyre")

        for pin in (False, True):
            y = torch.full((8192,), -1, dtype=dtype, pin_memory=pin)
            y[:4096].copy_(dev[:4096])
            torch.testing.assert_close(y[:4096], src[:4096], rtol=0, atol=0)
            torch.testing.assert_close(
                y[4096:], torch.full((4096,), -1, dtype=dtype), rtol=0, atol=0
            )

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_pinned_round_trip_same_format(self, dtype):
        # The flagship fast-path combination: a same-format pinned tensor is
        # submitted as a raw pinned DMA (DCI stripped) in both directions.
        # fp16 keeps the conversion path and never exercises this.
        x = (torch.arange(8192, dtype=torch.int64) % 31).to(dtype)
        pinned = x.pin_memory()

        dev = pinned.to("spyre")
        torch.testing.assert_close(dev.cpu(), x, rtol=0, atol=0)

        y = torch.empty(8192, dtype=dtype, pin_memory=True)
        y.copy_(dev, non_blocking=True)
        torch.accelerator.synchronize()
        torch.testing.assert_close(y, x, rtol=0, atol=0)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_d2h_dense_leading_slice(self, dtype):
        # d[:4096].cpu() is dense with offset 0 but covers only part of the
        # device allocation: the identity-copy skip must not fire, or the raw
        # DMA (sized from the whole allocation) would overrun the 4096-element
        # host buffer returned by .cpu().
        src = (torch.arange(8192, dtype=torch.int64) % 31).to(dtype)
        dev = src.to("spyre")

        out = dev[:4096].cpu()
        torch.testing.assert_close(out, src[:4096], rtol=0, atol=0)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_non_blocking_pageable_h2d_source_freed(self, dtype):
        # With the DCI stripped there is no caller-thread staging copy, so
        # flex reads the pageable source pages from the scheduler thread
        # after the copy call returns. Dropping the only reference right
        # after a non-blocking copy must not free those pages under the
        # in-flight DMA.
        n = 8192
        dev = torch.empty(n, dtype=dtype, device="spyre")
        src = ((torch.arange(n, dtype=torch.int64) % 31) + 1).to(dtype)
        expected = src.clone()

        dev.copy_(src, non_blocking=True)
        del src
        torch.accelerator.synchronize()
        torch.testing.assert_close(dev.cpu(), expected, rtol=0, atol=0)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
            subtest(torch.float16, name="fp16"),
        ],
    )
    @parametrize("entry", ["copy", "to", "to_layout", "to_dynamic"])
    def test_non_blocking_pageable_h2d_source_reusable(self, dtype, entry):
        # As on CUDA, a pageable source may be overwritten as soon as a
        # non-blocking H2D returns. Queued matmuls hold the DMA back, so a DMA
        # that read the source late would see the overwrite. Every layout here
        # is dense, so int8 and fp32 take the DCI-less path, the one that reads
        # the source late; fp16 takes the conversion path.
        from torch_spyre._C import (
            SpyreTensorLayout,
            get_device_dtype,
            get_elem_in_stick,
        )

        eps = get_elem_in_stick(dtype)
        # A 2-D default layout is tiled and keeps the conversion, so the
        # reservation, which needs a 2-D host shape, gets rows outermost.
        shape = (64, eps) if entry == "to_dynamic" else (64 * eps,)
        src = ((torch.arange(64 * eps) % 31) + 1).to(dtype).reshape(shape)
        expected = src.clone()
        _queue_matmuls()
        if entry == "copy":
            dev = torch.empty(shape, dtype=dtype, device="spyre")
            dev.copy_(src, non_blocking=True)
        elif entry == "to":
            dev = src.to("spyre", non_blocking=True)
        elif entry == "to_layout":
            layout = SpyreTensorLayout(list(shape), dtype)
            dev = src.to("spyre", non_blocking=True, device_layout=layout)
        else:
            rows_outermost = SpyreTensorLayout(
                device_size=[64, 1, eps],
                stride_map=[eps, eps, 1],
                device_dtype=get_device_dtype(dtype),
                valid_elements={(0,): 64, (1, 2): eps},
            )
            dev = src.to(
                "spyre",
                non_blocking=True,
                device_layout=rows_outermost,
                dynamic={0: {"min": 8, "max": 64, "granularity": 8}},
            )
        src.fill_(-1)
        torch.accelerator.synchronize()
        torch.testing.assert_close(dev.cpu(), expected, rtol=0, atol=0)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
            subtest(torch.float16, name="fp16"),
        ],
    )
    def test_non_blocking_pinned_h2d_source(self, dtype):
        # A pinned source is not staged: the DMA, held back by queued matmuls,
        # reads it after the call returns. int8 and fp32 take the raw pinned
        # DMA, fp16 the conversion path.
        src = ((torch.arange(8192) % 31) + 1).to(dtype).pin_memory()
        dev = torch.empty(8192, dtype=dtype, device="spyre")
        _queue_matmuls()
        dev.copy_(src, non_blocking=True)
        torch.accelerator.synchronize()
        torch.testing.assert_close(dev.cpu(), src, rtol=0, atol=0)

    def test_non_blocking_h2d_expanded_source(self):
        # Issue 6543: an expanded (pinned) source is materialized into a
        # pageable dense temporary inside spyre_copy_from before the DMA.
        # The DMA, held back by queued matmuls, must not read that
        # temporary after spyre_copy_from returns and it goes out of
        # scope. Since the SPYRE_DISABLE_ASYNC_H2D gate was dropped
        # (#7057) this really is asynchronous: fp16 keeps the conversion
        # path, which stages the source on the calling thread; a
        # same-format dense source would be staged into a pinned buffer.
        # Either way the temporary is consumed before spyre_copy_from
        # returns, and the in-flight DMA reads only the staging.
        row = (torch.arange(8192) % 251).to(torch.float16).pin_memory()
        src = row.unsqueeze(0).expand(4, 8192)  # broadcast (zero) stride
        dev = torch.empty(4, 8192, dtype=torch.float16, device="spyre")
        _queue_matmuls()
        dev.copy_(src, non_blocking=True)
        torch.accelerator.synchronize()
        torch.testing.assert_close(dev.cpu(), src, rtol=0, atol=0)

    def test_h2d_to_with_device_layout_accepts_copy(self):
        # torch's .to() parser, which reads non_blocking here, rejects copy.
        from torch_spyre._C import SpyreTensorLayout

        src = torch.ones(64, 128, dtype=torch.float16)
        layout = SpyreTensorLayout([64, 128], torch.float16)
        dev = src.to("spyre", device_layout=layout, copy=True)
        torch.testing.assert_close(dev.cpu(), src, rtol=0, atol=0)

    def test_d2d_to_with_device_layout_compares_valid_elements(self):
        # .to(device_layout=) on a device tensor returns it unchanged only when
        # the requested layout is its own, valid_elements included (#5905). A
        # layout with the same geometry but other valid extents gets a copy
        # that carries the requested layout.
        from torch_spyre._C import SpyreTensorLayout

        src = torch.arange(64 * 128, dtype=torch.float16).reshape(64, 128)
        dev = src.to("spyre")
        own = dev.device_tensor_layout()
        self.assertIs(dev.to("spyre", device_layout=own), dev)

        unknown = SpyreTensorLayout(
            list(own.device_size),
            list(own.stride_map),
            own.device_dtype,
            {},
            own.element_arrangement,
        )
        self.assertNotEqual(own.valid_elements, {})
        self.assertTrue(unknown.equals_ignoring_valid_elements(own))

        moved = dev.to("spyre", device_layout=unknown)
        self.assertIsNot(moved, dev)
        self.assertEqual(moved.device_tensor_layout(), unknown)
        # Against dev, not src: the device fp16 format rounds some of these
        # integers on the way in.
        torch.testing.assert_close(moved.cpu(), dev.cpu(), rtol=0, atol=0)

    @parametrize("form", ["keyword", "positional"])
    @parametrize("entry", ["to_layout", "to_dynamic"])
    def test_non_blocking_forwarded_by_spyre_to(self, form, entry):
        # .to(device_layout=) and .to(dynamic=) copy through copy_tensor; it
        # must get the caller's non_blocking flag in either spelling.
        from unittest import mock

        import torch_spyre._C as spyre_c

        src = torch.ones(64, 128, dtype=torch.float16)
        extra = (
            {"device_layout": spyre_c.SpyreTensorLayout([64, 128], torch.float16)}
            if entry == "to_layout"
            else {"dynamic": {0: {"min": 8, "max": 64, "granularity": 8}}}
        )
        for non_blocking in (False, True):
            args = (
                ("spyre", torch.float16, non_blocking)
                if form == "positional"
                else ("spyre",)
            )
            kwargs = {} if form == "positional" else {"non_blocking": non_blocking}
            with mock.patch.object(
                spyre_c, "copy_tensor", wraps=spyre_c.copy_tensor
            ) as copy:
                dev = src.to(*args, **kwargs, **extra)
                torch.accelerator.synchronize()
            self.assertEqual(copy.call_args.kwargs["non_blocking"], non_blocking)
            torch.testing.assert_close(dev.cpu(), src, rtol=0, atol=0)

    @parametrize("non_blocking", [False, True])
    def test_empty_source_to_with_device_layout(self, non_blocking):
        # copy_tensor, which .to(device_layout=) calls directly, used to crash
        # on a zero-size source instead of copying nothing.
        from torch_spyre._C import SpyreTensorLayout

        src = torch.empty(0, 64, dtype=torch.float16)
        layout = SpyreTensorLayout([0, 64], torch.float16)
        dev = src.to("spyre", device_layout=layout, non_blocking=non_blocking)
        torch.accelerator.synchronize()
        self.assertEqual(dev.shape, src.shape)
        self.assertEqual(dev.cpu().shape, src.shape)

    @parametrize(
        "dtype",
        [
            subtest(torch.int8, name="int8"),
            subtest(torch.float32, name="fp32"),
        ],
    )
    def test_non_blocking_pinned_d2h_freed_and_reused(self, dtype):
        # A pinned destination freed to the staging cache right after a
        # non-blocking D2H must not be handed back out while the DMA is
        # still writing it (the in-flight buffer is retained by the DMA's
        # completion callback). Whether the next allocation recycles the
        # freed buffer is timing-dependent, so this checks the observable
        # contract: the copy completes without error and later pinned
        # traffic through the cache is intact.
        n = 8192
        src = ((torch.arange(n, dtype=torch.int64) % 31) + 1).to(dtype)
        dev = src.to("spyre")

        y = torch.empty(n, dtype=dtype, pin_memory=True)
        y.copy_(dev, non_blocking=True)
        del y

        z = torch.empty(n, dtype=dtype, pin_memory=True)
        z.fill_(-1)
        torch.accelerator.synchronize()

        expected = ((torch.arange(n, dtype=torch.int64) % 31) + 1).to(dtype)
        torch.testing.assert_close(
            z.copy_(dev, non_blocking=False), expected, rtol=0, atol=0
        )

    def test_pinned_h2d_partial_stick_layout_keeps_conversion(self):
        # 64x32 int8 maps to a partial-stick device layout: the DCI carries
        # real stickification and must survive the identity-copy skip.
        expected = (torch.arange(64 * 32, dtype=torch.int64) % 31).to(torch.int8)
        pinned = expected.reshape(64, 32).pin_memory()

        dev = pinned.to("spyre")
        torch.testing.assert_close(dev.cpu(), pinned, rtol=0, atol=0)

    def test_zero_size_pinned_allocation(self):
        cpu = torch.empty(0, dtype=torch.float16, pin_memory=True)
        self.assertEqual(cpu.numel(), 0)
        self.assertEqual(cpu.device.type, "cpu")

    def test_empty_host_cache_preserves_active_allocation(self):
        active = torch.empty(4096, dtype=torch.float16, pin_memory=True)
        active.fill_(7)

        torch.accelerator.empty_host_cache()

        self.assertTrue(active.is_pinned())
        self.assertTrue(active.eq(7).all())

        del active
        torch.accelerator.empty_host_cache()
        replacement = torch.empty(4096, dtype=torch.float16, pin_memory=True)
        self.assertTrue(replacement.is_pinned())

    def test_empty_factory_in_device_context(self):
        # The error only repros if at least one allocation
        # has already happened
        _ = torch.empty(64, dtype=torch.float16, device="spyre")

        with torch.device("spyre"):
            a = torch.empty(50, dtype=torch.float16)
        self.assertEqual(a.device.type, "spyre")

    def test_empty_size_arguments(self):
        # Positional size argument
        a = torch.empty((2, 3), device="spyre", dtype=torch.float16)
        self.assertEqual(tuple(a.shape), (2, 3))

        # Keyword size argument
        a = torch.empty(size=(2, 3), device="spyre", dtype=torch.float16)
        self.assertEqual(tuple(a.shape), (2, 3))

        # Both positonal and keyword size arguments
        with pytest.raises(
            TypeError,
            match="received an invalid combination of arguments",
        ):
            torch.empty((2, 3), size=(2, 3), device="spyre", dtype=torch.float16)

    def test_ones_factory(self):
        a = torch.ones(50, device="spyre", dtype=torch.float16)
        self.assertEqual(a.device.type, "spyre")
        a_cpu = a.cpu()
        self.assertTrue(a_cpu.eq(1.0).all())

    def test_str(self):
        a = torch.tensor([1, 2], dtype=torch.float16).to("spyre")
        a_repr = str(a)

        def normalize_device(s):
            return re.sub(r"(device='spyre):\d+'", r"\1:0'", s)

        a_repr = normalize_device(a_repr)

        # Check the the print includes all elements and Spyre device
        expected_a_repr = "tensor([1., 2.], dtype=torch.float16, device='spyre:0')"
        self.assertEqual(expected_a_repr, a_repr)

    def test_repr(self):
        a = torch.tensor([1.234242424234, 2], dtype=torch.float16).to("spyre")
        try:
            a_repr = f"{a}"
        except RuntimeError as err:
            self.fail(f"Printing tensor failed with runtime error {err}")

        def normalize_device(s):
            return re.sub(r"(device='spyre):\d+'", r"\1:0'", s)

        a_repr = normalize_device(a_repr)

        # Check the the print includes all elements and Spyre device
        expected_a_repr = (
            "tensor([1.2344, 2.0000], dtype=torch.float16, device='spyre:0')"
        )
        self.assertEqual(expected_a_repr, a_repr)

    def test_printing(self):
        t = torch.ones((2, 3), device="spyre", dtype=torch.float16)

        # Try printing
        try:
            print(t)
            print("Tensor printing works!")
        except NotImplementedError as e:
            self.fail(f"Spyre backend should support tensor printing: {e}")

    @contextmanager
    def _device_transfer_warnings(
        self,
        expect_downcast_warning=False,
        ignored_warning_message=None,
    ):
        """CPU↔spyre transfer tests: PyTorch-style warn_always + recorded warnings.

        Uses ``set_warn_always_context(True)`` (same as ``TestCase.assertWarnsOnceRegex``)
        so TORCH_WARN_ONCE behaves consistently, then applies Spyre-specific int64
        downcast expectations (and optional ignored fallback warnings).
        """
        with set_warn_always_context(True):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                if ignored_warning_message is not None:
                    warnings.filterwarnings(
                        "ignore",
                        message=ignored_warning_message,
                    )
                yield

        msg = "does not support int64"
        recorded = [str(w.message) for w in rec]
        if expect_downcast_warning:
            self.assertTrue(
                any(msg in s for s in recorded),
                f"Expected warning containing '{msg}', got: {recorded}",
            )
        else:
            self.assertEqual(len(recorded), 0, f"Expected no warnings, got: {recorded}")

    def _assert_roundtrip_close(self, x_original, x_roundtrip, dtype):
        if dtype == torch.float8_e4m3fn:
            torch.testing.assert_close(
                x_original.float(),
                x_roundtrip.float(),
            )
        else:
            torch.testing.assert_close(
                x_original,
                x_roundtrip,
                rtol=2e-3,
                atol=1e-5,
                check_dtype=False,
            )

    def _assert_zero_dim_roundtrip(self, x_original, x_roundtrip, dtype):
        self.assertEqual(x_original.ndim, 0)
        self.assertEqual(x_original.numel(), 1)
        self.assertEqual(x_roundtrip.ndim, 0)
        self.assertEqual(x_roundtrip.numel(), 1)
        self._assert_roundtrip_close(x_original, x_roundtrip, dtype)

    def _roundtrip_to_spyre_and_back(self, x, expect_warning=False):
        self.assertEqual(x.device.type, "cpu", "initial device is not cpu")

        with self._device_transfer_warnings(expect_downcast_warning=expect_warning):
            x_spyre = x.to("spyre")

        self.assertEqual(x_spyre.device.type, "spyre", "to device is not spyre")
        self.assertEqual(x_spyre.dtype, x.dtype)

        return x_spyre.to("cpu")

    def _run_scalar_add_case(self, dtype, scalar_factory, ignored_warning_message=None):
        dtypes_with_downcast_warning = {torch.int64}
        a = scalar_factory()
        self.assertEqual(a.ndim, 0)
        self.assertEqual(a.numel(), 1)

        with self._device_transfer_warnings(
            expect_downcast_warning=dtype in dtypes_with_downcast_warning,
            ignored_warning_message=ignored_warning_message,
        ):
            b = a.to(device="spyre").add(2.0).to(device="cpu")

        self.assertEqual(b.ndim, 0)
        self.assertEqual(b.numel(), 1)

        expected = a + 2
        if dtype == torch.float8_e4m3fn:
            torch.testing.assert_close(b.float(), expected.float())
        else:
            torch.testing.assert_close(
                b,
                expected,
                rtol=2e-3,
                atol=1e-5,
                check_dtype=False,
            )

    @parametrize(
        "factory_name",
        [
            subtest("zeros", name="zeros"),
            subtest("ones", name="ones"),
        ],
    )
    def test_cross_device_copy_scalar_fill(self, factory_name):
        tensor_factory = getattr(torch, factory_name)
        for dtype, scalar_factory in _SCALAR_ROUNDTRIP_DTYPE_CASES:
            x = scalar_factory(tensor_factory)
            x_cpu = self._roundtrip_to_spyre_and_back(
                x, expect_warning=dtype in {torch.int64}
            )
            self._assert_zero_dim_roundtrip(x, x_cpu, dtype)

    # Scalar 0-dim: spyre -> add(2.) -> cpu. int8: the conversion to float32 warns (#5364).
    # float8: SEN143_FP8 unsupported. float16/float32: pass; ignore known full() CPU fallback warn.
    @parametrize(
        "dtype, scalar_factory, ignored_warning_message",
        [
            subtest(
                (torch.int8, lambda: torch.tensor(10, dtype=torch.int8), None),
                name="int8",
                decorators=[_SCALAR_ADD_XFAIL_TO_DTYPE],
            ),
            subtest(
                (torch.bool, lambda: torch.tensor(True, dtype=torch.bool), None),
                name="bool",
            ),
            subtest(
                (torch.int64, lambda: torch.tensor(10, dtype=torch.int64), None),
                name="int64",
            ),
            subtest(
                (torch.uint8, lambda: torch.tensor(10, dtype=torch.uint8), None),
                name="uint8",
                decorators=[_SCALAR_ADD_XFAIL_UINT8_TO_DTYPE],
            ),
            subtest(
                (torch.int16, lambda: torch.tensor(10, dtype=torch.int16), None),
                name="int16",
                decorators=[_SCALAR_ADD_SKIP_INT],
            ),
            subtest(
                (torch.int32, lambda: torch.tensor(10, dtype=torch.int32), None),
                name="int32",
                decorators=[_SCALAR_ADD_SKIP_INT],
            ),
            subtest(
                (
                    torch.float8_e4m3fn,
                    lambda: torch.tensor(10.0, dtype=torch.float32).to(
                        dtype=torch.float8_e4m3fn
                    ),
                    None,
                ),
                name="float8_e4m3fn",
                decorators=[_SCALAR_ADD_RAISES_FP8],
            ),
            subtest(
                (
                    torch.float16,
                    lambda: torch.tensor(10, dtype=torch.float16),
                    _SCALAR_ADD_FALLBACK_FULL_WARN,
                ),
                name="float16",
            ),
            subtest(
                (
                    torch.float32,
                    lambda: torch.tensor(10, dtype=torch.float32),
                    _SCALAR_ADD_FALLBACK_FULL_WARN,
                ),
                name="float32",
            ),
        ],
    )
    def test_cross_device_copy_scalar_add(
        self, dtype, scalar_factory, ignored_warning_message
    ):
        self._run_scalar_add_case(
            dtype,
            scalar_factory,
            ignored_warning_message=ignored_warning_message,
        )

    def test_cross_device_copy(self):
        a = torch.rand(10, dtype=torch.float16)
        b = a.to(device="spyre").add(2.0).to(device="cpu")
        self.assertEqual(b, a + 2)

    # A plain .to("spyre").cpu() roundtrip cannot catch a byte-order bug: a raw DMA
    # swaps the bytes in both directions and the swaps cancel. Each test below
    # crosses the host/device boundary once with values the device produced or
    # consumed, so a big-endian host that skips ConvertData fails it (#5864).
    @parametrize("dtype", [torch.float16, torch.float32])
    def test_cross_device_copy_d2h_device_fill(self, dtype):
        out = torch.full((64,), 1.5, dtype=dtype, device="spyre").cpu()
        torch.testing.assert_close(
            out, torch.full((64,), 1.5, dtype=dtype), atol=0, rtol=0
        )

    @parametrize("dtype", [torch.float16, torch.float32])
    def test_cross_device_copy_h2d_device_op(self, dtype):
        x = torch.tensor([1.0, 2.0, 0.5, -7.25] * 16, dtype=dtype)
        out = (x.to("spyre") + 1.0).cpu()
        torch.testing.assert_close(out, x + 1.0, atol=0, rtol=0)

    # A device-to-device copy of a torch.bool tensor emitted no kernel and left
    # the destination as it was (#6043). Destinations that start all False and
    # all True catch a dropped copy whichever way the source leans.
    @parametrize("shape", [(64,), (256,), (67, 256)])
    @parametrize("source", ["host", "fp16_compare"])
    def test_d2d_copy_bool(self, shape, source):
        g = torch.Generator().manual_seed(6043)
        if source == "host":
            ref = torch.randn(shape, generator=g) > 0
            src = ref.to("spyre")
        else:
            x = torch.randn(shape, generator=g, dtype=torch.float16)
            ref = x > 0
            src = x.to("spyre") > 0
        for make_dst in (torch.zeros_like, torch.ones_like):
            dst = make_dst(src)
            dst.copy_(src)
            torch.testing.assert_close(dst.cpu(), ref, atol=0, rtol=0)
        torch.testing.assert_close(src.clone().cpu(), ref, atol=0, rtol=0)

    # A bool source broadcast into a larger destination goes through the
    # broadcast branch of the copy_from_d2d lowering: expand(...).clone() is the
    # repro of #6043, and copy_ of one row broadcasts the same way.
    @parametrize("n", [64, 256])
    def test_d2d_copy_bool_broadcast(self, n):
        g = torch.Generator().manual_seed(6043)
        ref = torch.randn(3, n, generator=g) > 0
        src = ref.to("spyre")
        expected = ref[:1].expand(4, n)
        torch.testing.assert_close(
            src[:1].expand(4, n).clone().cpu(), expected, atol=0, rtol=0
        )
        for make_dst in (torch.zeros, torch.ones):
            dst = make_dst(4, n, dtype=torch.bool).to("spyre")
            dst.copy_(src[:1])
            torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)

    # A stick-aligned slice of a bool tensor reaches the lowering with its
    # offset dropped, and _reoffset puts it back on the raw bool inputs. The
    # elements outside the slice must keep their values.
    def test_d2d_copy_bool_slice(self):
        g = torch.Generator().manual_seed(6043)
        ref = torch.randn(256, generator=g) > 0
        src = ref.to("spyre")
        for fill in (False, True):
            expected = torch.full((256,), fill)
            expected[64:128] = ref[64:128]
            dst = torch.full((256,), fill).to("spyre")
            dst[64:128].copy_(src[64:128])
            torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)

    # copy_ between dtypes converts to the destination's dtype, as .to() does.
    # Float sources get non-integer values, negative ones included, so a float ->
    # int copy that floors instead of truncating fails (#5126); fp16 -> bool gets
    # zeros and non-zero fractions. fp16 -> int32 and bool -> int32 change the
    # elements per stick, which the lowering converts in a buffer of its own.
    @parametrize(
        "src_dtype,dst_dtype",
        [
            (torch.float16, torch.bool),
            (torch.float16, torch.int32),
            (torch.float32, torch.int32),
            (torch.int32, torch.float32),
            (torch.bool, torch.float16),
            (torch.bool, torch.int32),
        ],
    )
    def test_d2d_copy_converts_dtype(self, src_dtype, dst_dtype):
        g = torch.Generator().manual_seed(6043)
        values = torch.randint(-4, 5, (256,), generator=g).to(torch.float32)
        if src_dtype.is_floating_point:
            values[:6] = torch.tensor([-0.4, -1.5, 2.7, 0.4, -2.7, 1.5])
        src = values.to(src_dtype)
        dst = torch.zeros(256, dtype=dst_dtype).to("spyre")
        dst.copy_(src.to("spyre"))
        torch.testing.assert_close(dst.cpu(), src.to(dst_dtype), atol=0, rtol=0)

    # A float conversion that changes the elements per stick staggers its output on
    # the device. The cast in copy_from_d2d's lowering must be laid out as a
    # conversion, tagged with that arrangement, so that the copy into dst restores
    # the order. Laid out as a plain pointwise op it was tagged STANDARD, and dst
    # read back permuted: 192 of 256 wrong for fp16 -> fp32 at (4, 64) (#7288).
    # The values are small integers, exact in every dtype, so only the order is
    # tested. The shapes cover a sub-stick row, one fp16 stick per row, whole
    # stick pairs, a row that ends inside a stick pair, and a 1-d tensor.
    @parametrize("shape", [(4, 8), (4, 64), (2, 128), (3, 96), (256,)])
    @parametrize(
        "src_dtype,dst_dtype",
        [
            (torch.float16, torch.float32),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.float16),
            (torch.float32, torch.bfloat16),
            (torch.int32, torch.float16),
            (torch.int32, torch.bfloat16),
        ],
    )
    def test_d2d_copy_converts_dtype_in_order(self, shape, src_dtype, dst_dtype):
        values = (torch.arange(math.prod(shape)) % 7 + 1).reshape(shape)
        src = values.to(src_dtype)
        dst = torch.full(shape, 77, dtype=dst_dtype).to("spyre")
        dst.copy_(src.to("spyre"))
        torch.testing.assert_close(dst.cpu(), src.to(dst_dtype), atol=0, rtol=0)

    # A compiled copy_ into a graph input is functionalized into aten.copy, which
    # converts the dtype, and a same-dtype copy_ write-back. Upstream's aten.copy
    # lowering emitted one conversion op, which the device lacks for the pairs that
    # go through float32 (fp16/bf16/bool -> int32, int32 -> fp16/bf16), so they
    # raised Unsupported, and its fp32 -> int32 floored the negative fractions
    # (#5126). The shapes cover a sub-stick row, one fp16 stick per row, whole
    # stick pairs, and a row that ends inside a stick pair.
    @parametrize("shape", [(4, 8), (4, 64), (2, 128), (3, 96)])
    @parametrize(
        "src_dtype,dst_dtype",
        [
            (torch.float16, torch.int32),
            (torch.bfloat16, torch.int32),
            (torch.bool, torch.int32),
            (torch.int32, torch.float16),
            (torch.int32, torch.bfloat16),
            (torch.float32, torch.int32),
            (torch.float16, torch.float32),
            (torch.float32, torch.float16),
        ],
    )
    def test_compiled_copy_converts_dtype(self, shape, src_dtype, dst_dtype):
        g = torch.Generator().manual_seed(6043)
        values = torch.randint(-4, 5, shape, generator=g).to(torch.float32)
        if src_dtype.is_floating_point:
            values.view(-1)[:6] = torch.tensor([-0.4, -1.5, 2.7, 0.4, -2.7, 1.5])
        src = values.to(src_dtype)
        dst = torch.full(shape, 7, dtype=dst_dtype).to("spyre")
        torch._dynamo.reset()
        torch.compile(lambda d, s: d.copy_(s), dynamic=False)(dst, src.to("spyre"))
        torch.testing.assert_close(dst.cpu(), src.to(dst_dtype), atol=0, rtol=0)

    def test_cross_device_copy_dtypes(self):
        dtype_configs = {
            torch.int8: lambda: (torch.rand(64, 64) * 100).to(dtype=torch.int8),
            torch.bool: lambda: torch.randint(0, 2, (64, 64), dtype=torch.bool),
            torch.int64: lambda: torch.randint(
                -32768, 32767, (64, 64), dtype=torch.int64
            ),
            torch.float8_e4m3fn: lambda: torch.rand(64, 64).to(
                dtype=torch.float8_e4m3fn
            ),
            torch.float16: lambda: torch.rand(64, 64, dtype=torch.float16),
            torch.float32: lambda: torch.rand(64, 64, dtype=torch.float32),
        }

        dtypes_with_downcast_warning = {torch.int64}

        for dtype, tensor_factory in dtype_configs.items():
            x = tensor_factory()
            x_cpu = self._roundtrip_to_spyre_and_back(
                x, expect_warning=dtype in dtypes_with_downcast_warning
            )
            self._assert_roundtrip_close(x, x_cpu, dtype)

    @parametrize(
        "dtype",
        [
            subtest(
                dtype,
                name=str(dtype).removeprefix("torch."),
            )
            for dtype in (torch.float32, torch.int32, torch.int64)
        ],
    )
    def test_eager_bool_to_dtype_readback(self, dtype):
        # An eager bool converts on device, and the result is read back directly.
        mask = ((torch.arange(4 * 128) % 3) == 0).reshape(4, 128)
        out = mask.to("spyre").to(dtype).cpu()
        torch.testing.assert_close(out, mask.to(dtype), atol=0, rtol=0)

    def test_eager_bool_to_float32_consumed(self):
        # Converting the float32 back to float16 on device restores the order.
        mask = ((torch.arange(4 * 128) % 3) == 0).reshape(4, 128)
        out = (mask.to("spyre").to(torch.float32) * 2).to(torch.float16).cpu()
        expected = (mask.to(torch.float32) * 2).to(torch.float16)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)

    def test_cross_device_inplace_error_msg(self):
        # Mirrors upstream test_cross_device_inplace_error_msg: the CPU tensor is the write target, so it must raise despite the scalar exemption below.
        a = torch.tensor(2.0)
        b = torch.tensor(2.0, device="spyre")
        with self.assertRaisesRegex(
            RuntimeError, "Expected all tensors to be on the same device"
        ):
            a += b

    def test_cross_device_scalar_op_allowed(self):
        # A single 0-dim CPU tensor as a non-write operand may mix with a spyre tensor (TensorIterator's allow_cpu_scalars_ exemption).
        spyre_t = torch.tensor(2.0, device="spyre")
        cpu_scalar = torch.tensor(3.0)

        result = spyre_t + cpu_scalar
        self.assertEqual(result.device.type, "spyre")
        self.assertEqual(result.to("cpu"), torch.tensor(5.0))

        spyre_t += cpu_scalar
        self.assertEqual(spyre_t.to("cpu"), torch.tensor(5.0))

    def test_cross_device_nonscalar_op_rejected(self):
        # The CPU-scalar exemption only covers 0-dim tensors; a non-scalar CPU tensor must still raise.
        spyre_t = torch.tensor([1.0, 2.0], device="spyre")
        cpu_t = torch.tensor([1.0, 2.0])
        with self.assertRaisesRegex(
            RuntimeError, "Expected all tensors to be on the same device"
        ):
            spyre_t + cpu_t

    @pytest.mark.xfail(
        raises=NotImplementedError,
        reason="data-dependent output not supported (no aten::masked_select)",
        strict=True,
    )
    def test_data_dependent_output(self):
        cpu_a = torch.randn(10)
        a = cpu_a.to(device="spyre")
        mask = a.gt(0)
        out = torch.masked_select(a, mask)

        self.assertEqual(out, cpu_a.masked_select(cpu_a.gt(0)))

    # simple test to make sure allocation size is different between spyre and cpu
    # this will be built out more once we have an op running in spyre
    # currently this never finishes because of an issue with closing the
    # program -- that will be solved in separate PR
    # (this was tested in isolation)
    def test_allocation_size(self):
        x = torch.tensor([1, 2], dtype=torch.float16, device="spyre")
        y = torch.tensor([1, 2], dtype=torch.float16)
        x_storage_nbytes = x.untyped_storage().nbytes()
        self.assertEqual(x_storage_nbytes, 128)
        self.assertNotEqual(
            x_storage_nbytes,
            y.untyped_storage().nbytes(),
            "spyre vs cpu allocation size should differ",
        )

    def test_spyre_round_trip(self):
        dtypes = [torch.float16]
        for dtype in dtypes:
            x = torch.tensor([1, 2], dtype=dtype)
            self.assertEqual(x.device.type, "cpu", "initial device is not cpu")
            x_spyre = x.to("spyre")
            self.assertEqual(x_spyre.device.type, "spyre", "to device is not spyre")
            x_cpu = x_spyre.to("cpu")
            torch.testing.assert_close(
                x,
                x_cpu,
                msg=f"round trip copy produces incorrect results for dtype={dtype}",
            )

    def test_default_on_import(self):
        import torch_spyre  # noqa: F401

        self.assertTrue(torch.spyre.get_downcast_warning())

    def test_set_get_roundtrip(self):
        import torch_spyre  # noqa: F401

        torch.spyre.set_downcast_warning(False)
        self.assertFalse(torch.spyre.get_downcast_warning())
        torch.spyre.set_downcast_warning(True)
        self.assertTrue(torch.spyre.get_downcast_warning())

    def test_warning_emitted_when_enabled(self):
        import torch_spyre  # noqa: F401

        t = torch.randint(-32768, 32767, (64, 64), dtype=torch.int64)
        torch.spyre.set_downcast_warning(True)
        with set_warn_always_context(True):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                t.to(device="spyre")
        self.assertTrue(
            any("does not support int64" in str(w.message) for w in rec),
            msg="expected int64 downcast warning when enabled",
        )

    def test_warning_suppressed_when_disabled(self):
        import torch_spyre  # noqa: F401

        torch.spyre.set_downcast_warning(False)
        t = torch.randint(-32768, 32767, (64, 64), dtype=torch.int64)
        with set_warn_always_context(True):
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                t.to(device="spyre")
        self.assertEqual(len(rec), 0)

    def test_allocation_and_copy_dtypes(self):
        # allocation and device to host cases
        for dtype in [
            torch.float16,
            torch.float32,
            torch.bool,
            torch.int8,
            torch.bfloat16,
        ]:
            x = torch.empty(64, dtype=dtype, device="spyre")
            x.cpu()

        for dtype in [torch.float64]:
            with self.assertRaises(RuntimeError):
                x = torch.empty(64, dtype=dtype, device="spyre")
                x.cpu()

        # allocation and host to device cases
        for dtype in [
            torch.float16,
            torch.float32,
            torch.bool,
            torch.int8,
            torch.bfloat16,
        ]:
            x = torch.empty(64, dtype=dtype)
            x.to("spyre")

        for dtype in [torch.float64]:
            with self.assertRaises(RuntimeError):
                x = torch.empty(64, dtype=dtype)
                x.to("spyre")

    def test_detach(self):
        # exercises the shallow copy code path
        for dtype in [torch.float16, torch.float32, torch.bool, torch.int8]:
            x = torch.empty(64, dtype=dtype, device="spyre")
            x.detach().cpu()

    def test_hooks_on_import(self):
        dev = torch._C._get_accelerator()
        self.assertEqual(str(dev), "spyre")

    def test_memory_allocated(self):
        torch.spyre.memory.reset_peak_memory_stats()
        torch.spyre.memory.reset_accumulated_memory_stats()

        prev_allocated = torch.spyre.memory.memory_allocated()
        prev_max_allocated = torch.spyre.memory.max_memory_allocated()

        self.assertEqual(
            prev_allocated, prev_max_allocated
        )  # Due to reset_peak_memory_stats
        x = torch.rand((64, 64), dtype=torch.float16)
        mem_size = x.numel() * x.element_size()  # 8192 bytes
        self.assertEqual(x.device.type, "cpu")
        self.assertEqual(torch.spyre.memory.memory_allocated(), prev_allocated)

        x = x.to("spyre")
        self.assertEqual(x.device.type, "spyre")
        self.assertEqual(
            torch.spyre.memory.memory_allocated(), prev_allocated + mem_size
        )

        del x
        self.assertEqual(torch.spyre.memory.memory_allocated(), prev_allocated)

        # Test max
        self.assertEqual(
            torch.spyre.memory.max_memory_allocated(), prev_max_allocated + mem_size
        )

    def test_spyre_device_count_and_set_device(self):
        count = torch.spyre.device_count()

        assert isinstance(count, int)
        assert count > 0

        orig = torch.spyre.current_device()

        try:
            for i in range(min(2, count)):
                torch.spyre.set_device(i)
                assert torch.spyre.current_device() == i

            with pytest.raises(Exception):
                torch.spyre.set_device(count)

            with pytest.raises(Exception):
                torch.spyre.set_device(-1)
        finally:
            torch.spyre.set_device(orig)

    def test_instantiate_device_type_tests_mro(self):
        """Verify that instantiate_device_type_tests works with TestCase
        base class and only_for=("privateuse1",).

        Previously, inheriting from PrivateUse1TestBase caused an MRO
        conflict when instantiate_device_type_tests tried to create a
        dynamic subclass that also inherits PrivateUse1TestBase.
        Using plain TestCase + only_for avoids the conflict.
        """
        from torch.testing._internal.common_device_type import (
            instantiate_device_type_tests,
        )

        class _TestMROCheck(TestCase):
            def test_device_is_spyre(self):
                pass

        ns = {"_TestMROCheck": _TestMROCheck}
        # This must not raise TypeError about MRO
        instantiate_device_type_tests(_TestMROCheck, ns, only_for=("privateuse1",))

        # instantiate_device_type_tests creates a class named either
        # _TestMROCheckPRIVATEUSE1 (PT <=2.10) or _TestMROCheckSPYRE (PT 2.11+)
        expected_names = ("_TestMROCheckPRIVATEUSE1", "_TestMROCheckSPYRE")
        found = [n for n in expected_names if n in ns]
        assert found, f"Expected one of {expected_names} in namespace, got {list(ns)}"

        # The generated class should be instantiable (valid MRO)
        cls = ns[found[0]]
        assert issubclass(cls, TestCase)

    def test_device_to_device(self):
        """Test simple device-to-device copy using tensor.copy_() method."""
        src = torch.randn(3, dtype=torch.float16, device="spyre")
        dst = torch.empty(3, dtype=torch.float16, device="spyre")

        dst.copy_(src)

        # Verify the copy worked
        assert torch.allclose(src.cpu(), dst.cpu())
        assert src.data_ptr() != dst.data_ptr()

    def test_device_to_device_with_view(self):
        """Test more complex device-to-device copy using tensor.copy_() method."""
        a = torch.randn(512, 512).to("spyre")
        b = torch.zeros((512, 512), device="spyre")
        c = b.view((64, 8, 512))
        b.copy_(a)
        assert torch.allclose(a.cpu(), b.cpu())
        assert torch.allclose(a.cpu().view(64, 8, 512), c.cpu())

    def test_d2h_copy_of_expanded_view(self):
        """D2H copy of a tensor with stride-0 (broadcast) dims must produce
        the broadcast values, not the underlying storage's contents."""
        src = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float16, device="spyre")
        expected = torch.tensor([[1, 2, 3, 4]] * 3, dtype=torch.float16)

        expanded = src.unsqueeze(0).expand(3, 4)
        self.assertFalse(expanded.is_contiguous())
        self.assertEqual(expanded.stride(), (0, 1))
        self.assertEqual(expanded.cpu(), expected)

        # broadcast_to is the alternate API for the same view shape.
        self.assertEqual(src.broadcast_to(3, 4).cpu(), expected)

        # Multiple stride-0 dims (column-broadcast inside row-broadcast).
        col = torch.tensor([10.0, 20.0], dtype=torch.float16, device="spyre")
        wide = col.unsqueeze(1).expand(2, 5)
        self.assertEqual(
            wide.cpu(),
            torch.tensor([[10] * 5, [20] * 5], dtype=torch.float16),
        )

        # Slice then expand: storage_offset != 0 exercises the asymmetry
        # between the on-device alloc view (must read from offset 0) and
        # the CPU-side view (must read from self.storage_offset()).
        base = torch.tensor(
            [float(i) for i in range(20)], dtype=torch.float16, device="spyre"
        )
        sliced_expanded = base[5:9].unsqueeze(0).expand(3, 4)
        self.assertEqual(sliced_expanded.storage_offset(), 5)
        self.assertEqual(
            sliced_expanded.cpu(),
            torch.tensor([[5, 6, 7, 8]] * 3, dtype=torch.float16),
        )

        data = [
            [float(i) for i in range(0, 20)],
            [float(i) for i in range(20, 40)],
            [float(i) for i in range(40, 60)],
            [float(i) for i in range(60, 80)],
        ]

        # Slice then expand to original sizes: destination sizes == source sizes
        # exercises the edge case where the device tensor sizes and dma_sizes
        # have the same number of elements yet the sizes represent a expanded
        # slice and the dma_sizes represent the original data.
        base = torch.tensor(data, dtype=torch.float16, device="spyre")
        sliced_expanded = base[1:2].expand(4, 20)
        self.assertEqual(sliced_expanded.storage_offset(), 20)
        self.assertEqual(
            sliced_expanded.cpu(),
            torch.tensor([data[1]] * 4, dtype=torch.float16),
        )

    def test_eager_expand_broadcast_reduction(self):
        """Eager dispatch compiles a standalone kernel over the already-
        materialised expand() output, a distinct trigger from the compiled
        path's fused expand+sum kernel, so it needs its own check."""
        x_cpu = torch.randint(-3, 4, (70,), dtype=torch.int32).to(torch.float16)
        x = x_cpu.to("spyre")
        actual = x.expand(2, 32, 70).sum(dim=-1).cpu().float()
        expected = x_cpu.float().expand(2, 32, 70).sum(dim=-1)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual, expected))

    def test_d2h_copy_of_strided_slice(self):
        """D2H of a strided slice (e.g. t[::2]) must produce the slice's
        logical values, not over-DMA the parent's full allocation."""
        t = torch.tensor(
            [float(i) for i in range(10)],
            dtype=torch.float16,
            device="spyre",
        )
        sliced = t[::2]
        self.assertEqual(sliced.size(), (5,))
        self.assertEqual(sliced.stride(), (2,))
        self.assertEqual(
            sliced.cpu(),
            torch.tensor([0.0, 2.0, 4.0, 6.0, 8.0], dtype=torch.float16),
        )

    def test_d2h_copy_of_transposed_view(self):
        """Transpose / column-major D2H must NOT be intercepted by the
        realize-on-CPU path; the existing DMA path handles those layouts
        correctly. Guards against re-broadening the trigger to
        !is_contiguous(), which infinite-loops when dma_strides is
        column-major (as produced by some Inductor-codegen outputs)."""
        m = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
            dtype=torch.float16,
            device="spyre",
        )
        mt = m.t()
        self.assertFalse(mt.is_contiguous())
        self.assertEqual(mt.stride(), (1, 4))
        self.assertEqual(
            mt.cpu(),
            torch.tensor(
                [[1, 5, 9], [2, 6, 10], [3, 7, 11], [4, 8, 12]],
                dtype=torch.float16,
            ),
        )

    @parametrize(
        "dev_rows, host_rows",
        [
            # A whole device tensor: the !dev_sliced branch of generate_dci.
            subtest((slice(None), slice(None)), name="whole_device"),
            # A sliced device source: the dev_sliced branch of the same path.
            subtest((slice(1, 3), slice(1, 3)), name="sliced_device"),
        ],
    )
    def test_d2h_copy_into_gapped_host_view(self, dev_rows, host_rows):
        """D2H into a host view whose row stride is not a multiple of the
        view's width must write each row at its own host offset: the D2H
        mirror of the H2D gapped-view tests. A DMA that describes the
        destination with the device allocation's packed strides writes rows
        back-to-back and spills device data into the gap columns."""
        # Row stride 192 is not a multiple of width 128; both are
        # stick-aligned. Integers below 251 differ between rows and are
        # exact in fp16.
        ref = (torch.arange(4 * 128) % 251).to(torch.float16).reshape(4, 128)
        dev = ref.to("spyre")[dev_rows]

        host_base = torch.zeros(4, 192, dtype=torch.float16)
        host_base[host_rows, :128].copy_(dev)

        expected = torch.zeros(4, 192, dtype=torch.float16)
        expected[host_rows, :128] = ref[dev_rows]
        torch.testing.assert_close(host_base, expected, rtol=0, atol=0)
        # Gap invariant, checked separately so a failure names the packed-
        # stride spill: the gap columns must stay zero.
        gap_nonzero = int(host_base[:, 128:].ne(0).sum())
        self.assertEqual(gap_nonzero, 0, "device data spilled into the gap columns")

    @parametrize(
        "alloc_shape, host_kind",
        [
            # A whole-allocation transposed device source (dev = alloc.t()
            # covers its whole allocation, so dev_sliced is false) copied
            # into a host view whose strides differ from the device view's.
            #
            # alloc [128, 4]: the allocation's width (4) is below one stick
            # (64 fp16 elements), so the device layout pads the stick
            # dimension; dev = alloc.t() is [4, 128] with strides [1, 4].
            subtest(((128, 4), "contiguous"), name="padded_stick_contiguous_host"),
            # A transposed device source copied into a gapped host
            # destination, host_base[:, :128] of a [4, 192] base.
            subtest(((128, 4), "gapped"), name="padded_stick_gapped_host"),
            # A column-major host destination: host_base[:, :4].t() of a
            # [128, 128] base, strides [1, 128].
            subtest(((128, 4), "transposed"), name="padded_stick_transposed_host"),
            # alloc [4, 128]: stick-multiple width; dev = alloc.t() is
            # [128, 4] with strides [1, 128].
            subtest(((4, 128), "contiguous"), name="stick_multiple_contiguous_host"),
        ],
    )
    def test_d2h_copy_of_transposed_source_into_host_view(self, alloc_shape, host_kind):
        """D2H of a whole-allocation transposed device view into a host view
        whose strides differ from the device view's. The DMA must address
        the host view with its own strides: describing the destination as
        the dense device allocation writes the allocation's order into the
        host view's geometry. Integers
        below 251 differ between rows and are exact in fp16."""
        alloc_rows, alloc_cols = alloc_shape
        ref = (torch.arange(alloc_rows * alloc_cols) % 251).to(torch.float16)
        ref = ref.reshape(alloc_rows, alloc_cols)
        dev = ref.to("spyre").t()
        dev_rows, dev_cols = dev.shape

        if host_kind == "gapped":
            # Row stride dev_cols + 64 is not a multiple of the width.
            host_base = torch.zeros(dev_rows, dev_cols + 64, dtype=torch.float16)
            host_view = host_base[:, :dev_cols]
            gap = host_base[:, dev_cols:]
        elif host_kind == "transposed":
            # Column-major destination: host_base[:, :dev_rows].t().
            host_base = torch.zeros(dev_cols, dev_cols, dtype=torch.float16)
            host_view = host_base[:, :dev_rows].t()
            gap = host_base[:, dev_rows:]
        else:  # contiguous: the whole base is the destination.
            host_base = torch.zeros(dev_rows, dev_cols, dtype=torch.float16)
            host_view = host_base
            gap = None
        host_view.copy_(dev)

        expected = torch.zeros_like(host_base)
        if host_kind == "transposed":
            expected[:, :dev_rows].t().copy_(ref.t())
        else:
            expected[:, :dev_cols].copy_(ref.t())
        torch.testing.assert_close(host_base, expected, rtol=0, atol=0)
        if gap is not None:
            # Gap invariant, checked separately so a failure names the
            # packed-stride spill: the gap columns must stay zero.
            gap_nonzero = int(gap.ne(0).sum())
            self.assertEqual(gap_nonzero, 0, "device data spilled into the gap columns")

    def test_scalar_tensor(self):
        """Test to ensure we have scalar tensor on Spyre"""
        scalar = torch.tensor(3.14, dtype=torch.float16, device="spyre")
        assert scalar.dim() == 0

    def test_uint8_roundtrips_full_range(self):
        """uint8 must survive a host round trip over its whole range.

        uint8's host format is now SENUINT8 (1 byte, matching PyTorch's
        storage) while the device keeps SENUINT32, because the device has no
        1-byte unsigned format.  Before that, the host leg declared 4 bytes
        for a 1-byte buffer, so ConvertData's capacity read storage/4 and a
        D2H threw "output_shape_ volume (N elem) exceeds out buffer capacity
        (N/4 elem)", which shut the stream down for the rest of the process.

        128..255 matter most: a signed 1-byte host format would map them to
        val-256, so they are asserted explicitly rather than sampled.
        """
        cpu = torch.arange(256, dtype=torch.uint8)
        dev = cpu.to("spyre")
        self.assertEqual(dev.device.type, "spyre")
        self.assertEqual(dev.dtype, torch.uint8)
        self.assertEqual(dev.cpu(), cpu)
        # The signed-overflow boundary, called out separately.
        for v in (0, 1, 127, 128, 200, 254, 255):
            with self.subTest(value=v):
                t = torch.tensor([v], dtype=torch.uint8).to("spyre")
                self.assertEqual(int(t.cpu()[0]), v)

    def test_uint8_non_contiguous_roundtrip(self):
        """17x16 uint8 round trip in contiguous, transposed and strided views."""
        # % 251 (prime) instead of a plain arange: plain arange wraps at 256,
        # so row 16 would equal row 0 and a row-swap bug would pass.
        cpu = (torch.arange(272) % 251).to(torch.uint8).reshape(17, 16)
        for name, t in (
            ("contiguous", cpu),
            ("transposed", cpu.t()),
            ("strided", (torch.arange(544) % 251).to(torch.uint8)[::2].reshape(17, 16)),
        ):
            with self.subTest(view=name):
                self.assertEqual(t.to("spyre").cpu(), t)

    def test_uint8_allocation_still_allowed(self):
        """Allocating a uint8 tensor on device must keep working.

        torch.distributed allocates uint8 tensors internally
        (distributed_c10d.py, used by barrier() and the object collectives),
        so gating is_supported_dtype() on this would break the multi-Spyre
        barrier tests.
        """
        t = torch.empty(272, dtype=torch.uint8, device="spyre")
        self.assertEqual(t.device.type, "spyre")
        self.assertEqual(t.dtype, torch.uint8)

    def test_supported_dtypes_still_transferable(self):
        """The width gate must not reject dtypes whose host width matches.

        int16 is excluded because isDCIConversionSupported has no
        {SENINT16, SENINT16} pair, so its H2D fails on the conversion check
        rather than on this gate.
        """
        for dtype in (
            torch.int8,
            torch.int32,
            torch.int64,
            torch.bool,
            torch.float16,
            torch.float32,
            torch.bfloat16,
        ):
            with self.subTest(dtype=dtype):
                cpu = torch.ones(128, dtype=dtype)
                dev = cpu.to("spyre")
                self.assertEqual(dev.device.type, "spyre")
                self.assertEqual(dev.cpu().dtype, dtype)

    def test_d2h_h2d_dtype_conversion(self):
        """Test H2D (CPU -> Spyre) and D2H (Spyre -> CPU) dtype conversions.

        Tests roundtrip for each supported dtype conversion: create tensor on
        CPU with src_dtype, transfer to Spyre with dst_dtype (H2D), then back
        to CPU (D2H). Also tests that unsupported dtype conversions raise errors.
        """
        from torch_spyre._inductor.dtype_ops import DtypeOpTable

        float_tols = {
            torch.float16: (1e-3, 1e-3),
            torch.bfloat16: (1e-2, 1.6e-2),
            torch.float32: (1e-5, 1e-5),
        }

        def _make_cpu_tensor(dtype):
            if dtype.is_floating_point:
                # FP8 dtypes don't support torch.randn on CPU, create in FP32 first
                if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    return torch.randn(2, 2, dtype=torch.float32).to(dtype=dtype)
                return torch.randn(2, 2, dtype=dtype)
            if dtype == torch.bool:
                return torch.randint(0, 2, (2, 2), dtype=torch.int32).to(torch.bool)
            return torch.randint(0, 10, (2, 2), dtype=dtype)

        def _assert_values_equal(actual, expected, src_dtype, dst_dtype, ctx):
            if actual.is_floating_point():
                src_atol, src_rtol = float_tols.get(src_dtype, (1e-5, 1e-5))
                dst_atol, dst_rtol = float_tols.get(dst_dtype, (1e-5, 1e-5))
                atol = max(src_atol, dst_atol)
                rtol = max(src_rtol, dst_rtol)
                self.assertTrue(
                    torch.allclose(actual, expected, atol=atol, rtol=rtol),
                    msg=f"{ctx}: actual={actual}, expected={expected}",
                )
            else:
                self.assertEqual(actual, expected, msg=ctx)

        # D2H conversions not yet supported on the D2H path.
        skip_d2h_conversions = {
            (torch.float32, torch.float16),
        }

        # DCI doesn't support either direction for these conversions. int64 is
        # IEEE_INT32 on device, so it shares int32's gap.
        skip_eager_conversions = {
            (torch.float32, torch.int32),
            (torch.int32, torch.float32),
            (torch.float32, torch.int64),
            (torch.int64, torch.float32),
        }

        # Test supported conversions
        for src_dtype, dst_dtype in DtypeOpTable.get_table().keys():
            # Skip all FP8 conversions in eager mode - backend doesn't support them:
            # - H2D with conversion TO FP8: "does not support type conversion yet during copy"
            # - H2D with conversion FROM FP8: "Unsupported data format types"
            # - D2H with conversion FROM FP8: does not match with expected output due to "anywhere valid" issue
            # - D2H with conversion TO FP8: does not match with expected output due to "anywhere valid" issue
            # FP8 operations work correctly in torch.compile mode via custom ops
            if src_dtype in (torch.float8_e4m3fn, torch.float8_e5m2) or dst_dtype in (
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            ):
                continue

            if (src_dtype, dst_dtype) in skip_eager_conversions:
                continue

            ctx = f"H2D {src_dtype}->{dst_dtype}"
            h2d_src = _make_cpu_tensor(src_dtype)
            h2d_expected = h2d_src.to(dtype=dst_dtype)  # ground truth on CPU
            h2d_spyre = h2d_src.to("spyre", dtype=dst_dtype)
            self.assertEqual(h2d_spyre.device.type, "spyre", msg=ctx)
            self.assertEqual(h2d_spyre.dtype, dst_dtype, msg=ctx)
            _assert_values_equal(
                h2d_spyre.to("cpu"), h2d_expected, src_dtype, dst_dtype, ctx
            )

            if (dst_dtype, src_dtype) in skip_d2h_conversions:
                continue

            ctx = f"D2H {dst_dtype}->{src_dtype}"
            d2h_src = _make_cpu_tensor(dst_dtype)
            d2h_expected = d2h_src.to(dtype=src_dtype)  # ground truth on CPU
            d2h_spyre = d2h_src.to("spyre")
            d2h_cpu = d2h_spyre.to("cpu", dtype=src_dtype)
            self.assertEqual(d2h_cpu.device.type, "cpu", msg=ctx)
            self.assertEqual(d2h_cpu.dtype, src_dtype, msg=ctx)
            _assert_values_equal(d2h_cpu, d2h_expected, dst_dtype, src_dtype, ctx)

        # Test unsupported conversions
        unsupported_pairs = [
            (torch.int8, torch.float16),
            (torch.float32, torch.int32),
            (torch.float16, torch.int64),
            (torch.int32, torch.float32),
        ]

        for src_dtype, dst_dtype in unsupported_pairs:
            # Create tensor on CPU with src_dtype
            if src_dtype.is_floating_point:
                tensor = torch.randn(2, 2, dtype=src_dtype)
            else:
                tensor = torch.randint(0, 10, (2, 2), dtype=src_dtype)

            # H2D: Expect error when moving to Spyre with unsupported dst_dtype
            with self.assertRaises(RuntimeError):
                tensor.to("spyre", dtype=dst_dtype)

    def test_d2d_dtype_conversion_overloads(self):
        """Dtype-only ``Tensor.to`` overloads use the compiled D2D conversion.

        In particular, ``x.to(torch.float32)`` must recognize its first
        positional argument as a dtype rather than raw-copying bf16 bits into
        an fp32 allocation. D2D conversions produce a staggered element
        arrangement, so convert back to the source dtype before comparing on
        CPU.
        """
        from torch_spyre._C import ElementArrangement, get_spyre_tensor_layout

        pairs = (
            (torch.float16, torch.float32),
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.float16),
            (torch.float32, torch.bfloat16),
        )

        for src_dtype, dst_dtype in pairs:
            base_cpu = torch.linspace(-4, 4, 512, dtype=src_dtype).reshape(4, 128)
            source_cpu = base_cpu[1:3]
            source = base_cpu.to("spyre")[1:3]
            self.assertEqual(source.storage_offset(), 128)
            expected = source_cpu.to(dst_dtype).to(src_dtype)
            other = torch.empty_like(source, dtype=dst_dtype)
            expected_ea = (
                ElementArrangement.DL16_TO_FP32
                if dst_dtype == torch.float32
                else ElementArrangement.FP32_TO_DL16
            )

            conversions = (
                ("positional dtype", lambda: source.to(dst_dtype)),
                ("keyword dtype", lambda: source.to(dtype=dst_dtype)),
                ("device and dtype", lambda: source.to("spyre", dtype=dst_dtype)),
                ("other tensor", lambda: source.to(other)),
            )
            for overload, convert in conversions:
                with self.subTest(
                    src_dtype=src_dtype,
                    dst_dtype=dst_dtype,
                    overload=overload,
                ):
                    actual = convert()
                    self.assertEqual(actual.device.type, "spyre")
                    self.assertEqual(actual.dtype, dst_dtype)
                    self.assertEqual(
                        get_spyre_tensor_layout(actual).element_arrangement,
                        expected_ea,
                    )
                    restored = actual.to(src_dtype)
                    self.assertEqual(
                        get_spyre_tensor_layout(restored).element_arrangement,
                        ElementArrangement.STANDARD,
                    )
                    atol, rtol = (
                        (1e-2, 1.6e-2)
                        if torch.bfloat16 in (src_dtype, dst_dtype)
                        else (1e-3, 1e-3)
                    )
                    torch.testing.assert_close(
                        restored.cpu(), expected, atol=atol, rtol=rtol
                    )

    def test_unservable_view_in_compiled_fallback_uses_host_copy(self):
        """Inside a compiled fallback the unservable view is copied through the
        host and warns, instead of compiling a rebuild (no nested torch.compile)."""
        from torch_spyre.ops.eager import (
            _materialize_unservable_view,
            _run_compiled_fallback,
        )
        from torch_spyre.ops.fallbacks import FallbackWarning

        base_cpu = torch.arange(8 * 65, dtype=torch.float16).reshape(8, 65)
        base = base_cpu.to("spyre")
        view = base.reshape(-1)  # [8, 65] flattened splits a stick: unservable
        expected = base_cpu.reshape(-1)

        with self.assertWarnsRegex(FallbackWarning, "unaligned view"):
            copied = _run_compiled_fallback(_materialize_unservable_view, view)

        self.assertEqual(copied.device.type, "spyre")
        torch.testing.assert_close(copied.cpu(), expected)

    def test_unsupported_d2d_dtype_conversion_falls_back(self):
        """Unsupported native D2D pairs retain the CPU fallback behavior."""
        from torch_spyre._C import ElementArrangement, get_spyre_tensor_layout
        from torch_spyre.ops.fallbacks import FallbackWarning

        # int8 has a device format but no conversion op.
        source_cpu = (torch.arange(128) % 100).to(torch.int8).reshape(2, 64)
        source = source_cpu.to("spyre")

        with self.assertWarnsRegex(
            FallbackWarning,
            r"conversion from torch\.int8 to torch\.float16 is falling back to cpu",
        ):
            actual = source.to(torch.float16)

        self.assertEqual(actual.dtype, torch.float16)
        self.assertEqual(
            get_spyre_tensor_layout(actual).element_arrangement,
            ElementArrangement.STANDARD,
        )
        torch.testing.assert_close(actual.cpu(), source_cpu.to(torch.float16))

    def test_d2d_conversion_to_unsupported_dtype_raises(self):
        """Casting a device tensor to float64 raises instead of crashing.

        The unsupported dtype used to reach SpyreTensorLayout::init, which
        divided by its zero elems_per_stick and killed the process (SIGFPE).
        """
        source = torch.arange(64, dtype=torch.float32).to("spyre")

        with self.assertRaisesRegex(RuntimeError, "does not support dtype Double"):
            source.to(torch.float64)
        with self.assertRaisesRegex(RuntimeError, "does not support dtype Double"):
            torch.compile(lambda t: t.to(torch.float64))(source)

    @parametrize(
        "sizes",
        [
            [4, 8, 16, 60],
            [8, 10, 30, 64],
            [9, 15, 35, 100],
        ],
    )
    def test_h2d_copy_to_sliced_destination(self, sizes):
        """H2D to a slice (e.g. t[:2]) must write to the slice's logical
        value."""
        x = torch.rand(
            sizes,
            dtype=torch.float16,
            device="spyre",
        )

        slice_sizes = [2, sizes[1], sizes[2], sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[:2] = y
        self.assertEqual(x.cpu()[:2], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [1, sizes[1], sizes[2], sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[2:3] = y
        self.assertEqual(x.cpu()[2:3], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [sizes[1], sizes[2], sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3] = y
        self.assertEqual(x.cpu()[3], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [2, sizes[2], sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, :2] = y
        self.assertEqual(x.cpu()[3, :2], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [1, sizes[2], sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, 2:3] = y
        self.assertEqual(x.cpu()[3, 2:3], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [sizes[2], sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, 3] = y
        self.assertEqual(x.cpu()[3, 3], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [2, sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, 3, :2] = y
        self.assertEqual(x.cpu()[3, 3, :2], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [1, sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, 3, 2:3] = y
        self.assertEqual(x.cpu()[3, 3, 2:3], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [sizes[3]]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, 3, 3] = y
        self.assertEqual(x.cpu()[3, 3, 3], y, atol=1e-3, rtol=1e-3)

    @parametrize(
        "base_sizes, index",
        [
            # Issue 6326: q of a fused [N, 8192 + 1024 + 1024] qkv tensor.
            subtest(([8, 10240], (slice(None), slice(0, 8192))), name="qkv_q"),
            subtest(([8, 10240], (slice(None), slice(8192, 9216))), name="qkv_k"),
            subtest(([8, 10240], (slice(None), slice(1024, 9216))), name="offset"),
            subtest(([8, 160], (slice(None), slice(0, 100))), name="substick"),
            subtest(([2, 35, 128], (slice(None), slice(0, 3))), name="middle_dim"),
            subtest(([4, 3, 200], (Ellipsis, slice(0, 128))), name="rank3"),
        ],
    )
    def test_h2d_strided_slice_non_multiple_row(self, base_sizes, index):
        """H2D of a host slice whose row stride is not a whole multiple of
        the slice width must read each row at its own host offset."""
        numel = math.prod(base_sizes)
        # Integers below 251 differ between rows and are exact in fp16.
        base = (torch.arange(numel) % 251).to(torch.float16).reshape(base_sizes)
        view = base[index]
        self.assertFalse(view.is_contiguous())

        torch.testing.assert_close(view.to("spyre").cpu(), view, rtol=0, atol=0)

    @parametrize(
        "dst_sizes, dst_index, src_fn",
        [
            # Host rows with gaps (stride 10240) into device rows 2..5.
            subtest(
                ([8, 8192], (slice(2, 6),), lambda b: b(8, 10240)[:4, 0:8192]),
                name="gapped_rows",
            ),
            subtest(
                (
                    [8, 8192],
                    (slice(None), slice(0, 4096)),
                    lambda b: b(8, 10240)[:, :4096],
                ),
                name="gapped_cols",
            ),
            # Packed sources into column slices: correct before this fix too.
            # Column slices start and end on a stick boundary (multiples of 64).
            subtest(
                ([8, 8192], (slice(None), slice(128, 4224)), lambda b: b(8, 4096)),
                name="packed_cols",
            ),
            subtest(
                ([4, 64, 8192], (Ellipsis, slice(128, 8064)), lambda b: b(4, 64, 7936)),
                name="packed_cols_rank3",
            ),
            # Rank-3 host rows with gaps (stride 10240) into a column slice.
            subtest(
                (
                    [4, 64, 8192],
                    (Ellipsis, slice(128, 4224)),
                    lambda b: b(4, 64, 10240)[..., :4096],
                ),
                name="gapped_cols_rank3",
            ),
            # Size-1 host dim whose stride differs from the row stride.
            subtest(
                (
                    [2, 1, 8192],
                    (Ellipsis, slice(1408, 5824)),
                    lambda b: b(2, 3, 4480)[:, 1:2, 0:4416],
                ),
                name="size1_dim",
            ),
        ],
    )
    def test_h2d_strided_slice_into_device_slice(self, dst_sizes, dst_index, src_fn):
        """H2D into a device slice must read each host row at its own offset."""

        def make(*sizes):
            # Integers below 251 differ between rows and are exact in fp16.
            n = math.prod(sizes)
            return (torch.arange(n) % 251).to(torch.float16).reshape(sizes)

        src = src_fn(make)
        dst = torch.zeros(dst_sizes, dtype=torch.float16, device="spyre")
        dst[dst_index] = src

        expected = torch.zeros(dst_sizes, dtype=torch.float16)
        expected[dst_index] = src
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)

    @parametrize(
        "dst_sizes, dst_index, src_fn",
        [
            # Issue 6543 case 1: the innermost (expanded) dim spans both the
            # sticks and the elems device dims, so the broadcast recognition
            # could not match it by extent; before the fix only column 0 of
            # each row was written.
            subtest(
                ([8, 4096], (Ellipsis,), lambda b: b(8, 1).expand(8, 4096)),
                name="issue1_innermost_whole",
            ),
            # Issue 6543 case 2: the outer dim is expanded and the
            # destination is a slice of a larger allocation, so the
            # expanded extent (4) no longer matches the device rows dim
            # (8); before the fix only the slice's first row was written.
            subtest(
                ([8, 8192], (slice(2, 6),), lambda b: b(1, 8192).expand(4, 8192)),
                name="issue2_outer_into_slice",
            ),
            # Control for case 2: the same source into a whole destination.
            # This passed before the fix too (the expanded extent matched
            # the device rows dim exactly) and must keep passing through
            # the materialized dense copy.
            subtest(
                ([4, 8192], (Ellipsis,), lambda b: b(1, 8192).expand(4, 8192)),
                name="control_outer_whole",
            ),
            # The innermost dim expanded into a device slice: before the
            # fix this raised "Invalid device sizes and stride map for host
            # sizes and strides" (the shape the targeted DCI patch in the
            # issue 6543 diagnosis could not handle).
            subtest(
                ([8, 8192], (slice(2, 6),), lambda b: b(4, 1).expand(4, 8192)),
                name="innermost_into_slice",
            ),
            # Rank 3 with the middle dim expanded.
            subtest(
                (
                    [2, 4, 256],
                    (Ellipsis,),
                    lambda b: b(2, 1, 256).expand(2, 4, 256),
                ),
                name="rank3_middle_expanded",
            ),
        ],
    )
    def test_h2d_expanded_source_copy(self, dst_sizes, dst_index, src_fn):
        """H2D of a host source with an expanded (stride-0) dim (issue 6543).

        spyre_copy_from materializes such a source into a dense host tensor
        before the DMA, so every case below must copy the full expanded
        values, whether the destination is a whole tensor or a slice."""

        def make(*sizes):
            # Integers below 251 differ between rows and are exact in fp16.
            n = math.prod(sizes)
            return (torch.arange(n) % 251).to(torch.float16).reshape(sizes)

        src = src_fn(make)
        self.assertFalse(src.is_contiguous())
        dst = torch.zeros(dst_sizes, dtype=torch.float16, device="spyre")
        dst[dst_index] = src

        expected = torch.zeros(dst_sizes, dtype=torch.float16)
        expected[dst_index] = src
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)

    def test_h2d_expanded_source_into_odd_stick_dl16_destination(self):
        # Issue 6543: a DL16_TO_FP32 destination whose valid width is an odd
        # number of FP32 sticks (68 elements = 3 sticks, the last stick pair
        # straddling data and padding). Before the fix the pair boundary's
        # pre-expand descriptor assumed dense host rows and read the
        # stride-0 source past its storage; the materialized dense copy
        # removes the stride-0 staging path entirely.
        from torch_spyre._C import ElementArrangement, get_spyre_tensor_layout

        base = (torch.arange(4 * 68) % 251).to(torch.float16).reshape(4, 68)
        dst = base.to("spyre").to(torch.float32)
        self.assertEqual(
            get_spyre_tensor_layout(dst).element_arrangement,
            ElementArrangement.DL16_TO_FP32,
        )
        row = (torch.arange(68) % 251).to(torch.float32).unsqueeze(0)
        src = row.expand(4, 68)  # broadcast (zero) stride

        dst.copy_(src)
        torch.testing.assert_close(dst.cpu(), src, rtol=0, atol=0)

    @staticmethod
    def _flattened_source(shape, dtype):
        # Whole numbers below 1024 are exact in fp16 and on the device, so a
        # wrong value shows where it came from.
        return (torch.arange(math.prod(shape)) % 1024).reshape(shape).to(dtype)

    _FLATTENED_SLICES = [
        subtest(((64, 64), torch.float16, 0, 128), name="64x64_fp16_0_128"),
        subtest(((64, 64), torch.float16, 64, 192), name="64x64_fp16_64_192"),
        subtest(((64, 64), torch.float16, 0, 256), name="64x64_fp16_0_256"),
        subtest(((32, 128), torch.float16, 0, 256), name="32x128_fp16_0_256"),
        subtest(((32, 128), torch.float16, 128, 512), name="32x128_fp16_128_512"),
        subtest(((32, 64), torch.float32, 0, 128), name="32x64_fp32_0_128"),
        subtest(((32, 64), torch.float32, 64, 320), name="32x64_fp32_64_320"),
        subtest(((8, 192), torch.float16, 0, 384), name="8x192_fp16_0_384"),
        subtest(((8, 192), torch.float16, 192, 768), name="8x192_fp16_192_768"),
        subtest(((48, 64), torch.float16, 64, 320), name="48x64_fp16_64_320"),
        subtest(((4, 8, 64), torch.float16, 64, 448), name="4x8x64_fp16_64_448"),
    ]

    @parametrize("case", _FLATTENED_SLICES)
    def test_copy_of_flattened_slice_to_cpu(self, case):
        # A slice of a flattened tensor longer than one row spans several rows
        # of the allocation. The copy used to keep only one row's worth and
        # leave the rest of the host buffer unwritten (#6900).
        shape, dtype, start, stop = case
        expected = self._flattened_source(shape, dtype)
        d = expected.to("spyre")
        self.assertTrue(
            torch.equal(d.view(-1)[start:stop].cpu(), expected.view(-1)[start:stop])
        )

    @parametrize("case", _FLATTENED_SLICES)
    def test_copy_into_flattened_slice(self, case):
        shape, dtype, start, stop = case
        base = self._flattened_source(shape, dtype)
        d = base.to("spyre")
        new = (base.view(-1)[start:stop] + 1).to(dtype)
        d.view(-1)[start:stop].copy_(new)
        expected = base.clone()
        expected.view(-1)[start:stop] = new
        self.assertTrue(torch.equal(d.cpu(), expected))  # the rest is unchanged

    def test_copy_of_flattened_rows_to_cpu(self):
        expected = self._flattened_source((64, 64), torch.float16)
        d = expected.to("spyre")
        self.assertTrue(
            torch.equal(d[0:2].reshape(-1).cpu(), expected[0:2].reshape(-1))
        )
        self.assertTrue(torch.equal(d.view(-1).cpu(), expected.view(-1)))

    def test_flattened_slice_not_at_a_row_boundary(self):
        # [32:160] spans three rows of a [64, 64] tensor but starts mid-row:
        # the copy to the CPU is right; a copy into it cannot be written row by
        # row, so it raises instead of writing wrong values.
        base = self._flattened_source((64, 64), torch.float16)
        d = base.to("spyre")
        self.assertTrue(torch.equal(d.view(-1)[32:160].cpu(), base.view(-1)[32:160]))
        with self.assertRaisesRegex(RuntimeError, "does not start at a row boundary"):
            d.view(-1)[32:160].copy_(torch.zeros(128, dtype=torch.float16))
        self.assertTrue(torch.equal(d.cpu(), base))

    @parametrize(
        "span",
        [
            subtest((0, 100), name="0_100"),
            subtest((64, 164), name="64_164"),
            subtest((0, 200), name="0_200"),
        ],
    )
    def test_flattened_slice_not_whole_rows_rejected(self, span):
        # A slice that starts at a row boundary but does not cover whole rows
        # (100 elements over rows of 64) cannot be split into rows. It used to
        # drop the partial row silently (36 of 100 wrong for [0:100]). A copy
        # into it raises and leaves the tensor unchanged; its copy to the CPU
        # is right.
        start, stop = span
        base = self._flattened_source((64, 64), torch.float16)
        d = base.to("spyre")
        self.assertTrue(
            torch.equal(d.view(-1)[start:stop].cpu(), base.view(-1)[start:stop])
        )
        with self.assertRaisesRegex(RuntimeError, "spans several rows"):
            d.view(-1)[start:stop].copy_(torch.zeros(stop - start, dtype=torch.float16))
        self.assertTrue(torch.equal(d.cpu(), base))

    @parametrize(
        "shape,offset",
        [
            ((128, 64), 0),
            ((64, 64), 1),
            ((5, 5), 1),
            ((5, 5), 0),
            ((64, 64), 0),
            ((4, 128), 0),
            ((4, 128), 1),
        ],
    )
    def test_copy_of_diagonal_to_cpu(self, shape, offset):
        # A diagonal's stride (a row plus one) is not one of the layout's, so
        # a direct copy cannot describe it; its copy to the CPU converts the
        # diagonal's elements alone (#7463). The ones that cross rows at an
        # offset reached the direct path before, returned wrong values
        # silently, and then raised.
        x = (torch.randint(-8, 8, shape) / 4).to(torch.float16)
        self.assertTrue(
            torch.equal(x.to("spyre").diagonal(offset).cpu(), x.diagonal(offset))
        )

    @parametrize(
        "view",
        [
            subtest(lambda t: t[::40], name="rows_step_40"),
            subtest(lambda t: t[:, ::40], name="cols_step_40"),
            subtest(lambda t: t.view(-1)[::3][:42], name="flat_step_3"),
        ],
    )
    def test_copy_into_view_not_splittable_into_rows_rejected(self, view):
        # A dim whose stride is more than half the allocation row it falls in
        # has fit == 1, so the split loop cannot split it into rows. A copy
        # into it used to spin in that loop until std::bad_alloc (#6981); now
        # it raises and leaves the tensor unchanged. These views' copies to
        # the CPU stay correct.
        # TODO(#7051): rows_step_40 covers whole rows; make it a positive test
        # once copies into whole-row views are supported.
        base = self._flattened_source((64, 64), torch.float16)
        d = base.to("spyre")
        self.assertTrue(torch.equal(view(d).cpu(), view(base)))
        new = (view(base) + 1).to(torch.float16)
        with self.assertRaisesRegex(RuntimeError, "cannot be split into rows"):
            view(d).copy_(new)
        self.assertTrue(torch.equal(d.cpu(), base))

    @parametrize(
        "shape",
        [
            subtest((64, 96), name="64x96"),
            subtest((64, 100), name="64x100"),
            subtest((64, 128), name="64x128"),
            subtest((64, 256), name="64x256"),
            subtest((32, 192), name="32x192"),
        ],
    )
    def test_copy_of_tile_stride_view_to_cpu(self, shape):
        # d[:, ::64] steps by the stick stride. Over [64, 96] it cannot be
        # split into rows and raised (#7063); over [64, 128] it was copied
        # directly and returned columns 0 and 1 (#7355). Both are now right.
        base = self._flattened_source(shape, torch.float16)
        d = base.to("spyre")
        self.assertTrue(torch.equal(d[:, ::64].cpu(), base[:, ::64]))

    @parametrize(
        "shape,view",
        [
            subtest(((64, 64), lambda t: t[::2]), name="64x64_rows_step_2"),
            subtest(((64, 64), lambda t: t[::16]), name="64x64_rows_step_16"),
            subtest(((64, 64), lambda t: t[::32]), name="64x64_rows_step_32"),
            subtest(((64, 64), lambda t: t[:, ::2]), name="64x64_cols_step_2"),
            subtest(((64, 128), lambda t: t[:, ::64]), name="64x128_cols_step_64"),
            subtest(((8, 64, 64), lambda t: t[::2]), name="8x64x64_step_2"),
            subtest(((8, 64, 64), lambda t: t[:, ::2]), name="8x64x64_rows_step_2"),
        ],
    )
    def test_copy_into_stepped_view_rejected(self, shape, view):
        # A direct copy moves one run of each dim of the allocation, so a copy
        # into a stepped view wrote the first rows instead (d[::32] wrote rows
        # 0 and 1, #7355). Now it raises and leaves the tensor unchanged; its
        # copy to the CPU is right.
        # TODO(#7051): copy into whole-row views exactly.
        base = self._flattened_source(shape, torch.float16)
        d = base.to("spyre")
        self.assertTrue(torch.equal(view(d).cpu(), view(base)))
        new = torch.full_like(view(base), -1.0)
        with self.assertRaisesRegex(RuntimeError, "skips elements of the allocation"):
            view(d).copy_(new)
        self.assertTrue(torch.equal(d.cpu(), base))

    @parametrize(
        "shape,view",
        [
            subtest(
                ((64, 128), lambda t: t.view(64, 2, 64)[:, :, :32]), name="half_sticks"
            ),
            subtest(((64, 128), lambda t: t.view(-1)[96:224]), name="flat_crosses_row"),
            subtest(((64, 128), lambda t: t.view(-1)[::64]), name="flat_step_64"),
            subtest(((64, 192), lambda t: t[:, 64::64]), name="cols_from_64_step_64"),
        ],
    )
    def test_copy_of_reshaped_view_to_cpu(self, shape, view):
        # Views that are not one run of each dim of the allocation. A direct
        # copy returned a block from the view's start instead (#7355); they are
        # now right.
        base = self._flattened_source(shape, torch.float16)
        d = base.to("spyre")
        self.assertTrue(torch.equal(view(d).cpu(), view(base)))

    _GATHERED_VIEWS = [
        subtest(((64, 128), lambda t: t.diagonal()), name="diagonal"),
        subtest(((100, 100), lambda t: t.diagonal(5)), name="diagonal_offset"),
        subtest(((64, 128), lambda t: t[:, ::2]), name="cols_step_2"),
        subtest(((64, 192), lambda t: t[:, 1::3]), name="cols_from_1_step_3"),
        subtest(((64, 128), lambda t: t[::2]), name="rows_step_2"),
        subtest(((64, 128), lambda t: t[3::3, 5::7]), name="box_steps"),
        subtest(((256, 192), lambda t: t.reshape(-1)[::7]), name="flat_step_7"),
        subtest(((64, 128), lambda t: t.t()[:, ::2]), name="transposed_step"),
        subtest(((64, 128), lambda t: t[:, 5:6].expand(64, 7)), name="expanded"),
        subtest(
            ((3, 64, 128), lambda t: t.diagonal(dim1=1, dim2=2)), name="3d_diagonal"
        ),
        subtest(((3, 64, 128), lambda t: t[:, ::2, 1::3]), name="3d_steps"),
    ]

    @parametrize("shape,view", _GATHERED_VIEWS)
    def test_copy_to_cpu_of_view_a_direct_copy_cannot_describe(self, shape, view):
        # A step, a diagonal or a slice of a reshaped dim is not one run of each
        # dim of the allocation. Its copy to the CPU used to stage the whole
        # allocation and take the view on the CPU, costing a copy of the whole
        # tensor; it now DMAs the sticks from the view's first element to its
        # last and converts only the view's elements (#7463). Into a fresh
        # tensor, into a slice of a larger one (whose other elements must stay
        # as they were), and into a transposed one.
        base = self._flattened_source(shape, torch.float16)
        d = base.to("spyre")
        expected = view(base)
        self.assertTrue(torch.equal(view(d).cpu(), expected))
        n = expected.numel()
        big = torch.full((3 * n,), -7.0, dtype=torch.float16)
        big[n : 2 * n].view(expected.shape).copy_(view(d))
        self.assertTrue(torch.equal(big[n : 2 * n].view(expected.shape), expected))
        self.assertTrue(bool((big[:n] == -7).all() and (big[2 * n :] == -7).all()))
        if expected.dim() == 2:
            transposed = torch.empty(expected.shape[::-1], dtype=torch.float16).t()
            transposed.copy_(view(d))
            self.assertTrue(torch.equal(transposed, expected))

    @parametrize(
        "dtype,host_dtype",
        [
            subtest((torch.bool, torch.bool), name="bool"),
            subtest((torch.int64, torch.int64), name="int64"),
            subtest((torch.int32, torch.int32), name="int32"),
            subtest((torch.bfloat16, torch.bfloat16), name="bfloat16"),
            subtest((torch.float32, torch.float32), name="float32"),
            subtest((torch.float16, torch.float32), name="float16_to_float32"),
        ],
    )
    def test_copy_to_cpu_of_diagonal_dtypes(self, dtype, host_dtype):
        # The view's elements are converted from the device format into the
        # host tensor's dtype, as a direct copy converts them.
        source = self._flattened_source((64, 128), torch.float16)
        base = (
            (source.to(torch.int64) % 3 == 0)
            if dtype == torch.bool
            else source.to(dtype)
        )
        d = base.to("spyre")
        for view in (lambda t: t.diagonal(), lambda t: t[1::2, ::3]):
            out = torch.empty(view(base).shape, dtype=host_dtype)
            out.copy_(view(d))
            self.assertTrue(torch.equal(out, view(base).to(host_dtype)))

    def test_copy_to_cpu_of_view_over_the_piece_limit(self):
        # A copy that would take more than 1024 pieces stages the allocation
        # instead, and is right. Steps of 1023 in a [2048, 2048] tensor fall at
        # a new position in the stick nearly every time.
        base = self._flattened_source((2048, 2048), torch.float16)
        d = base.to("spyre")
        view = lambda t: t.reshape(-1)[::1023]  # noqa: E731
        self.assertTrue(torch.equal(view(d).cpu(), view(base)))

    @parametrize(
        "view",
        [
            subtest(lambda t: t.view(64, 2, 64)[:32], name="rows"),
            subtest(lambda t: t.view(64, 2, 64)[:32].permute(0, 2, 1), name="permuted"),
            subtest(lambda t: t[16:48, 64:], name="box"),
        ],
    )
    def test_copy_of_dense_view(self, view):
        # Views that are one run of each dim of the allocation, in any order,
        # are copied directly in both directions when the host tensor has the
        # view's strides (as .cpu() gives it).
        base = self._flattened_source((64, 128), torch.float16)
        d = base.to("spyre")
        self.assertTrue(torch.equal(view(d).cpu(), view(base)))
        new = torch.empty_strided(view(d).shape, view(d).stride(), dtype=torch.float16)
        new.copy_(-1 - self._flattened_source(new.shape, torch.float16))
        view(d).copy_(new)
        expected = base.clone()
        view(expected).copy_(new)
        self.assertTrue(torch.equal(d.cpu(), expected))

    @parametrize(
        "view",
        [
            subtest(lambda t: t[1], name="row_1"),
            subtest(lambda t: t[1:3], name="rows_1_3"),
            subtest(lambda t: t[5:9], name="rows_5_9"),
            subtest(lambda t: t[0:4, :64], name="box"),
        ],
    )
    def test_copy_of_view_of_padded_allocation(self, view):
        # Rows of an allocation with a gap after each row (stride 128 for 100
        # columns) are one run of each dim: the view's start in each dim comes
        # from the strides, not from the sizes. Copied directly both ways.
        base = self._flattened_source((64, 100), torch.float16)
        d = torch.empty_strided(
            (64, 100), (128, 1), dtype=torch.float16, device="spyre"
        )
        d.copy_(base)
        self.assertTrue(torch.equal(view(d).cpu(), view(base)))
        new = -1 - self._flattened_source(view(base).shape, torch.float16)
        view(d).copy_(new)
        expected = base.clone()
        view(expected).copy_(new)
        self.assertTrue(torch.equal(d.cpu(), expected))

    @parametrize(
        "strides,view",
        [
            subtest(((128, 1), lambda t: t[5:9, :64]), name="padded_box"),
            subtest(((128, 1), lambda t: t[1:2, :64]), name="padded_box_row_1"),
            subtest(((128, 1), lambda t: t[:, 60:70]), name="padded_cols_cross_stick"),
            subtest(((128, 1), lambda t: t[:, ::2]), name="padded_cols_step_2"),
            subtest(((128, 1), lambda t: t[:, ::64]), name="padded_cols_step_64"),
            subtest(((128, 1), lambda t: t[::2]), name="padded_rows_step_2"),
            subtest(((128, 1), lambda t: t[::32]), name="padded_rows_step_32"),
            subtest(((1, 64), lambda t: t[:, ::2]), name="col_major_cols_step_2"),
            subtest(((1, 64), lambda t: t[::2]), name="col_major_rows_step_2"),
        ],
    )
    def test_copy_of_view_of_non_dense_allocation_to_cpu(self, strides, view):
        # Views of an allocation that is not dense (a gap after each row, or
        # column-major) that take the staging path. It copied the allocation
        # into a contiguous buffer and read that with the allocation's strides,
        # so these returned wrong values or raised (#7378). The boxes also no
        # longer stage: the pre-check finds their start from the strides.
        base = self._flattened_source((64, 100), torch.float16)
        d = torch.empty_strided((64, 100), strides, dtype=torch.float16, device="spyre")
        d.copy_(base)
        self.assertTrue(torch.equal(view(d).cpu(), view(base)))

    def test_copy_of_permuted_view_with_contiguous_host(self):
        # A permuted view whose host tensor is contiguous: within a dim of the
        # allocation the host strides do not follow the device's, and a direct
        # copy placed the elements wrongly in both directions (#7355). The copy
        # to the CPU is now right; a copy into the view raises and leaves the
        # tensor unchanged.
        base = self._flattened_source((64, 128), torch.float16)
        d = base.to("spyre")
        view = lambda t: t.view(64, 2, 64)[:32].permute(0, 2, 1)  # noqa: E731
        out = torch.empty(view(base).shape, dtype=torch.float16)
        out.copy_(view(d))
        self.assertTrue(torch.equal(out, view(base)))
        new = -1 - self._flattened_source(view(base).shape, torch.float16)
        with self.assertRaisesRegex(
            RuntimeError, "do not follow the view's device strides"
        ):
            view(d).copy_(new)
        self.assertTrue(torch.equal(d.cpu(), base))

    def test_copy_into_flattened_slice_inside_a_stick(self):
        # [32:96] is 64 elements from the middle of row 0 into row 1. A direct
        # copy moves one run of a row, so a copy into it wrote 96 wrong values
        # (#7355); now it raises and leaves the tensor unchanged. Its copy to
        # the CPU is right.
        base = self._flattened_source((64, 64), torch.float16)
        d = base.to("spyre")
        self.assertTrue(torch.equal(d.view(-1)[32:96].cpu(), base.view(-1)[32:96]))
        new = (base.view(-1)[32:96] + 1).to(torch.float16)
        with self.assertRaisesRegex(RuntimeError, "crosses the end of a row"):
            d.view(-1)[32:96].copy_(new)
        self.assertTrue(torch.equal(d.cpu(), base))

    @parametrize(
        "sizes",
        [
            [4, 8, 16, 60],
            [8, 10, 30, 64],
            [9, 15, 35, 100],
        ],
    )
    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="#6943: an H2D write into a sub-stick slice lands at the start of the "
        "stick and zeroes the rest of it",
    )
    def test_h2d_copy_to_substick_sliced_destination(self, sizes):
        """H2D sub-stick tensor slice"""
        x = torch.rand(
            sizes,
            dtype=torch.float16,
            device="spyre",
        )

        slice_sizes = [2]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, 3, 3, :2] = y
        self.assertEqual(x.cpu()[3, 3, 3, :2], y, atol=1e-3, rtol=1e-3)

        slice_sizes = [1]
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, 3, 3, 2:3] = y
        self.assertEqual(x.cpu()[3, 3, 3, 2:3], y, atol=1e-3, rtol=1e-3)

        slice_sizes = []
        y = torch.rand(
            slice_sizes,
            dtype=torch.float16,
            device="cpu",
        )
        x[3, 3, 3, 3] = y
        self.assertEqual(x.cpu()[3, 3, 3, 3], y, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    run_tests()
