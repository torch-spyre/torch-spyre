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

"""One declared dimension that is not the outermost one (#2434).

``[B, L, H].to("spyre", dynamic={1: ...})`` reserves the buffer at L's maximum.
The stride of B is ``L * H``, so it changes with every ``resize_``, while the
device layout keeps the strides of the maximum. Whoever reads the tensor at its
current size has to convert between the two. If that is missed, rows of another
batch come back with no error, so the tests use fresh random data at every size.

Covers host copies, eager ops (each compiles for the current size), and the
forms that are refused. The compiled loops are in
``tests/inductor/test_symbolic_middle_dim_e2e.py``.
"""

from unittest import mock

import torch
from torch.testing._internal.common_utils import run_tests, TestCase

import torch_spyre  # noqa: F401  registers the "spyre" device
import torch_spyre._inductor.config as spyre_config
from torch_spyre._C import (
    get_layout_in_current_strides,
    get_reserved_dims,
    get_spyre_tensor_layout,
    SpyreTensorLayout,
)

DEVICE = torch.device("spyre")

B, H = 4, 128
L_MIN, L_MAX, STEP = 64, 256, 64
SPEC = {"min": L_MIN, "max": L_MAX, "granularity": STEP}
# Shrink, down to the minimum, grow past every earlier size, shrink again.
SIZES = [128, 64, 256, 192, 128]
BELOW_MAX = [192, 128, 64]


def host(*shape):
    """Random multiples of 1/128 in [-4, 4), which a copy must return exactly.

    The device's fp16 (SEN169) has one fraction bit less than the host's, so about
    half of the ``torch.randn`` values come back rounded. These have at most 9
    significant bits, so the copy tests can compare with no tolerance.
    """
    return (torch.randint(-512, 512, shape) / 128).to(torch.float16)


def declared(length, batch=B):
    """A ``[batch, length, H]`` tensor with dim 1 declared, and its host copy.

    Built at the maximum and resized, so that the reserved rows hold other data
    and a read outside the current size shows up as a wrong value.
    """
    y = host(batch, L_MAX, H).to(DEVICE, dynamic={1: SPEC})
    x = host(batch, length, H)
    y.resize_(x.shape)
    y.copy_(x)
    return x, y


class TestHostCopies(TestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0)

    def _round_trips(self, shape, dim, spec, sizes):
        """Fresh data in and back out at every size, in one pinned buffer."""

        def shape_at(length):
            return (*shape[:dim], length, *shape[dim + 1 :])

        x = host(*shape_at(spec["max"]))
        y = x.to(DEVICE, dynamic={dim: spec})
        layout = get_spyre_tensor_layout(y)
        ptr = y.untyped_storage().data_ptr()
        self.assertEqual(y.cpu(), x, rtol=0, atol=0)
        for length in sizes:
            with self.subTest(length=length):
                x = host(*shape_at(length))
                y.resize_(x.shape)
                y.copy_(x)
                self.assertEqual(y.cpu(), x, rtol=0, atol=0)
                self.assertEqual(y.stride(), x.stride())
                # What a compiled graph's guards compare must not move.
                self.assertEqual(get_spyre_tensor_layout(y), layout)
                self.assertEqual(y.untyped_storage().data_ptr(), ptr)
                self.assertIsNotNone(get_reserved_dims(y))

    def test_middle_dim_of_3d(self):
        self._round_trips((B, L_MAX, H), 1, SPEC, SIZES)

    def test_kv_cache_shape(self):
        """[batch, heads, L, head_dim] with the sequence length declared."""
        self._round_trips((2, 4, L_MAX, H), 2, SPEC, SIZES)

    def test_declared_dim_with_dims_on_both_sides(self):
        spec = {"min": 8, "max": 32, "granularity": 8}
        self._round_trips((3, 32, 5, 64), 1, spec, [16, 8, 32, 24])

    def test_last_dim_not_a_whole_stick(self):
        self._round_trips((B, L_MAX, 100), 1, SPEC, SIZES)

    def test_batch_of_one(self):
        """No dim outside L steps, so the stored strides are already right."""
        self._round_trips((1, L_MAX, H), 1, SPEC, SIZES)

    def test_odd_sizes(self):
        spec = {"min": 8, "max": 32, "granularity": 1}
        self._round_trips((B, 32, H), 1, spec, [9, 31, 8, 17])

    def test_size_one(self):
        """At L == 1 the strides of L and B are equal."""
        spec = {"min": 1, "max": 16, "granularity": 1}
        with mock.patch.object(spyre_config, "min_reserved_dim_size", 1):
            self._round_trips((B, 16, H), 1, spec, [1, 2, 16, 1])

    def test_declared_below_the_maximum(self):
        for length in SIZES:
            with self.subTest(length=length):
                x = host(B, length, H)
                y = x.to(DEVICE, dynamic={1: SPEC})
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y.cpu(), x, rtol=0, atol=0)

    def test_negative_dim(self):
        x = host(B, 128, H)
        y = x.to(DEVICE, dynamic={-2: SPEC})
        self.assertEqual(list(get_reserved_dims(y)), [1])
        self.assertEqual(y.cpu(), x, rtol=0, atol=0)

    def test_strided_host_source(self):
        """``big[:, :L]`` has the stride of the big tensor's L."""
        big = host(B, 512, H)
        y = big[:, :128].to(DEVICE, dynamic={1: SPEC})
        self.assertEqual(y.stride(), (128 * H, H, 1))
        self.assertEqual(y.cpu(), big[:, :128], rtol=0, atol=0)
        y.resize_((B, 192, H))
        y.copy_(big[:, 64:256])
        self.assertEqual(y.cpu(), big[:, 64:256], rtol=0, atol=0)

    def test_detached_tensor_copies(self):
        x, y = declared(128)
        self.assertEqual(y.detach().cpu(), x, rtol=0, atol=0)

    def test_copies_of_a_view_to_the_host(self):
        """Staged through the whole tensor, then viewed on the host."""
        x, y = declared(128)
        views = {
            "one batch": lambda t: t[1],
            "some rows": lambda t: t[:, 64:],
            "some batches": lambda t: t[:2],
            "transposed": lambda t: t.transpose(0, 1),
            "one element": lambda t: t[1, 5, 7],
        }
        for name, view in views.items():
            with self.subTest(name):
                self.assertEqual(view(y).cpu(), view(x), rtol=0, atol=0)
        self.assertEqual(y[1, 5, 7].item(), x[1, 5, 7].item())

    def test_resize_keeps_rows_in_place(self):
        """A row keeps its (b, l) position across resize_, unlike flat order.

        The device address of a row does not depend on L, so a grow keeps the
        rows below the old size, as a KV cache needs.
        """
        x, y = declared(128)
        y.resize_((B, 192, H))
        self.assertEqual(y.cpu()[:, :128], x, rtol=0, atol=0)
        y.resize_((B, 64, H))
        self.assertEqual(y.cpu(), x[:, :64], rtol=0, atol=0)
        y.resize_((B, 128, H))
        self.assertEqual(y.cpu(), x, rtol=0, atol=0)


class TestLayoutInCurrentStrides(TestCase):
    def test_only_the_outer_stride_changes(self):
        _, y = declared(128)
        stored = get_spyre_tensor_layout(y)
        self.assertEqual(list(stored.device_size), [L_MAX, 2, B, 64])
        self.assertEqual(list(stored.stride_map), [H, 64, L_MAX * H, 1])
        current = get_layout_in_current_strides(y)
        self.assertEqual(list(current.device_size), [L_MAX, 2, B, 64])
        self.assertEqual(list(current.stride_map), [H, 64, 128 * H, 1])
        # The tensor keeps its own.
        self.assertEqual(get_spyre_tensor_layout(y), stored)

    def test_stored_layout_for_other_tensors(self):
        at_max = host(B, L_MAX, H).to(DEVICE, dynamic={1: SPEC})
        dim0 = host(128, B, H).to(DEVICE, dynamic={0: SPEC})
        plain = host(B, 128, H).to(DEVICE)
        for name, t in {"at max": at_max, "dim 0": dim0, "plain": plain}.items():
            with self.subTest(name):
                self.assertEqual(
                    get_layout_in_current_strides(t), get_spyre_tensor_layout(t)
                )


class TestEagerOps(TestCase):
    """Eager ops compile for the current size, also below the maximum."""

    def setUp(self):
        super().setUp()
        torch.manual_seed(0)

    def _check(self, op, atol=1e-2, rtol=1e-2):
        for length in BELOW_MAX:
            with self.subTest(length=length):
                x, y = declared(length)
                self.assertEqual(
                    op(y).cpu().float(), op(x.float()), atol=atol, rtol=rtol
                )

    def test_add(self):
        self._check(lambda t: t + 1)

    def test_clone(self):
        self._check(lambda t: t.clone(), atol=0, rtol=0)

    def test_gelu(self):
        self._check(torch.nn.functional.gelu)

    def test_sum_over_the_batch(self):
        self._check(lambda t: t.sum(dim=0), atol=2e-2, rtol=2e-2)

    def test_read_of_a_view(self):
        self._check(lambda t: t[1] + 1)

    def test_in_place_op_keeps_the_declaration(self):
        for length in BELOW_MAX:
            with self.subTest(length=length):
                x, y = declared(length)
                layout = get_spyre_tensor_layout(y)
                y.add_(1)
                self.assertEqual(y.cpu().float(), x.float() + 1, atol=1e-2, rtol=1e-2)
                self.assertEqual(get_spyre_tensor_layout(y), layout)
                self.assertIsNotNone(get_reserved_dims(y))

    def test_fill(self):
        _, y = declared(128)
        y.fill_(3.0)
        self.assertEqual(y.cpu(), torch.full((B, 128, H), 3.0, dtype=torch.float16))

    def test_device_to_device_copy(self):
        for length in BELOW_MAX:
            with self.subTest(length=length):
                x, y = declared(length)
                plain = torch.zeros(x.shape, dtype=x.dtype, device=DEVICE)
                plain.copy_(y)
                self.assertEqual(plain.cpu(), x, rtol=0, atol=0)
                _, other = declared(length)
                other.copy_(y)
                self.assertEqual(other.cpu(), x, rtol=0, atol=0)


class TestRefusals(TestCase):
    """Each is refused with a message, not run with wrong values.

    TODO(#2434): copies into a view and the explicit layout become positive tests
    when they are supported.
    """

    def test_innermost_dim(self):
        with self.assertRaisesRegex(RuntimeError, r"innermost \(stick\) dimension"):
            host(B, 128, 128).to(DEVICE, dynamic={2: SPEC})

    def test_1d_tensor(self):
        with self.assertRaisesRegex(RuntimeError, "a 1-D tensor has none"):
            host(128).to(DEVICE, dynamic={0: SPEC})

    def test_explicit_layout(self):
        layout = SpyreTensorLayout((B, L_MAX, H), torch.float16)
        with self.assertRaisesRegex(RuntimeError, "with an explicit layout only dim 0"):
            host(B, 128, H).to(DEVICE, dynamic={1: SPEC}, device_layout=layout)

    def test_copies_into_a_view(self):
        x, y = declared(128)
        views = {
            "one batch": lambda t: t[1],
            "some rows": lambda t: t[:, 64:],
            "some batches": lambda t: t[:2],
            "transposed": lambda t: t.transpose(0, 1),
        }
        for name, view in views.items():
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, "copying into a view"):
                    view(y).copy_(view(x).contiguous())
        # Nothing was written, and the tensor is still usable.
        self.assertEqual(y.cpu(), x, rtol=0, atol=0)

    def test_resize_of_another_dim(self):
        _, y = declared(128)
        with self.assertRaises(RuntimeError):
            y.resize_((B - 1, 128, H))
        with self.assertRaisesRegex(RuntimeError, "outside the reservation"):
            y.resize_((B, L_MAX + STEP, H))


if __name__ == "__main__":
    run_tests()
