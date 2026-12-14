# Copyright 2025-2026 The Torch-Spyre Authors.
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

"""Eager ops on a tensor declared with ``.to("spyre", dynamic=...)`` (#6030).

``.to(dynamic=)`` calls ``mark_dynamic`` on the tensor, and ``dynamic=False``
does not override a mark. An eager op runs through a ``dynamic=False`` compiled
frame (``compile_once`` in ``ops/eager.py`` and ``_OPWrapper`` in
``_inductor/decompositions.py``), which specialises on the size, so a marked
tensor used to make it raise ``ConstraintViolationError``, or reach the Spyre
lowering as a symbolic dim. Both sites now hand the kernel an unmarked
``detach()`` of every marked tensor. A user ``torch.compile`` over the same
tensor is untouched, and ``TestUserCompileStaysStrict`` checks that it is still
strict. The output of a compiled for_each_tile over a declared dim carries a
mark Dynamo sets itself, and is covered the same way (#6729).
"""

import torch
import torch.nn.functional as F
from torch.fx.experimental.symbolic_shapes import ConstraintViolationError
from torch.testing._internal.common_utils import run_tests, TestCase

import torch_spyre  # noqa: F401
from torch_spyre._inductor.constants import (
    FP8_E4M3FN_MAX,
    FP8_E4M3FN_MIN,
    QUANTSCALEPERTOKENFP8_CLIP_MIN,
)
from torch_spyre import _C
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre.ops.eager import (
    _DYNAMO_DYNAMIC_MARKS,
    _has_dynamo_marks,
    _materialize_unservable_view,
    _static_shape_call,
)

DEVICE = torch.device("spyre")
DECLARATION = {0: {"min": 8, "max": 128, "granularity": 8}}
COLS = 64
SIZES = [128, 64, 32, 128]  # the last repeats a size: a cache hit, not a new trace


def _declared(rows, dtype=torch.float16, cols=COLS, declaration=DECLARATION):
    cpu = torch.rand(rows, cols, dtype=dtype)
    return cpu, cpu.to(DEVICE, dynamic=declaration)


class TestCloneDeclaredDynamic(TestCase):
    def test_clone_matches_cpu(self) -> None:
        for rows in SIZES:
            with self.subTest(rows=rows):
                cpu, x = _declared(rows)
                torch.testing.assert_close(x.clone().cpu(), cpu)

    def test_clone_of_resized_tensor_matches_itself(self) -> None:
        # resize_ within the declared range keeps the same tensor object (and
        # marks) across sizes. Its contents are not defined by resize_, so
        # compare the clone with the tensor itself, read back on the host.
        _, x = _declared(128)
        for rows in SIZES:
            with self.subTest(rows=rows):
                x.resize_(rows, COLS)
                torch.testing.assert_close(x.clone().cpu(), x.cpu())

    def test_copy_into_static_destination(self) -> None:
        for rows in SIZES:
            with self.subTest(rows=rows):
                cpu, x = _declared(rows)
                dst = torch.zeros(rows, COLS, dtype=torch.float16).to(DEVICE)
                dst.copy_(x)
                torch.testing.assert_close(dst.cpu(), cpu)

    def test_copy_into_declared_destination(self) -> None:
        # The other direction, as reported on a [256, 32] int32 table: the
        # marked tensor is dst, not src. (min=8 is the reservation floor.)
        declaration = {0: {"min": 8, "max": 256, "granularity": 8}}
        for rows in [256, 128, 8]:
            with self.subTest(rows=rows):
                host = torch.randint(0, 1000, (rows, 32), dtype=torch.int32)
                dst = torch.zeros(rows, 32, dtype=torch.int32).to(
                    DEVICE, dynamic=declaration
                )
                self.assertIs(dst.copy_(host.to(DEVICE)), dst)
                self.assertIn(0, dst._dynamo_dynamic_indices)
                torch.testing.assert_close(dst.cpu(), host)

    def test_marks_survive_the_eager_op(self) -> None:
        # The strict promise is for the caller's own torch.compile code, so the
        # op must neither drop the marks from x nor leak them onto the result.
        _, x = _declared(128)
        y = x.clone()
        self.assertIn(0, x._dynamo_dynamic_indices)
        self.assertFalse(_has_dynamo_marks(y))


class TestOtherEagerOpsOnDeclaredTensor(TestCase):
    """Same cause, other entry points. Before the fix a plain, in-place or out=
    ``add`` failed with ``InductorError: Spyre backend does not support: add ...
    iteration space has size s33``, ``slice_scatter`` with a declared ``src``
    with ``ConstraintViolationError``, and ops that go through ``_OPWrapper``
    (a Spyre decomposition, here ``gelu``) with the same ``InductorError``.
    """

    def test_out_of_place_op_matches_cpu(self) -> None:
        for rows in SIZES:
            with self.subTest(rows=rows):
                cpu, x = _declared(rows)
                torch.testing.assert_close((x + 1).cpu(), cpu + 1, rtol=1e-3, atol=1e-3)
                self.assertIn(0, x._dynamo_dynamic_indices)

    def test_inplace_op_returns_the_callers_tensor(self) -> None:
        for rows in SIZES:
            with self.subTest(rows=rows):
                cpu, x = _declared(rows)
                self.assertIs(x.add_(1), x)
                self.assertIn(0, x._dynamo_dynamic_indices)
                torch.testing.assert_close(x.cpu(), cpu + 1, rtol=1e-3, atol=1e-3)

    def test_out_variant_returns_the_callers_tensor(self) -> None:
        for rows in SIZES:
            with self.subTest(rows=rows):
                a_cpu, a = _declared(rows)
                b_cpu, b = _declared(rows)
                _, out = _declared(rows)
                self.assertIs(torch.add(a, b, out=out), out)
                self.assertIn(0, out._dynamo_dynamic_indices)
                torch.testing.assert_close(
                    out.cpu(), a_cpu + b_cpu, rtol=1e-3, atol=1e-3
                )

    def test_slice_scatter_with_declared_src(self) -> None:
        for rows in SIZES:
            with self.subTest(rows=rows):
                cpu, x = _declared(rows)
                src_cpu, src = _declared(rows)
                result = x.slice_scatter(src, 0, 0, x.shape[0])
                torch.testing.assert_close(
                    result.cpu(), cpu.slice_scatter(src_cpu, 0, 0, rows)
                )

    def test_list_argument_op_matches_cpu(self) -> None:
        # cat takes a list of tensors, so the marked tensors sit inside a list.
        for rows in SIZES:
            with self.subTest(rows=rows):
                a_cpu, a = _declared(rows)
                b_cpu, b = _declared(rows)
                torch.testing.assert_close(
                    torch.cat([a, b]).cpu(), torch.cat([a_cpu, b_cpu])
                )
                self.assertIn(0, a._dynamo_dynamic_indices)

    def test_view_rebuild_when_the_base_is_declared(self) -> None:
        # _rebuild_view_on_device compiles a dynamic=False kernel over the
        # view's BASE. A [8, 65] flattened splits a stick, so the view cannot be
        # read through its base's layout and has to be rebuilt.
        declaration = {0: {"min": 8, "max": 64, "granularity": 8}}
        cpu = torch.arange(8 * 65, dtype=torch.float16).reshape(8, 65)
        base = cpu.to(DEVICE, dynamic=declaration)
        view = base.reshape(-1)
        self.assertIs(view._base, base)
        rebuilt = _materialize_unservable_view(view)
        torch.testing.assert_close(rebuilt.cpu(), cpu.reshape(-1))
        self.assertIn(0, base._dynamo_dynamic_indices)

    def test_requires_grad_on_declared_tensor(self) -> None:
        # x + 1 (compile_once): the autograd kernel above records the op, so the
        # result keeps its history. gelu (_OPWrapper): nothing sits above it, so
        # the unmarked twin would silently drop the history; it raises instead,
        # unless grad mode is off.
        _, x = _declared(64)
        x.requires_grad_(True)
        self.assertIsNotNone((x + 1).grad_fn)
        with self.assertRaisesRegex(RuntimeError, "requires grad"):
            F.gelu(x)
        with torch.no_grad():
            F.gelu(x)

    def test_decomposed_op_matches_cpu(self) -> None:
        # gelu has a Spyre decomposition, so eager gelu goes through _OPWrapper
        # and not through compile_once.
        for rows in SIZES:
            with self.subTest(rows=rows):
                cpu, x = _declared(rows)
                torch.testing.assert_close(
                    F.gelu(x).cpu(), F.gelu(cpu), rtol=1e-2, atol=1e-2
                )
                self.assertIn(0, x._dynamo_dynamic_indices)


class TestFp8OpsOnDeclaredTensor(TestCase):
    """The fp8 custom ops (#6490). Their ``compile_once`` did not pass
    ``dynamic=False``, so they compiled with plain ``torch.compile``, which
    keeps the marks: on a declared input, quantscalepertokenfp8 and
    dequantize_fp8_with_scale failed with ``InductorError: ... iteration space
    has size s33``, and both quantize ops with ``InductorError: ... symbolic
    stick dim d0 is not supported yet``.

    The rows are 128 wide, one full fp8 stick: a narrower fp8 row is
    stick-unaligned, which is not supported yet (#3999).
    """

    DECLARATION = {0: {"min": 16, "max": 64, "granularity": 16}}
    COLS = 128
    SIZES = [64, 32, 16, 64]

    def _declared(self, rows):
        cpu = torch.randn(rows, self.COLS, dtype=torch.float16)
        return cpu, cpu.to(DEVICE, dynamic=self.DECLARATION)

    def test_quantscalepertokenfp8_matches_cpu(self) -> None:
        for rows in self.SIZES:
            with self.subTest(rows=rows):
                cpu, x = self._declared(rows)
                scale = torch.ops.spyre.quantscalepertokenfp8(x)
                self.assertIn(0, x._dynamo_dynamic_indices)
                self.assertFalse(_has_dynamo_marks(scale))
                expected = (
                    cpu.float().abs().amax(dim=-1, keepdim=True) / FP8_E4M3FN_MAX
                ).clamp(min=QUANTSCALEPERTOKENFP8_CLIP_MIN)
                # Each per-token scale is amax / 448, about 0.005 to 0.01, so a
                # fixed atol would be loose; compare relatively. The device
                # rounds three times in DLFloat16, about 0.3% error in all.
                torch.testing.assert_close(
                    scale.cpu().float(), expected, atol=0, rtol=2**-8
                )

    def test_quantize_dequantize_roundtrip_matches_cpu(self) -> None:
        # Read back through dequantize on the device: an fp8 result has no
        # direct host check (test_fp8_operations.py does the same). The fp8
        # tensor that dequantize gets is marked by hand, as .to(dynamic=) would.
        scale_cpu = torch.ones(1, dtype=torch.float16)
        scale = scale_cpu.to(DEVICE)
        for rows in self.SIZES:
            with self.subTest(rows=rows):
                cpu, x = self._declared(rows)
                q = torch.ops.spyre.quantize_fp8_with_scale(x, scale)
                self.assertIn(0, x._dynamo_dynamic_indices)
                self.assertFalse(_has_dynamo_marks(q))
                torch._dynamo.mark_dynamic(q, 0, min=16, max=64)
                out = torch.ops.spyre.dequantize_fp8_with_scale(q, scale)
                self.assertIn(0, q._dynamo_dynamic_indices)
                expected = (cpu / scale_cpu).clamp(FP8_E4M3FN_MIN, FP8_E4M3FN_MAX).to(
                    torch.float8_e4m3fn
                ).to(torch.float16) * scale_cpu
                # The device rounds to DLFloat16 before FP8, so a value next to
                # a midpoint can land one E4M3 step (12.5%) away, and FP8
                # subnormals (below 2**-6) differ (test_qfp8ch_basic_conversion).
                torch.testing.assert_close(out.cpu(), expected, atol=2**-6, rtol=0.125)

    def test_quantize_weight_returns_fp8(self) -> None:
        # The qfp8wt layout cannot be read back for a value check, see
        # test_quantize_weight_fp8_with_scale_eager_mode_dtype_only.
        scale = torch.ones(1, dtype=torch.float16).to(DEVICE)
        for rows in self.SIZES:
            with self.subTest(rows=rows):
                _, w = self._declared(rows)
                q = torch.ops.spyre.quantize_weight_fp8_with_scale(w, scale)
                self.assertEqual(q.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(q.shape), (rows, self.COLS))
                self.assertIn(0, w._dynamo_dynamic_indices)
                self.assertFalse(_has_dynamo_marks(q))


class TestUserCompileStaysStrict(TestCase):
    """The marks are stripped only for the internal eager kernels. A user
    ``torch.compile`` that specialises a declared dim must keep raising, so an
    unintended specialisation stays loud instead of silently recompiling per
    size. This holds with or without the fix; it guards against widening the
    fix to the declaration itself (e.g. ``maybe_mark_dynamic``).
    """

    def test_specialising_body_still_raises(self) -> None:
        torch._dynamo.reset()
        _, x = _declared(128)

        def specialises(t):
            return t + 1 if t.shape[0] == 128 else t

        compiled = torch.compile(specialises, backend="eager")
        with self.assertRaisesRegex(ConstraintViolationError, "specialized"):
            compiled(x)


TILED_MIN, TILED_MAX, TILE = 64, 512, 64
TILED_DECLARATION = {0: {"min": TILED_MIN, "max": TILED_MAX, "granularity": TILE}}
# fp16 lands on device as DLFLOAT16 (SEN169_FP16, 9 mantissa bits): each
# rounding is off by at most 2**-10 (half-ULP). `out + 1` rounds twice, on the
# upload of x and on the store of the sum (`* 2` is exact).
DLFLOAT16_ONE_ROUNDING_RTOL = 2**-10
DLFLOAT16_TWO_ROUNDINGS_RTOL = 2**-9


def _doubled_per_tile(x):
    torch._check(x.shape[0] >= TILED_MIN)
    torch._check(x.shape[0] <= TILED_MAX)
    torch._check(x.shape[0] % TILE == 0)
    _carry, out = for_each_tile(
        lambda _c, tiles: (None, tiles[0] * 2.0),
        (x,),
        dims=(0,),
        tile_size=TILE,
        out_dim=0,
    )
    return out


class TestEagerOpOnCompiledDeclaredOutput(TestCase):
    """Eager ops on the output of a compiled for_each_tile over a declared dim
    (#6729). The output keeps the declaration and carries
    ``_dynamo_propagated_dynamic_indices``. Before the fix that mark was not
    stripped, and ``out + 1`` raised ``InductorError: Spyre backend does not
    support: add ... outside any for_each_tile loop``.

    ``setUp`` resets Dynamo so that an eager kernel cached by an earlier test
    cannot hide the failure.
    """

    def setUp(self) -> None:
        super().setUp()
        torch._dynamo.reset()
        self.compiled = torch.compile(_doubled_per_tile, fullgraph=True)

    def _output(self, rows):
        # Returns (fp32 reference, compiled output).
        cpu = torch.rand(rows, COLS, dtype=torch.float16)
        x = cpu.to(DEVICE, dynamic=TILED_DECLARATION)
        return cpu.float() * 2.0, self.compiled(x)

    def _assert_plus_one(self, got, ref):
        torch.testing.assert_close(
            got.cpu().float(), ref + 1, rtol=DLFLOAT16_TWO_ROUNDINGS_RTOL, atol=0
        )

    def test_compiled_output_marks_are_all_known(self) -> None:
        # Drift guard for the marks Dynamo sets on a compiled output, which
        # test_mark_attributes_are_all_known does not create.
        _, out = self._output(TILED_MAX)
        self.assertIsNotNone(_C.get_reserved_dims(out))
        added = {n for n in vars(out) if n.startswith("_dynamo")}
        self.assertIn("_dynamo_propagated_dynamic_indices", added)
        self.assertLessEqual(added, set(_DYNAMO_DYNAMIC_MARKS))
        self.assertTrue(_has_dynamo_marks(out))

    def test_out_of_place_op_matches_cpu(self) -> None:
        for rows in (TILED_MAX, 2 * TILE):
            with self.subTest(rows=rows):
                ref, out = self._output(rows)
                y = out + 1
                self._assert_plus_one(y, ref)
                # The result is a regular tensor; out keeps its mark and
                # declaration.
                self.assertEqual(tuple(y.shape), (rows, COLS))
                self.assertFalse(_has_dynamo_marks(y))
                self.assertIsNone(_C.get_reserved_dims(y))
                self.assertTrue(_has_dynamo_marks(out))
                self.assertIsNotNone(_C.get_reserved_dims(out))

    def test_decomposed_op_matches_cpu(self) -> None:
        # gelu goes through _OPWrapper, not compile_once.
        ref, out = self._output(TILED_MAX)
        torch.testing.assert_close(
            F.gelu(out).cpu().float(), F.gelu(ref), rtol=1e-2, atol=1e-2
        )

    def test_inplace_op_returns_the_callers_tensor(self) -> None:
        ref, out = self._output(TILED_MAX)
        self.assertIs(out.add_(1), out)
        self.assertTrue(_has_dynamo_marks(out))
        self._assert_plus_one(out, ref)

    def test_float_matches_cpu(self) -> None:
        # Goes through to_dtype_d2d, at the maximum and below it (#6728).
        for rows in (TILED_MAX, TILED_MIN):
            with self.subTest(rows=rows):
                ref, out = self._output(rows)
                y = out.float()
                self.assertEqual(y.dtype, torch.float32)
                torch.testing.assert_close(
                    y.cpu(), ref, rtol=DLFLOAT16_ONE_ROUNDING_RTOL, atol=0
                )


class TestDtypeConversionBelowMax(TestCase):
    """A dtype conversion of a declared tensor holding fewer rows than its
    maximum, after ``resize_`` (#6728) or transferred below it (#6774). Before
    the fix its result kept the layout of the maximum, and the copy to the host
    crashed with SIGSEGV, or returned NaN once the tensor had been converted at
    its maximum. Read back as ``.float().cpu()``, as the issues do.
    """

    # (source, target): the casts of #6774, at its 128 columns and maximum of 512
    # rows. With a maximum of 128 the fp32 -> fp16 cast read back correctly even
    # before the fix, though its result kept the layout of the maximum.
    CAST_DECLARATION = {0: {"min": 64, "max": 512, "granularity": 64}}
    CAST_COLS = 128
    CAST_SIZES = [512, 128, 64, 512]
    CASTS = [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float16),
    ]

    def _check(self, got, cpu):
        # Each case rounds once to DLFLOAT16: fp16 on the upload, or fp32 on the
        # cast to fp16. bf16 and the reads back are exact. An fp32 value below
        # 2**-14 lands on fp16's subnormal grid, spaced 2**-24 apart.
        torch.testing.assert_close(
            got.cpu(), cpu.float(), rtol=DLFLOAT16_ONE_ROUNDING_RTOL, atol=2**-24
        )

    def test_float_below_max_matches_cpu(self) -> None:
        for rows in SIZES:
            with self.subTest(rows=rows):
                cpu, x = _declared(DECLARATION[0]["max"])
                x.resize_(rows, COLS)
                self._check(x.float(), cpu[:rows])

    def test_to_float32_below_max_matches_cpu(self) -> None:
        for rows in SIZES:
            with self.subTest(rows=rows):
                cpu, x = _declared(DECLARATION[0]["max"])
                x.resize_(rows, COLS)
                self._check(x.to(torch.float32), cpu[:rows])

    def test_float_of_one_tensor_across_sizes(self) -> None:
        # SIZES starts at the maximum, the order that returned NaN.
        cpu, x = _declared(DECLARATION[0]["max"])
        for rows in SIZES:
            with self.subTest(rows=rows):
                x.resize_(rows, COLS)
                self._check(x.float(), cpu[:rows])

    def test_cast_of_tensor_transferred_below_max_matches_cpu(self) -> None:
        # A tensor moved at fewer rows than its maximum reserves the maximum too,
        # without any resize_ (#6774).
        for src, dst in self.CASTS:
            for rows in self.CAST_SIZES:
                with self.subTest(src=src, dst=dst, rows=rows):
                    cpu, x = _declared(rows, src, self.CAST_COLS, self.CAST_DECLARATION)
                    self._check(x.to(dst).float(), cpu.float())

    def test_cast_of_resized_tensor_matches_cpu(self) -> None:
        top = self.CAST_DECLARATION[0]["max"]
        for src, dst in self.CASTS:
            for rows in self.CAST_SIZES:
                with self.subTest(src=src, dst=dst, rows=rows):
                    cpu, x = _declared(top, src, self.CAST_COLS, self.CAST_DECLARATION)
                    x.resize_(rows, self.CAST_COLS)
                    self._check(x.to(dst).float(), cpu[:rows].float())


class TestStaticShapeCall(TestCase):
    """The stripping helper on CPU tensors, with a stand-in for the kernel."""

    def test_propagated_mark_is_stripped(self) -> None:
        # Dynamo sets this mark on a compiled output (#6729).
        t = torch.zeros(4, 3)
        t._dynamo_propagated_dynamic_indices = {0}
        self.assertTrue(_has_dynamo_marks(t))
        self.assertFalse(_has_dynamo_marks(t.detach()))

        def kernel(arg):
            self.assertFalse(_has_dynamo_marks(arg))
            return arg + 1

        result = _static_shape_call(kernel)(t)
        self.assertEqual(result.sum().item(), 12)
        self.assertTrue(_has_dynamo_marks(t))

    def test_mark_attributes_are_all_known(self) -> None:
        # Drift guard: the mark names are private torch API. If an upgrade adds
        # or renames one, fail here and not by a silent return of #6030. The
        # marks Dynamo sets on a compiled output are checked by
        # test_compiled_output_marks_are_all_known.
        decorators = torch._dynamo.decorators
        # Set next to the marks (torch >= 2.14) as an optional size hint for a
        # marked dim. It does not make a dim symbolic, so it is no mark.
        companions = {"_dynamo_hint_overrides"}
        markers = {
            "mark_dynamic": lambda t: torch._dynamo.mark_dynamic(t, 0, min=2, max=8),
            "maybe_mark_dynamic": lambda t: torch._dynamo.maybe_mark_dynamic(t, 0),
            "mark_unbacked": lambda t: decorators.mark_unbacked(t, 0),
            "mark_unbacked(strict)": lambda t: decorators.mark_unbacked(
                t, 0, strict=True
            ),
        }
        for name, mark in markers.items():
            with self.subTest(marker=name):
                t = torch.zeros(4, 3)
                mark(t)
                added = {n for n in vars(t) if n.startswith("_dynamo")}
                self.assertTrue(added)
                self.assertLessEqual(added - companions, set(_DYNAMO_DYNAMIC_MARKS))
                self.assertTrue(_has_dynamo_marks(t))
                self.assertFalse(_has_dynamo_marks(t.detach()))

    def test_list_arguments_and_results(self) -> None:
        # Tensors inside a list argument are found, and the caller's own tensor
        # comes back from inside a list result.
        marked, plain = torch.zeros(4, 3), torch.zeros(4, 3)
        torch._dynamo.mark_dynamic(marked, 0)

        def kernel(tensors, other):
            self.assertFalse(any(_has_dynamo_marks(t) for t in (*tensors, other)))
            tensors[0].add_(1)
            return [tensors[0], other, (tensors[1],)]

        result = _static_shape_call(kernel)([marked, plain], other=marked)
        self.assertIs(result[0], marked)
        self.assertIs(result[1], marked)
        self.assertIs(result[2][0], plain)
        self.assertEqual(marked.sum().item(), 12)  # the write reached the caller
        self.assertTrue(_has_dynamo_marks(marked))

        # A mark nested in a tuple inside a dict keyword argument is still found.
        nested = torch.zeros(4, 3)
        torch._dynamo.mark_dynamic(nested, 0)
        _static_shape_call(
            lambda *, kw: self.assertFalse(_has_dynamo_marks(kw["a"][0]))
        )(kw={"a": (nested,)})

        # Nothing marked: the kernel gets the caller's own objects back untouched.
        seen = []
        _static_shape_call(lambda *a: seen.extend(a))(plain, [plain])
        self.assertIs(seen[0], plain)
        self.assertIs(seen[1][0], plain)

    def test_metadata_change_on_the_twin_raises(self) -> None:
        # A resize on the twin would not reach the caller's tensor.
        marked = torch.zeros(4, 3)
        torch._dynamo.mark_dynamic(marked, 0)
        with self.assertRaisesRegex(RuntimeError, "changed the size"):
            _static_shape_call(lambda t: t.resize_(2, 3))(marked)


if __name__ == "__main__":
    run_tests()
