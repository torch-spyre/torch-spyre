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

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._inductor.exc import InductorError
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import (
    run_and_get_code,
)
from torch.testing import FileCheck

from torch_spyre._C import (
    DataFormats,
    SymbolicArg,
    SymbolicArgKind,
    _resolve_symbolic_args,
    ElementArrangement,
)
from torch_spyre._inductor import config
from torch_spyre._inductor.codegen.compute_ops import (
    core_idx_to_slice_offset,
    generate_constant_info,
)
from torch_spyre._inductor.codegen import superdsc
from torch_spyre._inductor.codegen.superdsc import (
    _align_pool_dim_labels,
    _concretize_for_sdsc,
    compile_op_spec,
    parse_op_spec,
)
from torch_spyre._inductor.core_mapping import derive_operation_mapping
from torch_spyre._inductor.op_spec import OpSpec, TensorArg
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.op_spec_validation import (
    OpSpecValidationError,
    check_staggered_stick_reduction,
)
from torch_spyre._inductor.pass_utils import coeff_through_floor
from utils_inductor import expects_raise, mock_backend_compiler, total_core_split
from torch_spyre._inductor.spyre_kernel import simplify_op_spec


class TestSpyreConfig(InductorTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0xAFFE)

    def test_config_default(self):
        fn = torch.abs
        x = torch.randn((256, 128, 512)).to("spyre")

        comp_fn = torch.compile(fn)
        out, source_codes = run_and_get_code(comp_fn, x)
        # print("test_config_default")
        # print(source_codes[0])
        FileCheck().check("sdsc_fused_abs").run(source_codes[0])
        # Co-optimization spreads the split across dims; the product of the
        # per-dim split factors must add up to the configured core count.
        self.assertEqual(total_core_split(source_codes[0]), config.sencores)

    @config.patch({"sencores": 64})
    def test_config_too_many_sencores(self):
        fn = torch.abs
        x = torch.randn((256, 128, 512)).to("spyre")

        with self.assertRaisesRegex(
            InductorError,
            "Unsupported: Spyre backend does not support: invalid SENCORES value 64",
        ):
            comp_fn = torch.compile(fn)
            comp_fn(x)

    @config.patch({"sencores": 16})
    def test_sencores_16(self):
        fn = torch.abs
        x = torch.randn((256, 128, 512)).to("spyre")
        cfn = torch.compile(fn)
        out, source_codes = run_and_get_code(cfn, x)
        # print("test_sencores 16")
        # print(source_codes[0])
        FileCheck().check("sdsc_fused_abs").run(source_codes[0])
        # Co-optimization spreads the split across dims; the product of the
        # per-dim split factors must add up to the configured core count.
        self.assertEqual(total_core_split(source_codes[0]), config.sencores)

    def test_inplace_op_run_call_deduplicates_args(self):
        """An inplace op (x *= 2) must not pass the same tensor twice to .run().

        With symbolic args, the MLIR bundle emits one input_arg param per unique
        tensor.  Passing arg0_1 twice would cause a "Number of inputs mismatches"
        error at launch time.  This test verifies the generated .run() call
        contains no duplicate tensor arguments.
        """

        def fn(x):
            x *= 2
            return x

        x = torch.randn((4, 128), dtype=torch.float16, device="spyre")
        cfn = torch.compile(fn)
        _, source_codes = run_and_get_code(cfn, x)
        code = source_codes[0]
        # Find the .run(...) call for the fused kernel
        run_lines = [ln.strip() for ln in code.splitlines() if ".run(" in ln]
        self.assertTrue(run_lines, "No .run(...) call found in generated code")
        for line in run_lines:
            # Extract the argument list between the outermost parentheses
            args_str = line[line.index("(") + 1 : line.rindex(")")]
            args = [a.strip() for a in args_str.split(",")]
            self.assertEqual(
                len(args),
                len(set(args)),
                f"Duplicate args in .run() call: {line}",
            )

    def test_inplace_op_symbolic_args_uses_deduped_position(self):
        """In-place op (x *= 2): the single buffer must appear once in run()'s
        arg list at position 0.  arg_index must not overshoot into an unassigned
        slot when duplicates collapse the list.
        """

        def fn(x):
            x *= 2
            return x

        x = torch.randn((4, 128), dtype=torch.float16, device="spyre")
        with config.patch({"bundle_symbolic_args": True}):
            cfn = torch.compile(fn)
            _, source_codes = run_and_get_code(cfn, x)
            code = source_codes[0]

        run_lines = [ln.strip() for ln in code.splitlines() if ".run(" in ln]
        self.assertTrue(run_lines, "No .run(...) call found in generated code")
        # The deduped call must have exactly one tensor arg (no duplicate).
        for line in run_lines:
            args_str = line[line.index("(") + 1 : line.rindex(")")]
            args = [a.strip() for a in args_str.split(",")]
            self.assertEqual(len(args), len(set(args)), f"Duplicate args: {line}")

    def test_symbolic_address_call_emits_canonical_symbolic_args_payload(self):
        """The runner builds one SymbolicArg(kAddress) per backend symbol in
        canonical inputSym_ order using generate_bundle()'s returned symbol_kinds.

        Captures the actual payload passed to launch_jobplan and resolves it so
        that any ordering bug in the runner is caught, not just bugs in
        resolveSymbolicArgs itself.  Also verifies that a reversed payload
        produces a different address vector, proving the ordering contract is
        load-bearing.
        """

        def fn(a, b):
            return a + b

        a = torch.randn((128, 64), dtype=torch.float16, device="spyre")
        b = torch.randn((128, 64), dtype=torch.float16, device="spyre")

        captured = {}

        def _capture_launch(job_plan, args, symbolic_args=()):
            captured["args"] = list(args)
            captured["symbolic_args"] = list(symbolic_args)

        with config.patch({"bundle_symbolic_args": True}):
            comp_fn = torch.compile(fn)
            with patch(
                "torch_spyre.execution.kernel_runner.launch_jobplan",
                side_effect=_capture_launch,
            ):
                comp_fn(a, b)

        self.assertIn("symbolic_args", captured, "launch_jobplan was not called")
        tensors = captured["args"]
        symbolic_args = captured["symbolic_args"]

        # Resolve the real payload the runner built.
        resolved = _resolve_symbolic_args(tensors, symbolic_args)

        # Ground-truth per slot: tensor_id for each position in the deduped
        # call_args list (0 → a, 1 → b, 2 → out).
        addr = [
            _resolve_symbolic_args(
                tensors, [SymbolicArg(kind=SymbolicArgKind.kAddress, tensor_id=i)]
            )[0]
            for i in range(len(tensors))
        ]
        self.assertEqual(
            resolved,
            [addr[sa.tensor_id] for sa in symbolic_args],
            "resolved addresses do not match expected per-tensor order",
        )

        # Forward-vs-reversed differential: wrong slot order must produce a
        # different address vector, proving the ordering contract is exercised.
        payload_reversed = list(reversed(symbolic_args))
        resolved_rev = _resolve_symbolic_args(tensors, payload_reversed)
        self.assertNotEqual(
            resolved,
            resolved_rev,
            "canonical and reversed payloads resolved identically -- "
            "all tensors share an address so ordering is not exercised",
        )
        self.assertEqual(
            resolved_rev,
            [addr[sa.tensor_id] for sa in payload_reversed],
        )


class TestConcretizeForSdsc(InductorTestCase):
    """Unit tests for superdsc._concretize_for_sdsc."""

    def test_concrete_sympy_integer(self):
        self.assertEqual(_concretize_for_sdsc(sympy.Integer(256)), 256)

    def test_concrete_python_int(self):
        self.assertEqual(_concretize_for_sdsc(128), 128)

    def test_symbolic_uses_guarding_hint(self):
        # A size symbol resolves through guarding_hint_or_throw.
        # The SDSC/DeepTools boundary is correctness-critical, so it must resolve
        # the *true* concrete size (guarding_hint_or_throw), not an optimization
        # heuristic that could silently emit a fallback (e.g. sys.maxsize).
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        sizevars = SimpleNamespace(guarding_hint_or_throw=lambda _: 128)
        mock_v = SimpleNamespace(graph=SimpleNamespace(sizevars=sizevars))
        with patch("torch_spyre._inductor.codegen.superdsc.V", mock_v):
            self.assertEqual(_concretize_for_sdsc(s0), 128)

    def test_symbolic_raises_on_unbacked(self):
        # An unbacked symbol at the SDSC boundary must fail loudly rather than
        # produce a bogus concrete size, so guarding_hint_or_throw's raise
        # propagates.
        s0 = sympy.Symbol("s0", integer=True, positive=True)

        def _raise(_e):
            raise RuntimeError("unbacked symbol at SDSC boundary")

        sizevars = SimpleNamespace(guarding_hint_or_throw=_raise)
        mock_v = SimpleNamespace(graph=SimpleNamespace(sizevars=sizevars))
        with patch("torch_spyre._inductor.codegen.superdsc.V", mock_v):
            with self.assertRaises(RuntimeError):
                _concretize_for_sdsc(s0)


class TestAlignPoolDimLabels(InductorTestCase):
    """Unit tests for superdsc._align_pool_dim_labels.

    Survival of each pool dim role is derived from the node's live NCHW output
    ranges [N, C, H_out, W_out]; statically size-1 output dims are dropped from
    the emitted (NHWC) label list.  Window dims always survive (kH>1, kW>1 is
    guaranteed by the lowering delegation guard).  These cases mirror the shapes
    exercised by the hardware-only test_avg_pool2d_base.
    """

    def test_all_dims_present(self):
        # N=2, C=3, H_out=W_out=8 -> every role survives.
        labels = _align_pool_dim_labels((2, 3, 8, 8), 6)
        self.assertEqual(labels, ["mb", "i", "j", "out", "ki", "kj"])

    def test_batch_dropped(self):
        # N=1 -> "mb" filtered out; iteration space rank 5.
        labels = _align_pool_dim_labels((1, 3, 8, 8), 5)
        self.assertEqual(labels, ["i", "j", "out", "ki", "kj"])

    def test_channel_dropped(self):
        # C=1 -> "out" filtered out; iteration space rank 5.
        labels = _align_pool_dim_labels((2, 1, 8, 8), 5)
        self.assertEqual(labels, ["mb", "i", "j", "ki", "kj"])

    def test_batch_and_channel_dropped(self):
        # N=1 and C=1 -> both "mb" and "out" filtered out; rank 4.
        labels = _align_pool_dim_labels((1, 1, 8, 8), 4)
        self.assertEqual(labels, ["i", "j", "ki", "kj"])

    def test_symbolic_dims_never_dropped(self):
        # A symbolic (dynamic) output dim must not be treated as size-1.
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        labels = _align_pool_dim_labels((s0, 3, 8, 8), 6)
        self.assertEqual(labels, ["mb", "i", "j", "out", "ki", "kj"])

    def test_rank_mismatch_raises(self):
        # Label count disagreeing with the reported iteration-space rank is a
        # loud error rather than silent wrong-code.
        with self.assertRaises(ValueError):
            _align_pool_dim_labels((2, 3, 8, 8), 5)

    def test_missing_ranges_raises(self):
        with self.assertRaises(ValueError):
            _align_pool_dim_labels(None, 6)

    def test_wrong_rank_ranges_raises(self):
        with self.assertRaises(ValueError):
            _align_pool_dim_labels((2, 3, 8), 5)


class TestOverlappingWindowCoreOffsets(InductorTestCase):
    def test_restickify_preserves_negative_window_gap(self):
        """Restickify must not replace an unfold gap with a padding gap."""
        position, feature, window, batch = sympy.symbols("c0:4")
        iteration_space = {
            position: (sympy.Integer(7), 7),
            feature: (sympy.Integer(64), 1),
            window: (sympy.Integer(4), 2),
            batch: (sympy.Integer(64), 1),
        }
        spec = OpSpec(
            op="restickify",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[
                TensorArg(
                    is_input=True,
                    arg_index=0,
                    device_dtype=DataFormats.SEN169_FP16,
                    device_size=[1, 8, 2, 64, 64],
                    device_coordinates=[
                        sympy.floor(feature / 64),
                        position,
                        window,
                        batch,
                        sympy.Mod(feature, 64),
                    ],
                    allocation={"hbm": 0},
                ),
                TensorArg(
                    is_input=False,
                    arg_index=1,
                    device_dtype=DataFormats.SEN169_FP16,
                    device_size=[1, 7, 4, 64, 64],
                    device_coordinates=[
                        sympy.floor(batch / 64),
                        position,
                        window,
                        feature,
                        sympy.Mod(batch, 64),
                    ],
                    allocation={"hbm": 1},
                ),
            ],
            op_info={},
        )
        sdsc, mapping = parse_op_spec(spec)
        self.assertEqual(sdsc.args[0].backGap[mapping[window]], -2)

    def test_unfold_window_split(self):
        """Core slices address x.unfold(1, 4, 2).sum(0) at the full window stride."""
        position, feature, window, batch = sympy.symbols("c0:4")
        for window_splits in (1, 2, 4):
            with self.subTest(window_splits=window_splits):
                iteration_space = {
                    position: (sympy.Integer(7), 7),
                    feature: (sympy.Integer(6), 1),
                    window: (sympy.Integer(4), window_splits),
                    batch: (sympy.Integer(8), 1),
                }
                spec = OpSpec(
                    op="sum",
                    is_reduction=True,
                    iteration_space=iteration_space,
                    core_id_to_work_slice=derive_operation_mapping(iteration_space),
                    args=[
                        TensorArg(
                            is_input=True,
                            arg_index=0,
                            device_dtype=DataFormats.SEN169_FP16,
                            # The step is two rows; the window reads four.
                            device_size=[1, 8, 2, 8, 64],
                            device_coordinates=[
                                sympy.floor(feature / 64),
                                position,
                                window,
                                batch,
                                sympy.Mod(feature, 64),
                            ],
                            allocation={"hbm": 0},
                        ),
                        TensorArg(
                            is_input=False,
                            arg_index=1,
                            device_dtype=DataFormats.SEN169_FP16,
                            device_size=[1, 1, 4, 7, 64],
                            device_coordinates=[
                                sympy.floor(feature / 64),
                                sympy.S.Zero,
                                window,
                                position,
                                sympy.Mod(feature, 64),
                            ],
                            allocation={"hbm": 1},
                        ),
                    ],
                    op_info={},
                )
                sdsc, mapping = parse_op_spec(spec)
                # With at most two window rows per core, a negative backGap
                # brings the window dim back to its two physical rows, so the
                # outer dims keep their real strides (issue #5347). With
                # window_splits == 1, ceil(4 / 1) = 4 exceeds the physical
                # extent 2, so the negative-backGap branch is inactive.
                self.assertEqual(
                    sdsc.args[0].backGap.get(mapping[window]),
                    -2 if window_splits > 1 else None,
                )
                for pos in range(7):
                    for part in range(window_splits):
                        slices = {str(dim): 0 for dim in sdsc.work_slices}
                        slices[str(mapping[position])] = pos
                        slices[str(mapping[window])] = part
                        # One physical row spans eight batches of 64 elements.
                        expected = (2 * pos + part * (4 // window_splits)) * 8 * 64
                        self.assertEqual(
                            core_idx_to_slice_offset(
                                sdsc.args[0], slices, sdsc.work_slices
                            ),
                            expected,
                        )
                if window_splits > 1:
                    # Slicing the source by one row adds a constant to the
                    # normalized window coordinate. The negative gap and
                    # per-core base must both survive that offset.
                    spec.args[0].device_size[1] = 9
                    spec.args[0].device_coordinates[2] = window + 1
                    sliced_sdsc, sliced_mapping = parse_op_spec(spec)
                    self.assertEqual(
                        sliced_sdsc.args[0].backGap[sliced_mapping[window]], -2
                    )
                    slices = {str(dim): 0 for dim in sliced_sdsc.work_slices}
                    self.assertEqual(
                        core_idx_to_slice_offset(
                            sliced_sdsc.args[0], slices, sliced_sdsc.work_slices
                        ),
                        8 * 64,
                    )


class TestTiledAwayPhysicalAxis(InductorTestCase):
    def test_tiled_group_gap_before_stick_axis(self):
        """Decode must skip the other GQA groups when one core reads many heads."""
        head, feature, group = sympy.symbols("head feature tile_group")
        for head_splits in (1, 2, 4):
            with self.subTest(head_splits=head_splits):
                iteration_space = {
                    head: (sympy.Integer(4), head_splits),
                    feature: (sympy.Integer(128), 1),
                }
                spec = OpSpec(
                    op="identity",
                    is_reduction=False,
                    iteration_space=iteration_space,
                    core_id_to_work_slice=derive_operation_mapping(iteration_space),
                    args=[
                        TensorArg(
                            is_input=True,
                            arg_index=0,
                            device_dtype=DataFormats.SEN169_FP16,
                            # [Hkv, tiled-away G, D/64, D%64]
                            device_size=[4, 4, 2, 64],
                            device_coordinates=[
                                head,
                                sympy.S.Zero,
                                sympy.floor(feature / 64),
                                sympy.Mod(feature, 64),
                            ],
                            allocation={"hbm": 0},
                            device_tile_advance_expr=128 * group,
                        ),
                        TensorArg(
                            is_input=False,
                            arg_index=1,
                            device_dtype=DataFormats.SEN169_FP16,
                            device_size=[4, 2, 64],
                            device_coordinates=[
                                head,
                                sympy.floor(feature / 64),
                                sympy.Mod(feature, 64),
                            ],
                            allocation={"lx": 0},
                        ),
                    ],
                    op_info={},
                    tiled_symbols=[[group]],
                    tiled_symbol_trip_counts={group: 4},
                )

                sdsc_spec, mapping = parse_op_spec(spec)
                source, destination = sdsc_spec.args
                self.assertEqual(source.backGap, {mapping[feature]: 384})
                self.assertEqual(source.strides[mapping[feature]], 128)
                self.assertEqual(source.strides[mapping[head]], 2048)
                self.assertEqual(destination.backGap, {})

    def test_tiled_group_gap_inside_stick_block_axis(self):
        """A group gap folded inside the stick block axis must not grow D."""
        head, row, feature, group = sympy.symbols("head row feature tile_group")
        iteration_space = {
            head: (sympy.Integer(2), 1),
            row: (sympy.Integer(256), 1),
            feature: (sympy.Integer(64), 1),
        }
        spec = OpSpec(
            op="identity",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[
                TensorArg(
                    is_input=True,
                    arg_index=0,
                    device_dtype=DataFormats.SEN169_FP16,
                    # [D/64, Hkv, tiled-away G, S, D%64]
                    device_size=[1, 2, 2, 256, 64],
                    device_coordinates=[
                        sympy.floor(feature / 64),
                        head,
                        sympy.S.Zero,
                        row,
                        sympy.Mod(feature, 64),
                    ],
                    allocation={"hbm": 0},
                    device_tile_advance_expr=16384 * group,
                ),
                TensorArg(
                    is_input=False,
                    arg_index=1,
                    device_dtype=DataFormats.SEN169_FP16,
                    device_size=[1, 256, 2, 64],
                    device_coordinates=[
                        sympy.floor(feature / 64),
                        row,
                        head,
                        sympy.Mod(feature, 64),
                    ],
                    allocation={"lx": 0},
                ),
            ],
            op_info={},
            tiled_symbols=[[group]],
            tiled_symbol_trip_counts={group: 2},
        )

        sdsc_spec, mapping = parse_op_spec(spec)
        source, destination = sdsc_spec.args
        # Only G's gap between rows; reading G's extent as a second stick of D
        # would double the head stride past the end of the tensor.
        self.assertEqual(source.backGap, {mapping[row]: 256})
        self.assertEqual(source.strides[mapping[feature]], 65536)
        self.assertEqual(source.strides[mapping[head]], 65536)
        self.assertEqual(destination.backGap, {})

    def test_native_bmm_fake_broadcasts_gqa_axis(self):
        query = torch.empty((1, 8, 4, 256, 128), device="meta")
        key = torch.empty((1, 8, 1, 128, 256), device="meta")

        result = torch.ops.spyre.batched_matmul(query, key)

        self.assertEqual(result.shape, (1, 8, 4, 256, 256))

    def test_nonstick_role_uses_coordinate_axis_across_tiled_away_axis(self):
        """A constant GQA group slot must not collapse the Hkv stride."""
        d0, d1, d2, d3 = sympy.symbols("d0:4")
        iteration_space = {
            d0: (sympy.Integer(2), 1),
            d1: (sympy.Integer(8), 1),
            d2: (sympy.Integer(64), 32),
            d3: (sympy.Integer(128), 1),
        }
        spec = OpSpec(
            op="identity",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice={dim: sympy.S.Zero for dim in iteration_space},
            args=[
                TensorArg(
                    is_input=True,
                    arg_index=0,
                    device_dtype=DataFormats.SEN169_FP16,
                    # [Hkv, tiled-away G, M, D/64, B, D%64]
                    device_size=[32, 4, 64, 2, 2, 64],
                    device_coordinates=[
                        d1,
                        sympy.S.Zero,
                        d2,
                        sympy.floor(d3 / 64),
                        d0,
                        sympy.Mod(d3, 64),
                    ],
                    allocation={"hbm": 0},
                    device_tile_advance_expr=16_384 * sympy.Symbol("tile_group"),
                ),
                TensorArg(
                    is_input=False,
                    arg_index=1,
                    device_dtype=DataFormats.SEN169_FP16,
                    device_size=[1, 8, 64, 2, 2, 64],
                    device_coordinates=[
                        sympy.S.Zero,
                        d1,
                        d2,
                        sympy.floor(d3 / 64),
                        d0,
                        sympy.Mod(d3, 64),
                    ],
                    allocation={"lx": 0},
                ),
            ],
            op_info={},
            tiled_symbols=[[sympy.Symbol("tile_group")]],
            tiled_symbol_trip_counts={sympy.Symbol("tile_group"): 4},
        )

        sdsc_spec, _ = parse_op_spec(spec)
        source = sdsc_spec.args[0]

        self.assertEqual(
            {str(dim): gap for dim, gap in source.backGap.items()},
            {"y": 192, "x": 24},
        )
        self.assertEqual(int(source.strides[sympy.Symbol("x")]), 524_288)


class TestQfp8wtLoopAdvance(InductorTestCase):
    """Loop step of a QFP8WT [2, 64]-stick operand (#6741)."""

    k, n, step = sympy.symbols("c0 c1 tile_step")

    def _spec(self, device_size, advance, stride_map=None, coordinates=None):
        """An identity copy between two QFP8WT tensors, advanced 4 times."""
        k, n = self.k, self.n
        iteration_space = {
            k: (sympy.Integer(128), 1),
            n: (sympy.Integer(device_size[-3] * 128), 1),
        }
        if coordinates is None:
            coordinates = [sympy.floor(n / 128), k, sympy.Mod(n, 128)]

        def arg(is_input, index):
            return TensorArg(
                is_input=is_input,
                arg_index=index,
                device_dtype=DataFormats.SEN143_FP8,
                device_size=list(device_size),
                device_coordinates=list(coordinates),
                allocation={"hbm": 0},
                element_arrangement=ElementArrangement.QFP8WT,
                device_tile_advance_expr=advance,
                stride_map=stride_map,
            )

        return OpSpec(
            op="identity",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[arg(True, 0), arg(False, 1)],
            op_info={},
            tiled_symbols=[[self.step]],
            tiled_symbol_trip_counts={self.step: 4},
        )

    def test_k_step_is_halved(self):
        """128 K rows are 64 sticks (8192 elements), also for a p.t() weight and
        from row 512 (the last trip starts at row 896 of 1024)."""
        k, n = self.k, self.n
        from_512 = [sympy.floor(n / 128), k + 512, sympy.Mod(n, 128)]
        for stride_map, coordinates in (
            (None, None),
            ([131072, 1, 1024], None),
            (None, from_512),
        ):
            with self.subTest(stride_map=stride_map, coordinates=coordinates):
                spec = self._spec(
                    [4, 1024, 128], 16384 * self.step, stride_map, coordinates
                )
                sdsc_spec, _ = parse_op_spec(spec)
                advances = [
                    int(coeff_through_floor(arg.device_tile_advance_expr, self.step))
                    for arg in sdsc_spec.args
                ]
                self.assertEqual(advances, [8192, 8192])

    def _assert_rejected(self, spec, match):
        with pytest.raises(Unsupported, match=match):
            parse_op_spec(spec)

    @expects_raise
    def test_step_inside_a_column_group_is_rejected(self):
        spec = self._spec([4, 1024, 128], 64 * self.step)
        self._assert_rejected(spec, "64 columns inside a 128-column group")

    @expects_raise
    def test_odd_k_step_is_rejected(self):
        spec = self._spec([4, 1024, 128], 384 * self.step)
        self._assert_rejected(spec, "3 rows into a QFP8WT weight")

    @expects_raise
    def test_step_past_the_last_group_is_rejected(self):
        spec = self._spec([4, 1024, 128], 4 * 131072 * self.step)
        self._assert_rejected(spec, "4 128-column groups over a QFP8WT weight of 4")

    @expects_raise
    def test_loop_past_the_last_group_is_rejected(self):
        """The 4th trip starts at group 6 (steps of 2) or 5 (from group 2) of 4."""
        k, n = self.k, self.n
        from_2 = [sympy.floor(n / 128) + 2, k, sympy.Mod(n, 128)]
        for groups, coordinates, last in ((2, None, 6), (1, from_2, 5)):
            with self.subTest(last=last):
                spec = self._spec(
                    [4, 1024, 128], groups * 131072 * self.step, None, coordinates
                )
                self._assert_rejected(spec, f"group {last} runs past the 4 groups")

    @expects_raise
    def test_loop_past_the_k_rows_is_rejected(self):
        """The 4th trip starts at row 1536 (steps of 512) or 1024 (128 from 640)."""
        k, n = self.k, self.n
        from_640 = [sympy.floor(n / 128), k + 640, sympy.Mod(n, 128)]
        for rows, coordinates, last in ((512, None, 1536), (128, from_640, 1024)):
            with self.subTest(last=last):
                spec = self._spec(
                    [4, 1024, 128], rows * 128 * self.step, None, coordinates
                )
                self._assert_rejected(spec, f"row {last} runs past the 1024 rows")

    @expects_raise
    def test_group_and_k_step_at_once_is_rejected(self):
        spec = self._spec([4, 1024, 128], (131072 + 16384) * self.step)
        self._assert_rejected(spec, "128-column groups and 128 rows at once")

    @expects_raise
    def test_unmodelled_layout_is_rejected(self):
        """A dim outside [N/128, K, 128], or a dim between K and the stick."""
        k, n = self.k, self.n
        cases = [
            (
                [4, 4, 512, 128],
                [sympy.S.Zero, sympy.floor(n / 128), k, sympy.Mod(n, 128)],
                "batched QFP8WT weight",
            ),
            (
                [4, 512, 1, 128],
                [sympy.floor(n / 128), k, sympy.S.Zero, sympy.Mod(n, 128)],
                "K dim is not the device dim",
            ),
        ]
        for device_size, coordinates, match in cases:
            with self.subTest(device_size=device_size):
                spec = self._spec(device_size, 16384 * self.step, None, coordinates)
                self._assert_rejected(spec, match)


def _equal_but_distinct(symbol):
    """A symbol ``==`` to ``symbol`` but not ``is`` it: ``Symbol.__xnew__``
    skips sympy's symbol cache, as a symbol rebuilt after that cache evicted
    the original does."""
    return sympy.Symbol.__xnew__(sympy.Symbol, symbol.name, **symbol.assumptions0)


class TestSdscIgnoresSymbolIdentity(InductorTestCase):
    """SDSC codegen must compare dims by value. In a long compile process
    sympy's caches can return an expression built on an earlier, equal ``x``
    object, so a stick dim read from one coordinate can be ``==`` but not
    ``is`` the same dim read from another."""

    c0, c1, z0 = sympy.symbols("c0 c1 z0")

    def _spec(self, op, is_reduction, iteration_space, args):
        return OpSpec(
            op=op,
            is_reduction=is_reduction,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[
                TensorArg(
                    is_input=is_input,
                    arg_index=index,
                    device_dtype=DataFormats.SEN169_FP16,
                    device_size=size,
                    device_coordinates=coordinates,
                    allocation=allocation,
                )
                for index, (is_input, size, coordinates, allocation) in enumerate(args)
            ],
            op_info={},
        )

    def _broadcast_mul(self):
        """GQA decode's score scaling: ``[4, 128]`` times a one-stick vector
        broadcast along both dims (the kernel PR #5587 failed on)."""
        c0, c1, z0, zero = self.c0, self.c1, self.z0, sympy.S.Zero
        return self._spec(
            "mul",
            False,
            {
                c0: (sympy.Integer(4), 4),
                c1: (sympy.Integer(128), 1),
                z0: (sympy.Integer(1), 1),
            },
            [
                (
                    True,
                    [4, 4, 2, 64],
                    [c0, z0, sympy.floor(c1 / 64), sympy.Mod(c1, 64)],
                    {"hbm": 0},
                ),
                (True, [1, 1, 1, 64], [zero, zero, z0, zero], {"hbm": 1}),
                (
                    False,
                    [1, 2, 4, 64],
                    [z0, sympy.floor(c1 / 64), c0, sympy.Mod(c1, 64)],
                    {"lx": 384},
                ),
            ],
        )

    def _stick_sum(self):
        c0, c1, zero = self.c0, self.c1, sympy.S.Zero
        return self._spec(
            "sum",
            True,
            {c0: (sympy.Integer(4), 4), c1: (sympy.Integer(256), 1)},
            [
                (
                    True,
                    [4, 4, 64],
                    [sympy.floor(c1 / 64), c0, sympy.Mod(c1, 64)],
                    {"lx": 896},
                ),
                (False, [1, 4, 64], [zero, c0, zero], {"lx": 640}),
            ],
        )

    def _stick_broadcast_copy(self):
        c0, c1, zero = self.c0, self.c1, sympy.S.Zero
        return self._spec(
            "identity",
            False,
            {c0: (sympy.Integer(4), 4), c1: (sympy.Integer(64), 1)},
            [
                (True, [1, 1, 64], [zero, zero, zero], {"hbm": 0}),
                (
                    False,
                    [1, 4, 64],
                    [sympy.floor(c1 / 64), c0, sympy.Mod(c1, 64)],
                    {"lx": 0},
                ),
            ],
        )

    def _sdsc(self, spec, distinct_stick):
        real = superdsc._get_device_dim_order

        def dim_order(*args, **kwargs):
            order, stick = real(*args, **kwargs)
            if stick is not None:
                stick = _equal_but_distinct(stick)
            return order, stick

        with patch.object(
            superdsc,
            "_get_device_dim_order",
            dim_order if distinct_stick else real,
        ):
            sdsc_json, _, _, _ = compile_op_spec(idx=0, op_spec=spec, symbols=[])
        body = next(iter(sdsc_json.values()))
        body.pop("debug_handle_", None)
        return body

    def test_broadcast_input_keeps_reduced_stick_scale(self):
        """The broadcast vector's reduced stick dim ``x`` keeps scale -2 and
        the stick-reduction fold; scale -1 makes dbo-opt fail with
        "Incorrect chunk size in bytes"."""
        mul = self._sdsc(self._broadcast_mul(), distinct_stick=True)["dscs_"][0]["mul"]
        self.assertEqual(mul["labeledDs_"][1]["scale_"], [-2, 1, -1])
        (vector_hbm,) = (
            node
            for node in mul["scheduleTree_"]
            if node.get("name_") == "allocate-Tensor1_hbm"
        )
        folds = vector_hbm["coordinates_"]["coordInfo"]["x"]["folds"]
        self.assertEqual(
            [f["Affine"]["alpha_"] for f in folds["dim_prop_func"]],
            [64, 0, 0, 64, 0],
        )

    def test_sdsc_does_not_depend_on_symbol_identity(self):
        for name, build in (
            ("broadcast mul", self._broadcast_mul),
            ("stick sum", self._stick_sum),
            ("stick broadcast copy", self._stick_broadcast_copy),
        ):
            with self.subTest(name):
                self.assertEqual(
                    self._sdsc(build(), distinct_stick=True),
                    self._sdsc(build(), distinct_stick=False),
                )


class TestClipConstants(InductorTestCase):
    def test_unbounded_limits_use_device_format(self):
        for data_format, limit, expected in (
            (DataFormats.SEN169_FP16, 8573157376.0, (0xFFFE, 0x7FFE)),
            (
                DataFormats.IEEE_FP32,
                float("inf"),
                (0xFF800000, 0x7F800000),
            ),
        ):
            with self.subTest(data_format=data_format):
                info = generate_constant_info(
                    data_format, {"clipMin": -limit, "clipMax": limit}, 1
                )
                self.assertEqual(
                    [entry["data_"]["data_"]["[0, 0, 0]"] for entry in info.values()],
                    [[str(value)] for value in expected],
                )
                self.assertTrue(
                    all(
                        entry["dataFormat_"] == data_format.name
                        for entry in info.values()
                    )
                )


class TestMaskingConstId(InductorTestCase):
    """maskingConstId_ must resolve to the samv-maskvalue constant.

    Constant ids are positions in the constants dict, so an op that carries its
    own constants shifts samv-maskvalue off id 0. Hardcoding 0 there made the
    backend splat the padding lanes with scaling_factor instead of the mask
    value, corrupting every non-stick-aligned mean reduction (#4390).
    """

    def _ids_to_names(self, constants):
        info = generate_constant_info(DataFormats.SEN169_FP16, constants, 1)
        return {cid: entry["name_"] for cid, entry in info.items()}

    def test_constants_dict_preserves_insertion_order(self):
        # The whole scheme rests on dict order being insertion order, not
        # sorted: "samv-maskvalue" sorts before "scaling_factor" but must come
        # second when inserted second.
        constants = {"scaling_factor": 1.0 / 9, "samv-maskvalue": 0.0}
        self.assertEqual(list(constants), ["scaling_factor", "samv-maskvalue"])
        self.assertEqual(self._ids_to_names(constants)["1"], "samv-maskvalue")

    def test_masking_const_id_follows_preceding_constants(self):
        # A reduction carrying scaling_factor (mean) shifts the mask value to 1;
        # one carrying nothing else (sum) leaves it at 0. In both cases the
        # index recorded at insertion time must name samv-maskvalue.
        for preceding, expected in (({}, "0"), ({"scaling_factor": 1.0 / 9}, "1")):
            constants = dict(preceding)
            recorded = len(constants)
            constants["samv-maskvalue"] = 0.0
            self.assertEqual(str(recorded), expected)
            self.assertEqual(
                self._ids_to_names(constants)[str(recorded)], "samv-maskvalue"
            )


class TestConversionPaddingAcrossStickWidths(InductorTestCase):
    """Padding of a dim is measured from its extent before any arg padded it.

    In an fp32 <-> fp16 conversion both args pad the same stick dim, each by its
    own stick width, so the extent of a size-1 stick goes 1 -> 32 -> 64 when the
    fp32 arg pads first. The OpSpecs mirror what x.to(dtype) compiles to on
    (64, 1).
    """

    def _conversion_spec(self, op, src, dst, src_ea, dst_ea) -> OpSpec:
        row = sympy.Symbol("c0")
        iteration_space = {row: (sympy.Integer(64), 1)}
        return OpSpec(
            op=op,
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[
                TensorArg(
                    is_input=is_input,
                    arg_index=arg_index,
                    device_dtype=dtype,
                    device_size=[1, 64, dtype.elems_per_stick()],
                    device_coordinates=[sympy.S.Zero, row, sympy.S.Zero],
                    allocation={"hbm": address},
                    element_arrangement=ea,
                )
                for arg_index, (is_input, dtype, ea, address) in enumerate(
                    [(True, src, src_ea, 0), (False, dst, dst_ea, 0x100000)]
                )
            ],
            op_info={},
        )

    def test_padding_counts_every_arg_increment(self):
        fp32, fp16 = DataFormats.IEEE_FP32, DataFormats.SEN169_FP16
        cases = {
            "fp32todl16": (
                fp32,
                fp16,
                ElementArrangement.STANDARD,
                ElementArrangement.FP32_TO_DL16,
            ),
            "dl16tofp32": (
                fp16,
                fp32,
                ElementArrangement.STANDARD,
                ElementArrangement.DL16_TO_FP32,
            ),
        }
        for op, args in cases.items():
            with self.subTest(op=op):
                sdsc_spec, _ = parse_op_spec(self._conversion_spec(op, *args))
                (stick,) = sdsc_spec.padding
                self.assertEqual(sdsc_spec.iteration_space[stick], 64)
                self.assertEqual(sdsc_spec.padding[stick], 63)


class TestMatmulReuseDims(InductorTestCase):
    """superdsc reuse-dim handling for a broadcast matmul."""

    def test_unsqueeze_broadcast_matmul_reuse_dim_scale(self):
        """[1,T,H]@[E,H,F] -> [E,T,F] in a single kernel invocation.

        With nothing tiling E, it is never constant-folded away before SDSC
        generation, so x's emitted SDSCArgs must carry E as a genuine "reuse
        dim" (present in w/output, absent from x) with scale == -1, the same
        way any other op's Step 2 broadcast-dim handling would.  See
        _matmul_reuse_dims in superdsc.py.
        """
        from torch_spyre._inductor.codegen import superdsc

        E, T, H, F = 4, 64, 64, 64
        x = torch.randn(T, H, dtype=torch.float16) * 0.01
        w = torch.randn(E, H, F, dtype=torch.float16) * 0.01

        def fn(x, w):
            return torch.matmul(x.unsqueeze(0), w)

        captured = []
        real_create_sdsc_tensors = superdsc._create_sdsc_tensors

        def _spy(*args, **kwargs):
            result = real_create_sdsc_tensors(*args, **kwargs)
            captured.append(result[0])
            return result

        with (
            patch("torch_spyre.execution.kernel_runner.launch_jobplan"),
            patch("torch_spyre.execution.kernel_runner.prepare_kernel"),
            mock_backend_compiler(),
            patch.object(superdsc, "_create_sdsc_tensors", side_effect=_spy),
        ):
            run_and_get_code(torch.compile(fn), x.to("spyre"), w.to("spyre"))

        self.assertTrue(captured, "no SDSC generated")
        found_reuse_dim = False
        for sdsc_args_list in captured:
            x_arg = sdsc_args_list[0]
            for dim, scale in x_arg.scales.items():
                if scale == -1 and str(dim) not in ("H",):
                    found_reuse_dim = True
        self.assertTrue(
            found_reuse_dim,
            "expected x's SDSCArgs to include a reuse dim (scale == -1) for "
            "the broadcast batch dim E",
        )


class TestMatmulCoordinateMask(InductorTestCase):
    """A matmul masks the pure-padding lanes of its padded dims with 0.

    Two dims can be masked, and both are when both are padded: K (iterated by
    both inputs but not the output) and N (iterated by the output and the
    kernel but not the activation). The mask covers the lanes past the dim's
    logical extent.
    """

    def _compiled_matmul_specs(self, fn, *inputs) -> list:
        captured = []
        real_parse_op_spec = superdsc.parse_op_spec

        def _spy(*args, **kwargs):
            result = real_parse_op_spec(*args, **kwargs)
            captured.append(result[0])
            return result

        with (
            patch("torch_spyre.execution.kernel_runner.launch_jobplan"),
            patch("torch_spyre.execution.kernel_runner.prepare_kernel"),
            mock_backend_compiler(),
            patch.object(superdsc, "parse_op_spec", side_effect=_spy),
        ):
            run_and_get_code(torch.compile(fn), *(t.to("spyre") for t in inputs))
        specs = [s for s in captured if s.opfunc == "batchmatmul"]
        self.assertTrue(specs, "no batchmatmul SDSC generated")
        return specs

    def _assert_masks(self, spec, name: str, n: int, padded_n: int):
        (dim,) = spec.coordinate_masking
        self.assertEqual(str(dim), name)
        self.assertEqual(spec.iteration_space[dim], padded_n)
        self.assertEqual(spec.coordinate_masking[dim], [[n, padded_n - n]])
        constants = list(spec.constants)
        self.assertEqual(constants[spec.masking_const_id], "samv-maskvalue")
        self.assertEqual(spec.constants["samv-maskvalue"], 0.0)

    def test_unaligned_n_is_masked(self):
        x = torch.randn(64, 128, dtype=torch.float16)
        w = torch.randn(128, 100, dtype=torch.float16)
        for spec in self._compiled_matmul_specs(lambda a, b: a @ b, x, w):
            self._assert_masks(spec, "out", 100, 128)

    def test_batched_unaligned_n_and_k_masks_both(self):
        # N masks the kernel's and output's padding columns, K the
        # activation's padding lanes, which against the kernel's zero-padded
        # K rows would give NaN when they hold inf.
        x = torch.randn(3, 64, 100, dtype=torch.float16)
        w = torch.randn(3, 100, 90, dtype=torch.float16)
        for spec in self._compiled_matmul_specs(lambda a, b: a @ b, x, w):
            masks = {str(dim): m for dim, m in spec.coordinate_masking.items()}
            self.assertEqual(masks, {"out": [[90, 38]], "in": [[100, 28]]})
            self.assertEqual(spec.constants["samv-maskvalue"], 0.0)

    def test_unaligned_k_is_masked(self):
        # The activation's K padding lanes hold whatever its producer left
        # there; against the kernel's zero-padded K rows, inf * 0 = NaN.
        # Only strict mode assumes that garbage can be non-finite: otherwise
        # track_padding_value takes it as finite, 0 * finite = 0, and K needs
        # no mask.
        x = torch.randn(64, 32, dtype=torch.float16)
        w = torch.randn(32, 64, dtype=torch.float16)
        with patch("torch_spyre._inductor.config.padding_strict_mode", True):
            specs = self._compiled_matmul_specs(lambda a, b: a @ b, x, w)
        for spec in specs:
            (dim,) = spec.coordinate_masking
            self.assertEqual(str(dim), "in")
            self.assertEqual(spec.iteration_space[dim], 64)
            self.assertEqual(spec.coordinate_masking[dim], [[32, 32]])
            self.assertEqual(spec.constants["samv-maskvalue"], 0.0)

    def test_aligned_n_is_not_masked(self):
        x = torch.randn(64, 128, dtype=torch.float16)
        w = torch.randn(128, 128, dtype=torch.float16)
        for spec in self._compiled_matmul_specs(lambda a, b: a @ b, x, w):
            self.assertEqual(spec.coordinate_masking, {})
            self.assertEqual(spec.masking_const_id, -1)


class TestStaggeredFp32Consumer(InductorTestCase):
    """An op that keeps the staggered arrangement iterates the whole stick pair.

    A widened FP32 value spans a pair of FP32 sticks per FP16 stick, so an op
    whose operands both carry the arrangement covers both sticks of the pair.
    """

    def test_staggered_output_covers_the_stick_pair(self):
        row, lane = sympy.symbols("c0 c1")
        coords = [sympy.floor(lane / 32), row, sympy.Mod(lane, 32)]
        iteration_space = {row: (sympy.Integer(4), 1), lane: (sympy.Integer(32), 1)}
        spec = OpSpec(
            op="identity",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[
                TensorArg(
                    is_input=is_input,
                    arg_index=arg_index,
                    device_dtype=DataFormats.IEEE_FP32,
                    device_size=[2, 4, 32],
                    device_coordinates=coords,
                    allocation={"hbm": address},
                    element_arrangement=ElementArrangement.DL16_TO_FP32,
                    stride_map=[32, 64, 1],
                )
                for arg_index, (is_input, address) in enumerate(
                    [(True, 0), (False, 0x100000)]
                )
            ],
            op_info={},
        )
        simplify_op_spec(spec)
        sdsc_spec, _ = parse_op_spec(spec)
        sizes = sorted(int(size) for size in sdsc_spec.iteration_space.values())
        self.assertEqual(sizes, [4, 64])


class TestStaggeredReductionGuard(InductorTestCase):
    """A sum over a staggered stick dim is refused unless it reads the live lanes.

    The guard admits an extent within 4 of a multiple of 64 (``r = extent % 64``,
    ``min(r, 64 - r) <= 4``), for both staggered arrangements (#4014).
    """

    @staticmethod
    def _validate(spec):
        check_staggered_stick_reduction(spec, stage="before_simplification")

    @staticmethod
    def _sum_spec(ea, extent):
        row, lane = sympy.symbols("c0 c1")
        # The stick coordinate of the input is the reduced var; the output keeps row
        # and holds one element of its stick.
        in_coords = [sympy.Integer(0), row, lane]
        out_coords = [sympy.Integer(0), row, sympy.Integer(0)]
        iteration_space = {row: (sympy.Integer(2), 1), lane: (sympy.Integer(extent), 1)}
        # A DL16_TO_FP32 operand is fp32 with 32 elements per stick. A FP32_TO_DL16
        # operand is fp16-backed with 64 per stick; both write groups hold 64.
        if ea == ElementArrangement.FP32_TO_DL16:
            dtype, stick = DataFormats.SEN169_FP16, 64
        else:
            dtype, stick = DataFormats.IEEE_FP32, 32
        return OpSpec(
            op="sum",
            is_reduction=True,
            iteration_space=iteration_space,
            args=[
                TensorArg(
                    is_input=True,
                    arg_index=0,
                    device_dtype=dtype,
                    device_size=[1, 2, stick],
                    device_coordinates=in_coords,
                    allocation={"hbm": 0},
                    element_arrangement=ea,
                ),
                TensorArg(
                    is_input=False,
                    arg_index=1,
                    device_dtype=DataFormats.IEEE_FP32,
                    device_size=[1, 2, 32],
                    device_coordinates=out_coords,
                    allocation={"hbm": 0x100000},
                ),
            ],
            op_info={},
        )

    def test_boundary_sizes(self):
        # 4 past a multiple of 64 and 4 short of one are admitted, 5 either way not.
        admitted = {1, 4, 60, 63, 64, 65, 68, 124, 128, 132}
        rejected = {5, 32, 59, 69, 100, 123, 855}
        for ea in (ElementArrangement.DL16_TO_FP32, ElementArrangement.FP32_TO_DL16):
            for extent in sorted(admitted | rejected):
                with self.subTest(ea=ea.name, extent=extent):
                    spec = self._sum_spec(ea, extent)
                    if extent in rejected:
                        with self.assertRaisesRegex(
                            OpSpecValidationError, "which holds them in groups of 64"
                        ):
                            self._validate(spec)
                    else:
                        self._validate(spec)

    def test_standard_input_is_not_checked(self):
        spec = self._sum_spec(ElementArrangement.STANDARD, 100)
        self._validate(spec)

    def test_reduction_off_the_stick_is_not_checked(self):
        # The stick var is kept by the output, so the stick dim is not reduced.
        spec = self._sum_spec(ElementArrangement.DL16_TO_FP32, 100)
        spec.args[-1].device_coordinates = [
            sympy.Integer(0),
            sympy.Symbol("c0"),
            sympy.Symbol("c1"),
        ]
        self._validate(spec)
