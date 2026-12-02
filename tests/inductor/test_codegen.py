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

import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import regex as re
import sympy
import torch
from torch._dynamo.exc import BackendCompilerFailed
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
    SymbolKind,
    _per_core_symbolic_dim_info,
    _symbolic_split_info,
    _tensor_has_symbolic_split,
    core_idx_to_slice_offset,
    generate_constant_info,
)
from torch_spyre._inductor.codegen import superdsc
from torch_spyre._inductor.codegen.superdsc import (
    _align_pool_dim_labels,
    _resolve_sdsc_size,
    compile_op_spec,
    parse_op_spec,
)
from torch_spyre._inductor.core_mapping import derive_operation_mapping
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.op_spec import OpSpec, TensorArg
from utils_inductor import expects_raise, mock_backend_compiler
from torch_spyre._inductor.spyre_kernel import simplify_op_spec
from torch_spyre._inductor.work_division import (
    _collect_symbol_metadata,
    _effective_size,
    _valid_divisor_basis,
    adjust_it_space_for_sticks,
)


def _total_core_split(source: str) -> int:
    """Return the product of split factors in the emitted ``iteration_space``.

    Co-optimization spreads the work division across several ``c`` dims rather
    than loading all cores onto ``c0``, so the total core usage is the product
    of the per-dim split factors (e.g. ``c0:(256, 2), c1:(128, 4), c2:(512, 4)``
    uses ``2 * 4 * 4 == 32`` cores).
    """
    match = re.search(r"iteration_space=\{([^}]*)\}", source)
    assert match, "no iteration_space found in emitted source"
    factors = [
        int(f) for f in re.findall(r"sympify\('\d+'\),\s*(\d+)\)", match.group(1))
    ]
    assert factors, f"no split factors found in {match.group(1)!r}"
    product = 1
    for f in factors:
        product *= f
    return product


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
        self.assertEqual(_total_core_split(source_codes[0]), config.sencores)

    @config.patch({"sencores": 64})
    @expects_raise
    def test_config_too_many_sencores(self):
        fn = torch.abs
        x = torch.randn((256, 128, 512)).to("spyre")

        with self.assertRaisesRegex(
            BackendCompilerFailed,
            "Spyre backend does not support: "
            "SENCORES must be between 1 and SENCORES_PHYSICAL, "
            "got SENCORES=64, SENCORES_PHYSICAL=32",
        ) as caught:
            comp_fn = torch.compile(fn)
            comp_fn(x)
        self.assertIsInstance(caught.exception.inner_exception, Unsupported)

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
        self.assertEqual(_total_core_split(source_codes[0]), config.sencores)

    @config.patch({"sencores": 32})
    def test_symbolic_batch_dim_pointwise_split(self):
        """Symbolic batch dim must split by ``granularity`` not ``max_size`` (#2287).

        ``[s, 128]`` fp16 with ``s in [64, 1024]`` (granularity = 64). The planner picks the largest
        divisor of granularity ≤ SENCORES = 32, so the batch dim absorbs all
        32 cores and the static stick dim gets split 1.
        """
        fn = torch.add
        x = torch.randn((1024, 128), dtype=torch.float16)
        y = torch.randn_like(x)
        torch._dynamo.mark_dynamic(x, 0, min=64, max=1024)
        torch._dynamo.mark_dynamic(y, 0, min=64, max=1024)
        # dynamic=True not needed: mark_dynamic already makes dim 0 symbolic.
        comp_fn = torch.compile(fn, dynamic=False)
        _, source_codes = run_and_get_code(comp_fn, x.to("spyre"), y.to("spyre"))
        # Iteration space embeds (size_expr, split). The symbolic batch dim's
        # split must equal SENCORES=32; the static stick dim's split must be 1.
        FileCheck().check("sdsc_fused_add").run(source_codes[0])
        # Co-optimization spreads the split across dims; the product of the
        # per-dim split factors must add up to the configured core count.
        self.assertEqual(_total_core_split(source_codes[0]), config.sencores)

    # ------------------------------------------------------------------
    # Unit tests for the symbolic-shape sidecar in work_division.py
    # ------------------------------------------------------------------

    @staticmethod
    def _mock_v(lower=None, upper=None, optimization_hint=None):
        """
        Mock V whose ShapeEnv reports the given lower / upper bounds.
        """
        shape_env = SimpleNamespace(
            bound_sympy=lambda _e: SimpleNamespace(lower=lower, upper=upper)
        )
        sizevars = SimpleNamespace(shape_env=shape_env)
        if optimization_hint is not None:
            sizevars.optimization_hint = lambda _e: optimization_hint
        return SimpleNamespace(graph=SimpleNamespace(sizevars=sizevars))

    def test_collect_symbol_metadata_opt_in(self):
        """
        User-marked dynamic dim (finite max) enters the metadata dict.
        """
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with (
                patch(
                    "torch_spyre._inductor.pass_utils.V",
                    self._mock_v(lower=sympy.Integer(2), upper=sympy.Integer(512)),
                ),
                # Pinned at the old default: the test checks the divisor pick,
                # not the current max_buckets default.
                config.patch(max_buckets=32),
            ):
                result = _collect_symbol_metadata({s0: s0})
        # max comes straight from the ShapeEnv upper bound;
        # granularity is the smallest divisor of 512 with d >= 4 and
        # 512/d <= 32 (the pinned cap), which is 16.
        self.assertEqual(result, {s0: (512, 16)})

    def test_collect_symbol_metadata_auto_dynamic_skipped(self):
        """
        Dynamo-promoted symbols (no finite max) are skipped, not assigned.
        """
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        with patch(
            "torch_spyre._inductor.pass_utils.V",
            self._mock_v(
                lower=sympy.Integer(2), upper=sympy.oo, optimization_hint=1024
            ),
        ):
            self.assertEqual(_collect_symbol_metadata({s0: s0}), {})

    def test_dispatch_helpers_symbolic_vs_concrete(self):
        """
        ``_effective_size`` and ``_valid_divisor_basis`` dispatch on ``v in meta``.
        """
        s0 = sympy.Symbol("s0")
        it_space = {s0: sympy.Integer(128)}
        meta = {s0: (512, 16)}
        # In meta: use the (max, granularity) tuple.
        self.assertEqual(_effective_size(s0, it_space, meta), 512)
        self.assertEqual(_valid_divisor_basis(s0, it_space, meta), 16)
        # Not in meta: fall through to concretize_expr(it_space[v]).
        self.assertEqual(_effective_size(s0, it_space, meta={}), 128)
        self.assertEqual(_valid_divisor_basis(s0, it_space, meta={}), 128)

    def test_symbolic_stick_dim_raises_unsupported(self):
        """
        A symbolic dim that lands on a tensor's stick coord is rejected.
        This is a follow up work.
        """
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        # Minimal TensorDep stand-in: the function only reads
        # device_coords[-1], dep.name, and layout.device_layout.elems_per_stick().
        fake_td = SimpleNamespace(
            dep=SimpleNamespace(name="fake_buf"),
            layout=SimpleNamespace(
                device_layout=SimpleNamespace(elems_per_stick=lambda: 64)
            ),
            device_coords=[s0],
        )
        with self.assertRaises(Unsupported) as cm:
            adjust_it_space_for_sticks(
                {s0: sympy.Integer(128)}, [fake_td], {s0: (512, 64)}
            )
        self.assertIn("symbolic stick dim", str(cm.exception))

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


@pytest.mark.parametrize(
    "logical,mode,expected",
    [
        (8, "dense", tuple(range(8))),
        (8, "clamshell", (28, 29, 30, 31, 0, 1, 2, 3)),
        (24, "clamshell", tuple(range(20, 32)) + tuple(range(12))),
        (9, "clamshell", (28, 29, 30, 31, 0, 1, 2, 3, 4)),
        (32, "clamshell", tuple(range(32))),
    ],
    ids=[
        "dense-eight",
        "clamshell-eight",
        "clamshell-twenty-four",
        "clamshell-nine",
        "clamshell-full",
    ],
)
def test_sdsc_dispatch_respects_physical_core_placement(logical, mode, expected):
    row, lane = sympy.symbols("row lane")
    space = {row: (sympy.Integer(logical), logical), lane: (sympy.Integer(64), 1)}
    coordinates = [sympy.Integer(0), row, lane]
    spec = OpSpec(
        "add",
        False,
        space,
        [
            TensorArg(
                True,
                0,
                DataFormats.SEN169_FP16,
                [1, logical, 64],
                coordinates,
                {"hbm": 0},
            ),
            TensorArg(
                True,
                1,
                DataFormats.SEN169_FP16,
                [1, logical, 64],
                coordinates,
                {"hbm": 4096},
            ),
            TensorArg(
                False,
                2,
                DataFormats.SEN169_FP16,
                [1, logical, 64],
                coordinates,
                {"hbm": 8192},
            ),
        ],
        {},
        core_id_to_work_slice=derive_operation_mapping(space),
    )
    with config.patch(sencores=logical, sencores_physical=32, core_placement_mode=mode):
        placement = superdsc._core_placement(logical)
        assert placement.physical_ids == expected
        payload, *_ = compile_op_spec(0, spec, [])
    root = next(iter(payload.values()))
    assert root["coreFoldProp_"]["factor_"] == placement.physical_span
    assert root["numCoresUsed_"] == placement.physical_span
    assert next(iter(root["dscs_"][0].values()))["numCoresUsed_"] == logical
    assert set(root["coreIdToDsc_"]) == {str(core) for core in placement.active_ids}
    assert len(root["coreIdToWkSlice_"]) == logical
    for logical_id, physical in enumerate(expected):
        assert root["coreIdToWkSlice_"][str(physical)]["mb"] == logical_id
    output_arg = next(iter(root["dscs_"][0].values()))["scheduleTree_"][-1]
    addresses = output_arg["startAddressCoreCorelet_"]["data_"]
    assert output_arg["isStartAddrSymbolic_"] == 1
    assert len(addresses) == placement.physical_span
    assert (
        len({addresses[f"[{physical}, 0, 0]"] for physical in placement.active_ids})
        == logical
    )


@pytest.mark.parametrize(
    "logical,physical,mode",
    [(8, 4, "clamshell"), (8, 0, "dense"), (8, 33, "clamshell")],
    ids=["too-few-physical", "empty-card", "card-overflow"],
)
def test_sdsc_rejects_noninjective_or_out_of_range_placement(logical, physical, mode):
    row, lane = sympy.symbols("row lane")
    space = {row: (sympy.Integer(logical), logical), lane: (sympy.Integer(64), 1)}
    coordinates = [sympy.Integer(0), row, lane]
    spec = OpSpec(
        "neg",
        False,
        space,
        [
            TensorArg(
                True,
                0,
                DataFormats.SEN169_FP16,
                [1, logical, 64],
                coordinates,
                {"hbm": 0},
            ),
            TensorArg(
                False,
                1,
                DataFormats.SEN169_FP16,
                [1, logical, 64],
                coordinates,
                {"hbm": 4096},
            ),
        ],
        {},
        core_id_to_work_slice=derive_operation_mapping(space),
    )
    with (
        config.patch(
            sencores=logical, sencores_physical=physical, core_placement_mode=mode
        ),
        pytest.raises(ValueError),
    ):
        compile_op_spec(0, spec, [])


def test_non_unified_shards_stay_on_matching_dense_cores_with_clamshell_enabled():
    row, lane = sympy.symbols("row lane")
    space = {row: (sympy.Integer(8), 8), lane: (sympy.Integer(64), 1)}
    coords = [sympy.Integer(0), row, lane]
    args = [
        TensorArg(
            is_input,
            index,
            DataFormats.SEN169_FP16,
            [1, 8, 64],
            # The codegen guard requires each non-unified arg to record its
            # shard dim; this split is row (mb) divided 8 ways.
            coords,
            {"hbm": 0},
            non_unified_shard_bytes=128,
            non_unified_shard_dim=row,
        )
        for is_input, index in ((True, 0), (True, 1), (False, 2))
    ]
    spec = OpSpec(
        "add",
        False,
        space,
        args,
        {},
        core_id_to_work_slice=derive_operation_mapping(space),
    )
    with config.patch(
        sencores=8, sencores_physical=32, core_placement_mode="clamshell"
    ):
        payload, *_ = compile_op_spec(0, spec, [])
    root = next(iter(payload.values()))
    assert root["coreFoldProp_"]["factor_"] == 8
    assert root["numCoresUsed_"] == 8
    assert set(root["coreIdToDsc_"]) == {str(core) for core in range(8)}
    assert [root["coreIdToWkSlice_"][str(core)]["mb"] for core in range(8)] == list(
        range(8)
    )
    nodes = next(iter(root["dscs_"][0].values()))["scheduleTree_"]
    assert len(nodes) == 3
    for node in nodes:
        assert node["nonUnifiedAllocInHBM_"] is True
        assert set(node["startAddressCoreCorelet_"]["data_"]) == {
            f"[{core}, 0, 0]" for core in range(8)
        }


@pytest.mark.parametrize(
    "k_splits,mode",
    [
        (32, "dense"),
        (32, "clamshell"),
        (30, "clamshell"),
        (24, "clamshell"),
        (8, "clamshell"),
        (2, "clamshell"),
    ],
)
def test_split_k_physical_chains_preserve_logical_slice_order(k_splits, mode):
    row, column, reduction = sympy.symbols("row column reduction")
    row_splits = 32 // k_splits
    space = {
        row: (sympy.Integer(512), row_splits),
        column: (sympy.Integer(128), 1),
        reduction: (sympy.Integer(2048), k_splits),
    }
    spec = OpSpec(
        "batchmatmul",
        True,
        space,
        [
            TensorArg(
                True,
                0,
                DataFormats.SEN169_FP16,
                [32, 512, 64],
                [sympy.floor(reduction / 64), row, sympy.Mod(reduction, 64)],
                {"hbm": 0},
            ),
            TensorArg(
                True,
                1,
                DataFormats.SEN169_FP16,
                [2, 2048, 64],
                [sympy.floor(column / 64), reduction, sympy.Mod(column, 64)],
                {"hbm": 1},
            ),
            TensorArg(
                False,
                2,
                DataFormats.SEN169_FP16,
                [2, 512, 64],
                [sympy.floor(column / 64), row, sympy.Mod(column, 64)],
                {"hbm": 2},
            ),
        ],
        {},
        core_id_to_work_slice=derive_operation_mapping(space, contiguous_dim=reduction),
    )
    with config.patch(sencores=32, sencores_physical=32, core_placement_mode=mode):
        placement = superdsc._core_placement(k_splits * row_splits)
        payload, *_ = compile_op_spec(0, spec, [])
        root = next(iter(payload.values()))
        assert set(root["coreIdToDsc_"]) == {str(core) for core in placement.active_ids}
        for group in range(row_splits):
            for k_slice in range(k_splits):
                logical = group * k_splits + k_slice
                physical = str(placement.physical_ids[logical])
                assert root["coreIdToWkSlice_"][physical]["in"] == k_slice
                assert root["coreIdToWkSlice_"][physical]["mb"] == group


class TestResolveSdscSize(InductorTestCase):
    """Unit tests for superdsc._resolve_sdsc_size."""

    def test_concrete_sympy_integer(self):
        self.assertEqual(_resolve_sdsc_size(sympy.Integer(256), {}), 256)

    def test_concrete_python_int(self):
        self.assertEqual(_resolve_sdsc_size(128, {}), 128)

    def test_symbolic_in_bounds_returns_max(self):
        # bounds carries (max, granularity); index [0] is max.
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        self.assertEqual(_resolve_sdsc_size(s0, {"s0": (1024, 64)}), 1024)

    def test_symbolic_not_in_bounds_uses_guarding_hint(self):
        # Symbol absent from bounds → _concretize_for_sdsc → guarding_hint_or_throw.
        # The SDSC/DeepTools boundary is correctness-critical, so it must resolve
        # the *true* concrete size (guarding_hint_or_throw), not an optimization
        # heuristic that could silently emit a fallback (e.g. sys.maxsize).
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        sizevars = SimpleNamespace(guarding_hint_or_throw=lambda _: 128)
        mock_v = SimpleNamespace(graph=SimpleNamespace(sizevars=sizevars))
        with patch("torch_spyre._inductor.codegen.superdsc.V", mock_v):
            self.assertEqual(_resolve_sdsc_size(s0, {}), 128)

    def test_symbolic_not_in_bounds_raises_on_unbacked(self):
        # An unbacked symbol at the SDSC boundary must fail loudly rather than
        # produce a bogus concrete size, so guarding_hint_or_throw's raise
        # propagates out of _concretize_for_sdsc.
        s0 = sympy.Symbol("s0", integer=True, positive=True)

        def _raise(_e):
            raise RuntimeError("unbacked symbol at SDSC boundary")

        sizevars = SimpleNamespace(guarding_hint_or_throw=_raise)
        mock_v = SimpleNamespace(graph=SimpleNamespace(sizevars=sizevars))
        with patch("torch_spyre._inductor.codegen.superdsc.V", mock_v):
            with self.assertRaises(RuntimeError):
                _resolve_sdsc_size(s0, {})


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


class TestSymbolKindDimension(InductorTestCase):
    """Unit tests for the dimension variant added to compute_ops.SymbolKind."""

    def test_factory_sets_all_fields(self):
        sk = SymbolKind.dimension(granularity=64, max_value=1024, pytorch_sym="s0")
        self.assertEqual(sk.kind, "dimension")
        self.assertEqual(sk.granularity, 64)
        self.assertEqual(sk.max_value, 1024)
        self.assertEqual(sk.pytorch_sym, "s0")

    def test_is_dimension_true(self):
        sk = SymbolKind.dimension(granularity=64, max_value=1024, pytorch_sym="s0")
        self.assertTrue(sk.is_dimension)

    def test_address_fields_are_sentinels(self):
        # Address-specific fields must not be set by the dimension factory so
        # they don't collide with kernel/pool symbol-table entries.
        sk = SymbolKind.dimension(granularity=64, max_value=1024, pytorch_sym="s0")
        self.assertEqual(sk.arg_index, -1)
        self.assertEqual(sk.base_sym_idx, -1)
        self.assertEqual(sk.offset, 0)

    def test_kernel_is_not_dimension(self):
        self.assertFalse(SymbolKind.kernel(arg_index=0).is_dimension)

    def test_pool_is_not_dimension(self):
        self.assertFalse(SymbolKind.pool().is_dimension)


class TestPerCoreSymbolicDimInfo(InductorTestCase):
    """Unit tests for compute_ops._per_core_symbolic_dim_info."""

    def test_no_symbolic_dims_returns_empty(self):
        self.assertEqual(_per_core_symbolic_dim_info({}, {}), {})

    def test_single_dim_no_split(self):
        # work_slices == 1 means undivided: maxSize_/granularity_ pass through.
        symbolic_dims = {"c0": ("s0", 64, 1024)}
        work_slices = {sympy.Symbol("c0"): 1}
        self.assertEqual(
            _per_core_symbolic_dim_info(symbolic_dims, work_slices),
            {"c0": {"maxSize_": 1024, "granularity_": 64}},
        )

    def test_single_dim_split_across_cores(self):
        symbolic_dims = {"c0": ("s0", 64, 1024)}
        work_slices = {sympy.Symbol("c0"): 4}
        self.assertEqual(
            _per_core_symbolic_dim_info(symbolic_dims, work_slices),
            {"c0": {"maxSize_": 256, "granularity_": 16}},
        )

    def test_granularity_floors_at_one(self):
        # granularity // wk_slices would floor to 0; result must clamp to 1
        # so the runtime never sees a zero batch-size granularity.
        symbolic_dims = {"c0": ("s0", 1, 1024)}
        work_slices = {sympy.Symbol("c0"): 4}
        result = _per_core_symbolic_dim_info(symbolic_dims, work_slices)
        self.assertEqual(result["c0"], {"maxSize_": 256, "granularity_": 1})

    def test_multiple_symbolic_dims_independent(self):
        symbolic_dims = {
            "c0": ("s0", 64, 1024),
            "c1": ("s1", 32, 512),
        }
        work_slices = {
            sympy.Symbol("c0"): 4,
            sympy.Symbol("c1"): 2,
        }
        self.assertEqual(
            _per_core_symbolic_dim_info(symbolic_dims, work_slices),
            {
                "c0": {"maxSize_": 256, "granularity_": 16},
                "c1": {"maxSize_": 256, "granularity_": 16},
            },
        )


class TestSdscJsonSymbolicDimSmoke(InductorTestCase):
    """Smoke test: a symbolic iteration-space dim survives end-to-end through
    compile_op_spec (parse_op_spec + generate_sdsc) into the emitted SDSC
    JSON's dimToSymbolMapping_ / symbolicDimInfo_ fields.

    Fixture uses a [512, 256] fp16 stick-layout tensor with the row dim
    made symbolic. Because _resolve_sdsc_size resolves a symbolic dim to
    its declared max (512), every downstream computation (padding,
    stick-dim detection, core slicing) runs identically to the equivalent
    concrete case -- only the symbolic_dims side-channel asserted on here
    differs.
    """

    _DEVICE_SIZE = [4, 512, 64]
    _HBM_BASE = 0x400000000

    def _make_symbolic_op_spec(self) -> OpSpec:
        c_row, c_col = sympy.Symbol("c_row"), sympy.Symbol("c_col")
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        coords = [c_col // 64, c_row, sympy.Mod(c_col, 64)]

        def _tensor_arg(is_input, arg_index, hbm_base):
            return TensorArg(
                is_input=is_input,
                arg_index=arg_index,
                device_dtype=DataFormats.SEN169_FP16,
                device_size=list(self._DEVICE_SIZE),
                device_coordinates=coords,
                allocation={"hbm": hbm_base},
            )

        iteration_space = {
            c_row: (s0, 1),
            c_col: (sympy.Integer(256), 1),
        }
        return OpSpec(
            op="add",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[
                _tensor_arg(True, 0, self._HBM_BASE),
                _tensor_arg(True, 1, self._HBM_BASE + 0x1000),
                _tensor_arg(False, 2, self._HBM_BASE + 0x100000000),
            ],
            op_info={},
            symbolic_dim_bounds={"s0": (512, 64)},  # (max, granularity)
        )

    def test_symbolic_dim_fields_in_sdsc_json(self):
        op_spec = self._make_symbolic_op_spec()
        sdsc_json, _, _, _ = compile_op_spec(idx=0, op_spec=op_spec, symbols=[])

        top = next(iter(sdsc_json.values()))
        dsc = next(iter(top["dscs_"][0].values()))

        # "s0" is registered as dim-symbol id -1 and bound to the SDSC "mb"
        # dim (c_row maps to the first non-output dim label for a 2-dim op).
        self.assertEqual(dsc["dimToSymbolMapping_"], {"mb": [-1]})

        for stage in ("ss_", "el_"):
            sym_info = dsc["dataStageParam_"]["0"][stage]["symbolicDimInfo_"]
            self.assertEqual(sym_info, {"mb": {"maxSize_": 512, "granularity_": 64}})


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


class TestSymbolKindKernelDerivedSymbolic(InductorTestCase):
    """Unit tests for the kernel_derived_symbolic variant of SymbolKind, added
    for per-core symbolic start addresses.

    This is the SDSC-JSON marker only: is_derived_symbolic gates the SDSC
    per-core registration. is_derived stays False so the existing bundle
    kernel_derived addi branch does not match it (the real per-core arith
    formula is a separate later PR).
    """

    def test_factory_sets_all_fields(self):
        sk = SymbolKind.kernel_derived_symbolic(
            arg_index=2,
            core_idx=5,
            split_count=8,
            base_sym_idx=3,
            pytorch_sym="s0",
        )
        self.assertEqual(sk.kind, "kernel_derived_symbolic")
        self.assertEqual(sk.arg_index, 2)
        self.assertEqual(sk.core_idx, 5)
        self.assertEqual(sk.split_count, 8)
        self.assertEqual(sk.base_sym_idx, 3)
        self.assertEqual(sk.pytorch_sym, "s0")

    def test_no_stride_stored_on_marker(self):
        # This PR only tags the symbolic split; no per-element stride is
        # computed here (that is the bundle-arm follow-up), so offset stays at
        # its default sentinel.
        sk = SymbolKind.kernel_derived_symbolic(
            arg_index=0,
            core_idx=1,
            split_count=4,
            base_sym_idx=0,
            pytorch_sym="s0",
        )
        self.assertEqual(sk.offset, 0)

    def test_is_derived_symbolic_true(self):
        sk = SymbolKind.kernel_derived_symbolic(
            arg_index=0,
            core_idx=1,
            split_count=4,
            base_sym_idx=0,
            pytorch_sym="s0",
        )
        self.assertTrue(sk.is_derived_symbolic)

    def test_is_derived_strict_check(self):
        # is_derived must be False so the existing bundle.py arith.addi branch
        # (which matches kernel_derived) does not pick up this variant.
        sk = SymbolKind.kernel_derived_symbolic(
            arg_index=0,
            core_idx=1,
            split_count=4,
            base_sym_idx=0,
            pytorch_sym="s0",
        )
        self.assertFalse(sk.is_derived)
        self.assertFalse(sk.is_pool)
        self.assertFalse(sk.is_dimension)

    def test_kernel_derived_is_distinguishable(self):
        # kernel_derived and kernel_derived_symbolic share base_sym_idx
        # semantics but must be distinguishable by the codegen.
        concrete = SymbolKind.kernel_derived(base_sym_idx=0, offset=128, arg_index=0)
        self.assertFalse(concrete.is_derived_symbolic)
        self.assertTrue(concrete.is_derived)


class TestSymbolicSplitPredicates(InductorTestCase):
    """Unit tests for _symbolic_split_info and _tensor_has_symbolic_split.

    The predicates decide whether a tensor's core split lands on a symbolic
    dim, which is what gates per-core symbolic address emission in
    generate_sdsc. Lightweight stubs avoid the full TensorArg / SDSCSpec
    construction path.
    """

    _SYMBOLIC_DIMS_MB = {"mb": ("s0", 64, 1024)}
    _MB_SYM = sympy.Symbol("mb")
    _OUT_SYM = sympy.Symbol("out")

    @staticmethod
    def _stub_tensor(arg_index, scales, strides):
        return SimpleNamespace(
            arg_index=arg_index,
            scales=scales,
            strides=strides,
        )

    def test_symbolic_split_returns_info(self):
        # mb is symbolic and split across 8 cores; the tensor uses it.
        tensor = self._stub_tensor(
            arg_index=0,
            scales={self._MB_SYM: 1, self._OUT_SYM: 1},
            strides={self._MB_SYM: 256, self._OUT_SYM: 1},
        )
        work_slices = {self._MB_SYM: 8, self._OUT_SYM: 1}
        info = _symbolic_split_info(tensor, work_slices, self._SYMBOLIC_DIMS_MB)
        self.assertEqual(info, ("mb", 8, "s0"))
        self.assertTrue(
            _tensor_has_symbolic_split(tensor, work_slices, self._SYMBOLIC_DIMS_MB)
        )

    def test_symbolic_dim_not_split_returns_none(self):
        # mb is symbolic but work_slices == 1, so it is not actually split.
        tensor = self._stub_tensor(
            arg_index=0,
            scales={self._MB_SYM: 1, self._OUT_SYM: 1},
            strides={self._MB_SYM: 256, self._OUT_SYM: 1},
        )
        work_slices = {self._MB_SYM: 1, self._OUT_SYM: 8}
        self.assertIsNone(
            _symbolic_split_info(tensor, work_slices, self._SYMBOLIC_DIMS_MB)
        )
        self.assertFalse(
            _tensor_has_symbolic_split(tensor, work_slices, self._SYMBOLIC_DIMS_MB)
        )

    def test_no_symbolic_dims_returns_none(self):
        tensor = self._stub_tensor(
            arg_index=0,
            scales={self._MB_SYM: 1, self._OUT_SYM: 1},
            strides={self._MB_SYM: 256, self._OUT_SYM: 1},
        )
        work_slices = {self._MB_SYM: 8, self._OUT_SYM: 1}
        self.assertIsNone(_symbolic_split_info(tensor, work_slices, {}))

    def test_pool_tensor_skipped(self):
        # Pool tensors have arg_index < 0 and no kernel base to derive from, so
        # the predicate skips them even when a symbolic dim is split.
        tensor = self._stub_tensor(
            arg_index=-1,
            scales={self._MB_SYM: 1, self._OUT_SYM: 1},
            strides={self._MB_SYM: 256, self._OUT_SYM: 1},
        )
        work_slices = {self._MB_SYM: 8, self._OUT_SYM: 1}
        self.assertIsNone(
            _symbolic_split_info(tensor, work_slices, self._SYMBOLIC_DIMS_MB)
        )

    def test_reduced_or_broadcast_dim_skipped(self):
        # scales <= 0 means the tensor reduces along or broadcasts against this
        # dim, so its per-core address does not depend on the symbolic value.
        tensor = self._stub_tensor(
            arg_index=0,
            scales={self._MB_SYM: -1, self._OUT_SYM: 1},
            strides={self._MB_SYM: 0, self._OUT_SYM: 1},
        )
        work_slices = {self._MB_SYM: 8, self._OUT_SYM: 1}
        self.assertIsNone(
            _symbolic_split_info(tensor, work_slices, self._SYMBOLIC_DIMS_MB)
        )


class TestGenerateSdscSymbolicPerCoreAddresses(InductorTestCase):
    """End-to-end at the SDSC-JSON layer: a symbolic-batch add with a per-core
    split emits kernel_derived_symbolic per-core addresses.

    Fixture mirrors TestSdscJsonSymbolicDimSmoke but with work_slices that
    actually split the symbolic dim across 8 cores (s0 max=512, granularity=64).
    This asserts on the SDSC JSON only. The real per-core arith formula and its
    symbolDefinitions_ content are a separate later PR, so symbolDefinitions_
    stays empty here.
    """

    _DEVICE_SIZE = [4, 512, 64]
    _HBM_BASE = 0x400000000
    _NUM_CORES = 8

    def _make_symbolic_op_spec(self) -> OpSpec:
        c_row, c_col = sympy.Symbol("c_row"), sympy.Symbol("c_col")
        s0 = sympy.Symbol("s0", integer=True, positive=True)
        coords = [c_col // 64, c_row, sympy.Mod(c_col, 64)]

        def _tensor_arg(is_input, arg_index, hbm_base):
            return TensorArg(
                is_input=is_input,
                arg_index=arg_index,
                device_dtype=DataFormats.SEN169_FP16,
                device_size=list(self._DEVICE_SIZE),
                device_coordinates=coords,
                allocation={"hbm": hbm_base},
            )

        iteration_space = {
            c_row: (s0, self._NUM_CORES),
            c_col: (sympy.Integer(256), 1),
        }
        return OpSpec(
            op="add",
            is_reduction=False,
            iteration_space=iteration_space,
            core_id_to_work_slice=derive_operation_mapping(iteration_space),
            args=[
                _tensor_arg(True, 0, self._HBM_BASE),
                _tensor_arg(True, 1, self._HBM_BASE + 0x1000),
                _tensor_arg(False, 2, self._HBM_BASE + 0x100000000),
            ],
            op_info={},
            symbolic_dim_bounds={"s0": (512, 64)},
        )

    def test_per_core_symbolic_addresses_emitted(self):
        op_spec = self._make_symbolic_op_spec()
        sdsc_json, _, _, symbol_kinds = compile_op_spec(
            idx=0, op_spec=op_spec, symbols=[]
        )

        top = next(iter(sdsc_json.values()))
        dsc = next(iter(top["dscs_"][0].values()))

        # The dim symbol s0 -> mb is still bound the same way; this change
        # layers per-core symbols on top of the dim mapping.
        self.assertEqual(dsc["dimToSymbolMapping_"], {"mb": [-1]})

        # Every HBM tensor's allocate node carries the symbolic-address flag and
        # a full per-core data_ map whose c>0 values are symbol id strings.
        hbm_allocate_nodes = [
            node
            for node in dsc["scheduleTree_"]
            if node.get("nodeType_") == "allocate" and node.get("component_") == "hbm"
        ]
        self.assertEqual(len(hbm_allocate_nodes), 3)

        per_core_symbol_ids: list[int] = []
        for node in hbm_allocate_nodes:
            self.assertEqual(node["isStartAddrSymbolic_"], 1)
            data = node["startAddressCoreCorelet_"]["data_"]
            self.assertEqual(len(data), self._NUM_CORES)
            for c in range(self._NUM_CORES):
                key = f"[{c}, 0, 0]"
                self.assertIn(key, data)
                value = int(data[key])
                # c>0 must be a negative symbol id: a positive value would mean
                # the per-core symbolic path did not fire for that core.
                if c > 0:
                    self.assertLess(value, 0)
                    per_core_symbol_ids.append(value)

        # The dim-symbol id (-1) must not collide with any per-core address id.
        self.assertNotIn(-1, per_core_symbol_ids)

        # symbol_kinds carries the dim kinds followed by the address kinds.
        # Exactly 3 HBM tensors * (NUM_CORES - 1) symbolic per-core addresses.
        symbolic_kinds = [sk for sk in symbol_kinds if sk.is_derived_symbolic]
        self.assertEqual(len(symbolic_kinds), 3 * (self._NUM_CORES - 1))
        for sk in symbolic_kinds:
            self.assertEqual(sk.split_count, self._NUM_CORES)
            self.assertEqual(sk.pytorch_sym, "s0")
            self.assertGreaterEqual(sk.core_idx, 1)

        # This PR only tags the symbolic split; no per-element stride is stored
        # on the marker (that is the bundle-arm follow-up), so offset stays at
        # its default sentinel for every symbolic per-core symbol.
        for sk in symbolic_kinds:
            self.assertEqual(sk.offset, 0)

        # SDSC-only change: the real per-core arith formula is a later PR, so
        # symbolDefinitions_ stays empty.
        self.assertEqual(top["symbolDefinitions_"], {})

    def test_dim_symbol_ids_lower_magnitude_than_address_ids(self):
        # Dim symbols must occupy the smallest-magnitude (closest to zero) ids
        # in the SDSC's local range, before any address symbol. A future change
        # that inverts this would silently shift bundle.mlir operand positions.
        op_spec = self._make_symbolic_op_spec()
        _, _, _, symbol_kinds = compile_op_spec(idx=0, op_spec=op_spec, symbols=[])
        first_address = next(
            i for i, sk in enumerate(symbol_kinds) if not sk.is_dimension
        )
        # All dimension kinds come before any address kind.
        for sk in symbol_kinds[:first_address]:
            self.assertTrue(sk.is_dimension)
        for sk in symbol_kinds[first_address:]:
            self.assertFalse(sk.is_dimension)
        # And at least one symbolic per-core address was registered.
        self.assertTrue(
            any(sk.is_derived_symbolic for sk in symbol_kinds[first_address:])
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
    """A matmul masks the pure-padding lanes of one padded dim with 0.

    The masked dim is N (iterated by the output and the kernel but not the
    activation) or, failing that, K (iterated by both inputs but not the
    output). The mask covers the lanes past the dim's logical extent.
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

    def _assert_masks_columns(self, spec, n: int, padded_n: int):
        (dim,) = spec.coordinate_masking
        self.assertEqual(str(dim), "out")
        self.assertEqual(spec.iteration_space[dim], padded_n)
        self.assertEqual(spec.coordinate_masking[dim], [[n, padded_n - n]])
        constants = list(spec.constants)
        self.assertEqual(constants[spec.masking_const_id], "samv-maskvalue")
        self.assertEqual(spec.constants["samv-maskvalue"], 0.0)

    def test_unaligned_n_is_masked(self):
        x = torch.randn(64, 128, dtype=torch.float16)
        w = torch.randn(128, 100, dtype=torch.float16)
        for spec in self._compiled_matmul_specs(lambda a, b: a @ b, x, w):
            self._assert_masks_columns(spec, 100, 128)

    def test_batched_unaligned_n_and_k_masks_only_n(self):
        # The backend masks one dim at a time; N wins over K.
        x = torch.randn(3, 64, 100, dtype=torch.float16)
        w = torch.randn(3, 100, 100, dtype=torch.float16)
        for spec in self._compiled_matmul_specs(lambda a, b: a @ b, x, w):
            self._assert_masks_columns(spec, 100, 128)

    def test_unaligned_k_is_masked(self):
        # The activation's K padding lanes hold whatever its producer left
        # there; against the kernel's zero-padded K rows, inf * 0 = NaN.
        x = torch.randn(64, 32, dtype=torch.float16)
        w = torch.randn(32, 64, dtype=torch.float16)
        for spec in self._compiled_matmul_specs(lambda a, b: a @ b, x, w):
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

    def test_symbolic_n_is_not_masked(self):
        # The iteration space holds a symbolic dim's maximum, so a mask built
        # from it would not match the runtime extent.
        mb, n, k = sympy.symbols("mb out in")
        args = [
            SimpleNamespace(scales={mb: 1, k: 1}),
            SimpleNamespace(scales={k: 1, n: 1}),
            SimpleNamespace(scales={mb: 1, n: 1}),
        ]
        it_space = {mb: 64, n: 128, k: 128}
        mask = superdsc._get_coordinate_mask(
            it_space, args[-1], {n: 28}, "batchmatmul", args[:-1]
        )
        self.assertEqual(mask, {n: [[100, 28]]})
        mask = superdsc._get_coordinate_mask(
            it_space,
            args[-1],
            {n: 28},
            "batchmatmul",
            args[:-1],
            symbolic_dim_names={"out"},
        )
        self.assertEqual(mask, {})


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
