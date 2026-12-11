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

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import replace
import collections
import json
import logging
import logging.handlers
import math
import regex as re
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch as mock_patch

import pytest
import sympy
from sympy import Eq, floor, Integer, Mod, Piecewise, Symbol
import torch
import torch.fx.traceback
from torch.fx.graph_module import GraphModule
from torch._decomp import get_decompositions
from torch._dynamo.test_case import (
    TestCase as DynamoTestCase,
)
from torch._functorch.aot_autograd import aot_module_simplified
from torch._functorch._aot_autograd.utils import make_boxed_func
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import NoneLayout
from torch._inductor.utils import run_and_get_code, InputType

from torch_spyre._inductor import config, spyre_hint
from torch_spyre._inductor.loop_queries import LoopProgram
import torch_spyre._inductor.core_mapping as core_mapping_module
import torch_spyre._inductor.pass_utils as pass_utils_module
import torch_spyre._inductor.scratchpad.lx_relayout as lx_relayout_module
import torch_spyre._inductor.scheduler as scheduler_module
import torch_spyre._inductor.work_division as _wd
import torch_spyre._inductor.wsr.propagate_named_dims as _pnd
from torch_spyre._inductor.wsr.for_each_tile import for_each_tile
from torch_spyre._C import DataFormats, SpyreTensorLayout
from torch_spyre._inductor.codegen.superdsc import compile_op_spec, parse_op_spec
from torch_spyre._inductor.constants import (
    BATCH_MATMUL_OP,
    IDENTITY_OP,
)
from torch_spyre._inductor.ir import FixedTiledLayout
from for_each_tile_fixtures import (
    carried_expert_sum_fn,
    carried_routed_expert_sum_fn,
)
from utils_inductor import (
    opspec_summaries,
    mock_backend_compiler,
    capture_backend_output_dirs,
)
from torch_spyre._inductor.scratchpad.lx_relayout import (
    LXRelayoutPlan,
    work_division_from_view,
)
from torch_spyre._inductor.core_mapping import CompletedReduction
from torch_spyre._inductor.op_spec import (
    LX_RELAYOUT_INFO_KEY,
    OpSpec,
    TensorArg,
    TensorWorkDivision,
    is_lx_relayout_identity,
)
from torch_spyre._inductor.pass_utils import PerCoreView
import torch_spyre._inductor.scratchpad.allocator as allocator_module
from torch_spyre._inductor.scratchpad.allocator import ScratchpadAllocator
from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
    FirstFitLayoutSolver,
)
from torch_spyre._inductor.scratchpad.greedy_solver import GreedyLayoutSolver
from torch_spyre._inductor.spyre_kernel import SpyreKernel, _iter_op_specs
from torch_spyre._inductor.scratchpad.plan_solver import LifetimeBoundBuffer
from torch_spyre._inductor.core_mapping import remap_work_division
from torch_spyre._inductor.spyre_kernel import simplify_op_spec

_LAUNCH_JOBPLAN = "torch_spyre.execution.kernel_runner.launch_jobplan"
_PREPARE_KERNEL = "torch_spyre.execution.kernel_runner.prepare_kernel"


_declare_tensor_dim = _pnd.declare_tensor_dim
_name_tensor_dims = _pnd.name_tensor_dims


@contextmanager
def _emitted_kernels():
    """Collect every kernel the backend emits during one compile."""

    kernels = []
    real_codegen = SpyreKernel.codegen_kernel

    def codegen_kernel(kernel):
        kernels.append(kernel)
        return real_codegen(kernel)

    with mock_patch.object(
        SpyreKernel, "codegen_kernel", side_effect=codegen_kernel, autospec=True
    ):
        yield kernels


_capture_backend_output_dirs = capture_backend_output_dirs


@contextmanager
def _captured_completed_reduction_routes():
    """Record every real call to derive_completed_reduction_routes
    (lx_relayout.py), without changing its behavior.

    Intercepts by rebinding the module-global name; lx_relayout.py's only
    call site, in collect_lx_relayout_plans, reaches the function through
    that same name. A caller that imports the function directly
    would bypass the patch silently -- route_calls would stay empty and
    _matching_completed_reduction_routes would raise, with no indication
    of why."""

    calls = []
    real = lx_relayout_module.derive_completed_reduction_routes

    def wrapped(source, destination, reduction_split):
        result = real(source, destination, reduction_split)
        calls.append((source, destination, reduction_split, result))
        return result

    with mock_patch.object(
        lx_relayout_module, "derive_completed_reduction_routes", wrapped
    ):
        yield calls


def _matching_completed_reduction_routes(route_calls, completed_producer_cores):
    """Pick the captured call(s) whose producer-core set matches the
    materialized plan, as a {producer_core: (reader_core, ...)} dict.

    collect_lx_relayout_plans can reach derive_completed_reduction_routes
    more than once per compile; if more than one captured call matches,
    they must agree rather than silently picking the first."""

    matches = [
        dict(result)
        for _, _, _, result in route_calls
        if tuple(core for core, _readers in result) == completed_producer_cores
    ]
    if not matches:
        captured = [
            tuple(core for core, _readers in result) for _, _, _, result in route_calls
        ]
        raise AssertionError(
            "no captured derive_completed_reduction_routes call's producer-core "
            f"set matches {completed_producer_cores}; captured sets: {captured}"
        )
    assert all(match == matches[0] for match in matches[1:]), (
        "captured derive_completed_reduction_routes calls disagree for "
        f"producer-core set {completed_producer_cores}: {matches}"
    )
    return matches[0]


def _assert_lx_only_relayout_kernels(kernels):
    """Exactly one LX-to-LX relayout copy was emitted -- read from the real
    OpSpecs instead of the removed dxp_standalone debug JSON payload
    (upstream #4984 / issue #4886).

    Selects via is_lx_relayout_identity (op_spec.py), the same
    planner-certified predicate superdsc uses to choose opfunc="shuffle".
    A match already implies both args are LX-only (TensorArg.allocation's
    hbm/lx/hbm_pool keys are mutually exclusive), so no separate "no HBM
    key" check is needed."""

    copies = [
        spec
        for kernel in kernels
        for spec in _iter_op_specs(kernel.op_specs)
        if spec.op == IDENTITY_OP
        and is_lx_relayout_identity(
            spec.op,
            spec.args,
            spec.op_info,
            completed_producer_cores=spec.completed_producer_cores,
        )
    ]
    assert len(copies) == 1, f"expected one LX relayout, found {len(copies)}"
    return copies[0]


class TestNamedWorkDivisionHint(InductorTestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        _pnd.reset()
        self.logger = logging.getLogger("spyre.inductor.work_division")
        self._original_level = self.logger.level
        self.logger.setLevel(logging.DEBUG)
        self.log_handler = logging.handlers.MemoryHandler(capacity=1000)
        self.log_handler.setLevel(logging.DEBUG)
        self.logger.addHandler(self.log_handler)

    def tearDown(self):
        self.logger.removeHandler(self.log_handler)
        self.logger.setLevel(self._original_level)
        _pnd.reset()
        torch._dynamo.reset()
        super().tearDown()

    def _logs(self) -> list[str]:
        self.log_handler.flush()
        return [self.log_handler.format(record) for record in self.log_handler.buffer]

    def _assert_user_hint_logged(self):
        logs = self._logs()
        self.assertTrue(
            any("user-hint" in msg for msg in logs),
            f"Expected user-hint work-division log, got: {logs}",
        )

    def _fake_op(self, loop_var_dims):
        from torch._inductor.ir import Pointwise

        ranges = {sym: 512 for sym in loop_var_dims}
        data = MagicMock(spec=Pointwise)
        data.ranges = ranges
        return SimpleNamespace(
            data=data,
            get_name=lambda: "fake_op",
            get_read_writes=lambda: SimpleNamespace(
                writes=[SimpleNamespace(ranges=ranges)], reads=[]
            ),
            work_div_loop_info=loop_var_dims,
        )

    def _fake_output_td(self, coord_vars):
        return SimpleNamespace(device_coords=[*coord_vars, Integer(0)])

    def _compile_partially_hinted_add(self) -> str:
        """Compile ``x + y`` over (B=8, M=128, N=64) with only B hinted.

        B and M are both free, splittable, non-stick dims (N is one fp16 stick),
        and ``work_div={"B": 2}`` uses 2 of ``sencores=8``. That separates the
        three outcomes: unpinned, the joint solve takes M:8 and leaves B whole;
        the whole-op pin commits B:2, M:1; a per-dim pin would commit B:2, M:4.
        """
        B, M, N = 8, 128, 64
        x = torch.randn(B, M, N, dtype=torch.float16).to("spyre")
        y = torch.randn(B, M, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("B", B)
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["B", "M", "N"])
        _name_tensor_dims(y, ["B", "M", "N"])

        def fn(x, y):
            with spyre_hint(work_div={"B": 2}):
                return x + y

        result, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), x, y)
        torch.testing.assert_close(result.cpu(), x.cpu() + y.cpu())
        self._assert_user_hint_logged()
        return source_codes[0]

    def test_resolve_work_div_hint_preserves_hint_order(self):
        h = Symbol("H")
        lq = Symbol("Lq")
        lk = Symbol("Lk")
        op = self._fake_op({h: ["H"], lq: ["Lq"], lk: ["Lk"]})

        with mock_patch(
            "torch_spyre._inductor.work_division.get_op_hints",
            return_value={1: {"work_div": {"H": 4, "Lk": 8, "Lq": 8}}},
        ):
            splits = _wd._resolve_work_div_hint(op, {h: 64, lq: 512, lk: 512})

        self.assertEqual(list(splits.items()), [(h, 4), (lk, 8), (lq, 8)])

    def test_resolve_work_div_hint_filters_to_op_dims(self):
        h = Symbol("H")
        lk = Symbol("Lk")

        def resolve(loop_var_dims, it_space):
            op = self._fake_op(loop_var_dims)
            with mock_patch(
                "torch_spyre._inductor.work_division.get_op_hints",
                return_value={1: {"work_div": {"H": 4, "Lq": 8, "Lk": 8}}},
            ):
                return _wd._resolve_work_div_hint(op, it_space)

        self.assertEqual(
            resolve({h: ["H"], lk: ["Lk"]}, {h: 64, lk: 512}),
            {h: 4, lk: 8},
        )
        self.assertEqual(resolve({lk: ["Lk"]}, {lk: 512}), {lk: 8})

    def test_apply_work_div_hint_prunes_splits_over_sencores(self):
        h = Symbol("H")
        lq = Symbol("Lq")
        lk = Symbol("Lk")
        op = self._fake_op({h: ["H"], lq: ["Lq"], lk: ["Lk"]})

        splits = _wd._apply_user_hint(
            op,
            {h: 4, lq: 8, lk: 8},
            {h: 64, lq: 512, lk: 512},
            self._fake_output_td([h, lq, lk]),
            max_cores=32,
        )

        self.assertEqual(splits, {h: 4, lq: 8})
        logs = self._logs()
        self.assertTrue(
            any(
                "skipping named dim(s)" in msg
                and "fake_op" in msg
                and "['Lk']" in msg
                and "(split=8)" in msg
                and "cores would be 256" in msg
                and "SENCORES=32" in msg
                for msg in logs
            ),
            f"Expected skipped split warning, got: {logs}",
        )

    def test_apply_work_div_hint_prunes_by_priority_order(self):
        h = Symbol("H")
        lq = Symbol("Lq")
        lk = Symbol("Lk")
        op = self._fake_op({h: ["H"], lq: ["Lq"], lk: ["Lk"]})

        splits = _wd._apply_user_hint(
            op,
            {h: 4, lk: 8, lq: 8},
            {h: 64, lq: 512, lk: 512},
            self._fake_output_td([h, lq, lk]),
            max_cores=32,
        )

        self.assertEqual(splits, {h: 4, lk: 8})
        logs = self._logs()
        self.assertTrue(
            any("skipping named dim(s) ['Lq'] (split=8)" in msg for msg in logs),
            f"Expected Lq skip warning, got: {logs}",
        )

    def test_apply_work_div_hint_invalid_split_value_raises_unit(self):
        h = Symbol("H")
        op = self._fake_op({h: ["H"]})

        with self.assertRaisesRegex(Exception, "must be positive"):
            _wd._apply_user_hint(
                op,
                {h: 0},
                {h: 64},
                self._fake_output_td([h]),
                max_cores=32,
            )

    def test_apply_work_div_hint_non_divisible_split_raises_unit(self):
        h = Symbol("H")
        lq = Symbol("Lq")
        op = self._fake_op({h: ["H"], lq: ["Lq"]})

        with self.assertRaisesRegex(Exception, "not evenly divisible"):
            _wd._apply_user_hint(
                op,
                {h: 4, lq: 7},
                {h: 64, lq: 512},
                self._fake_output_td([h, lq]),
                max_cores=32,
            )

    def test_apply_work_div_hint_prunes_before_divisibility_check_unit(self):
        h = Symbol("H")
        lq = Symbol("Lq")
        op = self._fake_op({h: ["H"], lq: ["Lq"]})

        splits = _wd._apply_user_hint(
            op,
            {h: 32, lq: 7},
            {h: 64, lq: 512},
            self._fake_output_td([h, lq]),
            max_cores=32,
        )

        self.assertEqual(splits, {h: 32})

    def test_apply_work_div_hint_multiple_accepted_reduction_splits_raise_unit(self):
        m = Symbol("M")
        k = Symbol("K")
        ell = Symbol("L")
        op = self._fake_op({m: ["M"], k: ["K"], ell: ["L"]})

        with self.assertRaisesRegex(Exception, "reduction dimensions"):
            _wd._apply_user_hint(
                op,
                {k: 2, ell: 2},
                {m: 64, k: 32, ell: 16},
                self._fake_output_td([m]),
                max_cores=32,
            )

    def test_apply_work_div_hint_rejects_illegal_split(self):
        m = Symbol("M")
        op = self._fake_op({m: ["M"]})

        with self.assertRaisesRegex(Exception, "legal splits are"):
            _wd._apply_user_hint(
                op,
                {m: 2},
                {m: 64},
                self._fake_output_td([m]),
                max_cores=32,
                allowed_splits={m: frozenset({1})},
            )

    def test_apply_work_div_hint_rejects_unrepresentable_split(self):
        from torch._inductor.ir import Pointwise

        i0, i1 = Symbol("i0"), Symbol("i1")
        op = self._fake_op({i0: ["H0"], i1: ["H1"]})
        op.data = MagicMock(spec=Pointwise)
        op.data.ranges = {i0: 8, i1: 8}
        write = MemoryDep("fake_op", 8 * i0 + 8 * i1, (i0, i1), (8, 8))
        op.get_read_writes = lambda: SimpleNamespace(writes=[write], reads=[])

        with self.assertRaisesRegex(
            _wd.Unsupported,
            "work_division_hint: fake_op split .* cannot be represented by the "
            "scheduler's coefficient-keyed transport",
        ):
            _wd._apply_user_hint(
                op,
                {i0: 2},
                {i0: 8, i1: 8},
                self._fake_output_td([i0, i1]),
                max_cores=32,
            )

    def test_apply_work_div_hint_propagates_attribute_error(self):
        from torch._inductor.ir import Pointwise

        h = Symbol("H")
        op = self._fake_op({h: ["H"]})
        op.data = MagicMock(spec=Pointwise)
        op.data.ranges = {h: 64}
        write = MemoryDep("fake_op", h, (h,), (64,))
        op.get_read_writes = lambda: SimpleNamespace(writes=[write], reads=[])
        with mock_patch(
            "torch_spyre._inductor.work_division.work_division_transport_indexes",
            side_effect=AttributeError("broken operation guard"),
        ):
            with self.assertRaisesRegex(AttributeError, "broken operation guard"):
                _wd._apply_user_hint(
                    op,
                    {h: 2},
                    {h: 64},
                    self._fake_output_td([h]),
                    max_cores=32,
                )

    @config.patch({"sencores": 8})
    def test_pointwise_work_div_hint_applied(self):
        M, N = 128, 64
        x = torch.randn(M, N, dtype=torch.float16).to("spyre")
        y = torch.randn(M, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "N"])
        _name_tensor_dims(y, ["M", "N"])

        def fn(x, y):
            with spyre_hint(work_div={"M": 4}):
                return x + y

        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), x, y)
        self._assert_user_hint_logged()
        self.assertIn("sympify('c0'): (sympify('128'), 4)", source_codes[0])

    @config.patch({"sencores": 8})
    def test_matmul_work_div_hint_maps_by_name(self):
        M, K, N = 128, 256, 64
        x = torch.randn(M, K, dtype=torch.float16).to("spyre")
        y = torch.randn(K, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("K", K)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "K"])
        _name_tensor_dims(y, ["K", "N"])

        def fn(x, y):
            with spyre_hint(work_div={"K": 4, "M": 2}):
                return x @ y

        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), x, y)
        self._assert_user_hint_logged()
        self.assertIn("sympify('c0'): (sympify('128'), 2)", source_codes[0])
        self.assertIn("sympify('c2'): (sympify('256'), 4)", source_codes[0])

    @config.patch({"sencores": 8, "co_optimizing_lx_planning": True})
    def test_partial_work_div_hint_leaves_unhinted_dims_unsplit(self):
        # The hint survives co-optimization (unpinned, the joint solve would take
        # M:8 and leave B whole) and pins the op's whole committed division, so M
        # stays unsplit even though 6 cores are idle. A per-dim pin would split M
        # by 4 here.
        source = self._compile_partially_hinted_add()
        self.assertIn("sympify('c0'): (sympify('8'), 2)", source)
        self.assertIn("sympify('c1'): (sympify('128'), 1)", source)

    @config.patch({"sencores": 8, "co_optimizing_lx_planning": False})
    def test_partial_work_div_hint_matches_without_co_optimization(self):
        # Without co-optimization work division is the only decision, so the
        # division must be the same one the co-optimized pin commits.
        source = self._compile_partially_hinted_add()
        self.assertIn("sympify('c0'): (sympify('8'), 2)", source)
        self.assertIn("sympify('c1'): (sympify('128'), 1)", source)

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "Named work-division hints do not yet distinguish component names "
            "inside a reshaped compound dimension."
        ),
    )
    @config.patch({"sencores": 8})
    def test_reshaped_matmul_work_div_hint_maps_component_name(self):
        B, M, K, N = 4, 32, 64, 128
        x = torch.randn(B, M, K, dtype=torch.float16).to("spyre")
        y = torch.randn(K, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("B", B)
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("K", K)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["B", "M", "K"])
        _name_tensor_dims(y, ["K", "N"])

        def fn(x, y):
            x_flat = x.reshape(B * M, K)
            with spyre_hint(work_div={"M": 4}):
                return x_flat @ y

        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), x, y)
        self._assert_user_hint_logged()
        self.assertIn("sympify('c0'): (sympify('32'), 4)", source_codes[0])
        self.assertNotIn("sympify('z0'): (sympify('4'), 4)", source_codes[0])

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "Named work-division hints do not yet distinguish component names "
            "inside a reshaped compound dimension."
        ),
    )
    @config.patch({"sencores": 8})
    def test_reshaped_pointwise_work_div_hint_maps_component_name(self):
        B, M, K = 4, 32, 64
        x = torch.randn(B, M, K, dtype=torch.float16).to("spyre")
        y = torch.randn(B * M, K, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("B", B)
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("K", K)
        _declare_tensor_dim("BM", B * M)
        _name_tensor_dims(x, ["B", "M", "K"])
        _name_tensor_dims(y, ["BM", "K"])

        def fn(x, y):
            x_flat = x.reshape(B * M, K)
            with spyre_hint(work_div={"M": 4}):
                return x_flat + y

        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), x, y)
        self._assert_user_hint_logged()
        self.assertIn("sympify('c0'): (sympify('32'), 4)", source_codes[0])
        self.assertNotIn("sympify('z0'): (sympify('4'), 4)", source_codes[0])

    @config.patch({"sencores": 8})
    def test_multiple_hint_blocks(self):
        M, K, N = 128, 64, 256
        x = torch.randn(M, K, dtype=torch.float16).to("spyre")
        w = torch.randn(N, K, dtype=torch.float16).to("spyre")
        b = torch.randn(N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("K", K)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "K"])
        _name_tensor_dims(w, ["N", "K"])
        _name_tensor_dims(b, ["N"])

        def fn(x, w, b):
            with spyre_hint(work_div={"M": 4, "N": 2}):
                mm_out = x @ w.T
            with spyre_hint(work_div={"M": 4, "N": 2}):
                return mm_out + b

        run_and_get_code(
            torch.compile(fn, options={"epilogue_fusion": False}, dynamic=False),
            x,
            w,
            b,
        )
        logs = self._logs()
        self.assertGreaterEqual(
            sum("user-hint" in msg for msg in logs),
            2,
            f"Expected both hint blocks to be consumed, got: {logs}",
        )

    @config.patch({"sencores": 8, "ignore_work_division_hints": True})
    def test_ignore_hints_flag_suppresses_hint(self):
        M, N = 128, 64
        x = torch.randn(M, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "N"])

        def fn(x):
            with spyre_hint(work_div={"M": 4}):
                return torch.abs(x)

        run_and_get_code(torch.compile(fn, dynamic=False), x)
        self.assertFalse(any("user-hint" in msg for msg in self._logs()))

    @config.patch({"sencores": 8})
    def test_work_div_does_not_create_loop_spec(self):
        M, N = 128, 64
        x = torch.randn(M, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "N"])

        def fn(x):
            with spyre_hint(work_div={"M": 4}):
                return torch.abs(x)

        _, source_codes = run_and_get_code(torch.compile(fn, dynamic=False), x)
        self.assertNotIn("LoopSpec(", source_codes[0])
        self._assert_user_hint_logged()

    @config.patch(
        {
            "bundle_symbolic_args": True,
            "lx_planning": True,
            "allow_all_ops_in_lx_planning": True,
            "sencores": 8,
        }
    )
    def test_for_each_tile_does_not_create_work_div_hint(self):
        M, N = 128, 64
        x = torch.randn(M, N, dtype=torch.float16).to("spyre")

        def fn(x):
            def body(_, ops):
                (x_tile,) = ops
                return None, torch.abs(x_tile)

            _, out = for_each_tile(body, (x,), dims=(0,), tile_size=M // 4, out_dim=0)
            return out

        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            _, source_codes = run_and_get_code(
                torch.compile(fn, dynamic=False, fullgraph=True), x
            )
        self.assertIn("LoopSpec(", source_codes[0])
        self.assertFalse(any("user-hint" in msg for msg in self._logs()))

    @config.patch(
        {
            "bundle_symbolic_args": True,
            "lx_planning": True,
            "allow_all_ops_in_lx_planning": True,
            "sencores": 8,
        }
    )
    def test_for_each_tile_and_work_div_coexist(self):
        M, N = 128, 128  # N=128 = 2 sticks; work_div={"N": 2} splits into 1 stick/core
        x = torch.randn(M, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "N"])

        def fn(x):
            def body(_, ops):
                (x_tile,) = ops
                return None, torch.abs(x_tile)

            with spyre_hint(work_div={"N": 2}):
                _, out = for_each_tile(
                    body, (x,), dims=(0,), tile_size=M // 4, out_dim=0
                )
            return out

        with (
            mock_patch(_LAUNCH_JOBPLAN),
            mock_patch(_PREPARE_KERNEL),
            mock_backend_compiler(),
        ):
            _, source_codes = run_and_get_code(
                torch.compile(fn, dynamic=False, fullgraph=True), x
            )
        self.assertIn("LoopSpec(", source_codes[0])
        self._assert_user_hint_logged()

    @config.patch({"sencores": 8})
    def test_non_divisible_split_raises(self):
        M, N = 130, 64
        x = torch.randn(M, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "N"])

        def fn(x):
            with spyre_hint(work_div={"M": 4}):
                return torch.abs(x)

        with self.assertRaisesRegex(Exception, "not evenly divisible"):
            torch.compile(fn, dynamic=False)(x)

    @config.patch({"sencores": 4})
    def test_split_product_exceeding_sencores_skips_later_hint(self):
        # N=128 (2 sticks) so N has its own stick-level device coordinate and is
        # not misidentified as a reduction dim; total requested splits would be
        # 2*2*2 = 8 > sencores=4, so the final split should be skipped.
        M, K, N = 128, 128, 128
        x = torch.randn(M, K, dtype=torch.float16).to("spyre")
        y = torch.randn(K, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("K", K)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "K"])
        _name_tensor_dims(y, ["K", "N"])

        def fn(x, y):
            with spyre_hint(work_div={"M": 2, "N": 2, "K": 2}):
                return x @ y

        run_and_get_code(torch.compile(fn, dynamic=False), x, y)
        logs = self._logs()
        self.assertTrue(
            any(
                "skipping named dim(s)" in msg
                and "['K']" in msg
                and "(split=2)" in msg
                and "cores would be 8" in msg
                and "SENCORES=4" in msg
                for msg in logs
            ),
            f"Expected skipped split warning, got: {logs}",
        )
        self.assertFalse(any("exceeds SENCORES" in msg for msg in logs))

    @config.patch({"sencores": 8})
    def test_invalid_split_value_raises(self):
        M, N = 128, 64
        x = torch.randn(M, N, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("N", N)
        _name_tensor_dims(x, ["M", "N"])

        def fn(x):
            with spyre_hint(work_div={"M": 0}):
                return torch.abs(x)

        with self.assertRaisesRegex(Exception, "must be positive"):
            torch.compile(fn, dynamic=False)(x)

    @config.patch({"sencores": 8})
    def test_multiple_reduction_splits_raise(self):
        # Keep L large enough that the failure is reduction-split validation,
        # not stick alignment.
        M, K, L = 64, 32, 128
        x = torch.randn(M, K, L, dtype=torch.float16).to("spyre")
        _declare_tensor_dim("M", M)
        _declare_tensor_dim("K", K)
        _declare_tensor_dim("L", L)
        _name_tensor_dims(x, ["M", "K", "L"])

        def fn(x):
            with spyre_hint(work_div={"K": 2, "L": 2}):
                return x.sum(dim=(1, 2))

        with self.assertRaisesRegex(
            Exception, "reduction dimensions|expected exactly 1 reduction variable"
        ):
            torch.compile(fn, dynamic=False)(x)


_CORE_ID = Symbol("core_id")
_FUSED, _LOOP = Symbol("fused"), Symbol("loop")


def _view(splits, slots, num_cores):
    """A per-core view from ``{device dim: split}`` and ``{device dim: owner}``."""

    return PerCoreView(tuple(splits.items()), tuple(slots.items()), num_cores=num_cores)


def _reduction(split, cores, slot=None):
    """A split reduction whose cores take positions ``slot(core)``, by default
    adjacent cores of one group in ascending order."""

    slot = slot or (lambda core: core % split)
    return CompletedReduction(split, tuple(slot(core) for core in range(cores)))


_SOURCE_VIEW = PerCoreView(
    ((0, 4), (1, 2)),
    ((0, floor(_CORE_ID / 2)), (1, Mod(_CORE_ID, 2))),
    num_cores=8,
)
_DESTINATION_VIEW = PerCoreView(((0, 8),), ((0, _CORE_ID),), num_cores=8)


def _relayout_plan(
    source="source", consumers="consumer", *, destination_view=_DESTINATION_VIEW
):
    if isinstance(consumers, str):
        consumers = (consumers,)
    return LXRelayoutPlan(source, consumers, _SOURCE_VIEW, destination_view, 8)


def _allocation_graph(*operation_names):
    return SimpleNamespace(
        operations=[
            SimpleNamespace(get_name=lambda name=name: name) for name in operation_names
        ]
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_lx_anchor_pass_respects_planning_switch(enabled):
    from torch_spyre._inductor import passes

    graph = SimpleNamespace()
    with (
        config.patch({"lx_planning": enabled}),
        mock_patch.object(passes, "anchor_lx_relayout_ownership") as anchor,
        mock_patch.object(passes, "scratchpad_planning") as allocate,
    ):
        passes._maybe_scratchpad_planning(graph)
    if enabled:
        anchor.assert_called_once_with(graph)
        allocate.assert_called_once_with(graph, lx_relayout_plans=anchor.return_value)
    else:
        anchor.assert_not_called()
        allocate.assert_not_called()


@pytest.mark.parametrize("plans", [[], [_relayout_plan()]])
@pytest.mark.parametrize("prepass", [False, True])
def test_allocator_reuses_only_unmodified_plans(plans, prepass):
    graph = _allocation_graph()
    allocator = ScratchpadAllocator(
        GreedyLayoutSolver,
        256,
        pre_optimization_passes=[SimpleNamespace(apply_pass=lambda graph: None)]
        if prepass
        else [],
    )
    with (
        config.patch({"lx_planner_relayout": True, "ktir_emitter": False}),
        mock_patch.object(
            allocator_module, "collect_lx_relayout_plans", return_value=[]
        ) as collect,
        mock_patch.object(allocator, "_generate_buffers", return_value=[]) as generate,
        mock_patch.object(allocator, "_append_lx_relayout_destinations"),
        mock_patch.object(allocator, "_build_solver", side_effect=StopIteration),
        pytest.raises(StopIteration),
    ):
        allocator.plan_allocation(graph, lx_relayout_plans=plans)
    assert collect.call_count == int(prepass)
    assert generate.call_args.kwargs["lx_relayout_plans"] is (
        collect.return_value if prepass else plans
    )


def test_plan_reuse_keeps_materialization_guard_and_retry_recollects():
    graph = _allocation_graph()
    allocator = ScratchpadAllocator(GreedyLayoutSolver, 256)
    with (
        config.patch({"lx_planner_relayout": True, "ktir_emitter": False}),
        mock_patch.object(
            allocator_module,
            "materialized_lx_relayouts",
            return_value={"copy": object()},
        ),
        pytest.raises(RuntimeError, match="unmaterialized graph"),
    ):
        allocator._prepare_buffers(
            graph,
            program=LoopProgram(graph.operations, input_names=()),
            lx_relayout_plans=[],
        )
    with (
        mock_patch.object(
            allocator, "plan_allocation", side_effect=allocator_module.SolveError
        ),
        mock_patch.object(allocator_module, "ScratchpadAllocator") as fallback,
    ):
        allocator_module.scratchpad_planning(graph, allocator, lx_relayout_plans=[])
    fallback.return_value.plan_allocation.assert_called_once_with(graph)


@pytest.mark.parametrize("plans", [[], [_relayout_plan()]])
@pytest.mark.parametrize(
    "disabled",
    [None, "lx_planner_relayout", "co_optimizing_lx_planning", "ktir_emitter"],
)
def test_anchor_returns_unchanged_plans(plans, disabled):
    flags = {
        "lx_planner_relayout": True,
        "co_optimizing_lx_planning": False,
        "ktir_emitter": False,
    }
    if disabled:
        flags[disabled] = not flags[disabled]
    with (
        config.patch(flags),
        mock_patch.object(
            lx_relayout_module, "collect_lx_relayout_plans", return_value=plans
        ) as collect,
    ):
        result = lx_relayout_module.anchor_lx_relayout_ownership(_allocation_graph())
    assert result is (None if disabled else plans)
    assert collect.call_count == int(disabled is None)


@pytest.mark.parametrize("mode", ["unsupported_solver", "off", "ktir"])
def test_fixed_plan_handoff_keeps_feature_gates(mode):
    solver = (
        FirstFitLayoutSolver if mode == "unsupported_solver" else GreedyLayoutSolver
    )
    allocator = ScratchpadAllocator(solver, 256)
    graph = _allocation_graph()
    program = LoopProgram(graph.operations, input_names=())
    with (
        config.patch(
            {"lx_planner_relayout": mode != "off", "ktir_emitter": mode == "ktir"}
        ),
        mock_patch.object(allocator_module, "collect_lx_relayout_plans") as collect,
        mock_patch.object(allocator, "_generate_buffers", return_value=[]) as generate,
        mock_patch.object(allocator, "_append_lx_relayout_destinations"),
    ):
        allocator._prepare_buffers(
            graph, program=program, lx_relayout_plans=[_relayout_plan()]
        )
    collect.assert_not_called()
    assert generate.call_args.kwargs == (
        {"program": program}
        if mode == "unsupported_solver"
        else {"lx_relayout_plans": [], "program": program}
    )


def test_joint_allocation_does_not_consume_fixed_plan_handoff():
    allocator = allocator_module.CoOptimizingAllocator(GreedyLayoutSolver, 256)
    graph = _allocation_graph()
    program = LoopProgram(graph.operations, input_names=())
    division_map = allocator_module._DivisionMap({}, set())
    with (
        mock_patch.object(
            allocator, "_determine_in_place_division_invariant", return_value={}
        ),
        mock_patch.object(allocator, "_division_map", return_value=division_map),
        mock_patch.object(
            allocator, "_build_cd_bound_buffers", return_value=[]
        ) as build,
        mock_patch.object(allocator_module, "collect_lx_relayout_plans") as collect,
    ):
        allocator._prepare_buffers(
            graph, program=program, lx_relayout_plans=[_relayout_plan()]
        )
    collect.assert_not_called()
    build.assert_called_once_with(graph, {}, division_map, program=program)


@pytest.mark.parametrize(
    "mode", ["copy", "direct", "split_reader", "unrepresentable_reader"]
)
def test_consumer_anchoring_commits_the_unique_accepted_owner_order(mode):
    kv, batch = Symbol("kv"), Symbol("batch")
    producer = SimpleNamespace(
        iteration_space_ownership=TensorWorkDivision(
            {kv: 8, batch: 4},
            {kv: floor(_CORE_ID / 4), batch: Mod(_CORE_ID, 4)},
            num_cores=32,
        ),
        get_name=lambda: "source",
    )
    original = producer.iteration_space_ownership
    consumer = SimpleNamespace(get_name=lambda: "consumer")
    dep = SimpleNamespace(name="source", is_indirect=lambda: False)
    graph = SimpleNamespace(operations=[producer, consumer])
    expected = _view({0: 8, 1: 4}, {0: Mod(_CORE_ID, 8), 1: floor(_CORE_ID / 8)}, 32)

    def per_core_view(op, *args, **kwargs):
        if op is consumer:
            return expected, mode == "split_reader", mode != "unrepresentable_reader"
        candidate = kwargs["ownership_override"]
        return (
            _view(
                {0: 8, 1: 4},
                {
                    0: candidate.core_id_to_work_slice[kv],
                    1: candidate.core_id_to_work_slice[batch],
                },
                32,
            ),
            False,
            True,
        )

    def collect(_graph, **kwargs):
        if overrides := kwargs.get("ownership_overrides"):
            if mode != "copy":
                return []
            candidate = overrides["source"]
            owners = [
                int(candidate.core_id_to_work_slice[kv].xreplace({_CORE_ID: core}))
                for core in range(32)
            ]
            return [object()] if owners == [core % 8 for core in range(32)] else []
        kwargs["unprojectable_sources"].append("source")
        return []

    with (
        config.patch(
            {
                "lx_planner_relayout": True,
                "co_optimizing_lx_planning": False,
                "ktir_emitter": False,
            }
        ),
        mock_patch.object(lx_relayout_module, "ComputedBuffer", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "MemoryDep", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "_is_matmul_op", return_value=False),
        mock_patch.object(
            lx_relayout_module,
            "iteration_space_from_op",
            return_value={kv: 8, batch: 4},
        ),
        mock_patch.object(
            lx_relayout_module,
            "op_read_writes",
            side_effect=lambda op: SimpleNamespace(
                writes=[dep] if op is producer and mode != "copy" else [],
                reads=[dep] if op is consumer and mode != "copy" else [],
            ),
        ),
        mock_patch.object(
            lx_relayout_module,
            "_per_core_view_on_buf",
            side_effect=per_core_view,
        ),
        mock_patch.object(
            lx_relayout_module,
            "commit_tensor_work_division",
            side_effect=lambda op, division: setattr(
                op, "iteration_space_ownership", division
            ),
        ),
        mock_patch.object(
            lx_relayout_module, "collect_lx_relayout_plans", side_effect=collect
        ),
    ):
        result = lx_relayout_module.anchor_lx_relayout_ownership(graph)
        assert result == ([] if mode == "unrepresentable_reader" else None)

    committed = producer.iteration_space_ownership
    if mode == "unrepresentable_reader":
        assert committed is original
        return
    assert [
        int(committed.core_id_to_work_slice[kv].xreplace({_CORE_ID: core}))
        for core in range(32)
    ] == [core % 8 for core in range(32)]


def test_restickify_lx_read_requires_the_same_physical_owners():
    allocator = ScratchpadAllocator(GreedyLayoutSolver, 256)
    expected = PerCoreView(((0, 8),), ((0, Mod(_CORE_ID, 8)),), num_cores=8)
    wrong = PerCoreView(((0, 8),), ((0, Mod(_CORE_ID + 1, 8)),), num_cores=8)
    producer = SimpleNamespace(name="source", get_name=lambda: "source")
    restickify = SimpleNamespace(name="restickify", get_name=lambda: "restickify")
    graph = SimpleNamespace(operations=[producer, restickify])
    write = SimpleNamespace(name="source", is_indirect=lambda: False)
    read = SimpleNamespace(name="source", is_indirect=lambda: False)

    def read_writes(op):
        if op is producer:
            return SimpleNamespace(reads=[], writes=[write])
        return SimpleNamespace(reads=[read], writes=[])

    def prove(write_view, plans=(), *, enabled=True, structural_restickify=True):
        with (
            config.patch({"lx_planner_relayout": enabled}),
            mock_patch.object(
                allocator_module,
                "is_restickify_op",
                return_value=structural_restickify,
            ),
            mock_patch.object(allocator_module, "ComputedBuffer", SimpleNamespace),
            mock_patch.object(allocator_module, "MemoryDep", SimpleNamespace),
            mock_patch.object(
                allocator_module, "op_read_writes", side_effect=read_writes
            ),
            mock_patch.object(
                allocator_module,
                "_per_core_view_on_buf",
                side_effect=lambda op, *_args: (
                    write_view if op is producer else expected,
                    False,
                    True,
                ),
            ),
        ):
            return allocator._restickify_barrier(
                graph, "source", [1], lx_relayout_plans=plans
            )

    assert prove(expected, enabled=False, structural_restickify=False) is None
    assert prove(expected, enabled=False) == "read by restickify (cross-frame barrier)"
    assert prove(expected) is None
    assert prove(wrong) == "read by restickify (local-read proof failed)"
    assert prove(wrong, [_relayout_plan("source", "restickify")]) is None


@config.patch(
    {
        "sencores": 8,
        "lx_planning": True,
        "allow_all_ops_in_lx_planning": True,
        "lx_planner_relayout": True,
        "layout_solver": "greedy",
        # co_optimizing_lx_planning defaults on; greedy has no core-division-
        # capable solver to co-optimize with (select_allocator).
        "co_optimizing_lx_planning": False,
    }
)
def test_restickify_consumer_of_an_lx_source_stays_lx_resident_device():
    """Device counterpart of test_restickify_lx_read_requires_the_same_
    physical_owners: a restickify reading its LX-pinned producer at the SAME
    physical ownership it was produced under must keep that producer LX
    resident, not fall back to HBM the way a cross-frame restickify would.

    Shape is 16x a minimal (8, 32, 64) buffer: a smaller buffer here is
    below the cost model's LX-placement threshold regardless of ownership
    matching, independent of #4153's guarantee itself -- this size is
    confirmed to land in LX."""

    torch.manual_seed(0)
    x = torch.randn(8, 128, 256, dtype=torch.float16)
    for name, size in (("B", 8), ("M", 128), ("K", 256)):
        _declare_tensor_dim(name, size)

    def fn(x):
        with spyre_hint(work_div={"B": 8}):
            hidden = torch.neg(x)
        with spyre_hint(work_div={"B": 8}):
            return hidden.transpose(1, 2).contiguous()

    device_x = _name_tensor_dims(x.to("spyre"), ["B", "M", "K"])
    torch._inductor.codecache.FxGraphCache.clear()
    with _emitted_kernels() as kernels:
        out = torch.compile(fn, dynamic=False, options={"epilogue_fusion": False})(
            device_x
        )
    torch.testing.assert_close(out.cpu(), fn(x))
    specs = [spec for kernel in kernels for spec in _iter_op_specs(kernel.op_specs)]
    lx_written = [
        spec.args[-1].allocation
        for spec in specs
        if not spec.args[-1].is_input and "lx" in spec.args[-1].allocation
    ]
    assert lx_written, "hidden's producer must still commit an LX allocation"
    lx_read = [
        arg.allocation
        for spec in specs
        for arg in spec.args
        if arg.is_input and "lx" in arg.allocation
    ]
    assert any(allocation in lx_written for allocation in lx_read), (
        "the restickify must read hidden from the LX slot its producer "
        "committed, not from an HBM fallback"
    )


@pytest.mark.parametrize(
    ("source", "destination", "source_num_cores", "destination_num_cores", "supported"),
    [
        # Grouped contraction of two dimensions.
        (
            _view({0: 4, 1: 8}, {0: floor(_CORE_ID / 8), 1: Mod(_CORE_ID, 8)}, 32),
            _view(
                {0: 2, 1: 4},
                {0: floor(_CORE_ID / 16), 1: Mod(floor(_CORE_ID / 4), 4)},
                32,
            ),
            32,
            32,
            True,
        ),
        # Geometrically valid gather/broadcast, but each destination needs 32
        # incoming fragments, exceeding the shuffle address-register budget.
        (
            _view({2: 32}, {2: Mod(_CORE_ID, 32)}, 32),
            _view(
                {1: 8, 3: 2}, {1: Mod(_CORE_ID, 8), 3: Mod(floor(_CORE_ID / 16), 2)}, 32
            ),
            32,
            32,
            False,
        ),
        # A larger domain need not replicate slices evenly: each source feeds
        # four cores and each destination core has one source.
        (
            _view({0: 2}, {0: Mod(_CORE_ID, 2)}, 2),
            _view(
                {0: 4},
                {
                    0: Piecewise(
                        (0, Eq(_CORE_ID, 0)),
                        (1, _CORE_ID < 4),
                        (2, Eq(_CORE_ID, 4)),
                        (3, True),
                    )
                },
                8,
            ),
            2,
            8,
            True,
        ),
        # Same domain, uniform fan-in and fan-out of eight, yet one replica of
        # one slice and seven of the other: no emitted movement fills that.
        (
            _view({0: 8}, {0: Mod(_CORE_ID, 8)}, 8),
            _view({1: 2}, {1: Piecewise((0, Eq(_CORE_ID, 0)), (1, True))}, 8),
            8,
            8,
            False,
        ),
        # Ownership described on another core domain than the transfer.
        (
            _view({0: 2}, {0: Mod(_CORE_ID, 2)}, 4),
            _view({0: 2}, {0: floor(_CORE_ID / 16)}, 32),
            2,
            32,
            False,
        ),
    ],
)
def test_movement_rule_reads_the_owner_maps(
    source, destination, source_num_cores, destination_num_cores, supported
):
    """The backend moves complete partitions; one rule certifies them."""

    assert (
        lx_relayout_module.movement_supported(
            source, destination, source_num_cores, destination_num_cores
        )
        is supported
    )


@pytest.mark.parametrize(
    ("view", "device_size", "coordinates", "extents", "expected"),
    [
        # A fused loop over two physical axes projects to one 32-way division
        # whose owners are the canonical order the generator spells.
        (
            _view({0: 4, 1: 8}, {0: floor(_CORE_ID / 8), 1: Mod(_CORE_ID, 8)}, 32),
            (4, 8),
            (floor(_FUSED / 8), Mod(_FUSED, 8)),
            {_FUSED: 32},
            {_FUSED: 32},
        ),
        # The same fused (4, 8) pair with the fastest axis swapped describes
        # SOME valid partition, but not the one canonical spelling the search
        # tries -- it must fail closed rather than accept an unproven order.
        (
            _view({0: 4, 1: 8}, {0: Mod(_CORE_ID, 4), 1: floor(_CORE_ID / 4)}, 32),
            (4, 8),
            (floor(_FUSED / 8), Mod(_FUSED, 8)),
            {_FUSED: 32},
            "no unique certified canonical mapping for fused ownership",
        ),
        # A 32K-point direct axis is within the exact proof budget.
        (
            _view({0: 32}, {0: Mod(_CORE_ID, 32)}, 32),
            (32768,),
            (_LOOP,),
            {_LOOP: 32768},
            {_LOOP: 32},
        ),
        # 129 fp16 values are three sticks: three cores own one stick each
        # whatever the logical tail; two cores cannot own three sticks.
        (
            _view({0: 3}, {0: Mod(_CORE_ID, 3)}, 3),
            (3, 64),
            (floor(_LOOP / 64), Mod(_LOOP, 64)),
            {_LOOP: 129},
            {_LOOP: 3},
        ),
        (
            _view({0: 2}, {0: Mod(_CORE_ID, 2)}, 2),
            (3, 64),
            (floor(_LOOP / 64), Mod(_LOOP, 64)),
            {_LOOP: 129},
            "not divisible",
        ),
        # Fused states beyond the budget are a limit, never wrong owners.
        (
            _view({0: 32, 1: 2}, {0: floor(_CORE_ID / 2), 1: Mod(_CORE_ID, 2)}, 64),
            (32, 32),
            (floor(_FUSED / 32), Mod(_FUSED, 32)),
            {_FUSED: 1024},
            "proof limit.*1088.*1024",
        ),
        # A 4-way fused split over (4, 8) cut 2x2: each quarter is two
        # disjoint 2x2 regions, not one contiguous slice.
        (
            _view({0: 2, 1: 2}, {0: floor(_CORE_ID / 2), 1: Mod(_CORE_ID, 2)}, 4),
            (4, 8),
            (floor(_FUSED / 8), Mod(_FUSED, 8)),
            {_FUSED: 32},
            "ownership mismatch",
        ),
        # Every loop value is checked: a permuted feature axis is not owned
        # contiguously even though its first values line up.
        (
            _view({0: 4, 1: 2}, {0: Mod(_CORE_ID, 4), 1: floor(_CORE_ID / 4)}, 8),
            (4, 8),
            (_FUSED, Mod(_LOOP + 4 * Mod(_LOOP, 4), 8)),
            {_FUSED: 4, _LOOP: 8},
            "ownership mismatch",
        ),
        # Partitions that interleave physical slices have no contiguous owners.
        (
            _view({0: 2}, {0: floor(_CORE_ID / 4)}, 8),
            (8,),
            (Mod(_LOOP + 4 * Mod(_LOOP, 4), 8),),
            {_LOOP: 8},
            "ownership mismatch",
        ),
        # A direct axis beyond the exact proof cap is a limit.
        (
            _view({0: 2}, {0: floor(_CORE_ID / 4)}, 8),
            (65538,),
            (_LOOP,),
            {_LOOP: 65538},
            "proof limit.*65538.*65536",
        ),
    ],
)
def test_work_division_from_view_examples(
    view, device_size, coordinates, extents, expected
):
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            work_division_from_view(view, device_size, coordinates, extents)
        return
    division = work_division_from_view(view, device_size, coordinates, extents)
    assert division is not None
    assert division.work_slices == expected
    assert division.physical_core_count == view.num_cores


@config.patch(
    {
        "sencores": 8,
        "lx_planning": True,
        "allow_all_ops_in_lx_planning": True,
        # This checks core-mapping ordering (#4090), not relayout/co-opt --
        # pin greedy so the test doesn't also depend on ortools being
        # installed for the unrelated default cpsat layout_solver, and turn
        # the co-optimizing path off: greedy has no core-division-capable
        # solver to co-optimize with (select_allocator refuses the pair).
        "layout_solver": "greedy",
        "co_optimizing_lx_planning": False,
    }
)
def test_late_core_mapping_keeps_blocks_after_alignment_device():
    """#4090: core mapping runs after alignment, so a split always lands on
    a segment boundary. x.repeat(3, 2) reads every input row three times at
    a stride that is not a multiple of the aligned segment; if mapping ran
    before alignment, core 0 would own the diagonal rows {0, 2, 4} instead
    of a contiguous block and the relu'd repeat would come back with those
    rows permuted against the CPU reference -- the numbers are the
    assertion."""

    torch.manual_seed(0)
    x = torch.randn(2, 64, dtype=torch.float16)

    def fn(x):
        return torch.relu(x.repeat(3, 2))

    torch._inductor.codecache.FxGraphCache.clear()
    out = torch.compile(fn, dynamic=False, options={"epilogue_fusion": False})(
        x.to("spyre")
    )
    torch.testing.assert_close(out.cpu(), fn(x))


@config.patch(
    {
        "sencores": 32,
        "lx_planning": True,
        "allow_all_ops_in_lx_planning": True,
        "lx_planner_relayout": True,
        "layout_solver": "greedy",
        # co_optimizing_lx_planning defaults on; greedy has no core-division-
        # capable solver to co-optimize with (select_allocator).
        "co_optimizing_lx_planning": False,
    }
)
@pytest.mark.parametrize("same_division", [True, False], ids=["same", "different"])
def test_equal_ownership_needs_no_relayout_device(same_division):
    """#4283: two ops hinted onto the SAME division share one physical view
    by ownership VALUE, not by which formula spells it -- no LX copy may be
    inserted between them.

    The `different` case is the positive control: the same graph with the
    reader hinted onto another division (the pointwise read expansion that
    test_lx_relayout_read_expansion_device proves) emits exactly one LX
    relayout copy, so an empty copy list in the `same` case means the
    ownerships matched, not that relayout never fires here."""

    torch.manual_seed(0)
    x = torch.randn(8, 128, 256, dtype=torch.float16)
    for name, size in (("H", 8), ("M", 128), ("K", 256)):
        _declare_tensor_dim(name, size)
    reader = {"H": 8} if same_division else {"H": 8, "M": 4}

    def fn(x):
        with spyre_hint(work_div={"H": 8}):
            hidden = torch.neg(x)
        with spyre_hint(work_div=reader):
            return torch.relu(hidden)

    device_x = _name_tensor_dims(x.to("spyre"), ["H", "M", "K"])
    torch._dynamo.reset()
    torch._inductor.codecache.FxGraphCache.clear()
    with _emitted_kernels() as kernels:
        out = torch.compile(fn, dynamic=False, options={"epilogue_fusion": False})(
            device_x
        )
    torch.testing.assert_close(out.cpu(), fn(x))
    specs = [spec for kernel in kernels for spec in _iter_op_specs(kernel.op_specs)]
    relayout_copies = [
        spec
        for spec in specs
        if spec.op == IDENTITY_OP
        and len(spec.args) == 2
        and all("lx" in arg.allocation for arg in spec.args)
    ]
    assert len(relayout_copies) == (0 if same_division else 1)


@config.patch({"sencores": 8})
def test_physical_core_mapping_policy_reaches_codegen_device():
    """#3268: the K-fast core mapping policy, proven end to end.
    A hinted matmul and a hinted pointwise op are compiled in one graph. The
    matmul's adjacent cores (0 and 1) differ on K while the pointwise op's
    differ on B, its first split dim in iteration order.

    K is 128 (two fp16 sticks) because work division counts the stick dim in
    sticks: K=64 is one stick, which cannot be split two ways and is correctly
    refused. Dims are identified by size (B=8, K=128) since codegen names the
    iteration symbols c0, c1, ... rather than after the tensor dims. The
    (size, split) check confirms both hints were applied, so a lost hint fails
    here rather than leaving a default mapping to be asserted on."""

    torch._dynamo.reset()
    _pnd.reset()
    torch.manual_seed(0)
    a = torch.randn(8, 32, 128, dtype=torch.float16)
    b = torch.randn(8, 128, 32, dtype=torch.float16)
    for name, size in (("B", 8), ("M", 32), ("K", 128), ("N", 32)):
        _declare_tensor_dim(name, size)
    device_a = _name_tensor_dims(a.to("spyre"), ["B", "M", "K"])
    device_b = _name_tensor_dims(b.to("spyre"), ["B", "K", "N"])

    def fn(a, b):
        with spyre_hint(work_div={"B": 4, "K": 2}):
            matmul = torch.bmm(a, b)
        with spyre_hint(work_div={"B": 4, "M": 2}):
            pointwise = torch.relu(a)
        return matmul, pointwise

    torch._inductor.codecache.FxGraphCache.clear()
    with _emitted_kernels() as kernels:
        matmul_out, pointwise_out = torch.compile(fn, dynamic=False)(device_a, device_b)
    _pnd.reset()
    torch.testing.assert_close(
        matmul_out.cpu().float(), a.float() @ b.float(), rtol=2e-2, atol=2e-1
    )
    torch.testing.assert_close(pointwise_out.cpu(), torch.relu(a))

    specs = [spec for kernel in kernels for spec in _iter_op_specs(kernel.op_specs)]
    matmul_specs = [spec for spec in specs if spec.op == BATCH_MATMUL_OP]
    pointwise_specs = [
        spec for spec in specs if spec.op not in (BATCH_MATMUL_OP, IDENTITY_OP)
    ]
    assert len(matmul_specs) == 1 and len(pointwise_specs) == 1

    def size_splits(spec):
        return sorted(
            (int(size), int(split)) for size, split in spec.iteration_space.values()
        )

    def sizes_differing_on_cores_0_and_1(spec):
        return [
            int(spec.iteration_space[sym][0])
            for sym, slot in spec.core_id_to_work_slice.items()
            if slot.subs(_CORE_ID, 0) != slot.subs(_CORE_ID, 1)
        ]

    assert size_splits(matmul_specs[0]) == [(8, 4), (32, 1), (32, 1), (128, 2)]
    assert size_splits(pointwise_specs[0]) == [(8, 4), (32, 2), (128, 1)]
    assert sizes_differing_on_cores_0_and_1(matmul_specs[0]) == [128]
    assert sizes_differing_on_cores_0_and_1(pointwise_specs[0]) == [8]


@pytest.mark.parametrize("pair_extent,offset", [(2, 0), (3, 0), (2, 1)])
def test_q_rope_ownership_keeps_the_whole_pair_in_its_slice(pair_extent, offset):
    row, head, pair, feature = map(Symbol, ("row", "head", "pair", "feature"))
    view = _view({0: 8, 1: 4}, {0: Mod(_CORE_ID, 8), 1: floor(_CORE_ID / 8)}, 32)
    coordinates = [row, 2 * head + pair + offset, feature]
    original_coordinates = list(coordinates)
    extents = {row: 512, head: 8, pair: pair_extent, feature: 64}

    if pair_extent != 2 or offset:
        # The zero-pair line fits, but the full rectangle crosses a slice.
        with pytest.raises(ValueError, match="cannot map device dimension 1"):
            work_division_from_view(view, [512, 16, 64], coordinates, extents)
    else:
        division = work_division_from_view(view, [512, 16, 64], coordinates, extents)
        assert division.work_slices == {row: 8, head: 4}
        assert division.physical_core_count == 32
        for core in range(32):
            owners = {
                loop: int(owner.xreplace({_CORE_ID: core}))
                for loop, owner in division.core_id_to_work_slice.items()
            }
            assert owners == {row: core % 8, head: core // 8}
            for h in range(2 * owners[head], 2 * (owners[head] + 1)):
                for p in range(2):
                    assert (2 * h + p) // 4 == core // 8
    assert coordinates == original_coordinates, "proof changed the tensor access"


def test_diagonal_access_cannot_become_a_complete_relayout_source():
    loop = Symbol("loop")
    owner = Mod(_CORE_ID, 2)
    division = TensorWorkDivision({loop: 2}, {loop: owner}, num_cores=2)
    diagonal = PerCoreView(((0, 2), (1, 2)), ((0, owner), (1, owner)), num_cores=2)

    # Projection may describe a diagonal read. It does not authorize treating
    # its two accessed cells as the complete four-cell physical buffer.
    assert (
        core_mapping_module.decompose_fused_split_view(
            loop, 2, owner, division, {loop: 2}, (2, 2), (loop, loop), 2
        )
        is None
    )
    assert not lx_relayout_module.movement_supported(
        diagonal, PerCoreView((), (), num_cores=2), 2, 2
    )


def test_full_replica_movement_tracks_ownership_flag():
    source = _view({0: 2}, {0: Mod(_CORE_ID, 2)}, 2)
    destination = _view({}, {}, 32)
    for enabled in (False, True, False):
        with config.patch(lx_extended_ownership=enabled):
            assert (
                lx_relayout_module.movement_supported(source, destination, 2, 32)
                is enabled
            )


def test_lx_relayout_activation_policy_is_source_wide():
    dep = SimpleNamespace(name="input", is_indirect=lambda: False)
    graph = SimpleNamespace(graph_inputs={"input": None}, operations=[])
    producer = SimpleNamespace()
    with (
        mock_patch.object(lx_relayout_module, "is_restickify_op", return_value=True),
        mock_patch.object(
            lx_relayout_module,
            "op_read_writes",
            return_value=SimpleNamespace(reads=[dep]),
        ),
        mock_patch.object(lx_relayout_module, "MemoryDep", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "ComputedBuffer", SimpleNamespace),
    ):
        assert not lx_relayout_module._is_activation_source(graph, {}, producer)
        assert lx_relayout_module._is_activation_source(graph, {"input": dep}, producer)
        mutation = SimpleNamespace(
            layout=SimpleNamespace(
                get_buffer=lambda: SimpleNamespace(get_name=lambda: "input")
            ),
            loop_member=None,
        )
        with (
            config.patch(lx_extended_ownership=True),
            mock_patch.object(
                lx_relayout_module, "MutationLayoutSHOULDREMOVE", SimpleNamespace
            ),
        ):
            graph.operations = [mutation, producer, mutation]
            assert lx_relayout_module._is_activation_source(graph, {}, producer)
            graph.operations = [producer, mutation]
            assert not lx_relayout_module._is_activation_source(graph, {}, producer)


@config.patch({"sencores": 32, "lx_planner_relayout": True})
@pytest.mark.parametrize(
    "reader", ["collapsed", "split_matmul", "pointwise", "reduction"]
)
def test_lx_relayout_planner_uses_projected_read_ownership(reader):
    m, n = Symbol("m"), Symbol("n")
    source_cores = 32 if reader == "collapsed" else 8
    if reader == "collapsed":
        source_view = _view({1: 32}, {1: Mod(_CORE_ID, 32)}, 32)
        destination_view = _view({0: 32}, {0: Mod(_CORE_ID, 32)}, 32)
        coordinates, space = [m, m], {m: 32}
        assert source_view != destination_view
        assert work_division_from_view(
            source_view, [32, 32], coordinates, space
        ).same_ownership(
            work_division_from_view(destination_view, [32, 32], coordinates, space)
        )
    else:
        source_view = _view({0: 8}, {0: _CORE_ID}, 8)
        destination_view = _view(
            {0: 8, 1: 4}, {0: Mod(_CORE_ID, 8), 1: floor(_CORE_ID / 8)}, 32
        )
        coordinates, space = [m, n], {m: 32, n: 32}

    source_dep = SimpleNamespace(name="source", is_indirect=lambda: False)
    producer = SimpleNamespace(
        layout=SimpleNamespace(
            offset=0,
            size=[32, 32],
            stride=[32, 1],
            device_layout=SimpleNamespace(device_size=[32, 32]),
        ),
        data=SimpleNamespace(),
        get_name=lambda: "source",
    )
    consumer = SimpleNamespace(
        layout=SimpleNamespace(),
        data=(
            object()
            if reader == "reduction"
            else SimpleNamespace(ranges=[32, 32], reduction_ranges=[32])
        ),
        get_name=lambda: "consumer",
    )
    graph = SimpleNamespace(operations=[producer, consumer])

    def read_writes(op):
        if op is producer:
            return SimpleNamespace(reads=[], writes=[source_dep])
        reads = [source_dep]
        if reader == "split_matmul":
            reads.append(SimpleNamespace(name="weight", is_indirect=lambda: False))
        return SimpleNamespace(reads=reads, writes=[])

    with (
        mock_patch.object(lx_relayout_module, "MemoryDep", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "ComputedBuffer", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "FixedTiledLayout", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "Pointwise", SimpleNamespace),
        # This fixture tests projected ownership with synthetic access geometry.
        mock_patch.object(lx_relayout_module, "is_partial_lx_read", return_value=False),
        mock_patch.object(
            lx_relayout_module, "op_read_writes", side_effect=read_writes
        ),
        mock_patch.object(
            lx_relayout_module,
            "_per_core_view_on_buf",
            side_effect=[
                (source_view, False, True),
                (destination_view, reader == "split_matmul", True),
            ],
        ),
        mock_patch.object(
            lx_relayout_module,
            "_op_num_cores",
            side_effect=lambda op: source_cores if op is producer else 32,
        ),
        mock_patch.object(
            lx_relayout_module,
            "_is_matmul_op",
            side_effect=lambda op: op is consumer and reader == "split_matmul",
        ),
        mock_patch.object(
            lx_relayout_module, "try_device_coordinates", return_value=coordinates
        ),
        mock_patch.object(
            lx_relayout_module, "iteration_space_from_op", return_value=space
        ),
        mock_patch.object(lx_relayout_module, "is_restickify_op", return_value=False),
        mock_patch.object(lx_relayout_module, "partition_footprint", return_value=128),
    ):
        plans = lx_relayout_module.collect_lx_relayout_plans(graph)
        if reader in ("collapsed", "reduction"):
            assert plans == []
        else:
            assert len(plans) == 1
            assert plans[0].num_cores == source_cores
            assert plans[0].destination_view.same_partition(destination_view)


@contextmanager
def _fake_relayout_graph(
    source_view,
    destination_view,
    *,
    source_cores,
    consumer_cores,
    consumer_reads=("source",),
    is_matmul=False,
    consumer_layout=None,
    footprints=(128, 128),
):
    """Drive collect_lx_relayout_plans over a two-op fake graph.

    A producer writing "source" feeds one consumer. The per-core views, the
    core counts, the consumer's read list (dep names: "source", "weight", or
    the indirect "idx") and the matmul flag are the knobs; the IR classes the
    collector isinstance-checks are patched to SimpleNamespace, as in
    test_lx_relayout_planner_uses_projected_read_ownership. The source dep
    reports the producer's full extent, so the collector takes the ordinary
    full-read path rather than the partial-read certificate (which needs a
    real FixedTiledLayout). ``footprints`` feeds partition_footprint in call
    order (source, then destination); an exception in it is raised from that
    call. Yields the graph to hand to collect_lx_relayout_plans.
    """

    device_size = [32, 32]
    deps = {
        "source": SimpleNamespace(
            name="source",
            is_indirect=lambda: False,
            get_numel=lambda: math.prod(device_size),
        ),
        "weight": SimpleNamespace(name="weight", is_indirect=lambda: False),
        "idx": SimpleNamespace(name="idx", is_indirect=lambda: True),
    }
    producer = SimpleNamespace(
        layout=SimpleNamespace(
            size=device_size,
            device_layout=SimpleNamespace(device_size=device_size),
        ),
        data=SimpleNamespace(),
        get_name=lambda: "source",
    )
    consumer = SimpleNamespace(
        layout=SimpleNamespace() if consumer_layout is None else consumer_layout,
        data=SimpleNamespace(),
        get_name=lambda: "consumer",
    )
    reads = [deps[name] for name in consumer_reads]

    def read_writes(op):
        if op is producer:
            return SimpleNamespace(reads=[], writes=[deps["source"]])
        return SimpleNamespace(reads=list(reads), writes=[])

    m, n = Symbol("m"), Symbol("n")
    with (
        mock_patch.object(lx_relayout_module, "MemoryDep", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "ComputedBuffer", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "FixedTiledLayout", SimpleNamespace),
        mock_patch.object(lx_relayout_module, "Pointwise", SimpleNamespace),
        mock_patch.object(
            lx_relayout_module, "op_read_writes", side_effect=read_writes
        ),
        mock_patch.object(
            lx_relayout_module,
            "_per_core_view_on_buf",
            side_effect=[(source_view, False, True), (destination_view, False, True)],
        ),
        mock_patch.object(
            lx_relayout_module,
            "_op_num_cores",
            side_effect=lambda op: source_cores if op is producer else consumer_cores,
        ),
        mock_patch.object(
            lx_relayout_module, "_is_matmul_op", side_effect=lambda op: is_matmul
        ),
        mock_patch.object(
            lx_relayout_module, "try_device_coordinates", return_value=[m, n]
        ),
        mock_patch.object(
            lx_relayout_module, "iteration_space_from_op", return_value={m: 32, n: 32}
        ),
        mock_patch.object(lx_relayout_module, "is_restickify_op", return_value=False),
        mock_patch.object(
            lx_relayout_module, "partition_footprint", side_effect=list(footprints)
        ),
    ):
        yield SimpleNamespace(operations=[producer, consumer])


@config.patch({"sencores": 32, "lx_planner_relayout": True})
@pytest.mark.parametrize(
    "reader",
    ["reads_twice", "mutation_layout", "indirect_access", "matmul_one_input"],
)
def test_lx_relayout_planner_rejects_unsupported_consumers(caplog, reader):
    """collect_lx_relayout_plans declines the whole group, with the documented
    reason, for a consumer it cannot legally rewire onto a relayout copy --
    one bad consumer shape per case on _fake_relayout_graph."""

    source_view = _view({0: 8}, {0: _CORE_ID}, 8)
    destination_view = _view(
        {0: 8, 1: 4}, {0: Mod(_CORE_ID, 8), 1: floor(_CORE_ID / 8)}, 32
    )
    consumer_reads = {
        "reads_twice": ("source", "source"),
        "mutation_layout": ("source",),
        "indirect_access": ("source", "idx"),
        "matmul_one_input": ("source",),
    }[reader]
    expected = {
        "reads_twice": "consumer reads the source more than once",
        "mutation_layout": "consumer is not a supported computed buffer",
        "indirect_access": "consumer uses indirect access",
        "matmul_one_input": "matmul consumer does not have two inputs",
    }[reader]

    with (
        _fake_relayout_graph(
            source_view,
            destination_view,
            source_cores=8,
            consumer_cores=32,
            consumer_reads=consumer_reads,
            is_matmul=reader == "matmul_one_input",
            consumer_layout=(
                object.__new__(lx_relayout_module.MutationLayoutSHOULDREMOVE)
                if reader == "mutation_layout"
                else None
            ),
        ) as graph,
        caplog.at_level(logging.DEBUG, logger="spyre.inductor.lx_relayout"),
    ):
        plans = lx_relayout_module.collect_lx_relayout_plans(graph)

    assert plans == []
    assert any(expected in record.message for record in caplog.records)


@config.patch({"sencores": 32, "lx_planner_relayout": True})
@pytest.mark.parametrize("shape", ["broadcast", "gather"])
def test_lx_relayout_planner_rejects_uneven_grouped_movement(caplog, shape):
    """#3440's two grouped-movement rejections, driven through the real
    collector: an uneven broadcast and an uneven gather must each decline
    with their own specific reason, not a generic fallback one."""

    if shape == "broadcast":
        source_view = _view({0: 4}, {0: Mod(_CORE_ID, 4)}, 4)
        destination_view = _view(
            {0: 4},
            {
                0: Piecewise(
                    (0, _CORE_ID < 12),
                    (1, _CORE_ID < 20),
                    (2, _CORE_ID < 28),
                    (3, True),
                )
            },
            32,
        )
        source_cores, consumer_cores, matmul = 4, 32, False
        expected = "grouped destination does not evenly broadcast the source"
    else:
        source_view = _view({0: 8}, {0: _CORE_ID}, 8)
        destination_view = _view({0: 3}, {0: Mod(_CORE_ID, 3)}, 8)
        source_cores, consumer_cores, matmul = 8, 8, True
        expected = "grouped destination does not evenly contract the source"

    with (
        _fake_relayout_graph(
            source_view,
            destination_view,
            source_cores=source_cores,
            consumer_cores=consumer_cores,
            consumer_reads=("source", "weight") if matmul else ("source",),
            is_matmul=matmul,
        ) as graph,
        caplog.at_level(logging.DEBUG, logger="spyre.inductor.lx_relayout"),
    ):
        plans = lx_relayout_module.collect_lx_relayout_plans(graph)

    assert plans == []
    assert any(expected in record.message for record in caplog.records)


@pytest.mark.parametrize("side", ["source", "destination"])
def test_lx_relayout_planner_rejects_an_unmeasurable_footprint(caplog, side):
    """The collector measures footprint on both the source and destination
    views before placement; either one failing to size must decline the
    group rather than place an unsized copy. The destination case is run
    with the source measurement succeeding, to isolate that branch."""

    source_view = _view({0: 8}, {0: _CORE_ID}, 8)
    destination_view = _view(
        {0: 8, 1: 4}, {0: Mod(_CORE_ID, 8), 1: floor(_CORE_ID / 8)}, 32
    )
    unmeasurable = ValueError("no complete stick axis")

    with (
        _fake_relayout_graph(
            source_view,
            destination_view,
            source_cores=8,
            consumer_cores=32,
            footprints=(unmeasurable,) if side == "source" else (128, unmeasurable),
        ) as graph,
        caplog.at_level(logging.DEBUG, logger="spyre.inductor.lx_relayout"),
    ):
        plans = lx_relayout_module.collect_lx_relayout_plans(graph)

    assert plans == []
    assert any(
        f"{side} footprint is unavailable" in record.message
        for record in caplog.records
    )


def _placed_relayout_plan(**overrides):
    fields = dict(
        source_name="source",
        consumer_names=("consumer",),
        source_view=_SOURCE_VIEW,
        destination_view=_DESTINATION_VIEW,
        num_cores=8,
        source_address=0,
        destination_address=128,
        source_footprint_bytes=128,
        destination_footprint_bytes=128,
    )
    fields.update(overrides)
    return LXRelayoutPlan(**fields)


def _materialize_test_graph(*, source_lx_address=0, source_view=_SOURCE_VIEW):
    source_layout = SimpleNamespace(
        allocation={"lx": source_lx_address}, lx_view=source_view
    )
    buffers = {
        "source": SimpleNamespace(layout=source_layout, get_name=lambda: "source"),
        # materialize_lx_relayouts walks each consumer's reads through
        # op_read_writes before editing; a consumer with no reads keeps the
        # guards under test as the only thing that can refuse the plan.
        "consumer": SimpleNamespace(
            layout=SimpleNamespace(allocation={}),
            get_name=lambda: "consumer",
            get_read_writes=lambda: SimpleNamespace(reads=[], writes=[]),
        ),
    }
    return SimpleNamespace(get_buffer=buffers.__getitem__)


@pytest.mark.parametrize(
    ("bad_plan", "match"),
    [
        (
            lambda: _placed_relayout_plan(source_address=None),
            "missing an allocated address",
        ),
        (
            lambda: _placed_relayout_plan(destination_view=_SOURCE_VIEW),
            "identical source and destination",
        ),
    ],
    ids=["no_address", "no_movement"],
)
def test_materialize_lx_relayouts_rejects_an_unplaceable_plan(bad_plan, match):
    """materialize_lx_relayouts's own guards, direct: a plan the allocator never
    finished placing, or one whose two views are the same physical partition
    (checked via a differently spelled but equal view, not identity), must
    both refuse before touching the graph."""

    with (
        mock_patch(
            "torch_spyre._inductor.scratchpad.graph_editor.GraphEditor"
        ) as editor_cls,
        pytest.raises(RuntimeError, match=match),
    ):
        lx_relayout_module.materialize_lx_relayouts(
            _materialize_test_graph(), [bad_plan()]
        )
    editor_cls.return_value.insert_clone_before_consumers.assert_not_called()


def test_materialize_lx_relayouts_rejects_a_source_that_moved():
    """The placed source's real committed state must match what the plan was
    built against; a moved address is refused the same way a lost or
    disagreeing physical view is."""

    with (
        mock_patch("torch_spyre._inductor.scratchpad.graph_editor.GraphEditor"),
        pytest.raises(RuntimeError, match="disagrees with its plan"),
    ):
        lx_relayout_module.materialize_lx_relayouts(
            _materialize_test_graph(source_lx_address=64), [_placed_relayout_plan()]
        )


def test_materialize_lx_relayouts_refuses_to_run_twice():
    """Materializing an already-materialized graph would stack a second copy
    on top of the first."""

    graph = _materialize_test_graph()
    setattr(graph, lx_relayout_module._REGISTRY, {("a", "b"): ("copy", object())})
    with pytest.raises(RuntimeError, match="already materialized"):
        lx_relayout_module.materialize_lx_relayouts(graph, [_placed_relayout_plan()])


def _completed_route_spec(
    source,
    destination,
    shape,
    coords,
    space,
    routes,
    destination_offset,
    reduction=None,
):
    """Build a routed identity, preserving each fixture's original LX offset."""

    extents = {dim: extent for dim, (extent, _) in space.items()}
    base = TensorArg(True, -1, DataFormats.SEN169_FP16, shape, coords, {"lx": 0})
    return OpSpec(
        IDENTITY_OP,
        False,
        space,
        [
            replace(
                base,
                work_division=work_division_from_view(source, shape, coords, extents),
            ),
            replace(
                base,
                is_input=False,
                allocation={"lx": destination_offset},
                work_division=work_division_from_view(
                    destination, shape, coords, extents
                ),
            ),
        ],
        {LX_RELAYOUT_INFO_KEY: True},
        completed_producer_cores=tuple(core for core, _ in routes),
        completed_reduction_positions=reduction.core_slots if reduction else (),
    )


def _compile_spec(spec, normalize=True):
    if normalize:
        simplify_op_spec(spec)
    payload, *_ = compile_op_spec(0, spec, [])
    root = next(iter(payload.values()))
    dsc = next(iter(root["dscs_"][0].values()))
    return root, [
        node for node in dsc["scheduleTree_"] if node["nodeType_"] == "allocate"
    ]


def test_lx_relayout_normalizes_ownership_and_lowers_only_in_superdsc():
    m, n = Symbol("m"), Symbol("n")
    source_view = PerCoreView(
        ((1, 4), (2, 2)),
        ((1, floor(_CORE_ID / 2)), (2, Mod(_CORE_ID, 2))),
        num_cores=8,
    )
    destination_view = PerCoreView(
        ((1, 2), (2, 4)),
        ((1, Mod(_CORE_ID, 2)), (2, floor(_CORE_ID / 2))),
        num_cores=8,
    )
    coordinates = [Mod(n, 32), floor(n / 32), Mod(m, 64)]
    base = TensorArg(
        True, -1, DataFormats.SEN169_FP16, [32, 8, 64], coordinates, {"lx": 0}
    )
    args = [
        replace(
            base,
            work_division=work_division_from_view(
                source_view, base.device_size, coordinates, {m: 64, n: 256}
            ),
        ),
        replace(
            base,
            is_input=False,
            allocation={"lx": 256},
            work_division=work_division_from_view(
                destination_view,
                base.device_size,
                coordinates,
                {m: 64, n: 256},
            ),
        ),
    ]
    spec = OpSpec(
        IDENTITY_OP,
        False,
        {n: (256, 8), m: (64, 1)},
        args,
        {LX_RELAYOUT_INFO_KEY: True},
    )
    root, allocations = _compile_spec(spec)
    assert spec.op == IDENTITY_OP
    assert set(root["dscs_"][0]) == {"shuffle"}
    assert root["dscs_"][0]["shuffle"]["labeledDs_"][0]["dsType_"] == "OUTPUT"
    assert [arg.work_division.work_slices for arg in spec.args] == [
        {Symbol("z0"): 4, m: 2},
        {Symbol("z0"): 2, m: 4},
    ]
    assert root["numWkSlicesPerDim_"] == {"mb": 1, "x": 8, "out": 1}
    maps = [node["coordinates_"]["coreIdToWkSlice_"] for node in allocations]
    assert [maps[0][str(i)]["x"] for i in range(8)] == [i // 2 for i in range(8)]
    assert [maps[0][str(i)]["out"] for i in range(8)] == [i % 2 for i in range(8)]
    assert [maps[1][str(i)]["x"] for i in range(8)] == [i % 2 for i in range(8)]
    assert [maps[1][str(i)]["out"] for i in range(8)] == [i // 2 for i in range(8)]
    coord_info = [node["coordinates_"]["coordInfo"] for node in allocations]
    assert coord_info[0]["x"]["folds"]["dim_prop_func"][0]["Affine"]["alpha_"] == 2
    assert coord_info[1]["x"]["folds"]["dim_prop_func"][0]["Affine"]["alpha_"] == 4
    with pytest.raises(ValueError, match="cannot map device dimension"):
        work_division_from_view(
            source_view,
            base.device_size,
            [Integer(0), m + n, Integer(0)],
            {m: 64, n: 256},
        )

    for arg in spec.args:
        arg.work_division = None
    spec.op_info = {}
    ordinary_root, ordinary_allocations = _compile_spec(spec, normalize=False)
    ordinary_sdsc, _ = parse_op_spec(spec)
    assert set(ordinary_root["dscs_"][0]) == {IDENTITY_OP}
    assert all(arg.work_division is not None for arg in ordinary_sdsc.args)
    assert all(
        not node["coordinates_"]["coreIdToWkSlice_"] for node in ordinary_allocations
    )

    old, inner, outer = Symbol("old"), Symbol("inner"), Symbol("outer")
    remapped = replace(
        base,
        work_division=TensorWorkDivision({old: 16}, {old: Mod(_CORE_ID, 16)}),
    )
    assert remapped.work_division is not None
    remapped.work_division = remap_work_division(
        remapped.work_division, {old: ((inner, 2), (outer, 8))}
    )
    core_three = {
        dim: int(slot.xreplace({_CORE_ID: 3}))
        for dim, slot in remapped.work_division.core_id_to_work_slice.items()
    }
    assert core_three == {inner: 1, outer: 1}


@config.patch(
    {
        "sencores": 8,
        "lx_planning": True,
        "allow_all_ops_in_lx_planning": True,
        "lx_planner_relayout": True,
        # LX relayout needs a paired-buffer-capable solver; only the greedy
        # solver supports paired buffers. Pin it explicitly so this test
        # keeps exercising relayout regardless of the default layout_solver.
        "layout_solver": "greedy",
        "co_optimizing_lx_planning": False,
    }
)
@pytest.mark.parametrize(
    "second_consumer",
    [
        "pointwise",
        "duplicate_pointwise",
        "matmul_lhs",
        "matmul_rhs",
    ],
)
def test_lx_relayout_consumers_share_destination_view(second_consumer):
    """Compile every foundation operation class through one relayout source.

    This compact corpus covers ordinary pointwise (distinct and repeated
    reads), BMM on either operand, and the relayout identity that connects
    their differing LX views.
    """

    torch.manual_seed(0)
    m_size = 64 if second_consumer == "matmul_rhs" else 32
    x = torch.randn(8, m_size, 64, dtype=torch.float16)
    weight = torch.randn(8, 64, m_size, dtype=torch.float16)
    for name, size in (
        ("B", 8),
        ("M", m_size),
        ("K", 64),
        ("N", m_size),
        ("L", 64),
    ):
        _declare_tensor_dim(name, size)

    shares_destination = second_consumer != "matmul_rhs"

    def fn(x, weight):
        with spyre_hint(work_div={"B": 4, "M": 2}):
            hidden = torch.neg(x)
        with spyre_hint(work_div={"B": 2, "M": 4}):
            pointwise = torch.relu(hidden)
        second_work_div = {"B": 2, "M": 4} if shares_destination else {"B": 8}
        with spyre_hint(work_div=second_work_div):
            if second_consumer == "matmul_lhs":
                second = torch.bmm(hidden, weight)
            elif second_consumer == "matmul_rhs":
                second = torch.bmm(weight, hidden)
            elif second_consumer == "duplicate_pointwise":
                second = hidden + hidden
            else:
                second = torch.abs(hidden)
        return pointwise, second

    device_x = _name_tensor_dims(x.to("spyre"), ["B", "M", "K"])
    weight_dims = (
        ["B", "L", "M"] if second_consumer == "matmul_rhs" else ["B", "K", "N"]
    )
    device_weight = _name_tensor_dims(weight.to("spyre"), weight_dims)
    torch._inductor.codecache.FxGraphCache.clear()
    actual, code = run_and_get_code(
        torch.compile(fn, dynamic=False, options={"epilogue_fusion": False}),
        device_x,
        device_weight,
    )
    for index, (got, expected) in enumerate(zip(actual, fn(x, weight))):
        tolerance = (
            {"rtol": 2e-2, "atol": 1e-1}
            if index == 1 and second_consumer.startswith("matmul")
            else {}
        )
        torch.testing.assert_close(got.cpu(), expected, **tolerance)
    generated = "\n".join(code)
    identities = [
        block for block in generated.split("OpSpec(") if "op='identity'" in block[:100]
    ]
    ordinary = [
        block
        for block in generated.split("OpSpec(")
        if "op='" in block[:100] and "op='identity'" not in block[:100]
    ]
    assert all("work_division=" not in block for block in ordinary)
    divisions = [
        re.findall(r"TensorWorkDivision\(work_slices=\{([^}]*)", block)
        for block in identities
    ]
    expected_copies = 1 if shares_destination else 2
    assert len(divisions) == expected_copies
    assert all(len(pair) == 2 for pair in divisions)
    assert {pair[0] for pair in divisions} == {"sympify('c1'): 2, sympify('c0'): 4"}
    expected_destinations = {"sympify('c1'): 4, sympify('c0'): 2"}
    if not shares_destination:
        expected_destinations.add("sympify('c0'): 8")
    assert {pair[1] for pair in divisions} == expected_destinations


@config.patch(
    {
        "sencores": 32,
        "lx_planning": True,
        "allow_all_ops_in_lx_planning": True,
        "lx_planner_relayout": True,
        "layout_solver": "greedy",
        "co_optimizing_lx_planning": False,
    }
)
@pytest.mark.parametrize(
    "broadcast", [False, True], ids=["gather", "broadcast_2_to_32"]
)
def test_grouped_lx_relayout_device(broadcast):
    """Check numerical results, exact core domains, and the emitted LX copy.

    Gather assembles eight key fragments within each head. Broadcast keeps
    two complete output-column slices and sends each to sixteen consumers.
    Neither case may silently fall back to an HBM copy.
    """

    torch.manual_seed(0)
    if broadcast:
        batch, query, key, width = 1, 16, 64, 128
        producer = {"D": 2}
        consumer = {"Lq": 16, "D": 2}
        source_cores = 2
    else:
        batch, query, key, width = 4, 8, 128, 64
        producer = {"H": 4, "Lk": 8}
        consumer = {"H": 4, "Lq": 8}
        source_cores = 32
    value = torch.randn(batch, key, width, dtype=torch.float16)
    attention = torch.randn(batch, query, key, dtype=torch.float16)
    for name, size in (("H", batch), ("Lk", key), ("Lq", query), ("D", width)):
        _declare_tensor_dim(name, size)

    def fn(value, attention):
        with spyre_hint(work_div=producer):
            hidden = torch.neg(value)
        with spyre_hint(work_div=consumer):
            return torch.bmm(attention, hidden)

    device_args = (
        _name_tensor_dims(value.to("spyre"), ["H", "Lk", "D"]),
        _name_tensor_dims(attention.to("spyre"), ["H", "Lq", "Lk"]),
    )
    torch._inductor.codecache.FxGraphCache.clear()
    with _emitted_kernels() as kernels:
        actual, code = run_and_get_code(
            torch.compile(fn, dynamic=False, options={"epilogue_fusion": False}),
            *device_args,
        )
    torch.testing.assert_close(actual.cpu(), fn(value, attention), rtol=2e-2, atol=2e-1)
    relayouts = [
        block
        for block in "\n".join(code).split("OpSpec(")
        if "op='identity'" in block[:100]
        and block.count("allocation={'lx':") == 2
        and block.count("TensorWorkDivision(") == 2
    ]
    assert len(relayouts) == 1
    domains = re.findall(r"num_cores=(\d+)", relayouts[0])
    assert domains == [str(source_cores), "32"]
    # The text parse above checks the lowered shape; this independently
    # verifies the real planner certification (is_lx_relayout_identity).
    _assert_lx_only_relayout_kernels(kernels)


@config.patch(
    {
        "sencores": 32,
        "lx_planning": True,
        "allow_all_ops_in_lx_planning": True,
        "layout_solver": "greedy",
        "co_optimizing_lx_planning": False,
    }
)
@pytest.mark.parametrize("reader", ["pointwise", "split_matmul", "restickify"])
@pytest.mark.parametrize("enabled", [False, True])
def test_lx_relayout_read_expansion_device(reader, enabled):
    """A reader's own reduction does not make its input partial."""
    torch.manual_seed(0)
    value = torch.randn(8, 128, 256, dtype=torch.float16) * 0.01
    if reader != "split_matmul":
        # Exact in IEEE and device FP16; distinguish movement from input rounding.
        value = (
            ((torch.arange(value.numel()) % 127 - 63) / 64).half().reshape(value.shape)
        )
    weight = torch.randn(8, 256, 64, dtype=torch.float16) * 0.01
    for name, size in (("H", 8), ("M", 128), ("K", 256), ("N", 64)):
        _declare_tensor_dim(name, size)

    def fn(value, weight):
        with spyre_hint(work_div={"H": 8}):
            hidden = -value
        with spyre_hint(work_div={"H": 8, "M" if reader == "pointwise" else "K": 4}):
            if reader == "restickify":
                return hidden.transpose(1, 2).contiguous()
            return (
                torch.bmm(hidden, weight)
                if reader == "split_matmul"
                else torch.relu(hidden)
            )

    args = (
        _name_tensor_dims(value.to("spyre"), ["H", "M", "K"]),
        _name_tensor_dims(weight.to("spyre"), ["H", "K", "N"]),
    )
    if reader != "split_matmul":
        torch.testing.assert_close(args[0].cpu(), value, rtol=0, atol=0)
    torch._dynamo.reset()
    torch._inductor.codecache.FxGraphCache.clear()
    with (
        config.patch(lx_planner_relayout=enabled),
        _emitted_kernels() as kernels,
        _capture_backend_output_dirs() as directories,
    ):
        actual, code = run_and_get_code(
            torch.compile(fn, dynamic=False, options={"epilogue_fusion": False}), *args
        )
    tolerance = 2e-2 if reader == "split_matmul" else 0
    torch.testing.assert_close(
        actual.cpu(), fn(value, weight), rtol=tolerance, atol=tolerance
    )
    copies = [
        block
        for block in "\n".join(code).split("OpSpec(")
        if "op='identity'" in block[:100]
        and block.count("allocation={'lx':") == 2
        and block.count("TensorWorkDivision(") == 2
    ]
    assert len(copies) == int(enabled)
    if enabled:
        assert re.findall(r"num_cores=(\d+)", copies[0]) == ["8", "32"]
        # The text parse above checks the lowered shape; this independently
        # verifies the real planner certification (is_lx_relayout_identity).
        _assert_lx_only_relayout_kernels(kernels)
    if reader == "split_matmul":
        matmuls = [
            root
            for directory in directories
            for path in directory.glob("sdsc_*.json")
            for name, root in json.loads(path.read_text()).items()
            if name.endswith(BATCH_MATMUL_OP)
        ]
        assert len(matmuls) == 1
        assert matmuls[0]["numCoresUsed_"] == 32
        assert matmuls[0]["numWkSlicesPerDim_"]["in"] == 4


@config.patch(
    {
        "sencores": 32,
        "lx_planning": True,
        "allow_all_ops_in_lx_planning": True,
        "layout_solver": "greedy",
        "co_optimizing_lx_planning": False,
    }
)
@pytest.mark.parametrize("enabled", [False, True])
def test_unhinted_moe_down_route_preserves_the_chosen_split(enabled):
    """Keep the chosen E=2 down->route split while changing only its storage.

    The only loop is the two-expert for_each_tile; there is deliberately no work
    division hint. The cost model chooses T=4, H=4 and reduction=2 in both
    modes. ON gathers four finished H pieces into each reader's row slice;
    OFF retains the HBM boundary. No change to the chooser is required.
    """

    experts, tokens, intermediate, hidden = 2, 64, 128, 256
    # Distinct, exact normal FP16 sums: a lost piece cannot pass as rounding.
    rows = torch.arange(experts * tokens)
    tags = (2.0 ** (rows // 16 - 4) * (1 + 2 * ((rows // 8) % 2))).half()
    activations = (
        tags.reshape(experts, tokens, 1).expand(-1, -1, intermediate).contiguous()
    )
    column_tags = (1 + 2 * (torch.arange(hidden) // 64)).half()
    amplitudes = (2 ** (torch.arange(intermediate) // 64)).half()
    weights = (
        (amplitudes[:, None] * column_tags / intermediate)[None]
        .expand(experts, -1, -1)
        .contiguous()
    )
    routes = torch.full((experts, tokens, 1), 0.5, dtype=torch.float16)

    def fn(activations, weights, routes):
        def body(_, ops):
            act_tile, weight_tile, route_tile = ops
            return None, torch.bmm(act_tile, weight_tile) * route_tile

        _, out = for_each_tile(
            body, (activations, weights, routes), dims=(0, 0, 0), tile_size=1, out_dim=0
        )
        return out

    def reference(activations, weights, routes):
        return torch.bmm(activations, weights) * routes

    device_args = (
        activations.to("spyre"),
        weights.to("spyre"),
        routes.to("spyre"),
    )
    torch._inductor.codecache.FxGraphCache.clear()
    with (
        config.patch(lx_planner_relayout=enabled),
        _emitted_kernels() as kernels,
        _capture_backend_output_dirs() as directories,
        _captured_completed_reduction_routes() as route_calls,
    ):
        actual, _ = run_and_get_code(
            torch.compile(
                fn,
                dynamic=False,
                fullgraph=True,
                options={"epilogue_fusion": False},
            ),
            *device_args,
        )
    torch.testing.assert_close(
        actual.cpu(), reference(activations, weights, routes), rtol=0, atol=0
    )
    specs = [spec for kernel in kernels for spec in _iter_op_specs(kernel.op_specs)]
    bmm_specs = [spec for spec in specs if spec.op == BATCH_MATMUL_OP]
    assert len(bmm_specs) == 1
    # Alignment can append range-1 loops for elided device dimensions. Check
    # the requested T4/H4/K2 division, not the number of aligned loop symbols.
    splits = [split for _, split in bmm_specs[0].iteration_space.values()]
    assert [split for split in splits if split > 1] == [4, 4, 2]
    assert math.prod(splits) == config.sencores
    down_arg = next(arg for arg in bmm_specs[0].args if not arg.is_input)
    # The two K halves of each output slice sit on neighbouring cores, so their
    # partial sums cross one ring hop and the pairs never share a ring segment.
    output_dims = [
        dim
        for dim, (_, split) in bmm_specs[0].iteration_space.items()
        if split > 1
        and any(
            dim in coordinate.free_symbols for coordinate in down_arg.device_coordinates
        )
    ]
    partners = {}
    for core in range(config.sencores):
        owner = tuple(
            int(
                bmm_specs[0]
                .core_id_to_work_slice[dim]
                .xreplace({Symbol("core_id"): core})
            )
            for dim in output_dims
        )
        partners.setdefault(owner, []).append(core)
    pairs = [[core, core + 1] for core in range(0, config.sencores, 2)]
    assert sorted(partners.values()) == pairs
    (k_dim,) = [
        dim
        for dim, (_, split) in bmm_specs[0].iteration_space.items()
        if split > 1 and dim not in output_dims
    ]
    finishers = tuple(
        core
        for core in range(config.sencores)
        if int(
            bmm_specs[0]
            .core_id_to_work_slice[k_dim]
            .xreplace({Symbol("core_id"): core})
        )
        == 1
    )
    assert len(finishers) == config.sencores // 2
    # The emitted SDSC gives K's split to `in`, not to the restored unit loop.
    (bmm_sdsc,) = [
        root
        for directory in directories
        for path in directory.glob("sdsc_*.json")
        for name, root in json.loads(path.read_text()).items()
        if name.endswith(BATCH_MATMUL_OP)
    ]
    assert bmm_sdsc["numWkSlicesPerDim_"]["in"] == 2
    if enabled:
        copies = [spec for spec in specs if spec.completed_producer_cores]
        assert len(copies) == 1
        copy = copies[0]
        assert set(down_arg.allocation) == {"lx"}
        assert copy.args[0].allocation == down_arg.allocation
        assert set(copy.args[-1].allocation) == {"lx"}
        # The core at the last K position holds each finished piece, whatever
        # its core id.
        assert copy.completed_producer_cores == finishers
        # native_routes is derive_completed_reduction_routes's own return
        # value, computed before lowering; only its keys (producer cores)
        # reach the OpSpec, not the reader lists. This checks the planner's
        # output on this fixture, not an end-to-end routing check -- unlike
        # the removed prodConsList, which DeepTools produced downstream
        # from the emitted SDSC.
        native_routes = _matching_completed_reduction_routes(
            route_calls, copy.completed_producer_cores
        )
        assert collections.Counter(
            core for readers in native_routes.values() for core in readers
        ) == {core: 4 for core in range(32)}
        assert any(
            arg.is_input and arg.allocation == copy.args[-1].allocation
            for spec in specs
            if spec.op != IDENTITY_OP
            for arg in spec.args
        )
        return
    assert set(down_arg.allocation) == {"hbm_pool"}
    assert down_arg.work_division is None
    down_address = down_arg.allocation["hbm_pool"]

    route_reads = [
        arg
        for spec in specs
        if spec.op != BATCH_MATMUL_OP
        for arg in spec.args
        if arg.is_input and arg.allocation.get("hbm_pool") == down_address
    ]
    assert len(route_reads) == 1
    assert route_reads[0].work_division is None
    assert not any(
        spec.op == IDENTITY_OP
        and any(arg.allocation.get("hbm_pool") == down_address for arg in spec.args)
        for spec in specs
    )


def _last_reduction_position_cores(spec, output_arg, cores):
    """The cores at the last position of ``spec``'s one split reduction.

    They hold the finished value of each output slice. An operation that uses
    fewer than ``cores`` cores owns only the first ``math.prod(splits)`` of them.
    """
    splits = {dim: split for dim, (_, split) in spec.iteration_space.items()}
    (reduction_dim,) = [
        dim
        for dim, split in splits.items()
        if split > 1
        and not any(dim in c.free_symbols for c in output_arg.device_coordinates)
    ]
    return tuple(
        core
        for core in range(min(cores, math.prod(splits.values())))
        if int(spec.core_id_to_work_slice[reduction_dim].xreplace({_CORE_ID: core}))
        == splits[reduction_dim] - 1
    )


@pytest.mark.parametrize("solver", ["greedy", "cpsat", "simulated_annealing"])
@pytest.mark.parametrize(
    "m,k,n,division",
    [(64, 128, 64, {"K": 2, "M": 4}), (64, 256, 64, {"K": 4, "M": 2})],
    ids=["K2-M4", "K4-M2"],
)
def test_split_k_matmul_result_stays_in_lx_for_its_consumer(solver, m, k, n, division):
    """A matmul whose reduction is split across cores keeps its finished result
    in LX, and a copy from the cores that hold it feeds the consumer.

    The division is pinned by a hint, so the solver cannot avoid the split. Small
    integer values keep every fp16 sum exact.
    """
    if solver == "cpsat":
        pytest.importorskip("ortools")
    cores = 8
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-2, 3, (m, k), generator=generator).half()
    w = torch.randint(-2, 3, (k, n), generator=generator).half()
    bias = torch.randint(-2, 3, (m, n), generator=generator).half()
    for name, extent in (("M", m), ("K", k), ("N", n)):
        _declare_tensor_dim(name, extent)
    device_x, device_w, device_bias = x.to("spyre"), w.to("spyre"), bias.to("spyre")
    _name_tensor_dims(device_x, ["M", "K"])
    _name_tensor_dims(device_w, ["K", "N"])
    _name_tensor_dims(device_bias, ["M", "N"])

    def fn(x, w, bias):
        with spyre_hint(work_div=division):
            product = x @ w
        return product + bias

    torch._inductor.codecache.FxGraphCache.clear()
    with (
        config.patch(
            {
                "sencores": cores,
                "lx_planning": True,
                "allow_all_ops_in_lx_planning": True,
                "layout_solver": solver,
                "co_optimizing_lx_planning": solver != "greedy",
                "lx_planner_relayout": True,
            }
        ),
        _emitted_kernels() as kernels,
    ):
        actual, _ = run_and_get_code(
            torch.compile(fn, dynamic=False, fullgraph=True),
            device_x,
            device_w,
            device_bias,
        )
    expected = (x.float() @ w.float() + bias.float()).half()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    specs = [spec for kernel in kernels for spec in _iter_op_specs(kernel.op_specs)]
    (matmul,) = [spec for spec in specs if spec.op == BATCH_MATMUL_OP]
    result = next(arg for arg in matmul.args if not arg.is_input)
    assert set(result.allocation) == {"lx"}
    finishers = _last_reduction_position_cores(matmul, result, cores)
    assert len(finishers) == cores // division["K"]
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == finishers
    assert set(copy.args[-1].allocation) == {"lx"}


@pytest.mark.parametrize("solver", ["cpsat", "simulated_annealing"])
def test_split_k_matmul_in_a_loop_feeds_the_carry_update_from_lx(solver):
    """A split-K matmul in a counted loop keeps its result in LX for the add that
    accumulates it into the loop carry (the shape of issue #6671).

    The accumulate updates its carry in place. The copy changes only what that
    add reads, so the carry, the write and the order stay as they were.
    """
    if solver == "cpsat":
        pytest.importorskip("ortools")
    experts, tokens, hidden, out = 4, 64, 256, 128
    cores = 8
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-1, 2, (tokens, hidden), generator=generator).half()
    w = torch.randint(-1, 2, (experts, hidden, out), generator=generator).half()
    for name, extent in (("E", experts), ("T", tokens), ("H", hidden), ("M", out)):
        _declare_tensor_dim(name, extent)
    device_x, device_w = x.to("spyre"), w.to("spyre")
    _name_tensor_dims(device_x, ["T", "H"])
    _name_tensor_dims(device_w, ["E", "H", "M"])

    def fn(input_x, weights):
        def body(acc, tiles):
            input_tile, weight_tile = tiles
            return acc + torch.matmul(input_tile, weight_tile).squeeze(0), None

        with spyre_hint(work_div={"T": 4, "H": 2}):
            result, _ = for_each_tile(
                body,
                (input_x, weights),
                dims=(None, 0),
                tile_size=1,
                init=torch.zeros(
                    tokens, out, dtype=input_x.dtype, device=input_x.device
                ),
            )
        return result

    torch._inductor.codecache.FxGraphCache.clear()
    with (
        config.patch(
            {
                "sencores": cores,
                "lx_planning": True,
                "allow_all_ops_in_lx_planning": True,
                "layout_solver": solver,
                "co_optimizing_lx_planning": True,
                "lx_planner_relayout": True,
                "lx_same_tile_group_relayout": True,
            }
        ),
        _emitted_kernels() as kernels,
    ):
        actual, _ = run_and_get_code(
            torch.compile(fn, dynamic=False, fullgraph=True), device_x, device_w
        )
    expected = sum(x.float() @ w[e].float() for e in range(experts)).half()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    specs = [spec for kernel in kernels for spec in _iter_op_specs(kernel.op_specs)]
    (matmul,) = [spec for spec in specs if spec.op == BATCH_MATMUL_OP]
    result = next(arg for arg in matmul.args if not arg.is_input)
    assert set(result.allocation) == {"lx"}
    finishers = _last_reduction_position_cores(matmul, result, cores)
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == finishers
    (update,) = [spec for spec in specs if spec.op == "add"]
    assert [set(arg.allocation) for arg in update.args] == [{"lx"}] * 3


def _compile_with_lx_copies(fn, args, *, cores, **config_overrides):
    """Compile and run ``fn`` under the committed LX planner; return the result
    on the host and the emitted OpSpecs. ``config_overrides`` change the config."""
    torch._inductor.codecache.FxGraphCache.clear()
    with (
        config.patch(
            {
                "sencores": cores,
                "lx_planning": True,
                "allow_all_ops_in_lx_planning": True,
                "layout_solver": "greedy",
                "co_optimizing_lx_planning": False,
                "lx_planner_relayout": True,
                "k_fast_plain_reductions": True,
                **config_overrides,
            }
        ),
        _emitted_kernels() as kernels,
    ):
        actual, _ = run_and_get_code(
            torch.compile(fn, dynamic=False, fullgraph=True), *args
        )
    specs = [spec for kernel in kernels for spec in _iter_op_specs(kernel.op_specs)]
    return actual.cpu(), specs


@pytest.mark.parametrize(
    "cores,m,k,n,p,source,kind,consumer",
    [
        (8, 64, 128, 64, 64, {"K": 2, "M": 4}, "add", {"M": 2}),
        (8, 64, 128, 64, 64, {"K": 2, "M": 4}, "add", {"M": 1}),
        (8, 64, 128, 32, 512, {"K": 2, "M": 4}, "mm2", {"P": 8}),
        (32, 128, 256, 64, 64, {"K": 2, "M": 16}, "add", {"M": 1}),
        (32, 128, 256, 32, 2048, {"K": 4, "M": 8}, "mm2", {"P": 32}),
        (24, 192, 128, 64, 64, {"K": 2, "M": 12}, "add", {"M": 8}),
        (24, 192, 384, 64, 64, {"K": 6, "M": 4}, "add", {"M": 6}),
        # The producer uses 8 of the 32 cores.
        (32, 64, 128, 64, 64, {"K": 2, "M": 4}, "add", {"M": 4}),
        (32, 64, 128, 64, 64, {"K": 2, "M": 4}, "add", {"M": 2}),
        (32, 64, 128, 32, 512, {"K": 2, "M": 4}, "mm2", {"P": 8}),
        # More consumer cores than the producer has.
        (32, 64, 128, 64, 64, {"K": 2, "M": 4}, "add", {"M": 16}),
    ],
    ids=[
        "two-cores",
        "one-core",
        "replicated",
        "one-core-of-32",
        "replicated-of-32",
        "uneven-fan-out-of-24",
        "uneven-fan-in-of-24",
        "producer-on-8-of-32-same-cores",
        "producer-on-8-of-32-fewer-cores",
        "producer-on-8-of-32-replicated",
        "producer-on-8-of-32-more-cores",
    ],
)
def test_split_k_result_reaches_a_consumer_on_other_cores(
    cores, m, k, n, p, source, kind, consumer
):
    """A finished split-K result reaches a consumer that uses fewer cores than
    the producer has output slices, or that reads the whole result on every core.

    ``add`` reads the result as a pointwise operand; ``mm2`` is a matmul that
    takes it as its left operand and splits its own output, so each core reads
    all of it. Fan-in reaches 16 on 32 cores.
    """
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-1, 2, (m, k), generator=generator).half()
    w = torch.randint(-1, 2, (k, n), generator=generator).half()
    bias = torch.randint(-1, 2, (m, n), generator=generator).half()
    w2 = torch.randint(-1, 2, (n, p), generator=generator).half()
    for name, extent in (("M", m), ("K", k), ("N", n), ("P", p)):
        _declare_tensor_dim(name, extent)
    args = [value.to("spyre") for value in (x, w, bias, w2)]
    for value, names in zip(args, (["M", "K"], ["K", "N"], ["M", "N"], ["N", "P"])):
        _name_tensor_dims(value, names)

    def fn(x, w, bias, w2):
        with spyre_hint(work_div=source):
            product = x @ w
        with spyre_hint(work_div=consumer):
            return product + bias if kind == "add" else product @ w2

    actual, specs = _compile_with_lx_copies(fn, args, cores=cores)
    product = x.float() @ w.float()
    expected = (
        product + bias.float() if kind == "add" else product @ w2.float()
    ).half()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    matmul = next(spec for spec in specs if spec.op == BATCH_MATMUL_OP)
    result = next(arg for arg in matmul.args if not arg.is_input)
    assert set(result.allocation) == {"lx"}
    finishers = _last_reduction_position_cores(matmul, result, cores)
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == finishers
    assert set(copy.args[-1].allocation) == {"lx"}
    assert any(
        arg.is_input and arg.allocation == copy.args[-1].allocation
        for spec in specs
        if spec.op != IDENTITY_OP
        for arg in spec.args
    )


@pytest.mark.parametrize("k_fast", [True, False])
@pytest.mark.parametrize("reduction", ["sum", "amax", "amin", "prod", "mean"])
@pytest.mark.parametrize(
    "cores,k,n,source,consumer",
    [
        (8, 256, 256, {"K": 2, "N": 4}, {}),
        (32, 256, 512, {"K": 4, "N": 8}, {"N": 2}),
    ],
    ids=["8-cores", "32-cores-two-consumers"],
)
def test_split_reduction_results_stay_in_lx_for_their_consumer(
    cores, k, n, source, consumer, reduction, k_fast
):
    """A reduction over a dimension split across cores keeps its finished value
    in LX, on the core at the last reduction position, as a matmul does."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-2, 3, (k, n), generator=generator).half()
    if reduction == "prod":
        # A product of signs keeps every value exact.
        x = (torch.randint(0, 2, (k, n), generator=generator) * 2 - 1).half()
    bias = torch.randint(-2, 3, (n,), generator=generator).half()
    _declare_tensor_dim("K", k)
    _declare_tensor_dim("N", n)
    device_x, device_bias = x.to("spyre"), bias.to("spyre")
    _name_tensor_dims(device_x, ["K", "N"])
    _name_tensor_dims(device_bias, ["N"])

    def reduce(value):
        return {
            "sum": lambda: value.sum(dim=0),
            "amax": lambda: value.amax(dim=0),
            "amin": lambda: value.amin(dim=0),
            "prod": lambda: value.prod(dim=0),
            "mean": lambda: value.mean(dim=0),
        }[reduction]()

    def fn(x, bias):
        with spyre_hint(work_div=source):
            result = reduce(x)
        if consumer:
            with spyre_hint(work_div=consumer):
                return result + bias
        return result + bias

    actual, specs = _compile_with_lx_copies(
        fn,
        (device_x, device_bias),
        cores=cores,
        k_fast_plain_reductions=k_fast,
    )
    torch.testing.assert_close(
        actual, (reduce(x.float()) + bias.float()).half(), rtol=0, atol=0
    )

    (reduced,) = [
        spec
        for spec in specs
        if spec.op == {"amax": "max", "amin": "min"}.get(reduction, reduction)
    ]
    result = next(arg for arg in reduced.args if not arg.is_input)
    assert set(result.allocation) == {"lx"}
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == _last_reduction_position_cores(
        reduced, result, cores
    )


@pytest.mark.parametrize("k_fast", [True, False])
@pytest.mark.parametrize("case", ["3d", "keepdim", "24-cores", "loop"])
def test_split_sum_in_other_shapes_keeps_its_result_in_lx(case, k_fast):
    """A split sum keeps its result in LX in other tensor shapes: a 3D tensor,
    a kept dimension, a split that is not a power of two (24 cores), and the
    body of a counted loop that accumulates it."""
    generator = torch.Generator().manual_seed(0)

    def ints(*shape):
        return torch.randint(-2, 3, shape, generator=generator).half()

    cores, split = 8, {"K": 2, "N": 4}
    if case == "3d":
        x, bias = ints(4, 256, 256), ints(4, 256)
        names = [["B", "K", "N"], ["B", "N"]]

        def reference():
            return (x.float().sum(1) + bias.float()).half()

        def reduced(x):
            return x.sum(dim=1)

    elif case == "keepdim":
        x, bias = ints(256, 256), ints(1, 256)
        names = [["K", "N"], ["O", "N"]]

        def reference():
            return (x.float().sum(0, keepdim=True) + bias.float()).half()

        def reduced(x):
            return x.sum(dim=0, keepdim=True)

    elif case == "24-cores":
        cores, split = 24, {"K": 3, "N": 8}
        x, bias = ints(192, 512), ints(512)
        names = [["K", "N"], ["N"]]

        def reference():
            return (x.float().sum(0) + bias.float()).half()

        def reduced(x):
            return x.sum(dim=0)

    else:
        x, bias = ints(4, 256, 256), None
        names = [["E", "K", "N"]]

        def reference():
            return x.float().sum((0, 1)).half()[None]

    host_args = [t for t in (x, bias) if t is not None]
    for arg_names, tensor in zip(names, host_args):
        for name, extent in zip(arg_names, tensor.shape):
            _declare_tensor_dim(name, extent)
    device_args = [t.to("spyre") for t in host_args]
    for arg_names, tensor in zip(names, device_args):
        _name_tensor_dims(tensor, arg_names)

    if case == "loop":

        def fn(x):
            def body(acc, tiles):
                (tile,) = tiles
                return acc + tile.sum(dim=1), None

            with spyre_hint(work_div=split):
                out, _ = for_each_tile(
                    body,
                    (x,),
                    dims=(0,),
                    tile_size=1,
                    init=torch.zeros(1, 256, dtype=x.dtype, device=x.device),
                )
            return out

    else:

        def fn(x, bias):
            with spyre_hint(work_div=split):
                result = reduced(x)
            return result + bias

    actual, specs = _compile_with_lx_copies(
        fn,
        device_args,
        cores=cores,
        k_fast_plain_reductions=k_fast,
        lx_same_tile_group_relayout=True,
    )
    torch.testing.assert_close(actual, reference(), rtol=0, atol=0)

    (sum_spec,) = [spec for spec in specs if spec.op == "sum"]
    result = next(arg for arg in sum_spec.args if not arg.is_input)
    assert set(result.allocation) == {"lx"}
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == _last_reduction_position_cores(
        sum_spec, result, cores
    )


def test_split_softmax_reductions_give_the_same_result_with_and_without_the_copy():
    """Both reductions of a softmax over a split dimension (its max and its sum)
    feed their consumers through the copy, and the result does not change.

    The real check is ``torch.equal(with_copy, without_copy)``. The
    ``atol=1e-3`` against the fp32 reference is loose on purpose: the softmax
    values are about 1/256, so it is a quarter of the value. Do not tighten it
    without checking fp16 rounding of the reference first.
    """
    k, n = 256, 256
    x = (torch.rand(k, n, generator=torch.Generator().manual_seed(0)) * 2 - 1).half()
    _declare_tensor_dim("K", k)
    _declare_tensor_dim("N", n)
    device_x = x.to("spyre")
    _name_tensor_dims(device_x, ["K", "N"])

    def fn(x):
        with spyre_hint(work_div={"K": 2, "N": 4}):
            return torch.softmax(x, dim=0)

    # Named input annotations are consumed by each compilation.
    with_copy, specs = _compile_with_lx_copies(fn, [device_x], cores=8)
    assert len([spec for spec in specs if spec.completed_producer_cores]) == 2
    _declare_tensor_dim("K", k)
    _declare_tensor_dim("N", n)
    _name_tensor_dims(device_x, ["K", "N"])
    without_copy, _ = _compile_with_lx_copies(
        fn, [device_x], cores=8, lx_planner_relayout=False
    )
    assert torch.equal(with_copy, without_copy)
    torch.testing.assert_close(
        with_copy.float(), torch.softmax(x.float(), dim=0), rtol=0, atol=1e-3
    )


@pytest.mark.parametrize(
    "cores,k,n,split",
    [
        (8, 256, 256, {"K": 2, "N": 4}),
        (8, 512, 128, {"K": 8}),
        (24, 192, 512, {"K": 3, "N": 8}),
        (32, 256, 512, {"K": 4, "N": 8}),
    ],
    ids=["8-cores", "8-cores-all-K", "24-cores", "32-cores"],
)
def test_split_reduction_result_reaches_a_consumer_with_the_same_ownership(
    cores, k, n, split
):
    """In the K-fast core order a pointwise consumer of a split reduction takes the
    reduction's own ownership: every core of a reduction group reads the slice
    that only the finishing core holds. The two ownerships are equal, so the copy
    is told apart by its source cores, not by the two ownerships.
    """
    generator = torch.Generator().manual_seed(1)
    x = torch.randint(-2, 3, (k, n), generator=generator).half()
    _declare_tensor_dim("K", k)
    _declare_tensor_dim("N", n)
    device_x = x.to("spyre")
    _name_tensor_dims(device_x, ["K", "N"])

    def fn(x):
        with spyre_hint(work_div=split):
            return x - x.amax(dim=0)

    actual, specs = _compile_with_lx_copies(fn, [device_x], cores=cores)
    torch.testing.assert_close(
        actual, (x.float() - x.float().amax(dim=0)).half(), rtol=0, atol=0
    )
    (reduced,) = [spec for spec in specs if spec.op == "max"]
    result = next(arg for arg in reduced.args if not arg.is_input)
    assert set(result.allocation) == {"lx"}
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == _last_reduction_position_cores(
        reduced, result, cores
    )
    source, destination = (arg.work_division for arg in copy.args)
    assert source.same_ownership(destination)
    (consumer,) = [spec for spec in specs if spec.op == "sub"]
    assert any(
        arg.is_input and arg.allocation == copy.args[-1].allocation
        for arg in consumer.args
    )


@pytest.mark.parametrize("solver", ["greedy", "cpsat", "simulated_annealing"])
@pytest.mark.parametrize("producer", ["matmul", "sum"])
def test_completed_result_feeds_a_matmul_with_the_same_ownership(solver, producer):
    """A matmul's right operand is replicated across its output row cores."""
    if solver == "cpsat":
        pytest.importorskip("ortools")
    generator = torch.Generator().manual_seed(17)
    x_shape = (64, 128) if producer == "matmul" else (64, 128, 256)
    x = torch.randint(-1, 2, x_shape, generator=generator).half()
    w = torch.randint(-1, 2, (128, 256), generator=generator).half()
    u = torch.randint(-1, 2, (64, 64), generator=generator).half()
    names = ["M", "K"] if producer == "matmul" else ["M", "K", "N"]
    args = [x.to("spyre"), w.to("spyre"), u.to("spyre")]
    for value, dims in zip(args, (names, ["K", "N"], ["P", "M"])):
        for name, extent in zip(dims, value.shape):
            _declare_tensor_dim(name, extent)
        _name_tensor_dims(value, dims)

    def fn(x, w, u):
        with spyre_hint(work_div={"K": 2, "N": 4}):
            result = x @ w if producer == "matmul" else x.sum(dim=1)
        with spyre_hint(work_div={"P": 2, "N": 4}):
            return u @ result

    actual, specs = _compile_with_lx_copies(
        fn,
        args,
        cores=8,
        layout_solver=solver,
        co_optimizing_lx_planning=solver != "greedy",
    )
    result = x.float() @ w.float() if producer == "matmul" else x.float().sum(1)
    torch.testing.assert_close(actual, (u.float() @ result).half(), rtol=0, atol=0)
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == (1, 3, 5, 7)
    assert copy.args[0].work_division.same_ownership(copy.args[-1].work_division)
    (consumer,) = [
        spec
        for spec in specs
        if spec.op == BATCH_MATMUL_OP
        and any(arg.allocation == copy.args[-1].allocation for arg in spec.args)
    ]
    assert consumer.args[1].allocation == copy.args[-1].allocation


@pytest.mark.parametrize("solver", ["greedy", "cpsat", "simulated_annealing"])
@pytest.mark.parametrize("shared", [True, False])
def test_completed_result_serves_two_pointwise_consumers(solver, shared):
    """Consumers share one copy only when their destination ownerships agree."""
    if solver == "cpsat":
        pytest.importorskip("ortools")
    generator = torch.Generator().manual_seed(17)
    x, y = [
        torch.randint(-1, 2, (256, 256), generator=generator).half() for _ in range(2)
    ]
    args = [x.to("spyre"), y.to("spyre")]
    for value, names in zip(args, (["K", "N"], ["P", "N"])):
        for name, extent in zip(names, value.shape):
            _declare_tensor_dim(name, extent)
        _name_tensor_dims(value, names)

    def fn(x, y):
        with spyre_hint(work_div={"K": 2, "N": 4}):
            result = x.amax(dim=0)
            first = x - result
        with spyre_hint(work_div={"P": 2 if shared else 4, "N": 4 if shared else 2}):
            second = y + result
        return first, second

    torch._inductor.codecache.FxGraphCache.clear()
    with (
        config.patch(
            sencores=8,
            lx_planning=True,
            allow_all_ops_in_lx_planning=True,
            layout_solver=solver,
            co_optimizing_lx_planning=solver != "greedy",
            lx_planner_relayout=True,
            k_fast_plain_reductions=True,
        ),
        _emitted_kernels() as kernels,
    ):
        actual, _ = run_and_get_code(
            torch.compile(fn, dynamic=False, fullgraph=True), *args
        )
    result = x.float().amax(0)
    for value, expected in zip(actual, (x.float() - result, y.float() + result)):
        torch.testing.assert_close(value.cpu(), expected.half(), rtol=0, atol=0)
    specs = [spec for kernel in kernels for spec in _iter_op_specs(kernel.op_specs)]
    copies = [spec for spec in specs if spec.completed_producer_cores]
    assert len(copies) == (1 if shared else 2)
    assert all(copy.completed_producer_cores == (1, 3, 5, 7) for copy in copies)
    # A reader reads the latest copy before it: a later copy can reuse the
    # address of an earlier LX buffer that has died.
    live_copies: dict[tuple, int] = {}
    read_copies = []
    copy_count = 0
    for spec in specs:
        if spec.completed_producer_cores:
            live_copies[tuple(spec.args[-1].allocation.items())] = copy_count
            copy_count += 1
        elif spec.op in ("sub", "add"):
            (read_copy,) = {
                live_copies[tuple(arg.allocation.items())]
                for arg in spec.args
                if arg.is_input and tuple(arg.allocation.items()) in live_copies
            }
            read_copies.append(read_copy)
    assert len(read_copies) == 2
    assert len(set(read_copies)) == (1 if shared else 2)


@pytest.mark.parametrize("solver", ["greedy", "cpsat", "simulated_annealing"])
def test_same_ownership_completed_max_copy_runs_inside_a_counted_loop(solver):
    """Each loop iteration copies its fresh max result before the carry update."""
    if solver == "cpsat":
        pytest.importorskip("ortools")
    generator = torch.Generator().manual_seed(17)
    x = torch.randint(-1, 2, (4, 128, 256), generator=generator).half()
    for name, extent in zip(["E", "K", "N"], x.shape):
        _declare_tensor_dim(name, extent)
    device_x = x.to("spyre")
    _name_tensor_dims(device_x, ["E", "K", "N"])

    def fn(x):
        def body(acc, tiles):
            (tile,) = tiles
            return acc + tile - tile.amax(dim=1, keepdim=True), None

        with spyre_hint(work_div={"K": 2, "N": 4}):
            result, _ = for_each_tile(
                body,
                (x,),
                dims=(0,),
                tile_size=1,
                init=torch.zeros(1, 128, 256, dtype=x.dtype, device=x.device),
            )
        return result

    actual, specs = _compile_with_lx_copies(
        fn,
        [device_x],
        cores=8,
        layout_solver=solver,
        co_optimizing_lx_planning=solver != "greedy",
        lx_same_tile_group_relayout=True,
    )
    expected = sum(tile.float() - tile.float().amax(0, keepdim=True) for tile in x)[
        None
    ]
    torch.testing.assert_close(actual, expected.half(), rtol=0, atol=0)
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == (1, 3, 5, 7)
    assert copy.args[0].work_division.same_ownership(copy.args[-1].work_division)


@pytest.mark.parametrize("solver", ["greedy", "cpsat", "simulated_annealing"])
def test_completed_matmul_result_feeds_another_matmul_inside_a_loop(solver):
    """A copy from the split-K finishers feeds the next matmul each iteration."""
    if solver == "cpsat":
        pytest.importorskip("ortools")
    generator = torch.Generator().manual_seed(17)
    shapes = [(4, 64, 128), (4, 128, 256), (64, 64)]
    host = [torch.randint(-1, 2, shape, generator=generator).half() for shape in shapes]
    args = [value.to("spyre") for value in host]
    for value, names in zip(args, (["E", "M", "K"], ["E", "K", "N"], ["P", "M"])):
        for name, extent in zip(names, value.shape):
            _declare_tensor_dim(name, extent)
        _name_tensor_dims(value, names)

    def fn(x, w, u):
        def body(acc, tiles):
            a, b = tiles
            return acc + torch.matmul(u, torch.matmul(a, b)), None

        with spyre_hint(work_div={"K": 2, "N": 4}):
            result, _ = for_each_tile(
                body,
                (x, w),
                dims=(0, 0),
                tile_size=1,
                init=torch.zeros(1, 64, 256, dtype=x.dtype, device=x.device),
            )
        return result

    actual, specs = _compile_with_lx_copies(
        fn,
        args,
        cores=8,
        layout_solver=solver,
        co_optimizing_lx_planning=solver != "greedy",
        lx_same_tile_group_relayout=True,
    )
    expected = sum(
        host[2].float() @ (host[0][e].float() @ host[1][e].float()) for e in range(4)
    )[None]
    torch.testing.assert_close(actual, expected.half(), rtol=0, atol=0)
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == (1, 3, 5, 7)
    assert any(
        spec.op == BATCH_MATMUL_OP
        and any(
            arg.is_input and arg.allocation == copy.args[-1].allocation
            for arg in spec.args
        )
        for spec in specs
    )


@pytest.mark.parametrize("solver", ["greedy", "cpsat", "simulated_annealing"])
def test_chained_split_reductions_keep_both_results_in_lx(solver):
    """A max and a sum over a split dimension feed their consumers through two
    copies, whichever solver divides the work."""
    if solver == "cpsat":
        pytest.importorskip("ortools")
    k = n = 256
    generator = torch.Generator().manual_seed(3)
    x = torch.randint(-2, 3, (k, n), generator=generator).half()
    _declare_tensor_dim("K", k)
    _declare_tensor_dim("N", n)
    device_x = x.to("spyre")
    _name_tensor_dims(device_x, ["K", "N"])

    def chain(x):
        shifted = x - x.amax(dim=0)
        return shifted + shifted.sum(dim=0)

    def fn(x):
        with spyre_hint(work_div={"K": 2, "N": 4}):
            return chain(x)

    actual, specs = _compile_with_lx_copies(
        fn,
        [device_x],
        cores=8,
        layout_solver=solver,
        co_optimizing_lx_planning=solver != "greedy",
    )
    torch.testing.assert_close(actual, chain(x.float()).half(), rtol=0, atol=0)
    copies = [spec for spec in specs if spec.completed_producer_cores]
    assert len(copies) == 2
    for reduction in ("max", "sum"):
        (reduced,) = [spec for spec in specs if spec.op == reduction]
        result = next(arg for arg in reduced.args if not arg.is_input)
        assert set(result.allocation) == {"lx"}
        assert any(
            copy.completed_producer_cores
            == _last_reduction_position_cores(reduced, result, 8)
            for copy in copies
        )


@pytest.mark.parametrize("solver", ["greedy", "cpsat", "simulated_annealing"])
@pytest.mark.parametrize("enabled", [True, False])
def test_split_max_with_a_same_ownership_consumer_compiles_under_every_solver(
    solver, enabled
):
    """The hinted K2/N4 split needs a copy when relayout is enabled.

    Disabling the global switch keeps the result in HBM for every solver.
    """
    if solver == "cpsat":
        pytest.importorskip("ortools")
    k = n = 256
    generator = torch.Generator().manual_seed(1)
    x = torch.randint(-2, 3, (k, n), generator=generator).half()
    _declare_tensor_dim("K", k)
    _declare_tensor_dim("N", n)
    device_x = x.to("spyre")
    _name_tensor_dims(device_x, ["K", "N"])

    def fn(x):
        with spyre_hint(work_div={"K": 2, "N": 4}):
            return x - x.amax(dim=0)

    with _capture_backend_output_dirs() as directories:
        actual, specs = _compile_with_lx_copies(
            fn,
            [device_x],
            cores=8,
            layout_solver=solver,
            co_optimizing_lx_planning=solver != "greedy",
            lx_planner_relayout=enabled,
        )
    torch.testing.assert_close(
        actual, (x.float() - x.float().amax(dim=0)).half(), rtol=0, atol=0
    )
    copies = [spec for spec in specs if spec.completed_producer_cores]
    assert len(copies) == int(enabled)
    if enabled:
        (copy,) = copies
        assert copy.completed_producer_cores == (1, 3, 5, 7)
        source, destination = (arg.work_division for arg in copy.args)
        assert source.same_ownership(destination)
    else:
        (reduced,) = [spec for spec in specs if spec.op == "max"]
        result = next(arg for arg in reduced.args if not arg.is_input)
        assert "lx" not in result.allocation
    executed_ops = []
    for directory in dict.fromkeys(directories):
        bundle = (directory / "bundle.mlir").read_text()
        for filename in re.findall(r'sdsc_filename="([^"]+)"', bundle):
            for root in json.loads((directory / filename).read_text()).values():
                for dsc in root["dscs_"]:
                    for body in dsc.values():
                        executed_ops.extend(
                            op["opFuncName"] for op in body["computeOp_"]
                        )
    assert executed_ops.count("shuffle") == int(enabled)


@pytest.mark.parametrize("enabled", [True, False])
def test_completed_reduction_switch_is_independent_of_ordinary_relayouts(enabled):
    """``lx_completed_reduction_relayout`` off keeps only the split-reduction
    result in HBM; ordinary relayouts stay offered.

    The same hinted graph with a relayout between two pointwise ops (an
    ordinary copy, no reduction split) still builds its shuffle with the
    switch off, so the switch rolls back only the completed-reduction feature.
    """
    k = n = 256
    generator = torch.Generator().manual_seed(1)
    x = torch.randint(-2, 3, (k, n), generator=generator).half()
    _declare_tensor_dim("K", k)
    _declare_tensor_dim("N", n)
    device_x = x.to("spyre")
    _name_tensor_dims(device_x, ["K", "N"])

    def fn(x):
        with spyre_hint(work_div={"K": 2, "N": 4}):
            reduced = x.amax(dim=0)
        with spyre_hint(work_div={"K": 1, "N": 4}):
            first = x - reduced
        with spyre_hint(work_div={"K": 2, "N": 4}):
            return first * 2

    with _capture_backend_output_dirs() as directories:
        actual, specs = _compile_with_lx_copies(
            fn, [device_x], cores=8, lx_completed_reduction_relayout=enabled
        )
    torch.testing.assert_close(
        actual,
        ((x.float() - x.float().amax(dim=0)) * 2).half(),
        rtol=0,
        atol=0,
    )
    completed = [spec for spec in specs if spec.completed_producer_cores]
    assert len(completed) == int(enabled)
    if enabled:
        assert completed[0].completed_producer_cores == (1, 3, 5, 7)
    else:
        (reduced,) = [spec for spec in specs if spec.op == "max"]
        result = next(arg for arg in reduced.args if not arg.is_input)
        assert "lx" not in result.allocation
    # The ordinary copy between the two pointwise ops stays a shuffle in both
    # settings, which is what tells this switch apart from the global one.
    executed_ops = []
    for directory in dict.fromkeys(directories):
        bundle = (directory / "bundle.mlir").read_text()
        for filename in re.findall(r'sdsc_filename="([^"]+)"', bundle):
            for root in json.loads((directory / filename).read_text()).values():
                for dsc in root["dscs_"]:
                    for body in dsc.values():
                        executed_ops.extend(
                            op["opFuncName"] for op in body["computeOp_"]
                        )
    assert executed_ops.count("shuffle") == 1 + int(enabled)


@pytest.mark.parametrize("k_fast", [True, False])
def test_split_any_reduction_keeps_its_result_in_lx(k_fast):
    """``torch.any`` over a split dimension lowers to an absolute-maximum
    reduction. Its finished value reaches the consumer through the copy."""
    k, n = 256, 256
    generator = torch.Generator().manual_seed(0)
    x = (torch.rand(k, n, generator=generator) > 0.99).half()
    bias = torch.randint(-2, 3, (n,), generator=generator).half()
    _declare_tensor_dim("K", k)
    _declare_tensor_dim("N", n)
    device_args = [x.to("spyre"), bias.to("spyre")]
    _name_tensor_dims(device_args[0], ["K", "N"])
    _name_tensor_dims(device_args[1], ["N"])

    def fn(x, bias):
        with spyre_hint(work_div={"K": 2, "N": 4}):
            found = torch.any(x != 0, dim=0)
        return found.half() + bias

    actual, specs = _compile_with_lx_copies(
        fn, device_args, cores=8, k_fast_plain_reductions=k_fast
    )
    expected = (x != 0).any(0).half() + bias
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    (reduced,) = [spec for spec in specs if spec.op == "absmax"]
    result = next(arg for arg in reduced.args if not arg.is_input)
    assert set(result.allocation) == {"lx"}
    (copy,) = [spec for spec in specs if spec.completed_producer_cores]
    assert copy.completed_producer_cores == _last_reduction_position_cores(
        reduced, result, 8
    )


def test_reduction_over_a_split_stick_dimension_stays_in_hbm():
    """A reduction over the stick (innermost) dimension split by sticks gives the
    right result. Its result is not kept in LX, and no relayout is built.

    TODO: the planner rejects this shape today. When it keeps the result in LX,
    this test must become a positive one, like the other split reductions.
    """
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-2, 3, (64, 512), generator=generator).half()
    bias = torch.randint(-2, 3, (64,), generator=generator).half()
    _declare_tensor_dim("M", 64)
    _declare_tensor_dim("K", 512)
    device_args = [x.to("spyre"), bias.to("spyre")]
    _name_tensor_dims(device_args[0], ["M", "K"])
    _name_tensor_dims(device_args[1], ["M"])

    def fn(x, bias):
        with spyre_hint(work_div={"K": 2, "M": 4}):
            result = x.sum(dim=1)
        return result + bias

    actual, specs = _compile_with_lx_copies(fn, device_args, cores=8)
    torch.testing.assert_close(
        actual, (x.float().sum(1) + bias.float()).half(), rtol=0, atol=0
    )
    (reduced,) = [spec for spec in specs if spec.op == "sum"]
    result = next(arg for arg in reduced.args if not arg.is_input)
    assert "lx" not in result.allocation
    assert not [spec for spec in specs if spec.completed_producer_cores]


def test_lx_relayout_allocation_is_atomic_in_one_greedy_solve(caplog):
    alternate_view = PerCoreView(((1, 8),), ((1, _CORE_ID),))
    plans = [
        _relayout_plan("source", ("consumer_a", "consumer_b")),
        _relayout_plan("source", "consumer_c", destination_view=alternate_view),
    ]
    allocator = ScratchpadAllocator(GreedyLayoutSolver, 256)
    graph = _allocation_graph(
        "producer", "consumer_a", "consumer_b", "consumer_c", "ordinary_consumer"
    )
    source = LifetimeBoundBuffer("source", 128, [0, 1, 2, 3])
    source.lx_relayout_plans = list(plans)
    ordinary = LifetimeBoundBuffer("ordinary", 128, [0, 4])
    buffers = [source, ordinary]
    allocator._append_lx_relayout_destinations(graph, buffers)

    assert source.uses == [1, 2, 6]
    assert [buffer.uses for buffer in source.paired_with] == [[2, 3, 5], [6, 7]]

    solver = allocator._build_solver(buffers)
    with caplog.at_level(logging.DEBUG, logger="spyre.inductor.scratchpad.allocator"):
        allocation = allocator._solve(
            solver, graph, program=LoopProgram(graph.operations, input_names=())
        )
        allocator._finalize_lx_relayout_allocation(allocation, graph)

    by_name = {buffer.name: buffer for buffer in allocation}
    assert by_name["ordinary"].address == 0
    assert by_name["source"].address is None
    assert all(by_name[plan.destination_name].address is None for plan in plans)
    assert not by_name["source"].lx_relayout_plans
    assert any(
        "rejected LX relayout group source=source" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "host_strides",
    [(128, -1, 65536, 1, 1024), (128, -1, 64, 1024, 1)],
)
def test_relayout_footprint_uses_device_storage_not_host_strides(host_strides):
    # The first layout is the actual restickified K page from serving prefill.
    # Its old HOST-stride measurement reserved only 256 / 2176 bytes. The
    # Packed device storage is 8192 / 131072 regardless of the host permutation.
    # The replicated consumer cannot be sized by dividing the tensor by 32.
    layout = object.__new__(FixedTiledLayout)
    _dl_ds = [8, 1, 2, 128, 64]
    layout.device_layout = SpyreTensorLayout(
        _dl_ds,
        list(host_strides),
        DataFormats.SEN169_FP16,
        {(i,): _dl_ds[i] for i in range(len(_dl_ds))},
    )
    source = PerCoreView(
        ((0, 8), (2, 2), (3, 2)),
        (
            (0, Mod(floor(_CORE_ID / 2), 8)),
            (2, Mod(_CORE_ID, 2)),
            (3, Mod(floor(_CORE_ID / 16), 2)),
        ),
        num_cores=32,
    )
    destination = PerCoreView(
        ((2, 2),), ((2, Mod(floor(_CORE_ID / 16), 2)),), num_cores=32
    )
    assert lx_relayout_module.partition_footprint(layout, source) == 8192
    assert lx_relayout_module.partition_footprint(layout, destination) == 131072


def _assert_live_buffers_do_not_share_addresses(graph, buffers, limit):
    allocator = ScratchpadAllocator(GreedyLayoutSolver, limit)
    allocation = allocator._solve(
        allocator._build_solver(buffers),
        graph,
        program=LoopProgram(graph.operations, input_names=()),
    )
    assert all(buffer.address is not None for buffer in allocation)
    for index, left in enumerate(allocation):
        for right in allocation[index + 1 :]:
            if not left.overlaps_in_time(right):
                continue
            assert left.address + left.size <= right.address or (
                right.address + right.size <= left.address
            )


def test_lx_relayout_copies_loop_lifetime_to_every_destination():
    plans = [
        _relayout_plan("source", ("consumer_a", "consumer_b")),
        _relayout_plan(
            "source",
            "consumer_c",
            destination_view=PerCoreView(((1, 8),), ((1, _CORE_ID),)),
        ),
    ]
    graph = _allocation_graph("producer", "consumer_a", "consumer_b", "consumer_c")
    source = LifetimeBoundBuffer("source", 64, [0, 1, 2, 3], lifetime=(0, 6))
    source.lx_relayout_plans = list(plans)
    buffers = [source]
    ScratchpadAllocator(GreedyLayoutSolver, 256)._append_lx_relayout_destinations(
        graph, buffers
    )

    assert source.lifetime is None
    assert [b.end_time for b in source.paired_with] == [12, 12]
    tail = LifetimeBoundBuffer("tail", 64, [8, 11])
    buffers.append(tail)
    _assert_live_buffers_do_not_share_addresses(graph, buffers, 384)


def test_lx_relayout_keeps_source_lifetime_for_later_original_reader():
    graph = _allocation_graph("producer", "relayout_consumer", "ordinary_consumer")
    source = LifetimeBoundBuffer("source", 64, [0, 1, 2], lifetime=(0, 4))
    source.lx_relayout_plans = [_relayout_plan("source", "relayout_consumer")]
    buffers = [source]
    ScratchpadAllocator(GreedyLayoutSolver, 192)._append_lx_relayout_destinations(
        graph, buffers
    )

    assert source.end_time == 8
    assert source.paired_with[0].end_time == 8
    tail = LifetimeBoundBuffer("tail", 64, [6, 7])
    buffers.append(tail)
    _assert_live_buffers_do_not_share_addresses(graph, buffers, 384)


def test_lx_relayout_doubles_an_unwidened_start_to_the_doubled_first_use():
    """Doubling maps a use ``u`` to ``2u + 1`` and a widened bound ``b`` to
    ``2b``; a start that was never widened must follow the uses, not become
    ``2 * lifetime[0]``, and a destination starts at its transfer tick."""
    graph = _allocation_graph("producer", "consumer", "reader", "last")
    # End widened past the last use (6 > 4), start not (0 is uses[0]).
    source = LifetimeBoundBuffer("source", 64, [0, 1, 2, 3], lifetime=(0, 6))
    source.lx_relayout_plans = [_relayout_plan("source", "consumer")]
    plain = LifetimeBoundBuffer("plain", 64, [1, 2])
    buffers = [source, plain]
    ScratchpadAllocator(GreedyLayoutSolver, 256)._append_lx_relayout_destinations(
        graph, buffers
    )

    assert source.start_time == 2 * 0 + 1
    assert plain.start_time == 2 * 1 + 1
    assert plain.end_time == 2 * 2 + 1 + 1
    (destination,) = source.paired_with
    consumer_tick = 1
    assert destination.start_time == 2 * consumer_tick
    # A later original reader keeps the source's widened end, doubled.
    assert source.end_time == 12
    assert destination.end_time == 12


def test_lx_relayout_rebuilds_a_source_lifetime_from_its_rewritten_uses():
    """An input source whose first read moves to a destination takes the transfer
    tick ``2u`` as its first use, one below the doubled ``2u + 1``; its start is
    that tick, as the rewritten uses say."""
    graph = _allocation_graph("consumer", "reader", "last")
    source = LifetimeBoundBuffer(
        "source", 64, [0, 1, 2], first_use_is_read=True, lifetime=(0, 5)
    )
    source.lx_relayout_plans = [_relayout_plan("source", "consumer")]
    buffers = [source]
    ScratchpadAllocator(GreedyLayoutSolver, 256)._append_lx_relayout_destinations(
        graph, buffers
    )

    assert source.uses == [0, 3, 5]
    assert (source.start_time, source.end_time) == (0, 10)
    (destination,) = source.paired_with
    assert (destination.start_time, destination.end_time) == (0, 10)


class _RelayoutNode:
    def __init__(self, name, reads=(), writes=(), layout=None):
        self.name = name
        self.node = SimpleNamespace(layout=layout or SimpleNamespace(allocation={}))
        self.read_writes = SimpleNamespace(reads=list(reads), writes=list(writes))

    def get_nodes(self):
        return [self]

    def get_name(self):
        return self.name

    def get_device(self):
        return None

    is_template = is_extern = is_foreach = staticmethod(lambda: False)


def test_lx_layout_ignores_none_layout_without_hiding_other_layout_errors():
    class NoneLayoutBuffer:
        layout = NoneLayout(device=None)

        def get_layout(self):
            raise AssertionError("NoneLayout must be rejected before get_layout")

    class BrokenBuffer:
        layout = object()

        def get_layout(self):
            raise NotImplementedError("unexpected concrete-layout failure")

    buffers = {"none": NoneLayoutBuffer(), "broken": BrokenBuffer()}
    graph = SimpleNamespace(try_get_buffer=buffers.get)
    with mock_patch.object(scheduler_module, "V", SimpleNamespace(graph=graph)):
        assert scheduler_module._lx_layout("none") is None
        with pytest.raises(
            NotImplementedError, match="unexpected concrete-layout failure"
        ):
            scheduler_module._lx_layout("broken")


def _relayout_layout(address, view):
    # FixedTiledLayout always carries the final physical device layout.  Keep
    # that field in the test double so ownership verification exercises the
    # same contract as the real post-allocation pipeline.
    return SimpleNamespace(
        allocation={"lx": address},
        lx_view=view,
        device_layout=SimpleNamespace(device_size=(8, 8)),
    )


@pytest.mark.parametrize("k", [2, 3, 4, 8, 16, 32])
def test_completed_reduction_reads_only_terminal_writers(k):
    source = _view({0: 2}, {0: floor(_CORE_ID / k)}, 2 * k)
    destination = _view(
        {0: 2, 1: k}, {0: floor(_CORE_ID / k), 1: Mod(_CORE_ID, k)}, 2 * k
    )
    derive = lx_relayout_module.derive_completed_reduction_routes
    reduction = _reduction(k, 2 * k)
    assert derive(source, destination, reduction) == (
        (k - 1, tuple(range(k))),
        (2 * k - 1, tuple(range(k, 2 * k))),
    )
    # A replicated destination is outside the supported geometry.
    bad_target = replace(
        destination, core_to_slot=((0, floor(_CORE_ID / k)), (1, Integer(0)))
    )
    with pytest.raises(ValueError):
        derive(source, bad_target, reduction)
    compact = _view({0: 2}, {0: _CORE_ID}, 2)
    assert derive(source, compact, reduction) == ((k - 1, (0,)), (2 * k - 1, (1,)))


def test_relayout_splits_rows_and_collects_columns():
    # An 8x8 tensor: producers hold 4x2 pieces, consumers need 2x4 pieces.
    # Row-major core numbering: producer 0 feeds consumers 0 and 2;
    # consumer 0 collects columns from producers 0 and 1.
    producer = _view({0: 2, 1: 4}, {0: floor(_CORE_ID / 4), 1: Mod(_CORE_ID, 4)}, 8)
    consumer = _view({0: 4, 1: 2}, {0: floor(_CORE_ID / 2), 1: Mod(_CORE_ID, 2)}, 8)
    assert lx_relayout_module.movement_supported(producer, consumer, 8, 8)
    edges = lx_relayout_module.transfer_edges(
        dict(producer.work_slice_dims),
        dict(consumer.work_slice_dims),
        lx_relayout_module._core_slices(producer, 8),
        lx_relayout_module._core_slices(consumer, 8),
    )
    assert edges == {
        (p, c)
        for p, consumers in enumerate(
            [(0, 2), (0, 2), (1, 3), (1, 3), (4, 6), (4, 6), (5, 7), (5, 7)]
        )
        for c in consumers
    }


def _assert_lx_resident_carry(code):
    """The accumulate runs entirely in LX and one copy writes HBM after the loop."""
    ops = opspec_summaries("\n".join(code))
    assert ["lx", "lx", "lx"] in [o["allocations"] for o in ops if o["op"] == "add"]
    assert ["lx", "hbm"] in [o["allocations"] for o in ops if o["op"] == "identity"]


@config.patch(
    {"sencores": 32, "lx_planning": True, "allow_all_ops_in_lx_planning": True}
)
def test_for_each_tile_carried_sum_keeps_its_accumulator_in_lx():
    """A for_each_tile carry sum accumulates in LX and drains to HBM once."""

    torch.manual_seed(0)
    experts, tokens, hidden = 2, 64, 64
    values = torch.randn(experts, tokens, hidden, dtype=torch.float16) * 0.1
    for name, size in (("E", experts), ("T", tokens), ("H", hidden)):
        _declare_tensor_dim(name, size)

    device_values = _name_tensor_dims(values.to("spyre"), ["E", "T", "H"])
    torch._inductor.codecache.FxGraphCache.clear()
    actual, code = run_and_get_code(
        torch.compile(
            lambda v: carried_expert_sum_fn(v, 32),
            dynamic=False,
            fullgraph=True,
            options={"epilogue_fusion": False},
        ),
        device_values,
    )

    torch.testing.assert_close(
        actual.cpu().float(), values.float().sum(0), atol=0.05, rtol=0.05
    )
    _assert_lx_resident_carry(code)


@config.patch(
    {"sencores": 32, "lx_planning": True, "allow_all_ops_in_lx_planning": True}
)
def test_for_each_tile_carried_sum_after_relayout_producer():
    """A tiled operand that is itself a relayout copy still carries in LX."""

    torch.manual_seed(0)
    experts, tokens, hidden = 2, 64, 64
    values = torch.randn(experts, tokens, hidden, dtype=torch.float16) * 0.1
    routing = torch.randn(tokens, experts, 1, dtype=torch.float16) * 0.1
    for name, size in (("E", experts), ("T", tokens), ("H", hidden)):
        _declare_tensor_dim(name, size)

    device_values = _name_tensor_dims(values.to("spyre"), ["E", "T", "H"])
    torch._inductor.codecache.FxGraphCache.clear()
    actual, code = run_and_get_code(
        torch.compile(
            lambda v, r: carried_routed_expert_sum_fn(v, r, 32),
            dynamic=False,
            fullgraph=True,
            options={"epilogue_fusion": False},
        ),
        device_values,
        routing.to("spyre"),
    )

    expected = (values.float() * routing.float().permute(1, 0, 2)).sum(0)
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0.05, rtol=0.05)
    _assert_lx_resident_carry(code)


@config.patch(
    {
        "sencores": 32,
        "lx_planning": True,
        "allow_all_ops_in_lx_planning": True,
        "layout_solver": "greedy",
        # Greedy only emits relayout copies without co-optimization: under
        # co-optimization select_allocator drops relayout for solvers that do
        # not decide it, so enabled=True would count zero copies.
        "co_optimizing_lx_planning": False,
    }
)
@pytest.mark.parametrize(
    "k,out_split,consumer_out,matmul_reader",
    [
        (2, 1, 1, False),
        (4, 1, 1, False),
        (4, 2, 2, False),
        (2, 2, 1, False),
        (4, 2, 1, False),
        (2, 4, 1, False),
        (2, 4, 2, True),
        (8, 1, 1, False),
        (16, 1, 1, False),
        (32, 1, 1, False),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_completed_reduction_relayout_device(
    k, out_split, consumer_out, matmul_reader, enabled
):
    """Distinct exact sums catch copying a partial answer or an unwritten core."""
    rows, reduction, columns = 512, max(256, 64 * k), max(128, 64 * out_split)
    row_ids = torch.arange(rows)
    tags = (2.0 ** (row_ids // 32 - 5) * (1 + 2 * ((row_ids // 16) % 2))).half()[
        :, None
    ]
    column_tags = (1 + 2 * (torch.arange(columns) // 64)).half()[None, :]
    # Repeat four exact amplitudes so large K splits cannot overflow FP16.
    amplitudes = 2 ** ((torch.arange(reduction) // (reduction // k)) % 4)
    mean_amplitude = amplitudes.float().mean().item()
    x = tags.expand(rows, reduction).contiguous()
    weight = amplitudes[:, None].half() * column_tags / reduction
    expected = -tags * column_tags * mean_amplitude
    torch.testing.assert_close(
        -(x.float() @ weight.float()), expected.float(), rtol=0, atol=0
    )
    rhs = torch.full((columns, 64), 1 / columns, dtype=torch.float16)
    if matmul_reader:
        expected = (tags * column_tags.mean() * mean_amplitude).expand(rows, 64)
    for name, size in (("M", rows), ("K", reduction), ("N", columns), ("P", 64)):
        _declare_tensor_dim(name, size)

    def fn(x, weight, rhs):
        with spyre_hint(work_div={"M": 32 // (k * out_split), "K": k, "N": out_split}):
            hidden = x @ weight
        with spyre_hint(work_div={"M": 32 // consumer_out, "N": consumer_out}):
            return hidden @ rhs if matmul_reader else -hidden

    args = (
        _name_tensor_dims(x.to("spyre"), ["M", "K"]),
        _name_tensor_dims(weight.to("spyre"), ["K", "N"]),
        _name_tensor_dims(rhs.to("spyre"), ["N", "P"]),
    )
    torch._dynamo.reset()
    torch._inductor.codecache.FxGraphCache.clear()
    with (
        config.patch(lx_planner_relayout=enabled),
        _emitted_kernels() as kernels,
        _capture_backend_output_dirs() as directories,
        _captured_completed_reduction_routes() as route_calls,
    ):
        actual, code = run_and_get_code(
            torch.compile(fn, dynamic=False, options={"epilogue_fusion": False}), *args
        )
    torch.testing.assert_close(actual.cpu(), expected, rtol=2**-8, atol=0)
    roots = [
        root
        for directory in directories
        for file in directory.glob("sdsc_*.json")
        for root in json.loads(file.read_text()).values()
    ]
    assert all("prodConsList" not in root for root in roots)
    copies = [
        root
        for root in roots
        if "shuffle" in root["dscs_"][0]
        and set(next(iter(root["dscs_"][0].values()))["coreIdsUsed_"])
        == set(range(k - 1, 32, k))
    ]
    assert len(copies) == int(enabled)
    if enabled:
        # Restores the LX-only guarantee this test asserted before #4984,
        # now via the real planner certification (is_lx_relayout_identity)
        # rather than the removed debug JSON payload.
        copy = _assert_lx_only_relayout_kernels(kernels)
        routes = _matching_completed_reduction_routes(
            route_calls, copy.completed_producer_cores
        )
        # copy.completed_producer_cores is the real emitted value, so this
        # compares it against the formula instead of re-checking the match
        # criterion that selected `routes` in the first place.
        assert sorted(map(int, routes)) == list(range(k - 1, 32, k))
        assert collections.Counter(
            c for readers in routes.values() for c in readers
        ) == {core: out_split // consumer_out for core in range(32)}
        assert "completed_producer_cores=" in "\n".join(code)


def test_completed_reduction_split_is_independent_of_output_split():
    m, n, k = Symbol("m"), Symbol("n"), Symbol("k")
    prep = SimpleNamespace(
        iter_space=(m, n, k),
        write_index=128 * m + n,
        stick_host_stride=1,
    )
    op = SimpleNamespace(
        iteration_space_ownership=SimpleNamespace(
            work_slices={m: 2, n: 4, k: 4},
            core_id_to_work_slice={
                m: floor(_CORE_ID / 16),
                n: Mod(floor(_CORE_ID / 4), 4),
                k: Mod(_CORE_ID, 4),
            },
            physical_core_count=32,
        )
    )

    with (
        mock_patch("torch_spyre._inductor.pass_utils._is_matmul_op", return_value=True),
        mock_patch(
            "torch_spyre._inductor.pass_utils._prepare_per_core_view",
            return_value=prep,
        ),
    ):
        get_reduction = lx_relayout_module.completed_reduction_on_buf
        assert get_reduction(op, SimpleNamespace(), "result") == _reduction(4, 32)

        op.iteration_space_ownership.work_slices[n] = 1
        assert get_reduction(op, SimpleNamespace(), "result") == _reduction(4, 32)

        # The switch and the op-type check both apply, whichever order.
        with config.patch(lx_completed_reduction_relayout=False):
            assert get_reduction(op, SimpleNamespace(), "result") is None


def test_completed_reduction_on_buf_refuses_an_unsupported_reduction_type():
    """The op-type check survives alongside the dedicated switch: a split
    reduction whose finished core has not been shown on device (here ``argmax``,
    which is not a matmul and not in the allowlist) certifies nothing.
    """
    from torch._inductor.ir import Reduction

    def _typed(rtype):
        node = Reduction.__new__(Reduction)
        object.__setattr__(node, "reduction_type", rtype)
        return node

    get_reduction = lx_relayout_module.completed_reduction_on_buf
    with mock_patch(
        "torch_spyre._inductor.pass_utils._prepare_per_core_view",
        return_value=None,
    ):
        assert (
            get_reduction(
                SimpleNamespace(data=_typed("argmax")), SimpleNamespace(), "result"
            )
            is None
        )


@pytest.mark.parametrize("k_fast", [True, False])
def test_candidate_division_reduction_follows_the_ownership_policy(k_fast):
    """A candidate division names the reduction positions its commitment will.

    With the K-fast order the cores of one reduction are adjacent; without it
    they are one output-slice count apart.
    """
    m, n, k = Symbol("m"), Symbol("n"), Symbol("k")
    prep = SimpleNamespace(
        iter_space=(m, n, k),
        write_index=128 * m + n,
        stick_host_stride=1,
        k_fast=k_fast,
    )
    reduction = pass_utils_module.completed_reduction_for_splits(
        prep, {m: 2, n: 4, k: 4}, 32
    )
    assert reduction is not None and reduction.split == 4
    adjacent = tuple(core % 4 for core in range(32))
    assert (reduction.core_slots == adjacent) == k_fast
    # Each group of four cores that share an output slice has every position once.
    groups = collections.defaultdict(list)
    for core, position in enumerate(reduction.core_slots):
        groups[core // 4 if k_fast else core % 8].append(position)
    assert all(sorted(group) == [0, 1, 2, 3] for group in groups.values())
    assert (
        pass_utils_module.completed_reduction_for_splits(prep, {m: 2, n: 4, k: 1}, 8)
        is None
    )


@pytest.mark.parametrize("k", [2, 3, 4, 8])
def test_completed_reduction_finisher_is_the_last_position_not_the_last_core(k):
    """The core at the last reduction position writes. Group cores may interleave
    or run in descending order; adjacency and core-id order do not matter."""
    derive = lx_relayout_module.derive_completed_reduction_routes
    cores = 2 * k
    compact = _view({0: 2}, {0: _CORE_ID}, 2)
    # Interleaved groups: core c reduces output slice c % 2 at position c // 2.
    interleaved = _view({0: 2}, {0: Mod(_CORE_ID, 2)}, cores)
    assert derive(
        interleaved, compact, _reduction(k, cores, slot=lambda core: core // 2)
    ) == ((cores - 2, (0,)), (cores - 1, (1,)))
    # Adjacent groups with positions in descending core order.
    adjacent = _view({0: 2}, {0: floor(_CORE_ID / k)}, cores)
    assert derive(
        adjacent, compact, _reduction(k, cores, slot=lambda core: k - 1 - core % k)
    ) == ((0, (0,)), (k, (1,)))


@pytest.mark.parametrize(
    "reduction",
    [
        _reduction(4, 8, slot=lambda core: 0),
        _reduction(4, 8, slot=lambda core: min(core % 4, 2)),
        _reduction(4, 4),
    ],
    ids=["one-position", "missing-last-position", "wrong-core-count"],
)
def test_completed_reduction_rejects_groups_without_every_position_once(reduction):
    source = _view({0: 2}, {0: floor(_CORE_ID / 4)}, 8)
    destination = _view({0: 2}, {0: _CORE_ID}, 2)
    with pytest.raises(ValueError, match="completed-reduction|unsupported"):
        lx_relayout_module.derive_completed_reduction_routes(
            source, destination, reduction
        )


@config.patch({"sencores": 8})
def test_completed_reduction_routes_survive_alignment_unchanged():
    m, n = Symbol("m"), Symbol("n")
    coordinates = [Mod(n, 32), floor(n / 32), Mod(m, 64)]
    source_view = PerCoreView(((1, 2),), ((1, floor(_CORE_ID / 4)),), num_cores=8)
    destination_view = PerCoreView(
        ((1, 2), (2, 4)),
        ((1, floor(_CORE_ID / 4)), (2, Mod(_CORE_ID, 4))),
        num_cores=8,
    )
    planned_routes = ((3, (0, 1, 2, 3)), (7, (4, 5, 6, 7)))
    spec = _completed_route_spec(
        source_view,
        destination_view,
        [32, 8, 64],
        coordinates,
        {n: (Integer(256), 2), m: (Integer(64), 4)},
        planned_routes,
        256,
        _reduction(4, 8),
    )

    root, allocations = _compile_spec(spec)

    assert set(root["dscs_"][0]) == {"shuffle"}
    assert spec.completed_producer_cores == (3, 7)
    assert "prodConsList" not in root
    assert root["numCoresUsed_"] == 2
    source_map, destination_map = [
        node["coordinates_"]["coreIdToWkSlice_"] for node in allocations
    ]
    assert set(source_map) == {"3", "7"}
    assert set(destination_map) == {str(core) for core in range(8)}


@config.patch({"sencores": 32})
def test_completed_reduction_can_copy_to_its_sixteen_consumers():
    # PR783's emitted B8/N2/K2 order: adjacent cores contribute to one result.
    source = _view(
        {0: 8, 1: 2},
        {0: Mod(floor(_CORE_ID / 2), 8), 1: floor(_CORE_ID / 16)},
        32,
    )
    destination = _view({0: 8, 1: 2}, {0: Mod(_CORE_ID, 8), 1: floor(_CORE_ID / 8)}, 16)
    routes = lx_relayout_module.derive_completed_reduction_routes(
        source, destination, _reduction(2, 32)
    )
    assert routes == tuple((2 * core + 1, (core,)) for core in range(16))
    assert not lx_relayout_module.movement_supported(source, destination, 32, 16)

    b, n, stick = Symbol("b"), Symbol("n"), Symbol("stick")
    spec = _completed_route_spec(
        source,
        destination,
        [8, 128, 64],
        [b, n, stick],
        {b: (Integer(8), 8), n: (Integer(128), 2), stick: (Integer(64), 1)},
        routes,
        65536,
        _reduction(2, 32),
    )
    from torch_spyre._inductor.op_spec_validation import (
        _check_completed_reduction_route,
        OpSpecValidationError,
    )

    _check_completed_reduction_route(spec, "test")
    producers = spec.completed_producer_cores
    for invalid in (producers[:-1], (32, *producers[1:])):
        with pytest.raises(OpSpecValidationError):
            _check_completed_reduction_route(
                replace(spec, completed_producer_cores=invalid), "test"
            )
    root, allocations = _compile_spec(spec)
    # The core fold spans every core on the system, not only the active ones.
    assert {
        attr["factor_"]
        for allocation in allocations
        for attr in allocation["startAddressCoreCorelet_"]["dim_prop_attr"]
        if attr["label_"] == "core"
    } == {32}
    assert "prodConsList" not in root
    source_map, destination_map = [
        allocation["coordinates_"]["coreIdToWkSlice_"] for allocation in allocations
    ]
    assert set(source_map) == {str(2 * c + 1) for c in range(16)}
    assert set(destination_map) == {str(c) for c in range(16)}


@config.patch({"sencores": 32})
def test_completed_reduction_gathers_finished_output_halves():
    source = _view(
        {0: 8, 2: 2},
        {0: Mod(floor(_CORE_ID / 2), 8), 2: floor(_CORE_ID / 16)},
        32,
    )
    destination = _view({0: 8, 1: 4}, {0: Mod(_CORE_ID, 8), 1: floor(_CORE_ID / 8)}, 32)
    routes = lx_relayout_module.derive_completed_reduction_routes(
        source, destination, _reduction(2, 32)
    )
    assert routes == tuple(
        (core, tuple(range((core // 2) % 8, 32, 8))) for core in range(1, 32, 2)
    )
    b, m, n = Symbol("b"), Symbol("m"), Symbol("n")
    spec = _completed_route_spec(
        source,
        destination,
        [8, 4, 2, 64],
        [b, m, floor(n / 64), Mod(n, 64)],
        {b: (Integer(8), 8), m: (Integer(4), 4), n: (Integer(128), 1)},
        routes,
        65536,
        _reduction(2, 32),
    )
    from torch_spyre._inductor.op_spec_validation import (
        _check_completed_reduction_route,
        OpSpecValidationError,
    )

    _check_completed_reduction_route(spec, "test")
    producers = spec.completed_producer_cores
    for invalid in (
        producers[:-1],
        (1, *producers),
        (0, *producers),
        # A core that is not the last of its group does not hold the result.
        (0, *producers[1:]),
    ):
        with pytest.raises(OpSpecValidationError):
            _check_completed_reduction_route(
                replace(spec, completed_producer_cores=invalid), "test"
            )
    positions = spec.completed_reduction_positions
    for wrong in (
        (),
        positions[:-1],
        # The last position moves to the other core of each group.
        tuple(1 - position for position in positions),
        (0,) * len(positions),
    ):
        with pytest.raises(OpSpecValidationError):
            _check_completed_reduction_route(
                replace(spec, completed_reduction_positions=wrong), "test"
            )
    root, allocations = _compile_spec(spec)
    assert "prodConsList" not in root
    assert root["numCoresUsed_"] == 16
    source_map, destination_map = [
        allocation["coordinates_"]["coreIdToWkSlice_"] for allocation in allocations
    ]
    assert set(source_map) == {str(core) for core in range(1, 32, 2)}
    assert set(destination_map) == {str(core) for core in range(32)}


def test_completed_reduction_rejects_a_destination_slice_without_an_owner():
    """A destination that splits a tensor into five slices over four cores leaves
    a slice with no core to read it."""
    source = _view({0: 2}, {0: floor(_CORE_ID / 2)}, 4)
    destination = _view({0: 5}, {0: Mod(_CORE_ID, 5)}, 4)
    with pytest.raises(ValueError, match="without owner"):
        lx_relayout_module.derive_completed_reduction_routes(
            source, destination, _reduction(2, 4)
        )


def test_completed_reduction_rejects_a_core_count_that_does_not_divide_the_source():
    source = _view({0: 4}, {0: floor(_CORE_ID / 2)}, 8)
    destination = _view({0: 3}, {0: _CORE_ID}, 3)
    with pytest.raises(
        ValueError, match="unsupported completed-reduction ownership geometry"
    ):
        lx_relayout_module.derive_completed_reduction_routes(
            source, destination, _reduction(2, 8)
        )


def test_completed_reduction_rejects_the_fan_in_ten_geometry_with_a_row_split():
    """The gather geometry #7055 rules out -- fan-in 10 with a second split
    destination axis -- is rejected at planning, not in the backend compiler.

    The geometry needs 20 owner slices with a reduction split of 2, so 40
    producer cores; no supported machine has that many. Fan-in 10 without a
    row split compiled and was exact, so only the combined shape is refused.
    """
    source = _view({0: 20}, {0: Mod(_CORE_ID, 20)}, 40)
    reduction = _reduction(2, 40, slot=lambda core: core // 20)
    destination = _view(
        {0: 2, 1: 10}, {0: floor(_CORE_ID / 10), 1: Mod(_CORE_ID, 10)}, 20
    )
    with pytest.raises(ValueError, match="not emittable"):
        lx_relayout_module.derive_completed_reduction_routes(
            source, destination, reduction
        )
    # Fan-in 10 over the whole result (no split destination axis) stays legal.
    replicated = _view({}, {}, 2)
    assert lx_relayout_module.derive_completed_reduction_routes(
        source, replicated, reduction
    )


@pytest.mark.parametrize(
    "destination,routes",
    [
        # Fewer consumer cores: each collects two finished pieces.
        (
            _view({0: 2}, {0: _CORE_ID}, 2),
            ((1, (0,)), (3, (0,)), (5, (1,)), (7, (1,))),
        ),
        # One consumer core collects all four.
        (
            _view({}, {}, 1),
            ((1, (0,)), (3, (0,)), (5, (0,)), (7, (0,))),
        ),
        # Two cores read each half.
        (
            _view({0: 2}, {0: Mod(_CORE_ID, 2)}, 4),
            ((1, (0, 2)), (3, (0, 2)), (5, (1, 3)), (7, (1, 3))),
        ),
        # Every consumer core reads the whole result.
        (
            _view({}, {}, 8),
            tuple((core, tuple(range(8))) for core in (1, 3, 5, 7)),
        ),
    ],
    ids=["two-cores", "one-core", "two-readers-per-half", "replicated"],
)
def test_completed_reduction_serves_any_destination_that_divides_the_source(
    destination, routes
):
    source = _view({0: 4}, {0: floor(_CORE_ID / 2)}, 8)
    assert (
        lx_relayout_module.derive_completed_reduction_routes(
            source, destination, _reduction(2, 8)
        )
        == routes
    )


@pytest.mark.parametrize(
    "source,destination,reduction,routes",
    [
        # 12 output slices, 8 consumer cores: some pieces feed two consumers.
        (
            _view({0: 12}, {0: floor(_CORE_ID / 2)}, 24),
            _view({0: 8}, {0: _CORE_ID}, 8),
            _reduction(2, 24),
            {
                1: (0,),
                3: (0, 1),
                5: (1,),
                7: (2,),
                9: (2, 3),
                11: (3,),
                13: (4,),
                15: (4, 5),
                17: (5,),
                19: (6,),
                21: (6, 7),
                23: (7,),
            },
        ),
        # 4 output slices, 6 consumer cores: some consumers read two pieces.
        (
            _view({0: 4}, {0: floor(_CORE_ID / 6)}, 24),
            _view({0: 6}, {0: _CORE_ID}, 6),
            _reduction(6, 24),
            {5: (0, 1), 11: (1, 2), 17: (3, 4), 23: (4, 5)},
        ),
    ],
    ids=["uneven-fan-out", "uneven-fan-in"],
)
def test_completed_reduction_serves_uneven_fan_in_and_fan_out(
    source, destination, reduction, routes
):
    derived = lx_relayout_module.derive_completed_reduction_routes(
        source, destination, reduction
    )
    assert dict(derived) == routes


def test_matching_completed_reduction_routes_reports_what_it_captured():
    """The helper's own failure paths: with no captured call matching the
    emitted producer-core set it raises naming every captured set, and two
    matching calls that disagree raise rather than silently taking the
    first. Agreeing matches collapse to one dict."""

    odd = ((1, (0, 1)), (3, (2, 3)))
    even = ((0, (0, 1)), (2, (2, 3)))
    calls = [(None, None, 2, even), (None, None, 2, odd), (None, None, 2, odd)]

    assert _matching_completed_reduction_routes(calls, (1, 3)) == dict(odd)
    with pytest.raises(
        AssertionError, match=r"captured sets: \[\(0, 2\), \(1, 3\), \(1, 3\)\]"
    ):
        _matching_completed_reduction_routes(calls, (5, 7))
    with pytest.raises(AssertionError, match=r"captured sets: \[\]"):
        _matching_completed_reduction_routes([], (1, 3))
    disagreeing = (None, None, 2, ((1, (0,)), (3, (2,))))
    with pytest.raises(AssertionError, match="disagree"):
        _matching_completed_reduction_routes(calls + [disagreeing], (1, 3))


def aot_backend(gm: GraphModule, example_inputs: Sequence[InputType]):
    decompositions = get_decompositions(
        [
            torch.ops.aten.gelu.default,
            torch.ops.aten.gelu_backward.default,
        ]
    )

    def fw(gm: GraphModule, example_inputs: Sequence[InputType]) -> Any:
        for node in gm.graph.nodes:
            if node.op not in ["placeholder", "output"]:
                meta = node.meta.get("custom", {})
                assert meta.get("custom_hint", 0) == 1

        return make_boxed_func(gm.forward)

    def bw(gm: GraphModule, example_inputs: Sequence[InputType]) -> Any:
        return make_boxed_func(gm.forward)

    return aot_module_simplified(
        gm,
        example_inputs,
        fw_compiler=fw,
        bw_compiler=bw,
        decompositions=decompositions,
    )  # type: ignore


class TestAOTAnnotationAssumptions(DynamoTestCase):
    def _compile_and_run(self, model: torch.nn.Module):
        x = torch.randn((64, 64), dtype=torch.float16, device="cpu")
        compiled = torch.compile(model, fullgraph=True, backend=aot_backend)
        for i in range(2):
            compiled(x)

    def test_dead_code_elimination(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                with torch.fx.traceback.annotate({"custom_hint": 1}):
                    y = torch.zeros_like(x)
                    y = torch.cos(y)
                    return x + 1

        self._compile_and_run(TestModule())

    def test_decomposition(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                with torch.fx.traceback.annotate({"custom_hint": 1}):
                    return torch.nn.functional.gelu(x)

        self._compile_and_run(TestModule())

    def test_functionalization(self):
        class TestModule(torch.nn.Module):
            def forward(self, x):
                with torch.fx.traceback.annotate({"custom_hint": 1}):
                    y = torch.zeros_like(x)
                    y.add_(x)
                    return y

        self._compile_and_run(TestModule())


@pytest.mark.parametrize(
    "expression,width_extent",
    [
        ("2*h+floor(w/64)", 192),  # crosses a head shard
        ("2*h+floor(w/64)+1", 128),
        ("2*h-floor(w/64)", 128),
        ("floor(h*w/64)", 128),
        ("2*h+floor(w/divisor)", 128),
        ("floor(h/2)+floor(w/64)", 128),  # two floors are out of scope
        ("2*h+2*floor(w/64)", 128),  # nonunit floor coefficient
        ("2*h+floor(w/64)+1/2", 128),  # nonintegral outside term
    ],
)
def test_floor_slice_projection_rejects_unproven_access(expression, width_extent):
    from torch_spyre._inductor.slice_ownership import (
        project_floor_affine_slice_axis,
    )

    h, w = sympy.symbols("h w")
    assert (
        project_floor_affine_slice_axis(
            sympy.sympify(expression), 16, 4, {h: 8, w: width_extent}
        )
        is None
    )


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    run_tests()


@pytest.mark.parametrize(
    "case", ["hole", "offset", "reversed", "overlap", "tail", "crossing", "dynamic"]
)
def test_factored_slice_rejects_inexact_products(case):
    from torch_spyre._inductor.slice_ownership import factor_slice_axis

    h, f = Symbol("head"), Symbol("feature")
    coordinate, extents, size, split = 2 * h + floor(f / 64), {h: 2, f: 128}, 4, 4
    if case == "hole":
        coordinate, size = 3 * h + floor(f / 64), 6
    elif case == "offset":
        coordinate += 1
    elif case == "reversed":
        coordinate = 2 * h - floor(f / 64)
    elif case == "overlap":
        coordinate = h + floor(f / 64)
    elif case == "tail":
        extents[f] = 127
    elif case == "crossing":
        coordinate, extents, size, split = 3 * h + f, {h: 2, f: 3}, 6, 3
    else:
        extents[f] = Symbol("dynamic")
    assert factor_slice_axis(coordinate, size, split, _CORE_ID, extents) is None


@pytest.mark.parametrize(
    "source_address,destination_address,source_bytes,destination_bytes,error",
    [
        (0, 8192, 8192, 16384, None),
        (16384, 0, 8192, 16384, None),
        (0, 8191, 8192, 16384, "overlap"),
        (16383, 0, 8192, 16384, "overlap"),
        (-1, 8192, 8192, 16384, "invalid physical span"),
        (16384, -1, 8192, 16384, "invalid physical span"),
        (0, 8192, 0, 16384, "invalid physical span"),
        (16384, 0, 8192, 0, "invalid physical span"),
        (None, 8192, 8192, 16384, "missing an allocated address"),
        (16384, None, 8192, 16384, "missing an allocated address"),
    ],
)
def test_contraction_requires_disjoint_full_physical_spans(
    source_address, destination_address, source_bytes, destination_bytes, error
):
    plan = replace(
        _relayout_plan(),
        source_view=_view({0: 32}, {0: _CORE_ID}, 32),
        destination_view=_view({0: 16}, {0: _CORE_ID}, 16),
        num_cores=32,
        source_address=source_address,
        destination_address=destination_address,
        source_footprint_bytes=source_bytes,
        destination_footprint_bytes=destination_bytes,
    )
    if error is None:
        lx_relayout_module.validate_relayout_spans(plan)
    else:
        with pytest.raises(RuntimeError, match=error):
            lx_relayout_module.validate_relayout_spans(plan)


@pytest.mark.parametrize(
    "source_cores,destination_cores", [(32, 16), (16, 16), (16, 32)]
)
def test_relayout_codegen_wraps_only_a_contracted_operation_frame(
    source_cores, destination_cores
):
    """Keep tensor domains distinct while scheduling every required core.

    This regression covers the existing codegen behavior on main. This PR
    does not change that path. C4 tracks replacing the shape-derived frame
    correction with explicit domains end-to-end in torch-spyre#5716.
    """
    row, feature = Symbol("row"), Symbol("feature")
    source = TensorWorkDivision(
        {row: source_cores // 2, feature: 2},
        {row: floor(_CORE_ID / 2), feature: Mod(_CORE_ID, 2)},
        num_cores=source_cores,
    )
    destination = TensorWorkDivision(
        {row: destination_cores, feature: 1},
        {row: _CORE_ID, feature: Integer(0)},
        num_cores=destination_cores,
    )
    base = TensorArg(
        True,
        -1,
        DataFormats.SEN169_FP16,
        [512, 2, 64],
        [row, floor(feature / 64), Mod(feature, 64)],
        {"lx": 0},
    )
    spec = OpSpec(
        IDENTITY_OP,
        False,
        {row: (512, destination_cores), feature: (128, 1)},
        [
            replace(base, work_division=source),
            replace(
                base,
                is_input=False,
                allocation={"lx": 8192},
                work_division=destination,
            ),
        ],
        {LX_RELAYOUT_INFO_KEY: True},
        core_id_to_work_slice={row: _CORE_ID, feature: Integer(0)},
    )
    parsed, renamed = parse_op_spec(spec)
    r, f = renamed[row], renamed[feature]
    assert parsed.opfunc == "shuffle", "unequal ownership became an ordinary identity"
    assert parsed.num_cores == max(source_cores, destination_cores)
    assert parsed.work_slices == {r: destination_cores, f: 1}
    assert parsed.core_id_to_work_slice[f] == 0
    actual_source, actual_destination = [arg.work_division for arg in parsed.args]
    assert actual_source.num_cores == source_cores
    assert actual_source.work_slices == {r: source_cores // 2, f: 2}
    assert actual_source.core_id_to_work_slice == {
        r: floor(_CORE_ID / 2),
        f: Mod(_CORE_ID, 2),
    }
    assert actual_destination.num_cores == destination_cores
    assert actual_destination.work_slices == {r: destination_cores, f: 1}
    assert actual_destination.core_id_to_work_slice == {r: _CORE_ID, f: 0}
    assert not actual_source.same_ownership(actual_destination)
    assert spec.core_id_to_work_slice == {row: _CORE_ID, feature: 0}
    assert spec.args[0].work_division is source
    assert spec.args[1].work_division is destination
    # The certificate and per-tensor-ownership guard remain mandatory.
    with pytest.raises(AssertionError, match="per-tensor ownership"):
        parse_op_spec(replace(spec, op_info={}))


@pytest.mark.parametrize(
    "source_cores,destination_cores", [(32, 16), (16, 16), (16, 32)]
)
def test_relayout_operation_frame_keeps_tensor_domains(source_cores, destination_cores):
    """Contraction repeats the operation frame, not tensor ownership domains."""
    from torch_spyre._inductor.core_mapping import owner_slots, transfer_edges

    row, lane = Symbol("frame_row"), Symbol("frame_lane")
    source_owner = (
        source_cores - 1 - _CORE_ID if source_cores == destination_cores else _CORE_ID
    )
    source = _view({0: source_cores}, {0: source_owner}, source_cores)
    destination = _view({0: destination_cores}, {0: _CORE_ID}, destination_cores)
    source_rows = owner_slots(
        dict(source.core_to_slot), dict(source.work_slice_dims), source_cores
    )
    destination_rows = owner_slots(
        dict(destination.core_to_slot),
        dict(destination.work_slice_dims),
        destination_cores,
    )
    routes = sorted(
        transfer_edges(
            dict(source.work_slice_dims),
            dict(destination.work_slice_dims),
            dict(enumerate(source_rows)),
            dict(enumerate(destination_rows)),
        )
    )
    assert {source for source, _ in routes} == set(range(source_cores))
    assert {destination for _, destination in routes} == set(range(destination_cores))
    # Ordinary copies do not select terminal reduction producers. Production
    # leaves this field empty; route edges can repeat a source on expansion.
    spec = _completed_route_spec(
        source,
        destination,
        [512, 64],
        [row, lane],
        {row: (512, destination_cores), lane: (64, 1)},
        (),
        65536,
    )
    assert spec.completed_producer_cores == ()
    simplify_op_spec(spec)
    operation_cores = math.prod(count for _, count in spec.iteration_space.values())
    original_tensor_domains = [arg.work_division.num_cores for arg in spec.args]
    parsed, _ = parse_op_spec(spec)
    assert operation_cores == destination_cores
    assert parsed.num_cores == max(source_cores, destination_cores)
    assert (
        [arg.work_division.num_cores for arg in parsed.args]
        == original_tensor_domains
        == [source_cores, destination_cores]
    )
    (split_dim,) = [dim for dim, count in parsed.work_slices.items() if count > 1]
    owner = parsed.core_id_to_work_slice[split_dim]
    if source_cores <= destination_cores:
        core = Symbol("physical_core", integer=True)
        assert (
            sympy.simplify(
                Mod(owner.xreplace({_CORE_ID: core}) - core, parsed.num_cores)
            )
            == 0
        ), "equal/expanded operation frame was repeated"
    assert [
        int(owner.xreplace({_CORE_ID: core})) for core in range(parsed.num_cores)
    ] == [core % destination_cores for core in range(parsed.num_cores)]
    for argument, physical_count, expected in zip(
        parsed.args, [source_cores, destination_cores], [source_owner, _CORE_ID]
    ):
        (dimension,) = [
            dim
            for dim, count in argument.work_division.work_slices.items()
            if count > 1
        ]
        formula = argument.work_division.core_id_to_work_slice[dimension]
        assert [
            int(formula.xreplace({_CORE_ID: core})) for core in range(physical_count)
        ] == [
            int(expected.xreplace({_CORE_ID: core})) for core in range(physical_count)
        ]


@pytest.mark.parametrize("enabled", [False, True])
def test_local_read_rollout_declines_before_graph_access(enabled):
    class GraphAccess(Exception):
        pass

    class Graph:
        def get_buffer(self, name):
            raise GraphAccess

    with config.patch(lx_extended_ownership=enabled):
        if enabled:
            with pytest.raises(GraphAccess):
                lx_relayout_module.local_lx_subrange_source(Graph(), "source", [])
        else:
            assert not lx_relayout_module.local_lx_subrange_source(
                Graph(), "source", []
            )


@pytest.mark.parametrize("enabled", [False, True])
def test_hinted_reader_rollout_declines_before_fx_access(enabled):
    from torch_spyre._inductor.materialize_hinted_views import materialize_hinted_views

    class GraphAccess(Exception):
        pass

    class Graph:
        @property
        def nodes(self):
            raise GraphAccess

    with config.patch(
        lx_extended_ownership=enabled,
        lx_planning=True,
        co_optimizing_lx_planning=True,
        lx_planner_relayout=True,
    ):
        if enabled:
            with pytest.raises(GraphAccess):
                materialize_hinted_views(Graph())
        else:
            assert materialize_hinted_views(Graph()) is None


@pytest.mark.parametrize("leading_batch", [False, True])
@pytest.mark.parametrize(
    "violation",
    [
        None,
        "parent_output",
        "parent_write",
        "width",
        "row_split",
        "marked",
        "no_hint",
        "off",
    ],
)
def test_hinted_view_fx_rewrite_and_refusals(monkeypatch, leading_batch, violation):
    """Run the real FX pass with CPU tensor values and an explicit device boundary.

    Only DEVICE_NAME is changed to CPU. The pass, storage checks, hint checks,
    graph edits, and graph execution use their actual implementations.
    """
    import copy

    import torch
    from torch.fx import Graph, GraphModule
    from torch_spyre._inductor import materialize_hinted_views as pass_module

    monkeypatch.setattr(pass_module, "DEVICE_NAME", "cpu")
    graph = Graph()
    rows, features = 6, 256
    width = 96 if violation == "width" else 128
    shape = ([1] if leading_batch else []) + [rows, 2, width // 2]
    inputs = (
        torch.arange(rows * 64, dtype=torch.float16).reshape(rows, 64) / 1024,
        torch.arange(64 * features, dtype=torch.float16).reshape(64, features) / 32768,
    )
    left, right = graph.placeholder("left"), graph.placeholder("right")
    left.meta["val"], right.meta["val"] = inputs

    def call(target, args, value):
        node = graph.call_function(target, args)
        node.meta["val"] = value
        return node

    parent = call(torch.ops.aten.mm.default, (left, right), inputs[0] @ inputs[1])
    selected = call(
        torch.ops.aten.slice.Tensor,
        (parent, 1, 64, 64 + width),
        parent.meta["val"][:, 64 : 64 + width],
    )
    view = call(
        torch.ops.aten.view.default, (selected, shape), selected.meta["val"].view(shape)
    )
    names = (["batch"] if leading_batch else []) + ["row", "head", "lane"]
    hint = {
        "named_dims": names,
        "work_div": {"row": 4 if violation == "row_split" else 2},
    }
    if violation != "no_hint":
        view.meta["custom"] = {"_hint_work_division": hint}
    if violation == "marked":
        view.meta["spyre_compact_reader"] = True
    if violation == "parent_write":
        call(torch.ops.aten.add_.Tensor, (parent, 1), parent.meta["val"] + 1)
    result = call(torch.ops.aten.add.Tensor, (view, 1), view.meta["val"] + 1)
    graph.output((result, parent) if violation == "parent_output" else result)
    graph.lint()
    before = str(graph)
    original_hint = copy.deepcopy(view.meta.get("custom"))
    expected = GraphModule({}, graph)(*inputs)

    with config.patch(
        lx_planning=True,
        co_optimizing_lx_planning=True,
        lx_planner_relayout=True,
        lx_extended_ownership=violation != "off",
    ):
        pass_module.materialize_hinted_views(graph)
        clones = [
            node for node in graph.nodes if node.target == torch.ops.aten.clone.default
        ]
        if violation is not None:
            assert str(graph) == before
            assert not clones
            return
        assert len(clones) == 1
        compact = clones[0]
        flat = compact.args[0]
        restored = result.args[0]
        assert flat.target == restored.target == torch.ops.aten.view.default
        assert flat.args == (view, [rows, width])
        assert restored.args == (compact, shape)
        assert compact.meta["val"].is_contiguous()
        assert (
            compact.meta["val"].untyped_storage()._cdata
            != view.meta["val"].untyped_storage()._cdata
        )
        assert view.meta["custom"] == original_hint
        assert compact.meta["custom"]["_hint_work_division"]["named_dims"] == [
            "row",
            f"_untracked_compact_width_{width}",
        ]
        assert view.meta["spyre_compact_reader"] is True
        assert torch.equal(GraphModule({}, graph)(*inputs), expected)
        rewritten = str(graph)
        pass_module.materialize_hinted_views(graph)
        assert str(graph) == rewritten, "A second pass duplicated the materialization"
