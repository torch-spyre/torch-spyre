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

import math
from collections.abc import Sequence
from contextlib import contextmanager
import functools
import itertools
from types import SimpleNamespace
from typing import Callable, TypeVarTuple, Unpack, Optional, override

import unittest
from unittest.mock import MagicMock, create_autospec, patch
import torch

from torch._inductor import config as t_inductor_config
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import (
    ComputedBuffer,
    FixedLayout,
    Layout,
    MutationLayoutSHOULDREMOVE,
    Pointwise,
    ReinterpretView,
    StorageBox,
    TensorBox,
)

from torch_spyre._inductor.passes import CustomPreSchedulingPasses
from torch_spyre._inductor.loop_node import LoopNode
from torch_spyre._inductor.loop_queries import LoopProgram
from torch_spyre._inductor import passes
from torch_spyre._inductor import config as ts_inductor_config
from torch_spyre._inductor.optimizer.graph import SpyreOptimizationGraph
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.solve_facts import SolveFacts
from torch_spyre._inductor.optimizer.buffer_reader import (
    handoff_child_start,
    handoff_parent_end,
    inplace_edge_ok,
)
from torch_spyre._inductor.pass_utils import op_read_writes
from torch_spyre._inductor.patches import enable_spyre_context
from torch_spyre._inductor.scratchpad.graph_editor import GraphEditor
from torch_spyre._inductor.scratchpad.utils import liveness
from torch_spyre._inductor.loop_node import flat_view


try:
    from ortools.sat.python import cp_model  # noqa: F401

    _HAS_ORTOOLS = True
except ImportError:
    _HAS_ORTOOLS = False
    OrToolsFamily = None  # type: ignore[assignment,misc]


Ts = TypeVarTuple("Ts")


def _graph_editor_test_buffer(name: str) -> ComputedBuffer:
    device = torch.device("spyre")
    return ComputedBuffer(
        name=name,
        layout=FixedLayout(device, torch.float16, [2, 3]),
        data=Pointwise(
            device=device,
            dtype=torch.float16,
            inner_fn=lambda _i0, _i1: 0,
            ranges=[2, 3],
        ),
    )


def test_change_graph_output_skips_unrelated_view_and_preserves_matching_view():
    old = _graph_editor_test_buffer("old")
    new = _graph_editor_test_buffer("new")
    unrelated = _graph_editor_test_buffer("unrelated")
    view_layout = FixedLayout(
        torch.device("spyre"), torch.float16, [3, 2], [1, 3], offset=1
    )
    view = ReinterpretView(data=StorageBox(old), layout=view_layout)
    output = TensorBox(StorageBox(view))
    unrelated_view = ReinterpretView(
        data=StorageBox(unrelated), layout=unrelated.layout
    )
    unrelated_output = TensorBox(StorageBox(unrelated_view))
    lowering = SimpleNamespace(graph_outputs=[unrelated_output, output])
    editor = object.__new__(GraphEditor)
    editor.lowering = lowering

    editor.change_graph_output(old, new)

    assert lowering.graph_outputs[0] is unrelated_output
    assert unrelated_view.data.data is unrelated
    assert lowering.graph_outputs[1] is output
    assert output.data.data is view
    assert view.layout is view_layout
    assert view.data.data is new


def test_output_clone_precedes_consumers_in_lowered_order():
    """Name-sorted users must not place a drain after an earlier reader."""
    from torch_spyre._C import SpyreTensorLayout
    from torch_spyre._inductor.ir import FixedTiledLayout
    from torch_spyre._inductor.scratchpad import graph_editor as ge

    fx_graph = torch.fx.Graph()
    source_fx = fx_graph.placeholder("source")
    early_fx = fx_graph.call_function(torch.neg, (source_fx,))
    late_fx = fx_graph.call_function(torch.relu, (source_fx,))
    fx_graph.output((early_fx, late_fx))
    gm = torch.fx.GraphModule(torch.nn.Module(), fx_graph)

    def buffer(name, origin):
        result = _graph_editor_test_buffer(name)
        result.origins.add(origin)
        result.origin_node = origin
        return result

    source = buffer("source", source_fx)
    source.layout = FixedTiledLayout(
        torch.device("spyre"),
        torch.float16,
        [2, 3],
        [3, 1],
        SpyreTensorLayout([2, 3], [3, 1], torch.float16, [0, 1]),
    )
    source.layout.allocation["lx"] = 128
    early = buffer("buf59", early_fx)
    late = buffer("buf121", late_fx)
    operations = [source, early, late]
    lowering = SimpleNamespace(
        operations=operations,
        orig_gm=gm,
        register_buffer=lambda _buf: "drain",
    )
    editor = object.__new__(GraphEditor)
    editor.lowering = lowering
    editor.fx_graph = fx_graph
    editor.clone_aten_op = torch.clone
    clone_data = _graph_editor_test_buffer("clone_data").data

    with (
        patch.object(
            ge,
            "clone_lowering",
            return_value=TensorBox(StorageBox(clone_data)),
        ),
        patch.object(
            ge,
            "register_operation_after_graph_edit",
            side_effect=lambda graph, op: graph.operations.append(op),
        ),
        patch.object(ge, "copy_op_metadata"),
        patch.object(ge, "iteration_space_from_op", return_value={}),
        patch.object(ge, "commit_iteration_space_ownership"),
    ):
        drain = editor.push_allocation_with_clone(
            source, [late, early], input=False, private=True
        )

    assert operations == [source, drain, early, late]
    assert early_fx.args == late_fx.args == (drain.origin_node,)
    assert drain.layout.allocation == {}
    assert source.layout.allocation == {"lx": 128}
    fx_graph.lint()


def test_nested_spyre_context_runs_pre_scheduling_once():
    calls = []

    class CountingPreSchedulingPasses:
        def __call__(self, graph):
            calls.append(graph)

    graph = SimpleNamespace(graph=SimpleNamespace(owning_module=None))
    with (
        patch.object(passes, "CustomPreSchedulingPasses", CountingPreSchedulingPasses),
        patch.object(GraphLowering, "_update_scheduler", lambda _self: None),
        enable_spyre_context([]),
        enable_spyre_context([]),
    ):
        GraphLowering._update_scheduler(graph)

    assert calls == [graph]


def test_cooptimizing_allocator_rejects_relayout_results_without_asserts():
    """Unsupported paired plans remain fail-closed under ``python -O``."""

    import torch_spyre._inductor.scratchpad.allocator as allocator_module

    solver = create_autospec(allocator_module.CoreDivisionLayoutSolver, instance=True)
    solver.buffers = []
    solver.plan_layout_and_core_divisions.return_value = [
        SimpleNamespace(lx_relayout_plans=[object()])
    ]
    allocator = allocator_module.CoOptimizingAllocator(
        # Never built: the test hands _solve the mock directly.
        layout_planning=allocator_module.SAFamily,
        size=0,
    )
    graph = SimpleNamespace(operations=[], get_output_names=lambda: [])
    allocator._hardware = SPYRE_V1
    allocator._optimization_graph = SpyreOptimizationGraph(solve=SolveFacts())
    with (
        patch(
            "torch_spyre._inductor.optimizer.solver_inputs.op_buffer_names",
            return_value=[],
        ),
        unittest.TestCase().assertRaisesRegex(
            AssertionError, "CoOptimizingAllocator does not support LX relayout"
        ),
    ):
        allocator._solve(solver, graph, program=LoopProgram([], input_names=()))
    solver.plan_layout_and_core_divisions.assert_called_once()


class CustomPreSchedulingPassesWithOurPasses(CustomPreSchedulingPasses):
    """torch_spyre._inductor.patches.enable_spyre_context sets
    torch._inductor.config._post_fusion_custom_pass to
    torch_spyre._inductor.passes.CustomPostFusionPasses(), so we have to monkey patch that class
    to add the ability to add custom passes."""

    test_instance: Optional["BaseTestScratchpadUsage"] = None

    @classmethod
    def initialize(cls, test_instance: "BaseTestScratchpadUsage"):
        cls.test_instance = test_instance

    @override
    def __call__(self, graph: GraphLowering) -> None:
        assert self.test_instance is not None, (
            "CustomPreSchedulingPassesWithOurPasses.test_instance must be set to an instance of "
            "BaseTestScratchpadUsage before get_passes is called"
        )
        super().__call__(graph)
        for f in self.test_instance.our_pre_scheduling_passes:
            f(graph)


class BaseTestScratchpadUsage(unittest.TestCase):
    our_pre_scheduling_passes: list[Callable[[GraphLowering], None]] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.patchers = []

    def setUp(self):
        torch.manual_seed(0xAFFE)
        # Per test, so a pass added by one test cannot reach another.
        self.our_pre_scheduling_passes = []

        self.patchers.append(t_inductor_config.patch("force_disable_caches", True))
        self.patchers.append(
            ts_inductor_config.patch("allow_all_ops_in_lx_planning", True)
        )
        CustomPreSchedulingPassesWithOurPasses.initialize(self)
        self.patchers.append(
            patch.object(
                passes,
                "CustomPreSchedulingPasses",
                CustomPreSchedulingPassesWithOurPasses,
            )
        )

        for p in self.patchers:
            p.__enter__()

        torch.compiler.reset()

    def tearDown(self):
        for p in self.patchers:
            p.__exit__(None, None, None)

        torch.compiler.reset()

    def rand_device(self, shape: Sequence[int]):
        result = torch.rand(shape, dtype=torch.float16, device="spyre")
        return result

    @contextmanager
    def pre_scheduling_iterating_pass(
        self,
        f: Callable[[GraphLowering], None],
    ):
        """Context manager to add a post fusion custom pass that processes each node independently
        using `f`."""

        def new_pass(graph: GraphLowering) -> None:
            f(graph)

        self.our_pre_scheduling_passes.append(new_pass)
        try:
            yield
        finally:
            # Without this, a compile that raises leaves the pass installed and
            # it runs inside every later test's compile.
            self.our_pre_scheduling_passes.remove(new_pass)

    def compile_and_collect_mem_usage(
        self, f: Callable[[Unpack[Ts]], torch.Tensor], args: tuple[Unpack[Ts]]
    ) -> tuple[torch.Tensor, dict[str, str]]:
        mem_usages = {}

        def visitor(graph: GraphLowering) -> None:
            nonlocal mem_usages
            operations = graph.operations
            for op in operations:
                buf_name = op.name
                buffer = graph.get_buffer(buf_name)
                # Multi-output ops (e.g. fused attention) expose a
                # MultiOutputLayout placeholder here instead of a real
                # Layout; get_layout() raises for it, so skip until a
                # concrete Layout is available.
                if not isinstance(getattr(buffer, "layout", None), Layout):
                    continue
                layout = buffer.get_layout()
                if isinstance(layout, MutationLayoutSHOULDREMOVE):
                    layout = layout.real_layout()
                device_layout = layout.device_layout
                allocation = getattr(layout, "allocation", {})
                mem_usages[buf_name] = {
                    "location": "LX" if "lx" in allocation else "HBM",
                    "size": math.prod(device_layout.device_size[:-1]) * 128,
                }

        with self.pre_scheduling_iterating_pass(visitor):
            compiled_kernel = torch.compile(f, fullgraph=True)
            result = compiled_kernel(*args).to("cpu")

        return (result, mem_usages)

    def measure_hbm_transfers(
        self, model: Callable[[Unpack[Ts]], torch.Tensor], args: tuple[Unpack[Ts]]
    ) -> tuple[torch.Tensor | None, int]:
        """Compile ``model`` and return ``(result, hbm_bytes)``, where
        ``hbm_bytes`` is the total size of all HBM-resident buffers. LX-resident
        buffers are treated as free."""
        result, mem_usages = self.compile_and_collect_mem_usage(model, args)
        hbm_transfers = sum(
            mem_usage["size"]
            for mem_usage in mem_usages.values()
            if mem_usage["location"] == "HBM"
        )
        return (result, hbm_transfers)

    def assert_uses_lx(self, mem_usages: dict[str, dict]) -> None:
        """Assert the allocator placed at least one buffer in LX."""
        self.assertTrue(
            any(mem_usage["location"] == "LX" for mem_usage in mem_usages.values()),
            "Expected at least one buffer to be allocated in LX, but none were",
        )

    def run_case(self, params: dict, factory: Callable) -> None:
        """Body for one metaclass-generated parameterized case. Overridden by
        classes using ``_ParameterizedScratchpadMeta``: ``params`` is the config
        combo (empty when the class has no ``parameter_axes``) and
        ``factory(self) -> (model, args, kwargs)``."""
        raise NotImplementedError

    def run_test(
        self,
        model: Callable[[Unpack[Ts]], torch.Tensor],
        args: tuple[Unpack[Ts]],
        **kwargs,
    ):
        """Run the current class's test procedure on the given model and arguments. Override this
        in each subclass."""
        cpu_result = model(*(t.to("cpu") for t in args))

        with ts_inductor_config.patch(lx_planning=True):
            device_result, mem_usages = self.compile_and_collect_mem_usage(model, args)

        self.assert_uses_lx(mem_usages)

        atol = kwargs.get("atol", 1e-4)
        rtol = kwargs.get("rtol", 1e-5)
        self.assertTrue(
            torch.allclose(cpu_result, device_result, atol=atol, rtol=rtol),
            "Results do not match",
        )

    def _simple_mlp(
        self,
    ) -> tuple[Callable[..., torch.Tensor], tuple[torch.Tensor, ...]]:
        """Two-layer linear MLP matching ``SimpleMLP`` from the provenance
        example: ``nn.Linear -> silu -> nn.Linear``.
        """
        seq_len, in_dim, hidden_dim, out_dim = 128, 256, 1024, 256
        fc1 = torch.nn.Linear(in_dim, hidden_dim).half()
        fc2 = torch.nn.Linear(hidden_dim, out_dim).half()

        def mlp(x, w1, b1, w2, b2):
            return torch.nn.functional.linear(
                torch.nn.functional.silu(torch.nn.functional.linear(x, w1, b1)), w2, b2
            )

        x = torch.randn(seq_len, in_dim, dtype=torch.float16).to("spyre")
        args = (
            x,
            fc1.weight.to("spyre"),
            fc1.bias.to("spyre"),
            fc2.weight.to("spyre"),
            fc2.bias.to("spyre"),
        )
        return mlp, args

    def _swiglu(
        self,
    ) -> tuple[Callable[..., torch.Tensor], tuple[torch.Tensor, ...]]:
        """A single functional SwiGLU layer."""
        seq_len, in_dim, hidden_dim = 128, 256, 1024

        fc_gate = torch.nn.Linear(in_dim, hidden_dim).half()
        fc_up = torch.nn.Linear(in_dim, hidden_dim).half()

        def swiglu(x, w_gate, b_gate, w_up, b_up):
            gate = torch.nn.functional.linear(x, w_gate, b_gate)
            up = torch.nn.functional.linear(x, w_up, b_up)
            return torch.nn.functional.silu(gate) * up

        x = torch.randn(seq_len, in_dim, dtype=torch.float16).to("spyre")
        args = (
            x,
            fc_gate.weight.to("spyre"),
            fc_gate.bias.to("spyre"),
            fc_up.weight.to("spyre"),
            fc_up.bias.to("spyre"),
        )
        return swiglu, args


class _ParameterizedScratchpadMeta(type):
    """Data-driven metaclass that expands a model list (and, optionally, a
    cartesian product of config axes) into one test *method* per case on a
    single collected class.

    A class carrying ``parameter_models`` (the ``(label, factory)`` list) gets a
    ``test_<label>`` method per model. If it also carries ``parameter_axes``
    (axis name -> values), it gets a ``test_<label>__<combo>`` method per
    ``(model, config-combo)`` instead. Each generated method delegates to the
    class's ``run_case(self, params, factory)`` — so the per-case body (apply
    the combo and check correctness, compare HBM off vs on, ...) is defined by
    the class, not baked into the metaclass.

    A class may also define a static ``case_decorators(params) -> list`` hook.
    Each decorator it returns is applied to the generated method for that combo
    (e.g. mark the ``cpsat`` combos ``expectedFailure``). Absent hook -> no
    per-case decoration.

    Generating methods rather than sibling classes keeps everything in the
    ``attrs`` dict handed to ``__new__`` — no module-namespace or ``sys.modules``
    access, so it is immune to the OOT runner's out-of-``sys.modules``
    pre-import.
    """

    # How each axis renders into the test-id suffix. Axes not listed fall back to
    # "<name><value>"; this keeps the curated short labels while letting new axes
    # added to ``parameter_axes`` work without editing this method.
    _AXIS_LABELS = {
        "solver_method": lambda v: str(v),
        "tiling_mode": lambda v: str(v),
        "sencores": lambda v: f"sc{v}",
        "co_optimization": lambda v: "coopt" if v else "nocoopt",
    }

    @staticmethod
    def _combo_suffix(params: dict) -> str:
        """Readable, test-id-safe suffix for one combo. Empty -> '' (bare name)."""
        if not params:
            return ""
        labels = _ParameterizedScratchpadMeta._AXIS_LABELS
        return "_".join(
            labels[name](value) if name in labels else f"{name}{value}"
            for name, value in params.items()
        )

    def __new__(mcs, name, bases, attrs):
        models = attrs.get("parameter_models")
        if models:
            axes = attrs.get("parameter_axes") or {}
            axis_names = list(axes)
            if axis_names:
                combos = [
                    dict(zip(axis_names, c))
                    for c in itertools.product(*(axes[a] for a in axis_names))
                ]
            else:
                combos = [{}]
            # Optional per-combo decorator hook (e.g. mark cpsat as expectedFailure).
            decorators_for = attrs.get("case_decorators")
            if isinstance(decorators_for, staticmethod):
                decorators_for = decorators_for.__func__
            for params in combos:
                suffix = mcs._combo_suffix(params)
                for label, factory in models:
                    test_name = f"test_{label}__{suffix}" if suffix else f"test_{label}"
                    test_method = mcs._make_case(params, factory)
                    if decorators_for is not None:
                        for dec in decorators_for(params):
                            test_method = dec(test_method)
                    attrs[test_name] = test_method
        return super().__new__(mcs, name, bases, attrs)

    @staticmethod
    def _make_case(params: dict, factory: Callable):
        """Build one isolated test method bound to ``params``/``factory`` via
        arguments (not loop-variable closure), so each method keeps its own
        combo. The body is the class's ``run_case``."""

        def test(self):
            self.run_case(params, factory)

        test.__doc__ = (
            f"Parameterized case under {params}." if params else ("Parameterized case.")
        )
        return test


class ParameterizedScratchpadUsage(
    BaseTestScratchpadUsage, metaclass=_ParameterizedScratchpadMeta
):
    """Full cartesian product of the scratchpad-planning configuration knobs.

    Replaces the hand-written solver-variant classes: the metaclass injects a
    ``test_<model>__<solver>_sc<n>_<coopt>_<clones>`` method for every model in
    ``parameter_models`` and every point in ``parameter_axes``. Edit
    ``parameter_axes`` to widen or narrow the sweep.
    """

    # Models swept by the parameterized suites, as ``(label, factory)`` where
    # ``factory(self) -> (model, args, kwargs)``. ``kwargs`` are forwarded to the
    # per-case body (e.g. relaxed tolerances for fp16 matmul). SDPA is intentionally
    # omitted — it is too slow under co-optimization.
    def _softmax_case(self):
        f = functools.partial(torch.softmax, dim=0)
        x = self.rand_device((512, 1024))
        return f, (x,), {}

    def _mlp_case(self):
        mlp, args = self._simple_mlp()
        return mlp, args, {"atol": 0.1, "rtol": 0.1}

    parameter_axes = {
        "solver_method": (
            "bestfit",
            "firstfit",
            "cpsat",
            "simulated_annealing",
        ),
        "sencores": (1, 32),
        "co_optimization": (False, True),
    }

    parameter_models = (("softmax", _softmax_case), ("mlp", _mlp_case))

    @staticmethod
    def case_decorators(params):
        """bestfit/firstfit cannot co-optimize (no core-division-capable
        solver), so those combos are an invalid configuration, not a case."""
        if params["co_optimization"] and params["solver_method"] in (
            "bestfit",
            "firstfit",
        ):
            return [
                unittest.skip(
                    "co_optimizing_lx_planning needs a core-division-capable "
                    "solver (cpsat or simulated_annealing)"
                )
            ]
        return []

    def run_case(self, params: dict, factory: Callable) -> None:
        """Run ``factory``'s model for correctness under this combo, applying
        the combo's config at the test-case level (the inherited setUp only
        applies invariants)."""
        with ts_inductor_config.patch(
            layout_solver=params["solver_method"],
            sencores=params["sencores"],
            co_optimizing_lx_planning=params["co_optimization"],
            _cpsat_warn_on_cost_expr=False,
        ):
            model, args, kwargs = factory(self)
            torch.compiler.reset()
            with ts_inductor_config.patch(lx_planning=False):
                result_without_lx, hbm_without_lx = self.measure_hbm_transfers(
                    model, args
                )
            torch.compiler.reset()
            with ts_inductor_config.patch(lx_planning=True):
                result_with_lx, hbm_with_lx = self.measure_hbm_transfers(model, args)

        self.assertLess(
            hbm_with_lx,
            hbm_without_lx,
            f"Expected LX planning to reduce HBM transfers, but it did not "
            f"({hbm_with_lx} vs {hbm_without_lx} bytes)",
        )
        # LX placement only moves buffers, so on/off should match within fp16
        # rounding (the difference is a couple of ULP). Tolerances come from the
        # model's kwargs, matching how the correctness path compares elsewhere.
        atol = kwargs.get("atol", 1e-4)
        rtol = kwargs.get("rtol", 1e-5)
        self.assertTrue(
            torch.allclose(result_without_lx, result_with_lx, atol=atol, rtol=rtol),
            "Results do not match between LX planning on and off",
        )


@unittest.skipUnless(_HAS_ORTOOLS, "default cpsat layout_solver needs ortools")
class TestMLPWhitelistedOpsLXPinning(BaseTestScratchpadUsage):
    """LX-pinning coverage for the ops #2765 whitelisted: neg, div, bmm,
    expand, and a small gated-MLP combination of all of them."""

    def _run_case(self, fn, args, atol=0.1, rtol=0.1):
        cpu_result = fn(*(a.to("cpu") for a in args))
        with ts_inductor_config.patch(
            lx_planning=True, allow_all_ops_in_lx_planning=True
        ):
            torch.compiler.reset()
            result, mem_usages = self.compile_and_collect_mem_usage(fn, args)
        self.assert_uses_lx(mem_usages)
        self.assertTrue(
            torch.allclose(result.float(), cpu_result.float(), atol=atol, rtol=rtol),
            "Result differs from CPU under default lx_planning=True",
        )

    def test_neg_reaches_lx(self):
        x = self.rand_device((64, 256))

        def fn(x):
            return torch.neg(x) + x

        self._run_case(fn, (x,))

    def test_div_reaches_lx(self):
        x = self.rand_device((64, 256))
        y = self.rand_device((64, 256))

        def fn(x, y):
            return (x / 2.0) + y

        self._run_case(fn, (x, y))

    def test_bmm_reaches_lx(self):
        b, m, k, n = 2, 32, 64, 32
        x = self.rand_device((b, m, k))
        y = self.rand_device((b, k, n))

        def fn(x, y):
            mm = torch.bmm(x, y)
            return mm + mm

        self._run_case(fn, (x, y))

    def test_expand_fused_into_its_consumer_matches_cpu(self):
        """expand() is a pure view op that Inductor fuses into its consumer
        rather than materializing its own buffer, so there is no expand
        buffer whose LX residency could be asserted; this checks that the
        compiled result is correct under default lx_planning with
        allow_all_ops_in_lx_planning."""
        x = self.rand_device((64, 1))
        y = self.rand_device((64, 256))

        def fn(x, y):
            return x.expand(64, 256) + y

        cpu_result = fn(*(t.to("cpu") for t in (x, y)))
        with ts_inductor_config.patch(
            lx_planning=True, allow_all_ops_in_lx_planning=True
        ):
            torch.compiler.reset()
            result, _ = self.compile_and_collect_mem_usage(fn, (x, y))
        self.assertTrue(
            torch.allclose(result.float(), cpu_result.float(), atol=0.1, rtol=0.1),
            "Result differs from CPU under default lx_planning=True",
        )

    def test_gated_mlp_op_combination_small_shape(self):
        """All non-matmul whitelisted ops together (silu, neg via double
        negation, div) plus two matmuls, at a small shape."""
        rows, d_model, d_ff = 8, 32, 64
        x = self.rand_device((rows, d_model))
        w_gate = self.rand_device((d_model, d_ff))
        w_up = self.rand_device((d_model, d_ff))
        w_down = self.rand_device((d_ff, d_model))

        def fn(x, w_gate, w_up, w_down):
            gate = torch.nn.functional.silu(x @ w_gate)
            up = -(-(x @ w_up))  # exercises neg via double negation
            hidden = (gate * up) / 2.0
            return hidden @ w_down

        self._run_case(fn, (x, w_gate, w_up, w_down), atol=0.2, rtol=0.2)


class TestMeasureHBMUsageCoOptimizing(BaseTestScratchpadUsage):
    """Compares HBM transfers with co-optimization off vs on.

    Co-optimization should be ≤ default on every shape, and strictly better
    where adjacent ops disagree on which iteration-space dim to split. The
    canonical case is softmax(dim=0): work_distribution picks rows for the
    pointwise ops and cols for the reductions, forcing 3 of 4 shared buffers to
    HBM by default — co-optimization reconciles them and pins all 4.
    """

    @override
    def run_test(
        self,
        model: Callable[[Unpack[Ts]], torch.Tensor],
        args: tuple[Unpack[Ts]],
        strict: bool = False,
        **kwargs,
    ):
        """Compare HBM transfers with cooptimization off vs on. If
        `strict`, asserts coopt < default; otherwise coopt ≤ default."""
        # Cooptimization needs > 1 core to have anything to optimize; this class
        # applies its own config here at the test-case level.
        with ts_inductor_config.patch(sencores=4, lx_planning=True):
            with ts_inductor_config.patch(co_optimizing_lx_planning=False):
                result_default, hbm_default = self.measure_hbm_transfers(model, args)
            torch.compiler.reset()
            with ts_inductor_config.patch(co_optimizing_lx_planning=True):
                result_coopt, hbm_coopt = self.measure_hbm_transfers(model, args)

        cmp = self.assertLess if strict else self.assertLessEqual
        rel = "<" if strict else "≤"
        cmp(
            hbm_coopt,
            hbm_default,
            f"Expected cooptimization to be {rel} default HBM, got "
            f"coopt={hbm_coopt} default={hbm_default}",
        )
        self.assertTrue(
            torch.allclose(result_default, result_coopt, atol=1e-4),
            "Results do not match between cooptimization on and off",
        )

    def test_softmax_dim0_strictly_lower_hbm(self):
        """The canonical motivating case from the design doc. softmax(dim=0)
        has every adjacent op pair disagreeing on which dim to split, so
        ScratchpadAllocator only pins 1 of 4 shared buffers; co-optimization
        should flip the pointwise ops to cols and pin all 4 → strictly lower HBM."""
        f = functools.partial(torch.softmax, dim=0)
        x = self.rand_device((512, 1024))
        self.run_test(f, (x,), strict=True)

    def test_softmax_dim_neg1_no_regression(self):
        """softmax(dim=-1) is the well-behaved baseline where ScratchpadAllocator
        already pins everything pinnable. Co-optimization must match (no regression)."""
        f = functools.partial(torch.softmax, dim=-1)
        x = self.rand_device((512, 1024))
        self.run_test(f, (x,))


class TestCloneAtGraphBoundaries(
    BaseTestScratchpadUsage, metaclass=_ParameterizedScratchpadMeta
):
    """End-to-end tests for clone insertion at graph input/output boundaries.

    The allocator now inserts clone ops on-demand inside apply_plan rather than
    as a separate pre-scheduling pass.  These tests verify that:
    - graph inputs read by multiple ops get a clone that lands in LX
    - graph outputs that are also read inside the graph get a clone (for the HBM return
      value), while the original buffer is pinned to LX

    Boundary cloning (``clone_at_graph_boundaries()``) is always on, making the
    inserted clone outputs LX-eligible, so this class exercises that path
    directly.
    """

    def _input_clone_when_read_by_multiple_ops(self):
        """A graph input read by two different ops is cloned; the clone lands in LX."""
        x = self.rand_device((64, 1024))

        def fn(x):
            # x is consumed by both exp_op and add_op → two reads → eligible for input clone
            return torch.exp(x) + x

        def assertion_fn(
            result_with_lx,
            n_ops_with_lx,
            mem_usages_with_lx,
            result_no_lx,
            n_ops_no_lx,
            mem_usages_no_lx,
        ):
            self.assertGreater(
                n_ops_with_lx,
                n_ops_no_lx,
                f"Expected the input clone to add an op: {n_ops_no_lx} ops without LX, "
                f"{n_ops_with_lx} with LX",
            )
            self.assertTrue(
                any(u["location"] == "LX" for u in mem_usages_with_lx.values()),
                "Expected at least one LX-allocated buffer after input cloning",
            )
            # Clone is an exact copy; LX planning must not change the numerical result.
            self.assertTrue(
                torch.equal(result_no_lx, result_with_lx),
                "LX input clone changed the numerical result",
            )

        return fn, (x,), {"assertion_fn": assertion_fn}

    def _output_clone_when_intermediate_is_also_graph_output(self):
        """A buffer that is both a graph output and read inside the graph is pinned to LX;
        a clone of it is inserted as the actual (HBM) graph output returned to the caller."""
        x = self.rand_device((64, 1024))

        def fn(x):
            # After CSE, y = exp(x) is produced once.
            # y is a graph output AND is read by add_op → eligible for output clone.
            y = torch.exp(x)
            z = y + 1  # add_op reads y
            return y, z

        def assertion_fn(
            result_with_lx,
            n_ops_with_lx,
            mem_usages_with_lx,
            result_no_lx,
            n_ops_no_lx,
            mem_usages_no_lx,
        ):
            lx_y, lx_z = result_with_lx
            ref_y, ref_z = result_no_lx

            self.assertGreater(
                n_ops_with_lx,
                n_ops_no_lx,
                f"Expected the output clone to add an op: {n_ops_no_lx} ops without LX, "
                f"{n_ops_with_lx} with LX",
            )
            self.assertTrue(
                any(u["location"] == "LX" for u in mem_usages_with_lx.values()),
                "Expected at least one LX-allocated buffer after output cloning",
            )
            # Clone is an exact copy; LX planning must not change the numerical result.
            self.assertTrue(
                torch.equal(ref_y, lx_y), "LX output clone changed result y"
            )
            self.assertTrue(
                torch.equal(ref_z, lx_z), "LX output clone changed result z"
            )

        return fn, (x,), {"assertion_fn": assertion_fn}

    def _input_read_at_multiple_offsets_is_correct(self):
        """A graph input read by one op at two distinct offsets must not be
        LX-pinned.

        An LX-pinned buffer is addressed by a single base (SDSC start_address
        = allocation["lx"]); per-access slice offsets are not folded into it.
        Pinning ``x`` for ``x[:, 0:512] + x[:, 512:1024]`` made both reads
        resolve to the LX base, so the op computed ``x0 + x0`` instead of
        ``x0 + x1``. The allocator now skips such inputs (they stay in HBM,
        where multi-offset reads work)."""
        x = self.rand_device((64, 1024))

        def fn(x):
            # The fused add reads x at offset 0 and offset 512 -> two distinct
            # offsets on the same buffer -> ineligible for LX pinning.
            return x[:, 0:512] + x[:, 512:1024]

        def assertion_fn(
            result_with_lx,
            n_ops_with_lx,
            mem_usages_with_lx,
            result_no_lx,
            n_ops_no_lx,
            mem_usages_no_lx,
        ):
            self.assertTrue(
                torch.equal(result_no_lx, result_with_lx),
                "Multi-offset input read produced wrong values under LX planning",
            )

        return fn, (x,), {"assertion_fn": assertion_fn}

    def _input_feeding_reduction_is_cloned_and_correct(self):
        """A graph input read by a reduction is LX-cloned, with the clone's
        per-core split re-keyed correctly.

        push_allocation_with_clone projects the accepted physical view through
        the clone's own coordinates and commits that complete division. Copying
        a reduction consumer's logical split verbatim could split the wrong axis
        of the full-shape clone (wrong values / SDSC abort at multi-core). The
        numerical failure only manifests when work is split across cores; here
        (sencores=1) we assert the clone is inserted and the result is correct.
        Multi-core numerical coverage lives in
        tests/inductor/test_inductor_ops.py (max_sub_broadcast, aminmax,
        softmax)."""
        x = self.rand_device((64, 256))

        def fn(x):
            # x feeds the max reduction (and the sub) -> reduction consumer.
            return x - torch.unsqueeze(torch.max(x, dim=1).values, dim=1)

        def assertion_fn(
            result_with_lx,
            n_ops_with_lx,
            mem_usages_with_lx,
            result_no_lx,
            n_ops_no_lx,
            mem_usages_no_lx,
        ):
            self.assertGreater(
                n_ops_with_lx,
                n_ops_no_lx,
                "Expected a boundary clone for the reduction-fed input, but the op "
                f"count did not grow ({n_ops_no_lx} -> {n_ops_with_lx})",
            )
            self.assertTrue(
                any(u["location"] == "LX" for u in mem_usages_with_lx.values()),
                "Expected at least one LX-allocated buffer for the reduction input",
            )
            self.assertTrue(
                torch.equal(result_no_lx, result_with_lx),
                "Reduction-fed input changed result under LX planning",
            )

        return fn, (x,), {"assertion_fn": assertion_fn}

    def _input_read_partially_is_correct(self):
        """A graph input read only over a sub-extent (a slice) must not be
        LX-pinned.

        Strided partial reads of a multi-dim LX buffer mis-address against the
        single LX base. Pinning ``x`` for ``add(x[:, :, 0:64].clone(),
        x[:, :, 0:64])`` produced wrong values; the allocator now leaves such
        inputs in HBM, where partial reads work."""
        x = self.rand_device((3, 3, 192))

        def fn(x):
            s = x[:, :, 0:64]  # partial inner-dim slice -> sub-extent read
            return torch.add(s.clone(), s)

        def assertion_fn(
            result_with_lx,
            n_ops_with_lx,
            mem_usages_with_lx,
            result_no_lx,
            n_ops_no_lx,
            mem_usages_no_lx,
        ):
            self.assertTrue(
                torch.equal(result_no_lx, result_with_lx),
                "Partial input read produced wrong values under LX planning",
            )

        return fn, (x,), {"assertion_fn": assertion_fn}

    parameter_axes = {
        "solver_method": (
            "bestfit",
            "firstfit",
            "cpsat",
            "simulated_annealing",
        ),
        "sencores": (1, 32),
        "co_optimization": (False, True),
    }

    parameter_models = (
        ("multiple_ops_read", _input_clone_when_read_by_multiple_ops),
        (
            "output_is_intermediate",
            _output_clone_when_intermediate_is_also_graph_output,
        ),
        ("multiple_offset_input_read", _input_read_at_multiple_offsets_is_correct),
        ("input_reduction", _input_feeding_reduction_is_cloned_and_correct),
        ("partial_input_read", _input_read_partially_is_correct),
    )

    @staticmethod
    def case_decorators(params):
        """bestfit/firstfit cannot co-optimize (no core-division-capable
        solver), so those combos are an invalid configuration, not a case."""
        if params["co_optimization"] and params["solver_method"] in (
            "bestfit",
            "firstfit",
        ):
            return [
                unittest.skip(
                    "co_optimizing_lx_planning needs a core-division-capable "
                    "solver (cpsat or simulated_annealing)"
                )
            ]
        return []

    def _compile_and_inspect(
        self,
        f: Callable,
        args: tuple,
    ) -> tuple:
        """Compile f, capture op count and mem_usages after the allocator runs.

        Handles both single-tensor and tuple outputs.
        Returns (result_on_cpu, n_ops, mem_usages).
        """
        n_ops_captured: list[int] = []
        mem_usages: dict[str, dict] = {}

        def visitor(graph: GraphLowering) -> None:
            n_ops_captured.append(len(graph.operations))
            for op in graph.operations:
                buf_name = op.name
                buffer = graph.get_buffer(buf_name)
                if not isinstance(getattr(buffer, "layout", None), Layout):
                    continue
                layout = buffer.get_layout()
                device_layout = layout.device_layout
                allocation = getattr(layout, "allocation", {})
                mem_usages[buf_name] = {
                    "location": "LX" if "lx" in allocation else "HBM",
                    "size": math.prod(device_layout.device_size[:-1]) * 128,
                }

        with self.pre_scheduling_iterating_pass(visitor):
            compiled_kernel = torch.compile(f, fullgraph=True)
            raw = compiled_kernel(*args)
            if isinstance(raw, tuple):
                result = tuple(r.to("cpu") for r in raw)
            else:
                result = raw.to("cpu")

        n_ops = n_ops_captured[0] if n_ops_captured else 0
        return result, n_ops, mem_usages

    def run_case(self, params: dict, factory: Callable) -> None:
        """Run ``factory``'s model for correctness under this combo, applying
        the combo's config at the test-case level (the inherited setUp only
        applies invariants)."""
        with ts_inductor_config.patch(
            layout_solver=params["solver_method"],
            sencores=params["sencores"],
            co_optimizing_lx_planning=params["co_optimization"],
            _cpsat_warn_on_cost_expr=False,
        ):
            model, args, kwargs = factory(self)
            torch.compiler.reset()
            with ts_inductor_config.patch(lx_planning=True):
                result_with_lx, n_ops_with_lx, mem_usages_with_lx = (
                    self._compile_and_inspect(model, args)
                )
            torch.compiler.reset()
            with ts_inductor_config.patch(lx_planning=False):
                result_no_lx, n_ops_no_lx, mem_usages_no_lx = self._compile_and_inspect(
                    model, args
                )

            assertion_fn = kwargs["assertion_fn"]
            assertion_fn(
                result_with_lx,
                n_ops_with_lx,
                mem_usages_with_lx,
                result_no_lx,
                n_ops_no_lx,
                mem_usages_no_lx,
            )


@unittest.skipUnless(_HAS_ORTOOLS, "default cpsat layout_solver needs ortools")
class TestClonedOutputReinterpretViewExclusion(BaseTestScratchpadUsage):
    """Coverage for #3154: a graph output that is a ReinterpretView (e.g. a
    transpose of a computed intermediate) must be excluded from LX via
    ``residency_reason``'s "graph output is a
    ReinterpretView" reason.
    """

    def _compile_and_capture_reasons(self, fn, args):
        from torch_spyre._inductor.optimizer import buffer_reader as reader_module

        captured: dict[str, "str | None"] = {}
        orig = reader_module.residency_reason

        def wrapper(graph, name, uses, op, **kwargs):
            reason = orig(graph, name, uses, op, **kwargs)
            captured[name] = reason
            return reason

        with patch.object(reader_module, "residency_reason", wrapper):
            compiled = torch.compile(fn, fullgraph=True)
            raw = compiled(*args)
        result = (
            tuple(r.to("cpu") for r in raw) if isinstance(raw, tuple) else raw.to("cpu")
        )
        return result, captured

    def test_reinterpret_view_output_excluded_from_lx(self):
        """A transpose of a computed intermediate returned as a graph
        output lowers to a ReinterpretView; verify the allocator excludes
        it from LX and the result stays numerically correct."""
        x = self.rand_device((64, 1024))

        def fn(x):
            # Not ``x + 0``: adding zero is folded away, which would leave y a
            # view of the graph input instead of a computed intermediate.
            a = x * 2
            y = a.transpose(-1, -2)
            z = y + 1
            return y, z

        with ts_inductor_config.patch(
            lx_planning=True, allow_all_ops_in_lx_planning=True
        ):
            torch.compiler.reset()
            result, captured = self._compile_and_capture_reasons(fn, (x,))

        cpu_result = fn(x.to("cpu"))

        self.assertIn(
            "graph output is a ReinterpretView",
            set(captured.values()),
            "Expected #3154's ReinterpretView output-exclusion reason to fire "
            f"for this scenario; captured reasons: {captured}",
        )
        for dev, cpu in zip(result, cpu_result):
            self.assertTrue(
                torch.allclose(cpu.float(), dev.float(), atol=0.05, rtol=0.05),
                "ReinterpretView output-clone exclusion changed the numerical result",
            )


# TODO: Remove hard coded core division. This test exists to check for
# regressions when operating on matmuls. There is likely a better
# approach where we use a proxy to estimate the runtime perforamance
# of given allocations.
@unittest.skipUnless(
    ts_inductor_config.co_optimizing_lx_planning, "co-optimization is not enabled"
)
class TestIntermediatePartialReadNotPinned(BaseTestScratchpadUsage):
    """An *intermediate* buffer read partially (sliced) must not be LX-pinned.

    Companion to ``TestCloneAtGraphBoundaries``, which guards graph
    input/output clones. ``residency_reasons`` applies the
    same ``buffer_not_read_in_full`` guard to intermediate buffers: a buffer that is
    produced in full and then read over a sub-extent (an inner-dim slice that
    feeds a chained op) would be LX-pinned and mis-addressed by the single-base
    LX path. Without the intermediate guard this regresses to a large
    numerical mismatch (~94%).
    """

    def test_sliced_intermediate_is_correct(self):
        # Both leading dims large so the chained ops divide cleanly across
        # cores (no core-division mismatch) — the case that would otherwise
        # LX-pin the sliced intermediate. allow_all_ops_in_lx_planning makes
        # the intermediate LX-eligible; sencores=32 gives the multi-core split.
        x = self.rand_device((128, 192, 256))

        def fn(x):
            t = torch.exp(x)  # full intermediate, produced once
            s = t[:, :, 32:96]  # sub-stick partial read of the intermediate
            return s.clone() + s

        cpu_result = fn(x.to("cpu"))

        with ts_inductor_config.patch(
            lx_planning=True,
            allow_all_ops_in_lx_planning=True,
            sencores=32,
        ):
            result, mem_usages = self.compile_and_collect_mem_usage(fn, (x,))

        # The scenario must still exercise LX-pinning, else it would pass
        # trivially without covering the guard.
        self.assertTrue(
            any(u["location"] == "LX" for u in mem_usages.values()),
            "Expected at least one LX-allocated buffer in this scenario",
        )
        torch.testing.assert_close(
            result,
            cpu_result,
            atol=0.1,
            rtol=0.1,
            msg="sliced intermediate miscompiled — is the partial-read guard present?",
        )


@unittest.skipUnless(_HAS_ORTOOLS, "the joint solve needs ortools")
class TestIntermediateReadTwice(BaseTestScratchpadUsage):
    """An *intermediate* buffer one consumer reads twice is LX-pinned only under
    a division that owns it the same way through both reads.

    ``a + a.permute(1, 0, 2)`` reads ``a`` once in step and once transposed. A
    split of the consumer's dim 0 slices ``a`` along dim 0 for the first read
    and along dim 1 for the second, so no residency of ``a`` serves both. The
    match table once looked at the first read alone: the solve pinned ``a``
    under such a split, and the post-solve ownership check could only raise.
    """

    def test_twice_read_intermediate_is_correct(self):
        # Small enough that a fits LX, so the solve wants it resident.
        x = self.rand_device((64, 64, 128))
        y = self.rand_device((64, 64, 128))

        def fn(x, y):
            a = x + y
            return a + a.permute(1, 0, 2)

        cpu_result = fn(x.to("cpu"), y.to("cpu"))

        with ts_inductor_config.patch(
            lx_planning=True,
            co_optimizing_lx_planning=True,
            layout_solver="cpsat",
            sencores=32,
        ):
            result, _ = self.compile_and_collect_mem_usage(fn, (x, y))

        torch.testing.assert_close(result, cpu_result, atol=0.1, rtol=0.1)


class TestLivenessIndicesAreDistinct(BaseTestScratchpadUsage):
    """``liveness`` records one distinct op index per accessing op.

    ``scratchpad.utils.liveness`` is the production producer, built from a
    ``LoopProgram``. On this loop-free graph a slot is an op's position, so it
    must equal the positions of the ops that name each buffer, read straight off
    ``graph.operations``.

    ``rw.reads | rw.writes`` is a set of *dependencies*, not of names, so an op
    touching one buffer through two index expressions contributes two deps naming
    it; appending per dep would repeat that op's index. The repeat is invisible to
    ``start_time``/``end_time``, inflates ``read_count``, and would let a buffer
    written and read by the same op pass as an in-place parent -- so
    ``liveness`` collapses it and
    :class:`LifetimeBoundBuffer` asserts the result is strictly increasing.

    That assertion is exercised elsewhere over hand-built lists, which proves it
    fires but not that the producer satisfies it. Only a real lowering can show
    that, which is what this test does.
    """

    def test_fused_slice_input_has_one_use_per_op(self):
        seen: dict[str, list[int]] = {}
        oracle: dict[str, list[int]] = {}
        multi_dep: list[str] = []

        def visitor(graph: GraphLowering) -> None:
            seen.update(liveness(LoopProgram(graph)))
            # A slot is a position only while no op is a loop.
            assert not any(isinstance(op, LoopNode) for op in graph.operations)
            for i, op in enumerate(graph.operations):
                rw = op_read_writes(op)
                names = [dep.name for dep in rw.reads | rw.writes]
                multi_dep.extend(n for n in set(names) if names.count(n) > 1)
                for n in dict.fromkeys(names):
                    oracle.setdefault(n, []).append(i)

        def fn(x):
            # One fused add reading x at offset 0 and at offset 512: two deps on
            # the same buffer from a single op, the shape the dedup exists for.
            return x[:, 0:512] + x[:, 512:1024]

        with self.pre_scheduling_iterating_pass(visitor):
            # (64, 1024) matches the shape ``_input_read_at_multiple_offsets_is_correct``
            # already drives this same expression with, so the two-deps lowering is
            # known to hold for it.
            torch.compile(fn, fullgraph=True)(self.rand_device((64, 1024))).to("cpu")

        self.assertTrue(seen, "liveness visitor never ran")
        # The scenario must still produce the two-deps-one-buffer shape, else the
        # check below is free for every buffer and covers nothing.
        self.assertTrue(
            multi_dep, "no op read one buffer through two deps in this scenario"
        )
        for name, uses in seen.items():
            # Distinct *and* ascending in one assertion: exactly what
            # LifetimeBoundBuffer requires of ``uses``.
            self.assertEqual(uses, sorted(set(uses)), name)
        # No loops here, so each use is an accessing op's position.
        self.assertEqual({n: u for n, u in seen.items() if u}, oracle)


class TestCpSatAllocatorFallback(
    BaseTestScratchpadUsage, metaclass=_ParameterizedScratchpadMeta
):
    """CP-SAT gracefully degrades to first-fit placement when ortools is absent.

    Forces the missing-ortools condition (``cp_model = None``) and drives the
    ``layout_solver="cpsat"`` path over the model sweep, in the placement-only
    (``co_optimization=False``) routing. In every combination the compile must
    succeed and LX planning must still reduce HBM traffic (the firstfit
    fallback is correct, just not CP-SAT-optimal). The metaclass injects one
    ``test_<model>__<combo>`` method per ``(model, config-combo)``.

    Without ortools, ``cpsat`` degrades to first-fit placement, which is not
    core-division-capable; the ``co_optimization=True`` routing therefore
    raises ``ValueError`` and is covered by ``TestSelectAllocator`` instead.
    """

    # Models swept by the parameterized suites, as ``(label, factory)`` where
    # ``factory(self) -> (model, args, kwargs)``. ``kwargs`` are forwarded to the
    # per-case body (e.g. relaxed tolerances for fp16 matmul). SDPA is intentionally
    # omitted — it is too slow under co-optimization.
    def _softmax_case(self):
        f = functools.partial(torch.softmax, dim=0)
        x = self.rand_device((512, 1024))
        return f, (x,), {}

    def _mlp_case(self):
        mlp, args = self._simple_mlp()
        return mlp, args, {"atol": 0.1, "rtol": 0.1}

    parameter_axes = {
        "solver_method": ("cpsat",),
        "sencores": (32,),
        "co_optimization": (False,),
    }

    parameter_models = (("softmax", _softmax_case), ("mlp", _mlp_case))

    @contextmanager
    def _ortools_absent(self):
        """Force the missing-ortools condition: OrToolsFamily.__init__ raises
        ImportError (so the allocator falls back) exactly when cp_model is None,
        which is how a real missing install presents."""
        from torch_spyre._inductor.optimizer import ortools_family

        saved = ortools_family.cp_model
        ortools_family.cp_model = None
        try:
            yield
        finally:
            ortools_family.cp_model = saved

    def run_case(self, params: dict, factory: Callable) -> None:
        """Run ``factory``'s model for correctness under this combo, applying
        the combo's config at the test-case level (the inherited setUp only
        applies invariants)."""
        with self._ortools_absent():
            with ts_inductor_config.patch(
                layout_solver=params["solver_method"],
                sencores=params["sencores"],
                co_optimizing_lx_planning=params["co_optimization"],
                _cpsat_warn_on_cost_expr=False,
            ):
                model, args, kwargs = factory(self)
                torch.compiler.reset()
                with ts_inductor_config.patch(lx_planning=False):
                    result_without_lx, hbm_without_lx = self.measure_hbm_transfers(
                        model, args
                    )
                torch.compiler.reset()
                with ts_inductor_config.patch(lx_planning=True):
                    result_with_lx, hbm_with_lx = self.measure_hbm_transfers(
                        model, args
                    )

        self.assertLess(
            hbm_with_lx,
            hbm_without_lx,
            f"Expected LX planning to reduce HBM transfers, but it did not "
            f"({hbm_with_lx} vs {hbm_without_lx} bytes)",
        )
        # LX placement only moves buffers, so on/off should match within fp16
        # rounding (the difference is a couple of ULP). Tolerances come from the
        # model's kwargs, matching how the correctness path compares elsewhere.
        atol = kwargs.get("atol", 1e-4)
        rtol = kwargs.get("rtol", 1e-5)
        self.assertTrue(
            torch.allclose(result_without_lx, result_with_lx, atol=atol, rtol=rtol),
            "Results do not match between LX planning on and off",
        )


@unittest.skipUnless(
    _HAS_ORTOOLS, "forcing a CP-SAT timeout requires the real ortools solver"
)
class TestCpSatTimeoutFallback(BaseTestScratchpadUsage):
    """CP-SAT gracefully degrades to the layout-only annealer when the solve times
    out."""

    @contextmanager
    def _zero_solver_timeout(self):
        """Force every CP-SAT solve to run with a 0-second budget so it returns
        ``UNKNOWN`` and ``OrToolsFamily`` raises ``SolveError`` -- the timeout
        condition that must drive ``scratchpad_planning``'s annealing fallback.
        """
        from torch_spyre._inductor.optimizer import ortools_family

        cp_model = ortools_family.cp_model
        original_solve = cp_model.CpSolver.Solve

        def zero_timeout_solve(solver_self, *args, **kwargs):
            solver_self.parameters.max_time_in_seconds = 0.0
            return original_solve(solver_self, *args, **kwargs)

        with patch.object(cp_model.CpSolver, "Solve", zero_timeout_solve):
            yield

    @contextmanager
    def _count_annealing_plan_layouts(self):
        """Count ``SimulatedAnnealingLayoutSolver.plan_layout`` invocations while
        still running the real method.
        """
        from torch_spyre._inductor.scratchpad.simulated_annealing import (
            SimulatedAnnealingLayoutSolver,
        )

        original_plan_layout = SimulatedAnnealingLayoutSolver.plan_layout
        calls = {"count": 0}

        def counting_plan_layout(solver_self, *args, **kwargs):
            calls["count"] += 1
            return original_plan_layout(solver_self, *args, **kwargs)

        with patch.object(
            SimulatedAnnealingLayoutSolver, "plan_layout", counting_plan_layout
        ):
            yield calls

    def _assert_timeout_falls_back_to_annealing(
        self,
        model: Callable[[Unpack[Ts]], torch.Tensor],
        args: tuple[Unpack[Ts]],
        **kwargs,
    ) -> None:
        """Compile ``model`` on the CP-SAT solver with the solve forced to time
        out, and assert the annealing fallback fires and still yields a correct,
        HBM-reducing LX plan."""
        with ts_inductor_config.patch(
            layout_solver="cpsat",
            sencores=32,
            co_optimizing_lx_planning=False,
            _cpsat_warn_on_cost_expr=False,
        ):
            torch.compiler.reset()
            with ts_inductor_config.patch(lx_planning=False):
                result_without_lx, hbm_without_lx = self.measure_hbm_transfers(
                    model, args
                )
            torch.compiler.reset()
            with (
                self._zero_solver_timeout(),
                self._count_annealing_plan_layouts() as annealing_calls,
                ts_inductor_config.patch(lx_planning=True),
            ):
                result_with_lx, hbm_with_lx = self.measure_hbm_transfers(model, args)

        self.assertGreater(
            annealing_calls["count"],
            0,
            "Expected the CP-SAT timeout to trigger the annealing fallback, "
            "but SimulatedAnnealingLayoutSolver.plan_layout was never called",
        )
        self.assertLess(
            hbm_with_lx,
            hbm_without_lx,
            f"Expected the annealing fallback to still reduce HBM transfers, "
            f"but it did not ({hbm_with_lx} vs {hbm_without_lx} bytes)",
        )
        # LX placement only moves buffers, so on/off should match within fp16
        # rounding (the difference is a couple of ULP).
        atol = kwargs.get("atol", 1e-4)
        rtol = kwargs.get("rtol", 1e-5)
        self.assertTrue(
            torch.allclose(result_without_lx, result_with_lx, atol=atol, rtol=rtol),
            "Results do not match between LX planning on and off",
        )

    def test_softmax_timeout_falls_back_to_annealing(self):
        """A reduction chain (softmax(dim=0)) falls back cleanly on timeout."""
        f = functools.partial(torch.softmax, dim=0)
        x = self.rand_device((512, 1024))
        self._assert_timeout_falls_back_to_annealing(f, (x,))


class TestSolveErrorFallback(unittest.TestCase):
    """What ``scratchpad_planning`` does when the solve ends with no plan. Pure
    dispatch, no device needed."""

    def _plan_after(self, error, *, co_optimizing, graph=None):
        """Run ``scratchpad_planning`` with an allocator whose solve raises
        ``error``; return the allocator, the graph, the mock of its
        ``plan_allocation`` and the one of the second allocator's."""
        from torch_spyre._inductor.scratchpad import allocator as allocator_module

        graph = object() if graph is None else graph
        with ts_inductor_config.patch(
            layout_solver="cpsat",
            co_optimizing_lx_planning=co_optimizing,
            enable_lx_context_switching=True,
            _cpsat_warn_on_cost_expr=False,
        ):
            failing = allocator_module.select_allocator()
            with (
                patch.object(allocator_module.Builder, "build"),
                patch.object(failing, "plan_allocation", side_effect=error) as failed,
                patch.object(
                    allocator_module.CoOptimizingAllocator
                    if co_optimizing
                    else allocator_module.ScratchpadAllocator,
                    "plan_allocation",
                    autospec=True,
                ) as second,
            ):
                allocator_module.scratchpad_planning(
                    graph, failing, lx_relayout_plans=[]
                )
        return failing, graph, failed, second

    def test_a_solve_with_no_plan_is_planned_by_the_sa_family(self):
        """The second allocator keeps the failed allocator's post-allocation
        passes: select_allocator adds LxContextSwitchingPass under the same flag
        that lets residency skip the extern-kernel liveness guard, so dropping it
        would leave LX buffers unprotected across FallbackKernel calls."""
        from torch_spyre._inductor.optimizer.sa_family import SAFamily
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.lx_context_switching import (
            LxContextSwitchingPass,
        )
        from torch_spyre._inductor.scratchpad.plan_solver import SolveError

        with self.assertLogs(allocator_module.logger, level="WARNING") as logs:
            failing, graph, failed, second = self._plan_after(
                SolveError("forced"), co_optimizing=True
            )
        post_passes = failing.post_optimization_passes
        self.assertTrue(any(isinstance(p, LxContextSwitchingPass) for p in post_passes))
        failed.assert_called_once_with(
            graph, lx_relayout_plans=[], span_overflow_menus={}
        )
        second.assert_called_once()
        second_alloc, replanned = second.call_args.args
        self.assertIs(type(second_alloc), allocator_module.CoOptimizingAllocator)
        self.assertIs(second_alloc.layout_planning, SAFamily)
        self.assertIs(second_alloc.post_optimization_passes, post_passes)
        self.assertIs(replanned, graph)
        self.assertEqual([record.levelname for record in logs.records], ["WARNING"])
        self.assertIn("planning with the simulated annealing solver", logs.output[0])

    def test_a_placement_only_solve_with_no_plan_is_planned_by_the_annealer(self):
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.plan_solver import SolveError
        from torch_spyre._inductor.scratchpad.simulated_annealing import (
            SimulatedAnnealingLayoutSolver,
        )

        failing, graph, _, second = self._plan_after(
            SolveError("forced"), co_optimizing=False
        )
        second.assert_called_once()
        second_alloc, replanned = second.call_args.args
        self.assertIs(type(second_alloc), allocator_module.ScratchpadAllocator)
        self.assertIs(second_alloc.layout_planning, SimulatedAnnealingLayoutSolver)
        self.assertIs(
            second_alloc.post_optimization_passes, failing.post_optimization_passes
        )
        self.assertIs(replanned, graph)

    def test_a_proof_of_infeasibility_fails_the_compile(self):
        """It names the reason and every op with a user work_div hint, and no
        second allocator plans the graph."""
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.scratchpad.plan_solver import InfeasiblePlan

        ops = [MagicMock(), MagicMock(), MagicMock()]
        for op, name in zip(ops, ("buf0", "buf1", "buf2")):
            op.get_name.return_value = name
        graph = SimpleNamespace(operations=ops)
        hinted = {id(ops[0]), id(ops[2])}
        with patch.object(
            allocator_module, "has_work_div_hint", lambda op: id(op) in hinted
        ):
            for co_optimizing in (True, False):
                with self.subTest(co_optimizing=co_optimizing):
                    with self.assertRaises(InfeasiblePlan) as raised:
                        self._plan_after(
                            InfeasiblePlan("no plan: lx_no_overlap"),
                            co_optimizing=co_optimizing,
                            graph=graph,
                        )
                    message = str(raised.exception)
                    self.assertIn("no plan: lx_no_overlap", message)
                    self.assertIn("buf0, buf2", message)
                    self.assertNotIn("buf1", message)

    def test_an_infeasible_plan_without_a_hint_is_called_a_compiler_bug(self):
        from torch_spyre._inductor.scratchpad.plan_solver import InfeasiblePlan

        graph = SimpleNamespace(operations=[])
        with self.assertRaises(InfeasiblePlan) as raised:
            self._plan_after(InfeasiblePlan("no plan"), co_optimizing=True, graph=graph)
        self.assertIn("compiler bug", str(raised.exception))


class TestSelectAllocator(unittest.TestCase):
    """select_allocator maps config -> (allocator, solver) so the allocators
    never inspect config themselves. Pure dispatch, no device needed."""

    def test_dispatch_by_config(self):
        from torch_spyre._inductor.scratchpad.allocator import (
            CoOptimizingAllocator,
            ScratchpadAllocator,
            select_allocator,
        )
        from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
            BestFitLayoutSolver,
            FirstFitLayoutSolver,
        )
        from torch_spyre._inductor.optimizer.ortools_family import (
            OrToolsFamily,
        )

        with ts_inductor_config.patch(
            layout_solver="bestfit", co_optimizing_lx_planning=False
        ):
            a = select_allocator()
            self.assertIs(type(a), ScratchpadAllocator)
            self.assertEqual(a.layout_planning, BestFitLayoutSolver)

        with ts_inductor_config.patch(
            layout_solver="firstfit", co_optimizing_lx_planning=False
        ):
            a = select_allocator()
            self.assertIs(type(a), ScratchpadAllocator)
            self.assertEqual(a.layout_planning, FirstFitLayoutSolver)

        # bestfit/firstfit + co-optimization have no core-division-capable
        # solver to co-optimize with, so the combination is refused. Both go
        # through the same generic dict-driven dispatch in select_allocator(),
        # so this exercises that shared path for each.
        for solver_method in ("bestfit", "firstfit"):
            with self.subTest(solver_method=solver_method):
                with ts_inductor_config.patch(
                    layout_solver=solver_method,
                    co_optimizing_lx_planning=True,
                ):
                    with self.assertRaises(ValueError):
                        select_allocator()

        # cpsat + co-optimization routes to the joint allocator when ortools
        # is present (OrToolsFamily is core-division-capable and is used
        # directly); without ortools cpsat resolves to its firstfit fallback,
        # which is not core-division-capable, so the combination is refused.
        with ts_inductor_config.patch(
            layout_solver="cpsat",
            co_optimizing_lx_planning=True,
            _cpsat_warn_on_cost_expr=False,
        ):
            if _HAS_ORTOOLS:
                a = select_allocator()
                self.assertIsInstance(a, CoOptimizingAllocator)
                self.assertIs(a.layout_planning, OrToolsFamily)
            else:
                with self.assertRaises(ValueError):
                    select_allocator()

        # cpsat without co-optimization is placement-only: a ScratchpadAllocator
        # driven by OrToolsFamily (FirstFitLayoutSolver when ortools is
        # absent) on the pre-determined core divisions.
        with ts_inductor_config.patch(
            layout_solver="cpsat", co_optimizing_lx_planning=False
        ):
            a = select_allocator()
            self.assertIs(type(a), ScratchpadAllocator)
            self.assertIs(
                a.layout_planning,
                OrToolsFamily if _HAS_ORTOOLS else FirstFitLayoutSolver,
            )

        # simulated_annealing + co-optimization routes to the joint allocator
        # driven by the SA co-optimizer. This is a *different class* from the
        # placement-only annealer below, not the same solver doing less work.
        from torch_spyre._inductor.optimizer.sa_family import (
            SAFamily,
        )
        from torch_spyre._inductor.scratchpad.simulated_annealing import (
            SimulatedAnnealingLayoutSolver,
        )

        with ts_inductor_config.patch(
            layout_solver="simulated_annealing", co_optimizing_lx_planning=True
        ):
            a = select_allocator()
            self.assertIsInstance(a, CoOptimizingAllocator)
            self.assertEqual(a.layout_planning, SAFamily)

        # Without co-optimization the same config value selects the layout-only
        # annealer, placement-only.
        with ts_inductor_config.patch(
            layout_solver="simulated_annealing", co_optimizing_lx_planning=False
        ):
            a = select_allocator()
            self.assertIs(type(a), ScratchpadAllocator)
            self.assertEqual(a.layout_planning, SimulatedAnnealingLayoutSolver)
            self.assertNotEqual(a.layout_planning, SAFamily)

        with ts_inductor_config.patch(
            layout_solver="bogus", co_optimizing_lx_planning=False
        ):
            with self.assertRaises(ValueError) as ctx:
                select_allocator()
        for option in ("cpsat", "bestfit", "firstfit", "simulated_annealing"):
            self.assertIn(option, str(ctx.exception))

    def test_coopt_guard_error_text(self):
        """The ValueError raised for a non-core-division-capable solver names the
        offending solver and every documented way out, regardless of host ortools
        availability."""
        from torch_spyre._inductor.scratchpad.allocator import select_allocator

        for solver_method in ("bestfit", "firstfit"):
            with self.subTest(solver_method=solver_method):
                with ts_inductor_config.patch(
                    layout_solver=solver_method,
                    co_optimizing_lx_planning=True,
                ):
                    with self.assertRaises(ValueError) as ctx:
                        select_allocator()
                message = str(ctx.exception)
                self.assertIn(solver_method, message)
                self.assertIn("cpsat", message)
                self.assertIn("simulated_annealing", message)
                self.assertIn("co_optimizing_lx_planning", message)

    def test_cpsat_co_optimization_guard_with_ortools_forced_absent(self):
        """Forces the missing-ortools condition explicitly (rather than branching
        on the host's actual ortools install) so this assertion runs the same way
        on every machine: ``cpsat`` degrades to a firstfit factory, which is not
        core-division-capable, so co-optimization must raise."""
        from torch_spyre._inductor.optimizer import ortools_family
        from torch_spyre._inductor.scratchpad.allocator import select_allocator

        saved = ortools_family.cp_model
        ortools_family.cp_model = None
        try:
            with ts_inductor_config.patch(
                layout_solver="cpsat",
                co_optimizing_lx_planning=True,
                _cpsat_warn_on_cost_expr=False,
            ):
                with self.assertRaises(ValueError) as ctx:
                    select_allocator()
            self.assertIn("cpsat", str(ctx.exception))
            self.assertIn("co_optimizing_lx_planning", str(ctx.exception))
        finally:
            ortools_family.cp_model = saved

    def test_cpsat_without_ortools_is_firstfit_with_its_capabilities(self):
        """Without ortools, placement-only ``cpsat`` is resolved to the firstfit
        class at selection, so the allocator asks firstfit about its
        capabilities."""
        from torch_spyre._inductor import logging_utils
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.optimizer import ortools_family
        from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
            FirstFitLayoutSolver,
        )

        logging_utils._warned_once.discard(
            (allocator_module.logger.name, "cpsat_unavailable")
        )
        saved = ortools_family.cp_model
        ortools_family.cp_model = None
        try:
            with (
                ts_inductor_config.patch(
                    layout_solver="cpsat", co_optimizing_lx_planning=False
                ),
                self.assertLogs(allocator_module.logger, level="WARNING") as logs,
            ):
                a = allocator_module.select_allocator()
        finally:
            ortools_family.cp_model = saved
        self.assertIs(a.layout_planning, FirstFitLayoutSolver)
        self.assertIn("falling back to first-fit placement", "\n".join(logs.output))


class TestSolverCapabilities(unittest.TestCase):
    """The capability class methods every concrete solver answers, and the
    definition-time checks ``MemoryPlanSolver.__init_subclass__`` makes."""

    _NAMES = (
        "chooses_core_divisions",
        "supports_paired_buffers",
        "decides_lx_relayouts",
        "generates_divisions",
        "chooses_tilings",
        "tilings_from_menu",
        "ranks_auto_tilings_by_cost",
    )

    def _answers(self, cls) -> dict[str, bool]:
        return {name: getattr(cls, name)() for name in self._NAMES}

    def test_production_solvers(self):
        from torch_spyre._inductor.scratchpad.firstfit_bestfit_solver import (
            BestFitLayoutSolver,
            FirstFitLayoutSolver,
        )
        from torch_spyre._inductor.optimizer.ortools_family import (
            OrToolsFamily,
        )
        from torch_spyre._inductor.optimizer.sa_family import (
            SAFamily,
        )
        from torch_spyre._inductor.scratchpad.simulated_annealing import (
            SimulatedAnnealingLayoutSolver,
        )

        none = dict.fromkeys(self._NAMES, False)
        joint = {**none, "chooses_core_divisions": True}
        expected = {
            FirstFitLayoutSolver: none,
            BestFitLayoutSolver: none,
            SimulatedAnnealingLayoutSolver: none,
            SAFamily: {
                **joint,
                "decides_lx_relayouts": True,
                "generates_divisions": True,
                "chooses_tilings": True,
                "ranks_auto_tilings_by_cost": True,
            },
            OrToolsFamily: {
                **joint,
                "decides_lx_relayouts": True,
                "chooses_tilings": True,
                "tilings_from_menu": True,
            },
        }
        for cls, answers in expected.items():
            with self.subTest(solver=cls.__name__):
                self.assertEqual(self._answers(cls), answers)

    def test_definition_time_checks(self):
        from torch_spyre._inductor.scratchpad.plan_solver import (
            CoreDivisionLayoutSolver,
            MemoryPlanSolver,
        )

        def placement(**answers):
            return {
                "plan_layout": lambda self, log_lx_usage=False: [],
                **{
                    name: classmethod(lambda cls, v=value: v)
                    for name, value in answers.items()
                },
            }

        all_false = dict.fromkeys(self._NAMES[1:], False)
        # An abstract intermediate class answers nothing and is not checked.
        type("StillAbstract", (MemoryPlanSolver,), {})
        type("Placement", (MemoryPlanSolver,), placement(**all_false))

        missing = placement(**all_false)
        del missing["ranks_auto_tilings_by_cost"]
        with self.assertRaisesRegex(
            TypeError, "must answer ranks_auto_tilings_by_cost"
        ):
            type("Missing", (MemoryPlanSolver,), missing)
        for implied in ("decides_lx_relayouts", "generates_divisions"):
            with (
                self.subTest(implied=implied),
                self.assertRaisesRegex(
                    TypeError, f"{implied}\\(\\) requires chooses_core_divisions"
                ),
            ):
                type(
                    "WithoutDivisions",
                    (MemoryPlanSolver,),
                    placement(**{**all_false, implied: True}),
                )

        joint = placement(**all_false)
        joint["plan_layout_and_core_divisions"] = lambda self, cost_expr=None: []
        for implied in ("tilings_from_menu", "ranks_auto_tilings_by_cost"):
            with (
                self.subTest(implied=implied),
                self.assertRaisesRegex(
                    TypeError, f"{implied}\\(\\) requires chooses_tilings"
                ),
            ):
                type(
                    "WithoutTilings",
                    (CoreDivisionLayoutSolver,),
                    {**joint, implied: classmethod(lambda cls: True)},
                )
        with self.assertRaisesRegex(TypeError, "chooses_core_divisions"):
            type(
                "JointThatDenies",
                (CoreDivisionLayoutSolver,),
                {**joint, "chooses_core_divisions": classmethod(lambda cls: False)},
            )


class TestCpsatFallbackWarning(unittest.TestCase):
    """Without ortools, ``_cpsat_solver_class`` falls back to first-fit
    placement on every call but warns only once per process, naming what failed
    to import."""

    def test_two_resolutions_without_ortools_warn_once(self):
        from torch_spyre._inductor import logging_utils
        from torch_spyre._inductor.scratchpad import allocator as allocator_module
        from torch_spyre._inductor.optimizer import ortools_family
        from torch_spyre._inductor.scratchpad.allocator import FirstFitLayoutSolver

        logging_utils._warned_once.discard(
            (allocator_module.logger.name, "cpsat_unavailable")
        )
        with (
            patch.object(ortools_family, "cp_model", None),
            patch.object(
                ortools_family,
                "_CP_MODEL_IMPORT_ERROR",
                "No module named 'pandas'",
            ),
            self.assertLogs(allocator_module.logger, level="WARNING") as logs,
        ):
            solvers = [allocator_module._cpsat_solver_class() for _ in range(2)]
        for solver in solvers:
            self.assertIs(solver, FirstFitLayoutSolver)
        self.assertEqual(len(logs.records), 1, logs.output)
        self.assertIn("No module named 'pandas'", logs.output[0])


class TestInplaceEdgeGate(unittest.TestCase):
    """Unit tests for ``inplace_edge_ok``, the sole predicate
    defining a legal in-place edge (shared by the normal producer path and the
    graph-input clone reverse-parent path, issue #3212)."""

    def _base_kwargs(self) -> dict:
        layout = ("device-layout-sentinel",)
        return dict(
            child_pointwise_inputs=["p"],
            parent_name="p",
            child_size_per_core=128,
            parent_size_per_core=128,
            child_device_layout=layout,
            parent_device_layout=layout,
            child_start=5,
            parent_end=5,
            child_core_div_mismatch=False,
        )

    def test_all_conditions_met(self):
        self.assertTrue(inplace_edge_ok(**self._base_kwargs()))

    def test_each_condition_blocks_edge(self):
        # Each entry flips exactly one of the five conditions to failing.
        for label, overrides in {
            "parent not a pointwise input": {"child_pointwise_inputs": []},
            "per-core size mismatch": {"parent_size_per_core": 127},
            "device-layout mismatch": {"parent_device_layout": ("other",)},
            "not single handoff tick": {"parent_end": 4},
            "child core-division mismatch": {"child_core_div_mismatch": True},
        }.items():
            with self.subTest(label):
                kwargs = self._base_kwargs()
                kwargs.update(overrides)
                self.assertFalse(
                    inplace_edge_ok(**kwargs),
                    f"edge should be forbidden when: {label}",
                )

    def test_division_invariant_defers_size_and_core_div(self):
        # Under division_invariant (the co-optimizing path), the per-core size match
        # and core-division check are deferred to the solver, so a mismatch there is
        # ignored -- but the division-invariant preconditions still gate.
        self.assertTrue(
            inplace_edge_ok(
                **{
                    **self._base_kwargs(),
                    "parent_size_per_core": 999,
                    "child_core_div_mismatch": True,
                    "division_invariant": True,
                }
            )
        )
        for overrides in (
            {"child_pointwise_inputs": []},
            {"parent_device_layout": ("other",)},
            {"parent_end": 4},
        ):
            with self.subTest(str(overrides)):
                self.assertFalse(
                    inplace_edge_ok(
                        **{
                            **self._base_kwargs(),
                            **overrides,
                            "division_invariant": True,
                        }
                    )
                )

    def test_counted_loop_lifetimes_block_handoff(self):
        """A buffer kept live across a counted loop cannot hand off in place.

        The parent's last use and the child's first use abut at tick 5, but a
        loop-widened parent end or child start moves one of them off that tick.
        """
        # Parent uses [2, 5], child uses [5, 7]: (start, exclusive end) pairs.
        for label, live_ranges, expected in (
            ("not widened", {"p": (2, 6), "c": (5, 8)}, True),
            ("parent live through the loop", {"p": (2, 9), "c": (5, 8)}, False),
            ("child widened to the loop start", {"p": (2, 6), "c": (0, 8)}, False),
        ):
            with self.subTest(label):
                kwargs = {
                    **self._base_kwargs(),
                    "child_start": handoff_child_start("c", live_ranges),
                    "parent_end": handoff_parent_end("p", live_ranges),
                }
                self.assertIs(inplace_edge_ok(**kwargs), expected)


class TestInPlaceMutationCoOptimizing(BaseTestScratchpadUsage):
    """Plain in-place mutations compile under the co-optimizing path
    (issue #3940).

    With ``co_optimizing_lx_planning=True`` and the joint simulated-annealing
    solver, candidate enumeration calls ``_output_stride_to_device_size`` on
    every op. An op whose buffer is mutated in place carries
    ``MutationLayoutSHOULDREMOVE``, which has no ``device_layout`` -- the
    helper must unwrap it via ``real_layout()``. Sliced mutations
    (``x[:, 32:96] = ...``) never reach the helper because the
    offset-mutation component routes them to a fixed division first, which is
    exactly what masked this; hence the plain-mutation cases here."""

    def _compile_and_compare(self, fn, args, cpu_args=None):
        if cpu_args is None:
            cpu_args = tuple(t.to("cpu") for t in args)
        cpu_result = fn(*cpu_args)
        with ts_inductor_config.patch(
            lx_planning=True,
            layout_solver="simulated_annealing",
            co_optimizing_lx_planning=True,
        ):
            device_result = torch.compile(fn, fullgraph=True)(*args).to("cpu")
        torch.testing.assert_close(device_result, cpu_result, atol=1e-2, rtol=1e-3)

    def test_inplace_add(self):
        def fn(dst, a):
            dst.add_(a)
            return dst * 2.0

        self._compile_and_compare(
            fn, (self.rand_device((64, 256)), self.rand_device((64, 256)))
        )

    def test_inplace_copy(self):
        def fn(dst, a, b):
            dst.copy_(a + b)
            return dst

        self._compile_and_compare(
            fn,
            (
                torch.zeros(64, 256, dtype=torch.float16, device="spyre"),
                self.rand_device((64, 256)),
                self.rand_device((64, 256)),
            ),
        )

    def test_inplace_index_copy(self):
        def fn(cache, idx, v):
            cache.index_copy_(2, idx, v)
            return cache

        cache = torch.zeros(1, 8, 128, 64, dtype=torch.float16, device="spyre")
        idx = torch.tensor([3], dtype=torch.int32, device="spyre")
        v = self.rand_device((1, 8, 1, 64))
        # CPU index_copy_ requires an int64 index; Spyre wants int32.
        self._compile_and_compare(
            fn,
            (cache, idx, v),
            cpu_args=(cache.to("cpu"), idx.to("cpu").long(), v.to("cpu")),
        )


class TestOffsetMutationCoOptimizing(BaseTestScratchpadUsage):
    def test_deep_reader_chain_and_copy_back(self):
        """Offset writes stay correct past the old two-reader boundary."""

        def fn(x, value, dst):
            x[:, 32:96] = value
            hop1 = x + 1
            hop2 = hop1 * 0.5
            hop3 = hop2 + 2
            dst.copy_(hop3)
            return dst + torch.amax(dst, dim=-1, keepdim=True), x

        for solver in ("simulated_annealing", "cpsat"):
            if solver == "cpsat" and not _HAS_ORTOOLS:
                continue
            with self.subTest(solver=solver):
                args = (
                    self.rand_device((128, 256)),
                    self.rand_device((128, 64)),
                    self.rand_device((128, 256)),
                )
                cpu_args = tuple(t.cpu() for t in args)
                expected = fn(*cpu_args)
                with ts_inductor_config.patch(
                    lx_planning=True,
                    co_optimizing_lx_planning=True,
                    layout_solver=solver,
                ):
                    result = torch.compile(fn, fullgraph=True)(*args)
                for actual, reference in zip(result, expected):
                    torch.testing.assert_close(
                        actual.cpu(), reference, atol=1e-2, rtol=1e-3
                    )
                for actual, reference in zip(args, cpu_args):
                    torch.testing.assert_close(
                        actual.cpu(), reference, atol=1e-2, rtol=1e-3
                    )
                torch.compiler.reset()

    @unittest.skipUnless(_HAS_ORTOOLS, "co-optimizing path needs ortools")
    def test_attention_before_padded_ffn_keeps_division_candidates(self):
        """The #4990 pad must not pin the upstream attention's divisions."""
        from torch_spyre._inductor.optimizer.division_menus import DivisionMenus
        from torch_spyre._inductor.pass_utils import _is_matmul_op
        from torch_spyre._inductor.scratchpad.utils import _writes_at_constant_offset

        def fn(q, k, v, gate_up, down):
            scores = (q @ k.transpose(-1, -2)) * 0.125
            attention = torch.softmax(scores, dim=-1) @ v
            rows = attention.reshape(4, 64)
            padded = torch.nn.functional.pad(rows, (0, 0, 0, 4))
            ffn = torch.nn.functional.silu(padded @ gate_up) @ down
            return ffn[:4] + rows

        args = tuple(
            self.rand_device(shape) * 0.125
            for shape in ((4, 1, 64), (4, 128, 64), (4, 128, 64), (64, 128), (128, 64))
        )
        expected = fn(*(t.cpu() for t in args))
        captured = []
        original = DivisionMenus.build

        def capture(menus, graph, **kwargs):
            built = original(menus, graph, **kwargs)
            offset_writes = [
                i
                for i, op in enumerate(flat_view(graph.operations))
                if _writes_at_constant_offset(op)
            ]
            if offset_writes:
                # The two batched matmuls precede the pad. A whole-component
                # pin would leave every one of these upstream ops a singleton.
                captured.append(
                    any(
                        len(built[op.name].candidates) > 1
                        for op in flat_view(graph.operations)[: min(offset_writes)]
                        if _is_matmul_op(op)
                    )
                )
            return built

        with (
            patch.object(DivisionMenus, "build", capture),
            ts_inductor_config.patch(
                lx_planning=True,
                co_optimizing_lx_planning=True,
                layout_solver="cpsat",
            ),
        ):
            result = torch.compile(fn, fullgraph=True)(*args)
        self.assertTrue(captured, "the graph must contain an offset mutation")
        self.assertTrue(all(captured), "upstream attention lost its candidate menu")
        torch.testing.assert_close(result.cpu(), expected, atol=1e-2, rtol=1e-3)


class TestBoundaryCloneInPlace(BaseTestScratchpadUsage):
    """In-place reuse of boundary-clone buffers in the placement build path (#3212).

    These are assertion-style tests (they inspect the buffers the allocator builds
    and the final LX addresses), so they live in a plain non-parameterized class
    rather than the model-sweep ``TestCloneAtGraphBoundaries``."""

    @unittest.skipUnless(_HAS_ORTOOLS, "co-optimizing path needs ortools")
    def test_division_invariant_edges_respect_per_input_pointwise(self):
        """``joint_in_place_candidates`` routes through
        ``inplace_edge_ok(division_invariant=True)``, so every in-place parent it
        returns is a pointwise-eligible read of the child's op -- the per-input
        check the loop previously omitted (#3212 follow-up).

        Invariant guard: an input read at a different index than the output write
        must never be offered as an in-place parent pre-solver. The assertion locks
        the shared gate into this path; index-specific eligibility is covered by
        PointwiseInPlaceInputsTest."""
        from torch_spyre._inductor.optimizer import buffer_reader as reader_module
        from torch_spyre._inductor.optimizer.buffer_reader import (
            op_inputs_good_for_lx_inplace,
        )

        x = self.rand_device((64, 1024))

        def fn(x):
            a = x + 1.0
            b = a * 2.0
            return b + 3.0

        # The check must run inside the spy: op_inputs_good_for_lx_inplace needs
        # the virtualized (V) compile context, which is torn down once the
        # torch.compile block exits.
        violations: list[str] = []
        edge_count = [0]
        called = [False]
        orig = reader_module.joint_in_place_candidates

        def spy(graph, *args, **kwargs):
            result = orig(graph, *args, **kwargs)
            called[0] = True
            op_by_name = {op.name: op for op in flat_view(graph.operations)}
            for buf_name, parents in result.items():
                op = op_by_name.get(buf_name)
                if op is None:
                    continue
                eligible = op_inputs_good_for_lx_inplace(op)
                for parent in parents:
                    edge_count[0] += 1
                    if parent not in eligible:
                        violations.append(f"{buf_name} -> {parent}")
            return result

        with patch.object(reader_module, "joint_in_place_candidates", spy):
            with ts_inductor_config.patch(
                lx_planning=True,
                layout_solver="cpsat",
                co_optimizing_lx_planning=True,
                _cpsat_warn_on_cost_expr=False,
            ):
                torch.compile(fn, fullgraph=True)(x)

        self.assertTrue(called[0], "joint_in_place_candidates was not called")
        self.assertFalse(
            violations,
            f"in-place parents that are not pointwise-eligible reads: {violations}",
        )
        self.assertTrue(edge_count[0] > 0, "no in-place edges were produced to verify")

    def test_input_clone_reused_in_place_by_last_consumer(self):
        """The input clone's last consumer names the clone as an in-place parent
        (issue #3212), so the two may share an LX slot.

        The clone (buffer named after the graph input) is pinned to LX and dies at
        its last read; when that last reader is pointwise and writes a same-shape
        buffer that is itself read again (a realized candidate),
        ``placement_buffers`` marks the clone as that consumer's in-place parent.
        We capture the buffers the allocator builds and assert the reverse-parent
        edge is present. Values must be unchanged.

        ``x * 2 + x * 3`` gives x two direct pointwise readers; the second (``x*3``)
        is x's last read and its output feeds the final add, so that output is a
        candidate that names the input clone as parent. (A shape like
        ``torch.abs(x) + x`` would instead have x's last reader be the graph output
        itself -- single-use, never a candidate -- so no edge, correctly.)"""
        from torch_spyre._inductor.scratchpad import allocator as allocator_module

        x = self.rand_device((64, 1024))

        def fn(x):
            return x * 2.0 + x * 3.0

        captured: list[list] = []
        orig = allocator_module.placement_buffers

        def spy(*a, **k):
            bufs = orig(*a, **k)
            captured.append(list(bufs))
            return bufs

        with patch.object(allocator_module, "placement_buffers", spy):
            # This test targets the base placement allocator's
            # ``placement_buffers``; with co-optimization now the default,
            # pin the joint path off so ``select_allocator`` does not route to
            # ``CoOptimizingAllocator`` (whose builder is ``_build_cd_bound_buffers``).
            with ts_inductor_config.patch(
                lx_planning=True, co_optimizing_lx_planning=False
            ):
                compiled = torch.compile(fn, fullgraph=True)
                result = compiled(x).to("cpu")

        self.assertTrue(captured, "placement_buffers was not called")
        edge_found = False
        for bufs in captured:
            # Input clones are exactly the buffers whose first access is a read.
            input_clone_names = {b.name for b in bufs if b.first_use_is_read}
            if any(set(b.in_place_parents) & input_clone_names for b in bufs):
                edge_found = True
                break
        self.assertTrue(
            edge_found,
            "expected the input clone to be named as an in-place parent by its "
            "last consumer",
        )
        self.assertTrue(
            torch.allclose(fn(x.to("cpu")), result, atol=1e-2, rtol=1e-3),
            "input clone in-place reuse changed the numerical result",
        )

    @unittest.skipUnless(_HAS_ORTOOLS, "co-optimizing path needs ortools")
    def test_input_clone_reverse_parent_in_cooptimizing_path(self):
        """The co-optimizing (joint CP-SAT) path also lets an input clone's last
        consumer name it as an in-place parent, with the merge gate populated
        (issue #3212). Mirrors the placement-path test above on the joint builder."""
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator
        from torch_spyre._inductor.scratchpad.plan_solver import BufferType

        x = self.rand_device((64, 1024))

        def fn(x):
            return x * 2.0 + x * 3.0

        captured: list[list] = []
        orig = CoOptimizingAllocator._build_cd_bound_buffers

        def spy(self, *a, **k):
            bufs = orig(self, *a, **k)
            captured.append(list(bufs))
            return bufs

        with patch.object(CoOptimizingAllocator, "_build_cd_bound_buffers", spy):
            with ts_inductor_config.patch(
                lx_planning=True,
                layout_solver="cpsat",
                co_optimizing_lx_planning=True,
                _cpsat_warn_on_cost_expr=False,
            ):
                result = torch.compile(fn, fullgraph=True)(x).to("cpu")

        self.assertTrue(captured, "_build_cd_bound_buffers was not called")
        edge_found = False
        for bufs in captured:
            input_clones = {b.name for b in bufs if b.boundary == BufferType.Input}
            for b in bufs:
                merged = set(b.in_place_parents) & input_clones
                # The CP-SAT merge also needs the division-match gate populated.
                if merged and any(p in b.cd_parent_matches for p in merged):
                    edge_found = True
                    break
        self.assertTrue(
            edge_found,
            "expected an input clone to be an in-place parent (with a "
            "cd_parent_matches gate) in the co-optimizing path",
        )
        self.assertTrue(
            torch.allclose(fn(x.to("cpu")), result, atol=1e-2, rtol=1e-3),
            "co-opt input clone in-place reuse changed the numerical result",
        )

    @unittest.skipUnless(_HAS_ORTOOLS, "co-optimizing path needs ortools")
    def test_input_clone_owns_a_long_flat_dim_its_readers_see_chunked(self):
        """An input read twice through a chunked view is cloned into LX under
        the view its readers accept. The clone itself loops over the input's
        own shape, where one loop of 262144 points drives the split stick dim;
        that ownership is proved from partition endpoints, so the length of the
        loop is no obstacle (issue #7013)."""
        x = (torch.arange(8 * 262144) % 257).to(torch.float32).view(8, 262144)

        def fn(t):
            v = t.view(8, 256, 1024)
            return torch.topk(torch.where(v != v, float("inf"), v), 1, dim=1)

        input_clones: list[str] = []
        orig = GraphEditor.push_allocation_with_clone

        def spy(self, buffer, buffer_users, *, input, **kwargs):
            clone = orig(self, buffer, buffer_users, input=input, **kwargs)
            if input:
                input_clones.append(clone.get_name())
            return clone

        with patch.object(GraphEditor, "push_allocation_with_clone", spy):
            with ts_inductor_config.patch(
                lx_planning=True,
                layout_solver="cpsat",
                co_optimizing_lx_planning=True,
                _cpsat_warn_on_cost_expr=False,
            ):
                values, indices = torch.compile(fn, fullgraph=True)(x.to("spyre"))

        self.assertTrue(input_clones, "the input was not cloned into LX")
        # Integers below 257 are exact in every format, so compare exactly.
        expected_values, expected_indices = fn(x)
        self.assertTrue(torch.equal(values.to("cpu"), expected_values))
        self.assertTrue(torch.equal(indices.to("cpu"), expected_indices))

    def _compile_with_unownable_input_clone(self, **config):
        """Compile a graph whose input is read twice while its clone can own no
        view; return ``(names of input clones pushed, result, expected)``."""
        from torch_spyre._inductor.scratchpad import graph_editor

        x = self.rand_device((64, 1024))

        def fn(x):
            return x * 2.0 + x * 3.0

        input_clones: list[str] = []
        orig = GraphEditor.push_allocation_with_clone

        def spy(self, buffer, buffer_users, *, input, **kwargs):
            clone = orig(self, buffer, buffer_users, input=input, **kwargs)
            if input:
                input_clones.append(clone.get_name())
            return clone

        with (
            patch.object(GraphEditor, "push_allocation_with_clone", spy),
            patch.object(
                graph_editor,
                "input_clone_ownership",
                side_effect=ValueError("proof limit: for the test"),
            ) as ownership,
            ts_inductor_config.patch(
                lx_planning=True, _cpsat_warn_on_cost_expr=False, **config
            ),
        ):
            result = torch.compile(fn, fullgraph=True)(x).to("cpu")
        self.assertTrue(ownership.called, "the clone was never asked about a view")
        return input_clones, result, fn(x.to("cpu"))

    @unittest.skipUnless(_HAS_ORTOOLS, "co-optimizing path needs ortools")
    def test_input_whose_clone_owns_no_view_stays_in_hbm_in_cooptimizing_path(self):
        """A view is accepted from the input's readers, but the clone writes it
        through a loop of its own. When that loop cannot own the view, the
        solver is never offered the clone: the push would otherwise fail after
        the solve and abort the compile (issue #7013)."""
        input_clones, result, expected = self._compile_with_unownable_input_clone(
            layout_solver="cpsat", co_optimizing_lx_planning=True
        )
        self.assertEqual(input_clones, [])
        self.assertTrue(torch.allclose(expected, result, atol=1e-2, rtol=1e-3))

    def test_input_whose_clone_owns_no_view_stays_in_hbm_in_placement_path(self):
        """The fixed-division path bars the same input with a residency reason."""
        input_clones, result, expected = self._compile_with_unownable_input_clone(
            layout_solver="bestfit", co_optimizing_lx_planning=False
        )
        self.assertEqual(input_clones, [])
        self.assertTrue(torch.allclose(expected, result, atol=1e-2, rtol=1e-3))

    def test_input_clone_matches_visible_to_relayout_candidate_capping(self):
        """Clone-supplied free divisions are merged into cd_parent_matches
        BEFORE _cd_parent_relayouts runs, so its cap-and-rank sibling pinning
        can preserve the candidate group that would let a parent join a
        division an input clone already occupies for free (#3212's reverse
        parent).

        Merged only after the call, a positive
        lx_solver_relayout_groups_per_edge cap could prune exactly that group
        and silently drop a residency option (cyang49's PR #5057 review).
        Pins the ordering -- what the pinning sees at call time -- not the
        solver's eventual choice."""
        import inspect

        import torch_spyre._inductor.scratchpad.allocator as allocator_module
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator

        x = self.rand_device((64, 1024))

        def fn(x):
            return x * 2.0 + x * 3.0

        captured: list[set] = []
        orig = CoOptimizingAllocator._cd_parent_relayouts

        def spy(self, *a, **k):
            bound = inspect.signature(orig).bind(self, *a, **k)
            matches = bound.arguments.get("cd_parent_matches") or {}
            captured.append(set(matches))
            return orig(self, *a, **k)

        # True input-clone names: the inputs that actually produced clone
        # divisions are exactly the keys input_clone_matches ends up with.
        # NOT every BufferType.Input buffer -- an ordinary (uncloned) graph
        # input could appear in cd_parent_matches as a plain relayout
        # parent and satisfy the ordering assertion without any clone being
        # visible.
        clone_names: set[str] = set()
        orig_cdm = allocator_module.input_clone_divisions

        def spy_cdm(graph, input_name, *a, **k):
            divs, matches = orig_cdm(graph, input_name, *a, **k)
            if divs:
                clone_names.add(input_name)
            return divs, matches

        with (
            patch.object(CoOptimizingAllocator, "_cd_parent_relayouts", spy),
            patch.object(allocator_module, "input_clone_divisions", spy_cdm),
        ):
            with ts_inductor_config.patch(
                lx_planning=True,
                layout_solver="cpsat",
                co_optimizing_lx_planning=True,
                _cpsat_warn_on_cost_expr=False,
            ):
                result = torch.compile(fn, fullgraph=True)(x).to("cpu")

        self.assertTrue(captured, "_cd_parent_relayouts was not called")
        self.assertTrue(
            clone_names,
            "expected at least one input clone with a valid core division",
        )
        self.assertTrue(
            any(clone_names & seen for seen in captured),
            "input-clone matches were not visible in cd_parent_matches at "
            "_cd_parent_relayouts call time (merged only after the call, so "
            "the cap-and-rank sibling pinning cannot preserve the group "
            "matching the clone's free division)",
        )
        self.assertTrue(
            torch.allclose(fn(x.to("cpu")), result, atol=1e-2, rtol=1e-3),
            "clone-match ordering change altered the numerical result",
        )

    def test_output_feeding_buffer_reused_in_place(self):
        """A buffer feeding a graph output participates in in-place merge via the
        normal computed-buffer path -- issue #3212's output side needs no dedicated
        metadata (unlike the input side).

        An LX-pinned buffer that is (or is cloned into) a graph output is a normal
        op-backed ComputedBuffer, so ``placement_in_place_candidates`` already gives it in-place
        parents (as a child of its producer's input) and lets consumers name it as a
        parent. Here ``y`` is a graph output also read internally; its pointwise
        consumer ``p`` (whose result is itself read, so it is a realized candidate)
        reuses ``y``'s slot -- i.e. the output-feeding buffer is an in-place parent.
        This is a regression guard: if output in-place ever breaks, it fails here."""
        from torch_spyre._inductor.pass_utils import op_short_name
        from torch_spyre._inductor.scratchpad import allocator as allocator_module

        x = self.rand_device((64, 1024))

        def fn(x):
            y = x * 2.0  # graph output, also read internally -> pinned + cloned
            p = y + 1.0  # p reads y (pointwise) at y's last use
            q = p * 3.0  # p read by q -> p is a realized candidate
            return y, q

        output_feeders: set[str] = set()
        captured: list[list] = []
        orig = allocator_module.placement_buffers

        def spy(*a, **k):
            bufs = orig(*a, **k)
            captured.append(list(bufs))
            return bufs

        def collect_feeders(graph: GraphLowering) -> None:
            by_name = {op.name: op for op in graph.operations}
            for name in graph.get_output_names():
                output_feeders.add(name)
                op = by_name.get(name)
                # A graph output that is a clone pins the buffer it copies.
                if op is not None and op_short_name(op) == "clone":
                    output_feeders.update(d.name for d in op.get_read_writes().reads)

        with self.pre_scheduling_iterating_pass(collect_feeders):
            with patch.object(allocator_module, "placement_buffers", spy):
                # Base placement path targeted (see the input-clone test above);
                # pin the joint path off so the default co-optimization flip does
                # not route to ``CoOptimizingAllocator``.
                with ts_inductor_config.patch(
                    lx_planning=True, co_optimizing_lx_planning=False
                ):
                    compiled = torch.compile(fn, fullgraph=True)
                    ry, rq = compiled(x)
                    ry, rq = ry.to("cpu"), rq.to("cpu")

        self.assertTrue(captured, "placement_buffers was not called")
        merged = False
        for bufs in captured:
            for b in bufs:
                # An output-feeding buffer is used as an in-place *parent*: some
                # consumer names it in its in_place_parents (matches the docstring;
                # the sibling aliasing test uses the same tighter check).
                if set(b.in_place_parents) & output_feeders:
                    merged = True
                    break
        self.assertTrue(
            merged,
            "expected a graph-output-feeding buffer to be reused in place as a "
            "parent (output-clone in-place should work via the normal path)",
        )
        ref_y, ref_q = fn(x.to("cpu"))
        self.assertTrue(
            torch.allclose(ref_y, ry, atol=1e-2, rtol=1e-3), "output y changed"
        )
        self.assertTrue(
            torch.allclose(ref_q, rq, atol=1e-2, rtol=1e-3), "output q changed"
        )

    def test_returned_buffer_reused_in_place_is_still_returned_correctly(self):
        """Aliasing guard: a returned buffer read multiple times internally may have
        its LX slot reused in-place by its last consumer, yet the value handed to the
        caller must be intact (issue #3212 aliasing risk).

        ``y`` is returned *and* read three times inside the graph, so it is pinned to
        LX and copied to HBM for the return. Its last reader ``v`` is pointwise and
        its result is read again (``u``), so ``v`` is a realized candidate that the
        allocator may let reuse ``y``'s slot in place. That reuse happens at ``y``'s
        *last* tick, while the HBM copy of ``y`` is taken at its *first* -- so the
        returned ``y`` is captured before its slot is overwritten. We assert the
        reuse edge is actually offered (the hazard is exercised, not vacuous) and
        that both returned values are correct."""
        from torch_spyre._inductor.pass_utils import op_short_name
        from torch_spyre._inductor.scratchpad import allocator as allocator_module

        x = self.rand_device((64, 1024))

        def fn(x):
            y = x * 2.0  # returned AND read by z, w, v -> pinned + cloned to HBM
            z = y * 3.0
            w = y + z
            v = y + w  # y's last internal read; v is realized (read by u)
            u = v + 1.0
            return y, u

        output_feeders: set[str] = set()
        captured: list[list] = []
        orig = allocator_module.placement_buffers

        def spy(*a, **k):
            bufs = orig(*a, **k)
            captured.append(list(bufs))
            return bufs

        def collect_feeders(graph: GraphLowering) -> None:
            by_name = {op.name: op for op in graph.operations}
            for name in graph.get_output_names():
                output_feeders.add(name)
                op = by_name.get(name)
                if op is not None and op_short_name(op) == "clone":
                    output_feeders.update(d.name for d in op.get_read_writes().reads)

        with self.pre_scheduling_iterating_pass(collect_feeders):
            with patch.object(allocator_module, "placement_buffers", spy):
                # Base placement path targeted (see the input-clone test above);
                # pin the joint path off so the default co-optimization flip does
                # not route to ``CoOptimizingAllocator``.
                with ts_inductor_config.patch(
                    lx_planning=True, co_optimizing_lx_planning=False
                ):
                    compiled = torch.compile(fn, fullgraph=True)
                    ry, ru = compiled(x)
                    ry, ru = ry.to("cpu"), ru.to("cpu")

        # The hazard is real only if a returned (output-feeding) buffer is actually
        # named as an in-place parent by some consumer.
        reused = any(
            set(b.in_place_parents) & output_feeders for bufs in captured for b in bufs
        )
        self.assertTrue(
            reused,
            "expected the returned buffer's slot to be reused in place (hazard not "
            "exercised); adjust the graph so the aliasing case is actually tested",
        )
        ref_y, ref_u = fn(x.to("cpu"))
        self.assertTrue(
            torch.allclose(ref_y, ry, atol=1e-2, rtol=1e-3),
            "returned buffer y was corrupted by in-place reuse of its slot",
        )
        self.assertTrue(
            torch.allclose(ref_u, ru, atol=1e-2, rtol=1e-3), "output u changed"
        )

    @unittest.skipUnless(_HAS_ORTOOLS, "co-optimizing path needs ortools")
    def test_returned_buffer_reused_in_place_correct_in_cooptimizing_path(self):
        """Same aliasing hazard as the sibling test, exercised on the co-optimizing
        (joint CP-SAT) path: a returned buffer whose LX slot is reused in place must
        still be handed back to the caller intact (#3212)."""
        from torch_spyre._inductor.pass_utils import op_short_name
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator

        x = self.rand_device((64, 1024))

        def fn(x):
            y = x * 2.0  # returned AND read by z, w, v -> pinned + cloned to HBM
            z = y * 3.0
            w = y + z
            v = y + w  # y's last internal read; v is realized (read by u)
            u = v + 1.0
            return y, u

        output_feeders: set[str] = set()
        captured: list[list] = []
        orig = CoOptimizingAllocator._build_cd_bound_buffers

        def spy(self, *a, **k):
            bufs = orig(self, *a, **k)
            captured.append(list(bufs))
            return bufs

        def collect_feeders(graph: GraphLowering) -> None:
            by_name = {op.name: op for op in graph.operations}
            for name in graph.get_output_names():
                output_feeders.add(name)
                op = by_name.get(name)
                if op is not None and op_short_name(op) == "clone":
                    output_feeders.update(d.name for d in op.get_read_writes().reads)

        with self.pre_scheduling_iterating_pass(collect_feeders):
            with patch.object(CoOptimizingAllocator, "_build_cd_bound_buffers", spy):
                with ts_inductor_config.patch(
                    lx_planning=True,
                    layout_solver="cpsat",
                    co_optimizing_lx_planning=True,
                    _cpsat_warn_on_cost_expr=False,
                ):
                    compiled = torch.compile(fn, fullgraph=True)
                    ry, ru = compiled(x)
                    ry, ru = ry.to("cpu"), ru.to("cpu")

        reused = any(
            set(b.in_place_parents) & output_feeders for bufs in captured for b in bufs
        )
        self.assertTrue(
            reused,
            "expected the returned buffer's slot to be reused in place on the "
            "co-optimizing path (hazard not exercised)",
        )
        ref_y, ref_u = fn(x.to("cpu"))
        self.assertTrue(
            torch.allclose(ref_y, ry, atol=1e-2, rtol=1e-3),
            "returned buffer y was corrupted by in-place reuse (co-opt path)",
        )
        self.assertTrue(
            torch.allclose(ref_u, ru, atol=1e-2, rtol=1e-3), "output u changed"
        )

    def test_input_clone_inplace_shares_lx_slot(self):
        """Peak-LX: the input clone reuses a slot rather than adding one (#3212).

        End-to-end confirmation that the reverse-parent edge actually lowers peak LX:
        the physical input clone shares its LX address with the consumer that reuses
        it in place, so it does not occupy a dedicated slot. We read the final LX
        allocations after the allocator runs and assert the input clone's address is
        shared by another LX buffer (and values are correct)."""
        from torch_spyre._inductor.pass_utils import op_short_name

        x = self.rand_device((64, 1024))

        def fn(x):
            return x * 2.0 + x * 3.0

        input_names: set[str] = set()
        per_op: dict[str, dict] = {}

        def visit(graph: GraphLowering) -> None:
            input_names.update(graph.graph_input_names)
            for op in graph.operations:
                alloc = getattr(
                    graph.get_buffer(op.name).get_layout(), "allocation", {}
                )
                per_op[op.name] = {
                    "short": op_short_name(op),
                    "lx": alloc.get("lx"),
                    "reads": [d.name for d in op.get_read_writes().reads],
                }

        with self.pre_scheduling_iterating_pass(visit):
            # In-place reuse of boundary-clone buffers is offered on the base
            # placement allocator (the reverse-parent edge of #3212); firstfit
            # honors in-place parents deterministically. Pin firstfit *and*
            # co-optimization off so the slot-sharing assertion holds
            # regardless of the default layout_solver and the default
            # co-optimization flip.
            with ts_inductor_config.patch(
                lx_planning=True,
                layout_solver="firstfit",
                co_optimizing_lx_planning=False,
            ):
                result = torch.compile(fn, fullgraph=True)(x).to("cpu")

        # Group LX-resident buffers by address; a shared address == in-place reuse.
        addr_to_buffers: dict[int, list[str]] = {}
        for name, info in per_op.items():
            if info["lx"] is not None:
                addr_to_buffers.setdefault(info["lx"], []).append(name)

        # The physical input clone: a clone op reading a graph input, LX-resident.
        input_clones = [
            name
            for name, info in per_op.items()
            if info["short"] == "clone"
            and info["lx"] is not None
            and any(r in input_names for r in info["reads"])
        ]
        self.assertTrue(input_clones, "expected an LX-resident clone of a graph input")
        self.assertTrue(
            any(len(addr_to_buffers[per_op[c]["lx"]]) > 1 for c in input_clones),
            "input clone occupies a dedicated LX slot -- expected it to share a slot "
            "with the consumer that reuses it in place (no peak-LX reduction)",
        )
        self.assertTrue(
            torch.allclose(fn(x.to("cpu")), result, atol=1e-2, rtol=1e-3),
            "input clone slot sharing changed the numerical result",
        )

    def test_single_use_clone_not_named_as_in_place_parent(self):
        """The negative of test_input_clone_reused_in_place_by_last_consumer:
        in ``torch.abs(x) + x`` the input clone is bound and may reside (x is
        read by two ops, the abs and the add), but x's last reader is the graph
        output itself, which has no LX consumer and so may not reside. No buffer
        that may reside may name the clone as an in-place parent. Values must be
        unchanged.

        The barred output can still list the clone in ``in_place_parents``:
        the input-clone edge in the read of the solve checks that the clone
        may reside, not the consumer. That entry is inert, since a barred buffer
        is never placed and so never takes the clone's slot, hence the check on
        buffers whose ``residency_reason`` is None."""
        from torch_spyre._inductor.scratchpad import allocator as allocator_module

        x = self.rand_device((64, 1024))

        def fn(x):
            return torch.abs(x) + x

        captured: list[list] = []
        orig = allocator_module.placement_buffers

        def spy(*a, **k):
            bufs = orig(*a, **k)
            captured.append(list(bufs))
            return bufs

        with patch.object(allocator_module, "placement_buffers", spy):
            # As in the positive sibling: this targets the base placement
            # allocator's ``placement_buffers``, so pin the co-optimizing
            # path off; otherwise ``select_allocator`` routes to
            # ``CoOptimizingAllocator`` (builder ``_build_cd_bound_buffers``)
            # and nothing is captured.
            with ts_inductor_config.patch(
                lx_planning=True, co_optimizing_lx_planning=False
            ):
                compiled = torch.compile(fn, fullgraph=True)
                result = compiled(x).to("cpu")

        self.assertTrue(captured, "placement_buffers was not called")
        bound = [b for bufs in captured for b in bufs]
        # Input clones are exactly the buffers whose first access is a read.
        input_clones = [b for b in bound if b.first_use_is_read]
        self.assertTrue(
            input_clones,
            "the input clone was never bound, so there is no candidate whose "
            "in-place edges this test could check",
        )
        self.assertTrue(
            all(b.residency_reason is None for b in input_clones),
            "the input clone may not reside, so no in-place edge could be offered "
            "and this test would check nothing; "
            f"{[(b.name, b.residency_reason) for b in input_clones]}",
        )
        input_clone_names = {b.name for b in input_clones}
        resident_children = {
            b.name
            for b in bound
            if b.residency_reason is None
            and set(b.in_place_parents) & input_clone_names
        }
        self.assertEqual(
            resident_children,
            set(),
            "x's last reader is the graph output, which may not reside, so no "
            "buffer that may reside should name the input clone as an in-place "
            f"parent; offenders: {resident_children}",
        )
        self.assertTrue(
            torch.allclose(fn(x.to("cpu")), result, atol=1e-2, rtol=1e-3),
            "unexpected numerical change in the negative-case scenario",
        )

    @unittest.skipUnless(_HAS_ORTOOLS, "co-optimizing path needs ortools")
    def test_input_clone_inplace_shares_lx_slot_in_cooptimizing_path(self):
        """
        Tests that the co-optimizing path correctly prices input cloning
        and in-place operations after PR4596
        """
        from torch_spyre._inductor.pass_utils import op_short_name
        from torch_spyre._inductor.scratchpad import allocator as alloc_mod

        sencores = 32
        x = self.rand_device((64, 1024))
        # Per-core footprint of each buffer at the 32-way split (fp16 -> 2 bytes),
        # already 128-byte aligned; a 2-slot budget cannot hold the three
        # LX-eligible buffers unmerged, forcing exactly one in-place merge.
        per_core_bytes = 64 * 1024 * 2 // sencores
        lx_budget = 2 * per_core_bytes

        def fn(x):
            return x * 2.0 + x * 3.0

        input_names: set[str] = set()
        per_op: dict[str, dict] = {}

        def visit(graph: GraphLowering) -> None:
            input_names.update(graph.graph_input_names)
            for op in graph.operations:
                alloc = getattr(
                    graph.get_buffer(op.name).get_layout(), "allocation", {}
                )
                per_op[op.name] = {
                    "short": op_short_name(op),
                    "lx": alloc.get("lx"),
                    "reads": [d.name for d in op.get_read_writes().reads],
                }

        # The joint solve is what this test is about, but ``scratchpad_planning``
        # plans the graph again with the annealing solver when the CP-SAT solve
        # ends without a plan, so without this the whole test could pass on the
        # fallback path.
        fallbacks = {"count": 0}
        original_fallback = alloc_mod._annealing_allocator

        def counting_fallback(failed):
            fallbacks["count"] += 1
            return original_fallback(failed)

        with self.pre_scheduling_iterating_pass(visit):
            with patch.object(alloc_mod, "_lx_planning_size", lambda: lx_budget):
                with patch.object(alloc_mod, "_annealing_allocator", counting_fallback):
                    with ts_inductor_config.patch(
                        lx_planning=True,
                        layout_solver="cpsat",
                        co_optimizing_lx_planning=True,
                        sencores=sencores,
                    ):
                        result = torch.compile(fn, fullgraph=True)(x).to("cpu")

        self.assertEqual(
            fallbacks["count"],
            0,
            "CP-SAT fell back to the annealing solver, so this test did not "
            "exercise the joint co-optimizer",
        )

        # Group LX-resident buffers by address; a shared address == in-place reuse.
        addr_to_buffers: dict[int, list[str]] = {}
        for name, info in per_op.items():
            if info["lx"] is not None:
                addr_to_buffers.setdefault(info["lx"], []).append(name)

        input_clones = [
            name
            for name, info in per_op.items()
            if info["short"] == "clone"
            and info["lx"] is not None
            and any(r in input_names for r in info["reads"])
        ]
        self.assertTrue(input_clones, "expected an LX-resident clone of a graph input")
        self.assertTrue(
            any(len(addr_to_buffers[per_op[c]["lx"]]) > 1 for c in input_clones),
            "co-opt input clone occupies a dedicated LX slot -- expected the joint "
            "solver to reuse it in place under LX pressure (no peak-LX reduction)",
        )
        self.assertTrue(
            torch.allclose(fn(x.to("cpu")), result, atol=1e-2, rtol=1e-3),
            "co-opt input clone slot sharing changed the numerical result",
        )


class TestGeneratedCoreDivisions(BaseTestScratchpadUsage):
    """The generation seam on real graphs: the per-candidate machinery the SA
    co-optimizer asks instead of the enumerated menu and its pair table. The
    unit tests for these seams (``test_work_division.py``) build their own
    contexts and preps; what only a real compile can check is that the two
    answers agree on *live* ops, which is what a generated division rests on."""

    def _captured_buffers(self, fn, x):
        """The buffer list the co-optimizing allocator built, plus the result.

        The assertions run inside the spy: the split space and the residency
        edges hold live Inductor IR, which needs the virtualized compile context
        that ``torch.compile`` tears down on exit."""
        from torch_spyre._inductor.scratchpad.allocator import CoOptimizingAllocator

        checked: set[str] = set()
        orig = CoOptimizingAllocator._build_cd_bound_buffers

        def spy(inner_self, *args, **kwargs):
            buffers = orig(inner_self, *args, **kwargs)
            self._check_buffers(buffers, checked)
            return buffers

        with patch.object(CoOptimizingAllocator, "_build_cd_bound_buffers", spy):
            with ts_inductor_config.patch(
                lx_planning=True,
                layout_solver="simulated_annealing",
                co_optimizing_lx_planning=True,
                sencores=32,
                _cpsat_warn_on_cost_expr=False,
            ):
                result = torch.compile(fn, fullgraph=True)(x).to("cpu")
        return checked, result

    def _check_buffers(self, buffers, checked):
        """Every claim the engine makes about a live buffer, per buffer."""
        by_name = {b.name: b for b in buffers}
        for buf in buffers:
            space = buf.division_space
            if space is not None:
                # The menu is exactly what the space admits, which is what makes
                # a generated division one the enumeration would have carried.
                for division in buf.core_divisions:
                    self.assertTrue(
                        space.admits(space.splits(division)),
                        f"{buf.name}: menu entry {division.label} not admitted",
                    )
                menu = {division.label for division in buf.core_divisions}
                for neighbour in space.neighbours(buf.core_divisions[0]):
                    self.assertIn(neighbour.label, menu, buf.name)
                checked.add("space")
            # The pair table is a projection of the edges, so the two agree on
            # every row -- and where both ends generate, so does the inverse
            # that replaces the row.
            self.assertEqual(
                set(buf.residency_edges) - set(buf.cd_parent_matches),
                set(),
                buf.name,
            )
            for parent, edge in buf.residency_edges.items():
                pairs = buf.cd_parent_matches[parent]
                parent_divisions = by_name[parent].core_divisions
                self.assertEqual(
                    edge.match_pairs(parent_divisions, buf.core_divisions),
                    pairs,
                    f"{buf.name} <- {parent}",
                )
                checked.add("edge")
                parent_space = by_name[parent].division_space
                if parent_space is None or space is None:
                    continue
                for i, parent_division in enumerate(parent_divisions):
                    constructed = edge.consumer_division_for(parent_division, space)
                    compatible = [j for ip, j in pairs if ip == i]
                    if constructed is None:
                        self.assertFalse(
                            compatible,
                            f"{buf.name} <- {parent}: no inverse for candidate "
                            f"{i}, but the table pairs it with {compatible}",
                        )
                        continue
                    labels = [buf.core_divisions[j].label for j in compatible]
                    # Identity, not only membership: the two relations may pick
                    # different compatible entries (see ``_ViewRelation``), but
                    # a change to which one a flood propagates should be
                    # deliberate.
                    self.assertEqual(
                        constructed.label,
                        labels[0] if labels else None,
                        f"{buf.name} <- {parent}: inverse of candidate {i}",
                    )
                    checked.add("inverse")

    @unittest.skipUnless(_HAS_ORTOOLS, "co-optimizing path needs ortools")
    def test_generated_divisions_agree_with_the_enumeration_on_a_real_graph(self):
        x = self.rand_device((64, 1024))

        def fn(x):
            a = x + 1.0
            b = a * 2.0
            return torch.nn.functional.softmax(b, dim=-1)

        kinds, result = self._captured_buffers(fn, x)
        # Non-vacuity: all three claims have to have been made on something.
        self.assertIn("space", kinds, "no buffer got a split space")
        self.assertIn("edge", kinds, "no buffer got a residency edge")
        self.assertIn("inverse", kinds, "no edge exercised the view inverse")
        self.assertTrue(
            torch.allclose(
                torch.nn.functional.softmax((x.to("cpu") + 1.0) * 2.0, dim=-1),
                result,
                atol=1e-2,
                rtol=1e-3,
            ),
            "generated core divisions changed the numerical result",
        )


if __name__ == "__main__":
    unittest.main()
