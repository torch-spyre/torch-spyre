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

"""Automated coarse tiling: explicit ``for_each_tile`` loops and tile discovery."""

import contextlib
import dataclasses
import functools
import os
import random
import sys
import pytest
import regex as re
import torch
import unittest

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Optional

import sympy
from unittest.mock import MagicMock, patch

from torch._inductor import config as t_inductor_config
from torch._inductor.dependencies import MemoryDep
from torch._inductor.exc import InductorError
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer, FlexibleLayout, Pointwise, Reduction
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V

from torch_spyre._C import SpyreTensorLayout
from torch_spyre._inductor.constants import BATCH_MATMUL_OP
from torch_spyre.constants import DEVICE_NAME
from torch_spyre._inductor import config as ts_inductor_config
from torch_spyre._inductor import passes as ts_passes
from torch_spyre._inductor.errors import Unsupported
from torch_spyre._inductor.ir import FixedTiledLayout
from torch_spyre._inductor.loop_node import LoopMember
from torch_spyre._inductor.pass_utils import PerCoreView

from utils_inductor import assert_layout_equal, expects_raise, loop_member_view
from torch_spyre._inductor.loop_facts import read_advance
from torch_spyre._inductor.loop_node import all_ops
from torch_spyre._inductor.passes import CustomPreSchedulingPasses
from torch_spyre._inductor.optimizer.solver import sa_cooptimizer as sa
from torch_spyre._inductor.scratchpad.allocator import (
    CoOptimizingAllocator,
    _spec_within_read_distance,
    select_allocator,
)
from torch_spyre._inductor.optimizer.apply_plan import commit_lx_views
from torch_spyre._inductor.scratchpad.coarse_tiling import (
    splits_on_tile,
)
from torch_spyre._inductor.scratchpad.lx_relayout import LXRelayoutPlan
from torch_spyre._inductor.optimizer.solver.plan_solver import SolveError
from torch_spyre._inductor.optimizer.builder import relayout_copy_name
from torch_spyre._inductor.optimizer.steps import Relayout
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling,
    TileAxis,
    TileSpec,
)
from torch_spyre._inductor.scratchpad.utils import get_ncores_for_buffers
from torch_spyre._inductor.wsr import for_each_tile
from torch_spyre._inductor.loop_node import flat_view, top_level

sys.path.insert(0, os.path.dirname(__file__))
from sog_boxes import box, graph_of  # noqa: E402
from test_scratchpad_use import _ParameterizedScratchpadMeta  # noqa: E402

try:
    from ortools.sat.python import cp_model  # noqa: F401

    _HAS_ORTOOLS = True
except ImportError:
    _HAS_ORTOOLS = False


# Layout solvers that choose coarse tilings under ``config.auto_coarse_tiling``
# (with ``co_optimizing_lx_planning``, on by default).
_TILING_SOLVERS = frozenset({"cpsat", "simulated_annealing"})


# The trip counts of a loop nest, outermost level first.  An op at an outer
# level of a deeper nest carries a prefix of its nest's counts -- an op only
# the outer loop stamped reads (2,) where the interior ops read (2, 4).
_Counts = tuple[int, ...]


def _counts(info: LoopMember) -> _Counts:
    return tuple(int(count) for count in info.loop_count)


def _describe(tiling: dict[str, LoopMember]) -> str:
    """One line per tiled op: its loop path, trip counts and tiled dims."""
    return "\n".join(
        f"  {name}: loop_group_id={info.loop_group_id} "
        f"loop_count={_counts(info)} loop_tiled_dims={info.loop_tiled_dims}"
        for name, info in sorted(tiling.items())
    )


def _nests(tiling: dict[str, LoopMember]) -> dict[int, dict[str, LoopMember]]:
    """The tiled ops grouped into loop nests, keyed by outermost loop id.

    ``loop_group_id[0]`` names an op's outermost loop, so ops sharing it sit in
    one nest however deep each of them goes.
    """
    nests: dict[int, dict[str, LoopMember]] = {}
    for name, info in tiling.items():
        nests.setdefault(info.loop_group_id[0], {})[name] = info
    return nests


def _nest_mismatch(nest: dict[str, LoopMember], expected: _Counts) -> Optional[str]:
    """Why ``nest`` is not a loop nest with trip counts ``expected``, or None.

    The longest ``loop_group_id`` in ``nest`` is its path.  Every op must sit
    on a prefix of that path -- an op only the outer levels cover carries only
    theirs -- with the same prefix of ``expected`` as its counts.  So a loop
    that went missing shortens the path, a level added inside the nest
    lengthens it, and a loop with the wrong count fails the counts of every op
    it covers.

    Prefix holds for a nest that tiles only output dims, which is all these
    cases write.  A nest that tiles a reduction dim can give its fill op a
    subset of levels that skips one (the legacy transform's fill);
    such a nest never matches here, and no case expects one to.
    """
    path = max((info.loop_group_id for info in nest.values()), key=len)
    if len(path) != len(expected):
        return f"it is {len(path)} deep, not {len(expected)}"
    for name, info in sorted(nest.items()):
        depth = len(info.loop_group_id)
        if info.loop_group_id != path[:depth]:
            return f"{name} sits in a loop off the nest's path {path}"
        if _counts(info) != expected[:depth]:
            return f"{name} is tiled {_counts(info)}, not {expected[:depth]}"
    return None


@dataclasses.dataclass(frozen=True)
class _TilingCase:
    """One model plus the tiling contract asserted against it.

    inner:
        The part of the model the pins wrap in ``for_each_tile`` loops, untiled
        as written.  It takes the first ``len(named_dims)`` arguments.
    outer:
        The rest of the model, run on ``inner``'s result and the remaining
        arguments, outside every loop, or ``None`` when the loops cover the
        whole model.  It is what automatic tiling may add loops to: a loop the
        user wrote is never re-tiled.
    args:
        Device tensors passed to the compiled model, ``inner``'s first.
    named_dims:
        Per-argument axis labels for ``inner``'s arguments, and ``out_dims``
        the same for its result.  They are local to the test: a pin names an
        axis, and these say which axis of each operand (``None`` where it has
        none) and of the result that is.  Nothing is declared to the compiler
        -- ``for_each_tile`` states its tiling in the program itself.
    pins:
        The ``for_each_tile`` loops the *explicit* mode wraps around ``inner``,
        outermost first, and the whole of that mode's expectation: a pin is a
        ``(dim, count)`` and the nest it prescribes is those counts in that
        order, so a separate ``expected`` beside it could only restate them or
        contradict them.
    explicit_auto_pins:
        The loops for the *explicit_auto* mode, where automatic tiling is on
        as well.  What must survive is each loop exactly as written.
    sa_may_stay_untiled:
        Why the SA co-optimizer's own objective prices this model untiled, so
        its *auto* mode is an expected failure rather than a broken search;
        ``None`` where tiling pays.
    """

    inner: Callable[..., torch.Tensor]
    outer: Optional[Callable[..., torch.Tensor]]
    args: tuple[torch.Tensor, ...]
    named_dims: tuple[Sequence[str], ...]
    out_dims: Sequence[str]
    pins: tuple[tuple[str, int], ...]
    explicit_auto_pins: tuple[tuple[str, int], ...]
    atol: float
    rtol: float
    sa_may_stay_untiled: Optional[str] = None

    @property
    def explicit_nest(self) -> _Counts:
        """The loop nest ``pins`` prescribes: their counts, outermost first."""
        return tuple(count for _, count in self.pins)

    @property
    def explicit_auto_nest(self) -> _Counts:
        """The same for ``explicit_auto_pins``."""
        return tuple(count for _, count in self.explicit_auto_pins)

    def model(self, pins: tuple[tuple[str, int], ...]) -> Callable[..., torch.Tensor]:
        """The whole model, with ``pins`` wrapped around ``inner``."""
        n_inner = len(self.named_dims)

        def run(*args: torch.Tensor) -> torch.Tensor:
            result = _apply_pins(self, pins, *args[:n_inner])
            if self.outer is None:
                return result
            return self.outer(result, *args[n_inner:])

        return run


def _apply_pins(
    case: _TilingCase, pins: tuple[tuple[str, int], ...], *args: torch.Tensor
) -> torch.Tensor:
    """Run ``case.inner`` inside one ``for_each_tile`` per pin, outermost first.

    Each pin slices every operand that has its axis into ``count`` tiles along
    it, passes the rest whole, and lays the result tiles back along the same
    axis of the output.  Tiles are rank-preserving, so an inner loop finds its
    axis at the same position in the tiles the outer one handed it, and the
    nesting order is the loop-nest order.
    """
    if not pins:
        return case.inner(*args)
    (dim, count), rest = pins[0], pins[1:]
    axes = tuple(
        list(names).index(dim) if dim in names else None for names in case.named_dims
    )
    extent = next(arg.shape[axis] for arg, axis in zip(args, axes) if axis is not None)

    def body(_, tiles):
        return None, _apply_pins(case, rest, *tiles)

    _, out = for_each_tile(
        body,
        args,
        dims=axes,
        tile_size=extent // count,
        out_dim=list(case.out_dims).index(dim),
    )
    return out


class CollectTilingPasses(CustomPreSchedulingPasses):
    """Pre-scheduling pipeline that records the applied tiling once it is done.

    ``torch_spyre._inductor.patches.enable_spyre_context`` installs
    ``CustomPreSchedulingPasses`` itself, so observing its result means
    substituting this subclass for it.  ``coarse_tile`` stamps ``loop_member``
    well before the scheduler is built, so reading it here sees the final plan.

    ``tiling`` maps every coarse-tiled op to its ``LoopMember``: the loops
    codegen will emit, whichever pass stamped them. ``core_splits`` maps each
    of them to its committed core division over its output: the split factor
    of each dim, keyed by that dim's stride in the output index.
    ``lx_resident`` names those of them whose buffer was placed in LX.
    ``read_names`` maps each of them to the buffers it reads, in the order of
    its ``read_advances`` entries.
    """

    tiling: dict[str, LoopMember] = {}
    read_advances: dict[str, list[tuple]] = {}
    read_names: dict[str, list[str]] = {}
    core_splits: dict[str, dict[int, int]] = {}
    lx_resident: set[str] = set()

    def __call__(self, graph: GraphLowering) -> None:
        super().__call__(graph)
        # Leaf ops: graph.operations keeps its LoopNodes after the pipeline
        # (they reach the scheduler as nodes); a LoopNode is not an op in a loop.
        tiled = [op for op in all_ops(graph.operations) if loop_member_view(op)]
        type(self).tiling = {op.get_name(): loop_member_view(op) for op in tiled}
        # Per op, the advance of each read per trip at each level, from the record or
        # the index, whichever the op carries.
        type(self).read_advances = {
            op.get_name(): [
                tuple(read_advance(op, dep))
                for dep in op.get_read_writes().reads
                if isinstance(dep, MemoryDep)
            ]
            for op in tiled
        }
        type(self).read_names = {
            op.get_name(): [
                dep.name
                for dep in op.get_read_writes().reads
                if isinstance(dep, MemoryDep)
            ]
            for op in tiled
        }
        type(self).core_splits = {
            op.get_name(): dict(op.op_it_space_splits[0])
            for op in tiled
            if getattr(op, "op_it_space_splits", None) is not None
        }
        type(self).lx_resident = {
            op.get_name()
            for op in tiled
            if "lx" in getattr(op.get_layout(), "allocation", {})
        }


class AutomatedCoarseTilingTests(
    unittest.TestCase, metaclass=_ParameterizedScratchpadMeta
):
    """model x tiling_mode x solver, one generated method per combination.

    The metaclass expands ``parameter_models`` against ``parameter_axes`` and
    routes each generated method through ``run_case``; ``case_decorators``
    marks the combos that cannot pass until the tile search exists.
    """

    def setUp(self):
        torch.manual_seed(0xAFFE)
        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)

    # ------------------------------------------------------------------
    # Compile and observe
    # ------------------------------------------------------------------
    def _compile_and_collect(
        self,
        case: "_TilingCase",
        pins: tuple[tuple[str, int], ...],
        *,
        layout_solver: str,
        auto_tiling: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, LoopMember]]:
        """Compile ``case`` and return (cpu_result, device_result, tiling)."""
        # Only a joint solver chooses tilings; elsewhere the flag is inert.
        if auto_tiling and layout_solver not in _TILING_SOLVERS:
            raise NotImplementedError(f"{layout_solver} does not choose tilings")

        cpu_result = case.model(())(*(arg.to("cpu") for arg in case.args))

        CollectTilingPasses.tiling = {}
        # Auto tiling needs a joint co-opt path on: the solver carries and
        # applies the tiling candidates only under co_optimizing_lx_planning,
        # and only once auto_coarse_tiling is on, which defaults off -- so the
        # gates are patched on only for the auto modes.
        tiling_cfg = (
            dict(
                co_optimizing_lx_planning=True,
                auto_coarse_tiling=True,
            )
            if auto_tiling
            else {}
        )
        # force_disable_caches belongs to torch's inductor config, not Spyre's;
        # CustomPreSchedulingPasses is a plain module attribute that
        # enable_spyre_context re-imports per compile, so it is swapped with
        # patch.object rather than a config knob.  no_grad because the Linear
        # weights require grad, and scan cannot trace an autograd graph for a
        # nested for_each_tile.
        with (
            torch.no_grad(),
            t_inductor_config.patch(force_disable_caches=True),
            ts_inductor_config.patch(
                allow_all_ops_in_lx_planning=True,
                layout_solver=layout_solver,
                # Raise, not warn, when CP-SAT cannot lower the cost objective:
                # a fallback solve still tiles as pinned, so it would pass.
                _cpsat_warn_on_cost_expr=False,
                **tiling_cfg,
            ),
            patch.object(ts_passes, "CustomPreSchedulingPasses", CollectTilingPasses),
        ):
            compiled = torch.compile(case.model(pins), fullgraph=True)
            device_result = compiled(*case.args).to("cpu")

        return cpu_result, device_result, CollectTilingPasses.tiling

    def _assert_matches_cpu(self, case: "_TilingCase", device, cpu) -> None:
        torch.testing.assert_close(
            device,
            cpu,
            atol=case.atol,
            rtol=case.rtol,
            msg=lambda m: f"coarse-tiled result diverged from CPU\n\n{m}\n",
        )

    # ------------------------------------------------------------------
    # The three contracts
    # ------------------------------------------------------------------
    def _check_loops_kept(
        self,
        case: "_TilingCase",
        pins: tuple[tuple[str, int], ...],
        expected: _Counts,
        solver: str,
        *,
        auto_tiling: bool,
    ) -> None:
        """Some loop nest is exactly the one ``pins`` wrote, and the result is right.

        What else the compiler tiles, and which pass stamped the matching nest,
        does not matter -- only that codegen gets the written loops.  A loop
        removed, or a level added inside one, leaves no nest that matches.
        """
        cpu, device, tiling = self._compile_and_collect(
            case, pins, layout_solver=solver, auto_tiling=auto_tiling
        )
        mismatches = {
            outer: _nest_mismatch(nest, expected)
            for outer, nest in _nests(tiling).items()
        }
        self.assertIn(
            None,
            mismatches.values(),
            f"no loop nest is the written {list(pins)} "
            f"(per nest: {mismatches}):\n{_describe(tiling)}",
        )
        self._assert_matches_cpu(case, device, cpu)

    def _check_loops_preserved(self, case: "_TilingCase", solver: str) -> None:
        """The written loops come out exactly as written."""
        self._check_loops_kept(
            case, case.pins, case.explicit_nest, solver, auto_tiling=False
        )

    def _check_tiling_discovered(self, case: "_TilingCase", solver: str) -> None:
        """With no loops at all, the compiler picks a tiling by itself."""
        cpu, device, tiling = self._compile_and_collect(
            case, (), layout_solver=solver, auto_tiling=True
        )
        self._assert_matches_cpu(case, device, cpu)
        # The one pytest.xfail AGENTS.md allows: it runs after the CPU check, so it
        # cannot hide a wrong answer. Update AGENTS.md if this moves or goes away.
        if not tiling and solver == "simulated_annealing" and case.sa_may_stay_untiled:
            pytest.xfail(case.sa_may_stay_untiled)
        self.assertTrue(
            tiling,
            "Auto tiling is on and no loops were written, but no op was "
            "coarse-tiled -- the tile search found nothing to do",
        )

    def _check_loops_preserved_with_auto(
        self, case: "_TilingCase", solver: str
    ) -> None:
        """With the tile search on as well, the written loops still come out."""
        self._check_loops_kept(
            case,
            case.explicit_auto_pins,
            case.explicit_auto_nest,
            solver,
            auto_tiling=True,
        )

    # ------------------------------------------------------------------
    # Models.  Each returns the model, its axis labels and the tiling contract,
    # defined once and reused across every tiling_mode and solver.
    #
    # Each is sized so its working set overflows LX even split across 32
    # cores: a cost-driven tile search is right to leave a graph that already
    # fits untiled, so a smaller model cannot tell a working search from one
    # that never tiles.
    # ------------------------------------------------------------------
    def _softmax_case(self) -> "_TilingCase":
        """softmax(dim=0) over (512, 65536), dims R (reduced) x C.

        One level: C divided 4 ways, each tile a whole-column softmax.  The
        other axis, R, is the reduced one: a map loop over it would softmax
        each row block on its own and change the result, and a reduction loop
        is a different model, so C is the whole prescribed plan.  The loop
        covers the whole model, so the explicit_auto mode leaves the compiler
        nothing outside it to tile.
        """
        return _TilingCase(
            inner=functools.partial(torch.softmax, dim=0),
            outer=None,
            args=(torch.rand((512, 65536), dtype=torch.float16, device=DEVICE_NAME),),
            named_dims=(["R", "C"],),
            out_dims=["R", "C"],
            pins=(("C", 4),),  # Reduction axis is not tiled for now
            explicit_auto_pins=(("C", 4),),
            # A good run lands at 2e-5 on outputs of order 1/512; the
            # reduction-tiled one lands at 3e-3, and this has to separate them.
            atol=5e-4,
            rtol=0.02,
        )

    def _mlp_case(self) -> "_TilingCase":
        """Two-layer MLP (Linear -> silu -> Linear), dims S x Din x Dh x Dout.

        The loops cover the whole model: S divided 2 ways outside Dout divided
        2 ways.  Both are free (output) axes -- Din is the first GEMM's
        reduction and Dh the second's -- so both GEMMs sit inside the nest,
        the second one reading the first's in-loop result.  The Dout loop
        slices only the second Linear's weight and bias; the first Linear and
        silu have no Dout axis and are invariant at that level.  The loops
        cover the whole model, so the explicit_auto mode writes the same nest
        and leaves the compiler nothing outside it to tile.
        """
        # S is large enough that the hidden activations (S x Dh) do not fit LX
        # untiled. At a size where they do, a nest only adds the copy-out at
        # its boundary and the solve rightly leaves the model untiled.
        seq_len, in_dim, hidden_dim, out_dim = 32768, 256, 1024, 256
        fc1 = torch.nn.Linear(in_dim, hidden_dim).half()
        fc2 = torch.nn.Linear(hidden_dim, out_dim).half()

        def mlp(x, w1, b1, w2, b2):
            return torch.nn.functional.linear(
                torch.nn.functional.silu(torch.nn.functional.linear(x, w1, b1)), w2, b2
            )

        args = (
            torch.randn(seq_len, in_dim, dtype=torch.float16).to(DEVICE_NAME),
            fc1.weight.to(DEVICE_NAME),
            fc1.bias.to(DEVICE_NAME),
            fc2.weight.to(DEVICE_NAME),
            fc2.bias.to(DEVICE_NAME),
        )
        return _TilingCase(
            inner=mlp,
            outer=None,
            args=args,
            named_dims=(
                ["S", "Din"],
                ["Dh", "Din"],
                ["Dh"],
                ["Dout", "Dh"],
                ["Dout"],
            ),
            out_dims=["S", "Dout"],
            pins=(("S", 2), ("Dout", 2)),
            explicit_auto_pins=(("S", 2), ("Dout", 2)),
            atol=0.02,
            rtol=0.05,
            # Tiling buf5 two ways on dim 1 gains nothing in the expression and
            # adds a 5120 ns copy-out; the SA tiled it only where its anneal
            # stopped short, and #5103's burst term moved that stop.
            sa_may_stay_untiled="the SA's objective prices this MLP untiled",
        )

    def _swiglu_case(self) -> "_TilingCase":
        """SwiGLU FFN (silu(gate) * up, then a down projection), dims S x Din x Dh.

        The loops cover the gated half: S divided 2 ways outside Dh divided 4
        ways.  Dh is a free axis the whole way through it -- the N dimension of
        both GEMMs and the layout of every activation -- and both weights
        carry the ``Dh`` label, so the inner loop slices the gate and up
        branches together.  The down projection reduces over Dh and runs
        outside every loop; the explicit_auto mode writes only the S loop.
        """
        seq_len, in_dim, hidden_dim = 16384, 256, 1024
        fc_gate = torch.nn.Linear(in_dim, hidden_dim).half()
        fc_up = torch.nn.Linear(in_dim, hidden_dim).half()
        fc_down = torch.nn.Linear(hidden_dim, in_dim, bias=False).half()

        def gated(x, w_gate, b_gate, w_up, b_up):
            gate = torch.nn.functional.linear(x, w_gate, b_gate)
            up = torch.nn.functional.linear(x, w_up, b_up)
            return torch.nn.functional.silu(gate) * up

        def down_proj(h, w_down):
            return torch.nn.functional.linear(h, w_down)

        args = (
            torch.randn(seq_len, in_dim, dtype=torch.float16).to(DEVICE_NAME),
            fc_gate.weight.to(DEVICE_NAME),
            fc_gate.bias.to(DEVICE_NAME),
            fc_up.weight.to(DEVICE_NAME),
            fc_up.bias.to(DEVICE_NAME),
            fc_down.weight.to(DEVICE_NAME),
        )
        return _TilingCase(
            inner=gated,
            outer=down_proj,
            args=args,
            named_dims=(
                ["S", "Din"],
                ["Dh", "Din"],
                ["Dh"],
                ["Dh", "Din"],
                ["Dh"],
            ),
            out_dims=["S", "Dh"],
            pins=(("S", 2), ("Dh", 4)),
            explicit_auto_pins=(("S", 2),),
            atol=0.02,
            rtol=0.05,
        )

    # ------------------------------------------------------------------
    # Matrix
    # ------------------------------------------------------------------
    _CHECKS = {
        "explicit": _check_loops_preserved,
        "auto": _check_tiling_discovered,
        "explicit_auto": _check_loops_preserved_with_auto,
    }

    parameter_axes = {
        "tiling_mode": tuple(_CHECKS),
        "solver_method": ("cpsat", "simulated_annealing"),
    }

    # SDPA is omitted: using SDPA in this test suite requires resolution of
    # https://github.com/torch-spyre/torch-spyre/issues/3198

    parameter_models = (
        ("softmax_tiling", _softmax_case),
        ("mlp_tiling", _mlp_case),
        ("swiglu_tiling", _swiglu_case),
    )

    @staticmethod
    def case_decorators(params):
        """Per-combo decorators.

        The ``auto``/``explicit_auto`` combos were ``@expected_unimplemented``
        while the solver-driven tile search was unbuilt, and briefly
        ``@expected_lx_ownership_gap`` while commit_divisions dropped the
        division the solve had chosen for each ``coarse_tile_copy_*``. Both
        markers retired themselves the moment those modes passed (each fails a
        clean run), so only the ortools skip for the cpsat solver remains.
        """
        decorators = []
        if params["solver_method"] == "cpsat":
            decorators.append(
                unittest.skipUnless(_HAS_ORTOOLS, "the cpsat solver needs ortools")
            )
        return decorators

    def run_case(self, params: dict, factory: Callable) -> None:
        """Body of one generated method: build the model, check its contract."""
        self._CHECKS[params["tiling_mode"]](
            self, factory(self), params["solver_method"]
        )

    # ------------------------------------------------------------------
    # Parallel SA restarts
    # ------------------------------------------------------------------
    def _compile_recording_sa_plans(self, case: "_TilingCase", parallel: bool):
        """Compile ``case`` with the SA's auto tiling at four restarts, in
        forked children or in sequence, and return the device result, the
        tiling, and per solve what it wrote back."""
        plans = []
        real = sa.SaCoOptimizingSolver.plan_layout_and_core_divisions

        def plan(solver, cost_expr=None):
            out = real(solver, cost_expr)
            stats = dict(solver.last_solve_stats)
            plans.append(
                SimpleNamespace(
                    view=[
                        (
                            b.name,
                            b.chosen_division,
                            str(b.core_divisions[b.chosen_division]),
                            b.address,
                            b.spill_reason,
                        )
                        for b in out
                    ],
                    workers=(stats.pop("workers"), stats.pop("failed_workers")),
                    stats={k: v for k, v in stats.items() if k != "wall_s"},
                    # Buffers whose winning division is generated and tiled.
                    generated_tiled=[
                        b.name
                        for b, config in zip(out, solver.chosen)
                        if config.menu_index is None and not config.tiling.is_untiled
                    ],
                )
            )
            return out

        with (
            patch.object(
                sa.SaCoOptimizingSolver, "plan_layout_and_core_divisions", plan
            ),
            ts_inductor_config.patch(
                sa_coopt_restarts=4, sa_coopt_parallel=parallel, num_cpus=2
            ),
        ):
            _, device, tiling = self._compile_and_collect(
                case, (), layout_solver="simulated_annealing", auto_tiling=True
            )
        return device, tiling, plans

    def test_sa_parallel_restarts_send_back_a_generated_tiled_division(self):
        """A forked restart sends its divisions back pickled, and a generated
        tiled ``CoreDivisionAndTiling`` carries Inductor index symbols; the card-free
        corpus has no generated divisions at all. Parallel and sequential
        restarts must give the same plan, tiling and kernel results."""
        case = self._mlp_case()
        seq_device, seq_tiling, seq_plans = self._compile_recording_sa_plans(
            case, parallel=False
        )
        torch.compiler.reset()
        par_device, par_tiling, par_plans = self._compile_recording_sa_plans(
            case, parallel=True
        )
        self.assertTrue(par_plans, "the SA solved nothing")
        self.assertEqual(len(par_plans), len(seq_plans))
        for seq, par in zip(seq_plans, par_plans):
            self.assertEqual(seq.workers, (1, 0))
            self.assertEqual(par.workers, (2, 0), "the restarts did not fork")
            self.assertEqual(par.view, seq.view)
            self.assertEqual(par.stats, seq.stats)
            self.assertEqual(par.generated_tiled, seq.generated_tiled)
        self.assertTrue(
            any(p.generated_tiled for p in par_plans),
            "no winning division is both generated and tiled, so none crossed the pipe",
        )
        self.assertEqual(_describe(par_tiling), _describe(seq_tiling))
        self.assertTrue(torch.equal(par_device, seq_device))


# ---------------------------------------------------------------------------
# Read-distance (span-limit) enforcement on the discovery path
# ---------------------------------------------------------------------------
# Device-free op builders, mirroring the span-overflow / enumerate-tilings
# tests: a real FixedTiledLayout ComputedBuffer over a lightweight Pointwise
# mock is all _tiling_candidates -> enumerate_tile_options -> the read-distance
# filter needs.
def _fixed_tiled_layout(shape, dtype=torch.float16):
    size = list(shape)
    stride = list(FlexibleLayout.contiguous_strides(size))
    stride_ints = [int(s) for s in stride]
    size_ints = [int(s) for s in size]
    within_stick_dim = len(size_ints) - 1
    dim_order = [i for i in range(len(size_ints)) if i != within_stick_dim]
    dim_order.append(within_stick_dim)
    device_layout = SpyreTensorLayout(size_ints, stride_ints, dtype, dim_order)
    return FixedTiledLayout("spyre:0", dtype, size, stride, device_layout)


def _pointwise_op(shape, name="buf0"):
    data = MagicMock(spec=Pointwise)
    data.ranges = list(shape)
    layout = _fixed_tiled_layout(shape)
    op = ComputedBuffer(name=name, layout=layout, data=data)
    op.operation_name = name
    syms = sympy.symbols(
        " ".join(f"d{i}" for i in range(len(shape))), integer=True, nonnegative=True
    )
    if not isinstance(syms, tuple):
        syms = (syms,)
    index = sympy.Integer(0)
    for sym, stride in zip(syms, layout.stride):
        index += sym * int(stride)
    write = MemoryDep(name, index, syms, tuple(shape))
    op.get_read_writes = MagicMock(
        return_value=SimpleNamespace(reads=set(), writes={write})
    )
    return op


def _matmul_op(out_shape=(128, 256), k=64, name="mm"):
    """A minimal matmul ``ComputedBuffer`` for ``_tiling_candidates`` unit tests.

    Mirrors ``_pointwise_op`` but gives the op a ``Reduction`` ``data`` carrying
    a matmul reduction type, so ``_is_matmul_op`` recognises it. Like the
    pointwise mock it declares no reads, keeping the read-distance filter
    permissive; the enumerator's own filters (output-axis ``is_clean``, stick-dim
    exclusion) are what these tests exercise, so the reduction ranges only need
    to exist, not to enumerate.
    """
    data = MagicMock(spec=Reduction)
    data.ranges = list(out_shape)
    data.reduction_ranges = [k]
    data.reduction_type = BATCH_MATMUL_OP
    layout = _fixed_tiled_layout(out_shape)
    op = ComputedBuffer(name=name, layout=layout, data=data)
    op.operation_name = name
    syms = sympy.symbols(
        " ".join(f"d{i}" for i in range(len(out_shape))), integer=True, nonnegative=True
    )
    if not isinstance(syms, tuple):
        syms = (syms,)
    index = sympy.Integer(0)
    for sym, stride in zip(syms, layout.stride):
        index += sym * int(stride)
    write = MemoryDep(name, index, syms, tuple(out_shape))
    op.get_read_writes = MagicMock(
        return_value=SimpleNamespace(reads=set(), writes={write})
    )
    return op


# (1, 8195, 256, 64) fp16 = 268.7 MB, just over the 256 MiB read-distance limit;
# splitting dim 1 (8195 = 5*11*149) by 5 -> 53.7 MB brings it back under.
_OVERFLOW_SHAPE = (1, 8195, 256, 64)
# dim 1 is prime with no divisor <= _MAX_AUTO_TILE_SPLIT_COUNT, so it cannot be
# tiled; even the largest legal split of dim 2 leaves the span over the limit,
# so no discovered tiling (untiled included) fits.
_UNTILEABLE_OVERFLOW_SHAPE = (1, 1048583, 256, 64)


@unittest.skipUnless(_HAS_ORTOOLS, "the cpsat solver needs ortools")
class DiscoveryReadDistanceTests(unittest.TestCase):
    """The auto-tiling discovery path never offers the solve an over-span tiling.

    Integration check for the real ``_tiling_candidates`` wiring (config gates ->
    ``enumerate_tile_options`` -> the read-distance filter): under
    ``auto_coarse_tiling`` an unpinned op whose untiled read overflows
    the span limit loses the untiled option -- it must be tiled to fit --
    while a fitting op keeps it, and an op that cannot be tiled to fit raises
    ``Unsupported``, matching the span-overflow planner's own gate. No device or
    solve is needed: ``_tiling_candidates`` is a pure function of the op and
    config.
    """

    _AUTO_CFG = dict(
        co_optimizing_lx_planning=True,
        auto_coarse_tiling=True,
        layout_solver="cpsat",
        sencores=4,
    )

    def _candidates(self, op, **overrides):
        cfg = {**self._AUTO_CFG, **overrides}
        with ts_inductor_config.patch(cfg):
            alloc = select_allocator()
            return alloc._tiling_candidates(op, cfg["sencores"])

    def test_untiled_dropped_for_overspan_unhinted_op(self):
        op = _pointwise_op(_OVERFLOW_SHAPE)
        options = self._candidates(op)

        # The untiled read overflows, so untiled is not offered -- the solve is
        # forced to tile -- but a fitting tiling remains.
        self.assertNotIn(TileSpec(), options)
        self.assertTrue(options)
        # And every option the solve is offered actually fits the limit.
        with ts_inductor_config.patch(self._AUTO_CFG):
            for spec in options:
                self.assertTrue(
                    _spec_within_read_distance(op, spec, 4),
                    f"discovery offered an over-span tiling {spec}",
                )

    def test_untiled_kept_for_fitting_unhinted_op(self):
        op = _pointwise_op((1, 2, 16, 64))
        options = self._candidates(op)

        # Nothing overflows, so untiled stays on the menu.
        self.assertIn(TileSpec(), options)

    def test_raises_when_no_discovered_tiling_fits(self):
        op = _pointwise_op(_UNTILEABLE_OVERFLOW_SHAPE)

        with self.assertRaisesRegex(Unsupported, "read-distance limit"):
            self._candidates(op)

    def test_no_filtering_without_auto_coarse_tiling(self):
        # Discovery off -> the op stays untiled and the read-distance filter never
        # runs, even when the untiled read overflows: the drop is discovery's job.
        op = _pointwise_op(_OVERFLOW_SHAPE)
        options = self._candidates(op, auto_coarse_tiling=False)

        self.assertEqual(options, [TileSpec()])

    def test_reshaping_reader_drops_the_unit_tile(self):
        # d3:64 leaves a 1-extent tile, which apply_tilings cannot retile
        # for a reader that views the output through another rank.
        op = _pointwise_op((2, 8, 5, 64, 128))
        reader = MagicMock(spec=ComputedBuffer)
        reader.data = SimpleNamespace(ranges=[2, 40, 64, 128])
        unit_tile = TileSpec((TileAxis(host_dim=3, count=64),))

        self.assertIn(unit_tile, self._candidates(op))
        with patch.object(
            CoOptimizingAllocator,
            "_readers_by_name",
            {op.get_name(): [reader]},
            create=True,
        ):
            self.assertNotIn(unit_tile, self._candidates(op))

    def test_op_inside_a_for_each_tile_region_offered_no_tiling(self):
        # A for_each_tile region also holds ops no loop level stamped. The
        # user's loop covers them all the same, so the solve may not start a
        # nest of its own there.
        op = _pointwise_op((1, 2, 16, 64))
        self.assertGreater(len(self._candidates(op)), 1)  # non-vacuity
        with patch.object(
            CoOptimizingAllocator,
            "_prescribed_ops",
            frozenset({op.get_operation_name()}),
            create=True,
        ):
            self.assertEqual(self._candidates(op), [TileSpec()])

    def test_restickify_offered_no_tiling(self):
        # No tiling of a restickify is correct once the sticks are laid out.
        op = _pointwise_op((1, 2, 16, 64))
        self.assertGreater(len(self._candidates(op)), 1)  # non-vacuity
        op.origin_node = SimpleNamespace(target=torch.ops.spyre.restickify.default)
        self.assertEqual(self._candidates(op), [TileSpec()])

    def test_matmul_offered_output_tiling(self):
        # A matmul is no longer excluded by an op-kind guard: under discovery it
        # is offered its row/M-axis (host_dim 0, non-reduction) output tilings,
        # exactly like any other op.  This locks in the removal of the former
        # `_is_matmul_op(op)` short-circuit in `_tiling_candidates`.
        op = _matmul_op(out_shape=(128, 256))
        options = self._candidates(op)

        self.assertIn(TileSpec(), options)  # untiled still offered (read fits)
        tiled = [t for t in options if not t.is_untiled]
        self.assertTrue(
            tiled,
            "matmul was offered no tiling -- the removed matmul guard has "
            f"silently returned (options were {options})",
        )
        for spec in tiled:
            self.assertEqual(
                [a.host_dim for a in spec.axes],
                [0],
                f"matmul offered a non-M-axis output tiling {spec}",
            )

    def test_matmul_never_offered_reduction_or_stick_tiling(self):
        # Removing the guard does not open the numerically-fragile forms: the
        # `is_clean` filter still drops every reduction (K) tiling, and the
        # enumerator never emits the stick (innermost / N) dim.  So no offered
        # spec tiles a reduction axis or the last host dim.
        out_shape = (128, 256)
        stick_dim = len(out_shape) - 1
        op = _matmul_op(out_shape=out_shape)
        options = self._candidates(op)

        for spec in options:
            self.assertFalse(
                any(a.is_reduction for a in spec.axes),
                f"matmul offered a reduction tiling {spec} (K-tiling is "
                "~2 orders off CPU -- see _mlp_case)",
            )
            self.assertFalse(
                any(a.host_dim == stick_dim for a in spec.axes),
                f"matmul offered a stick-dim tiling {spec}",
            )


# ---------------------------------------------------------------------------
# Loop nests follow tile ownership, not TileSpec equality
# ---------------------------------------------------------------------------
_CHOSEN_TILINGS = "torch_spyre._inductor.scratchpad.coarse_tiling.chosen_tilings"
_D0_BY_4 = TileSpec((TileAxis(host_dim=0, count=4),))
_D1_BY_4 = TileSpec((TileAxis(host_dim=1, count=4),))
_D0_BY_2 = TileSpec((TileAxis(host_dim=0, count=2),))
_D1_BY_2 = TileSpec((TileAxis(host_dim=1, count=2),))


def _reads_graph_inputs_only(op) -> bool:
    graph_inputs = set(V.graph.graph_inputs)
    return all(dep.name in graph_inputs for dep in op.get_read_writes().reads)


@contextlib.contextmanager
def _solve_errors():
    """The ``SolveError`` each joint LX solve inside the block raises.

    ``scratchpad_planning`` catches it and plans the graph again with first-fit
    placement, so the compile succeeds and the results match CPU either way:
    a case about the solve has to look here to fail.
    """
    errors: list[SolveError] = []
    plan_allocation = CoOptimizingAllocator.plan_allocation

    def recording(allocator, *args, **kwargs):
        try:
            return plan_allocation(allocator, *args, **kwargs)
        except SolveError as error:
            errors.append(error)
            raise

    with patch.object(CoOptimizingAllocator, "plan_allocation", recording):
        yield errors


def _hold_division_along_tiled_dim(cores: int):
    """Narrow each tiled op's division menu to ``cores`` along its one tiled dim.

    The hold has to be in the menu, ahead of the solve. The solve places a
    buffer in LX at the per-core footprint of the division it chooses for it,
    so a division swapped in after the solve keeps addresses spaced for
    another footprint: two buffers the solve stacked then overlap, and one it
    merged in place do not, whichever of the two equal plans CP-SAT returned.
    """
    enumerate_divisions = CoOptimizingAllocator._enumerate_core_divisions

    def held(alloc, op, max_cores, graph=None, tiling_menu=None):
        divisions, whole_space = enumerate_divisions(
            alloc, op, max_cores, graph, tiling_menu
        )
        kept = [
            division
            for division in divisions
            if len(division.tile_splits) == 1
            and division.splits == {division.tile_splits[0][0]: cores}
        ]
        return (kept, False) if kept else (divisions, whole_space)

    return patch.object(CoOptimizingAllocator, "_enumerate_core_divisions", held)


@unittest.skipUnless(_HAS_ORTOOLS, "the cpsat solver needs ortools")
class TileOwnershipGroupingTests(unittest.TestCase):
    """A consumer shares its producer's loop nest only where it reads it tile by
    tile.

    ``TileAxis.host_dim`` is positional in each op's own output, so a consumer
    that reads its producer permuted, reduced or narrowed can carry an equal
    ``TileSpec`` and still walk a different part of the producer's buffer.
    Sharing a nest there reads, on tile ``t``, what the producer has not
    written on tile ``t``. Each case compiles with automatic tiling on and is
    checked against CPU.

    ``consumer_menu`` replaces the discovered menus: the producer ``a = x + y``
    (the one op that reads only graph inputs) is offered ``d0:4`` alone, and
    every other op ``consumer_menu``. The ``_apply`` cases skip the solve's
    choice instead, so they check ``apply_tilings``'s own refusal.
    """

    def setUp(self):
        torch.manual_seed(0xAFFE)
        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)

    def _compile(self, fn, args, consumer_menu=None):
        """(cpu result, device result, tiling) for ``fn`` under auto tiling."""
        cpu = fn(*args)
        CollectTilingPasses.tiling = {}
        with contextlib.ExitStack() as stack:
            if consumer_menu is not None:

                def offered(alloc, op, max_cores):
                    if _reads_graph_inputs_only(op):
                        return [_D0_BY_4]
                    return consumer_menu

                stack.enter_context(
                    patch.object(CoOptimizingAllocator, "_tiling_candidates", offered)
                )
            stack.enter_context(torch.no_grad())
            stack.enter_context(t_inductor_config.patch(force_disable_caches=True))
            stack.enter_context(
                ts_inductor_config.patch(
                    co_optimizing_lx_planning=True,
                    auto_coarse_tiling=True,
                    layout_solver="cpsat",
                    allow_all_ops_in_lx_planning=True,
                )
            )
            stack.enter_context(
                patch.object(
                    ts_passes, "CustomPreSchedulingPasses", CollectTilingPasses
                )
            )
            compiled = torch.compile(fn, fullgraph=True)
            device = compiled(*(arg.to(DEVICE_NAME) for arg in args)).to("cpu")
        return cpu, device, CollectTilingPasses.tiling

    def _assert_close(self, device, cpu):
        torch.testing.assert_close(device, cpu, atol=0.1, rtol=0.05)

    @staticmethod
    def _model_ops(nest):
        """The nest's ops other than the copies coarse tiling adds to it."""
        return sorted(name for name in nest if not name.startswith("coarse_tile_copy_"))

    def test_permuted_consumer_of_a_solver_tiled_producer(self):
        # Unforced: the solve alone once tiled both ops d0:2/d1:2 into one
        # nest, and only the diagonal tiles came out right.
        x = torch.randn(128, 128, 2048, dtype=torch.float16)
        y = torch.randn(128, 128, 2048, dtype=torch.float16)
        cpu, device, _ = self._compile(
            lambda x, y: (x + y).permute(1, 0, 2) * 2 + 1, (x, y)
        )
        self._assert_close(device, cpu)

    def _compile_with_both_tiled_d0(self, fn, args):
        """Compile ``fn`` as though the solve had tiled every op ``d0:4``.

        Bypasses the solve's own pairing, so what is left to split an
        out-of-step group is ``apply_tilings`` itself. The solve is offered no
        tiling: it places every buffer untiled, and a tiling it chose itself
        would place each buffer at that tiling's footprint, which ``d0:4``
        then does not fit.
        """

        def chosen(graph, allocation):
            return {
                op.get_operation_name(): _D0_BY_4
                for op in flat_view(graph.operations)
                if isinstance(op, ComputedBuffer)
            }

        def offered(alloc, op, max_cores):
            return [TileSpec()]

        with (
            patch.object(CoOptimizingAllocator, "_tiling_candidates", offered),
            patch(_CHOSEN_TILINGS, chosen),
        ):
            return self._compile(fn, args)

    def _assert_group_split(self, fn):
        """The consumer does not read its producer tile by tile, so the apply
        starts a new loop group at it, and it reads the producer's full buffer
        across the boundary."""
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        cpu, device, tiling = self._compile_with_both_tiled_d0(fn, (x, y))
        self._assert_close(device, cpu)
        self.assertGreater(len(_nests(tiling)), 1, _describe(tiling))

    def test_apply_splits_a_permuted_consumer_from_the_nest(self):
        # The consumer's d0 is the producer's dim 1.
        self._assert_group_split(lambda x, y: (x + y).permute(1, 0, 2) * 2)

    def test_apply_splits_a_reducing_consumer_from_the_nest(self):
        # sum(0) drops the producer's dim 0, so the consumer's d0 is dim 1.
        self._assert_group_split(lambda x, y: (x + y).sum(dim=0))

    def test_apply_builds_each_tiled_group_into_a_loop_node(self):
        """The allocator's tiling goes through the same transform as span-overflow
        and is built into LoopNodes after the pass, one per group, each with its own
        loop variable."""
        from torch_spyre._inductor.loop_checker import find_violations
        from torch_spyre._inductor.loop_node import LoopNode, all_ops

        seen: dict = {}
        original = ts_passes._hand_off_loop_nodes

        def spy(graph):
            nodes = [
                op for op in top_level(graph.operations) if isinstance(op, LoopNode)
            ]
            seen["nodes"] = [
                (
                    n.get_name(),
                    n.induction,
                    [o.get_operation_name() for o in all_ops(n.body)],
                )
                for n in nodes
            ]
            seen["violations"] = find_violations(list(top_level(graph.operations)))
            return original(graph)

        with patch.object(ts_passes, "_hand_off_loop_nodes", spy):
            self._assert_group_split(lambda x, y: (x + y).sum(dim=0))
        self.assertEqual(len(seen["nodes"]), 2, seen["nodes"])
        inductions = [n[1] for n in seen["nodes"]]
        self.assertNotIn(None, inductions)
        self.assertEqual(len({i.name for i in inductions}), 2, inductions)
        self.assertEqual(seen["violations"], [])

    def test_apply_splits_a_narrowing_consumer_from_the_nest(self):
        # Same dim, half the rows: tile t reads 8 rows where the producer
        # wrote 16.
        self._assert_group_split(lambda x, y: (x + y)[:32] * 2)

    def test_apply_refuses_a_tiling_along_a_repeated_axis(self):
        # repeat walks dim 1 of its input twice. Tiled four ways on that axis
        # it once compiled and read the wrong elements: a tile has to advance
        # and then wrap back, which the apply cannot express. The enumerator
        # does not offer the axis; forcing it checks the apply itself.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)

        def chosen(graph, allocation):
            return {
                op.get_operation_name(): _D1_BY_4
                for op in flat_view(graph.operations)
                if isinstance(op, ComputedBuffer) and not _reads_graph_inputs_only(op)
            }

        with (
            patch(_CHOSEN_TILINGS, chosen),
            self.assertRaises(Exception) as refusal,
        ):
            self._compile(lambda x, y: (x + y).repeat(1, 2, 1) * 2, (x, y))
        self.assertIn("more than once along", str(refusal.exception))

    @expects_raise
    def test_apply_refuses_a_nested_tiling(self):
        """A two-level choice makes one group with two loop levels, and the
        lowering builds one standalone loop per group (#6088). The search is
        bounded to one level (``MAX_SEARCH_TILE_DEPTH``); forcing a nest checks the
        apply itself.

        TODO: when nested loops are supported this becomes a positive test."""
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        nested = TileSpec(
            (TileAxis(host_dim=0, count=2), TileAxis(host_dim=1, count=2))
        )

        def chosen(graph, allocation):
            return {
                op.get_operation_name(): nested
                for op in flat_view(graph.operations)
                if isinstance(op, ComputedBuffer)
            }

        with (
            patch(_CHOSEN_TILINGS, chosen),
            self.assertRaises(InductorError) as refusal,
        ):
            self._compile(lambda x, y: (x + y) * 2, (x, y))
        self.assertIn("nested loop tiling is not supported", str(refusal.exception))
        self.assertIn("#6088", str(refusal.exception))

    def test_apply_accepts_a_consumer_that_reads_in_step(self):
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        cpu, device, tiling = self._compile_with_both_tiled_d0(
            lambda x, y: (x + y) * 2, (x, y)
        )
        self._assert_close(device, cpu)
        nests = list(_nests(tiling).values())
        self.assertEqual(len(nests), 1, _describe(tiling))
        self.assertEqual(len(self._model_ops(nests[0])), 2, _describe(tiling))

    def test_apply_grows_back_a_unit_tile_beside_a_unit_dim(self):
        # d1:64 leaves the producer's tile (1, 1, 2048). Growing its copy-out's
        # full buffer back from that tile's device layout cannot tell the two
        # unit dims apart beside the unit dim 0, and would return
        # [1, 32, 1, 64] for [64, 32, 1, 64]. The apply instead gives the full
        # buffer the producer's own device layout, read before the tile is
        # divided, so the untiled consumer reads a buffer of the size it
        # expects. The enumerator does not offer this tiling, so the menu
        # offers it alone: the solve then picks a division the tile can state,
        # which forcing ``chosen_tilings`` after the solve would not.
        x = torch.randn(1, 64, 2048, dtype=torch.float16)
        y = torch.randn(1, 64, 2048, dtype=torch.float16)
        unit_tile = TileSpec((TileAxis(host_dim=1, count=64),))

        def offered(alloc, op, max_cores):
            return [unit_tile] if _reads_graph_inputs_only(op) else [TileSpec()]

        with patch.object(CoOptimizingAllocator, "_tiling_candidates", offered):
            cpu, device, tiling = self._compile(lambda x, y: (x + y) * 2, (x, y))
        self._assert_close(device, cpu)
        nests = list(_nests(tiling).values())
        self.assertEqual(len(nests), 1, _describe(tiling))
        self.assertIsNone(_nest_mismatch(nests[0], (64,)), _describe(tiling))

    def test_permuted_consumer_shares_the_nest_on_the_matching_dim(self):
        # d1:4 is the consumer tiling that walks the producer's dim 0, so the
        # two share one four-trip nest although their specs differ.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        cpu, device, tiling = self._compile(
            lambda x, y: (x + y).permute(1, 0, 2) * 2,
            (x, y),
            consumer_menu=[_D1_BY_4],
        )
        self._assert_close(device, cpu)
        nests = list(_nests(tiling).values())
        self.assertEqual(len(nests), 1, _describe(tiling))
        self.assertEqual(len(self._model_ops(nests[0])), 2, _describe(tiling))
        self.assertIsNone(_nest_mismatch(nests[0], (4,)), _describe(tiling))

    def test_a_tile_is_divided_across_cores_along_its_tiled_dim(self):
        # Every op runs one d0:4 nest, 16 rows to a tile, and is held to 4
        # cores along those 16 rows, whatever division the objective prefers:
        # each core gets a slice of the tiled dim itself.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        with _hold_division_along_tiled_dim(4):
            cpu, device, tiling = self._compile(
                lambda x, y: (x + y) * 2 + 1, (x, y), consumer_menu=[_D0_BY_4]
            )
        self._assert_close(device, cpu)
        (nest,) = _nests(tiling).values()
        model_ops = self._model_ops(nest)
        self.assertEqual(len(model_ops), 3, _describe(tiling))
        dim_0_stride = 64 * 128
        for name in model_ops:
            splits = CollectTilingPasses.core_splits[name]
            self.assertEqual(splits, {dim_0_stride: 4}, name)

    def test_a_cut_tile_resides_on_the_tiled_graph(self):
        # The producer is tiled and its readers are not, so it is a cut: its
        # copy op drains each tile into a full HBM buffer for them and is the
        # tile's only reader. The solve splits the tiled dim across cores, and
        # the copy has to read the tile sliced the same way. Held to a whole
        # tiled dim it could not, and the tile the solve had placed in LX was
        # demoted to HBM on the tiled graph.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        cpu, device, tiling = self._compile(
            lambda x, y: (x + y) * 2 + 1, (x, y), consumer_menu=[TileSpec()]
        )
        self._assert_close(device, cpu)
        (nest,) = _nests(tiling).values()
        (producer,) = self._model_ops(nest)
        self.assertIn(producer, CollectTilingPasses.lx_resident, _describe(tiling))

    def test_a_matmul_cut_tile_resides_on_the_tiled_graph(self):
        # The matmul is tiled and is the graph output, so it is a cut and its
        # copy op is the tile's only reader. The copy has no reduction axis,
        # and reads the tile from LX only where each core holds a slice of the
        # output. The solve once split the matmul's reduction axis too, for a
        # tile it had placed in LX, and the tiled graph spilled the tile.
        x = torch.rand(64, 64, 128, dtype=torch.float16)
        w = torch.rand(128, 128, dtype=torch.float16)
        cpu, device, tiling = self._compile(
            lambda x, w: x @ w, (x, w), consumer_menu=[TileSpec()]
        )
        self._assert_close(device, cpu)
        (nest,) = _nests(tiling).values()
        (producer,) = self._model_ops(nest)
        self.assertIn(producer, CollectTilingPasses.lx_resident, _describe(tiling))

    def test_a_unit_tile_keeps_the_plan_the_solve_made(self):
        # Every op is offered d0:64 alone, a tile one row long. Such a tile no
        # longer iterates dim 0, so its iteration symbols are numbered from
        # dim 1: what the solve called d1 is the tile's d0. The division the
        # solve chose is carried onto the tile under the tile's own symbols.
        # Taken under the old ones it did not fit the tile, and the whole plan
        # was given up for first-fit placement, which left every tile in HBM.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        unit_tile = TileSpec((TileAxis(host_dim=0, count=64),))

        def offered(alloc, op, max_cores):
            return [unit_tile]

        with patch.object(CoOptimizingAllocator, "_tiling_candidates", offered):
            cpu, device, tiling = self._compile(lambda x, y: (x + y) * 2 + 1, (x, y))
        self._assert_close(device, cpu)
        (nest,) = _nests(tiling).values()
        model_ops = self._model_ops(nest)
        self.assertEqual(len(model_ops), 3, _describe(tiling))
        for name in model_ops:
            self.assertIn(name, CollectTilingPasses.lx_resident, _describe(tiling))

    def test_a_consumer_in_the_next_nest_reads_every_row_of_a_unit_row_producer(
        self,
    ):
        # The producer takes one row per tile; the consumer runs a nest of its
        # own, so it is redirected to the producer's full buffer, and it is
        # re-traced against the producer's one-row tile on the way. A size-1
        # dim has no term in an index, so the consumer's row vanished from
        # its read and every row of a consumer tile read the first of its 16.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        unit_rows = TileSpec((TileAxis(host_dim=0, count=64),))

        def offered(alloc, op, max_cores):
            return [unit_rows] if _reads_graph_inputs_only(op) else [_D0_BY_4]

        with patch.object(CoOptimizingAllocator, "_tiling_candidates", offered):
            cpu, device, tiling = self._compile(lambda x, y: (x + y) * 2, (x, y))
        self._assert_close(device, cpu)
        self.assertEqual(len(_nests(tiling)), 2, _describe(tiling))
        (consumer,) = [
            name
            for name, info in tiling.items()
            if tuple(info.loop_count) == (4,)
            and not name.startswith("coarse_tile_copy_")
        ]
        # The redirected read reached codegen advancing a tile's 16 rows along
        # dim 0 (16 rows of 8192 elements): without this the body would pass on a
        # read held still.
        outer = [advance[0] for advance in CollectTilingPasses.read_advances[consumer]]
        self.assertIn(16 * 64 * 128, outer, _describe(tiling))

    def _assert_redirected_read_steps_one_row(self, tiling):
        """The repeat, which reads only the producer's buffer from outside its
        64-trip nest, advances one producer row (64 * 128 elements) per trip,
        and by nothing else."""
        consumer_nest = {
            name
            for name, info in tiling.items()
            if tuple(info.loop_count) == (64,)
            and not name.startswith("coarse_tile_copy_")
        }
        (repeat,) = [
            name
            for name in consumer_nest
            if not consumer_nest & set(CollectTilingPasses.read_names[name])
        ]
        self.assertEqual(
            CollectTilingPasses.read_advances[repeat], [(64 * 128,)], _describe(tiling)
        )

    def test_a_unit_row_consumer_in_the_next_nest_advances_its_read(self):
        # The producer takes two tiles of 64 rows; the repeat after it takes
        # one row per tile in a nest of its own, so it is redirected to the
        # producer's full buffer. Its own tiling divides its row dim down to
        # one element, which leaves no symbol for that dim in its read, and
        # every trip once read the producer's row 0.
        x = torch.randn(128, 64, 128, dtype=torch.float16)
        y = torch.randn(128, 64, 128, dtype=torch.float16)
        halves = TileSpec((TileAxis(host_dim=0, count=2),))
        unit_rows = TileSpec((TileAxis(host_dim=0, count=64),))

        def offered(alloc, op, max_cores):
            return [halves] if _reads_graph_inputs_only(op) else [unit_rows]

        with patch.object(CoOptimizingAllocator, "_tiling_candidates", offered):
            cpu, device, tiling = self._compile(
                lambda x, y: (x + y)[:64].repeat(1, 2, 1) * 2, (x, y)
            )
        self._assert_close(device, cpu)
        self.assertEqual(len(_nests(tiling)), 2, _describe(tiling))
        # The redirected read reached codegen advancing one producer row
        # (64 * 128 elements) per trip: without this the body would pass on a
        # read held still.
        self._assert_redirected_read_steps_one_row(tiling)

    def test_a_unit_row_consumer_of_a_tiled_reduction_advances_its_read(self):
        # As above, but the producer is a sum tiled along its reduced dim, so
        # the repeat is redirected to the reduction's accumulator, not to a
        # copied-out buffer. The redirect once added the unit dim back to the
        # read's advance, on top of the step planning had recorded for it.
        x = torch.randn(128, 8, 64, 128, dtype=torch.float16)
        reduced_halves = TileSpec((TileAxis(host_dim=0, count=2, is_reduction=True),))
        unit_rows = TileSpec((TileAxis(host_dim=0, count=64),))

        def offered(alloc, op, max_cores):
            return [reduced_halves] if _reads_graph_inputs_only(op) else [unit_rows]

        with patch.object(CoOptimizingAllocator, "_tiling_candidates", offered):
            cpu, device, tiling = self._compile(
                lambda x: x.sum(dim=1)[:64].repeat(1, 2, 1) * 2, (x,)
            )
        self._assert_close(device, cpu)
        self.assertTrue(
            any(any(info.loop_tiled_reduction_dims) for info in tiling.values()),
            _describe(tiling),
        )
        self._assert_redirected_read_steps_one_row(tiling)

    def test_untiled_op_splits_a_skip_connection_into_two_nests(self):
        # a -> b -> c with a -> c as well. a and c may only be tiled d0:4 and
        # b, between them, only untiled. Loop groups are consecutive runs, so
        # a and c cannot share a nest across b whatever their own edge allows:
        # a is copied out, and b and c both read its full buffer.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)

        def fn(x, y):
            a = x + y
            b = a * a
            return a + b

        def offered(alloc, op, max_cores):
            # b is the one op with a single buffer to read.
            reads = {dep.name for dep in op.get_read_writes().reads}
            if len(reads) == 1:
                return [TileSpec()]
            return [_D0_BY_4]

        with patch.object(CoOptimizingAllocator, "_tiling_candidates", offered):
            cpu, device, tiling = self._compile(fn, (x, y))
        self._assert_close(device, cpu)
        nests = [self._model_ops(nest) for nest in _nests(tiling).values()]
        self.assertEqual([len(ops) for ops in nests], [1, 1], _describe(tiling))

    def test_mutation_op_compiles(self):
        # copy_forced writes through its target's layout, which has no device
        # layout for the enumerator to stick-check a tile against.
        a = torch.randn(128, 256, dtype=torch.float16) * 0.01
        b = torch.randn(128, 256, dtype=torch.float16) * 0.01
        d = torch.randn(128, 256, dtype=torch.float16) * 0.01

        def fn(a, b, d):
            return torch.ops.spyre.copy_forced(d, a + b)

        cpu, device, _ = self._compile(fn, (a, b, d))
        self._assert_close(device, cpu)

    def test_narrowing_consumer_stays_out_of_its_producers_nest(self):
        # The consumer takes half the producer's rows, and the only tiling on
        # offer for either would walk them in one nest. A buffer read in part
        # gets no pairs, so the solve may not pick that: the nest breaks at the
        # consumer, as derive_tiling_groups breaks it. The CP-SAT model once
        # joined the two anyway, found no plan (INFEASIBLE), and the first-fit
        # re-plan hid it.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        with _solve_errors() as errors:
            cpu, device, tiling = self._compile(
                lambda x, y: (x + y)[:32] * 2, (x, y), consumer_menu=[_D0_BY_4]
            )
        self.assertEqual(errors, [], "the CP-SAT solve found no plan")
        self._assert_close(device, cpu)
        for nest in _nests(tiling).values():
            self.assertLess(len(self._model_ops(nest)), 2, _describe(tiling))

    def test_consumer_that_reads_its_producer_twice(self):
        # Unforced. One read of a is in step with it and the other transposed,
        # so no tiling of the consumer walks both the way a is written. The
        # pair table was once built from the first read alone: the solve put
        # the two ops in one nest and the apply refused it.
        x = torch.randn(128, 128, 2048, dtype=torch.float16)
        y = torch.randn(128, 128, 2048, dtype=torch.float16)

        def fn(x, y):
            a = x + y
            return a + a.permute(1, 0, 2)

        cpu, device, _ = self._compile(fn, (x, y))
        self._assert_close(device, cpu)

    def _assert_disagreeing_reads_refused(self, fn):
        """Forced onto an op whose two reads of one buffer walk the tiled axis
        differently, the apply refuses the spec instead of compiling it.

        Each read does get its own advance, and each is right on its own, but
        the device returned 70% wrong values: of the four d0 tiles only the
        first came out right, the rest reading elements of the producer that
        belong to another tile. The enumerator does not offer such an axis either --
        both come from the one authority, try_resolve_tile_axis_loop_vars -- so
        forcing it is what checks the refusal.
        """
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)
        with self.assertRaises(Exception) as refusal:
            self._compile_with_both_tiled_d0(fn, (x, y))
        self.assertIn("two ways", str(refusal.exception))

    def test_apply_refuses_a_transposed_second_read_of_one_producer(self):
        def fn(x, y):
            a = x + y
            return a + a.permute(1, 0, 2)

        self._assert_disagreeing_reads_refused(fn)

    def test_apply_refuses_a_broadcast_second_read_of_one_producer(self):
        # The broadcast read holds still on the tiled axis while the other read
        # advances along it, which is the same disagreement.
        def fn(x, y):
            a = x + y
            return a + a[0:1]

        self._assert_disagreeing_reads_refused(fn)

    def test_apply_takes_two_reads_that_agree(self):
        # Both reads walk the tiled axis the same way, so there is nothing to
        # disagree about: in step they share one nest, transposed they share one
        # advance, and both are exact.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)

        def in_step_twice(x, y):
            a = x + y
            return a + a

        def transposed_twice(x, y):
            a = x + y
            return a.permute(1, 0, 2) + a.permute(1, 0, 2)

        for fn, nests in ((in_step_twice, 1), (transposed_twice, 2)):
            with self.subTest(fn=fn.__name__):
                cpu, device, tiling = self._compile_with_both_tiled_d0(fn, (x, y))
                self._assert_close(device, cpu)
                self.assertEqual(len(_nests(tiling)), nests, _describe(tiling))

    def test_apply_takes_two_reads_that_agree_only_on_the_tiled_axis(self):
        # The comparison is per axis. Along d0 both reads move the same way,
        # so they want the same advance and the tile is exact; that one read
        # holds still on d1 where the other walks it does not matter, because
        # d1 is not the axis being tiled.
        x = torch.randn(64, 64, 128, dtype=torch.float16)
        y = torch.randn(64, 64, 128, dtype=torch.float16)

        def fn(x, y):
            a = x + y
            return a + a[:, 0:1]

        cpu, device, tiling = self._compile_with_both_tiled_d0(fn, (x, y))
        self._assert_close(device, cpu)
        self.assertEqual(self._model_ops(tiling), ["buf0", "buf1"], _describe(tiling))

    def test_consumer_that_repeats_its_producer(self):
        # Unforced. repeat walks dim 1 of its input twice. The solve once tiled
        # the repeat on that dim, which the apply took and codegen then could
        # not express; the axis is no longer on offer.
        #
        # The repeat also takes half the producer's rows, each twice, so it
        # reads as many elements as the producer wrote. The apply tells a full
        # read by counting elements and would take the two in one nest, where
        # a tile reads half the rows its producer wrote. It is never handed
        # one: the unread rows are a back gap, which bars the producer's
        # buffer from LX, and a barred buffer gets no pairs. There is no test
        # of the apply refusing that nest for that reason.
        x = torch.randn(128, 128, 2048, dtype=torch.float16)
        y = torch.randn(128, 128, 2048, dtype=torch.float16)
        cpu, device, _ = self._compile(
            lambda x, y: (x + y)[:64].repeat(1, 2, 1) * 2, (x, y)
        )
        self._assert_close(device, cpu)

    def test_consumer_of_a_fallback_kernel(self):
        # tril lowers to a FallbackKernel, whose output is a MultiOutput with
        # no iteration space to build a view from. It cannot live in LX, so it
        # gets no pairs -- its consumer having tilings to offer changes nothing.
        x = torch.randn(128, 128, dtype=torch.float16)
        y = torch.randn(128, 128, dtype=torch.float16)
        cpu, device, _ = self._compile(lambda x, y: torch.tril(x) + y, (x, y))
        self._assert_close(device, cpu)


def _counts_on_dim(menu, host_dim):
    """The single-level output counts ``menu`` offers on ``host_dim``."""
    return sorted(
        spec.axes[0].count
        for spec in menu
        if spec.depth == 1
        and not spec.axes[0].is_reduction
        and spec.axes[0].host_dim == host_dim
    )


@unittest.skipUnless(_HAS_ORTOOLS, "the cpsat solver needs ortools")
class PaddedBufferTilingTests(unittest.TestCase):
    """Coarse tiling a buffer whose device layout is padded on a dim (#6824).

    The input is padded on the device only: the host shape is unchanged and
    ``valid_elements`` records the real count. ``2 * x`` inherits that layout,
    so the op coarse tiling divides has a padded output. ``_resize_device_layout``
    used to match device dims to host dims by size, which a padded dim fails,
    and refused the tiling. Every op is forced to one tiling (``d0:4`` unless
    a test says otherwise), since the solve does not tile anything this small.

    The ``unevenly`` tests tile a padded dim into tiles that do not divide it
    (#741 stage 2): every tile has the rounded-up extent and the last one runs
    into the padding. The forced tiling keeps the core split the solve chose
    for the untiled op, so their tiles are sized to take it.
    """

    def setUp(self):
        torch.manual_seed(0x6824)
        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)

    def _run_tiled(self, shape, padded, spec=_D0_BY_4, fn=None, tiling_patch=None):
        """Compile ``fn`` (``2 * x`` by default) with every op tiled ``spec`` on
        an input of ``shape`` whose device dims ``padded`` (``{device dim:
        extent}``) are padded; check it against CPU exactly and return the
        tiling and the input and output device layouts. ``tiling_patch``
        replaces the patch that forces ``spec`` past the solve."""
        if fn is None:
            # Rounding through bf16 makes the values, and their doubles, exact
            # in dl16, Spyre's on-device format.
            fn = lambda t: 2 * t  # noqa: E731
            x_cpu = torch.randn(*shape).bfloat16().half()
        else:
            # Quarter integers in [-1, 1) stay exact in dl16 through a few adds
            # and multiplies by small integers, and through a sum of 64 of them.
            x_cpu = (torch.randint(-4, 4, shape) / 4).half()
        base = SpyreTensorLayout(list(shape), torch.float16)
        device_size = list(base.device_size)
        for dim, extent in padded.items():
            self.assertLess(device_size[dim], extent)
            device_size[dim] = extent
        stl = SpyreTensorLayout(
            device_size, base.stride_map, base.device_dtype, base.valid_elements
        )
        x = x_cpu.to(device=DEVICE_NAME, device_layout=stl)

        def chosen(graph, allocation):
            return {
                op.get_operation_name(): spec
                for op in flat_view(graph.operations)
                if isinstance(op, ComputedBuffer)
            }

        CollectTilingPasses.tiling = {}
        with (
            torch.no_grad(),
            t_inductor_config.patch(force_disable_caches=True),
            ts_inductor_config.patch(
                sencores=4,
                co_optimizing_lx_planning=True,
                auto_coarse_tiling=True,
                layout_solver="cpsat",
                allow_all_ops_in_lx_planning=True,
            ),
            patch.object(ts_passes, "CustomPreSchedulingPasses", CollectTilingPasses),
            patch(_CHOSEN_TILINGS, chosen) if tiling_patch is None else tiling_patch,
        ):
            out = torch.compile(fn, dynamic=False)(x)

        torch.testing.assert_close(out.cpu(), fn(x_cpu), atol=0.0, rtol=0.0)
        return (
            CollectTilingPasses.tiling,
            x.device_tensor_layout(),
            out.device_tensor_layout(),
        )

    def _assert_tiled_keeping_padding(self, shape, padded, spec=_D0_BY_4, fn=None):
        tiling, in_stl, out_stl = self._run_tiled(shape, padded, spec, fn)
        nests = list(_nests(tiling).values())
        self.assertEqual(len(nests), 1, _describe(tiling))
        self.assertIsNone(
            _nest_mismatch(nests[0], spec.level_counts), _describe(tiling)
        )
        # The full output buffer keeps the padded layout its tiles write into.
        assert_layout_equal(self, out_stl, in_stl)

    def test_tiles_the_padded_dim(self):
        # Device dims [sticks, rows, 64]: 60 rows padded to 64, tiled 4 x 15.
        # #6673 tested this tiling as rejected; this is the positive form its
        # TODO(#741) asked for.
        self._assert_tiled_keeping_padding((60, 64), {1: 64})

    def test_tiles_beside_a_padded_dim(self):
        # Device dims [d1, sticks, d0, 64]: d1's 60 padded to 64, d0 tiled.
        self._assert_tiled_keeping_padding((4, 60, 128), {0: 64})

    def test_tiles_beside_a_padded_dim_the_size_of_another(self):
        # d1 padded to 64, the size of d0: matching by size cannot tell the
        # two device dims of extent 64 apart.
        self._assert_tiled_keeping_padding((64, 60, 128), {0: 64})

    def test_tiles_beside_padded_sticks(self):
        # 128 columns in 3 sticks rather than 2.
        self._assert_tiled_keeping_padding((4, 60, 128), {1: 3})

    def test_tiles_a_padded_dim_unevenly(self):
        # 7 rows padded to 8, in 2 tiles of 4: the last tile's fourth row is
        # padding, and the full output buffer holds it.
        self._assert_tiled_keeping_padding((7, 64), {1: 8}, _D0_BY_2)

    def test_tiles_a_chain_unevenly(self):
        # 61 rows padded to 64, in 4 tiles of 16, through two intermediates
        # that stay tiles of the loop.
        self._assert_tiled_keeping_padding(
            (61, 64), {1: 64}, _D0_BY_4, lambda t: ((t + 1) * 2) - 3
        )

    def test_tiles_unevenly_under_a_core_split_that_does_not_divide_the_tile(self):
        # 10 rows padded to 12, in 4 tiles of 3, under the solve's 4-way core
        # split of the rows. Codegen narrows the split to one that divides the
        # tile, gcd(4, 3) = 1: every kernel of a tile runs on one core.
        # TODO(#741) stage 2, rounding a tile up to a multiple of the core split:
        # a tile of 4 rows (16 in all) would split 4/4.
        _, codes = run_and_get_code(
            self._assert_tiled_keeping_padding, (10, 64), {1: 12}, _D0_BY_4
        )
        splits = re.findall(
            r"sympify\('c\d+'\): \(sympify\('\d+'\),\s*(\d+)\)", "\n".join(codes)
        )
        self.assertTrue(splits, "no iteration space in the generated code")
        self.assertEqual(set(splits), {"1"}, "each tile should run on one core")

    def test_tiles_a_padded_middle_dim_unevenly(self):
        # Device dims [d1, sticks, d0, 64]: d1's 7 padded to 8, in 2 tiles of 4.
        self._assert_tiled_keeping_padding(
            (4, 7, 128), {0: 8}, _D1_BY_2, lambda t: (t + 1) * 2
        )

    def test_the_solve_places_an_uneven_tiling_it_chooses(self):
        # 10 rows padded to 12, offered 3 tiles of 4 alone. The row sums get
        # a fresh layout of 10 rows, so a tile of 4 is more than a third of
        # it: the solve must place it at the tile's size (tile_sizes), or the
        # apply's footprint check refuses the plan.
        spec = TileSpec((TileAxis(host_dim=0, count=3),))

        def offered(alloc, op, max_cores):
            return [spec]

        tiling, _, _ = self._run_tiled(
            (10, 64),
            {1: 12},
            spec,
            lambda t: t.sum(dim=1, keepdim=True) * 2,
            tiling_patch=patch.object(
                CoOptimizingAllocator, "_tiling_candidates", offered
            ),
        )
        nests = list(_nests(tiling).values())
        self.assertEqual(len(nests), 1, _describe(tiling))
        self.assertIsNone(_nest_mismatch(nests[0], (3,)), _describe(tiling))

    def test_the_menu_offers_uneven_counts_over_a_padded_input(self):
        # 10 rows padded to 12: 3 tiles of 4 and 4 of 3 both reach 12, so the
        # menu offers them beside the divisors; over the unpadded input it
        # offers the divisors alone.
        real = CoOptimizingAllocator._tiling_candidates
        menus: dict[str, list] = {}

        def recording(alloc, op, max_cores):
            menu = real(alloc, op, max_cores)
            menus[op.get_name()] = menu
            return menu

        for padded, expected in (({1: 12}, [2, 3, 4, 5, 10]), ({}, [2, 5, 10])):
            with self.subTest(padded=padded):
                menus.clear()
                torch.compiler.reset()
                self._run_tiled(
                    (10, 64),
                    padded,
                    tiling_patch=patch.object(
                        CoOptimizingAllocator, "_tiling_candidates", recording
                    ),
                )
                (menu,) = menus.values()
                self.assertEqual(_counts_on_dim(menu, 0), expected)

    def _assert_row_sum_tiled_into_a_padded_output(self, fn):
        # 7 rows padded to 8, in 2 tiles of 4. The row sum's output gets a
        # fresh, unpadded layout, so the full buffer the copy-out writes the
        # last tile into has to be padded to 8 rows for it.
        tiling, _, out_stl = self._run_tiled((7, 64), {1: 8}, _D0_BY_2, fn)
        nests = list(_nests(tiling).values())
        self.assertEqual(len(nests), 1, _describe(tiling))
        self.assertIsNone(_nest_mismatch(nests[0], (2,)), _describe(tiling))
        # Device dims [1, 1, rows, 64]: 8 rows, 7 of them valid.
        self.assertEqual(list(out_stl.device_size), [1, 1, 8, 64])
        self.assertEqual(out_stl.valid_elements[(2,)], 7)

    def test_tiles_a_row_sum_unevenly_into_a_padded_output(self):
        self._assert_row_sum_tiled_into_a_padded_output(
            lambda t: t.sum(dim=1, keepdim=True)
        )

    def test_tiles_a_row_sum_chain_unevenly(self):
        # The row sum is a tile of the loop, unpadded in its own layout; its
        # consumer reads it tile by tile, so both stay in one group.
        self._assert_row_sum_tiled_into_a_padded_output(
            lambda t: t.sum(dim=1, keepdim=True) * 2
        )

    @expects_raise
    def test_uneven_tiling_of_an_unpadded_input_is_refused(self):
        # The last tile would read row 7 of a 7-row input. A graph input cannot
        # be padded in place, so it has to arrive padded.
        with self.assertRaisesRegex(
            Exception,
            "2 tiles of 4 do not divide range 7 of buf0, so the last tile reads "
            "arg0_1 up to 8, but arg0_1 holds 7 there",
        ):
            self._run_tiled((7, 64), {}, _D0_BY_2)

    @expects_raise
    def test_uneven_tiling_of_the_stick_dim_is_refused(self):
        # 192 columns in 5 tiles: a tile on the stick dim would have to be
        # whole sticks. TODO(#741) stage 2, tiling the stick dim unevenly in
        # whole sticks: round such a tile up to whole sticks.
        with self.assertRaisesRegex(
            Exception,
            "5 tiles do not divide range 192 of buf0, and that range is not one "
            "non-stick device dim of its output",
        ):
            self._run_tiled(
                (8, 192), {0: 4}, TileSpec((TileAxis(host_dim=1, count=5),))
            )

    @expects_raise
    def test_uneven_tiling_of_an_in_place_update_is_refused(self):
        # The copy-back writes into the graph input's own storage, which the
        # graph cannot pad, so the uneven tiling is refused even though the
        # input arrives padded. (An even tiling of it is refused as well: the
        # plan does not lower a mutation yet.) TODO(#741): accept it when the
        # input's storage holds the padding.
        def update_in_place(t):
            t.mul_(2)
            return t

        with self.assertRaisesRegex(
            Exception,
            r"2 tiles do not divide range 7 of buf\d+, which updates arg0_1 in "
            "place",
        ):
            self._run_tiled((7, 64), {1: 8}, _D0_BY_2, update_in_place)

    @expects_raise
    def test_uneven_tiling_of_a_gather_is_refused(self):
        # A row gather through a 7-entry index, in 2 tiles of 4: the last tile
        # would take the index's padding row as an index. TODO(#741): accept it
        # once padded index rows are known to hold valid indices.
        index = torch.tensor([6, 0, 5, 1, 4, 2, 3], dtype=torch.int32)
        index_on_device = index.to(DEVICE_NAME)

        def gather_rows(t):
            return t[index_on_device if t.device.type == DEVICE_NAME else index]

        with self.assertRaisesRegex(
            Exception,
            r"2 tiles do not divide range 7 of buf\d+, which reads or writes "
            "through an index tensor",
        ):
            self._run_tiled((7, 64), {1: 8}, _D0_BY_2, gather_rows)


class SplitsOnTileTests(unittest.TestCase):
    """``splits_on_tile`` restates a core division on the symbols the tiled op
    iterates, from the ``symbols_on_tile`` stamp ``apply_tilings`` leaves on
    it."""

    _D0, _D1 = sympy.symbols("d0 d1")

    def test_an_op_the_apply_did_not_tile_keeps_its_symbols(self):
        untiled = SimpleNamespace()
        self.assertEqual(splits_on_tile(untiled, {self._D1: 2}), {self._D1: 2})

    def test_a_unit_tile_renumbers_the_dims_after_it(self):
        # A (64, 64, 128) op tiled d0:64 is a (1, 64, 128) tile: it no longer
        # iterates dim 0, and what was d1 is its d0.
        tile = SimpleNamespace(symbols_on_tile={self._D1: self._D0})
        self.assertEqual(splits_on_tile(tile, {self._D1: 2}), {self._D0: 2})

    def test_a_split_of_a_dim_the_tile_no_longer_iterates_is_refused(self):
        tile = SimpleNamespace(symbols_on_tile={self._D1: self._D0})
        self.assertIsNone(splits_on_tile(tile, {self._D0: 2}))

    def test_a_unit_split_of_a_dim_the_tile_no_longer_iterates_is_dropped(self):
        tile = SimpleNamespace(symbols_on_tile={self._D1: self._D0})
        self.assertEqual(
            splits_on_tile(tile, {self._D0: 1, self._D1: 2}), {self._D0: 2}
        )


class CommitLxViewsTests(unittest.TestCase):
    """``commit_lx_views`` sets ``lx_view`` on each buffer placed in LX. A
    buffer takes the view the residency judge accepts for it; the source of
    an accepted relayout takes the source view of its plan instead."""

    def setUp(self):
        ops = {name: _pointwise_op((4, 64), name=name) for name in ("a", "b")}
        self.graph = SimpleNamespace(
            operations=list(ops.values()), try_get_buffer=ops.get
        )
        # What the judge itself accepts for each buffer of this graph.
        _, _, self.judged = get_ncores_for_buffers(self.graph)

    @staticmethod
    def _buf(name, address=None):
        return box(
            name, 128, [0, 1], core_divisions=[CoreDivisionAndTiling()], address=address
        )

    def test_a_resident_buffer_takes_the_view_the_judge_accepted(self):
        resident, spilled = self._buf("a", address=0), self._buf("b")
        commit_lx_views(graph_of([resident, spilled], 0), self.graph, [])
        self.assertEqual(resident.lx_view, self.judged["a"])
        self.assertIsNone(spilled.lx_view)

    def test_a_relayout_source_takes_the_view_its_plan_carries(self):
        core_id = sympy.Symbol("core_id")
        plan = LXRelayoutPlan(
            "a",
            ("b",),
            PerCoreView(((0, 4),), ((0, core_id),), num_cores=4),
            PerCoreView(((0, 2),), ((0, sympy.floor(core_id / 2)),), num_cores=4),
            4,
        )
        self.assertNotEqual(plan.source_view, self.judged["a"])
        source, consumer = self._buf("a", address=0), self._buf("b", address=128)
        # The copy is in the allocation but is not a buffer of the graph:
        # materialize_lx_relayouts gives its destination the plan's view.
        copy = Relayout(
            relayout_copy_name("a", 0),
            128,
            [1, 2],
            core_divisions=[CoreDivisionAndTiling()],
            address=256,
            relayout_parent="a",
            group=0,
        )
        commit_lx_views(graph_of([source, copy, consumer], 0), self.graph, [plan])
        self.assertIs(source.lx_view, plan.source_view)
        self.assertEqual(consumer.lx_view, self.judged["b"])
        self.assertIsNone(copy.lx_view)


class _HeldDivisions(sa._GeneratedDivisions):
    """A buffer's divisions restricted to one tiling, and optionally one split."""

    spec = TileSpec()
    pinned = False

    def can_move(self) -> bool:
        return not self.pinned and super().can_move()

    def can_split(self) -> bool:
        return not self.pinned and super().can_split()

    def retiled(
        self, config: sa.DivisionConfig, tiling: TileSpec
    ) -> Optional[sa.DivisionConfig]:
        return super().retiled(config, tiling) if tiling == self.spec else None

    def _step_moves(self, config: sa.DivisionConfig) -> list[sa.DivisionConfig]:
        if self.pinned:
            return []
        return [c for c in super()._step_moves(config) if c.tiling == self.spec]

    def _draw_tiling(self, rng: random.Random) -> TileSpec:
        return self.spec

    def anchor(
        self, config: sa.DivisionConfig, rng: random.Random
    ) -> Optional[sa.DivisionConfig]:
        c = None if self.pinned else super().anchor(config, rng)
        return c if c is None or c.tiling == self.spec else None


def _hold_tilings(
    hold: Mapping[str, tuple[int, Optional[dict[str, int]]]], held: set[str]
) -> contextlib.ExitStack:
    """Hold each ``hold`` buffer's tiling (host dim x 2) and optional splits.

    Every other buffer still anneals. The recolor flood assigns configs without
    asking a source, so it is filtered too. ``held`` collects the buffers held.
    """
    build = sa.SaCoOptimizingSolver._build_sources
    flood = sa.SaCoOptimizingSolver._flood_region

    def build_sources(solver: sa.SaCoOptimizingSolver) -> None:
        build(solver)
        for i, (buf, src) in enumerate(zip(solver._bufs, solver._sources)):
            if not isinstance(src, sa._GeneratedDivisions):
                continue
            source = _HeldDivisions(src.space, src.seed_config)
            if buf.name in hold:
                host_dim, pin = hold[buf.name]
                source.spec = TileSpec((TileAxis(host_dim=host_dim, count=2),))
                splits = {a: (pin or {}).get(str(a), 1) for a in src.space.axes}
                assert src.space.admits(splits, source.spec), (buf.name, splits)
                division = src.space.division(splits, source.spec)
                source.seed_config = src.config_for(division)
                source.pinned = pin is not None
                held.add(buf.name)
            solver._sources[i] = source

    def flood_region(
        solver: sa.SaCoOptimizingSolver, anchor: int, config: sa.DivisionConfig
    ) -> dict[int, sa.DivisionConfig]:
        return {
            k: v
            for k, v in flood(solver, anchor, config).items()
            if v.tiling == solver._sources[k].spec
        }

    stack = contextlib.ExitStack()
    stack.enter_context(
        patch.object(sa.SaCoOptimizingSolver, "_build_sources", build_sources)
    )
    stack.enter_context(
        patch.object(sa.SaCoOptimizingSolver, "_flood_region", flood_region)
    )
    return stack


class HeldSolverTilingTests(unittest.TestCase):
    """States the SA co-optimizer can reach, held so the result is deterministic."""

    def setUp(self):
        torch.manual_seed(0)
        torch.compiler.reset()
        self.addCleanup(torch.compiler.reset)

    def test_gqa_query_tiled_in_two_groups_and_split_on_kv_heads(self):
        # buf0 (q transposed to [b, hq, s, d]) and buf1 (q viewed [b, hkv, g, s,
        # d] times the scale) are tiled on s in two single-op groups, and buf1
        # is split 8 ways on hkv. buf1 reads buf0's copy-out through a view
        # traced at full scale; rescaling it again read heads 8*hkv + 2*g.
        b, s, hq, hkv, d = 1, 64, 32, 8, 128

        def attention(
            qh: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor
        ) -> torch.Tensor:
            q, k, v = (t.transpose(1, 2) for t in (qh, kh, vh))
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, enable_gqa=True
            )
            return out.transpose(1, 2).reshape(b, s, hq * d)

        args = [
            torch.randn(b, s, heads, d, dtype=torch.float16) for heads in (hq, hkv, hkv)
        ]
        expected = attention(*(arg.float() for arg in args))
        held: set[str] = set()
        with (
            t_inductor_config.patch(force_disable_caches=True),
            ts_inductor_config.patch(
                lx_planning=True,
                auto_coarse_tiling=True,
                layout_solver="simulated_annealing",
                co_optimizing_lx_planning=True,
            ),
            _hold_tilings({"buf0": (2, None), "buf1": (3, {"d0": 8})}, held),
        ):
            compiled = torch.compile(attention, dynamic=False)
            actual = compiled(*(arg.to(DEVICE_NAME) for arg in args))

        self.assertEqual(held, {"buf0", "buf1"})
        actual = actual.to("cpu").float()
        rel_l2 = float((actual - expected).norm() / expected.norm())
        self.assertLess(rel_l2, 0.01)  # fp16 lands at 0.003
