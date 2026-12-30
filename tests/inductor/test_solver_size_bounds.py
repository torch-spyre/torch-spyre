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


"""The size of the LX-planning solve on a real compile, bounded per operation.

Steps 2 and 3 of #5682 make the CP-SAT solve in LX planning bigger. An op that a
moved stick-layout pass adds after the solve still needs a menu of core
divisions in the solve, and a stick choice adds a choice for each op. A bigger
solve takes longer to compile.

This test counts the size of the solve with the ``cpsat.*`` counters in
``pass_counters``, and bounds it per graph operation, as
``test_frontend_work_bounds.py`` bounds analysis work. A PR that grows the solve
then has to update the calibration and say why. A bound per operation cannot see a model
that grows faster than the graph, such as one with a constraint for each pair of
buffers: on five operations that looks like a fixed cost per operation. So the
test also bounds how much each figure per operation grows from one MLP block to
four.

It bounds counts, not time: that test measured per-pass times varying by 3.68%
at the median and 12.9% at p90. The counts do not vary. They were the same on
every hash seed tried, although the table lowering follows the form of the cost
objective, a sympy expression whose form can change with ``PYTHONHASHSEED``.
"""

import os
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

from torch_spyre._inductor import config as ts_inductor_config
from torch_spyre._inductor import pass_counters
from torch_spyre._inductor.pass_counters import (
    CPSAT_CONSTRAINTS,
    CPSAT_DIVISION_CANDIDATES,
    CPSAT_SOLVES,
    CPSAT_TABLE_ENTRIES,
    CPSAT_VARIABLES,
)


#: The graphs bounded per operation, and the MLP as four stacked blocks.
WORKLOADS = ("mlp", "attention")
STACKED = "mlp_x4"

#: For each counter: its figure per operation on ``mlp`` and on ``attention``, and
#: its growth from ``mlp`` to ``mlp_x4`` (per operation on four blocks over one).
#: Measured with ``_calibrate`` on a Spyre pod, on main ``b371daa1``: the same on
#: PYTHONHASHSEED 0 to 3.
CALIBRATED = {
    CPSAT_VARIABLES: (63.2, 45.22, 1.109),
    CPSAT_CONSTRAINTS: (110.6, 76.33, 1.151),
    CPSAT_TABLE_ENTRIES: (548.6, 222.67, 1.119),
    CPSAT_DIVISION_CANDIDATES: (41.2, 19.78, 0.96),
}
#: Each bound is 1.1 times its calibration. The counts do not vary, so this only
#: lets a small change through without a new calibration.
HEADROOM = 1.1

#: The configuration the bounds measure. The size of the solve depends on each of
#: these, and each can come from the environment, so the compile pins them. Each
#: pin is its default in ``config.py`` as of the calibration's commit. When a
#: default changes, move its pin here and calibrate again; otherwise the bounds
#: keep measuring the old configuration.
PINS = {
    "sencores": 32,
    "lx_planning": True,
    "co_optimizing_lx_planning": True,
    "hbm_pool_planning": True,
    "layout_solver": "cpsat",
    "auto_coarse_tiling": False,
    "ignore_span_overflow_hints": True,
    "enable_lx_context_switching": True,
    "cpsat_table_cap": 8192,
    "cpsat_table_lowering_fallback": False,
}

#: What a failed bound asks of the PR.
_GROWN = (
    "If the growth is needed, measure again with _calibrate, update CALIBRATED in "
    "the same PR, and say there why the solve has to grow."
)


def _workload(name: str):
    """``mlp`` is ``test_mlp`` from ``test_building_blocks.py`` at a smaller size:
    three matmuls, whose divisions fill the menus. ``mlp_x4`` is four such blocks
    in a row, each with its own weights. ``attention`` is ``test__simple_attn``
    from the same file: a transposed copy and a softmax between two matmuls."""
    dtype = torch.float16
    if name in ("mlp", STACKED):
        seq_len, emb_dim = 256, 256
        x = torch.randn(seq_len, emb_dim, dtype=dtype, device="spyre")
        weights = []
        for _ in range(4 if name == STACKED else 1):
            gate = torch.randn(emb_dim, 4 * emb_dim, dtype=dtype, device="spyre")
            up = torch.randn(emb_dim, 4 * emb_dim, dtype=dtype, device="spyre")
            down = torch.randn(4 * emb_dim, emb_dim, dtype=dtype, device="spyre")
            weights += [gate, up, down]

        def mlp(x, *weights):
            for i in range(0, len(weights), 3):  # each block's gate, up and down
                gate, up, down = weights[i : i + 3]
                x = ((x @ up) * F.silu(x @ gate)) @ down
            return x

        return mlp, (x, *weights)

    # Heads per group, query length, key and value length, head size.
    H, Q, L, D = 4, 64, 256, 128
    q = torch.randn(H * Q, D, dtype=dtype, device="spyre")
    k = torch.randn(L, D, dtype=dtype, device="spyre")
    v = torch.randn(L, D, dtype=dtype, device="spyre")
    # The kernel never runs, so the scale's values do not matter.
    scale = torch.randn(L, dtype=dtype, device="spyre")

    def attention(q, k, v, scale):
        qk = (q @ k.transpose(-1, -2).contiguous()) * scale
        return qk.softmax(dim=-1) @ v

    return attention, (q, k, v, scale)


def _counted_compile(fn, args) -> tuple[dict[str, int], list[int]]:
    """Compile once, cold and frontend-only. Return the counter deltas, and the
    operations at the entry of each pre-scheduling pipeline run.

    Operations are counted at pipeline entry, as in
    ``test_frontend_work_bounds.py``, so a Step 2 PR that moves a pass changes
    the counts and not the denominator. The compile is cold, because a cache hit
    would skip the solve. It stops before the backend, which is after the solve,
    and then refuses to launch. The counters see a solve only in this process: a
    compile runs in a forked child only inside
    ``parallel_precompile.fork_inner_compiles``, which this test does not enter.
    """
    from torch_spyre._inductor import passes

    seen: list[int] = []

    class _Capturing(passes.CustomPreSchedulingPasses):
        def __call__(self, graph) -> None:
            seen.append(len(graph.operations))
            super().__call__(graph)

    torch._dynamo.reset()
    with (
        patch.object(passes, "CustomPreSchedulingPasses", _Capturing),
        torch._inductor.config.patch({"force_disable_caches": True}),
        ts_inductor_config.patch({**PINS, "frontend_only": True}),
        pass_counters.counted_region() as counts,
    ):
        try:
            torch.compile(fn, fullgraph=True)(*args)
        except RuntimeError as exc:
            # A frontend-only compile refuses to launch its kernel.
            if "TORCH_SPYRE_FRONTEND_ONLY" not in str(exc):
                raise
    # counted_region fills the dict on exit, so it is read here.
    return dict(counts), seen


class TestSolverSizeBounds(TestCase):
    """One bound per test, over compiles cached for the class, as in
    ``test_frontend_work_bounds.py``, so that one failure does not hide another."""

    #: graph -> (counter deltas, operations at each pipeline entry).
    _measured: dict[str, tuple[dict[str, int], list[int]]] = {}

    def _counts(self, name: str) -> tuple[dict[str, int], int, int]:
        """The graph's counter deltas, operations and pipeline runs."""
        if name not in self._measured:
            self._measured[name] = _counted_compile(*_workload(name))
        deltas, seen = self._measured[name]
        self.assertGreater(
            deltas.get(CPSAT_SOLVES, 0),
            0,
            f"PRECONDITION: no CP-SAT solve ran for {name}, so nothing was "
            "counted. LX planning was off, the compile hit a cache, the plan came "
            "from another solver, or the compile ran in a forked child. Not a size "
            "regression.",
        )
        return deltas, sum(seen), len(seen)

    def _per_op(self, name: str, counter: str) -> float:
        deltas, ops, _ = self._counts(name)
        return deltas.get(counter, 0) / ops

    @parametrize("name", (*WORKLOADS, STACKED))
    def test_one_solve_per_graph(self, name: str) -> None:
        """The cost objective is minimized in one solve per graph. More solves
        mean the solve fell back to the ladder objective, which solves once per
        stage, so the sizes would add up over the stages."""
        deltas, _, graphs = self._counts(name)
        self.assertLessEqual(
            deltas[CPSAT_SOLVES],
            graphs,
            f"{name}: {deltas[CPSAT_SOLVES]} CP-SAT solves for {graphs} graphs. A "
            "graph solved more than once fell back to the ladder objective: its "
            "cost objective was not used.",
        )

    @parametrize("counter", tuple(CALIBRATED), name_fn=lambda c: c.split(".")[1])
    @parametrize("name", WORKLOADS)
    def test_size_per_operation_is_bounded(self, name: str, counter: str) -> None:
        per_op = self._per_op(name, counter)
        bound = HEADROOM * CALIBRATED[counter][WORKLOADS.index(name)]
        self.assertLessEqual(
            per_op,
            bound,
            f"{name}: {counter} is {per_op:.1f} per operation, against a bound of "
            f"{bound:.1f}. The solve has grown. {_GROWN}",
        )

    @parametrize("counter", tuple(CALIBRATED), name_fn=lambda c: c.split(".")[1])
    def test_size_per_operation_does_not_grow_with_the_graph(self, counter: str):
        """Four stacked MLP blocks have four times the operations of one. A model
        that grows with the square of the graph, such as one with a constraint
        for each pair of buffers, has more per operation on four blocks."""
        one, four = self._per_op("mlp", counter), self._per_op(STACKED, counter)
        self.assertGreater(one, 0, f"PRECONDITION: no {counter} on mlp.")
        bound = HEADROOM * CALIBRATED[counter][2]
        self.assertLessEqual(
            four / one,
            bound,
            f"{counter} per operation: {one:.1f} on one MLP block and {four:.1f} on "
            f"four, {four / one:.2f} times as much, against a bound of {bound:.2f}. "
            f"The model grows faster than the graph. {_GROWN}",
        )


def _calibrate() -> None:
    """Print each graph's figures per operation, in the order of CALIBRATED, and
    their growth from ``mlp`` to ``mlp_x4``.

    Not reachable as a flag on this file: ``common_utils`` parses ``sys.argv``
    at import and rejects anything it does not know. Run it from the repo root
    on a Spyre pod, over a few hash seeds, to check that the counts still do not
    depend on the seed::

        for s in 0 1 2 3 4; do PYTHONHASHSEED=$s python3 -c "import sys; \\
            sys.argv=[sys.argv[0]]; sys.path.insert(0, 'tests/inductor'); \\
            import torch, torch_spyre; \\
            from test_solver_size_bounds import _calibrate; _calibrate()"; done
    """
    print(f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED')}")
    per_op = {}
    for name in (*WORKLOADS, STACKED):
        start = time.perf_counter()
        deltas, seen = _counted_compile(*_workload(name))
        ops = sum(seen)
        per_op[name] = [deltas.get(counter, 0) / ops for counter in CALIBRATED]
        print(
            f"{name}: {ops} ops, {len(seen)} graphs, {deltas.get(CPSAT_SOLVES, 0)} "
            f"solves, {time.perf_counter() - start:.0f} s, per op "
            f"{[round(figure, 2) for figure in per_op[name]]}"
        )
    pairs = zip(per_op["mlp"], per_op[STACKED])
    print(f"growth: {[round(four / one, 3) if one else None for one, four in pairs]}")


instantiate_parametrized_tests(TestSolverSizeBounds)


if __name__ == "__main__":
    run_tests()
