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


"""Per-operation analysis work on a real compile, bounded.

A timing threshold cannot guard the frontend: per-pass times spread 3.68% median
and 12.9% at p90 across a 50-point sweep, so a bound tight enough to catch a
regression also flakes. The same sweep's work counters spread 0.00% median and
0.03% at p90 -- stable to within a fraction of a percent -- so a bound on them
holds without pinning the implementation.

Two regressions are worth guarding, and they move different counters:

* **The memo stops absorbing repeats.** ``read_writes.misses`` rises toward the
  number of asks. Caught by the misses bound.
* **A caller bypasses the memo**, calling ``op.get_read_writes()`` instead of
  ``op_read_writes(op)``. Requests fall by that caller's share, misses barely
  move (the memo still fills once from whoever asks first), and
  ``read_writes.extractions`` rises. Only the extractions bound sees this.

An earlier revision bounded ``requests / misses`` instead, which catches neither:
defeating the memo fails the misses bound first, and a single bypass cannot move
a 534x ratio below any useful threshold.

Bounds are calibrated on the two graphs below rather than on the sweep, because
the sweep measures the pre-scheduling pipeline over model shapes while these
tests count a whole ``torch.compile`` of a small graph. Measured per operation
(``_calibrate``, torch 2.14.1 and the upgrade on main ``349135c9`` on a Spyre pod):

=================  ====  ========  ============  ==================  ========
workload            ops    misses   extractions  device coordinates  requests
=================  ====  ========  ============  ==================  ========
matmul_chain          4      1.50        139.75               57.50    286.50
elementwise_chain    32      1.03        156.28               57.94    300.22
=================  ====  ========  ============  ==================  ========

Taken with ``sencores=32``, ``lx_planning=True``, ``hbm_pool_planning=True``
and ``layout_solver="cpsat"``, which ``_counted_compile`` pins so the bounds do
not float on the shell's environment. These tests run with normal memoization
enabled.

The previous torch 2.13 calibration used main ``c30e6bc0``; differences from
those historical counts include changes to both torch and torch-spyre, so they
do not isolate the cost of the torch upgrade.

At the first calibration (main ``1a56c846``), the sweep's figures over 4,443
operations counted at pre-scheduling-pipeline entry -- 1.32 misses, 90.7
extractions, 39.1 device coordinates, 705.9 requests per operation -- agreed on
everything except requests, which are far lower here because a four-operation
graph gives later passes little to re-ask about.

``matmul_chain``'s 1.50 misses per operation is a small-N artifact: six misses
over four operations. The bound holds anyway, and the second workload at 32
operations is the one that pins it.
"""

import torch
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

from torch_spyre._inductor import config as ts_inductor_config
from torch_spyre._inductor import pass_counters
from torch_spyre._inductor.pass_counters import (
    DEVICE_COORDINATES,
    DEVICE_COORDINATES_REQUESTS,
    READ_WRITES_EXTRACTIONS,
    READ_WRITES_MISSES,
    READ_WRITES_REQUESTS,
)


WORKLOADS = ("matmul_chain", "elementwise_chain")

#: Measured 1.03-1.50 here, 1.32 on the sweep, against a cold-cache floor of 1.0.
MAX_MISSES_PER_OP = 4.0
#: Per-workload limits above the normal 2.14.1 measurements of 139.75 and 156.28.
#: See the module docstring for calibration.
#: Re-measure legitimate work increases before adjusting these limits.
MAX_EXTRACTIONS_PER_OP = {"matmul_chain": 150.0, "elementwise_chain": 175.0}
#: Counts constructions only (the cost-feature memo's misses and every direct
#: caller), so the count is the work. Measured 21.3-24.5 with that memo and
#: 48.9-49.5 with it bypassed (measured on #6827 over main ``c310c3bf``),
#: so a caller that bypasses it fails the bound. The table above predates the memo
#: (57-58).
MAX_DEVICE_COORDS_PER_OP = 40.0


def _workload(shape: str):
    """Two graphs that exercise the analysis differently.

    ``matmul_chain`` carries the layout and coordinate work; ``elementwise_chain``
    carries the operation count. A bound holding for both is not shape-specific.
    """
    dtype = torch.float16
    if shape == "matmul_chain":
        x = torch.randn(64, 256, dtype=dtype, device="spyre")
        w1 = torch.randn(256, 256, dtype=dtype, device="spyre")
        w2 = torch.randn(256, 128, dtype=dtype, device="spyre")

        def fn(x, w1, w2):
            return torch.relu(torch.relu(x @ w1) @ w2)

        return fn, (x, w1, w2)

    x = torch.randn(64, 256, dtype=dtype, device="spyre")

    def fn(x):
        out = x
        for _ in range(16):
            out = torch.relu(out) * 1.5
        return out

    return fn, (x,)


def _counted_compile(fn, args) -> tuple[dict[str, int], int]:
    """Compile once, cold, and return (counter deltas, operations).

    The operation count is the sum of ``len(graph.operations)`` at
    pre-scheduling-pipeline entry over every run of that pipeline, because the
    counters sum the same way -- a graph that lowers through two pipeline runs
    contributes to both. The pipeline is reached by swapping the module
    attribute, which is what ``patches.enable_spyre_context`` resolves: it
    imports the name inside the function and builds the instance there.

    A cache hit skips the pipeline entirely, leaving every counter at zero and
    every bound passing vacuously, so the compile is forced cold. The
    PRECONDITION in ``_counts`` is the backstop if that stops working.
    """
    from unittest.mock import patch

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
        # Which passes run, and how much each does, comes from the environment.
        # A bound with 1.1-1.2x headroom cannot float on whatever SENCORES or
        # LAYOUT_SOLVER the shell happens to export, so pin the four that matter
        # to the values the calibration was taken at.
        ts_inductor_config.patch("sencores", 32),
        ts_inductor_config.patch("lx_planning", True),
        ts_inductor_config.patch("hbm_pool_planning", True),
        ts_inductor_config.patch("layout_solver", "cpsat"),
    ):
        # counted_region fills the dict on exit, so read it after the block.
        with pass_counters.counted_region() as counts:
            torch.compile(fn, fullgraph=True)(*args)
    return dict(counts), sum(seen)


class TestFrontendWorkBounds(TestCase):
    """Bounds on the analysis work one compile does per graph operation.

    One bound per test method, over a compile cached for the class. Stacking
    bounds in one method is what made an earlier revision's verification hollow:
    the first assertion failed and the rest never ran.
    """

    #: shape -> (counter deltas, operations). Cold compiles are expensive.
    _measured: dict[str, tuple[dict[str, int], int]] = {}

    def _counts(self, shape: str) -> tuple[dict[str, int], int]:
        if shape not in self._measured:
            self._measured[shape] = _counted_compile(*_workload(shape))
        deltas, ops = self._measured[shape]
        self.assertGreater(
            ops,
            0,
            f"PRECONDITION: the pre-scheduling pipeline never ran for {shape}, "
            "so nothing was counted -- most likely a cache hit. Not a work "
            "regression.",
        )
        return deltas, ops

    @parametrize("shape", WORKLOADS)
    def test_memo_absorbs_repeat_asks(self, shape: str) -> None:
        """Misses stay near one per operation however often a pass asks."""
        deltas, ops = self._counts(shape)
        misses = deltas.get(READ_WRITES_MISSES, 0)
        requests = deltas.get(READ_WRITES_REQUESTS, 0)
        self.assertGreater(
            requests,
            0,
            f"PRECONDITION: no pass asked for a read/write set on {shape}, so "
            "the memo was never exercised. Not a work regression.",
        )
        self.assertLessEqual(
            misses / ops,
            MAX_MISSES_PER_OP,
            f"{shape}: the read-writes memo is no longer absorbing repeats -- "
            f"{misses} misses over {ops} operations ({misses / ops:.2f} per op) "
            f"against a bound of {MAX_MISSES_PER_OP}. A cold cache is 1.0 per "
            "operation, so a figure far above that means a pass is re-deriving "
            "rather than reusing.",
        )

    @parametrize("shape", WORKLOADS)
    def test_extractions_per_operation_are_bounded(self, shape: str) -> None:
        """Bound read/write-set extractions per lowered graph operation.

        For example, the normal matmul compile performs 559 extractions over
        four operations, giving 139.75 extractions/op. Repeated analysis across
        passes counts each time, including upstream calls. Memoization remains
        enabled during this test.

        Counts ``ComputedBuffer.get_read_writes`` calls only. Direct extraction
        in ``SchedulerNode._compute_attrs`` and other IR classes is not counted.
        """
        deltas, ops = self._counts(shape)
        extractions = deltas.get(READ_WRITES_EXTRACTIONS, 0)
        bound = MAX_EXTRACTIONS_PER_OP[shape]
        self.assertGreater(
            extractions,
            0,
            f"PRECONDITION: no read/write sets were extracted on {shape}. Not a "
            "work regression.",
        )
        self.assertLessEqual(
            extractions / ops,
            bound,
            f"{shape}: {extractions} read-writes extractions over {ops} "
            f"operations ({extractions / ops:.1f} per op) against a bound of "
            f"{bound}. Each costs a full index trace. The usual cause is a "
            "caller reaching past op_read_writes to upstream's uncached method, "
            "but the count also includes upstream's own calls, so a torch bump "
            "or a legitimately heavier pass can breach it too. Re-measure with "
            "_calibrate and move the bound if the new figure is the honest one.",
        )

    @parametrize("shape", WORKLOADS)
    def test_coordinate_construction_is_bounded(self, shape: str) -> None:
        """Device-coordinate constructions are counted, not asks, so their count
        is their cost. The cost-feature memo's hits are not constructions."""
        deltas, ops = self._counts(shape)
        coords = deltas.get(DEVICE_COORDINATES, 0)
        self.assertGreater(
            coords,
            0,
            f"PRECONDITION: no device coordinates were constructed on {shape}, "
            "so this graph does not exercise layout analysis. Not a work "
            "regression.",
        )
        self.assertLessEqual(
            coords / ops,
            MAX_DEVICE_COORDS_PER_OP,
            f"{shape}: coordinate construction reached {coords / ops:.1f} per "
            f"operation against a bound of {MAX_DEVICE_COORDS_PER_OP}. Only "
            "constructions are counted, so the count is the work. The usual "
            "cause is a caller of device_coordinates repeating work, or a "
            "cost-feature caller bypassing _read_device_coordinates.",
        )


def _calibrate() -> None:
    """Print each bounded counter per operation, for setting the bounds above.

    Not reachable as a flag on this file: ``common_utils`` parses ``sys.argv``
    at import and rejects anything it does not know. Drive it from outside::

        python3 -c "import sys; sys.argv=[sys.argv[0]]; \
            sys.path.insert(0, 'tests/inductor'); import torch, torch_spyre; \
            from test_frontend_work_bounds import _calibrate; _calibrate()"
    """
    keys = (
        READ_WRITES_MISSES,
        READ_WRITES_EXTRACTIONS,
        DEVICE_COORDINATES,
        READ_WRITES_REQUESTS,
        DEVICE_COORDINATES_REQUESTS,
    )
    # The two "requests" counters are told apart by their full names.
    labels = [k if k == DEVICE_COORDINATES_REQUESTS else k.split(".")[-1] for k in keys]
    head = " ".join(f"{label:>14}" for label in labels)
    print(f"{'workload':<20} {'ops':>5} {head}")
    for shape in WORKLOADS:
        deltas, ops = _counted_compile(*_workload(shape))
        per_op = " ".join(f"{deltas.get(k, 0) / ops:14.2f}" for k in keys)
        print(f"{shape:<20} {ops:5d} {per_op}")


instantiate_parametrized_tests(TestFrontendWorkBounds)


if __name__ == "__main__":
    run_tests()
