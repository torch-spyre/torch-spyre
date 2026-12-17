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

"""Tests for the pure functions in tools/benchmarks/split_execution_{bench,profile}.py.

The scripts are loaded by path since ``tools/`` is not a package. The profile
script imports ``split_execution_bench`` as a sibling module, so
``tools/benchmarks`` is put on ``sys.path`` while it loads and removed again.
Neither script imports torch or opens a device at module level, so these tests
need no card.
"""

import importlib.util
import math
import os
import sys

import pytest

_BENCH_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tools",
    "benchmarks",
)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_BENCH_DIR, f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_both():
    sys.path.insert(0, _BENCH_DIR)
    try:
        # The profile script does `from split_execution_bench import ...`, so
        # the bench module must be registered under that name first.
        bench = _load("split_execution_bench")
        profile = _load("split_execution_profile")
    finally:
        sys.path.remove(_BENCH_DIR)
    return bench, profile


bench, profile = _load_both()


def _kernel(ts, dur, source="calibrated"):
    return {
        "ph": "X",
        "cat": "kernel",
        "name": "k",
        "ts": ts,
        "dur": dur,
        "args": {"timestamp_source": source},
    }


def _memcpy(ts, dur, name="Memcpy HtoD", source="calibrated"):
    return {
        "ph": "X",
        "cat": "gpu_memcpy",
        "name": name,
        "ts": ts,
        "dur": dur,
        "args": {"timestamp_source": source},
    }


class TestMergeIntervals:
    def test_empty(self):
        assert profile._merge_intervals([]) == []

    def test_sorts_and_merges_overlap_and_touching(self):
        got = profile._merge_intervals([(5, 8), (0, 2), (1, 3), (3, 4)])
        assert got == [(0, 4), (5, 8)]

    def test_contained_interval(self):
        assert profile._merge_intervals([(0, 10), (2, 3)]) == [(0, 10)]


class TestIntersection:
    def test_disjoint(self):
        assert profile._intersection_us([(0, 1)], [(2, 3)]) == 0.0

    def test_partial_and_full(self):
        assert profile._intersection_us([(0, 4)], [(2, 6)]) == 2.0
        assert profile._intersection_us([(0, 10)], [(2, 3), (5, 7)]) == 3.0

    def test_unmerged_inputs_are_not_double_counted(self):
        assert profile._intersection_us([(0, 4), (2, 6)], [(0, 6)]) == 6.0

    def test_empty(self):
        assert profile._intersection_us([], [(0, 1)]) == 0.0


class TestFiniteCompleteEvents:
    def test_filters_non_complete_and_bad_ts(self):
        events = [
            {"ph": "X", "ts": 1.0},
            {"ph": "B", "ts": 2.0},
            {"ph": "X", "ts": float("nan")},
            {"ph": "X", "ts": float("inf")},
            {"ph": "X", "ts": True},
            {"ph": "X", "ts": "3"},
            {"ph": "X"},
            "not a dict",
        ]
        assert profile._finite_complete_events(events) == [{"ph": "X", "ts": 1.0}]


class TestTraceMetrics:
    def test_no_kernels(self):
        m = profile.trace_metrics([_memcpy(0, 5)])
        assert m["num_kernels"] == 0
        assert m["utilization"] == 0.0
        assert m["transfer_us"] == 5.0
        assert m["h2d_kernel_overlap_us"] == 0.0

    def test_busy_window_gap_utilization(self):
        # Kernels [0,10] and [20,30]: busy 20, window 30, one gap of 10.
        m = profile.trace_metrics([_kernel(0, 10), _kernel(20, 10)])
        assert m["num_kernels"] == 2
        assert m["kernel_busy_us"] == 20.0
        assert m["window_us"] == 30.0
        assert m["idle_us"] == 10.0
        assert m["max_gap_us"] == 10.0
        assert m["utilization"] == pytest.approx(20 / 30)

    def test_overlapping_kernels_count_busy_once(self):
        m = profile.trace_metrics([_kernel(0, 10), _kernel(5, 10)])
        assert m["kernel_busy_us"] == 15.0
        assert m["window_us"] == 15.0
        assert m["max_gap_us"] == 0.0
        assert m["utilization"] == 1.0

    def test_h2d_kernel_overlap_counts_only_htod(self):
        events = [
            _kernel(10, 10),
            _memcpy(5, 10),  # HtoD [5,15] overlaps kernel [10,20] by 5
            _memcpy(12, 4, name="Memcpy DtoH"),  # not an upload
        ]
        m = profile.trace_metrics(events)
        assert m["h2d_kernel_overlap_us"] == 5.0
        assert m["transfer_us"] == 14.0

    def test_estimated_timestamps_are_counted(self):
        events = [
            _kernel(0, 10, source="estimated (host completion, 1 ns/tick)"),
            _kernel(20, 10),
            _memcpy(0, 1, source="estimated (host completion, 1 ns/tick)"),
            _memcpy(2, 1),
        ]
        assert profile.trace_metrics(events)["estimated_events"] == 2

    def test_missing_args_is_not_estimated(self):
        ev = {"ph": "X", "cat": "kernel", "ts": 0, "dur": 1}
        assert profile.trace_metrics([ev])["estimated_events"] == 0

    def test_host_compute_spans(self):
        events = [
            _kernel(0, 1),
            {"ph": "X", "name": "launch::HostCompute", "cat": "cpu_op", "ts": 0},
            {"ph": "X", "name": "launch::HostCompute", "cat": "kernel", "ts": 0},
        ]
        assert profile.trace_metrics(events)["host_compute_spans"] == 1

    def test_zero_window_utilization(self):
        assert profile.trace_metrics([_kernel(0, 0)])["utilization"] == 1.0

    def test_values_are_finite(self):
        m = profile.trace_metrics([_kernel(0, 10), _kernel(20, 10)])
        assert all(math.isfinite(v) for v in m.values())


class TestRotatedOrder:
    def test_is_a_permutation_for_every_shift(self):
        for n in (1, 2, 5, 12):
            for shift in range(3 * n):
                assert sorted(bench.rotated_order(n, shift)) == list(range(n))

    def test_shift_zero_is_identity(self):
        assert bench.rotated_order(4, 0) == [0, 1, 2, 3]

    def test_consecutive_shifts_move_every_pair(self):
        n = 6
        for shift in range(n):
            a = bench.rotated_order(n, shift)
            b = bench.rotated_order(n, shift + 1)
            assert all(x != y for x, y in zip(a, b))

    def test_empty(self):
        assert bench.rotated_order(0, 3) == []


class TestModeOrder:
    def test_alternates_and_covers_both_modes(self):
        first = [bench.mode_order(r)[0][0] for r in range(4)]
        assert first == ["tracker_on", "tracker_off", "tracker_on", "tracker_off"]
        for r in range(4):
            assert sorted(m for m, _ in bench.mode_order(r)) == sorted(bench.MODES)

    def test_flags_stay_with_their_mode(self):
        for r in range(2):
            for mode, flag in bench.mode_order(r):
                assert flag == bench.MODES[mode]


class TestPairedRatios:
    def test_ratio_median_and_range(self):
        rounds = [
            {"tracker_on": 9.0, "tracker_off": 10.0},
            {"tracker_on": 11.0, "tracker_off": 10.0},
            {"tracker_on": 10.0, "tracker_off": 10.0},
        ]
        got = bench.paired_ratios(rounds)
        assert got["per_round"] == pytest.approx([0.9, 1.1, 1.0])
        assert got["median"] == pytest.approx(1.0)
        assert got["min"] == pytest.approx(0.9)
        assert got["max"] == pytest.approx(1.1)


class TestWorkloadComponents:
    def test_single_program(self):
        (c,) = bench.workload_components("mm_tiled")
        assert c["shape_mkn"] == list(bench.WORKLOADS["mm_tiled"])
        assert c["tile_size"] == bench.TILE_SIZES["mm_tiled"]

    def test_alternating_workload_has_two_distinct_programs(self):
        comps = bench.workload_components("mm_alt")
        assert [c["workload"] for c in comps] == ["mm_large", "mm_tiled"]
        assert comps[0]["tile_size"] is None
        assert comps[1]["tile_size"] == bench.TILE_SIZES["mm_tiled"]

    def test_all_workloads_listed(self):
        assert "mm_alt" in bench.ALL_WORKLOADS
        assert set(bench.WORKLOADS) <= set(bench.ALL_WORKLOADS)
