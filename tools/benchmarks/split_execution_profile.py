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

"""Profile device utilization: split execution (1) vs single-stream (0).

Read the caveats in split_execution_bench.py first: the device order is the
same in both modes, and in VF mode both route the same way, so the device mode
recorded in the output matters when attributing a difference.

Busy, idle and gap numbers are only device time when every kernel and memcpy
event carries ``args.timestamp_source == "calibrated"``. Events marked
"estimated (host completion, 1 ns/tick)" are host time; the run fails if any
appear. ``h2d_kernel_overlap_us`` is the intersection of the host-to-device
upload intervals with the kernel intervals, the direct measure of device-level
overlap.
"""

import argparse
import json
import math
import pathlib
import statistics
import sys
import tempfile
import time
from typing import Any

from split_execution_bench import (
    ALL_WORKLOADS,
    MODES,
    _run_child,
    check_outputs,
    child_environment,
    make_launch_inputs,
    mode_order,
    rotated_order,
    build_compiled,
    workload_components,
)

PROFILER_ENV = {
    "USE_SPYRE_PROFILER": "1",
    "FLEX_TIMESTAMP_CALIBRATION": "always",
    "FLEX_SKIP_TIMESTAMP_CALIBRATION": "0",
}


def _finite_complete_events(trace_events: list[dict]) -> list[dict]:
    out = []
    for ev in trace_events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        ts = ev.get("ts")
        if (
            isinstance(ts, (int, float))
            and not isinstance(ts, bool)
            and math.isfinite(ts)
        ):
            out.append(ev)
    return out


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _intersection_us(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> float:
    """Total length of the intersection of two interval sets (merged inside)."""
    a = _merge_intervals(a)
    b = _merge_intervals(b)
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _is_estimated(event: dict) -> bool:
    args = event.get("args")
    source = args.get("timestamp_source") if isinstance(args, dict) else None
    return isinstance(source, str) and source.startswith("estimated")


def _interval(event: dict) -> tuple[float, float]:
    return (event["ts"], event["ts"] + event.get("dur", 0))


def trace_metrics(trace_events: list[dict]) -> dict[str, Any]:
    """Extract utilization and timing metrics from Chrome trace events."""
    events = _finite_complete_events(trace_events)
    kernels = [e for e in events if e.get("cat") == "kernel"]
    memcpys = [e for e in events if e.get("cat") == "gpu_memcpy"]
    h2ds = [e for e in memcpys if "HtoD" in e.get("name", "")]
    host_spans = [
        e
        for e in events
        if e.get("name") == "launch::HostCompute" and e.get("cat") != "kernel"
    ]
    transfer_us = float(sum(e.get("dur", 0) for e in memcpys))
    estimated = sum(1 for e in [*kernels, *memcpys] if _is_estimated(e))
    h2d_overlap = _intersection_us(
        [_interval(e) for e in h2ds], [_interval(e) for e in kernels]
    )

    if not kernels:
        return {
            "num_kernels": 0,
            "kernel_busy_us": 0.0,
            "window_us": 0.0,
            "utilization": 0.0,
            "idle_us": 0.0,
            "max_gap_us": 0.0,
            "transfer_us": transfer_us,
            "h2d_kernel_overlap_us": 0.0,
            "host_compute_spans": len(host_spans),
            "estimated_events": estimated,
        }

    merged = _merge_intervals([_interval(e) for e in kernels])
    busy = sum(end - start for start, end in merged)
    window = merged[-1][1] - merged[0][0]
    gaps = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]
    return {
        "num_kernels": len(kernels),
        "kernel_busy_us": float(busy),
        "window_us": float(window),
        "utilization": busy / window if window > 0 else 1.0,
        "idle_us": float(window - busy),
        "max_gap_us": float(max(gaps)) if gaps else 0.0,
        "transfer_us": transfer_us,
        "h2d_kernel_overlap_us": float(h2d_overlap),
        "host_compute_spans": len(host_spans),
        "estimated_events": estimated,
    }


def _child_profile(
    components: list[dict[str, Any]], num_launches: int
) -> dict[str, Any]:
    """Profile back-to-back launches under torch.profiler in a child process."""
    import torch
    import torch._dynamo
    from torch.profiler import ProfilerActivity, profile
    from torch.testing._internal.common_utils import TemporaryFileName

    import torch_spyre  # noqa: F401
    from torch_spyre import _C

    torch._dynamo.reset()
    torch.manual_seed(0)
    device = torch.device("spyre")

    cpu_pairs, dev_pairs = make_launch_inputs(components, num_launches)
    compiled = [build_compiled(c["tile_size"]) for c in components]

    def launch(shift: int) -> list[Any]:
        outs: list[Any] = [None] * num_launches
        for i in rotated_order(num_launches, shift):
            outs[i] = compiled[i % len(compiled)](*dev_pairs[i])
        return outs

    # Compile every program once, then run a full untimed rep so the profiled
    # rep starts from a state where every output slot holds a previous result.
    for i in range(min(len(compiled), num_launches)):
        compiled[i % len(compiled)](*dev_pairs[i])
    launch(0)
    torch.accelerator.synchronize(device)

    with TemporaryFileName(mode="w+") as trace_path:
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
        ) as prof:
            # A different pair-to-position order than the untimed rep (n > 1).
            outs = launch(1)
            torch.accelerator.synchronize(device)
        prof.export_chrome_trace(trace_path)
        with open(trace_path) as f:
            trace_data = json.load(f)

    max_rel_err = check_outputs(outs, cpu_pairs)
    del outs

    result = trace_metrics(trace_data.get("traceEvents", []))
    result["tracker_enabled"] = _C.get_hazard_tracker_enabled()
    result["max_rel_err"] = max_rel_err
    result["stale_output_detection"] = num_launches > 1
    result["environment"] = child_environment()

    torch.accelerator.synchronize(device)
    return result


_METRIC_KEYS = (
    "kernel_busy_us",
    "window_us",
    "utilization",
    "idle_us",
    "max_gap_us",
    "transfer_us",
    "h2d_kernel_overlap_us",
    "host_compute_spans",
)


def _aggregate(rounds: list[dict[str, Any]]) -> dict[str, float]:
    return {key: statistics.median(r[key] for r in rounds) for key in _METRIC_KEYS}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--workload",
        action="append",
        choices=ALL_WORKLOADS,
        help="workload(s) to run (default: all)",
    )
    parser.add_argument("--launches", type=int, default=12, help="launches profiled")
    parser.add_argument(
        "--rounds",
        type=int,
        default=4,
        help="interleaved on/off child pairs; the order alternates (ABBA)",
    )
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds/child")
    parser.add_argument("--json", type=pathlib.Path, help="write results to JSON")
    ns = parser.parse_args()

    if ns.launches < 2:
        parser.error("--launches must be >= 2 (gaps need two kernels)")
    if ns.rounds < 1:
        parser.error("--rounds must be >= 1")

    workloads = ns.workload or ALL_WORKLOADS
    results: dict[str, Any] = {
        "launches": ns.launches,
        "rounds": ns.rounds,
        "environment": None,
        "workloads": {},
    }

    with tempfile.TemporaryDirectory(prefix="spyre_profile_cache_") as cache:
        for wl in workloads:
            components = workload_components(wl)
            per_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in MODES}
            for rnd in range(ns.rounds):
                for mode, flag in mode_order(rnd):
                    print(
                        f"[{wl}] round {rnd + 1}/{ns.rounds} {mode}...",
                        file=sys.stderr,
                        flush=True,
                    )
                    env = {
                        "TORCHINDUCTOR_CACHE_DIR": cache,
                        "SPYRE_NUM_CPUS": "1",
                        "SPYRE_HAZARD_TRACKER": flag,
                        **PROFILER_ENV,
                    }
                    out = _run_child(
                        env,
                        _child_profile,
                        (components, ns.launches),
                        ns.timeout,
                    )
                    if out["tracker_enabled"] != (flag == "1"):
                        raise RuntimeError(
                            f"{wl}/{mode}: tracker flag not applied "
                            f"(runtime reports {out['tracker_enabled']})"
                        )
                    if out["num_kernels"] == 0:
                        raise RuntimeError(
                            f"{wl}/{mode}: no kernel events in the trace "
                            "(check the build has the profiler and "
                            "USE_SPYRE_PROFILER=1)"
                        )
                    if out["estimated_events"]:
                        raise RuntimeError(
                            f"{wl}/{mode}: {out['estimated_events']} kernel/memcpy "
                            "events have estimated (host) timestamps, so busy, "
                            "idle and gap numbers would be host time; check "
                            "FLEX_TIMESTAMP_CALIBRATION"
                        )
                    if results["environment"] is None:
                        results["environment"] = out["environment"]
                    per_mode[mode].append(out)
                    time.sleep(0.5)

            results["workloads"][wl] = {
                "components": components,
                "summary": {mode: _aggregate(r) for mode, r in per_mode.items()},
                "max_rel_err": max(
                    r["max_rel_err"] for rs in per_mode.values() for r in rs
                ),
                "rounds": per_mode,
            }

    env_info = results["environment"]
    print(
        f"\ndevice_mode={env_info['device_mode']} torch={env_info['torch']} "
        f"torch_spyre={env_info['torch_spyre']} "
        f"SPYRE_NUM_CPUS={env_info['env']['SPYRE_NUM_CPUS']} "
        f"torch_threads={env_info['torch_num_threads']}"
    )
    print(f"launches={ns.launches} rounds={ns.rounds} (median across rounds)")
    print(
        f"{'workload':<10} {'mode':<12} {'util':>7} {'busy_ms':>9} {'window_ms':>10} "
        f"{'idle_ms':>8} {'maxgap_ms':>10} {'xfer_ms':>8} {'h2d_k_ms':>9} "
        f"{'hc_spans':>8}"
    )
    for wl, r in results["workloads"].items():
        for mode, s in r["summary"].items():
            print(
                f"{wl:<10} {mode:<12} {s['utilization']:>7.1%} "
                f"{s['kernel_busy_us'] / 1000:>9.3f} {s['window_us'] / 1000:>10.3f} "
                f"{s['idle_us'] / 1000:>8.3f} {s['max_gap_us'] / 1000:>10.3f} "
                f"{s['transfer_us'] / 1000:>8.3f} "
                f"{s['h2d_kernel_overlap_us'] / 1000:>9.3f} "
                f"{s['host_compute_spans']:>8.0f}"
            )

    if ns.json:
        ns.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
