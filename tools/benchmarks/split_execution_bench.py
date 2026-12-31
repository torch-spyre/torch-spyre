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

"""Benchmark split execution (SPYRE_HAZARD_TRACKER=1) vs single-stream (0).

What this measures. Each workload re-launches one program (``mm_alt``
alternates two), and every launch of a program writes its correction into the
same device region. The device order is therefore the same in both modes
(tests/profiler/test_split_execution_trace.py: the WAR edge keeps upload k+1
after kernel k, and HostCompute runs ahead of the kernel with the tracker off
too, because it runs inline on the caller). Tracker ON vs OFF measures the
cost of enforcing that order, not host/device overlap.

Where corrections are batched into the compute launch (VF), both modes route
the same way, so a result cannot be attributed without the device mode. The
output records it (``environment.device_mode``, from FLEX_DEVICE) with the
versions and settings that change results.

Not covered (issue #2890): a Signal+Wait micro-benchmark, a backpressure K
sweep (``--launches`` is the number of launches enqueued before a sync, not
K), and a single-stream fallback overhead baseline. ``tensor_pool_delta_mib``
is the drop in free memory of the Tensor region with every output alive, about
launches x output bytes in both modes. It is not a backpressure footprint:
correction space lives in the Program allocation and host staging, outside it.

Every run checks the last timed rep against an fp32 CPU reference, after
rotating which pair is launched in which position every rep. A launch that
never wrote would otherwise read back the previous rep's bytes.
"""

import argparse
import json
import multiprocessing
import pathlib
import statistics
import sys
import tempfile
import time
import traceback
from typing import Any

WORKLOADS: dict[str, tuple[int, int, int]] = {
    "mm_large": (1024, 8192, 1024),
    "mm_small": (256, 1024, 256),
    "mm_tiled": (1024, 1024, 1024),
}

TILE_SIZES: dict[str, int] = {"mm_tiled": 256}

# Workloads that alternate launches between two programs: launch i runs the
# program of component i % len(components).
ALTERNATING: dict[str, tuple[str, ...]] = {"mm_alt": ("mm_large", "mm_tiled")}

ALL_WORKLOADS: list[str] = sorted([*WORKLOADS, *ALTERNATING])

MODES = {"tracker_on": "1", "tracker_off": "0"}

# Relative Frobenius error bound, the same one tests/test_split_execution.py uses.
REL_ERR_LIMIT = 1e-2

# Settings that change results; recorded in the output (see pinning.md).
RECORDED_ENV = (
    "FLEX_DEVICE",
    "SENCORES",
    "AIU_WORLD_SIZE",
    "SPYRE_DEVICES",
    "SPYRE_NUM_CPUS",
    "SPYRE_HAZARD_TRACKER",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "USE_SPYRE_PROFILER",
    "FLEX_TIMESTAMP_CALIBRATION",
    "FLEX_SKIP_TIMESTAMP_CALIBRATION",
)


def workload_components(name: str) -> list[dict[str, Any]]:
    """The programs a workload launches, in launch-alternation order."""
    return [
        {
            "workload": part,
            "shape_mkn": list(WORKLOADS[part]),
            "tile_size": TILE_SIZES.get(part),
        }
        for part in ALTERNATING.get(name, (name,))
    ]


def rotated_order(num_launches: int, shift: int) -> list[int]:
    """Pair index launched at each position, rotated by ``shift``.

    Consecutive shifts put every pair in a different position, so a launch that
    never wrote cannot pass by reading the previous rep's bytes (n > 1).
    """
    if num_launches < 1:
        return []
    s = shift % num_launches
    return [*range(s, num_launches), *range(s)]


def mode_order(rnd: int) -> list[tuple[str, str]]:
    """Mode order for a round: ABBA, so neither mode is always run first."""
    items = list(MODES.items())
    return items if rnd % 2 == 0 else items[::-1]


def paired_ratios(per_round_median_ms: list[dict[str, float]]) -> dict[str, Any]:
    """on/off ratio of the per-round medians, with its spread."""
    ratios = [r["tracker_on"] / r["tracker_off"] for r in per_round_median_ms]
    return {
        "per_round": ratios,
        "median": statistics.median(ratios),
        "min": min(ratios),
        "max": max(ratios),
    }


def build_compiled(tile_size: int | None) -> Any:
    """Return compiled mm or tiled_mm with for_each_tile.

    dynamic=False keeps two programs of different shapes in one process from
    being recompiled as one dynamic-shape program.
    """
    import torch

    if tile_size is None:
        return torch.compile(torch.mm, backend="inductor", dynamic=False)

    from torch_spyre._inductor.wsr.for_each_tile import for_each_tile

    def tiled_mm(x: Any, y: Any) -> Any:
        def body(_: Any, ops: Any) -> Any:
            x_tile, y_whole = ops
            return None, x_tile @ y_whole

        _, out = for_each_tile(
            body, (x, y), dims=(0, None), tile_size=tile_size, out_dim=0
        )
        return out

    return torch.compile(tiled_mm, backend="inductor", fullgraph=True, dynamic=False)


def child_environment() -> dict[str, Any]:
    """Versions and settings that change results; call inside a child."""
    import os
    import platform

    import torch

    try:
        from torch_spyre._version import __version__ as spyre_version
    except ImportError:
        spyre_version = "unknown"

    affinity = getattr(os, "sched_getaffinity", None)
    return {
        "device_mode": os.environ.get("FLEX_DEVICE") or "unset",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_spyre": spyre_version,
        "torch_num_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity_count": len(affinity(0)) if affinity else None,
        "env": {k: os.environ.get(k) for k in RECORDED_ENV},
    }


def make_launch_inputs(components: list[dict[str, Any]], num_launches: int) -> tuple:
    """CPU and Spyre operand pairs; launch i uses component i % len(components)."""
    import torch

    device = torch.device("spyre")
    cpu_pairs = []
    for i in range(num_launches):
        m, k, n = components[i % len(components)]["shape_mkn"]
        cpu_pairs.append(
            (
                torch.randn(m, k, dtype=torch.float16),
                torch.randn(k, n, dtype=torch.float16),
            )
        )
    dev_pairs = [(a.to(device), b.to(device)) for a, b in cpu_pairs]
    return cpu_pairs, dev_pairs


def check_outputs(outs: list[Any], cpu_pairs: list[tuple[Any, Any]]) -> float:
    """Compare each output with an fp32 CPU reference; return the worst error.

    Raises if any relative Frobenius error is not below REL_ERR_LIMIT (NaN
    fails too). ``outs[i]`` must be the output of ``cpu_pairs[i]``.
    """
    import torch

    worst = 0.0
    for idx, (out, (a, b)) in enumerate(zip(outs, cpu_pairs)):
        ref = a.float() @ b.float()
        got = out.cpu().float()
        err = (torch.linalg.norm(got - ref) / torch.linalg.norm(ref)).item()
        if not err < REL_ERR_LIMIT:
            raise RuntimeError(
                f"pair {idx}: relative Frobenius error {err:.4e} is not below "
                f"{REL_ERR_LIMIT:g} against the fp32 CPU reference"
            )
        worst = max(worst, err)
    return worst


def _child_bench(
    components: list[dict[str, Any]],
    num_launches: int,
    reps: int,
    warmup: int,
) -> dict[str, Any]:
    """Measure per-launch latency (ms) and Tensor-pool delta in a child process."""
    import torch
    import torch._dynamo

    import torch_spyre  # noqa: F401
    from torch_spyre import _C

    torch._dynamo.reset()
    torch.manual_seed(0)
    device = torch.device("spyre")

    cpu_pairs, dev_pairs = make_launch_inputs(components, num_launches)
    compiled = [build_compiled(c["tile_size"]) for c in components]

    def fn_for(i: int) -> Any:
        return compiled[i % len(compiled)]

    pool_bytes: list[int] = []

    def run_once(rep: int, verify: bool) -> tuple[float, float | None]:
        order = rotated_order(num_launches, rep)
        torch.accelerator.synchronize(device)
        free_before, _ = torch.accelerator.get_memory_info("spyre")
        t0 = time.perf_counter()
        outs: list[Any] = [None] * num_launches
        for i in order:
            outs[i] = fn_for(i)(*dev_pairs[i])
        torch.accelerator.synchronize(device)
        elapsed = time.perf_counter() - t0
        free_after, _ = torch.accelerator.get_memory_info("spyre")
        pool_bytes.append(free_before - free_after)
        err = check_outputs(outs, cpu_pairs) if verify else None
        del outs
        return elapsed * 1000.0 / num_launches, err

    # Compile every program once, untimed. Compile cost stays out of the samples.
    for i in range(min(len(compiled), num_launches)):
        fn_for(i)(*dev_pairs[i])
    rep = 0
    for _ in range(warmup):
        run_once(rep, verify=False)
        rep += 1
    pool_bytes.clear()
    samples: list[float] = []
    max_rel_err: float | None = None
    for j in range(reps):
        ms, err = run_once(rep, verify=(j == reps - 1))
        samples.append(ms)
        max_rel_err = err
        rep += 1

    torch.accelerator.synchronize(device)
    return {
        "tracker_enabled": _C.get_hazard_tracker_enabled(),
        "per_launch_ms": samples,
        "tensor_pool_delta_mib": statistics.median(pool_bytes) / 2**20,
        "max_rel_err": max_rel_err,
        # With one launch every rep uses the same position, so a launch that
        # never wrote could still read back the previous rep's bytes.
        "stale_output_detection": num_launches > 1,
        "environment": child_environment(),
    }


def _child_wrapper(env: dict[str, str], target: Any, args: tuple, conn: Any) -> None:
    import os

    try:
        os.environ.update(env)
        result = target(*args)
        conn.send((True, result))
    except BaseException as e:  # noqa: BLE001
        conn.send((False, f"{e}\n{traceback.format_exc()}"))
    finally:
        conn.close()
        # Skip the slow C++ telemetry/driver static destructors at interpreter
        # exit. The result is already sent. BaseException is caught above, so
        # KeyboardInterrupt and SystemExit are reported, not swallowed here.
        os._exit(0)


def _run_child(
    env: dict[str, str], target: Any, args: tuple, timeout: float
) -> dict[str, Any]:
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child_wrapper, args=(env, target, args, child_conn))
    p.start()
    child_conn.close()

    ok: bool | None = None
    payload: Any = None
    if parent_conn.poll(timeout):
        try:
            ok, payload = parent_conn.recv()
        except EOFError:
            pass

    p.join(timeout=10.0)
    if p.is_alive():
        p.terminate()
        p.join()
        if ok is None:
            raise TimeoutError(f"child timed out after {timeout}s")

    parent_conn.close()

    if ok is not True:
        raise RuntimeError(f"child failed (exitcode={p.exitcode}):\n{payload}")
    return payload


def _summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "n": float(len(samples)),
    }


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
    parser.add_argument(
        "--launches",
        type=int,
        nargs="+",
        default=[12],
        help="launches enqueued before each sync (queue depth, not backpressure K)",
    )
    parser.add_argument("--reps", type=int, default=5, help="timed reps per child")
    parser.add_argument("--warmup", type=int, default=2, help="untimed reps per child")
    parser.add_argument(
        "--rounds",
        type=int,
        default=4,
        help="interleaved on/off child pairs; the order alternates (ABBA), "
        "so use an even number to balance it",
    )
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds/child")
    parser.add_argument("--json", type=pathlib.Path, help="write results to JSON")
    ns = parser.parse_args()

    if any(n < 1 for n in ns.launches):
        parser.error("--launches values must be >= 1")
    for name in ("reps", "rounds"):
        if getattr(ns, name) < 1:
            parser.error(f"--{name} must be >= 1")
    if ns.warmup < 0:
        parser.error("--warmup must be >= 0")
    if ns.rounds % 2:
        print(
            "warning: odd --rounds leaves one mode run first more often",
            file=sys.stderr,
        )

    workloads = ns.workload or ALL_WORKLOADS
    results: dict[str, Any] = {
        "reps": ns.reps,
        "warmup": ns.warmup,
        "rounds": ns.rounds,
        "environment": None,
        "runs": [],
    }

    # One compile cache for every child, so only the first child compiles.
    # Each child also compiles and warms up before its timed reps, so the
    # compile cost is not in the samples.
    with tempfile.TemporaryDirectory(prefix="spyre_bench_cache_") as cache:
        for wl in workloads:
            components = workload_components(wl)
            for depth in ns.launches:
                samples: dict[str, list[float]] = {mode: [] for mode in MODES}
                pool: dict[str, list[float]] = {mode: [] for mode in MODES}
                rounds: list[dict[str, Any]] = []
                worst_err = 0.0
                for rnd in range(ns.rounds):
                    order = mode_order(rnd)
                    round_median: dict[str, float] = {}
                    for mode, flag in order:
                        print(
                            f"[{wl} x{depth}] round {rnd + 1}/{ns.rounds} {mode}...",
                            file=sys.stderr,
                            flush=True,
                        )
                        env = {
                            "TORCHINDUCTOR_CACHE_DIR": cache,
                            "SPYRE_NUM_CPUS": "1",
                            "SPYRE_HAZARD_TRACKER": flag,
                        }
                        out = _run_child(
                            env,
                            _child_bench,
                            (components, depth, ns.reps, ns.warmup),
                            ns.timeout,
                        )
                        if out["tracker_enabled"] != (flag == "1"):
                            raise RuntimeError(
                                f"{wl}/{mode}: tracker flag not applied "
                                f"(runtime reports {out['tracker_enabled']})"
                            )
                        if results["environment"] is None:
                            results["environment"] = out["environment"]
                        samples[mode].extend(out["per_launch_ms"])
                        pool[mode].append(out["tensor_pool_delta_mib"])
                        round_median[mode] = statistics.median(out["per_launch_ms"])
                        worst_err = max(worst_err, out["max_rel_err"])
                        time.sleep(0.5)
                    rounds.append(
                        {
                            "order": [mode for mode, _ in order],
                            "median_ms": round_median,
                        }
                    )

                summary = {mode: _summarize(s) for mode, s in samples.items()}
                for mode in MODES:
                    summary[mode]["tensor_pool_delta_mib"] = statistics.median(
                        pool[mode]
                    )
                paired = paired_ratios([r["median_ms"] for r in rounds])
                results["runs"].append(
                    {
                        "workload": wl,
                        "components": components,
                        "launches": depth,
                        "summary": summary,
                        "on_over_off_median": (
                            summary["tracker_on"]["median_ms"]
                            / summary["tracker_off"]["median_ms"]
                        ),
                        "paired_on_over_off": paired,
                        "rounds": rounds,
                        "max_rel_err": worst_err,
                        "samples": samples,
                    }
                )

    env_info = results["environment"]
    print(
        f"\ndevice_mode={env_info['device_mode']} torch={env_info['torch']} "
        f"torch_spyre={env_info['torch_spyre']} "
        f"SPYRE_NUM_CPUS={env_info['env']['SPYRE_NUM_CPUS']} "
        f"torch_threads={env_info['torch_num_threads']}"
    )
    print(
        f"reps={ns.reps} rounds={ns.rounds} (ms per launch; pool = Tensor-region "
        "free-memory delta, MiB, not a backpressure footprint)"
    )
    print(
        f"{'workload':<10} {'depth':>5} {'mode':<12} {'median':>9} {'min':>9} "
        f"{'max':>9} {'stdev':>9} {'pool_MiB':>9}"
    )
    for r in results["runs"]:
        for mode, s in r["summary"].items():
            print(
                f"{r['workload']:<10} {r['launches']:>5} {mode:<12} "
                f"{s['median_ms']:>9.3f} {s['min_ms']:>9.3f} {s['max_ms']:>9.3f} "
                f"{s['stdev_ms']:>9.3f} {s['tensor_pool_delta_mib']:>9.1f}"
            )
        p = r["paired_on_over_off"]
        per_round = " ".join(f"{x:.3f}" for x in p["per_round"])
        print(
            f"{r['workload']:<10} {r['launches']:>5} on/off pooled-median ratio: "
            f"{r['on_over_off_median']:.3f}; paired per-round: {per_round} "
            f"(median {p['median']:.3f}, range {p['min']:.3f}-{p['max']:.3f}); "
            f"max rel err {r['max_rel_err']:.2e}"
        )

    if ns.json:
        ns.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
