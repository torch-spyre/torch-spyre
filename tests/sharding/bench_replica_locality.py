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

"""Standalone checks for per-core and per-HBM-group replicas (#7011).

Not collected by pytest (no ``test_`` prefix): run it by hand, in a process
that can admit sharded allocations. Two subcommands:

``smoke``
    ``to_sharded(x, Replicate(), locality=...)``, per-copy readback, and a
    compiled ``add`` and ``mm`` against an unsharded reference, for the
    unified, ``hbm_group`` and ``core`` replicas. Exits non-zero on the first
    mismatch. Unlike ``pytest tests/sharding``, which promotes ``FLEX_DEVICE=VF``
    to the emulator, this runs in the mode you start it in::

        FLEX_DEVICE=VF SENCORES=8 python3 tests/sharding/bench_replica_locality.py smoke
        FLEX_DEVICE=EMUL1p5 SENCORES=8 python3 tests/sharding/bench_replica_locality.py smoke

``timing``
    One cell of the locality comparison, in this process: the compiled ``mm``
    (or ``add``) with the replicated operand unified, ``hbm_group`` or
    ``core``. It checks the result, then times ``--reps`` launches, each ended
    by ``torch.spyre.synchronize()`` (no ``.cpu()`` readback in the timed
    region), and prints one ``RESULT {json}`` line with the placement of the
    copies. Placement and cache state depend on what the process allocated
    before, so one process times one cell; use ``compare`` to run many.

``compare``
    Runs ``timing`` cells in fresh processes, ``--rounds`` times, with the
    order of ``unified``, ``hbm_group``, ``core`` and a ``control`` (a second
    ``unified``) rotated and reversed between rounds, so position in the
    session and drift cancel. Ratios are paired within a round. The control's
    deviation from ``unified`` is the noise floor: ``core`` only beats
    ``hbm_group`` if the paired ratio is below ``1 - max(3%, noise)`` in all
    but at most one round. ``mm`` reads the whole replicated weight on every
    core, so it is the operand that can show locality; ``add`` reads a small
    bias and is the small-operand control (expect ~1.0x). Only a device
    speaks to the locality claim: on ``EMUL1p5`` or a VF the numbers are a
    sanity check, not evidence::

        SENCORES=8  python3 tests/sharding/bench_replica_locality.py compare --out r8.json
        SENCORES=16 python3 tests/sharding/bench_replica_locality.py compare --out r16.json

``copy``
    Time of ``copy_`` from the CPU into a replica of each locality, and the
    peak host memory it adds (``ru_maxrss``). A localized replica writes
    every copy from one synchronize, so staging for several copies can be
    live at once; this shows how much::

        FLEX_DEVICE=EMUL1p5 SENCORES=16 python3 tests/sharding/bench_replica_locality.py copy
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import torch
from torch.distributed.tensor import Replicate, Shard

LOCALITIES = ("unified", "hbm_group", "core")


def _num_shards() -> int:
    n = int(os.environ.get("SENCORES", "0") or 0)
    if n not in (8, 16):
        raise SystemExit(
            f"SENCORES must be 8 or 16 (sharded allocations); got {n!r}. "
            "Start the process with e.g. FLEX_DEVICE=EMUL1p5 SENCORES=8"
        )
    return n


def _replicate(cpu: torch.Tensor, locality: str) -> torch.Tensor:
    if locality == "unified":
        return torch.spyre.to_sharded(cpu, Replicate())
    return torch.spyre.to_sharded(cpu, Replicate(), locality=locality)


def _small_ints(shape, seed: int, bound: int = 3) -> torch.Tensor:
    # Integers in [-bound, bound]: mm sums stay exact in fp16 when short.
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-bound, bound + 1, shape, generator=generator).to(
        torch.float16
    )


def _fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def _check_copies(replica: torch.Tensor, cpu: torch.Tensor, locality: str) -> int:
    """Every copy of ``replica`` reads back as ``cpu``; returns the copy count."""
    from torch_spyre import _C

    info = torch.spyre.replication_info(replica)
    if locality == "unified":
        copies = [replica.cpu()]
    else:
        copies = [_C._spyre_replica_to_cpu(replica, k) for k in range(info.num_copies)]
    if len(copies) != info.num_copies:
        _fail(f"{locality}: read {len(copies)} copies, receipt says {info.num_copies}")
    for k, copy in enumerate(copies):
        if not torch.equal(copy, cpu):
            _fail(f"{locality}: copy {k} does not match the source")
    return info.num_copies


def _check_readback(cpu: torch.Tensor, locality: str) -> None:
    """Every copy of a localized replica reads back as the source."""
    replica = _replicate(cpu, locality)
    if not torch.spyre.is_replicated(replica):
        _fail(f"{locality}: is_replicated is False")
    info = torch.spyre.replication_info(replica)
    if info.locality.value != locality:
        _fail(f"{locality}: receipt locality is {info.locality.value}")
    _check_copies(replica, cpu, locality)
    print(f"  readback  {locality:<10} {info.num_copies} copies match")


def _run_add(n: int, locality: str):
    a_cpu = _small_ints((4 * n, 64), seed=1)
    bias_cpu = _small_ints((64,), seed=2)
    a = torch.spyre.to_sharded(a_cpu, Shard(0), num_shards=n)
    bias = _replicate(bias_cpu, locality)
    add = torch.compile(lambda x, b: x + b, dynamic=False)
    return add, (a, bias), a_cpu + bias_cpu


def _run_mm(n: int, locality: str):
    x_cpu = _small_ints((64 * n, 64), seed=3)
    w_cpu = _small_ints((64, 64), seed=4)
    x = torch.spyre.to_sharded(x_cpu, Shard(0), num_shards=n)
    w = _replicate(w_cpu, locality)
    mm = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)
    return mm, (x, w), torch.mm(x_cpu, w_cpu)


def smoke() -> int:
    n = _num_shards()
    mode = os.environ.get("FLEX_DEVICE", "")
    print(f"smoke: FLEX_DEVICE={mode!r} SENCORES={n}")
    for locality in LOCALITIES:
        _check_readback(_small_ints((4, 64), seed=5), locality)
    for name, build in (("add", _run_add), ("mm", _run_mm)):
        for locality in LOCALITIES:
            torch._dynamo.reset()
            fn, args, expected = build(n, locality)
            got = fn(*args).cpu()
            if not torch.equal(got, expected):
                _fail(f"compiled {name} with a {locality} replica is wrong")
            print(f"  compiled  {name:<4} {locality:<10} matches the CPU result")
    print("smoke: OK")
    return 0


_RESULT_PREFIX = "RESULT "
# A cell that reads the replicated operand on every core: the control repeats
# ``unified`` to measure run-to-run noise.
CELLS = (*LOCALITIES, "control")
_MIN_MARGIN = 0.03
_MAX_MARGIN = 0.10


def _timing_case(args, n: int, locality: str):
    """(fn, call args, replicated operand, rows to check, expected rows)."""
    if args.op == "mm":
        # Integers in [-1, 1]: a K-long dot product has a standard deviation
        # of about 0.67 * sqrt(K), so partial sums stay below 1024 and the
        # device's 16-bit accumulation is exact (with [-3, 3] a K = 4096 sum
        # reaches ~1100 and rounds by 2).
        x_cpu = _small_ints((args.rows_per_core * n, args.k), seed=3, bound=1)
        w_cpu = _small_ints((args.k, args.n), seed=4, bound=1)
        x = torch.spyre.to_sharded(x_cpu, Shard(0), num_shards=n)
        replica = _replicate(w_cpu, locality)
        fn = torch.compile(lambda a, b: torch.mm(a, b), dynamic=False)
        rows = _check_rows(n, args.rows_per_core)
        return fn, (x, replica), replica, rows, x_cpu[rows].float() @ w_cpu.float()
    a_cpu = _small_ints((args.rows_per_core * n, args.n), seed=1)
    bias_cpu = _small_ints((args.n,), seed=2)
    a = torch.spyre.to_sharded(a_cpu, Shard(0), num_shards=n)
    replica = _replicate(bias_cpu, locality)
    fn = torch.compile(lambda x, b: x + b, dynamic=False)
    rows = _check_rows(n, args.rows_per_core)
    return fn, (a, replica), replica, rows, (a_cpu[rows] + bias_cpu).float()


def _check_rows(n: int, rows_per_core: int) -> list[int]:
    """The first row of every core's shard, and the last row."""
    return sorted({c * rows_per_core for c in range(n)} | {n * rows_per_core - 1})


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def timing_cell(args) -> int:
    from torch_spyre import _C
    from torch_spyre.sharding import core_domain_map

    n = _num_shards()
    locality = "unified" if args.locality == "control" else args.locality
    fn, call_args, replica, rows, expected = _timing_case(args, n, locality)
    got = fn(*call_args).cpu()[rows].float()
    if not torch.equal(got, expected):
        bad = (got != expected).nonzero()[:, 0].unique().tolist()
        diff = (got - expected).abs()
        _fail(
            f"compiled {args.op} with a {locality} replica is wrong: "
            f"rows {[rows[i] for i in bad]} of cores "
            f"{sorted({rows[i] // args.rows_per_core for i in bad})}, "
            f"max |diff| {diff.max().item()}, "
            f"{int((got != expected).sum())} of {got.numel()} elements, "
            f"max |expected| {expected.abs().max().item()}"
        )
    for _ in range(args.warmup):
        fn(*call_args)
        torch.spyre.synchronize()
    times = []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        fn(*call_args)
        torch.spyre.synchronize()
        times.append(time.perf_counter() - t0)
    info = torch.spyre.replication_info(replica)
    receipt = info.receipt
    placement = {
        "flex_domains": _C.num_memory_domains(),
        "logical_core_to_domain": list(core_domain_map(n).core_to_domain),
        "num_copies": info.num_copies,
        "copy_physical_domains": [
            e.physical.get("physical_domain_id") for e in receipt.entries
        ],
        "core_to_replica": (
            None if receipt.core_to_replica is None else list(receipt.core_to_replica)
        ),
    }
    result = {
        "op": args.op,
        "label": args.locality,
        "locality": locality,
        "cores": n,
        "flex_device": os.environ.get("FLEX_DEVICE", ""),
        "reps": args.reps,
        "min_ms": min(times) * 1e3,
        "median_ms": statistics.median(times) * 1e3,
        "p90_ms": _quantile(times, 0.9) * 1e3,
        "placement": placement,
    }
    print(_RESULT_PREFIX + json.dumps(result))
    return 0


def _cell_order(round_index: int) -> list[str]:
    """Rotate the cells each round and reverse every fourth, so every cell
    meets every position (A-B-B-A style) across rounds."""
    shift = round_index % len(CELLS)
    order = list(CELLS[shift:] + CELLS[:shift])
    return order[::-1] if (round_index // len(CELLS)) % 2 else order


def _run_cell(args, op: str, label: str) -> dict:
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "timing",
        "--op",
        op,
        "--locality",
        label,
        "--reps",
        str(args.reps),
        "--warmup",
        str(args.warmup),
        "--k",
        str(args.k),
        "--n",
        str(args.n),
        "--rows-per-core",
        str(args.rows_per_core),
    ]
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=args.timeout, check=False
    )
    for line in done.stdout.splitlines():
        if line.startswith(_RESULT_PREFIX):
            return json.loads(line[len(_RESULT_PREFIX) :])
    # _fail() reports on stdout, a crash on stderr: show both.
    print(
        f"FAIL: {op} {label} exited {done.returncode}\n"
        f"{done.stdout[-2000:]}{done.stderr[-2000:]}"
    )
    raise SystemExit(1)


def _verdict(ratios: list[float], margin: float) -> str:
    if margin > _MAX_MARGIN:
        return f"INCONCLUSIVE: noise margin {margin:.0%} is above {_MAX_MARGIN:.0%}"
    wins = sum(r < 1 - margin for r in ratios)
    if statistics.median(ratios) <= 1 - margin and wins >= len(ratios) - 1:
        return "core is faster than hbm_group beyond noise: keep it"
    return "no gain beyond noise: drop core (per #7361)"


def summarize(results: list[dict], emulated: bool = False) -> list[str]:
    """Report lines for the cell results of one compare run. An emulated run
    gets no keep/drop verdict: its timings say nothing about locality."""
    lines = []
    for op in sorted({r["op"] for r in results}):
        by_label: dict[str, list[float]] = {}
        for r in sorted((r for r in results if r["op"] == op), key=_round_key):
            by_label.setdefault(r["label"], []).append(r["median_ms"])

        def paired(a: str, b: str) -> list[float]:
            return [x / y for x, y in zip(by_label[a], by_label[b])]

        control = paired("control", "unified")
        margin = max(_MIN_MARGIN, max(abs(r - 1) for r in control))
        lines.append(f"\n{op}: per-round median ms, ratios paired within a round")
        lines.append(f"{'cell':<10} {'median':>9} {'min..max':>17} {'vs unified':>11}")
        for label in CELLS:
            ms = by_label[label]
            ratio = statistics.median(paired(label, "unified"))
            lines.append(
                f"{label:<10} {statistics.median(ms):>9.3f} "
                f"{min(ms):>8.3f}..{max(ms):<8.3f} {ratio:>10.3f}x"
            )
        ratios = paired("core", "hbm_group")
        lines.append(
            f"noise margin {margin:.1%} (control vs unified, worst round)\n"
            f"core / hbm_group: median {statistics.median(ratios):.3f}x, "
            f"below 1 in {sum(r < 1 for r in ratios)}/{len(ratios)} rounds"
        )
        if emulated:
            lines.append(f"verdict ({op}): none, emulated run")
            continue
        note = "decides" if op == "mm" else "small operand, informational only"
        lines.append(f"verdict ({op}, {note}): {_verdict(ratios, margin)}")
    return lines


def _round_key(result: dict) -> int:
    return result["round"]


def compare(args) -> int:
    n = _num_shards()
    mode = os.environ.get("FLEX_DEVICE", "")
    print(f"compare: FLEX_DEVICE={mode!r} SENCORES={n} rounds={args.rounds}")
    emulated = mode in ("EMUL1p5", "VF")
    if emulated:
        print("  emulator: timings are a sanity check, not evidence of locality")
    results = []
    for round_index in range(args.rounds):
        order = _cell_order(round_index)
        for op in args.ops.split(","):
            for label in order:
                result = _run_cell(args, op, label)
                result["round"] = round_index
                results.append(result)
                print(
                    f"  round {round_index} {op:<3} {label:<9} "
                    f"median {result['median_ms']:.3f} ms"
                )
    first = results[0]["placement"]
    print(
        f"placement: flex domains {first['flex_domains']}, "
        f"logical core->domain {first['logical_core_to_domain']}"
    )
    for r in results[: len(CELLS)]:
        p = r["placement"]
        print(
            f"  {r['label']:<9} {p['num_copies']} copies in physical "
            f"domains {p['copy_physical_domains']}, core->copy {p['core_to_replica']}"
        )
    print("\n".join(summarize(results, emulated)))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=1)
    return 0


def copy() -> int:
    import resource

    n = _num_shards()
    mode = os.environ.get("FLEX_DEVICE", "")
    print(f"copy: FLEX_DEVICE={mode!r} SENCORES={n}")
    print(
        f"{'shape':<14} {'locality':<10} {'copies':>6} {'copy_ ms':>9} {'+RSS MiB':>9}"
    )
    for shape in ((64, 64), (1024, 4096), (4096, 4096)):
        cpu = _small_ints(shape, seed=6)
        for locality in LOCALITIES:
            replica = _replicate(cpu, locality)
            copies = torch.spyre.replication_info(replica).num_copies
            replica.copy_(cpu)  # warm up
            before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            t0 = time.perf_counter()
            replica.copy_(cpu)
            elapsed = time.perf_counter() - t0
            # ru_maxrss is KiB on Linux; it never falls, so a later row can
            # only show growth beyond the earlier peak.
            grown = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
            _check_copies(replica, cpu, locality)
            print(
                f"{str(shape):<14} {locality:<10} {copies:>6} "
                f"{elapsed * 1e3:>9.2f} {grown:>9.1f}"
            )
            del replica
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replica locality checks (#7011).")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    commands.add_parser("copy")
    for name in ("timing", "compare"):
        sub = commands.add_parser(name)
        sub.add_argument("--reps", type=int, default=50)
        sub.add_argument("--warmup", type=int, default=10)
        sub.add_argument("--k", type=int, default=4096, help="mm inner size")
        sub.add_argument("--n", type=int, default=4096, help="mm/add columns")
        sub.add_argument("--rows-per-core", type=int, default=64)
        if name == "timing":
            sub.add_argument("--op", choices=("mm", "add"), required=True)
            sub.add_argument("--locality", choices=CELLS, required=True)
        else:
            sub.add_argument("--ops", default="mm,add")
            sub.add_argument("--rounds", type=int, default=8)
            sub.add_argument("--timeout", type=int, default=1800)
            sub.add_argument("--out", default="")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "smoke":
        return smoke()
    if args.command == "timing":
        return timing_cell(args)
    if args.command == "compare":
        return compare(args)
    return copy()


if __name__ == "__main__":
    raise SystemExit(main())
