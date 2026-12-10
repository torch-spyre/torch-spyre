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
    Median time of the compiled ``add`` and ``mm`` with the unsharded operand
    unified, ``hbm_group`` and ``core``. The emulator cannot show whether
    reading a core's own copy is faster, so only a run on a device speaks to
    the locality claim; on the emulator the numbers are a sanity check::

        FLEX_DEVICE=EMUL1p5 SENCORES=8 python3 tests/sharding/bench_replica_locality.py timing 20

``copy``
    Time of ``copy_`` from the CPU into a replica of each locality, and the
    peak host memory it adds (``ru_maxrss``). A localized replica writes
    every copy from one synchronize, so staging for several copies can be
    live at once; this shows how much::

        FLEX_DEVICE=EMUL1p5 SENCORES=16 python3 tests/sharding/bench_replica_locality.py copy
"""

from __future__ import annotations

import os
import statistics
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


def _small_ints(shape, seed: int) -> torch.Tensor:
    # Integers in [-3, 4): mm sums stay exact in fp16.
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-3, 4, shape, generator=generator).to(torch.float16)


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
        copies = [
            _C._spyre_replica_view(replica, k).cpu() for k in range(info.num_copies)
        ]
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


def _bench(fn, reps: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn().cpu()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn().cpu()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def timing(reps: int) -> int:
    n = _num_shards()
    mode = os.environ.get("FLEX_DEVICE", "")
    print(f"timing: FLEX_DEVICE={mode!r} SENCORES={n} reps={reps}")
    print("  each time includes the .cpu() readback of the result")
    print(f"{'op':<5} {'locality':<10} {'median ms':>10} {'vs unified':>11}")
    for name, build in (("add", _run_add), ("mm", _run_mm)):
        baseline = None
        for locality in LOCALITIES:
            torch._dynamo.reset()
            fn, args, _ = build(n, locality)
            median = _bench(lambda fn=fn, args=args: fn(*args), reps)
            baseline = median if baseline is None else baseline
            print(
                f"{name:<5} {locality:<10} {median * 1e3:>10.2f} "
                f"{median / baseline:>10.2f}x"
            )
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


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "smoke":
        return smoke()
    if command == "timing":
        return timing(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    if command == "copy":
        return copy()
    raise SystemExit("usage: bench_replica_locality.py smoke | timing [reps] | copy")


if __name__ == "__main__":
    raise SystemExit(main())
