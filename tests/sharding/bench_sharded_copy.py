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

"""Copy microbenchmark for sharded tensors (issue #5832, proposal 3).

Not collected by pytest (no ``test_`` prefix): run it by hand against an
emulation (or device) process::

    FLEX_DEVICE=EMUL1p5 SENCORES=8 \\
        python3 tests/sharding/bench_sharded_copy.py

Measures the whole-tensor H2D scatter and D2H gather (``.cpu()``) for
``Shard(0)`` (contiguous axis) against ``Shard(d>0)`` (strided host
slices), at 8 and 16 shards, on an LLM-style ``[tokens, hidden]`` fp16
activation and a 3-D tensor. Prints the median per direction.

Two H2D numbers are reported: ``to_sharded`` (the user-facing call) and
``copy_`` into an already-allocated sharded tensor. ``to_sharded``
includes the allocation of the sharded storage, shard planning and
argument validation on top of the scatter itself, so it is an upper
bound; the ``copy_`` number isolates the transfer.
"""

from __future__ import annotations

import statistics
import sys
import time

import torch
from torch.distributed.tensor import Shard


def _bench(fn, reps: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main() -> int:
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    shards = int(torch_spyre_num_shards())
    cases = [
        # (name, global shape, dims to compare, dtype)
        ("tokens-hidden-fp16", (1024, 4096), [0, 1], torch.float16),
        ("3d-fp16", (16, 128, 512), [0, 2], torch.float16),
    ]
    print(f"num_shards={shards} reps={reps}")
    print(
        f"{'case':<18} {'dim':>3} {'to_sharded ms':>13} {'copy_ ms':>9} "
        f"{'D2H ms':>9} {'bytes':>10}"
    )
    for name, shape, dims, dtype in cases:
        for dim in dims:
            cpu = torch.zeros(*shape, dtype=dtype)
            x = torch.spyre.to_sharded(cpu, Shard(dim), num_shards=shards)
            h2d = _bench(
                lambda: torch.spyre.to_sharded(cpu, Shard(dim), num_shards=shards), reps
            )
            # The same scatter without to_sharded's allocation, planning
            # and validation.
            h2d_copy = _bench(lambda: x.copy_(cpu), reps)
            d2h = _bench(lambda: x.cpu(), reps)
            total = cpu.numel() * cpu.element_size()
            print(
                f"{name:<18} {dim:>3} {h2d * 1e3:>13.2f} {h2d_copy * 1e3:>9.2f} "
                f"{d2h * 1e3:>9.2f} {total:>10}"
            )
    return 0


def torch_spyre_num_shards() -> int:
    import os

    n = int(os.environ.get("SENCORES", "0") or 0)
    if n not in (8, 16):
        raise SystemExit(
            "SENCORES must be 8 or 16 (sharded allocations); "
            f"got {n!r}. Start the process with e.g. "
            "FLEX_DEVICE=EMUL1p5 SENCORES=8"
        )
    return n


if __name__ == "__main__":
    raise SystemExit(main())
