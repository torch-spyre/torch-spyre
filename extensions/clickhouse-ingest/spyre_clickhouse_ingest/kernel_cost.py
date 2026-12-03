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

"""torch-spyre's per-kernel cost sidecars as a `benchmarks` results file (`record_type` kernel_cost).

`TORCH_SPYRE_KERNEL_COST_DIR` makes each compiling process append one JSON line per compiled
kernel to `kernel_cost.<pid>.jsonl` (torch_spyre/_inductor/kernel_cost.py): the kernel's
`provenance_key` and what the analytical cost model predicted for the ops it holds.

    python -m spyre_clickhouse_ingest.kernel_cost SIDECAR_DIR --out DIR
    python -m spyre_clickhouse_ingest results --benchmarks-dir DIR --component torch-spyre \
        --artifact-id UUID --arch ARCH

One row per `provenance_key`, not per file or per process: that key is a content hash of the
finalized OpSpec tree, so the same kernel compiled in any process of any run hashes the same and
one prediction describes it everywhere. A run writes one file per pid and a cache-replayed wrapper
repeats a key, so the keys are folded here -- keeping, of the records for one key, the one that
priced the most of it.

These are MODEL OUTPUTS, not measurements. `record_type` kernel_cost is in
`benchmark_excluded_record_types` (schema 60), so no trend, verdict or backend-compare view counts
them; readers join them to a measured kernel on `provenance_key`.
"""

import argparse
import json
import math
import sys
from pathlib import Path

RECORD_TYPE = "kernel_cost"
OUT_NAME = "kernel_cost.json"
GLOB = "kernel_cost.*.jsonl"

# kernel_provenance.KERNEL_PROVENANCE_KEY_BASE32_WIDTH and its alphabet. A key that is not
# canonical is rejected rather than stored: it could only ever fail to join, silently.
KEY_WIDTH = 16
KEY_ALPHABET = frozenset("abcdefghijklmnopqrstuvwxyz234567")

# Of a record's `cost`, the scalars stored as measurements. `ops` of `buffers` is how much of the
# kernel got priced; `groups` is a list, so it travels as a run prop.
COST_METRICS = (
    "predicted_us",
    "hbm_read_bytes",
    "hbm_write_bytes",
    "lx_bytes",
    "macs",
    "cores",
    "ops",
    "buffers",
)
# The roofline constants the prediction was made with: a refit changes the numbers above, and
# without these a later reader cannot tell that apart from a change in the kernel.
FLOOR_INPUTS = ("bw_peak_gbps", "mac_peak_per_core_ns", "fill_ns")

# Which record wins for a key: one that priced every buffer beats a partial one, and any priced
# record beats a reason-only one. Within a rank, more priced ops wins (see `_better`).
REASON_RANK = {"ok": 3, "partial": 2}
UNPRICED_RANK = 1

MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_RECORDS = 2_000_000


class KernelCostError(ValueError):
    pass


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def canonical_key(key) -> bool:
    return isinstance(key, str) and len(key) == KEY_WIDTH and set(key) <= KEY_ALPHABET


def validate(rec: dict, where: str) -> None:
    """A sidecar line is usable: a canonical key, and a `cost` whose scalars are finite and >= 0."""
    if not isinstance(rec, dict):
        raise KernelCostError(f"{where}: a record is an object")
    if not canonical_key(rec.get("provenance_key")):
        raise KernelCostError(
            f"{where}: provenance_key must be {KEY_WIDTH} characters of lowercase base32, "
            f"got {rec.get('provenance_key')!r}"
        )
    if not isinstance(rec.get("reason", ""), str):
        raise KernelCostError(f"{where}: reason is a string")
    cost = rec.get("cost")
    if cost is None:
        return
    if not isinstance(cost, dict):
        raise KernelCostError(f"{where}: cost is an object or null")
    for name in COST_METRICS:
        if name in cost and not (_finite(cost[name]) and cost[name] >= 0):
            raise KernelCostError(
                f"{where}: cost[{name!r}] must be a finite number >= 0, got {cost[name]!r}"
            )
    floors = cost.get("floor_inputs") or {}
    if not isinstance(floors, dict):
        raise KernelCostError(f"{where}: cost.floor_inputs is an object")
    for name, value in floors.items():
        if name in FLOOR_INPUTS and not (_finite(value) and value >= 0):
            raise KernelCostError(
                f"{where}: floor_inputs[{name!r}] must be a finite number >= 0, got {value!r}"
            )


def _rank(rec: dict) -> tuple:
    """How much of the kernel a record priced, as a sort key: (reason rank, priced ops)."""
    cost = rec.get("cost") or {}
    rank = (
        REASON_RANK.get(rec.get("reason", ""), UNPRICED_RANK) if cost else UNPRICED_RANK
    )
    ops = cost.get("ops") or 0
    return (rank, ops if _finite(ops) else 0)


def _better(new: dict, old: dict) -> bool:
    """Strictly greater, so the first record of equal standing is the one kept and reading the
    files in sorted order makes the fold deterministic."""
    return _rank(new) > _rank(old)


def read_dir(path: Path) -> tuple[dict, dict]:
    """({provenance_key: record}, counts) over every `kernel_cost.*.jsonl` of a directory.

    A line that is not a usable record is counted, not raised on: a process killed mid-append
    leaves a torn last line, and losing one kernel must not cost the whole catalog. `counts`
    carries `skipped` so a job can see it happened.
    """
    path = Path(path)
    files = sorted(path.glob(GLOB)) if path.is_dir() else [path]
    if not files:
        raise KernelCostError(f"no {GLOB} in {path}")
    best: dict = {}
    counts = {"files": len(files), "records": 0, "skipped": 0, "replaced": 0}
    for f in files:
        if f.stat().st_size > MAX_FILE_BYTES:
            raise KernelCostError(f"{f} is larger than {MAX_FILE_BYTES} bytes")
        for n, line in enumerate(f.read_text(errors="replace").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                validate(rec, f"{f.name}:{n}")
            except (json.JSONDecodeError, KernelCostError):
                counts["skipped"] += 1
                continue
            counts["records"] += 1
            if counts["records"] > MAX_RECORDS:
                raise KernelCostError(f"more than {MAX_RECORDS} records under {path}")
            key = rec["provenance_key"]
            if key not in best:
                best[key] = rec
            elif _better(rec, best[key]):
                best[key] = rec
                counts["replaced"] += 1
    if not best:
        raise KernelCostError(
            f"no usable record in {counts['files']} file(s) under {path} "
            f"({counts['skipped']} line(s) skipped)"
        )
    return best, counts


def row(rec: dict) -> dict:
    """One kernel's benchmarks row.

    `props` is the identity -- every prop is hashed (bundle.generic_entries) -- so it holds only
    what is stable for the key. The raw kernel name is not: its token changes on every recompile,
    and one name recurs across the graphs of a process, which is why the join is on the key. The
    reason is not either: the same kernel priced from a cache replay reports `no_report`. Both
    travel as run props, where `kernel_name` is the slot v_benchmark_results_enriched already
    reads as `raw_kernel_name`.
    """
    key = rec["provenance_key"]
    cost = rec.get("cost") or {}
    measurements = {"priced": 1.0 if cost else 0.0}
    measurements.update(
        {k: float(cost[k]) for k in COST_METRICS if _finite(cost.get(k))}
    )
    floors = cost.get("floor_inputs") or {}
    measurements.update(
        {k: float(floors[k]) for k in FLOOR_INPUTS if _finite(floors.get(k))}
    )
    run_props = {
        "reason": rec.get("reason", ""),
        "kernel_name": str(rec.get("kernel") or ""),
        "aten_ops": ",".join(str(a) for a in (rec.get("aten_ops") or [])),
        "cost_v": str(rec.get("v", "")),
        "groups": ",".join(str(g) for g in (cost.get("groups") or [])),
    }
    return {
        "name": f"kernel/{key}",
        "props": {"record_type": RECORD_TYPE, "provenance_key": key},
        "measurements": measurements,
        "iterations": 1,
        "run_props": {k: v for k, v in run_props.items() if v != ""},
    }


def emit(records: dict) -> dict:
    """The results file body: one row per key, keys in order so the file is reproducible."""
    return {"benchmarks": [row(records[k]) for k in sorted(records)]}


def write(records: dict, out: Path, force: bool = False) -> Path:
    out = Path(out)
    target = out / OUT_NAME
    if target.exists() and not force:
        raise KernelCostError(
            f"{target} exists; --benchmarks-dir ingests every *.json in the directory, so use a "
            "new directory or --force"
        )
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(emit(records), indent=1, sort_keys=True) + "\n")
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kernel_cost", description=__doc__.split("\n")[0])
    ap.add_argument(
        "sidecars",
        type=Path,
        help=f"directory holding {GLOB} (or one such file)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help=f"directory to write {OUT_NAME} in, for `results --benchmarks-dir`",
    )
    ap.add_argument(
        "--force", action="store_true", help=f"overwrite an existing {OUT_NAME}"
    )
    args = ap.parse_args(argv)
    try:
        records, counts = read_dir(args.sidecars)
        target = write(records, args.out, args.force)
    except (KernelCostError, OSError) as err:
        print(f"kernel_cost: {err}", file=sys.stderr)
        return 2
    print(json.dumps({"out": str(target), "kernels": len(records), **counts}))
    if counts["skipped"]:
        print(
            f"kernel_cost: skipped {counts['skipped']} unusable line(s)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
