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

"""The perf suite's compile summaries as a `benchmarks` results file.

`--compile-dir` makes each torch-spyre worker of spyre-perf-suite write one
`compile_summary.<pid>.json` (spyre-perf-suite #301): how long that process
spent compiling, the frontend/backend split, the self time of every compiler
pass, and the kernel cache's counters.

    python -m spyre_clickhouse_ingest.compile_cost SUMMARY_DIR --out DIR
    python -m spyre_clickhouse_ingest results --kind benchmarks \
        --benchmarks-dir DIR --component torch-spyre --artifact-id UUID \
        --arch ARCH

Three scopes of row, told apart by the `scope` prop: what the build spent
compiling (`run`), which op paid it (`process`), and which pass spent it
(`pass`). A pass row carries its name under the `pass` prop and its seconds
under `self_s`, the shape a `compile_pass` row already has from a vLLM trace,
so one reader serves both.

A process is folded into its `(op, shape)` rather than kept per pid: a pid is
not stable across nights, so a row keyed by one could never form a series.

These time the COMPILER, not the benchmark. `record_type` compile_pass is in
`benchmark_excluded_record_types` (schema 60), so no trend, verdict or
backend-compare view counts them.
"""

import argparse
import json
import math
import sys
from pathlib import Path

RECORD_TYPE = "compile_pass"
OUT_NAME = "compile_cost.json"
GLOB = "compile_summary.*.json"

# total_s includes the backend, so it is not the sum of the passes.
TIME_METRICS = ("total_s", "frontend_s", "backend_s")
# Per process: the registry is not shared, so two processes are two entries.
CACHE_METRICS = ("entries", "hits", "misses")

# The suite stamps this on every summary it writes.
SUMMARY_VERSION = 1

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_PASSES = 100_000


class CompileCostError(ValueError):
    pass


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(rec: dict, where: str) -> None:
    """A usable summary: a known version and finite seconds >= 0 throughout."""
    if not isinstance(rec, dict):
        raise CompileCostError(f"{where}: a summary is an object")
    if rec.get("v") != SUMMARY_VERSION:
        raise CompileCostError(
            f"{where}: v must be {SUMMARY_VERSION}, got {rec.get('v')!r}"
        )
    for name in TIME_METRICS:
        if name in rec and not (_finite(rec[name]) and rec[name] >= 0):
            raise CompileCostError(
                f"{where}: {name} must be a finite number >= 0, got {rec[name]!r}"
            )
    passes = rec.get("passes")
    if passes is None:
        passes = {}
    elif not isinstance(passes, dict):
        raise CompileCostError(f"{where}: passes is an object")
    for name, value in passes.items():
        if not isinstance(name, str) or not name:
            raise CompileCostError(f"{where}: a pass name is a non-empty string")
        if not (_finite(value) and value >= 0):
            raise CompileCostError(
                f"{where}: passes[{name!r}] must be finite and >= 0, got {value!r}"
            )
    cache = rec.get("cache")
    if cache is None:
        return
    if not isinstance(cache, dict):
        raise CompileCostError(f"{where}: cache is an object or null")
    for name in CACHE_METRICS:
        if name in cache and not (_finite(cache[name]) and cache[name] >= 0):
            raise CompileCostError(
                f"{where}: cache[{name!r}] must be finite and >= 0, got {cache[name]!r}"
            )


def read_dir(path: Path) -> tuple[list, dict]:
    """([summary], counts) over every `compile_summary.*.json` of a directory.

    An unusable file is counted, not raised on: a worker killed mid-write, or a
    summary from an older suite, must not cost the whole night.
    """
    path = Path(path)
    files = sorted(path.glob(GLOB)) if path.is_dir() else [path]
    if not files:
        raise CompileCostError(f"no {GLOB} in {path}")
    out: list = []
    counts = {"files": len(files), "summaries": 0, "skipped": 0}
    for f in files:
        if f.stat().st_size > MAX_FILE_BYTES:
            raise CompileCostError(f"{f} is larger than {MAX_FILE_BYTES} bytes")
        try:
            rec = json.loads(f.read_text(errors="replace"))
            validate(rec, f.name)
        except (json.JSONDecodeError, CompileCostError):
            counts["skipped"] += 1
            continue
        counts["summaries"] += 1
        out.append(rec)
    if not out:
        raise CompileCostError(
            f"no usable summary in {counts['files']} file(s) under {path} "
            f"({counts['skipped']} file(s) skipped)"
        )
    return out, counts


def _identity(rec: dict) -> tuple:
    """The (op, shape) a process is folded into; a summary may carry neither."""
    return (str(rec.get("op") or ""), str(rec.get("shape") or ""))


def _props(scope: str, op: str, shape: str, **extra) -> dict:
    """Identity props; every prop is hashed, so only what names the row."""
    # input_shapes is the slot the benchmarks table reads a shape from.
    props = {
        "record_type": RECORD_TYPE,
        "scope": scope,
        "op": op,
        "input_shapes": shape,
    }
    props.update(extra)
    return {k: v for k, v in props.items() if v != ""}


def _cache(recs: list) -> dict:
    """Cache counters summed over the processes reporting any; {} when none."""
    got = [r["cache"] for r in recs if isinstance(r.get("cache"), dict)]
    if not got:
        return {}
    return {
        f"cache_{name}": float(sum(c.get(name, 0) or 0 for c in got))
        for name in CACHE_METRICS
    }


def _times(recs: list) -> dict:
    return {
        name: float(sum(r.get(name, 0.0) or 0.0 for r in recs)) for name in TIME_METRICS
    }


def run_row(recs: list) -> dict:
    """What this build spent compiling, over every process of the suite."""
    return {
        "name": "compile/total",
        "props": _props("run", "", ""),
        "measurements": {
            **_times(recs),
            **_cache(recs),
            "n_processes": float(len(recs)),
        },
        "iterations": len(recs),
    }


def process_rows(recs: list) -> list:
    """One row per (op, shape), summed over that op's processes."""
    by: dict = {}
    for rec in recs:
        by.setdefault(_identity(rec), []).append(rec)
    out = []
    for (op, shape), group in sorted(by.items()):
        sources = sorted({str(r.get("source") or "") for r in group} - {""})
        stacks = sorted({str(r.get("stack") or "") for r in group} - {""})
        run_props = {"source": ",".join(sources), "stack": ",".join(stacks)}
        out.append({
            "name": f"compile/op/{op or 'unknown'}",
            "props": _props("process", op, shape),
            "measurements": {**_times(group), **_cache(group)},
            "iterations": len(group),
            "run_props": {k: v for k, v in run_props.items() if v != ""},
        })  # fmt: skip
    return out


def pass_rows(recs: list) -> list:
    """One row per (op, shape, pass), its self seconds summed over processes."""
    by: dict = {}
    for rec in recs:
        op, shape = _identity(rec)
        for name, seconds in (rec.get("passes") or {}).items():
            by.setdefault((op, shape, name), []).append(float(seconds))
    if len(by) > MAX_PASSES:
        raise CompileCostError(f"more than {MAX_PASSES} pass rows")
    out = []
    for (op, shape, name), seconds in sorted(by.items()):
        # The name is <Pipeline>:<pass>; carry the half a reader may want.
        pipeline, _, pass_name = name.partition(":")
        out.append({
            "name": f"compile/pass/{op or 'unknown'}/{name}",
            "props": _props("pass", op, shape, pipeline=pipeline if pass_name else "",
                            **{"pass": name}),
            "measurements": {"self_s": float(sum(seconds))},
            "iterations": len(seconds),
        })  # fmt: skip
    return out


def emit(recs: list) -> dict:
    """The results file body, in a stable order so the file is reproducible."""
    return {"benchmarks": [run_row(recs), *process_rows(recs), *pass_rows(recs)]}


def write(recs: list, out: Path, force: bool = False) -> Path:
    out = Path(out)
    target = out / OUT_NAME
    if target.exists() and not force:
        raise CompileCostError(
            f"{target} exists; --benchmarks-dir ingests every *.json in the "
            "directory, so use a new directory or --force"
        )
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(emit(recs), indent=1, sort_keys=True) + "\n")
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="compile_cost", description=__doc__.split("\n")[0]
    )
    ap.add_argument(
        "summaries", type=Path, help=f"directory holding {GLOB} (or one such file)"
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
        recs, counts = read_dir(args.summaries)
        target = write(recs, args.out, args.force)
    except (CompileCostError, OSError) as err:
        print(f"compile_cost: {err}", file=sys.stderr)
        return 2
    rows = len(emit(recs)["benchmarks"])
    print(json.dumps({"out": str(target), "rows": rows, **counts}))
    if counts["skipped"]:
        print(
            f"compile_cost: skipped {counts['skipped']} unusable file(s)",
            file=sys.stderr,
        )
    if not any(r.get("timing_enabled") for r in recs):
        # A warm Inductor or kernel cache runs no pass at all, which is a result.
        print(
            "compile_cost: no process reported compile spans, so there are no "
            "pass rows (a warm cache runs none; TORCH_SPYRE_TIMING_TRACE=1 "
            "records them)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
