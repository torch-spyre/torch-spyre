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

"""A serve run's engine iterations as a `trace.json` for `trace_bundle`.

`vllm serve --enable-logging-iteration-details` logs one line per engine
iteration into the case's server log: how long the iteration took, and how many
context (prefill) and generation (decode) requests and tokens it carried. This
reads those lines back and writes the trace description `trace_bundle` ingests.

    python -m spyre_clickhouse_ingest.step_trace SERVER_LOG --out DIR \
        --case serve_granite33-8b_tp1_cics --world-size 1 --measured-run-id UUID
    python -m spyre_clickhouse_ingest.trace_bundle DIR/trace.json \
        --out BUNDLE --artifact-id UUID --arch ARCH
    python -m spyre_clickhouse_ingest results --from-bundle BUNDLE

TWO inputs, one description. vLLM times an iteration with CUDA events only
(`VllmConfig.gpu_iteration_timing` ends in `device_type == "cuda"`), so off cuda
the logged line carries no elapsed time at all and the log route has nothing to
store. spyre-inference therefore times each step in the worker and appends
`step_trace.rank<N>.<pid>.jsonl` beside the server log, which this reads instead
when the path holds such files. The sidecar also carries every rank, where the
log carries the one engine process that wrote it; the two routes are told apart
downstream by `reporter_version`.

LINKED to the measured run, never sharing its id. The bundle lands under a run
of its own -- the measured run already carries a verdict, so `bundle` refuses a
second bundle against it -- and `--measured-run-id` records which run that was
as `benchmark_runs.props['run.measured_run_id']` on every row. Resolving the
one to the other is the reader's job; see docs/trace-views.md.

Why the engine loop and not a profiler: it needs no profiling build, costs a
log line per step, and is not subject to the AIUPTI trace-buffer ceiling that
truncates a device row part way through a serve-length run. What it buys is the
step axis only: the log route has rank 0 alone and no straggler picture, the
sidecar route every rank of the world but still no kernel inside a step. The
per-kernel half needs real traces.

ONE signal, named for what it measures. `step_ms` is the engine iteration, host
and device together; it is deliberately NOT called `torch_spyre_ms`, which in
spyre-perf-suite's vocabulary is the outermost torch-spyre region inside a step
and a different measurement. A later producer reading real traces adds
`torch_spyre_ms`, `flex_rt_ms`, `aiu_hw_ms`, `compute_ms` and `comms_wait_ms`
beside this one; the role mapping moves then, the stored history does not.

An iteration marked `(dummy)` is dropped rather than recorded cold: it is a
synthetic step the scheduler inserted, not work the model did, and a cold step
is still a measurement of real work. An iteration vLLM logged without an
elapsed time (the timing half of the line is conditional on
`details.elapsed_ms is not None`) is dropped too -- there is no duration to
store -- and both drops are counted, so a dropped step is known to have been
dropped rather than merely unmatched.

ONE engine per trace. The engine index rides in the line's prefix, and two
engines in one log are two independent step series: merging them would
interleave two schedulers into one series of steps that never ran back to
back. A mixed log is refused rather than merged; `--engine` picks one out.

The line `_log_iteration` assembles, from which `_LINE` below is read:

    "%sIteration(%d): %d context requests, %d context tokens, "
    "%d generation requests, %d generation tokens%s%s, "
    "%s KV cache usage: %.1f%%%s"

-- the prefix `Engine %03d: `, then the elapsed time (", iteration elapsed
time: %.2f ms", present only when one was measured), then " (dummy)", then the
KV cache device and figure, then the encoder suffix. `_LINE` is matched per
line, so a torn or interleaved write cannot splice two lines into one record,
and is anchored only through "generation tokens": everything after that is
optional here. The tail is deliberately loose -- the device in "GPU KV cache
usage" is `kv_cache_device`, which is not GPU on an AIU, and the encoder suffix
appears only with encoder inputs.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import regex as re

from .trace_bundle import TraceError, run_id, validate

COMPONENT = "spyre-inference"
OUT_NAME = "trace.json"
GLOB = "*_server.log"
SIDECAR_GLOB = "step_trace.rank*.jsonl"
RECORD_KIND_PREFILL = "ttft"
RECORD_KIND_DECODE = "itl"

# The signal the engine iteration is stored under, and the role it plays.
TOTAL_SIGNAL = "step_ms"
# Carried beside it, unitless counts: what the iteration was asked to do. They
# are not roles -- nothing aggregates a token count across cards -- but they are
# what tells a slow prefill step from a slow decode step after the fact.
COUNT_SIGNALS = ("ctx_requests", "ctx_tokens", "gen_requests", "gen_tokens")

# The grammar below, not a version the log declares: hence `inferred`.
REPORTER_VERSION = "engine-iteration-details-1"
# The worker's row shape, likewise undeclared in the file it writes.
SIDECAR_REPORTER_VERSION = "spyre-worker-step-trace-1"
REPORTER_VERSION_SOURCE = "inferred"

MAX_LOG_BYTES = 512 * 1024 * 1024
MAX_STEPS = 200_000

# The line loggers.py `_log_iteration` writes; see the docstring.
_LINE = re.compile(
    r"(?:Engine[ \t]+(?P<engine>\d+):[ \t]+)?"
    r"Iteration\((?P<index>\d+)\):[ \t]+"
    r"(?P<ctx_requests>\d+)[ \t]+context[ \t]+requests,[ \t]+"
    r"(?P<ctx_tokens>\d+)[ \t]+context[ \t]+tokens,[ \t]+"
    r"(?P<gen_requests>\d+)[ \t]+generation[ \t]+requests,[ \t]+"
    r"(?P<gen_tokens>\d+)[ \t]+generation[ \t]+tokens"
    r"(?:,[ \t]+iteration[ \t]+elapsed[ \t]+time:"
    r"[ \t]*(?P<elapsed_ms>\d+(?:\.\d+)?)[ \t]*ms)?"
    r"(?P<dummy>[ \t]*\(dummy\))?"
)

# The name the worker appends to: step_trace.rank<N>.<pid>.jsonl.
_SIDECAR = re.compile(r"^step_trace\.rank(?P<rank>\d+)\.(?P<pid>\d+)\.jsonl$")


class StepTraceError(ValueError):
    pass


def _records(lines):
    """([{engine, index, kind, elapsed_ms, counts, dummy}], counts) for log lines.

    `kind` is prefill when the iteration admitted any context request: under
    continuous batching an iteration can carry both, and the prefill is what
    makes it a time-to-first-token step rather than an inter-token one.

    The engine's own iteration index must climb within an engine. It restarts at
    zero with the server, so one that does not climb means the file holds two
    server runs appended together, whose steps are not one series.
    """
    out, counts = [], {"iterations": 0, "dummy": 0, "untimed": 0}
    last: dict = {}
    for line in lines:
        for m in _LINE.finditer(line):
            engine, index = m.group("engine"), int(m.group("index"))
            if last.get(engine, -1) >= index:
                raise StepTraceError(
                    f"engine {engine or '(unlabelled)'} logs iteration {index} "
                    f"after {last[engine]}: the log holds more than one server "
                    "run, ingest each run's own log"
                )
            last[engine] = index
            elapsed = m.group("elapsed_ms")
            counts["iterations"] += 1
            if m.group("dummy"):
                counts["dummy"] += 1
            elif elapsed is None:
                counts["untimed"] += 1
            counts_of = {k: int(m.group(k)) for k in COUNT_SIGNALS}
            out.append(
                {
                    "engine": engine,
                    "index": index,
                    "kind": (
                        RECORD_KIND_PREFILL
                        if counts_of["ctx_requests"]
                        else RECORD_KIND_DECODE
                    ),
                    "elapsed_ms": None if elapsed is None else float(elapsed),
                    "counts": counts_of,
                    "dummy": bool(m.group("dummy")),
                }
            )
            if len(out) > MAX_STEPS:
                raise StepTraceError(
                    f"more than {MAX_STEPS} iterations: narrow the profiled window"
                )
    return out, counts


def parse_lines(text):
    """`_records` over a log held as one string."""
    return _records(text.splitlines())


def one_engine(records, engine=None):
    """The records of the single engine in the log, or of `engine`.

    Two engines in one log are two schedulers, not one step series, so a mixed
    log is refused unless the caller names which engine the trace is of.
    """
    seen = sorted({r["engine"] for r in records}, key=lambda e: (e is None, e))
    if engine is None:
        if len(seen) > 1:
            raise StepTraceError(
                f"iterations from {len(seen)} engines ({', '.join(str(e) for e in seen)}): "
                "one engine is one step series, pass --engine to pick one"
            )
        return records
    got = [r for r in records if r["engine"] is not None and int(r["engine"]) == engine]
    if not got:
        raise StepTraceError(
            f"no iteration of engine {engine} in the log "
            f"(it logs {', '.join(str(e) for e in seen) or 'none'})"
        )
    return got


def pick_log(path: Path, case=None) -> Path:
    """The one server log to read: `path` itself, or the case's log in a directory.

    A directory is searched for `<case>_server.log` first and for any
    `*_server.log` second, and more than one candidate is refused: two cases'
    logs concatenated into one trace would be one case's name over another's
    steps.
    """
    if not path.is_dir():
        return path
    found = sorted(path.glob(f"**/{GLOB}"))
    named = [f for f in found if case and f.name == f"{case}_server.log"]
    found = named or found
    if not found:
        raise StepTraceError(f"no {GLOB} under {path}")
    if len(found) > 1:
        raise StepTraceError(
            f"{len(found)} {GLOB} files under {path} "
            f"({', '.join(str(f.relative_to(path)) for f in found)}): one serve "
            "case is one trace, name the case's own log"
        )
    return found[0]


def read_log(path: Path, case=None):
    """(records, counts) from one server log, found by `pick_log`."""
    log = pick_log(Path(path), case)
    if log.stat().st_size > MAX_LOG_BYTES:
        raise StepTraceError(f"{log} is larger than {MAX_LOG_BYTES} bytes")
    # Streamed: a serve-length log is not read into memory to be thrown away.
    with log.open(errors="replace") as fh:
        records, counts = _records(fh)
    return records, {**counts, "log": str(log)}


def _number(value) -> bool:
    """A finite number the step rows can carry, `bool` and `None` excluded."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _rows(path: Path) -> int:
    with path.open(errors="replace") as fh:
        return sum(1 for _ in fh)


def sidecar_files(path: Path) -> list:
    """The `step_trace.rank<N>.<pid>.jsonl` files at or under `path`, if any."""
    path = Path(path)
    if not path.is_dir():
        return [path] if _SIDECAR.match(path.name) else []
    found = sorted(path.glob(f"**/{SIDECAR_GLOB}"))
    return [f for f in found if _SIDECAR.match(f.name)]


def pick_sidecars(path: Path) -> dict:
    """{rank: file} for the one server start under `path`, every rank of it.

    Mirrors `pick_log`: a file is taken as it stands, a directory is searched,
    and sidecars in two directories are two repeats and are refused.

    Within a rank the pid with the most rows wins, ties going to the newest. A
    cold-warm case starts the server twice into one directory, and the cold
    start serves no request, so its file holds a handful of rows or none. The
    choice is per rank because the ranks are separate processes with pids of
    their own, which no cross-rank check could match up.
    """
    found = sidecar_files(path)
    if not found:
        raise StepTraceError(f"no {SIDECAR_GLOB} under {path}")
    dirs = sorted({f.parent for f in found})
    if len(dirs) > 1:
        raise StepTraceError(
            f"{SIDECAR_GLOB} files in {len(dirs)} directories under {path} "
            f"({', '.join(str(d) for d in dirs)}): one server run is one trace, "
            "name the run's own directory"
        )
    by_rank: dict = {}
    for f in found:
        by_rank.setdefault(int(_SIDECAR.match(f.name).group("rank")), []).append(f)
    return {
        rank: max(files, key=lambda f: (_rows(f), f.stat().st_mtime))
        for rank, files in sorted(by_rank.items())
    }


def _sidecar_records(lines, name):
    """([records], counts) for one rank's rows, in the shape `_records` returns.

    A row the writer tore off part way, or one whose fields are not what the
    shape says, is dropped and counted. There is no untimed half here: the
    worker writes a row only for a step it timed, and no dummy either, since a
    step the scheduler synthesised never reaches the worker.

    The index must climb, as the engine's own counter must: the pid separates
    one server start from the next, so a file whose index restarts was appended
    to by two runs.
    """
    out, counts = [], {"rows": 0, "malformed": 0}
    last = -1
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            counts["malformed"] += 1
            continue
        if not isinstance(row, dict):
            counts["malformed"] += 1
            continue
        index = row.get("index")
        if (
            row.get("kind") not in (RECORD_KIND_PREFILL, RECORD_KIND_DECODE)
            or not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or not _number(row.get(TOTAL_SIGNAL))
            or not all(_number(row.get(k)) for k in COUNT_SIGNALS)
        ):
            counts["malformed"] += 1
            continue
        if index <= last:
            raise StepTraceError(
                f"{name} records step {index} after {last}: the file holds more "
                "than one server run, ingest each run's own file"
            )
        last = index
        counts["rows"] += 1
        out.append(
            {
                "engine": None,
                "index": index,
                "kind": row["kind"],
                "elapsed_ms": float(row[TOTAL_SIGNAL]),
                "counts": {k: float(row[k]) for k in COUNT_SIGNALS},
                "dummy": False,
            }
        )
        if len(out) > MAX_STEPS:
            raise StepTraceError(
                f"more than {MAX_STEPS} rows in {name}: narrow the profiled window"
            )
    return out, counts


def read_sidecars(path: Path):
    """({rank: records}, counts) from one server run's per-rank sidecars."""
    files = pick_sidecars(Path(path))
    per_rank, counts = {}, {"rows": 0, "malformed": 0}
    for rank, f in files.items():
        if f.stat().st_size > MAX_LOG_BYTES:
            raise StepTraceError(f"{f} is larger than {MAX_LOG_BYTES} bytes")
        with f.open(errors="replace") as fh:
            per_rank[rank], got = _sidecar_records(fh, f.name)
        counts["rows"] += got["rows"]
        counts["malformed"] += got["malformed"]
    return per_rank, {**counts, "files": [str(f) for f in files.values()]}


def steps(records):
    """The trace's steps: dummies dropped, re-indexed per kind, first of each cold.

    `trace_bundle` wants (kind, index) unique within a rank, and the engine's own
    counter runs across both kinds, so each kind is re-indexed from zero. The
    first step of a kind is marked cold: the first token pays the prefill, and
    the first decode step pays the expansion that spyre-perf-suite measures at
    roughly twelve times a warm one.

    An iteration with no elapsed time is dropped with the dummies: there is no
    duration to record, and a step row without its total signal is not a step.
    """
    seen = {RECORD_KIND_PREFILL: 0, RECORD_KIND_DECODE: 0}
    out = []
    for r in records:
        if r["dummy"] or r["elapsed_ms"] is None:
            continue
        i = seen[r["kind"]]
        seen[r["kind"]] = i + 1
        out.append(
            {
                "kind": r["kind"],
                "index": i,
                "cold": 1 if i == 0 else 0,
                "values": {
                    TOTAL_SIGNAL: r["elapsed_ms"],
                    **{k: float(v) for k, v in r["counts"].items()},
                },
            }
        )
    return out


def emit(records, case, world_size, backend="", trace_uri="", measured_run_id="",
         reporter_version=REPORTER_VERSION):  # fmt: skip
    """The `trace.json` description for one serve case.

    `records` is one engine's records, stored as rank 0 -- one engine process
    logs them, whatever the tensor parallelism, so `v_bench_rank_coverage` will
    correctly report a `tp4` case as 1 of 4 against `world_size` -- or
    `{rank: records}` from the sidecars, which has every rank of the world.

    Ranks are cut to the shortest of them: they step in lockstep behind the same
    scheduler, so a short rank lost its buffered tail when the server was killed,
    and `trace_bundle` wants one (kind, index) set across the ranks of a repeat.

    `measured_run_id` names the run whose verdict measured this serve case, and
    is omitted when the caller passes none, so a trace without it is unchanged.

    Refused here rather than one step later, so a description that `trace_bundle`
    would reject never reaches a bundle that looks ingestable.
    """
    if not case:
        raise StepTraceError("a trace needs the case name the serve run ran under")
    world_size = int(world_size)
    if not 1 <= world_size <= 65535:
        raise StepTraceError(f"world_size must be in 1..65535, got {world_size}")
    if measured_run_id and not run_id(measured_run_id):
        raise StepTraceError(
            f"--measured-run-id must be a UUID, got {measured_run_id!r}"
        )
    per_rank = records if isinstance(records, dict) else {0: records}
    got = {rank: steps(recs) for rank, recs in sorted(per_rank.items())}
    if not any(got.values()):
        raise StepTraceError(
            "no timed engine iteration was logged (is "
            "--enable-logging-iteration-details on?)"
        )
    silent = [rank for rank, s in got.items() if not s]
    if silent:
        raise StepTraceError(
            f"rank(s) {silent} recorded no step while the others did: the files "
            "are not one server run's"
        )
    kept = min(len(s) for s in got.values())
    trace = {
        "component": COMPONENT,
        "backend": backend,
        "case": {"name": case, "props": {"world_size": world_size}},
        "roles": {"total": TOTAL_SIGNAL},
        # A step is one iteration the ranks ran together, so the slowest rank is
        # what it cost; `max` is what a total means anyway.
        "rank_rules": {TOTAL_SIGNAL: "max"},
        "reporter_version": reporter_version,
        "reporter_version_source": REPORTER_VERSION_SOURCE,
        **({"trace_uri": trace_uri} if trace_uri else {}),
        **({"measured_run_id": run_id(measured_run_id)} if measured_run_id else {}),
        "ranks": [
            {"rank": rank, "prompt": "", "repeat": 0, "steps": s[:kept]}
            for rank, s in got.items()
        ],
    }
    try:
        validate(trace)
    except TraceError as err:
        raise StepTraceError(f"the description is not ingestable: {err}") from err
    return trace


def write(trace, out: Path, force=False) -> Path:
    out = Path(out)
    target = out / OUT_NAME
    if target.exists() and not force:
        raise StepTraceError(f"{target} exists; pass --force to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    # Compact, not indented: a serve-length run is 10^5 steps.
    target.write_text(json.dumps(trace, sort_keys=True) + "\n")
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="step_trace", description=__doc__.split("\n")[0])
    ap.add_argument("path", type=Path, help=f"a server log or sidecar, or a directory of {GLOB} / {SIDECAR_GLOB}")  # fmt: skip
    ap.add_argument("--out", type=Path, required=True, help=f"directory to write {OUT_NAME} in")  # fmt: skip
    ap.add_argument("--case", required=True, help="the benchmark case name")
    ap.add_argument("--world-size", type=int, default=1, help="cards the case ran on")
    ap.add_argument("--source", choices=("auto", "log", "sidecar"), default="auto", help="which input to read; auto prefers the sidecars when the path holds them")  # fmt: skip
    ap.add_argument(
        "--engine", type=int, help="engine index, when the log holds several"
    )
    ap.add_argument("--backend", default="", help="backend label for the rows")
    ap.add_argument("--trace-uri", default="", help="where the raw log is kept")
    ap.add_argument("--measured-run-id", default="", help="run_id of the run this serve case was measured by")  # fmt: skip
    ap.add_argument("--force", action="store_true", help=f"overwrite an existing {OUT_NAME}")  # fmt: skip
    args = ap.parse_args(argv)
    source, untimed = args.source, 0
    try:
        if source == "auto":
            # The sidecars win: off cuda the log route has no step to store.
            source = "sidecar" if sidecar_files(args.path) else "log"
        if source == "sidecar":
            records, counts = read_sidecars(args.path)
            trace = emit(records, args.case, args.world_size, args.backend,
                         args.trace_uri, args.measured_run_id,
                         SIDECAR_REPORTER_VERSION)  # fmt: skip
        else:
            records, counts = read_log(args.path, args.case)
            records = one_engine(records, args.engine)
            trace = emit(records, args.case, args.world_size, args.backend,
                         args.trace_uri, args.measured_run_id)  # fmt: skip
        target = write(trace, args.out, args.force)
    except (StepTraceError, OSError) as err:
        print(f"step_trace: {err}", file=sys.stderr)
        return 2
    # Per rank: the ranks of a repeat carry one step set, cut to the shortest.
    got = trace["ranks"][0]["steps"]
    report = {
        "out": str(target),
        "source": source,
        "steps": len(got),
        "prefill": sum(1 for s in got if s["kind"] == RECORD_KIND_PREFILL),
        "decode": sum(1 for s in got if s["kind"] == RECORD_KIND_DECODE),
    }
    if source == "sidecar":
        kept = sum(len(rk["steps"]) for rk in trace["ranks"])
        report |= {
            "ranks": [rk["rank"] for rk in trace["ranks"]],
            "rows": counts["rows"],
            "dropped_malformed": counts["malformed"],
            "trimmed": counts["rows"] - kept,
            "files": counts["files"],
        }
    else:
        # Counted over the engine kept, so the report describes the trace.
        untimed = sum(1 for r in records if not r["dummy"] and r["elapsed_ms"] is None)
        report |= {
            "dropped_dummy": sum(1 for r in records if r["dummy"]),
            "dropped_untimed": untimed,
            "iterations": len(records),
            "log": counts["log"],
        }
    print(json.dumps(report))
    if untimed:
        # vLLM's timing half is conditional; say so rather than lose the count.
        print(
            f"step_trace: {untimed} iteration(s) carried no elapsed "
            "time and are not steps",
            file=sys.stderr,
        )
    if source == "sidecar" and (report["dropped_malformed"] or report["trimmed"]):
        print(
            f"step_trace: dropped {report['dropped_malformed']} unreadable row(s) "
            f"and {report['trimmed']} step(s) past the shortest rank",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
