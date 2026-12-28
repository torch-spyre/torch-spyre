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

LINKED to the measured run, never sharing its id. The bundle lands under a run
of its own -- the measured run already carries a verdict, so `bundle` refuses a
second bundle against it -- and `--measured-run-id` records which run that was
as `benchmark_runs.props['run.measured_run_id']` on every row. Resolving the
one to the other is the reader's job; see docs/trace-views.md.

Why the engine loop and not a profiler: it needs no profiling build, costs a
log line per step, and is not subject to the AIUPTI trace-buffer ceiling that
truncates a device row part way through a serve-length run. What it buys is the
step axis only -- one engine process reports it, so a run has rank 0 and no
straggler picture. The per-rank, per-kernel half needs real traces.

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
import sys
from pathlib import Path

import regex as re

from .trace_bundle import TraceError, run_id, validate

COMPONENT = "spyre-inference"
OUT_NAME = "trace.json"
GLOB = "*_server.log"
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


def emit(records, case, world_size, backend="", trace_uri="", measured_run_id=""):
    """The `trace.json` description for one serve case, as one rank.

    One rank because one engine process logs these, whatever the tensor
    parallelism: `world_size` is recorded so a reader can see how many cards ran,
    and `v_bench_rank_coverage` will correctly report the run as incomplete
    against it. That is the honest state, not a gap to paper over.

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
    got = steps(records)
    if not got:
        raise StepTraceError(
            "no timed engine iteration was logged (is "
            "--enable-logging-iteration-details on?)"
        )
    trace = {
        "component": COMPONENT,
        "backend": backend,
        "case": {"name": case, "props": {"world_size": world_size}},
        "roles": {"total": TOTAL_SIGNAL},
        # The engine reports one step's elapsed time once; with a single rank the
        # cross-rank rule never fires, and `max` is what a total means anyway.
        "rank_rules": {TOTAL_SIGNAL: "max"},
        "reporter_version": REPORTER_VERSION,
        "reporter_version_source": REPORTER_VERSION_SOURCE,
        **({"trace_uri": trace_uri} if trace_uri else {}),
        **({"measured_run_id": run_id(measured_run_id)} if measured_run_id else {}),
        "ranks": [{"rank": 0, "prompt": "", "repeat": 0, "steps": got}],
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
    ap.add_argument("log", type=Path, help=f"a server log, or a directory of {GLOB}")
    ap.add_argument("--out", type=Path, required=True, help=f"directory to write {OUT_NAME} in")  # fmt: skip
    ap.add_argument("--case", required=True, help="the benchmark case name")
    ap.add_argument("--world-size", type=int, default=1, help="cards the case ran on")
    ap.add_argument(
        "--engine", type=int, help="engine index, when the log holds several"
    )
    ap.add_argument("--backend", default="", help="backend label for the rows")
    ap.add_argument("--trace-uri", default="", help="where the raw log is kept")
    ap.add_argument("--measured-run-id", default="", help="run_id of the run this serve case was measured by")  # fmt: skip
    ap.add_argument("--force", action="store_true", help=f"overwrite an existing {OUT_NAME}")  # fmt: skip
    args = ap.parse_args(argv)
    try:
        records, counts = read_log(args.log, args.case)
        records = one_engine(records, args.engine)
        trace = emit(records, args.case, args.world_size, args.backend,
                     args.trace_uri, args.measured_run_id)  # fmt: skip
        target = write(trace, args.out, args.force)
    except (StepTraceError, OSError) as err:
        print(f"step_trace: {err}", file=sys.stderr)
        return 2
    got = trace["ranks"][0]["steps"]
    # Counted over the engine that was kept, so the report describes the trace.
    dummy = sum(1 for r in records if r["dummy"])
    untimed = sum(1 for r in records if not r["dummy"] and r["elapsed_ms"] is None)
    print(
        json.dumps(
            {
                "out": str(target),
                "steps": len(got),
                "prefill": sum(1 for s in got if s["kind"] == RECORD_KIND_PREFILL),
                "decode": sum(1 for s in got if s["kind"] == RECORD_KIND_DECODE),
                "dropped_dummy": dummy,
                "dropped_untimed": untimed,
                "iterations": len(records),
                "log": counts["log"],
            }
        )
    )
    if untimed:
        # vLLM's timing half is conditional; say so rather than lose the count.
        print(
            f"step_trace: {untimed} iteration(s) carried no elapsed "
            "time and are not steps",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
