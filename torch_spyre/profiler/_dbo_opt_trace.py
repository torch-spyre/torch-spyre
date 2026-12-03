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

"""Add each dbo-opt run, and its passes, to an exported profiler trace.

dbo-opt runs in Inductor's compile-pool workers, which the profiler cannot see.
With ``SPYRE_BACKEND_PASS_TIMING=1`` each run is recorded under
``<Inductor cache dir>/spyre-pass-timing/<kernel>/<bundle dir name>/`` (see
``torch_spyre.execution.async_compile``): ``dbo-opt.span.rank<N>.json``, the run,
and ``dbo-opt.passes.rank<N>.json``, its passes. Both are on the wall clock a
profiler trace is on (``baseTimeNanoseconds`` plus ``ts`` in microseconds).

``install`` wraps ``torch.profiler``'s ``export_chrome_trace`` (which
``tensorboard_trace_handler`` also calls) so that, once the trace is written,
every run of this process's rank that overlaps it is added: one process per run,
``dbo-opt: <kernel> (rank N)``, with a ``dbo-opt run`` row and one row per
dbo-opt thread (``main``, then ``worker 1``, ... in the order they first ran a
pass).
"""

import functools
import gzip
import json
import logging
import math
import os
from collections.abc import Callable
from typing import Any

_log = logging.getLogger(__name__)

_PID_BASE = 990000000  # far above any real pid (Linux pid_max is at most 2**22)
_RUN_TID = 0  # the "dbo-opt run" row; real thread ids are never 0
_installed = False


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _open(path: str, mode: str):
    return gzip.open(path, mode + "t") if path.endswith(".gz") else open(path, mode)


def _load_object(path: str) -> dict | None:
    """The JSON object in ``path``, or None (logged) when it is not one."""
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        _log.warning("dbo-opt record %s skipped: %s", path, exc)
        return None
    if not isinstance(data, dict):
        _log.warning("dbo-opt record %s skipped: not a JSON object", path)
        return None
    return data


def _load_passes(path: str) -> list[dict]:
    """The well-formed pass events of one pass trace."""
    data = _load_object(path)
    events = data.get("traceEvents") if data is not None else None
    if not isinstance(events, list):
        return []
    passes = [
        e
        for e in events
        if isinstance(e, dict)
        and e.get("ph") == "X"
        and _is_num(e.get("ts"))
        and _is_num(e.get("dur"))
        and isinstance(e.get("tid"), int)
    ]
    if len(passes) < len(events):
        _log.warning(
            "dbo-opt record %s: %d malformed event(s) skipped",
            path,
            len(events) - len(passes),
        )
    return passes


def _collect_runs(root: str, rank: str) -> list[dict]:
    """Every run of this rank recorded under ``root``."""
    runs: list[dict] = []
    if not os.path.isdir(root):
        return runs
    for kernel in sorted(os.scandir(root), key=lambda d: d.name):
        if not kernel.is_dir():
            continue
        for record in sorted(os.scandir(kernel.path), key=lambda d: d.name):
            span_path = os.path.join(record.path, f"dbo-opt.span.rank{rank}.json")
            passes_path = os.path.join(record.path, f"dbo-opt.passes.rank{rank}.json")
            span = _load_object(span_path) if os.path.exists(span_path) else None
            if span is not None and not (
                _is_num(span.get("start_ns")) and _is_num(span.get("end_ns"))
            ):
                _log.warning("dbo-opt record %s skipped: no start_ns/end_ns", span_path)
                span = None
            passes = _load_passes(passes_path) if os.path.exists(passes_path) else []
            if span is not None:
                start_ns, end_ns = int(span["start_ns"]), int(span["end_ns"])
            elif passes:
                start_ns = math.floor(min(p["ts"] for p in passes) * 1e3)
                end_ns = math.ceil(max(p["ts"] + p["dur"] for p in passes) * 1e3)
            else:
                continue
            runs.append(
                {
                    "kernel": str((span or {}).get("kernel") or kernel.name),
                    "record": record.path,
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "span": span,
                    "passes": passes,
                }
            )
    return runs


def _status(span: dict | None) -> str:
    if span is None:
        return "no span"
    if span.get("timed_out"):
        return "timed out"
    returncode = span.get("returncode")
    if returncode is None:
        return "did not finish"
    return "ok" if returncode == 0 else f"exit {returncode}"


def _run_events(
    run: dict, pid: int, sort_index: int, rank: str, base_ns: int
) -> list[dict]:
    """One run as a process of its own, in Chrome-trace events."""
    status = _status(run["span"])
    name = f"dbo-opt: {run['kernel']} (rank {rank})"
    if status not in ("ok", "no span"):
        name += f" [{status}]"

    def meta(kind: str, tid: int, **args: Any) -> dict:
        return {"ph": "M", "name": kind, "pid": pid, "tid": tid, "args": args}

    passes = run["passes"]
    events = [
        meta("process_name", 0, name=name),
        meta("process_sort_index", 0, sort_index=sort_index),
        meta("thread_name", _RUN_TID, name="dbo-opt run"),
        meta("thread_sort_index", _RUN_TID, sort_index=-1),
        {
            "ph": "X",
            "cat": "dbo_run",
            "name": f"dbo-opt:{run['kernel']}",
            "pid": pid,
            "tid": _RUN_TID,
            "ts": (run["start_ns"] - base_ns) / 1e3,
            "dur": max(run["end_ns"] - run["start_ns"], 0) / 1e3,
            "args": {
                "kernel": run["kernel"],
                "status": status,
                "record": run["record"],
                "dbo_opt_pid": passes[0].get("pid") if passes else None,
                "worker_pid": (run["span"] or {}).get("pid"),
            },
        },
    ]
    first: dict[int, float] = {}
    for p in passes:
        first[p["tid"]] = min(first.get(p["tid"], p["ts"]), p["ts"])
    for i, tid in enumerate(sorted(first, key=first.__getitem__)):
        events.append(
            meta("thread_name", tid, name="main" if i == 0 else f"worker {i}")
        )
        events.append(meta("thread_sort_index", tid, sort_index=i))
    base_us = base_ns / 1e3
    for p in passes:
        full = str(p.get("name", "pass"))
        events.append(
            {
                "ph": "X",
                "cat": "dbo_pass",
                "name": full if "<" in full else full.rsplit("::", 1)[-1],
                "pid": pid,
                "tid": p["tid"],
                "ts": p["ts"] - base_us,
                "dur": p["dur"],
                "args": {"kernel": run["kernel"], "pass": full},
            }
        )
    return events


def add_backend_runs(trace_path: str, root: str, rank: str) -> int:
    """Add the dbo-opt runs under ``root`` of ``rank`` that overlap the trace.

    Rewrites ``trace_path`` (gzipped if its name ends in ``.gz``) and returns how
    many runs were added; the file is left as it was when there are none.
    """
    with _open(trace_path, "r") as fh:
        data = json.load(fh)
    events = data.get("traceEvents") if isinstance(data, dict) else None
    if not isinstance(events, list) or not _is_num(data.get("baseTimeNanoseconds")):
        return 0
    base_ns = int(data["baseTimeNanoseconds"])
    extents = [
        (e["ts"], e["ts"] + e.get("dur", 0))
        for e in events
        if isinstance(e, dict) and _is_num(e.get("ts")) and _is_num(e.get("dur", 0))
    ]
    if not extents:
        return 0
    lo = min(start for start, _ in extents)
    hi = max(end for _, end in extents)
    runs = sorted(
        (
            r
            for r in _collect_runs(root, rank)
            if (r["end_ns"] - base_ns) / 1e3 >= lo
            and (r["start_ns"] - base_ns) / 1e3 <= hi
        ),
        key=lambda r: r["start_ns"],
    )
    if not runs:
        return 0
    sort_base = 1 + max(
        (
            e["args"]["sort_index"]
            for e in events
            if isinstance(e, dict)
            and e.get("name") == "process_sort_index"
            and isinstance(e.get("args"), dict)
            and _is_num(e["args"].get("sort_index"))
        ),
        default=0,
    )
    for i, run in enumerate(runs):
        events.extend(_run_events(run, _PID_BASE + i, sort_base + i, rank, base_ns))
    with _open(trace_path, "w") as fh:
        json.dump(data, fh)
    return len(runs)


def install(records: Callable[[], tuple[str, str] | None]) -> None:
    """Make ``export_chrome_trace`` add the dbo-opt runs to every trace it writes.

    ``records`` is asked at each export for ``(records root, rank)``, or None
    when nothing is to be added. Installed once; an export never fails because
    of it.
    """
    global _installed
    if _installed:
        return
    from torch.profiler import profiler as torch_profiler

    original = torch_profiler._KinetoProfile.export_chrome_trace

    @functools.wraps(original)
    def export_chrome_trace(self, path: str, *args: Any, **kwargs: Any) -> Any:
        result = original(self, path, *args, **kwargs)
        try:
            where = records()
            if where is not None and os.path.exists(path):
                add_backend_runs(path, *where)
        except Exception as exc:  # a measurement must never fail an export
            _log.warning("dbo-opt runs not added to %s: %s", path, exc)
        return result

    torch_profiler._KinetoProfile.export_chrome_trace = export_chrome_trace
    _installed = True
