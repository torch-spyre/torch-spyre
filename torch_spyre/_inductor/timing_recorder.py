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


"""Structured timing records for the compiler frontend.

The INFO-level ``elapsed <ms> <pass>`` line in passes.py is readable but not
comparable: it carries no graph sizes, no run metadata, and only covers one of
the six pass pipelines. This records the same regions as JSON instead, so a
baseline taken today can be compared against one taken after a change.

The record is off unless ``config.timing``. Enable it with ``TORCH_SPYRE_TIMING=1``
and point ``TORCH_SPYRE_TIMING_OUT`` at a path to get a record (separately,
``TORCH_SPYRE_TIMING_TRACE=1`` makes each region a ``torch.profiler`` span while
a profiler records; see ``stage``)::

    {"meta": {...},
     "events": [{"name": "pass:CustomPreSchedulingPasses:plan_sharded_hbm",
                 "ordinal": 4, "parent_ordinal": 1,
                 "t_start_ns": ..., "t_end_ns": ...,
                 "inclusive_ns": ..., "self_ns": ...,
                 "meta": {"input_operations": 260, "output_operations": 260}},
                ...]}

``meta`` and ``error`` appear only when non-empty; ``open`` appears only on a
region still running when the record was written.

Event names have three shapes, so a reader can group without a lookup table:
``pipeline:<PipelineClass>``, ``pass:<PipelineClass>:<pass_name>``, and
``stage:<Owner>:<what>`` for a region that is not a pass -- work a pipeline does
around its pass list, or a stage of the compile outside the pipelines entirely.
Owner ``torch`` means an upstream ``dynamo_timed`` phase mirrored into the record
by torch_phases.py, which is how lowering, codegen and tracing are accounted for;
read its module docstring before relying on one of those names.

Frontend time for one compile is a subtraction, not a span, because the backend
runs per kernel from inside codegen::

    pre_backend = stage:compile_fx:spyre_compile.inclusive_ns
                  - sum(stage:SpyreAsyncCompile:backend_compile.inclusive_ns
                        under that compile)

One event name covers every backend invocation, whichever route reached it, with
the compiler named in its ``meta["tool"]``, so the subtraction does not go stale
when an emitter is added.

A process compiling several graphs has one such event per compile, so group by
the enclosing ``stage:compile_fx:spyre_compile`` rather than summing the record.
That region is the compile, not the root: it runs inside the mirrored
``stage:torch:entire_frame_compile``, so a reader must find it by name rather
than by having no parent.

Events nest, so ``inclusive_ns`` double-counts across levels and ``self_ns``
does not. Ordinals are assignment-ordered, which reproduces the wall-clock
timeline of one process even when compiles interleave across threads.

One record is written per process: the configured path gets the pid inserted
before its suffix (``rec.json`` -> ``rec.<pid>.json``), because a compile can
fan out into subprocesses and worker processes that inherit the environment,
and a single shared filename would leave one arbitrary winner.

``RECORDER_VERSION`` identifies the shape of the record above. Bump it when an
existing field changes meaning, is renamed, or is removed -- anything that
would make an older record misread by a reader written against the new shape.
Adding a new event name or a new ``meta`` key does not need a bump; readers
must tolerate unknown names and keys.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, ContextManager, Optional

import torch

from . import config
from .logging_utils import get_inductor_logger


logger = get_inductor_logger("timing")

RECORDER_VERSION = 1


class _DiscardingDict(dict):
    """Swallows writes, so annotating a disabled region retains nothing.

    Covers the three mutators a call site would plausibly reach for. Anything
    else -- ``pop``, ``|=`` -- still behaves like a dict, and would write into a
    process-lifetime object, so keep annotations to these.
    """

    def __setitem__(self, key: Any, value: Any) -> None:
        pass  # Discarded: a disabled region retains nothing.

    def update(self, *args: Any, **kwargs: Any) -> None:
        pass  # Discarded: a disabled region retains nothing.

    def setdefault(self, key: Any, default: Any = None) -> Any:
        return default


@dataclass
class _Event:
    """One timed region."""

    name: str
    ordinal: int
    parent_ordinal: Optional[int]
    t_start_ns: int
    t_end_ns: int = 0
    inclusive_ns: int = 0
    self_ns: int = 0
    meta: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def is_closed(self) -> bool:
        return self.t_end_ns != 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "ordinal": self.ordinal,
            "parent_ordinal": self.parent_ordinal,
            "t_start_ns": self.t_start_ns,
            "t_end_ns": self.t_end_ns,
            "inclusive_ns": self.inclusive_ns,
            "self_ns": self.self_ns,
        }
        if not self.is_closed:
            # Still running when the record was written: its durations are not
            # measurements, and a reader must not sum them.
            out["open"] = True
        if self.meta:
            out["meta"] = dict(self.meta)
        if self.error is not None:
            out["error"] = self.error
        return out


class TimingRecorder:
    """Collects timed regions for one process."""

    def __init__(self) -> None:
        self._events: list[_Event] = []
        self._stack_local = threading.local()
        self._lock = threading.Lock()
        self._next_ordinal = 0
        self.run_meta: dict[str, Any] = {}

    @property
    def events(self) -> tuple[_Event, ...]:
        with self._lock:
            return tuple(self._events)

    def stage(self, name: str, **meta: Any) -> ContextManager[_Event]:
        """Time a region, recording ``meta`` alongside it."""
        return _Region(self, name, meta)

    def set_run_meta(self, **kv: Any) -> None:
        with self._lock:
            self.run_meta.update(kv)

    def append_run_meta(self, key: str, value: Any) -> None:
        """Append to a list-valued run metadata key, creating it if absent."""
        with self._lock:
            self.run_meta.setdefault(key, []).append(value)

    def finalize(self) -> None:
        """Fill in ``self_ns``: inclusive time minus that of direct children.

        A region still open has no duration yet, so it is left at zero and
        excluded from its parent's subtraction -- otherwise an open child would
        drive a closed parent's self time negative.
        """
        # One snapshot for both passes: an event closing between them would be
        # counted in its own self time but missing from its parent's.
        events = self.events
        child_inclusive: dict[int, int] = {}
        for event in events:
            if event.parent_ordinal is None or not event.is_closed:
                continue
            child_inclusive[event.parent_ordinal] = (
                child_inclusive.get(event.parent_ordinal, 0) + event.inclusive_ns
            )
        for event in events:
            if not event.is_closed:
                event.self_ns = 0
                continue
            event.self_ns = event.inclusive_ns - child_inclusive.get(event.ordinal, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": {
                **_run_metadata(),
                **self.run_meta,
                "recorder_version": RECORDER_VERSION,
                "clock": "time.perf_counter_ns",
                "pid": os.getpid(),
            },
            "events": [event.to_dict() for event in self.events],
        }

    def dump_json(self, path: str) -> None:
        """Write the record. Safe to call more than once; each call rewrites it."""
        # The pid is in the temp name, not just in ``path``: an explicit destination
        # passed to dump_and_finalize is written verbatim, so two processes sharing one
        # would otherwise share a temp file and each could rename the other's
        # half-written copy into place -- the exact truncation the rename prevents.
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as handle:
            # default=str: a call site may record a sympy expression or a dtype,
            # and losing the whole record to one unserializable value is worse
            # than recording its repr.
            json.dump(self.to_dict(), handle, separators=(",", ":"), default=str)
        # Rename so a crash mid-write cannot leave a truncated record that a
        # roll-up would silently read as a complete one.
        os.replace(tmp, path)

    def _reset(self) -> None:
        """Drop all state. For tests; the recorder is process-wide."""
        with self._lock:
            self._events = []
            self._next_ordinal = 0
            self._stack_local = threading.local()
            self.run_meta = {}

    def _new_event(self, name: str, meta: dict[str, Any]) -> _Event:
        stack = self._stack()
        with self._lock:
            ordinal = self._next_ordinal
            self._next_ordinal = ordinal + 1
            event = _Event(
                name=name,
                ordinal=ordinal,
                parent_ordinal=stack[-1].ordinal if stack else None,
                t_start_ns=time.perf_counter_ns(),
                meta=meta,
            )
            self._events.append(event)
        stack.append(event)
        return event

    def _close_event(self, event: _Event, error: Optional[str]) -> None:
        event.t_end_ns = time.perf_counter_ns()
        event.inclusive_ns = event.t_end_ns - event.t_start_ns
        if error is not None:
            event.error = error
        stack = self._stack()
        # Unwind to and including this event, but only if it is on this thread's
        # stack: a region entered on another thread, or closed twice, is not, and
        # popping regardless would orphan every open parent -- their children would
        # then record parent_ordinal None and no longer nest under the compile that
        # produced them. Identity, not equality: _Event is a dataclass, so == would
        # match a different event whose fields happen to agree.
        for index in reversed(range(len(stack))):
            if stack[index] is event:
                del stack[index:]
                break

    def _stack(self) -> list[_Event]:
        stack = getattr(self._stack_local, "stack", None)
        if stack is None:
            stack = []
            self._stack_local.stack = stack
        return stack


class _Region:
    __slots__ = ("_recorder", "_name", "_meta", "_event")

    def __init__(
        self, recorder: TimingRecorder, name: str, meta: dict[str, Any]
    ) -> None:
        self._recorder = recorder
        self._name = name
        self._meta = meta
        self._event: Optional[_Event] = None

    def __enter__(self) -> _Event:
        self._event = self._recorder._new_event(self._name, self._meta)
        return self._event

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        assert self._event is not None
        self._recorder._close_event(
            self._event, None if exc is None else f"{exc_type.__name__}: {exc}"
        )


class _NullRegion:
    """Stands in when timing is off, so call sites need no conditional.

    ``__enter__`` hands back a shared event whose ``meta`` discards writes, so
    a call site can annotate it (``event.meta[...] = ...``) without a branch and
    without retaining anything.
    """

    __slots__ = ()

    def __enter__(self) -> _Event:
        return _NULL_EVENT

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


_NULL_EVENT = _Event(
    name="", ordinal=-1, parent_ordinal=None, t_start_ns=0, meta=_DiscardingDict()
)
_NULL_REGION = _NullRegion()

RECORDER = TimingRecorder()


# The profiler stores an int span arg as a C++ int64, and raises when the span
# opens for one outside this range.
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


# The profiler writes a str span arg into the exported trace without escaping
# it: a control character makes the file invalid JSON, a double quote turns the
# value into "None", and a backslash becomes "/". Replace them first, so the
# trace stays valid and the value stays readable.
_SPAN_STR_TABLE = {
    **{code: " " for code in range(0x20)},
    0x7F: " ",
    ord('"'): "'",
    ord("\\"): "/",
}


def _span_arg(value: Any) -> Any:
    """A metadata value as a profiler span arg; None means leave it out.

    bool, int64-sized ints and finite floats pass through, and str with the
    characters the profiler would mangle replaced. None is left out, as the
    profiler would drop it with a warning. Anything else (a sympy expression, a
    dtype, an int too wide for int64, nan, inf) is passed as its str(), as
    dump_json does: the profiler would otherwise warn and drop it, raise when the
    span opens, or write a bare nan/inf that makes the exported trace invalid
    JSON.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and _INT64_MIN <= value <= _INT64_MAX:
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return str(value).translate(_SPAN_STR_TABLE)


_span_failure_warned = False


def _warn_span_failure(name: str, exc: BaseException) -> None:
    global _span_failure_warned
    if _span_failure_warned:
        return
    _span_failure_warned = True
    logger.warning(
        "timing region %s not added to the profiler trace: %s: %s "
        "(further span failures in this process are not reported)",
        name,
        type(exc).__name__,
        exc,
    )


class _ProfilerSpan:
    """A timed region that is also a span in the running torch.profiler trace.

    Wraps the record's region (or the null one when ``timing`` is off), so the
    span opens before it and closes after it, and an exception still closes both
    and propagates. Metadata a call site writes into the event after entering is
    in the record only: the span's args are fixed when it opens.

    A measurement must never be the reason a compile fails, so a span that
    cannot open or close is dropped with one warning and the region runs on. The
    profiler converts the args when the span opens, not when it is built, so
    opening is where a bad arg raises.
    """

    __slots__ = ("_region", "_span", "_name")

    def __init__(self, region: ContextManager[_Event], span: Any, name: str) -> None:
        self._region = region
        self._span: Any = span
        self._name = name

    def __enter__(self) -> _Event:
        try:
            self._span.__enter__()
        except Exception as exc:
            _warn_span_failure(self._name, exc)
            self._span = None
        try:
            return self._region.__enter__()
        except BaseException:
            self._close_span()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self._region.__exit__(exc_type, exc, tb)
        finally:
            self._close_span()

    def _close_span(self) -> None:
        span, self._span = self._span, None
        if span is None:
            return
        try:
            span.__exit__(None, None, None)
        except Exception as exc:
            _warn_span_failure(self._name, exc)


def _profiler_span(
    region: ContextManager[_Event], name: str, meta: dict[str, Any]
) -> ContextManager[_Event]:
    """``region`` as a profiler span too, or ``region`` alone if the span fails."""
    try:
        args = {}
        for key, value in meta.items():
            arg = _span_arg(value)
            if arg is not None:
                args[key] = arg
        if args:
            # input_values must be a tuple or list: None aborts the process from
            # C++ (a TORCH_CHECK in the constructor) rather than raising.
            span = torch._C._profiler._RecordFunctionFast(name, (), args)
        else:
            span = torch._C._profiler._RecordFunctionFast(name)
    except Exception as exc:
        _warn_span_failure(name, exc)
        return region
    return _ProfilerSpan(region, span, name)


def _git_sha(path: str) -> str:
    """Short HEAD sha of the checkout containing ``path``, or "" if there is none."""
    try:
        result = subprocess.run(
            ["git", "-C", path, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha.isalnum() else ""


def _compile_threads() -> Optional[int]:
    """Inductor's worker count, which decides whether a backend region can be ours.

    Read defensively: it is torch's setting, not ours, and a missing one must not
    cost the whole record.
    """
    try:
        from torch._inductor import config as inductor_config

        return int(inductor_config.compile_threads)
    except Exception:
        return None


def _run_metadata() -> dict[str, Any]:
    """Substrate a record was produced on.

    Read when the record is written rather than when the regions were timed, which
    is safe because every field is fixed for the life of the process: the versions
    and paths cannot change, and the config values come from the environment at
    import. A caller that patches config programmatically mid-run is the one case
    where the two differ, and a per-compile fact belongs on that compile's own
    ``stage:compile_fx:spyre_compile`` event instead.

    A record that cannot say which torch-spyre it measured cannot be compared
    against a later one. ``torch_spyre._version`` appends the short sha only for
    a source checkout -- a wheel install reports a bare version -- so ``git_sha``
    is resolved from the loaded package's directory instead. It names whichever
    checkout contains ``torch_spyre_path``, which is torch-spyre for a source
    checkout but need not be for an install nested inside another repository;
    read the two together. Runs once per record written.
    """
    import torch_spyre
    from torch_spyre._version import __version__ as spyre_version

    package_dir = os.path.dirname(os.path.abspath(torch_spyre.__file__))
    return {
        "compile_threads": _compile_threads(),
        "torch_spyre_version": spyre_version,
        "torch_spyre_path": package_dir,
        "git_sha": _git_sha(package_dir),
        # Unconditional: a record that only says "frontend only" when a kernel
        # happened to be skipped cannot be told apart from a normal one. Read
        # when the record is written, which is the value that governed the
        # process unless a caller patched the config mid-run. If per-compile
        # modes ever become real, the flag belongs on each
        # stage:compile_fx:spyre_compile event's meta, not here.
        "frontend_only": config.frontend_only,
        "torch_version": torch.__version__,
        # "Unknown" for a torch built without git metadata, e.g. from an sdist.
        "torch_git_version": torch.version.git_version,
        "python_version": sys.version.split()[0],
    }


def record_path(path: str, pid: Optional[int] = None) -> str:
    """Per-process destination derived from ``path``: ``x.json`` -> ``x.<pid>.json``."""
    stem, suffix = os.path.splitext(path)
    return f"{stem}.{pid if pid is not None else os.getpid()}{suffix}"


#: The single event name every Spyre backend invocation is recorded under, for a
#: reader computing a frontend total. Match it exactly, not by trailing segment:
#: upstream has a ``backend_compile`` phase of its own -- the call into Inductor,
#: recorded as ``stage:torch:backend_compile`` -- and a suffix match would count
#: the entire Inductor compile as backend time and report no frontend at all.
BACKEND_COMPILE_EVENT = "stage:SpyreAsyncCompile:backend_compile"

#: The Spyre compile region: one outermost entry per graph compiled. Exported
#: because finding a compile is the first thing any reader of a record does, and
#: separate readers had each copied this literal for want of anything to import.
COMPILE_EVENT = "stage:compile_fx:spyre_compile"

#: Where graph and FX sizes are reported, one named pipeline each rather than a max
#: over every pipeline: the node pipelines reuse ``input_nodes`` for a *scheduler*
#: node count, so a max over both would mix two units into one metric.
GRAPH_PIPELINE = "pipeline:CustomPreSchedulingPasses"

#: The FX-graph pipeline whose ``input_nodes`` is an FX node count.
#: ``CustomPreGradPasses`` returns before opening its region unless a node carries
#: ``meta["val"]`` on a Spyre device, and the pre-grad graph only carries
#: ``example_value``, so it is absent from every real record. ``CustomPrePasses``
#: is the pipeline that does run.
FX_PIPELINE = "pipeline:CustomPrePasses"


#: Event ``meta`` keys that describe the graph. Any other number on a pass event is a
#: counter, so a counter added to the compiler shows up here with no edit.
_GRAPH_META_KEYS = frozenset(
    "input_operations output_operations input_nodes output_nodes passes".split()
)


#: Suffixes on a counter name that mean it is a duration, not a count. A pass
#: reports both through the same ``meta`` dict, and the name is the only thing
#: that distinguishes them: ``read_writes.extract_ns`` and
#: ``cpsat_solve.solver_wall_s`` are clocks, and they spread 14% and 64% within
#: one point on a real sweep where every count beside them was identical.
#: Emitting them as ``counter.*`` made "the counters are reproducible" false of
#: the prefix as a whole, which is the one property the counters are read for.
#: They go under ``duration.*`` instead, and anything else a pass adds is still
#: a counter with no edit here.
_DURATION_SUFFIXES = ("_ns", "_s", "_ms", "_us", "_wall_s")


def counter_metric_key(name: str) -> str:
    """``counter.<name>`` for a count, ``duration.<name>`` for a clock."""
    prefix = "duration" if name.endswith(_DURATION_SUFFIXES) else "counter"
    return f"{prefix}.{name}"


def metric_key(event_name: str) -> str:
    """``stage:Owner:what`` -> ``stage.Owner.what_ms``, safe as a warehouse Map key.

    Each region also gets a ``..._self_ms`` sibling. New metric names are additive, so
    a reader written against an older rows file keeps working and simply does not see
    them.
    """
    return event_name.replace(":", ".") + "_ms"


def _has_ancestor(
    event: dict[str, Any], ordinals: set[int], parent_of: dict[int, Any]
) -> bool:
    """Whether this event is inside another event of the same name.

    Walks the whole parent chain rather than checking the immediate parent: a
    region can recurse with other regions in between, and ``GraphLowering.run``
    does. ``seen`` stops a cyclic chain: the recorder cannot emit one, because a
    parent is always allocated before its child, but this reads records off disk
    and hanging on a corrupt one is worse than failing on it.
    """
    parent, seen = event["parent_ordinal"], set()
    while parent is not None and parent not in seen:
        if parent in ordinals:
            return True
        seen.add(parent)
        parent = parent_of.get(parent)
    return False


def summarize_events(
    events: list[dict[str, Any]], meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    """One process's record, interpreted: what compiled, how long, how much work.

    The read side of this module: it writes these events, and this turns them back
    into facts. Pure, and takes plain dicts, so one implementation serves a live
    in-process read and a record loaded off disk, and no consumer has to rebuild
    it from the event names.

    Durations are nanoseconds, as the events are. ``backend_ns`` is None when no
    backend region was recorded at all: a backend that ran and took no measurable
    time and a backend that never ran are different facts, and only one of them is
    a measurement.

    ``meta`` is the record's run metadata when the caller has it. Without it the
    warnings cannot separate a deliberate frontend-only run from a backend that
    ran on a thread the recorder never saw, because neither records a region.
    """
    closed = [e for e in events if not e.get("open")]
    parent_of = {e["ordinal"]: e.get("parent_ordinal") for e in closed}
    by_name: dict[str, list[dict[str, Any]]] = {}
    for event in closed:
        by_name.setdefault(event["name"], []).append(event)

    def outermost(name: str) -> list[dict[str, Any]]:
        group = by_name.get(name, [])
        ordinals = {e["ordinal"] for e in group}
        return [e for e in group if not _has_ancestor(e, ordinals, parent_of)]

    compile_ordinals = {e["ordinal"] for e in by_name.get(COMPILE_EVENT, [])}
    total_ns = sum(e["inclusive_ns"] for e in outermost(COMPILE_EVENT))

    # Only backend time inside a compile comes off the total, because only that
    # time is inside the total it is being subtracted from.
    backend_ns: int | None = None
    if BACKEND_COMPILE_EVENT in by_name:
        backend_ns = sum(
            e["inclusive_ns"]
            for e in outermost(BACKEND_COMPILE_EVENT)
            if _has_ancestor(e, compile_ordinals, parent_of)
        )

    regions: dict[str, int] = {}
    self_ns: dict[str, int] = {}
    for name, group in by_name.items():
        if not name.startswith(("stage:", "pass:", "pipeline:")):
            continue
        regions[name] = sum(e["inclusive_ns"] for e in outermost(name))
        self_ns[name] = sum(int(e.get("self_ns", 0)) for e in group)

    counters: dict[str, float] = {}
    per_region: dict[str, float] = {}
    for event in closed:
        name = event["name"]
        if not name.startswith(("pass:", "stage:")):
            continue
        base = metric_key(name)[: -len("_ms")]
        # A pass's counts are per-instance measurements of one thing, so they sum
        # under a bare key. A stage's are keyed by region, because two stages can
        # carry one key for different things and summing those reports neither.
        # Pipelines repeat the totals of the passes inside them, so they stay out
        # of the summed view and remain in the per-region one.
        summed_prefix: str | None = None
        if name.startswith("pass:"):
            summed_prefix = ""
        elif name.startswith("stage:"):
            summed_prefix = name[len("stage:") :].replace(":", ".") + "."
        for key, value in (event.get("meta") or {}).items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if key in _GRAPH_META_KEYS:
                sized = f"{base}.{key}"
                per_region[sized] = per_region.get(sized, 0.0) + float(value)
                continue
            full = f"{base}.{counter_metric_key(key)}"
            per_region[full] = per_region.get(full, 0.0) + float(value)
            if summed_prefix is not None:
                summed = summed_prefix + key
                counters[summed] = counters.get(summed, 0) + value

    def largest(pipeline: str, key: str) -> int | None:
        sizes = [
            (e.get("meta") or {})[key]
            for e in by_name.get(pipeline, [])
            if key in (e.get("meta") or {})
        ]
        return max(sizes) if sizes else None

    warnings: list[str] = []
    if not compile_ordinals:
        warnings.append("no compile region recorded, so there is nothing to time")
    elif not any(name.startswith("pass:") for name in by_name):
        warnings.append(
            "a compile was timed but recorded no pass regions, which is what a warm "
            "Inductor FX graph cache looks like: clear it to measure the frontend"
        )
    if compile_ordinals and backend_ns is None and meta is not None:
        if not meta.get("frontend_only"):
            threads = meta.get("compile_threads")
            warnings.append(
                "no backend region was recorded while frontend_only is off, so "
                "frontend_ns has absorbed the backend"
                + (
                    f": compile_threads is {threads}, and a backend compile on "
                    "another thread does not share the recorder"
                    if isinstance(threads, int) and threads > 1
                    else ""
                )
            )
    if backend_ns is not None and backend_ns > total_ns:
        warnings.append(
            f"backend regions total {backend_ns} ns inside compiles totalling "
            f"{total_ns} ns, which a sound record cannot do; frontend_ns is "
            "reported as 0 rather than negative"
        )
    still_open = len(events) - len(closed)
    if still_open:
        warnings.append(
            f"{still_open} region(s) were still open when this record was taken; "
            "their durations are not measurements and are excluded"
        )

    return {
        "total_ns": total_ns,
        "backend_ns": backend_ns,
        # Clamped, and warned about above: only an unsound record can put more
        # backend time inside the compiles than the compiles themselves took, and
        # a bare subtraction would publish that as a negative frontend time.
        "frontend_ns": max(total_ns - (backend_ns or 0), 0),
        "regions": regions,
        "self_ns": self_ns,
        "counters": counters,
        "per_region": per_region,
        "graph_operations": largest(GRAPH_PIPELINE, "input_operations"),
        "graph_nodes": largest(FX_PIPELINE, "input_nodes"),
        "warnings": warnings,
    }


def is_enabled() -> bool:
    return config.timing


# Spans rest on two private torch names: this flag, which upstream's own
# dynamo_timed spans read too, and torch._C._profiler._RecordFunctionFast, which
# builds them. A torch upgrade can rename either. The flag is read on every
# region, trace on or off, so it is read with a default: a rename then drops the
# spans instead of failing every compile, and a failed span build already falls
# back to the region. Either way TestProfilerSpans in test_timing_recorder.py,
# which runs a real profiler, fails.
def is_trace_enabled() -> bool:
    """Whether regions become spans in a torch.profiler trace that is recording."""
    return (
        getattr(torch.autograd.profiler, "_is_profiler_enabled", False)
        and config.timing_trace
    )


def stage(name: str, **meta: Any) -> ContextManager[_Event]:
    """Time a region when timing is on; otherwise do nothing.

    With ``timing_trace`` on and a profiler recording, the region is also a span
    of the same name in the profiler trace, whether or not ``timing`` is on.
    ``BACKEND_COMPILE_EVENT`` is the exception: its call sites already open a
    ``dbo:<kernel>`` (or ``dbo-opt:<kernel>``) span of their own, in every trace, so a second span
    for the same region would only repeat it.
    """
    region: ContextManager[_Event] = (
        RECORDER.stage(name, **meta) if config.timing else _NULL_REGION
    )
    # is_trace_enabled reads the profiler flag, a plain module attribute, before
    # config.timing_trace, a config read of ~1 us. With no profiler recording, a
    # region costs that call and attribute read more than it did before spans,
    # and never reads the setting or builds a span.
    if is_trace_enabled() and name != BACKEND_COMPILE_EVENT:
        return _profiler_span(region, name, meta)
    return region


def set_run_meta(**kv: Any) -> None:
    if config.timing:
        RECORDER.set_run_meta(**kv)


def append_run_meta(key: str, value: Any) -> None:
    if config.timing:
        RECORDER.append_run_meta(key, value)


def dump_and_finalize(path: Optional[str] = None) -> Optional[str]:
    """Finalize and write this process's record. Returns the path written.

    An explicit ``path`` is written verbatim, so a caller driving this directly
    can name an exact file. The configured destination is shared by every
    process that inherits the environment, so it gets the pid inserted.
    """
    if not config.timing:
        return None
    target = path or (record_path(config.timing_out) if config.timing_out else "")
    if not target:
        return None
    RECORDER.finalize()
    RECORDER.dump_json(target)
    return target


@atexit.register
def _dump_at_exit() -> None:
    # Compilation has no single completion point a record could hang off -- one
    # process may compile many graphs -- so the record is per process.
    try:
        dump_and_finalize()
    except Exception as exc:
        # A measurement must never be the reason a compile-and-run fails, but a
        # record that silently did not appear is worse than a noisy one.
        logger.warning("timing record not written: %s: %s", type(exc).__name__, exc)


__all__ = [
    "BACKEND_COMPILE_EVENT",
    "COMPILE_EVENT",
    "FX_PIPELINE",
    "GRAPH_PIPELINE",
    "counter_metric_key",
    "metric_key",
    "summarize_events",
    "RECORDER",
    "RECORDER_VERSION",
    "TimingRecorder",
    "append_run_meta",
    "dump_and_finalize",
    "is_enabled",
    "is_trace_enabled",
    "record_path",
    "set_run_meta",
    "stage",
]
