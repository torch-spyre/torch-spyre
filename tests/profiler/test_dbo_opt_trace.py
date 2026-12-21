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

"""Adding dbo-opt's runs and passes to exported profiler traces.

Device-free: synthetic records, and real CPU-only torch.profiler exports.
"""

import gzip
import json
import logging
import threading
import time
from pathlib import Path

import pytest
import torch
from torch.profiler import ProfilerActivity, profile
from torch.profiler import profiler as torch_profiler

from torch_spyre.profiler import _dbo_opt_trace

BASE_NS = 1_700_000_000_000_000_000  # the synthetic trace's baseTimeNanoseconds
S = 10**9


@pytest.fixture(autouse=True)
def _pass_clock_unwarned(monkeypatch):
    """The pass-clock warning is once per process: each test starts unwarned."""
    monkeypatch.setattr(_dbo_opt_trace, "_told_pass_clock", False)


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _span(
    root: Path,
    kernel: str,
    record: str,
    rank: str,
    t0: float,
    t1: float,
    returncode=0,
    timed_out=False,
    base_ns=BASE_NS,
) -> None:
    _write(
        root / kernel / record / f"dbo-opt.span.rank{rank}.json",
        {
            "start_ns": base_ns + int(t0 * S),
            "end_ns": base_ns + int(t1 * S),
            "duration_ns": int((t1 - t0) * S),
            "returncode": returncode,
            "timed_out": timed_out,
            "kernel": kernel,
            "pid": 4242,
        },
    )


def _passes(
    root: Path,
    kernel: str,
    record: str,
    rank: str,
    t0: float,
    base_ns=BASE_NS,
    extra=(),
) -> None:
    ts = (base_ns + t0 * S) / 1e3
    _write(
        root / kernel / record / f"dbo-opt.passes.rank{rank}.json",
        {
            "traceEvents": [
                {
                    "ph": "X",
                    "cat": "pass",
                    "pid": 777,
                    "tid": 777,
                    "ts": ts,
                    "dur": 100.5,
                    "name": "dbo::(anonymous namespace)::RunSchedulerOnSdscPass",
                },
                {
                    "ph": "X",
                    "cat": "pass",
                    "pid": 777,
                    "tid": 778,
                    "ts": ts + 200,
                    "dur": 50,
                    "name": "mlir::detail::OpToOpPassAdaptor",
                },
                *extra,
            ]
        },
    )


def _trace(path: Path) -> None:
    """A trace covering 0..10 s after BASE_NS, with one sort index of its own."""
    _write(
        path,
        {
            "baseTimeNanoseconds": BASE_NS,
            "traceEvents": [
                {
                    "ph": "M",
                    "name": "process_sort_index",
                    "pid": 100,
                    "tid": 0,
                    "args": {"sort_index": 5},
                },
                {
                    "ph": "X",
                    "name": "ttft",
                    "pid": 100,
                    "tid": 1,
                    "ts": 0,
                    "dur": 10 * 10**6,
                },
            ],
        },
    )


def _read(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return json.load(fh)["traceEvents"]


def _added(events: list[dict]) -> dict[str, dict]:
    """{process name: {"run": run event, "threads": [...], "passes": [...]}}"""
    mine = [
        e for e in events if isinstance(e.get("pid"), int) and e["pid"] >= 990000000
    ]
    out = {}
    for pid in sorted({e["pid"] for e in mine}):
        of = [e for e in mine if e["pid"] == pid]
        name = next(e["args"]["name"] for e in of if e["name"] == "process_name")
        out[name] = {
            "run": next(e for e in of if e.get("cat") == "dbo_run"),
            "threads": [e["args"]["name"] for e in of if e["name"] == "thread_name"],
            "passes": [e for e in of if e.get("cat") == "dbo_pass"],
            "sort": next(
                e["args"]["sort_index"] for e in of if e["name"] == "process_sort_index"
            ),
        }
    return out


def test_runs_of_this_rank_inside_the_trace_are_added(tmp_path, caplog):
    root, trace = tmp_path / "spyre-pass-timing", tmp_path / "trace.json"
    _trace(trace)
    _span(root, "k_ok", "b1", "1", 1.0, 2.3)
    _passes(root, "k_ok", "b1", "1", 1.1)
    _span(root, "k_fail", "b2", "1", 3.0, 3.4, returncode=3)
    _span(root, "k_hang", "b3", "1", 4.0, 5.0, returncode=None, timed_out=True)
    _span(root, "k_died", "b4", "1", 5.5, 5.6, returncode=None)
    _passes(root, "k_nospan", "b5", "1", 6.1)
    _span(root, "k_early", "b6", "1", -0.5, 0.2)  # starts before the trace
    _span(root, "k_later", "b7", "1", 20.0, 21.0)  # outside the trace
    _span(root, "k_rank0", "b8", "0", 1.0, 2.0)  # another rank
    _write(root / "k_bad" / "b9" / "dbo-opt.span.rank1.json", [])
    _span(root, "k_badev", "b10", "1", 8.0, 8.5)
    _passes(
        root,
        "k_badev",
        "b10",
        "1",
        8.1,
        extra=[{"ph": "X", "name": "NoTid", "ts": 1.0, "dur": 1.0}],
    )

    with caplog.at_level(logging.WARNING, logger=_dbo_opt_trace.__name__):
        assert _dbo_opt_trace.add_backend_runs(str(trace), str(root), "1") == 7

    added = _added(_read(trace))
    assert sorted(added) == sorted(
        [
            "dbo-opt: k_ok (rank 1)",
            "dbo-opt: k_fail (rank 1) [exit 3]",
            "dbo-opt: k_hang (rank 1) [timed out]",
            "dbo-opt: k_died (rank 1) [did not finish]",
            "dbo-opt: k_nospan (rank 1)",
            "dbo-opt: k_early (rank 1)",
            "dbo-opt: k_badev (rank 1)",
        ]
    )
    ok = added["dbo-opt: k_ok (rank 1)"]
    # The span gives the run, on the trace's clock (us from baseTimeNanoseconds).
    assert (ok["run"]["ts"], ok["run"]["dur"]) == (1_000_000.0, 1_300_000.0)
    assert ok["run"]["args"]["status"] == "ok"
    assert ok["run"]["args"]["dbo_opt_pid"] == 777
    assert ok["run"]["args"]["worker_pid"] == 4242
    assert ok["threads"] == ["dbo-opt run", "main", "worker 1"]
    first = min(ok["passes"], key=lambda e: e["ts"])
    assert first["name"] == "RunSchedulerOnSdscPass"
    assert first["args"]["pass"] == "dbo::(anonymous namespace)::RunSchedulerOnSdscPass"
    assert (first["ts"], first["dur"]) == (1_100_000.0, 100.5)
    # Without a span, the run spans its passes.
    nospan = added["dbo-opt: k_nospan (rank 1)"]["run"]
    assert nospan["args"]["status"] == "no span"
    assert nospan["ts"] <= 6_100_000.0 and nospan["ts"] + nospan["dur"] >= 6_100_250.0
    assert len(added["dbo-opt: k_badev (rank 1)"]["passes"]) == 2
    # After the trace's own processes, in start order.
    sorts = [v["sort"] for v in sorted(added.values(), key=lambda v: v["run"]["ts"])]
    assert sorts == list(range(6, 13))
    assert "not a JSON object" in caplog.text
    assert "1 malformed event(s)" in caplog.text


def test_gzipped_trace_is_rewritten_gzipped(tmp_path):
    root = tmp_path / "spyre-pass-timing"
    plain, gz = tmp_path / "trace.json", tmp_path / "trace.json.gz"
    _trace(plain)
    with gzip.open(gz, "wt") as fh:
        fh.write(plain.read_text())
    _span(root, "k", "b", "0", 1.0, 2.0)
    assert _dbo_opt_trace.add_backend_runs(str(gz), str(root), "0") == 1
    assert list(_added(_read(gz))) == ["dbo-opt: k (rank 0)"]


def test_nothing_to_add_leaves_the_trace_alone(tmp_path):
    trace = tmp_path / "trace.json"
    _trace(trace)
    before = trace.read_bytes()
    root = tmp_path / "spyre-pass-timing"
    _span(root, "k", "b", "0", 20.0, 21.0)  # outside the trace
    assert _dbo_opt_trace.add_backend_runs(str(trace), str(root), "0") == 0
    assert _dbo_opt_trace.add_backend_runs(str(trace), str(tmp_path / "none"), "0") == 0
    assert trace.read_bytes() == before


@pytest.fixture
def fresh_hook():
    """Install the hook from scratch, and take it out again afterwards."""
    original = torch_profiler._KinetoProfile.export_chrome_trace
    _dbo_opt_trace._installed = False
    _dbo_opt_trace._told_nothing_added = False
    yield
    torch_profiler._KinetoProfile.export_chrome_trace = original
    _dbo_opt_trace._installed = False
    _dbo_opt_trace._told_nothing_added = False


def _profile_something():
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        torch.ones(8) + 1
    return prof


def test_exported_trace_gets_the_runs(tmp_path, fresh_hook):
    """A real CPU-only export: the run recorded during the profile is added."""
    root = tmp_path / "spyre-pass-timing"
    start = time.time_ns()
    prof = _profile_something()
    end = time.time_ns()
    _span(root, "k", "b", "0", 0, (end - start) / S, base_ns=start)
    _passes(root, "k", "b", "0", 0, base_ns=start)
    _dbo_opt_trace.install(lambda: (str(root), "0"))
    _dbo_opt_trace.install(lambda: None)  # installed once: the first one stays

    trace = tmp_path / "trace.json"
    prof.export_chrome_trace(str(trace))
    events = _read(trace)
    added = _added(events)
    assert list(added) == ["dbo-opt: k (rank 0)"]
    assert len(added["dbo-opt: k (rank 0)"]["passes"]) == 2
    # The profiler's own events are still there.
    assert any(e.get("name") == "aten::add" for e in events)


def test_export_is_untouched_when_nothing_is_asked(tmp_path, fresh_hook):
    root = tmp_path / "spyre-pass-timing"
    start = time.time_ns()
    prof = _profile_something()
    _span(root, "k", "b", "0", 0, (time.time_ns() - start) / S, base_ns=start)
    _dbo_opt_trace.install(lambda: None)
    trace = tmp_path / "trace.json"
    prof.export_chrome_trace(str(trace))
    assert _added(_read(trace)) == {}


def test_a_failure_never_fails_the_export(tmp_path, fresh_hook, caplog):
    def broken():
        raise RuntimeError("boom")

    prof = _profile_something()
    _dbo_opt_trace.install(broken)
    trace = tmp_path / "trace.json"
    with caplog.at_level(logging.WARNING, logger=_dbo_opt_trace.__name__):
        prof.export_chrome_trace(str(trace))
    assert any(e.get("name") == "aten::add" for e in _read(trace))
    assert "dbo-opt runs not added" in caplog.text


def test_passes_off_the_wall_clock_are_warned_about_once(tmp_path, caplog):
    """A pass trace whose ts is not epoch microseconds (here: seconds since some
    other zero, as a steady clock gives) lies outside its run's span. Its runs are
    still added, but once per process a warning says the passes are misplaced;
    passes inside their span, given a second of slack, say nothing."""
    root, trace = tmp_path / "records", tmp_path / "trace.json"
    _trace(trace)
    _span(root, "k_ok", "b0", "0", 1.0, 2.0)
    _passes(root, "k_ok", "b0", "0", 2.5)  # within the slack
    for i in (1, 2):
        _span(root, f"k_{i}", f"b{i}", "0", 3.0 + i, 3.5 + i)
        _passes(root, f"k_{i}", f"b{i}", "0", 3.1 + i, base_ns=0)
    with caplog.at_level(logging.WARNING, logger=_dbo_opt_trace.__name__):
        assert _dbo_opt_trace.add_backend_runs(str(trace), str(root), "0") == 3
    told = [
        r.getMessage() for r in caplog.records if "not inside its run" in r.getMessage()
    ]
    assert len(told) == 1
    assert "k_1" in told[0] and "k_ok" not in told[0]


def test_only_this_process_runs_are_added(tmp_path):
    """Each process records under a root of its own (``<pid>-<ns>``): a trace
    gets the runs under the root it is given, not another process's, even of
    the same rank and inside the trace."""
    parent, trace = tmp_path / "spyre-pass-timing-1000", tmp_path / "trace.json"
    mine, other = parent / "111-1", parent / "222-2"
    _trace(trace)
    _span(mine, "k_mine", "b", "0", 1.0, 2.0)
    _span(other, "k_other", "b", "0", 1.0, 2.0)
    assert _dbo_opt_trace.add_backend_runs(str(trace), str(mine), "0") == 1
    assert list(_added(_read(trace))) == ["dbo-opt: k_mine (rank 0)"]


def test_installed_once_when_first_compiles_race(fresh_hook, monkeypatch):
    """Threads whose first compiles ask at the same time wrap the export once, so
    no trace gets its runs twice."""
    wrapped = []
    monkeypatch.setattr(
        _dbo_opt_trace,
        "_wrap_export_chrome_trace",
        lambda records: (time.sleep(0.01), wrapped.append(records)),
    )
    start = threading.Barrier(8)

    def first_compile():
        start.wait()
        _dbo_opt_trace.install(lambda: None)

    threads = [threading.Thread(target=first_compile) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(wrapped) == 1


def test_an_export_without_runs_says_where_they_are_once(tmp_path, fresh_hook, caplog):
    root = tmp_path / "records"
    first, second = _profile_something(), _profile_something()
    _dbo_opt_trace.install(lambda: (str(root), "0"))
    with caplog.at_level(logging.WARNING, logger=_dbo_opt_trace.__name__):
        first.export_chrome_trace(str(tmp_path / "a.json"))
        second.export_chrome_trace(str(tmp_path / "b.json"))
    told = [
        r.getMessage() for r in caplog.records if "no dbo-opt run" in r.getMessage()
    ]
    assert len(told) == 1
    assert str(root) in told[0] and "a.json" in told[0]


def test_trace_start_is_on_the_epoch_clock():
    """The pre-check compares the profile's start with the runs' wall-clock
    spans, so it must be epoch nanoseconds: on another clock every export would
    find no run and add nothing."""
    before = time.time_ns()
    prof = _profile_something()
    after = time.time_ns()
    start = _dbo_opt_trace._trace_start_ns(prof)
    assert start is not None
    assert before - S <= start <= after


def test_install_never_fails_when_torch_cannot_be_wrapped(
    monkeypatch, fresh_hook, caplog
):
    """A torch whose profiler is laid out otherwise: a warning, no exception, and
    no retry on the next compile."""
    monkeypatch.setattr(torch_profiler, "_KinetoProfile", type("Other", (), {}))
    with caplog.at_level(logging.WARNING, logger=_dbo_opt_trace.__name__):
        _dbo_opt_trace.install(lambda: None)
        _dbo_opt_trace.install(lambda: None)
    assert caplog.text.count("will not be added to profiler traces") == 1


def test_an_interrupted_rewrite_leaves_the_trace_as_it_was(tmp_path, monkeypatch):
    root, trace = tmp_path / "spyre-pass-timing", tmp_path / "trace.json"
    _trace(trace)
    _span(root, "k", "b", "0", 1.0, 2.0)
    before = trace.read_bytes()

    def interrupted(obj, fh, *args, **kwargs):
        fh.write('{"baseTime')  # part of the trace, then the interruption
        raise KeyboardInterrupt

    monkeypatch.setattr(_dbo_opt_trace.json, "dump", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _dbo_opt_trace.add_backend_runs(str(trace), str(root), "0")
    assert trace.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "spyre-pass-timing",
        "trace.json",
    ]


def test_the_rewrite_keeps_the_trace_file_mode(tmp_path):
    root, trace = tmp_path / "spyre-pass-timing", tmp_path / "trace.json"
    _trace(trace)
    trace.chmod(0o640)
    _span(root, "k", "b", "0", 1.0, 2.0)
    assert _dbo_opt_trace.add_backend_runs(str(trace), str(root), "0") == 1
    assert trace.stat().st_mode & 0o777 == 0o640


def test_trace_not_read_when_no_run_can_be_in_it(tmp_path, monkeypatch):
    """With the profile's start known, records of earlier runs alone do not make
    the export read (or rewrite) the trace, nor any pass trace."""
    root = tmp_path / "spyre-pass-timing"
    _span(root, "old", "b", "0", 1.0, 2.0)  # long before the profile
    _passes(root, "old", "b", "0", 1.1)
    trace = tmp_path / "not-even-json.json"
    trace.write_text("not json")
    loaded = []
    monkeypatch.setattr(_dbo_opt_trace, "_load_passes", loaded.append)
    since = BASE_NS + 3600 * S
    assert _dbo_opt_trace.add_backend_runs(str(trace), str(root), "0", since) == 0
    assert loaded == []
    assert trace.read_text() == "not json"


def test_pass_traces_are_read_only_for_runs_in_the_trace(tmp_path, monkeypatch):
    root, trace = tmp_path / "spyre-pass-timing", tmp_path / "trace.json"
    _trace(trace)
    _span(root, "inside", "b1", "0", 1.0, 2.0)
    _passes(root, "inside", "b1", "0", 1.1)
    _span(root, "before", "b2", "0", -100.0, -90.0)
    _passes(root, "before", "b2", "0", -99.0)
    loaded = []
    real = _dbo_opt_trace._load_passes

    def spy(path):
        loaded.append(Path(path).parent.parent.name)
        return real(path)

    monkeypatch.setattr(_dbo_opt_trace, "_load_passes", spy)
    assert _dbo_opt_trace.add_backend_runs(str(trace), str(root), "0") == 1
    assert loaded == ["inside"]
