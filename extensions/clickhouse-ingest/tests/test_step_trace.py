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

"""step_trace: a serve run's logged engine iterations as a trace description trace_bundle ingests."""

import json

import pytest
from spyre_clickhouse_ingest import step_trace, trace_bundle

CASE = "serve_granite33-8b_tp1_cics"
# The run whose verdict measured the serve case; the step rows only point at it.
MEASURED = "0a3c6f1e-7b2d-5c4a-9e8f-1d2c3b4a5968"


def line(index, ctx_requests=0, ctx_tokens=0, gen_requests=1, gen_tokens=1,
         elapsed_ms=10.0, dummy=False, engine="000", device="AIU", kv=0.4,
         encoder=0, stamp=True):  # fmt: skip
    """One line exactly as vllm/v1/metrics/loggers.py assembles it.

    The timing and `(dummy)` halves are conditional there and sit before the
    comma; the KV cache device is `kv_cache_device`, which is not GPU on an AIU.
    """
    head = "INFO 12-01 10:00:00 [loggers.py:190] " if stamp else ""
    prefix = f"Engine {engine}: " if engine is not None else ""
    timed = (
        "" if elapsed_ms is None else f", iteration elapsed time: {elapsed_ms:.2f} ms"
    )
    enc = (
        f", encoder inputs: {encoder}, encoder output embeddings: {encoder * 256}"
        if encoder
        else ""
    )
    return (
        f"{head}{prefix}Iteration({index}): {ctx_requests} context requests, "
        f"{ctx_tokens} context tokens, {gen_requests} generation requests, "
        f"{gen_tokens} generation tokens{timed}{' (dummy)' if dummy else ''}, "
        f"{device} KV cache usage: {kv:.1f}%{enc}"
    )


def serve_log(decodes=5):
    """A prefill, its decodes, a second request's prefill and its decodes."""
    out = [
        "INFO 12-01 09:59:59 [api_server.py:1] Starting vLLM API server on http://0.0.0.0:8000",
        line(0, ctx_requests=1, ctx_tokens=64, gen_requests=0, gen_tokens=0, elapsed_ms=412.37),
    ]  # fmt: skip
    idx = 1
    for i in range(decodes):
        out.append(line(idx, elapsed_ms=120.0 - i))
        idx += 1
    out.append(line(idx, ctx_requests=1, ctx_tokens=96, elapsed_ms=90.5))
    idx += 1
    for i in range(decodes):
        out.append(line(idx, gen_requests=2, gen_tokens=2, elapsed_ms=130.0 - i))
        idx += 1
    out.append(
        "INFO 12-01 10:05:00 [loggers.py:12] Avg prompt throughput: 0.0 tokens/s"
    )
    return "\n".join(out) + "\n"


def written(tmp_path, text, name=f"{CASE}_server.log"):
    (tmp_path / name).write_text(text)
    return tmp_path / name


def srow(index, step_ms=40.0, ctx_requests=0, ctx_tokens=0, gen_requests=4,
         gen_tokens=4):  # fmt: skip
    """One row exactly as the worker's `StepTraceWriter` appends it."""
    return {
        "index": index,
        "kind": "ttft" if ctx_requests else "itl",
        "step_ms": step_ms,
        "ctx_requests": ctx_requests,
        "ctx_tokens": ctx_tokens,
        "gen_requests": gen_requests,
        "gen_tokens": gen_tokens,
    }


def serve_rows(decodes=5, slower=0.0):
    """What serve_log() logs, timed by the worker instead; `slower` per rank."""
    out = [srow(0, 412.37 + slower, ctx_requests=1, ctx_tokens=64, gen_requests=0,
                gen_tokens=0)]  # fmt: skip
    idx = 1
    for i in range(decodes):
        out.append(srow(idx, 120.0 - i + slower, gen_requests=1, gen_tokens=1))
        idx += 1
    out.append(srow(idx, 90.5 + slower, ctx_requests=1, ctx_tokens=96))
    idx += 1
    for i in range(decodes):
        out.append(srow(idx, 130.0 - i + slower, gen_requests=2, gen_tokens=2))
        idx += 1
    return out


def sidecar(directory, rank, pid, rows):
    """`step_trace.rank<N>.<pid>.jsonl` as the worker leaves it; raw lines pass."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"step_trace.rank{rank}.{pid}.jsonl"
    body = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    path.write_text("".join(f"{b}\n" for b in body))
    return path


def served_ranks(directory, world_size=4, pid=5000, decodes=5):
    """One sidecar per rank of a tp<world_size> case, each rank a touch slower."""
    for rank in range(world_size):
        sidecar(directory, rank, pid + rank, serve_rows(decodes, slower=rank))
    return directory


def test_a_realistic_server_log_parses_to_one_step_per_timed_iteration(tmp_path):
    records, counts = step_trace.read_log(written(tmp_path, serve_log()))
    assert counts["iterations"] == 12 and counts["dummy"] == 0
    assert counts["untimed"] == 0 and counts["log"].endswith("_server.log")
    got = step_trace.steps(records)
    assert len(got) == 12
    assert [s["values"]["step_ms"] for s in got[:3]] == [412.37, 120.0, 119.0]
    assert got[0]["values"]["ctx_tokens"] == 64.0
    assert got[-1]["values"]["gen_tokens"] == 2.0


def test_an_iteration_with_a_context_request_is_ttft_and_one_without_is_itl():
    records, _ = step_trace.parse_lines(serve_log())
    got = step_trace.steps(records)
    assert [s["kind"] for s in got[:3]] == ["ttft", "itl", "itl"]
    assert [s["kind"] for s in got if s["index"] == 0] == ["ttft", "itl"]
    assert sum(1 for s in got if s["kind"] == "ttft") == 2


def test_an_iteration_carrying_both_a_prefill_and_decodes_counts_as_ttft():
    records, _ = step_trace.parse_lines(
        line(0, ctx_requests=2, ctx_tokens=130, gen_requests=3, gen_tokens=3)
    )
    assert step_trace.steps(records)[0]["kind"] == "ttft"


def test_a_dummy_iteration_is_dropped_and_counted():
    text = "\n".join(
        [
            line(0, ctx_requests=1, ctx_tokens=8, gen_requests=0, gen_tokens=0),
            line(1, dummy=True),
            line(2, elapsed_ms=None, dummy=True),
            line(3, elapsed_ms=11.0),
        ]
    )
    records, counts = step_trace.parse_lines(text)
    assert counts == {"iterations": 4, "dummy": 2, "untimed": 0}
    got = step_trace.steps(records)
    assert [s["values"]["step_ms"] for s in got] == [10.0, 11.0]


def test_an_iteration_vllm_logged_without_an_elapsed_time_is_dropped_and_counted():
    records, counts = step_trace.parse_lines(
        "\n".join([line(0, elapsed_ms=None), line(1, elapsed_ms=12.0)])
    )
    assert counts["untimed"] == 1 and counts["iterations"] == 2
    assert [s["values"]["step_ms"] for s in step_trace.steps(records)] == [12.0]


def test_step_indexes_are_unique_within_a_kind_and_start_at_zero():
    got = step_trace.steps(step_trace.parse_lines(serve_log())[0])
    keys = [(s["kind"], s["index"]) for s in got]
    assert len(set(keys)) == len(keys)
    for kind in ("ttft", "itl"):
        idx = [s["index"] for s in got if s["kind"] == kind]
        assert idx == list(range(len(idx)))


def test_the_engines_own_counter_is_not_the_step_index():
    """The engine counts across both kinds, so its index is not unique per kind."""
    records, _ = step_trace.parse_lines(serve_log(decodes=2))
    assert [r["index"] for r in records] == list(range(6))
    assert [(s["kind"], s["index"]) for s in step_trace.steps(records)] == [
        ("ttft", 0),
        ("itl", 0),
        ("itl", 1),
        ("ttft", 1),
        ("itl", 2),
        ("itl", 3),
    ]


def test_the_first_step_of_each_kind_is_cold_and_the_rest_are_warm():
    got = step_trace.steps(step_trace.parse_lines(serve_log())[0])
    assert [(s["kind"], s["index"]) for s in got if s["cold"]] == [
        ("ttft", 0),
        ("itl", 0),
    ]
    assert all(s["cold"] == 0 for s in got if s["index"] > 0)


def test_a_dummy_first_iteration_does_not_spend_the_cold_mark():
    """A dropped step is not a measurement, so the first real step is still cold."""
    records, _ = step_trace.parse_lines(
        "\n".join([line(0, dummy=True), line(1, elapsed_ms=7.0)])
    )
    assert step_trace.steps(records) == [
        {
            "kind": "itl",
            "index": 0,
            "cold": 1,
            "values": {
                "step_ms": 7.0,
                "ctx_requests": 0.0,
                "ctx_tokens": 0.0,
                "gen_requests": 1.0,
                "gen_tokens": 1.0,
            },  # fmt: skip
        }
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "INFO 12-01 10:00:00 [api_server.py:1] Starting vLLM API server\n",
        # The iteration details are off, so only the aggregate loggers ran.
        "Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 1.0 tokens/s\n",
        # Every iteration was a dummy, so nothing the model did was measured.
        line(0, dummy=True) + "\n" + line(1, dummy=True),
        # Logged without the timing half: there is no duration to store.
        line(0, elapsed_ms=None) + "\n" + line(1, elapsed_ms=None),
    ],
)
def test_a_log_with_no_timed_iteration_raises_rather_than_emitting_an_empty_trace(text):
    records, _ = step_trace.parse_lines(text)
    assert step_trace.steps(records) == []
    with pytest.raises(step_trace.StepTraceError, match="no timed engine iteration"):
        step_trace.emit(records, CASE, 1)


@pytest.mark.parametrize(
    "text, match",
    [
        # Torn by a concurrent write, so the line never reached its counts.
        ("Engine 000: Iteration(3): 0 context requ", "no timed engine iteration"),
        # A number the %.2f never writes: the timing half simply does not match.
        (
            "Engine 000: Iteration(0): 0 context requests, 0 context tokens, 1 generation "
            "requests, 1 generation tokens, iteration elapsed time: nan ms, AIU KV cache usage: 0.1%",
            "no timed engine iteration",
        ),  # fmt: skip
        # Two server runs appended into one file: the counter restarted.
        ("\n".join([line(0), line(1), line(0), line(1)]), "more than one server run"),
        ("\n".join([line(0), line(0)]), "more than one server run"),
        # Two engines logging into one file are two step series, not one.
        ("\n".join([line(0, engine="000"), line(0, engine="001")]), "2 engines"),
    ],
)
def test_a_malformed_or_mixed_log_is_refused(text, match):
    with pytest.raises(step_trace.StepTraceError, match=match):
        records, _ = step_trace.parse_lines(text)
        step_trace.emit(step_trace.one_engine(records), CASE, 1)


def test_a_line_split_over_two_lines_is_never_spliced_into_a_record():
    halves = "Engine 000: Iteration(3): 0 context requests, 0 context tokens,\n1 generation requests, 1 generation tokens, iteration elapsed time: 5.00 ms, AIU KV cache usage: 0.1%"
    records, counts = step_trace.parse_lines(halves)
    assert (records, counts["iterations"]) == ([], 0)


def test_the_engine_of_a_mixed_log_can_be_named():
    text = "\n".join(
        [
            line(0, engine="000", elapsed_ms=10.0),
            line(0, engine="001", elapsed_ms=20.0),
            line(1, engine="000", elapsed_ms=11.0),
            line(1, engine="001", elapsed_ms=21.0),
        ]
    )
    records, counts = step_trace.parse_lines(text)
    assert counts["iterations"] == 4
    got = step_trace.steps(step_trace.one_engine(records, 1))
    assert [s["values"]["step_ms"] for s in got] == [20.0, 21.0]
    with pytest.raises(step_trace.StepTraceError, match="no iteration of engine 7"):
        step_trace.one_engine(records, 7)


def test_a_log_without_the_engine_prefix_is_read_as_one_engine():
    records, _ = step_trace.parse_lines(
        "\n".join([line(0, engine=None, stamp=False), line(1, engine=None)])
    )
    assert len(step_trace.one_engine(records)) == 2


def test_a_log_of_more_than_max_steps_iterations_raises(monkeypatch):
    monkeypatch.setattr(step_trace, "MAX_STEPS", 25)
    text = "\n".join(line(i) for i in range(26))
    with pytest.raises(step_trace.StepTraceError, match="more than 25 iterations"):
        step_trace.parse_lines(text)
    assert len(step_trace.parse_lines("\n".join(line(i) for i in range(25)))[0]) == 25


def test_the_emitted_description_is_one_rank_and_passes_the_bundle_validation():
    records, _ = step_trace.parse_lines(serve_log())
    trace = step_trace.emit(records, CASE, 4, backend="spyre", trace_uri="s3://x/y.log")
    trace_bundle.validate(trace)
    assert trace["component"] == "spyre-inference"
    assert trace["case"] == {"name": CASE, "props": {"world_size": 4}}
    assert trace["roles"] == {"total": "step_ms"}
    assert trace["rank_rules"] == {"step_ms": "max"}
    assert trace["reporter_version_source"] == "inferred"
    assert (trace["backend"], trace["trace_uri"]) == ("spyre", "s3://x/y.log")
    assert [rk["rank"] for rk in trace["ranks"]] == [0]
    assert (trace["ranks"][0]["prompt"], trace["ranks"][0]["repeat"]) == ("", 0)


def test_emit_refuses_a_description_trace_bundle_would_reject(monkeypatch):
    """The refusal belongs here, not one step later in a bundle that looks ingestable."""
    records, _ = step_trace.parse_lines(serve_log())
    monkeypatch.setattr(step_trace, "TOTAL_SIGNAL", "cold")
    with pytest.raises(step_trace.StepTraceError, match="not ingestable"):
        step_trace.emit(records, CASE, 1)


@pytest.mark.parametrize(
    "case, world_size, match",
    [
        ("", 1, "needs the case name"),
        (CASE, 0, "world_size must be in 1..65535"),
        (CASE, -1, "world_size must be in 1..65535"),
        (CASE, 70000, "world_size must be in 1..65535"),
    ],
)
def test_emit_refuses_an_identity_the_rows_could_not_carry(case, world_size, match):
    records, _ = step_trace.parse_lines(serve_log())
    with pytest.raises(step_trace.StepTraceError, match=match):
        step_trace.emit(records, case, world_size)


def test_the_trace_becomes_a_bundle_whose_rows_hold_the_step_arrays(tmp_path):
    records, _ = step_trace.parse_lines(serve_log())
    trace = step_trace.emit(records, CASE, 1)
    names = trace_bundle.write_bundle(
        trace, tmp_path, "93c0abb3-ed25-5934-b811-31b6c149ba47", "x86_64"
    )
    assert names == ["rank0-rep0.json"]
    row = json.loads((tmp_path / "results" / names[0]).read_text())["benchmarks"][0]
    assert row["props"] == {"world_size": 1, "record_type": "step_trace"}
    assert row["run_props"]["role.total"] == "step_ms"
    assert row["run_props"]["agg.step_ms"] == "max"
    assert row["run_props"]["run.reporter_version_source"] == "inferred"
    assert len(row["measurements"]["step_ms"]) == 12
    assert row["measurements"]["step_kind"][:2] == [0.0, 1.0]
    assert row["measurements"]["cold"][:3] == [1.0, 1.0, 0.0]
    assert row["iterations"] == 12


def test_the_measured_run_is_pointed_at_by_every_row_of_the_bundle():
    """Linked, not shared: the step rows land under their own run and name that one."""
    records, _ = step_trace.parse_lines(serve_log())
    trace = step_trace.emit(records, CASE, 1, measured_run_id=MEASURED)
    assert trace["measured_run_id"] == MEASURED
    trace_bundle.validate(trace)
    rows = trace_bundle.emit(trace)["rank0-rep0.json"]["benchmarks"]
    assert [r["run_props"]["run.measured_run_id"] for r in rows] == [MEASURED]
    # Not part of the identity: hashing it would split one case per measured run.
    assert all("measured_run_id" not in r["props"] for r in rows)


def test_a_trace_names_no_measured_run_unless_one_is_asked_for():
    records, _ = step_trace.parse_lines(serve_log())
    trace = step_trace.emit(records, CASE, 1)
    assert "measured_run_id" not in trace
    row = trace_bundle.emit(trace)["rank0-rep0.json"]["benchmarks"][0]
    assert "run.measured_run_id" not in row["run_props"]


def test_a_measured_run_id_spelled_any_other_way_is_stored_canonical():
    """The prop is compared against a `run_id` column, which reads back canonical."""
    records, _ = step_trace.parse_lines(serve_log(decodes=1))
    for spelled in (
        MEASURED.upper(),
        MEASURED.replace("-", ""),
        f"urn:uuid:{MEASURED}",
    ):
        trace = step_trace.emit(records, CASE, 1, measured_run_id=spelled)
        row = trace_bundle.emit(trace)["rank0-rep0.json"]["benchmarks"][0]
        assert row["run_props"]["run.measured_run_id"] == MEASURED


@pytest.mark.parametrize(
    "value", ["run-42", "0a3c6f1e-7b2d-5c4a-9e8f", f"{MEASURED} ", "nil"]
)
def test_a_measured_run_id_that_is_not_a_uuid_is_refused(value):
    records, _ = step_trace.parse_lines(serve_log(decodes=1))
    with pytest.raises(step_trace.StepTraceError, match="--measured-run-id"):
        step_trace.emit(records, CASE, 1, measured_run_id=value)


def test_main_records_the_measured_run_and_refuses_one_that_is_not_a_uuid(
    tmp_path, capsys
):
    written(tmp_path, serve_log())
    out = str(tmp_path / "out")
    assert step_trace.main([str(tmp_path), "--out", out, "--case", CASE,
                            "--measured-run-id", "nope"]) == 2  # fmt: skip
    assert "--measured-run-id must be a UUID" in capsys.readouterr().err
    assert step_trace.main([str(tmp_path), "--out", out, "--case", CASE,
                            "--measured-run-id", MEASURED]) == 0  # fmt: skip
    trace = json.loads((tmp_path / "out" / "trace.json").read_text())
    assert trace["measured_run_id"] == MEASURED
    trace_bundle.validate(trace)


def test_a_directory_is_searched_for_the_cases_own_server_log(tmp_path):
    written(tmp_path, serve_log())
    written(tmp_path, serve_log(decodes=1), "serve_other_tp1_cics_server.log")
    assert step_trace.pick_log(tmp_path, CASE).name == f"{CASE}_server.log"
    records, counts = step_trace.read_log(tmp_path, CASE)
    assert counts["iterations"] == 12


def test_a_directory_holding_several_cases_without_a_named_case_is_refused(tmp_path):
    written(tmp_path, serve_log())
    written(tmp_path, serve_log(), "serve_other_tp1_cics_server.log")
    with pytest.raises(step_trace.StepTraceError, match="one serve case is one trace"):
        step_trace.read_log(tmp_path)
    with pytest.raises(step_trace.StepTraceError, match="one serve case is one trace"):
        step_trace.read_log(tmp_path, "serve_absent_tp1_cics")


def test_a_directory_holding_one_log_needs_no_case_name(tmp_path):
    (tmp_path / "nested").mkdir()
    written(tmp_path / "nested", serve_log(decodes=1))
    assert step_trace.read_log(tmp_path)[1]["iterations"] == 4


def test_a_directory_holding_no_server_log_is_an_error(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "client.log").write_text("nothing to see\n")
    with pytest.raises(step_trace.StepTraceError, match=r"no \*_server\.log under"):
        step_trace.read_log(tmp_path / "logs")


def test_an_oversized_log_is_refused_before_it_is_read(tmp_path, monkeypatch):
    log = written(tmp_path, serve_log())
    monkeypatch.setattr(step_trace, "MAX_LOG_BYTES", 10)
    with pytest.raises(step_trace.StepTraceError, match="larger than 10 bytes"):
        step_trace.read_log(log)


def test_writing_over_an_existing_trace_needs_force(tmp_path):
    records, _ = step_trace.parse_lines(serve_log())
    trace = step_trace.emit(records, CASE, 1)
    out = tmp_path / "out"
    assert step_trace.write(trace, out).name == "trace.json"
    with pytest.raises(step_trace.StepTraceError, match="--force"):
        step_trace.write(trace, out)
    assert json.loads(step_trace.write(trace, out, force=True).read_text()) == trace


def test_main_writes_the_trace_and_reports_what_it_dropped(tmp_path, capsys):
    text = serve_log() + line(99, dummy=True) + "\n" + line(100, elapsed_ms=None) + "\n"
    written(tmp_path, text)
    rc = step_trace.main([str(tmp_path), "--out", str(tmp_path / "out"),
                          "--case", CASE, "--world-size", "4"])  # fmt: skip
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["steps"] == 12 and report["iterations"] == 14
    assert (report["prefill"], report["decode"]) == (2, 10)
    assert (report["dropped_dummy"], report["dropped_untimed"]) == (1, 1)
    trace = json.loads((tmp_path / "out" / "trace.json").read_text())
    trace_bundle.validate(trace)
    assert trace["case"]["props"]["world_size"] == 4


def test_main_says_when_an_iteration_carried_no_elapsed_time(tmp_path, capsys):
    written(tmp_path, serve_log() + line(99, elapsed_ms=None) + "\n")
    assert step_trace.main([str(tmp_path), "--out", str(tmp_path / "out"),
                            "--case", CASE]) == 0  # fmt: skip
    assert "carried no elapsed time" in capsys.readouterr().err


def test_main_on_a_log_without_iteration_details_fails_cleanly(tmp_path, capsys):
    written(
        tmp_path, "INFO 12-01 10:00:00 [api_server.py:1] Starting vLLM API server\n"
    )
    assert step_trace.main([str(tmp_path), "--out", str(tmp_path / "out"),
                            "--case", CASE]) == 2  # fmt: skip
    assert "--enable-logging-iteration-details" in capsys.readouterr().err


def test_main_on_a_missing_log_fails_cleanly(tmp_path, capsys):
    assert step_trace.main([str(tmp_path / "nope.log"), "--out", str(tmp_path / "out"),
                            "--case", CASE]) == 2  # fmt: skip
    assert "step_trace:" in capsys.readouterr().err


def test_a_directory_of_sidecars_reads_as_one_rank_per_file_with_its_own_rank(tmp_path):
    served_ranks(tmp_path)
    per_rank, counts = step_trace.read_sidecars(tmp_path)
    assert sorted(per_rank) == [0, 1, 2, 3] and counts["rows"] == 48
    assert counts["malformed"] == 0 and len(counts["files"]) == 4
    trace = step_trace.emit(per_rank, CASE, 4, backend="spyre")
    trace_bundle.validate(trace)
    assert [rk["rank"] for rk in trace["ranks"]] == [0, 1, 2, 3]
    assert [len(rk["steps"]) for rk in trace["ranks"]] == [12] * 4
    # Rank 3 ran every step a hair slower, which is what `max` is there for.
    assert trace["ranks"][3]["steps"][0]["values"]["step_ms"] == 415.37
    assert trace["rank_rules"] == {"step_ms": "max"} and trace["roles"] == {
        "total": "step_ms"
    }


def test_sidecar_rows_are_re_indexed_per_kind_and_cold_marked_like_the_log_path(
    tmp_path,
):
    """The same `steps()` runs over both, so the step axis is the one axis."""
    per_rank, _ = step_trace.read_sidecars(served_ranks(tmp_path, world_size=1))
    got = step_trace.steps(per_rank[0])
    logged = step_trace.steps(step_trace.parse_lines(serve_log())[0])
    assert [(s["kind"], s["index"], s["cold"]) for s in got] == [
        (s["kind"], s["index"], s["cold"]) for s in logged
    ]
    assert [s["values"]["step_ms"] for s in got[:3]] == [412.37, 120.0, 119.0]
    assert got[0]["values"]["ctx_tokens"] == 64.0


def test_the_sidecar_route_names_its_own_reporter_version(tmp_path):
    per_rank, _ = step_trace.read_sidecars(served_ranks(tmp_path, world_size=2))
    trace = step_trace.emit(per_rank, CASE, 2,
                            reporter_version=step_trace.SIDECAR_REPORTER_VERSION)  # fmt: skip
    assert trace["reporter_version"] == "spyre-worker-step-trace-1"
    assert trace["reporter_version"] != step_trace.REPORTER_VERSION
    assert trace["reporter_version_source"] == "inferred"


def test_the_sidecars_win_over_a_server_log_beside_them(tmp_path, capsys):
    """Off cuda the log carries no elapsed time, so the richer input is the default."""
    written(tmp_path, serve_log())
    served_ranks(tmp_path)
    out = str(tmp_path / "out")
    assert step_trace.main([str(tmp_path), "--out", out, "--case", CASE,
                            "--world-size", "4"]) == 0  # fmt: skip
    report = json.loads(capsys.readouterr().out)
    assert (report["source"], report["ranks"]) == ("sidecar", [0, 1, 2, 3])
    assert step_trace.main([str(tmp_path), "--out", out, "--case", CASE,
                            "--source", "log", "--force"]) == 0  # fmt: skip
    assert json.loads(capsys.readouterr().out)["source"] == "log"
    trace = json.loads((tmp_path / "out" / "trace.json").read_text())
    assert [rk["rank"] for rk in trace["ranks"]] == [0]
    assert trace["reporter_version"] == step_trace.REPORTER_VERSION


def test_the_sidecar_source_refuses_a_path_that_holds_none(tmp_path, capsys):
    """CI asks for the sidecars outright rather than fold a log that cannot be timed."""
    written(tmp_path, serve_log())
    assert step_trace.main([str(tmp_path), "--out", str(tmp_path / "out"),
                            "--case", CASE, "--source", "sidecar"]) == 2  # fmt: skip
    assert "no step_trace.rank*.jsonl under" in capsys.readouterr().err


def test_within_a_rank_the_pid_with_the_most_rows_wins(tmp_path):
    """A cold-warm case starts the server twice; the cold start serves no request."""
    sidecar(tmp_path, 0, 4242, serve_rows())
    sidecar(tmp_path, 0, 9999, [])
    sidecar(tmp_path, 1, 4243, serve_rows())
    # Written last, so recency alone would have taken it.
    sidecar(tmp_path, 1, 9998, serve_rows(decodes=0)[:1])
    picked = step_trace.pick_sidecars(tmp_path)
    assert [p.name for p in picked.values()] == [
        "step_trace.rank0.4242.jsonl",
        "step_trace.rank1.4243.jsonl",
    ]
    assert step_trace.read_sidecars(tmp_path)[1]["rows"] == 24


def test_sidecars_in_two_directories_are_two_repeats_and_are_refused(tmp_path):
    served_ranks(tmp_path / "repeat-001", world_size=1)
    served_ranks(tmp_path / "repeat-002", world_size=1)
    with pytest.raises(step_trace.StepTraceError, match="one server run is one trace"):
        step_trace.read_sidecars(tmp_path)
    assert step_trace.read_sidecars(tmp_path / "repeat-002")[1]["rows"] == 12


def test_a_single_sidecar_file_is_read_as_the_rank_its_name_carries(tmp_path):
    path = sidecar(tmp_path, 7, 31, serve_rows(decodes=1))
    per_rank, counts = step_trace.read_sidecars(path)
    assert sorted(per_rank) == [7] and counts["rows"] == 4
    trace = step_trace.emit(per_rank, CASE, 8)
    assert [rk["rank"] for rk in trace["ranks"]] == [7]
    with pytest.raises(step_trace.StepTraceError, match="no step_trace"):
        step_trace.read_sidecars(written(tmp_path, serve_log()))


def test_a_row_the_writer_tore_off_is_dropped_and_counted(tmp_path):
    """The last row of a killed server is half written; the rest are still steps."""
    rows = serve_rows(decodes=1) + ['{"index": 4, "kind": "itl", "step_m']
    sidecar(tmp_path, 0, 11, rows)
    per_rank, counts = step_trace.read_sidecars(tmp_path)
    assert (counts["rows"], counts["malformed"]) == (4, 1)
    assert len(step_trace.steps(per_rank[0])) == 4


@pytest.mark.parametrize(
    "row",
    [
        {**srow(1), "kind": "prefill"},
        {**srow(1), "step_ms": None},
        {**srow(1), "step_ms": float("inf")},
        {**srow(1), "step_ms": "40.0"},
        {k: v for k, v in srow(1).items() if k != "gen_tokens"},
        {**srow(1), "index": "1"},
        {**srow(1), "index": True},
        [1, 2],
        "null",
    ],
)
def test_a_row_the_shape_does_not_describe_is_dropped_and_counted(tmp_path, row):
    """A step row that reached `validate` with a field like this would be refused there."""
    sidecar(tmp_path, 0, 11, [srow(0, 7.0), row])
    per_rank, counts = step_trace.read_sidecars(tmp_path)
    assert (counts["rows"], counts["malformed"]) == (1, 1)
    trace_bundle.validate(step_trace.emit(per_rank, CASE, 1))


def test_a_sidecar_whose_index_restarts_holds_two_runs_and_is_refused(tmp_path):
    sidecar(tmp_path, 0, 11, serve_rows(decodes=1) + serve_rows(decodes=1))
    with pytest.raises(step_trace.StepTraceError, match="more than one server run"):
        step_trace.read_sidecars(tmp_path)


def test_the_ranks_of_a_repeat_are_cut_to_the_shortest_of_them(tmp_path, capsys):
    """A rank killed before its buffer flushed is short; one step set spans the ranks."""
    sidecar(tmp_path, 0, 11, serve_rows())
    sidecar(tmp_path, 1, 12, serve_rows()[:10])
    per_rank, counts = step_trace.read_sidecars(tmp_path)
    assert counts["rows"] == 22
    trace = step_trace.emit(per_rank, CASE, 2)
    trace_bundle.validate(trace)
    assert [len(rk["steps"]) for rk in trace["ranks"]] == [10, 10]
    assert step_trace.main([str(tmp_path), "--out", str(tmp_path / "out"),
                            "--case", CASE, "--world-size", "2"]) == 0  # fmt: skip
    got = capsys.readouterr()
    assert json.loads(got.out)["trimmed"] == 2
    assert "past the shortest rank" in got.err


def test_a_rank_that_recorded_nothing_while_the_others_did_is_refused(tmp_path):
    sidecar(tmp_path, 0, 11, serve_rows(decodes=1))
    sidecar(tmp_path, 1, 12, [])
    per_rank, _ = step_trace.read_sidecars(tmp_path)
    with pytest.raises(step_trace.StepTraceError, match=r"rank\(s\) \[1\] recorded no"):
        step_trace.emit(per_rank, CASE, 2)


def test_sidecars_holding_no_row_at_all_read_as_no_timed_iteration(tmp_path, capsys):
    sidecar(tmp_path, 0, 11, [])
    sidecar(tmp_path, 1, 12, [])
    per_rank, _ = step_trace.read_sidecars(tmp_path)
    with pytest.raises(step_trace.StepTraceError, match="no timed engine iteration"):
        step_trace.emit(per_rank, CASE, 2)
    assert step_trace.main([str(tmp_path), "--out", str(tmp_path / "out"),
                            "--case", CASE]) == 2  # fmt: skip
    assert "--enable-logging-iteration-details" in capsys.readouterr().err


def test_a_sidecar_of_more_than_max_steps_rows_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(step_trace, "MAX_STEPS", 25)
    sidecar(tmp_path, 0, 11, [srow(i) for i in range(26)])
    with pytest.raises(step_trace.StepTraceError, match="more than 25 rows"):
        step_trace.read_sidecars(tmp_path)


def test_an_oversized_sidecar_is_refused_before_it_is_read(tmp_path, monkeypatch):
    served_ranks(tmp_path, world_size=1)
    monkeypatch.setattr(step_trace, "MAX_LOG_BYTES", 10)
    with pytest.raises(step_trace.StepTraceError, match="larger than 10 bytes"):
        step_trace.read_sidecars(tmp_path)


def test_main_writes_a_multi_rank_trace_and_reports_what_it_read(tmp_path, capsys):
    served_ranks(tmp_path / "raw" / "repeat-001")
    rc = step_trace.main([str(tmp_path), "--out", str(tmp_path / "out"), "--case",
                          CASE, "--world-size", "4", "--measured-run-id", MEASURED])  # fmt: skip
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "sidecar" and report["ranks"] == [0, 1, 2, 3]
    # Per rank, as the ranks of a repeat carry one step set.
    assert (report["steps"], report["prefill"], report["decode"]) == (12, 2, 10)
    assert (report["rows"], report["trimmed"]) == (48, 0)
    assert report["dropped_malformed"] == 0 and len(report["files"]) == 4
    trace = json.loads((tmp_path / "out" / "trace.json").read_text())
    trace_bundle.validate(trace)
    assert trace["measured_run_id"] == MEASURED
    assert trace["case"]["props"]["world_size"] == 4
    assert sorted(trace_bundle.emit(trace)) == [f"rank{r}-rep0.json" for r in range(4)]


def test_main_selects_the_engine_of_a_mixed_log(tmp_path, capsys):
    text = "\n".join(
        [line(i, engine=e, elapsed_ms=10.0 + i) for i in range(3) for e in ("000", "001")]
    )  # fmt: skip
    written(tmp_path, text)
    out = str(tmp_path / "out")
    assert step_trace.main([str(tmp_path), "--out", out, "--case", CASE]) == 2
    assert "2 engines" in capsys.readouterr().err
    assert step_trace.main([str(tmp_path), "--out", out, "--case", CASE,
                            "--engine", "1"]) == 0  # fmt: skip
    report = json.loads(capsys.readouterr().out)
    # The report describes the engine that was kept, not both of them.
    assert (report["steps"], report["iterations"]) == (3, 3)
