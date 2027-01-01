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

"""End to end on chdb: a vLLM server log becomes rows schema 87's step views read back.

step_trace.emit -> trace_bundle.emit -> BenchmarkWriter.insert -> the real DDL, with no step of the
path stubbed: what a serve run logged is what `v_bench_step_records` reports."""

import json

import pytest
from spyre_clickhouse_ingest import bundle, step_trace, trace_bundle
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier
from spyre_clickhouse_ingest.writer import BenchmarkWriter, DryRunClient
from test_step_trace import CASE, MEASURED, line, serve_log, served_ranks

session = pytest.importorskip("chdb.session")

FILES = (
    "10-functional-tests",
    "20-artifacts",
    "30-benchmarks",
    "49-result-uploads",
    "50-artifact-views",
    "60-benchmark-views",
    "81-bench-environments",
    "82-run-placements",
    "83-result-invalidations",
    "87-bench-trace-views",
    "90-bench-span-values",
)
RUN = "bbbbbbbb-0000-5000-8000-000000000001"
TP4 = "bbbbbbbb-0000-5000-8000-000000000002"
DUMMY = "bbbbbbbb-0000-5000-8000-000000000003"
LINKED = "bbbbbbbb-0000-5000-8000-000000000004"
SIDECAR = "bbbbbbbb-0000-5000-8000-000000000005"
SIDECAR_AGG = "bbbbbbbb-0000-5000-8000-000000000006"
KEY = f"run_id = '{RUN}'"

# What serve_log() logs: two prefills, each followed by five decodes.
TTFT_MS = [412.37, 90.5]
ITL_MS = [120.0, 119.0, 118.0, 117.0, 116.0, 130.0, 129.0, 128.0, 127.0, 126.0]


def only(run):
    """chdb sessions share one engine in a process, so every test reads its own run."""
    return f"run_id = '{run}'"


class Db:
    def __init__(self, files=FILES):
        self.s = session.Session()
        for name in files:
            for stmt in SchemaApplier.statements(
                (SCHEMA_DIR / f"{name}.sql").read_text()
            ):
                self.s.query(stmt)

    def rows(self, sql):
        raw = self.s.query(sql, "JSONEachRow").data()
        raw = raw.decode() if isinstance(raw, bytes) else raw
        return [json.loads(line_) for line_ in raw.splitlines()]

    def insert(self, table, *rows):
        body = "\n".join(json.dumps(r, default=str) for r in rows)
        self.s.query(f"INSERT INTO {table} FORMAT JSONEachRow\n{body}")

    def load(self, trace, run=RUN):
        """Write the trace as the bundle path does: one writer call per results file."""
        c = DryRunClient()
        for name, body in trace_bundle.emit(trace).items():
            BenchmarkWriter.insert(c, "d", trace["component"], run, bundle.generic_entries(body["benchmarks"]),
                                   report_kind="benchmarks", source_file=name)  # fmt: skip
        for table in ("benchmarks", "benchmark_runs"):
            if c.rows.get(table):
                self.insert(table, *c.rows[table])
        return c


def ingest(db, text, run=RUN, case=CASE, world_size=1, measured_run_id=""):
    """A server log all the way to rows, through the two real producers."""
    records, _ = step_trace.parse_lines(text)
    trace = step_trace.emit(records, case, world_size, backend="spyre",
                            measured_run_id=measured_run_id)  # fmt: skip
    db.load(trace, run)
    return db


def ingest_sidecars(db, directory, run, case=CASE, world_size=4):
    """The worker's per-rank sidecars all the way to rows, the same two producers."""
    per_rank, _ = step_trace.read_sidecars(directory)
    trace = step_trace.emit(per_rank, case, world_size, backend="spyre",
                            reporter_version=step_trace.SIDECAR_REPORTER_VERSION)  # fmt: skip
    db.load(trace, run)
    return db


@pytest.fixture(scope="module")
def served():
    d = Db()
    ingest(d, serve_log())
    yield d
    d.s.close()


def test_a_server_log_lands_as_one_step_row_per_logged_iteration(served):
    (n,) = served.rows(
        f"SELECT count() AS n, uniqExact(rank) AS r FROM v_bench_step_records WHERE {KEY}"
    )
    assert (n["n"], n["r"]) == (12, 1)
    kinds = served.rows(
        f"SELECT kind, count() AS n FROM v_bench_step_records WHERE {KEY} GROUP BY kind ORDER BY kind"
    )
    assert [(k["kind"], k["n"]) for k in kinds] == [("itl", 10), ("ttft", 2)]


def test_every_steps_index_kind_cold_and_total_are_what_the_log_said(served):
    rows = served.rows(
        f"SELECT kind, step_index, cold, total, total_signal, total_rule, backend "
        f"FROM v_bench_step_records WHERE {KEY} ORDER BY kind, step_index"
    )
    itl = [r for r in rows if r["kind"] == "itl"]
    ttft = [r for r in rows if r["kind"] == "ttft"]
    assert [r["step_index"] for r in itl] == list(range(10))
    assert [r["step_index"] for r in ttft] == [0, 1]
    assert [r["total"] for r in itl] == [pytest.approx(v) for v in ITL_MS]
    assert [r["total"] for r in ttft] == [pytest.approx(v) for v in TTFT_MS]
    assert [r["cold"] for r in itl] == [1] + [0] * 9
    assert [r["cold"] for r in ttft] == [1, 0]
    assert {r["total_signal"] for r in rows} == {"step_ms"}
    assert {r["total_rule"] for r in rows} == {"max"}
    assert {r["backend"] for r in rows} == {"spyre"}


def test_the_counts_the_iteration_carried_ride_along_as_metrics(served):
    first, last = served.rows(
        f"SELECT kind, step_index, metrics FROM v_bench_step_records WHERE {KEY} ORDER BY kind, step_index"
    )[::9][:2]
    assert set(first["metrics"]) == {
        "step_ms",
        "ctx_requests",
        "ctx_tokens",
        "gen_requests",
        "gen_tokens",
    }
    assert (first["kind"], first["metrics"]["gen_tokens"]) == ("itl", 1.0)
    assert (last["kind"], last["metrics"]["gen_tokens"]) == ("itl", 2.0)
    (prefill,) = served.rows(
        f"SELECT metrics FROM v_bench_step_records WHERE {KEY} AND kind = 'ttft' AND step_index = 0"
    )
    assert prefill["metrics"]["ctx_tokens"] == 64.0
    assert prefill["metrics"]["ctx_requests"] == 1.0


def test_the_headline_is_the_median_of_the_warm_steps_of_each_kind(served):
    h = {
        r["kind"]: r
        for r in served.rows(f"SELECT * FROM v_bench_step_headline WHERE {KEY}")
    }
    assert h["itl"]["n_warm_steps"] == 9
    assert h["itl"]["headline"] == pytest.approx(sorted(ITL_MS[1:])[4])
    assert h["ttft"]["n_warm_steps"] == 1
    assert h["ttft"]["headline"] == pytest.approx(TTFT_MS[1])
    assert (h["itl"]["rule"], h["itl"]["rule_declared"]) == ("max", 1)


def test_the_reporter_and_world_size_reach_the_rows(served):
    (r,) = served.rows(
        f"SELECT DISTINCT reporter_version, world_size FROM v_bench_step_records WHERE {KEY}"
    )
    assert r["reporter_version"] == step_trace.REPORTER_VERSION
    assert r["world_size"] == "1"
    (c,) = served.rows(f"SELECT * FROM v_bench_rank_coverage WHERE {KEY}")
    assert (c["ranks_present"], c["world_size"], c["complete"]) == (1, 1, 1)


def test_a_tensor_parallel_serve_case_reads_as_one_rank_of_its_world(served):
    """One engine logs the iterations whatever the tensor parallelism: incomplete, honestly."""
    ingest(
        served,
        serve_log(decodes=2),
        TP4,
        case="serve_granite33-8b_tp4_cics",
        world_size=4,
    )
    (c,) = served.rows(f"SELECT * FROM v_bench_rank_coverage WHERE {only(TP4)}")
    assert (c["ranks_present"], c["world_size"], c["complete"]) == (1, 4, 0)
    (n,) = served.rows(
        f"SELECT count() AS n FROM v_bench_step_records WHERE {only(TP4)}"
    )
    assert n["n"] == 6


def test_a_dropped_dummy_iteration_leaves_no_row_behind(served):
    text = "\n".join(
        [
            line(0, ctx_requests=1, ctx_tokens=16, gen_requests=0, gen_tokens=0, elapsed_ms=300.0),
            line(1, dummy=True, elapsed_ms=5.0),
            line(2, elapsed_ms=None),
            line(3, elapsed_ms=42.0),
        ]
    )  # fmt: skip
    ingest(served, text, DUMMY)
    rows = served.rows(
        f"SELECT kind, step_index, cold, total FROM v_bench_step_records WHERE {only(DUMMY)} ORDER BY kind, step_index"
    )
    assert [(r["kind"], r["step_index"], r["cold"], r["total"]) for r in rows] == [
        ("itl", 0, 1, 42.0),
        ("ttft", 0, 1, 300.0),
    ]


def test_the_step_rows_stay_out_of_the_trend_views(served):
    ids = f"benchmark_id IN (SELECT benchmark_id FROM benchmark_runs WHERE {KEY})"
    for view in ("v_benchmark_trend", "v_benchmark_backend_compare"):
        assert (
            served.rows(f"SELECT count() AS n FROM {view} WHERE {ids}")[0]["n"] == 0
        ), view


def test_the_measured_run_is_resolvable_from_the_props_the_views_do_not_expose(served):
    """Schema 87 names no such column, so the reader joins on `benchmark_runs` itself."""
    ingest(served, serve_log(decodes=2), LINKED, measured_run_id=MEASURED)
    rows = served.rows(
        "SELECT props['run.measured_run_id'] AS measured, count() AS n "
        f"FROM benchmark_runs WHERE {only(LINKED)} GROUP BY measured"
    )
    assert [(r["measured"], r["n"]) for r in rows] == [(MEASURED, 1)]
    # The resolution the dashboard performs: measured run -> its step run.
    found = served.rows(
        "SELECT DISTINCT run_id FROM benchmark_runs "
        f"WHERE props['run.measured_run_id'] = '{MEASURED}'"
    )
    assert [r["run_id"] for r in found] == [LINKED]
    # A step run recorded without one reads as absent, not as some other run.
    (plain,) = served.rows(
        f"SELECT DISTINCT props['run.measured_run_id'] AS m FROM benchmark_runs WHERE {KEY}"
    )
    assert plain["m"] == ""
    (n,) = served.rows(
        f"SELECT count() AS n FROM v_bench_step_records WHERE {only(LINKED)}"
    )
    assert n["n"] == 6


def test_the_per_rank_sidecars_land_as_every_rank_of_the_world(served, tmp_path):
    """What the log route cannot report: a tp4 case complete, each card its own rows."""
    ingest_sidecars(served, served_ranks(tmp_path), SIDECAR)
    (c,) = served.rows(f"SELECT * FROM v_bench_rank_coverage WHERE {only(SIDECAR)}")
    assert (c["ranks_present"], c["world_size"], c["complete"]) == (4, 4, 1)
    (n,) = served.rows(
        f"SELECT count() AS n, uniqExact(rank) AS r FROM v_bench_step_records WHERE {only(SIDECAR)}"
    )
    assert (n["n"], n["r"]) == (48, 4)
    (v,) = served.rows(
        f"SELECT DISTINCT reporter_version, total_signal FROM v_bench_step_records WHERE {only(SIDECAR)}"
    )
    assert v["reporter_version"] == "spyre-worker-step-trace-1"
    assert v["total_signal"] == "step_ms"


def test_the_cross_rank_total_of_a_step_is_the_slowest_rank(served, tmp_path):
    """`max` is declared, so a step costs what the card that finished last cost."""
    ingest_sidecars(served, served_ranks(tmp_path), SIDECAR_AGG)
    rows = served.rows(
        "SELECT step_index, total, n_ranks, slowest_rank, fastest_rank FROM v_bench_step_rank_agg "
        f"WHERE {only(SIDECAR_AGG)} AND kind = 'itl' ORDER BY step_index"
    )
    assert [r["n_ranks"] for r in rows] == [4] * 10
    assert {r["slowest_rank"] for r in rows} == {3}
    assert {r["fastest_rank"] for r in rows} == {0}
    # Rank 3 ran 3 ms behind rank 0, on a first decode step of 120 ms.
    assert rows[0]["total"] == pytest.approx(123.0)
    (h,) = served.rows(
        f"SELECT * FROM v_bench_step_headline WHERE {only(SIDECAR_AGG)} AND kind = 'itl'"
    )
    assert h["n_ranks"] == 4 and h["rank_skew"] == pytest.approx(3.0)
    assert h["slowest_rank"] == 3


def test_every_prefill_step_shares_one_step_label(served):
    """Schema 87 numbers only itl in `step`, so filter a prefill by step_index, not by `step`."""
    rows = served.rows(
        f"SELECT DISTINCT step FROM v_bench_step_records WHERE {KEY} AND kind = 'ttft'"
    )
    assert [r["step"] for r in rows] == ["ttft"]
