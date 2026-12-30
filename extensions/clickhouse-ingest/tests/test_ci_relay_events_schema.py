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


"""ci_relay_events is append-only and joins pipeline_runs; its views read the latest state and the series.

Rows are built here as plain dicts in the shape the writer produces, so these tests need only the DDL.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier

BACKFILL = SCHEMA_DIR.parent / "maintenance/backfill-ci-relay-events.sql"
T0 = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)  # a Monday
# Result payload key -> column, for the few keys these tests use.
RESULT = {"total": "tests_total", "passed": "tests_passed", "failed": "tests_failed"}


@pytest.fixture
def s():
    session = pytest.importorskip("chdb.session")
    sess = session.Session()
    for name in ("47-pipeline-runs.sql", "58-ci-event-records.sql", "94-ci-relay-events.sql"):  # fmt: skip
        for stmt in SchemaApplier.statements((SCHEMA_DIR / name).read_text()):
            sess.query(stmt)
    yield sess
    sess.close()


def _cell(v):
    if isinstance(v, datetime):
        return v.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return v


def _insert(sess, table, rows):
    body = "\n".join(json.dumps({k: _cell(v) for k, v in r.items()}) for r in rows)
    sess.query(f"INSERT INTO {table} FORMAT JSONEachRow\n{body}")


def _rows(sess, sql):
    raw = sess.query(sql, "JSONEachRow").data()
    raw = raw.decode() if isinstance(raw, bytes) else raw
    return [json.loads(line) for line in raw.splitlines()]


def _event(minutes=0, gha_run_attempt=1, result=None, **over):
    """One event row; NULL result columns are left out, as the DDL defaults them."""
    at = T0 + timedelta(minutes=minutes)
    row = dict(
        delivery_id="d1", relay="pytorch", event_type="pull_request", action="closed",
        pr_event="merged", upstream_repo="pytorch/pytorch", pr_number=101, pr_base_ref="main",
        pr_head_sha="h1", gha_run_id=500, gha_run_attempt=gha_run_attempt, job_name="",
        stage="", progress="", props={"source": "live"}, received_at=at, updated_at=at,
    )  # fmt: skip
    row.update(over)
    row.setdefault(
        "run_key", f"gha:torch-spyre/torch-spyre/{row['gha_run_id']}#{gha_run_attempt}"
    )
    for key, value in (result or {}).items():
        row[RESULT.get(key, key)] = value
    return row


def _stages(delivery="d1", attempt=1, start=0, result=None, **over):
    """The dispatch, three build stages and the completed result of one run attempt."""
    rows = [_event(start, delivery_id=delivery, gha_run_attempt=attempt, **over)]
    for i, stage in enumerate(("torch_build", "torch_spyre_build", "running_tests")):
        rows.append(
            _event(start + 1 + i, delivery_id=delivery, gha_run_attempt=attempt,
                   job_name="build_and_test", stage=stage, progress="in_progress", **over)
        )  # fmt: skip
    rows.append(
        _event(start + 60, delivery_id=delivery, gha_run_attempt=attempt,
               job_name="build_and_test", stage="completed", progress="completed",
               result=result or {"total": 10, "passed": 9, "failed": 1, "conclusion": "failure"},
               **over)
    )  # fmt: skip
    return rows


# ── the table ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad",
    [{"delivery_id": ""}, {"relay": "PyTorch; DROP"}, {"gha_run_attempt": 0},
     {"run_key": "jenkins:x#1"}],
)  # fmt: skip
def test_rows_are_validated(s, bad):
    with pytest.raises(Exception, match="VIOLATED_CONSTRAINT|violated"):
        _insert(s, "ci_relay_events", [{**_event(), **bad}])


def test_stage_values_are_not_constrained(s):
    _insert(
        s, "ci_relay_events", [_event(stage="queued_for_hardware", progress="waiting")]
    )
    assert _rows(s, "SELECT stage FROM ci_relay_events") == [
        {"stage": "queued_for_hardware"}
    ]


def test_stage_history_and_both_attempts_are_kept(s):
    _insert(
        s, "ci_relay_events", _stages(attempt=1) + _stages(attempt=2, start=120)[1:]
    )
    got = _rows(
        s,
        "SELECT gha_run_attempt AS a, count() AS n FROM ci_relay_events "
        "WHERE job_name = 'build_and_test' GROUP BY a ORDER BY a",
    )
    assert got == [{"a": 1, "n": 4}, {"a": 2, "n": 4}]
    state = _rows(s, "SELECT * FROM v_ci_relay_state WHERE job_name = 'build_and_test'")
    assert len(state) == 1
    assert state[0]["gha_run_attempt"] == 2 and state[0]["attempts"] == 2
    assert state[0]["run_key"] == "gha:torch-spyre/torch-spyre/500#2"
    assert state[0]["events"] == 8


def test_latest_state_keeps_a_null_result_of_a_newer_attempt(s):
    # Attempt 2 is still building: its state has no result yet, not attempt 1's.
    _insert(
        s, "ci_relay_events", _stages(attempt=1) + _stages(attempt=2, start=120)[1:2]
    )
    state = _rows(
        s, "SELECT stage, tests_total FROM v_ci_relay_state WHERE job_name != ''"
    )
    assert state == [{"stage": "torch_build", "tests_total": None}]


def test_every_relay_run_joins_pipeline_runs_on_run_key(s):
    _insert(s, "ci_relay_events", _stages())
    _insert(s, "pipeline_runs", [{
        "run_key": "gha:torch-spyre/torch-spyre/500#1", "updated_at": T0, "source": "gha",
        "pipeline_type": "gha-workflow", "state": "finished",
        "job_name": "torch-spyre/torch-spyre/.github/workflows/push-pytorch-dispatch-to-clickhouse.yaml",
        "build_number": 1, "started_at": T0, "duration_ms": 3_600_000, "result": "failure",
    }])  # fmt: skip
    got = _rows(
        s,
        "SELECT count() AS events, countIf(p.run_key != '') AS joined, any(p.duration_ms) AS ms "
        "FROM ci_relay_events AS e LEFT JOIN pipeline_runs AS p ON e.run_key = p.run_key",
    )
    assert got == [{"events": 5, "joined": 5, "ms": 3600000}]


# ── the series ───────────────────────────────────────────────────────────────────────────


def _series(s):
    rows = _stages("d1")
    rows += _stages("d2", start=10, pr_number=102, pr_head_sha="h2",
                    result={"total": 20, "passed": 20, "conclusion": "success"})  # fmt: skip
    rows.append(_event(5, delivery_id="d3", pr_event="new_commit", action="synchronize",
                       pr_number=103, pr_base_ref="main"))  # fmt: skip
    rows.append(_event(6, delivery_id="d3", job_name="build_and_test", stage="rejected",
                       progress="rejected", pr_event="new_commit", pr_number=103))  # fmt: skip
    # A nightly run: no dispatch event, the first stage opens the delivery.
    rows += _stages("schedule-900", event_type="schedule", action="manual_dispatch",
                    pr_event="", pr_number=0, pr_base_ref="", pr_head_sha="",
                    upstream_repo="", gha_run_id=900)[1:]  # fmt: skip
    _insert(s, "ci_relay_events", rows)


def test_dispatch_weekly_counts_relay_deliveries_apart_from_nightly_runs(s):
    _series(s)
    got = _rows(s, "SELECT * FROM v_crcr_dispatch_weekly")
    assert len(got) == 1
    w = got[0]
    assert w["week"] == "2026-12-07"
    assert (w["dispatches"], w["pr_dispatches"], w["scheduled"]) == (3, 3, 1)
    assert (w["merged"], w["new_commit"], w["rejected"], w["built"]) == (2, 1, 1, 3)


def test_results_weekly_counts_each_job_once_with_dispatch_to_result_minutes(s):
    _series(s)
    _insert(
        s, "ci_relay_events", _stages("d1", attempt=2, start=200)[1:]
    )  # re-run of d1
    got = _rows(s, "SELECT * FROM v_crcr_results_weekly")
    assert len(got) == 1
    w = got[0]
    assert (w["results"], w["succeeded"], w["failed"]) == (3, 1, 2)
    assert (w["from_dispatches"], w["from_schedule"]) == (2, 1)
    # d2: 60 min from its dispatch; the nightly: 59 from its first stage; d1 re-run: 260.
    assert w["result_min_median"] == 60 and w["result_min_p90"] == 60
    assert w["tests_total_median"] == 10


def test_merged_to_main_monthly_follows_each_pr_to_its_result(s):
    _series(s)
    got = _rows(s, "SELECT * FROM v_crcr_merged_to_main_monthly")
    assert got == [{
        "relay": "pytorch", "upstream_repo": "pytorch/pytorch", "month": "2026-12-01",
        "merged_to_main": 2, "built": 2, "completed": 2, "succeeded": 1, "rejected": 0,
    }]  # fmt: skip


def test_pr_latest_is_the_newest_result_per_pr_and_sha(s):
    _series(s)
    _insert(s, "ci_relay_events", _stages("d1", attempt=2, start=200,
            result={"total": 10, "passed": 10, "conclusion": "success"})[1:])  # fmt: skip
    got = _rows(
        s, "SELECT pr_number, pr_head_sha, conclusion, tests_total, results, run_key "
        "FROM v_crcr_pr_latest ORDER BY pr_number",
    )  # fmt: skip
    assert got == [
        {"pr_number": 101, "pr_head_sha": "h1", "conclusion": "success", "tests_total": 10,
         "results": 2, "run_key": "gha:torch-spyre/torch-spyre/500#2"},
        {"pr_number": 102, "pr_head_sha": "h2", "conclusion": "success", "tests_total": 20,
         "results": 1, "run_key": "gha:torch-spyre/torch-spyre/500#1"},
    ]  # fmt: skip


# ── the backfill ─────────────────────────────────────────────────────────────────────────

LEGACY_DDL = """
CREATE TABLE pytorch_ci_dispatches
(
    delivery_id String, event_type LowCardinality(String) DEFAULT '', action LowCardinality(String) DEFAULT '',
    pr_event LowCardinality(String) DEFAULT '', pr_number UInt32 DEFAULT 0, pr_title String DEFAULT '',
    pr_base_ref LowCardinality(String) DEFAULT '', pr_head_ref LowCardinality(String) DEFAULT '',
    pr_head_sha String DEFAULT '', pr_html_url String DEFAULT '', sender_login LowCardinality(String) DEFAULT '',
    repo_full_name LowCardinality(String) DEFAULT '', gha_run_id UInt64 DEFAULT 0, gha_run_link String DEFAULT '',
    job_name LowCardinality(String) DEFAULT '', progress LowCardinality(String) DEFAULT '',
    stage LowCardinality(String) DEFAULT '', pytorch_sha String DEFAULT '', torch_spyre_sha String DEFAULT '',
    result_payload String DEFAULT '', received_at DateTime DEFAULT now(), updated_at DateTime DEFAULT now(),
    raw_payload String DEFAULT ''
)
ENGINE = ReplacingMergeTree(updated_at)
ORDER BY (delivery_id, job_name)
"""


def test_backfill_maps_legacy_rows_once_and_reproduces_weekly_totals(s):
    s.query(LEGACY_DDL)
    link = "https://github.com/torch-spyre/torch-spyre/actions/runs/77"
    legacy = [
        dict(delivery_id="L1", event_type="pull_request", action="closed", pr_event="merged",
             pr_number=5, pr_title="t", repo_full_name="pytorch/pytorch", gha_run_id=77,
             gha_run_link=link, received_at="2026-09-14 08:00:00", updated_at="2026-09-14 08:00:00"),
        dict(delivery_id="L1", job_name="build_and_test", stage="running_tests", gha_run_id=77,
             gha_run_link=link, received_at="2026-09-14 09:00:00", updated_at="2026-09-14 09:00:00"),
        dict(delivery_id="L1", job_name="build_and_test", stage="completed", progress="completed",
             gha_run_id=77, gha_run_link=link,
             result_payload='{"total": 8, "failed": 2, "conclusion": "failure", "tests_seconds": 12}',
             received_at="2026-09-14 10:00:00", updated_at="2026-09-14 10:00:00"),
        dict(delivery_id="L2", pr_event="opened", received_at="2026-09-22 08:00:00",
             updated_at="2026-09-22 08:00:00"),
    ]  # fmt: skip
    _insert(s, "pytorch_ci_dispatches", legacy)
    sql = BACKFILL.read_text().replace(
        "remoteSecure(crcr_legacy, table = 'pytorch_ci_dispatches')",
        "pytorch_ci_dispatches",
    )
    insert, check = SchemaApplier.statements(sql)
    s.query(insert)
    s.query(insert)  # a repeat adds nothing
    got = _rows(
        s, "SELECT delivery_id, job_name, stage, run_key, tests_total, tests_failed, tests_s, "
        "conclusion, props['source'] AS src FROM ci_relay_events ORDER BY delivery_id, job_name",
    )  # fmt: skip
    assert got == [
        {"delivery_id": "L1", "job_name": "", "stage": "", "run_key": "gha:torch-spyre/torch-spyre/77#1",
         "tests_total": None, "tests_failed": None, "tests_s": None, "conclusion": "", "src": "legacy_v1"},
        {"delivery_id": "L1", "job_name": "build_and_test", "stage": "completed",
         "run_key": "gha:torch-spyre/torch-spyre/77#1", "tests_total": 8, "tests_failed": 2,
         "tests_s": 12, "conclusion": "failure", "src": "legacy_v1"},
        {"delivery_id": "L2", "job_name": "", "stage": "", "run_key": "", "tests_total": None,
         "tests_failed": None, "tests_s": None, "conclusion": "", "src": "legacy_v1"},
    ]  # fmt: skip
    assert _rows(s, check) == []
