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

"""test_executed_monthly on chdb: the MV keeps the distinct-test count and first/last ts current and
migrations/033 backfills history without double counting."""

import uuid

import pytest
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier

session = pytest.importorskip("chdb.session")

MIGRATION = SCHEMA_DIR / "migrations" / "033_backfill_test_executed_monthly.sql"
PARITY = SCHEMA_DIR / "parity" / "test_executed_monthly.sql"
STATEMENTS = SchemaApplier.statements(
    (SCHEMA_DIR / "10-functional-tests.sql").read_text()
)
MV = next(s for s in STATEMENTS if "test_executed_monthly_mv" in s)
RUN = "0192a000-0000-7000-8000-000000000001"
TESTS = [str(uuid.UUID(int=i + 1)) for i in range(6)]

AGG = (
    "SELECT component, toString(month), uniqExactMerge(tests), toString(minMerge(first_ts)), "
    "toString(maxMerge(last_ts)) FROM test_executed_monthly "
    "GROUP BY component, month ORDER BY component, month"
)
DIRECT = (
    "SELECT component, toString(toStartOfMonth(ts)), uniqExact(test_case_id), toString(min(ts)), "
    "toString(max(ts)) FROM test_case_runs "
    "GROUP BY component, toStartOfMonth(ts) ORDER BY component, toStartOfMonth(ts)"
)


class Chdb:
    def __init__(self):
        self.s = session.Session()

    def command(self, sql):
        return str(self.s.query(sql, "TSV")).rstrip("\n")

    def rows(self, sql):
        out = self.command(sql)
        return [tuple(line.split("\t")) for line in out.splitlines()]

    def insert(self, rows):
        values = ", ".join(
            f"('{ts}', '{RUN}', '{tc}', '{comp}', 'passed', 0)" for ts, comp, tc in rows
        )
        self.command(
            "INSERT INTO test_case_runs (ts, run_id, test_case_id, component, status, duration_s) "
            f"VALUES {values}"
        )

    def backfill(self):
        for stmt in SchemaApplier.statements(MIGRATION.read_text()):
            self.command(stmt)


HISTORY = [
    ("2026-01-05 10:00:00", "comp-a", TESTS[0]),
    ("2026-01-06 10:00:00", "comp-a", TESTS[0]),  # same test again in the month
    ("2026-01-20 10:00:00", "comp-a", TESTS[1]),
    (
        "2026-02-02 10:00:00",
        "comp-a",
        TESTS[0],
    ),  # same test in the next month counts again
    ("2026-01-09 10:00:00", "comp-b", TESTS[0]),  # same id under another component
    ("2026-02-10 10:00:00", "comp-b", TESTS[2]),
]
LATER = [
    ("2026-02-12 10:00:00", "comp-a", TESTS[3]),
    ("2026-02-12 11:00:00", "comp-a", TESTS[0]),  # already seen: no change
    (
        "2026-02-13 10:00:00",
        "comp-c",
        TESTS[4],
    ),  # a component first seen after the backfill
    ("2026-03-01 00:00:00", "comp-c", TESTS[4]),
]


def reset(c):
    # The embedded engine is process-wide, so tables outlive a session; start and leave clean.
    for obj in (
        "VIEW test_executed_monthly_mv",
        "VIEW run_case_counters_mv",
        "TABLE test_executed_monthly",
        "TABLE run_case_counters",
        "TABLE test_case_runs",
        "TABLE test_cases",
    ):
        kind, name = obj.split()
        c.command(f"DROP {kind} IF EXISTS {name}")


@pytest.fixture
def db():
    c = Chdb()
    reset(c)
    for stmt in STATEMENTS:
        if stmt is not MV:
            c.command(stmt)
    yield c
    reset(c)
    c.s.close()


def test_the_backfill_matches_a_direct_distinct_count(db):
    db.insert(HISTORY)
    db.command(MV)
    db.backfill()
    assert db.rows(AGG) == db.rows(DIRECT)
    assert db.rows(AGG)[0] == (
        "comp-a",
        "2026-01-01",
        "2",
        "2026-01-05 10:00:00",
        "2026-01-20 10:00:00",
    )


def test_the_view_keeps_the_aggregate_current_after_the_backfill(db):
    db.insert(HISTORY)
    db.command(MV)
    db.backfill()
    db.insert(LATER)
    assert db.rows(AGG) == db.rows(DIRECT)
    assert (
        "comp-c",
        "2026-02-01",
        "1",
        "2026-02-13 10:00:00",
        "2026-02-13 10:00:00",
    ) in db.rows(AGG)
    assert (
        "comp-a",
        "2026-02-01",
        "2",
        "2026-02-02 10:00:00",
        "2026-02-12 11:00:00",
    ) in db.rows(AGG)


def test_a_rerun_or_rows_seen_by_both_paths_change_no_count(db):
    db.insert(HISTORY)
    db.command(MV)
    db.insert(LATER)  # the view saw these; the backfill reads them too
    db.backfill()
    db.backfill()
    assert db.rows(AGG) == db.rows(DIRECT)
    db.command("OPTIMIZE TABLE test_executed_monthly FINAL")
    assert db.rows(AGG) == db.rows(DIRECT)
    assert db.command("SELECT count() FROM test_executed_monthly") == str(
        len(db.rows(AGG))
    )


def test_a_rerun_keeps_first_and_last_ts(db):
    db.insert(HISTORY)
    db.command(MV)
    db.backfill()
    before = db.rows(AGG)
    db.backfill()
    assert db.rows(AGG) == before
    assert db.rows(AGG)[0][3:] == ("2026-01-05 10:00:00", "2026-01-20 10:00:00")


def test_a_component_starting_mid_month_has_its_own_first_ts(db):
    db.command(MV)
    db.insert(
        [
            ("2026-03-01 08:00:00", "comp-a", TESTS[0]),
            ("2026-03-17 09:30:00", "comp-d", TESTS[1]),
            ("2026-03-28 09:30:00", "comp-d", TESTS[2]),
        ]
    )
    rows = db.rows(AGG)
    assert (
        "comp-a",
        "2026-03-01",
        "1",
        "2026-03-01 08:00:00",
        "2026-03-01 08:00:00",
    ) in rows
    assert (
        "comp-d",
        "2026-03-01",
        "2",
        "2026-03-17 09:30:00",
        "2026-03-28 09:30:00",
    ) in rows
    assert db.rows(AGG) == db.rows(DIRECT)


def test_the_parity_query_reports_equal_for_every_component(db):
    db.insert(HISTORY + LATER)
    db.command(MV)
    db.backfill()
    sql = PARITY.read_text().replace("{month:Date}", "toDate('2026-02-01')")
    rows = db.rows(sql)
    assert [r[0] for r in rows] == ["comp-a", "comp-b", "comp-c"]
    assert {r[-1] for r in rows} == {"1"}


def test_the_parity_query_names_a_component_missing_from_the_aggregate(db):
    db.insert(HISTORY)
    sql = PARITY.read_text().replace("{month:Date}", "toDate('2026-01-01')")
    rows = db.rows(sql)
    assert rows[0][0] == "comp-a"
    assert rows[0][-1] == "0"


def test_the_parity_query_flags_a_wrong_last_ts(db):
    db.insert(HISTORY)
    db.command(
        "INSERT INTO test_executed_monthly (component, month, tests, first_ts, last_ts) "
        "SELECT component, toDate('2026-01-01'), uniqExactState(test_case_id), minState(ts), "
        "maxState(toDateTime('2026-01-10 00:00:00')) FROM test_case_runs "
        "WHERE component = 'comp-a' AND toStartOfMonth(ts) = toDate('2026-01-01') GROUP BY component"
    )
    sql = PARITY.read_text().replace("{month:Date}", "toDate('2026-01-01')")
    assert db.rows(sql)[0][-1] == "0"
