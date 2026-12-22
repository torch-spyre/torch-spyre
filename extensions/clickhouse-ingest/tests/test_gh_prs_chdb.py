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

"""The collector writing into real chdb tables, with no insert patched out and no fake store: tz-aware
datetimes into DateTime64(3, 'UTC'), Map and Nullable columns, the watermark and window queries, an empty
table's 1970 epoch, then both views."""

import io
import json
from datetime import datetime, timedelta, timezone

import pytest
import regex as re
from gh_prs_fixture import FakeGitHub, _cfg, _node
from spyre_clickhouse_ingest import gh_prs
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier

UTC = timezone.utc
NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)


class ChdbStore:
    """The slice of the ClickHouse client the collector and Table.insert use, over an in-process engine.

    Datetimes must arrive tz-aware (as clickhouse_connect needs for DateTime64(3, 'UTC')) and come back
    tz-aware.
    """

    def __init__(self, session):
        self.s = session

    @staticmethod
    def _bind(sql, parameters):
        def sub(m):
            value, kind = (parameters or {})[m.group(1)], m.group(2)
            if kind == "String":
                return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"
            assert kind == "Int64", kind
            return str(int(value))

        return re.sub(r"\{(\w+):(\w+)\}", sub, sql)

    def query(self, sql, parameters=None, **_):
        raw = self.s.query(self._bind(sql, parameters), "JSONCompact").data()
        doc = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        kinds = [c["type"] for c in doc["meta"]]

        def value(v, kind):
            if v is not None and "DateTime64" in kind:
                return datetime.strptime(v, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=UTC)
            return v

        class Result:
            result_rows = [
                tuple(value(v, k) for v, k in zip(row, kinds)) for row in doc["data"]
            ]

        return Result()

    def insert(self, table, rows, column_names=None, database=None, **_):
        def cell(v):
            if isinstance(v, datetime):
                assert v.tzinfo is not None, "naive datetime into DateTime64(3, 'UTC')"
                return v.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            return v

        body = "\n".join(
            json.dumps({c: cell(v) for c, v in zip(column_names, row)}) for row in rows
        )
        self.s.query(f"INSERT INTO {table} FORMAT JSONEachRow\n{body}")

    def rows(self, sql):
        raw = self.s.query(sql, "JSONEachRow").data()
        raw = raw.decode() if isinstance(raw, bytes) else raw
        return [json.loads(line) for line in raw.splitlines()]


@pytest.fixture
def store():
    session = pytest.importorskip("chdb.session")
    sess = session.Session()
    for stmt in SchemaApplier.statements(
        (SCHEMA_DIR / "92-gh-pull-requests.sql").read_text()
    ):
        sess.query(stmt)
    yield ChdbStore(sess)
    sess.close()


def _pr(n, updated, hours=5, **over):
    node = _node(n, updated)
    return {**node, **over}


def _run(store, fake, mode="poll", cfg=None, now=NOW, **kw):
    return gh_prs.run(
        cfg or _cfg(),
        {"h1": fake},
        store,
        None,
        mode,
        now,
        "salt",
        out=io.StringIO(),
        **kw,
    )


def test_a_poll_into_an_empty_table_then_the_views(store):
    # Nodes 1..4 merge in Feb (created Feb n, merged 5 h later); 5 is open.
    prs = [_pr(n, f"2026-02-{10 + n:02d}T00:00:00Z") for n in (1, 2, 3)]
    prs.append(
        _pr(
            4, "2026-02-20T00:00:00Z", author={"__typename": "Bot", "login": "some-app"}
        )
    )
    prs.append(_pr(5, "2026-02-21T00:00:00Z", author=None))
    prs.append(
        _pr(6, "2026-02-22T00:00:00Z", state="OPEN", mergedAt=None, closedAt=None)
    )
    fake = FakeGitHub({"org/a": prs}, page=4)
    # An empty table: max(updated_at) is the 1970 epoch, so the poll catches up from the limit.
    assert _run(store, fake, max_catchup_days=60) == 0
    assert fake.searches[0][1] == "2025-12-31T12:00:00Z"
    got = store.rows(
        "SELECT number, author_kind, state, toString(created_at) AS c, merged_at IS NULL AS no_merge, "
        "length(author_key) AS k, review_count, toString(first_review_at) AS fr "
        "FROM gh_pull_requests ORDER BY number"
    )
    assert [(r["number"], r["author_kind"], r["state"]) for r in got] == [
        (1, "human", "merged"), (2, "human", "merged"), (3, "human", "merged"),
        (4, "bot", "merged"), (5, "ghost", "merged"), (6, "human", "open"),
    ]  # fmt: skip
    assert got[0]["c"].startswith("2026-02-02 00:00:00")
    assert (
        got[0]["fr"].startswith("2026-02-03 00:00:00") and got[0]["review_count"] == 2
    )
    assert [r["k"] for r in got] == [32, 32, 32, 32, 0, 32]
    status = store.rows(
        "SELECT state, readable, issue_count, rows_written, needs_reconcile, props FROM gh_fetch_status"
    )
    assert status == [
        {
            "state": "ok",
            "readable": 1,
            "issue_count": 6,
            "rows_written": 6,
            "needs_reconcile": 0,
            "props": {},
        }
    ]
    view = store.rows(
        "SELECT merged, merged_human, merged_bot, merged_ghost, ttm_h_median_human, ttm_h_p90_human "
        "FROM v_gh_pr_velocity_monthly"
    )
    assert view == [
        {"merged": 5, "merged_human": 3, "merged_bot": 1, "merged_ghost": 1,
         "ttm_h_median_human": 5.0, "ttm_h_p90_human": 5.0}
    ]  # fmt: skip
    monthly = store.rows("SELECT repo, month, merged FROM v_gh_pr_merged_monthly")
    assert monthly == [{"repo": "org/a", "month": "2026-02-01", "merged": 5}]


def test_the_watermark_comes_back_tz_aware_and_the_second_poll_starts_from_it(store):
    fake = FakeGitHub({"org/a": [_pr(1, "2026-02-20T08:30:00Z")]})
    _run(store, fake, max_catchup_days=60)
    assert gh_prs.watermark(store, None, "h1", "R_org/a") == (
        datetime(2026, 2, 20, 8, 30, tzinfo=UTC),
        False,
    )
    fake = FakeGitHub({"org/a": [_pr(1, "2026-02-20T08:30:00Z")]})
    _run(store, fake, now=NOW + timedelta(hours=1))
    assert fake.searches[0][1] == "2026-02-19T08:30:00Z"
    assert gh_prs.watermark(store, None, "h1", "other/repo") == (None, False)


def test_reconcile_reads_the_stored_count_through_the_epoch_ms_parameter(store):
    prs = [_pr(n, f"2026-02-{10 + n:02d}T00:00:00Z") for n in (1, 2, 3)]
    _run(store, FakeGitHub({"org/a": prs[:2]}), max_catchup_days=60)
    lo = NOW - timedelta(days=30)
    assert gh_prs.stored_in_window(store, None, "h1", "R_org/a", lo) == 2
    assert (
        gh_prs.stored_in_window(
            store, None, "h1", "R_org/a", datetime(2026, 2, 11, 0, 0, 1, tzinfo=UTC)
        )
        == 1
    )
    _run(store, FakeGitHub({"org/a": prs}), "reconcile")
    last = store.rows(
        "SELECT props, mode FROM gh_fetch_status ORDER BY fetched_at DESC, mode LIMIT 1"
    )
    assert any(
        r["props"].get("stored_drift") == "1"
        for r in store.rows("SELECT props FROM gh_fetch_status")
    )
    assert last


def test_equal_updated_at_and_a_new_rules_version_reach_the_views(store):
    prs = [_pr(1, "2026-02-20T00:00:00Z")]
    _run(store, FakeGitHub({"org/a": prs}), max_catchup_days=60)
    assert store.rows("SELECT rules_versions FROM v_gh_pr_merged_monthly") == [
        {"rules_versions": ["t1"]}
    ]
    cfg = _cfg()
    cfg.rules.version = "t2"
    cfg.rules.bot_logins = [re.compile("^person1$")]
    _run(store, FakeGitHub({"org/a": prs}), "reconcile", cfg=cfg)
    assert store.rows("SELECT count() AS n FROM gh_pull_requests") == [{"n": 2}]
    got = store.rows(
        "SELECT merged_human, merged_bot, rules_versions FROM v_gh_pr_merged_monthly"
    )
    assert got == [{"merged_human": 0, "merged_bot": 1, "rules_versions": ["t2"]}]


def test_an_older_view_of_a_pr_never_replaces_a_newer_one(store):
    new = _pr(1, "2026-02-20T00:00:00Z")
    old = _pr(1, "2026-02-18T00:00:00Z", state="OPEN", mergedAt=None, closedAt=None)
    _run(store, FakeGitHub({"org/a": [new]}), max_catchup_days=60)
    _run(
        store,
        FakeGitHub({"org/a": [old]}),
        "backfill",
        since=datetime(2026, 2, 1, tzinfo=UTC),
    )
    assert store.rows(
        "SELECT argMax(state, (updated_at, fetched_at)) AS state FROM gh_pull_requests GROUP BY number"
    ) == [{"state": "merged"}]


def test_an_unreadable_repo_leaves_no_rows_and_no_zero_in_the_views(store):
    cfg = _cfg([("h1", "org/a"), ("h1", "org/hidden")])
    fake = FakeGitHub(
        {
            "org/a": [_pr(1, "2026-02-20T00:00:00Z")],
            "org/hidden": [_pr(2, "2026-02-20T00:00:00Z")],
        },
        readable={"org/a"},
    )
    assert _run(store, fake, cfg=cfg, max_catchup_days=60) == gh_prs.EXIT_UNREADABLE
    assert store.rows("SELECT DISTINCT repo FROM gh_pull_requests") == [
        {"repo": "org/a"}
    ]
    assert store.rows("SELECT DISTINCT repo FROM v_gh_pr_merged_monthly") == [
        {"repo": "org/a"}
    ]
    bad = store.rows(
        "SELECT state, readable, issue_count, rows_written FROM gh_fetch_status WHERE repo = 'org/hidden'"
    )
    assert bad == [
        {"state": "unreadable", "readable": 0, "issue_count": None, "rows_written": 0}
    ]


def test_a_count_mismatch_keeps_the_poll_window_open_in_the_real_tables(store):
    prs = [_pr(1, "2026-02-20T00:00:00Z"), _pr(2, "2026-02-25T00:00:00Z")]
    first = FakeGitHub({"org/a": prs}, lie=1)
    assert _run(store, first, max_catchup_days=60) == gh_prs.EXIT_UNREADABLE
    st = store.rows(
        "SELECT state, needs_reconcile, toString(window_from) AS wf FROM gh_fetch_status"
    )[0]
    assert (st["state"], st["needs_reconcile"], st["wf"]) == (
        "error",
        1,
        "2025-12-31 12:00:00.000",
    )
    # The rows are stored, so max(updated_at) is Feb 25, but the next poll still starts at the failed window.
    second = FakeGitHub({"org/a": prs})
    _run(store, second, now=NOW + timedelta(hours=1), max_catchup_days=60)
    assert second.searches[0][1] == "2025-12-31T12:00:00Z"
    # That clean run started before the failed window began, so the following poll is back to the watermark.
    third = FakeGitHub({"org/a": prs})
    _run(store, third, now=NOW + timedelta(hours=2), max_catchup_days=60)
    assert third.searches[0][1] == "2026-02-24T00:00:00Z"


def test_a_persistently_failing_repo_does_not_creep_back_a_day_per_run(store):
    prs = [_pr(1, "2026-02-20T00:00:00Z")]
    starts = []
    for hour in range(4):
        fake = FakeGitHub({"org/a": prs}, lie=1)
        _run(store, fake, now=NOW + timedelta(hours=hour), max_catchup_days=60)
        starts.append(fake.searches[0][1])
    assert starts[1:] == [starts[0]] * 3
    rows = store.rows("SELECT DISTINCT toString(window_from) AS w FROM gh_fetch_status")
    assert len(rows) == 1


def test_a_renamed_repo_counts_each_pr_once_in_both_views(store):
    store.s.query(
        "INSERT INTO gh_pull_requests (host, repo_id, repo, number, author_kind, state, base_ref_kind, "
        "head_ref_kind, created_at, merged_at, closed_at, updated_at, fetched_at, rules_version) VALUES "
        "('h1','R_org/old','org/old',1,'human','merged','other','feature','2026-02-02 00:00:00','2026-02-02 05:00:00',"
        "'2026-02-02 05:00:00','2026-02-10 00:00:00','2026-02-11 00:00:00','t1')"
    )
    node = _pr(1, "2026-02-12T00:00:00Z")
    fake = FakeGitHub(
        {"org/new": [node, _pr(2, "2026-02-13T00:00:00Z")]},
        renamed={"org/old": "org/new"},
        readable={"org/old", "org/new"},
    )
    assert _run(store, fake, cfg=_cfg([("h1", "org/old")]), max_catchup_days=60) == 0
    assert store.rows("SELECT count() AS n FROM gh_pull_requests") == [{"n": 3}]
    assert store.rows("SELECT repo, merged FROM v_gh_pr_merged_monthly") == [
        {"repo": "org/new", "merged": 2}
    ]
    got = store.rows(
        "SELECT merged, merged_human, ttm_h_median_human FROM v_gh_pr_velocity_monthly"
    )
    assert got == [{"merged": 2, "merged_human": 2, "ttm_h_median_human": 5.0}]
    assert (
        _run(store, fake, mode="reconcile", cfg=_cfg([("h1", "org/old")]), days=60) == 0
    )
    assert (
        store.rows(
            "SELECT props FROM gh_fetch_status ORDER BY fetched_at DESC LIMIT 1"
        )[0]["props"]["stored_drift"]
        == "0"
    )


def _starts_over_polls(store, fail_at, polls=8):
    """Starts of each poll's first window; polls in `fail_at` get a count mismatch."""
    prs = [_pr(1, "2026-02-20T00:00:00Z"), _pr(2, "2026-02-25T00:00:00Z")]
    out = []
    for i in range(polls):
        fake = FakeGitHub({"org/a": prs}, lie=1 if i in fail_at else 0)
        _run(store, fake, now=NOW + timedelta(hours=i), max_catchup_days=60)
        out.append(fake.searches[0][1])
    return out


@pytest.mark.parametrize("fail_at", [{0}, {1}, {3}, {0, 1}, {2, 3, 5}, {0, 4}])
def test_a_failed_window_is_re_read_once_then_never_again(store, fail_at):
    starts = _starts_over_polls(store, fail_at)
    normal = (
        "2026-02-24T00:00:00Z"  # the newest stored updatedAt minus the one-day overlap
    )
    open_from = None
    for i, start in enumerate(starts):
        if i == 0:
            open_from = start if i in fail_at else None
            continue
        if open_from:
            assert start == open_from, (
                i,
                starts,
            )  # keeps starting at the failed window
            open_from = start if i in fail_at else None
        else:
            assert start == normal, (i, starts)
            open_from = start if i in fail_at else None
    states = [r["state"] for r in store.rows("SELECT state FROM gh_fetch_status")]
    assert "error" in states and states.count("error") == len(fail_at)
    assert not store.rows(
        "SELECT 1 FROM gh_fetch_status WHERE error_class = 'catchup_capped'"
    )


def test_an_unread_gap_stays_flagged_until_a_run_covers_it(store):
    _run(
        store,
        FakeGitHub({"org/a": [_pr(1, "2026-01-05T00:00:00Z")]}),
        max_catchup_days=60,
    )
    later = NOW + timedelta(days=50)
    prs = {"org/a": [_pr(1, "2026-01-05T00:00:00Z"), _pr(2, "2026-04-18T00:00:00Z")]}
    _run(
        store, FakeGitHub(prs, lie=1), now=later, max_catchup_days=10
    )  # fails from the mark
    for k in (1, 2):  # the gap is older than the cap: read from the cap, gap left open
        fake = FakeGitHub(prs)
        code = _run(store, fake, now=later + timedelta(hours=k), max_catchup_days=10)
        assert code == 2
        assert fake.searches[0][1] == f"2026-04-10T{12 + k}:00:00Z"
    capped = store.rows(
        "SELECT toString(window_from) AS w FROM gh_fetch_status WHERE error_class = 'catchup_capped'"
    )
    assert len(capped) == 2 and all(r["w"].startswith("2026-01-04") for r in capped)
    since = datetime(2026, 1, 1, tzinfo=UTC)
    assert (
        _run(
            store,
            FakeGitHub(prs),
            mode="backfill",
            now=later + timedelta(hours=3),
            since=since,
        )
        == 0
    )
    fake = FakeGitHub(prs)
    assert _run(store, fake, now=later + timedelta(hours=4), max_catchup_days=10) == 0
    assert fake.searches[0][1] == "2026-04-17T00:00:00Z"  # normal again


def test_a_second_over_the_cap_is_recorded_once_and_polls_move_on(store, monkeypatch):
    monkeypatch.setattr(gh_prs, "SEARCH_CAP", 2)
    prs = [_pr(n, "2026-02-20T10:00:00Z") for n in range(1, 5)]
    prs.append(_pr(5, "2026-02-25T00:00:00Z"))
    fake = FakeGitHub({"org/a": prs})
    assert _run(store, fake, max_catchup_days=60) == 2
    assert store.rows("SELECT number FROM gh_pull_requests") == [{"number": 5}]
    (st,) = store.rows(
        "SELECT state, needs_reconcile, issue_count, props FROM gh_fetch_status"
    )
    assert (st["state"], st["needs_reconcile"], st["issue_count"]) == (
        "truncated",
        1,
        5,
    )
    assert st["props"]["truncated_seconds"] == "2026-02-20T10:00:00Z:4"
    again = FakeGitHub({"org/a": prs})
    assert _run(store, again, now=NOW + timedelta(days=3), max_catchup_days=60) == 0
    assert again.searches[0][1] == "2026-02-24T00:00:00Z"
