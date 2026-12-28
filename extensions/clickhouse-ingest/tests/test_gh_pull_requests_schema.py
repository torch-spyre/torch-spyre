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

"""schema/92 on chdb with synthetic PRs: the CHECKs, the newest-version-wins rule and both monthly views."""

import json

import pytest
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier

VIOLATED = "VIOLATED_CONSTRAINT|violated"


@pytest.fixture
def s():
    session = pytest.importorskip("chdb.session")
    sess = session.Session()
    for stmt in SchemaApplier.statements(
        (SCHEMA_DIR / "92-gh-pull-requests.sql").read_text()
    ):
        sess.query(stmt)
    yield sess
    sess.close()


def _rows(sess, sql):
    raw = sess.query(sql, "JSONEachRow").data()
    raw = raw.decode() if isinstance(raw, bytes) else raw
    return [json.loads(line) for line in raw.splitlines()]


def _insert(sess, table, row):
    sess.query(f"INSERT INTO {table} FORMAT JSONEachRow\n" + json.dumps(row))


def _pr(number, hours, created="2026-01-10 00:00:00", repo="org/r1", host="h1", **over):
    """A merged PR whose merge came `hours` after its creation."""
    from datetime import datetime, timedelta

    start = datetime.fromisoformat(created)
    merged = (start + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    row = {
        "host": host, "repo_id": f"id_{repo}", "repo": repo, "number": number, "author_kind": "human",
        "state": "merged", "base_ref_kind": "other", "head_ref_kind": "feature",
        "created_at": created, "merged_at": merged, "closed_at": merged,
        "updated_at": merged, "fetched_at": "2026-02-01 00:00:00",
        "rules_version": "v1",
    }  # fmt: skip
    return {**row, **over}


def _status(**over):
    row = {
        "host": "h1", "repo_id": "id_org/r1", "repo": "org/r1", "fetched_at": "2026-02-01 00:00:00",
        "state": "ok", "readable": 1, "issue_count": 3, "rows_written": 3,
        "window_from": "2026-01-25 00:00:00", "window_to": "2026-02-01 00:00:00",
    }  # fmt: skip
    return {**row, **over}


def test_pr_rows_are_validated(s):
    for bad in (
        {"state": "merged", "merged_at": None},
        {"state": "closed", "merged_at": "2026-01-11 00:00:00"},
        {"state": "open", "merged_at": None, "closed_at": "2026-01-11 00:00:00"},
        {"author_kind": "robot"},
        {"author_kind": "Human"},
        {"head_ref_kind": "hotfix"},
        {"state": "draft"},
        {"number": 0},
        {"rules_version": ""},
    ):
        with pytest.raises(Exception, match=VIOLATED):
            _insert(s, "gh_pull_requests", {**_pr(1, 5), **bad})


def test_a_status_row_states_are_validated(s):
    unreadable = {
        "state": "unreadable",
        "readable": 0,
        "error_class": "not_found",
        "http_status": 404,
    }
    unreadable |= {"issue_count": None, "rows_written": 0}
    partial = {"state": "partial", "readable": 1, "issue_count": None, "rows_written": 2,
               "error_class": "network", "needs_reconcile": 1}  # fmt: skip
    for bad in (
        {**unreadable, "issue_count": 0},
        {**unreadable, "rows_written": 2},
        {**unreadable, "error_class": ""},
        {**unreadable, "readable": 1},
        {**partial, "issue_count": 0},
        {**partial, "error_class": ""},
        {**partial, "needs_reconcile": 0},
        {**partial, "readable": 0},
        {"state": "ok", "issue_count": None},
        {"state": "ok", "error_class": "server"},
        {"state": "ok", "needs_reconcile": 1},
        {"state": "error", "error_class": "count_mismatch", "needs_reconcile": 0},
        {"state": "truncated", "error_class": ""},
        {"state": "skipped_rate_stop", "readable": 1, "issue_count": None, "rows_written": 0, "error_class": "rate_limit"},
        {"state": "skipped_rate_stop", "readable": 0, "issue_count": None, "rows_written": 0,
         "error_class": "rate_limit"},
        {"state": "ok", "window_from": None},
        {"state": "error", "error_class": "count_mismatch", "needs_reconcile": 1, "issue_count": None},
        {"state": "truncated", "error_class": "truncated", "needs_reconcile": 1, "issue_count": None},
        {"state": "mystery"},
        {"error_class": "bogus"},
        {"mode": "weekly"},
    ):  # fmt: skip
        with pytest.raises(Exception, match=VIOLATED):
            _insert(s, "gh_fetch_status", _status(**bad))
    good = [
        unreadable,
        partial,
        {"state": "error", "error_class": "count_mismatch", "needs_reconcile": 1},
        {"state": "truncated", "error_class": "truncated", "needs_reconcile": 1},
        {"state": "partial", "readable": 1, "issue_count": None, "error_class": "write_failed",
         "needs_reconcile": 1},
        {"state": "ok", "rows_written": 0, "window_from": None},
        {"state": "skipped_rate_stop", "readable": 0, "issue_count": None, "rows_written": 0,
         "error_class": "rate_limit", "window_from": None, "window_to": None},
        {},
    ]  # fmt: skip
    for i, row in enumerate(good):
        _insert(s, "gh_fetch_status", _status(repo=f"org/r{i}", **row))
    got = _rows(
        s, "SELECT state, readable, issue_count FROM gh_fetch_status ORDER BY repo"
    )
    assert got[0] == {"state": "unreadable", "readable": 0, "issue_count": None}
    assert got[1] == {"state": "partial", "readable": 1, "issue_count": None}
    assert got[-1] == {"state": "ok", "readable": 1, "issue_count": 3}


_LATEST = """SELECT {cols} FROM
(SELECT host, repo_id, number,
        argMax(state, (updated_at, fetched_at)) AS state,
        argMax(rules_version, (updated_at, fetched_at)) AS rules_version,
        argMax(head_ref_kind, (updated_at, fetched_at)) AS head_ref_kind
 FROM gh_pull_requests GROUP BY host, repo_id, number)"""


def test_the_newest_updated_at_wins_and_a_stale_resend_never_replaces_it(s):
    _insert(s, "gh_pull_requests", _pr(1, 5))
    stale = _pr(
        1, 5, state="open", merged_at=None, closed_at=None,
        updated_at="2026-01-09 00:00:00",
    )  # fmt: skip
    _insert(s, "gh_pull_requests", stale)
    got = _rows(s, _LATEST.format(cols="state"))
    assert [r["state"] for r in got] == ["merged"]
    assert _rows(s, "SELECT merged FROM v_gh_pr_merged_monthly") == [{"merged": 1}]


def test_a_resend_with_the_same_updated_at_is_the_later_insert(s):
    _insert(s, "gh_pull_requests", _pr(1, 5, rules_version="v1"))
    _insert(
        s,
        "gh_pull_requests",
        _pr(1, 5, rules_version="v2", head_ref_kind="backport", fetched_at="2026-02-02 00:00:00"),
    )  # fmt: skip
    got = _rows(s, _LATEST.format(cols="rules_version, head_ref_kind"))
    assert got == [{"rules_version": "v2", "head_ref_kind": "backport"}]


def _synthetic_month(s):
    """Eight merged PRs in 2026-01 on one host, plus rows that must never be counted."""
    for n, hours, over in (
        (1, 10, {}),
        (2, 20, {}),
        (3, 100, {"head_ref_kind": "promotion"}),
        (4, 1, {"author_kind": "bot"}),
        (5, 5, {"author_kind": "agent"}),
        (6, 30, {"head_ref_kind": "backport", "is_revert": 1}),
    ):
        _insert(s, "gh_pull_requests", _pr(n, hours, **over))
    _insert(s, "gh_pull_requests", _pr(7, 40, repo="org/r2"))
    _insert(s, "gh_pull_requests", _pr(8, 50, repo="org/r2", head_ref_kind="other"))
    _insert(s, "gh_pull_requests", _pr(13, 3, author_kind="ghost", author_key=""))
    # An open PR, a closed-unmerged PR, a PR merged in the next month, and another host.
    _insert(
        s,
        "gh_pull_requests",
        _pr(9, 0, state="open", merged_at=None, closed_at=None),
    )
    _insert(s, "gh_pull_requests", _pr(10, 0, state="closed", merged_at=None))
    _insert(s, "gh_pull_requests", _pr(11, 24, created="2026-01-31 23:30:00"))
    _insert(s, "gh_pull_requests", _pr(12, 2, host="h2", repo="org/z1"))


def test_merged_monthly_counts_per_repo_with_the_rule_columns_separate(s):
    _synthetic_month(s)
    got = {
        (r["host"], r["repo"], r["month"]): r
        for r in _rows(s, "SELECT * FROM v_gh_pr_merged_monthly")
    }
    r1 = got[("h1", "org/r1", "2026-01-01")]
    assert {k: r1[k] for k in r1 if k.startswith("merged")} == {
        "merged": 7, "merged_human": 4, "merged_bot": 1, "merged_agent": 1, "merged_ghost": 1,
        "merged_promotion": 1, "merged_backport": 1, "merged_revert": 1,
        "merged_human_promotion": 1, "merged_human_backport": 1,
    }  # fmt: skip
    assert got[("h1", "org/r2", "2026-01-01")]["merged"] == 2
    assert got[("h1", "org/r1", "2026-02-01")]["merged"] == 1
    assert got[("h2", "org/z1", "2026-01-01")]["merged"] == 1
    assert r1["rules_versions"] == ["v1"]
    assert len(got) == 4


def test_velocity_per_host_medians_are_computed_from_rows(s):
    _synthetic_month(s)
    got = {
        (r["host"], r["month"]): r
        for r in _rows(s, "SELECT * FROM v_gh_pr_velocity_monthly")
    }
    jan = got[("h1", "2026-01-01")]
    assert (
        jan["merged"],
        jan["merged_human"],
        jan["merged_bot"],
        jan["merged_agent"],
    ) == (9, 6, 1, 1)
    assert jan["merged_ghost"] == 1
    assert (jan["merged_promotion"], jan["merged_backport"], jan["merged_revert"]) == (
        1,
        1,
        1,
    )
    # hours 1 3 5 10 20 30 40 50 100 (the ghost's 3 included): median 20, p90 = sorted[int(0.9 * 8)] = 50
    assert jan["ttm_h_median_all"] == pytest.approx(20.0)
    assert jan["ttm_h_p90_all"] == pytest.approx(50.0)
    # humans, ghost left out: 10 20 30 40 50 100 -> median 35, p90 = sorted[int(0.9 * 5)] = 50
    assert jan["ttm_h_median_human"] == pytest.approx(35.0)
    assert jan["ttm_h_p90_human"] == pytest.approx(50.0)
    # humans without the 100 h promotion: 10 20 30 40 50 -> median 30, p90 = sorted[int(0.9 * 4)] = 40
    assert jan["ttm_h_median_human_excl_promotion"] == pytest.approx(30.0)
    assert jan["ttm_h_p90_human_excl_promotion"] == pytest.approx(40.0)
    # the per-repo medians (r1: 17.5 h, r2: 45 h) are not the host's
    assert got[("h1", "2026-02-01")]["merged"] == 1
    assert got[("h2", "2026-01-01")]["ttm_h_median_all"] == pytest.approx(2.0)
    assert len(got) == 3


def test_a_merge_at_the_month_edge_lands_in_the_utc_month(s):
    _insert(s, "gh_pull_requests", _pr(1, 0.5, created="2026-01-31 23:00:00"))
    _insert(s, "gh_pull_requests", _pr(2, 1.5, created="2026-01-31 23:00:00"))
    got = _rows(s, "SELECT month, merged FROM v_gh_pr_merged_monthly ORDER BY month")
    assert got == [
        {"month": "2026-01-01", "merged": 1},
        {"month": "2026-02-01", "merged": 1},
    ]


def test_an_unreadable_repo_adds_a_status_row_and_never_a_zero_row(s):
    _synthetic_month(s)
    _insert(
        s,
        "gh_fetch_status",
        _status(
            repo="org/hidden", state="unreadable", readable=0, issue_count=None,
            rows_written=0, error_class="not_found", http_status=404,
        ),
    )  # fmt: skip
    for view in ("v_gh_pr_merged_monthly",):
        assert _rows(
            s, f"SELECT count() AS n FROM {view} WHERE repo = 'org/hidden'"
        ) == [{"n": 0}]
    assert _rows(
        s, "SELECT count() AS n FROM gh_pull_requests WHERE repo = 'org/hidden'"
    ) == [{"n": 0}]
    got = _rows(
        s,
        "SELECT readable, issue_count FROM gh_fetch_status WHERE repo = 'org/hidden'",
    )
    assert got == [{"readable": 0, "issue_count": None}]


def test_the_p90_is_the_lower_rank_and_the_median_averages_the_middle_two(s):
    """Same convention as sorted(hours)[int(0.9 * (n - 1))] and statistics.median."""
    import statistics

    for n in (1, 2, 3, 4, 7, 10, 11):
        s.query("TRUNCATE TABLE gh_pull_requests")
        hours = [float(3 * i * i % 17 + i) for i in range(1, n + 1)]
        for i, h in enumerate(hours, 1):
            _insert(s, "gh_pull_requests", _pr(i, h))
        row = _rows(s, "SELECT * FROM v_gh_pr_velocity_monthly")[0]
        ordered = sorted(hours)
        assert row["ttm_h_p90_human"] == pytest.approx(ordered[int(0.9 * (n - 1))])
        assert row["ttm_h_median_human"] == pytest.approx(statistics.median(hours))


def test_a_cut_with_no_rows_is_nan_not_zero(s):
    _insert(s, "gh_pull_requests", _pr(1, 5, author_kind="bot"))
    row = _rows(
        s, "SELECT ttm_h_p90_human, ttm_h_p90_all FROM v_gh_pr_velocity_monthly"
    )[0]
    assert row["ttm_h_p90_all"] == 5.0
    assert (
        row["ttm_h_p90_human"] != row["ttm_h_p90_human"]
        or row["ttm_h_p90_human"] is None
    )


def test_a_rules_version_change_flows_to_the_views(s):
    _insert(s, "gh_pull_requests", _pr(1, 5, rules_version="v1"))
    assert _rows(s, "SELECT rules_versions FROM v_gh_pr_merged_monthly") == [
        {"rules_versions": ["v1"]}
    ]
    _insert(s, "gh_pull_requests", _pr(1, 5, rules_version="v2", author_kind="bot"))
    got = _rows(
        s, "SELECT merged_human, merged_bot, rules_versions FROM v_gh_pr_merged_monthly"
    )
    assert got == [{"merged_human": 0, "merged_bot": 1, "rules_versions": ["v2"]}]


def test_a_rename_keeps_one_history_under_the_repo_id_and_shows_the_newest_name(s):
    _insert(s, "gh_pull_requests", _pr(1, 5, repo="org/old", repo_id="id_x",
                                       fetched_at="2026-02-01 00:00:00"))  # fmt: skip
    _insert(s, "gh_pull_requests", _pr(1, 5, repo="org/new", repo_id="id_x",
                                       updated_at="2026-02-05 00:00:00",
                                       fetched_at="2026-02-06 00:00:00"))  # fmt: skip
    _insert(s, "gh_pull_requests", _pr(2, 7, repo="org/old", repo_id="id_x",
                                       fetched_at="2026-02-01 00:00:00"))  # fmt: skip
    assert _rows(s, "SELECT repo, repo_id, merged FROM v_gh_pr_merged_monthly") == [
        {"repo": "org/new", "repo_id": "id_x", "merged": 2}
    ]
    assert _rows(s, "SELECT merged FROM v_gh_pr_velocity_monthly") == [{"merged": 2}]


def test_the_status_entity_and_repo_id_are_validated(s):
    for bad in ({"entity": "commit"}, {"repo_id": ""}):
        with pytest.raises(Exception, match=VIOLATED):
            _insert(s, "gh_fetch_status", _status(**bad))
    _insert(s, "gh_fetch_status", _status(entity="issue"))
    _insert(
        s, "gh_fetch_status",
        _status(repo_id="", state="unreadable", readable=0, issue_count=None, rows_written=0,
                error_class="not_found"),
    )  # fmt: skip
    assert _rows(s, "SELECT entity FROM gh_fetch_status ORDER BY entity") == [
        {"entity": "issue"},
        {"entity": "pr"},
    ]
