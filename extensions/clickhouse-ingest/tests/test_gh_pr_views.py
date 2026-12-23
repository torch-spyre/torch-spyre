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

"""schema/93 on chdb with synthetic PRs: the creation-month and first-review views, values computed by hand."""

import json
from datetime import datetime, timedelta

import pytest
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier


@pytest.fixture
def s():
    session = pytest.importorskip("chdb.session")
    sess = session.Session()
    for name in ("92-gh-pull-requests.sql", "93-gh-pr-views.sql"):
        for stmt in SchemaApplier.statements((SCHEMA_DIR / name).read_text()):
            sess.query(stmt)
    yield sess
    sess.close()


def _rows(sess, sql):
    raw = sess.query(sql, "JSONEachRow").data()
    raw = raw.decode() if isinstance(raw, bytes) else raw
    return [json.loads(line) for line in raw.splitlines()]


def _insert(sess, row):
    sess.query("INSERT INTO gh_pull_requests FORMAT JSONEachRow\n" + json.dumps(row))


def _pr(
    number,
    created="2026-01-10 00:00:00",
    review_h=None,
    repo="org/r1",
    host="h1",
    **over,
):
    start = datetime.fromisoformat(created)
    review = (
        (start + timedelta(hours=review_h)).strftime("%Y-%m-%d %H:%M:%S")
        if review_h is not None
        else None
    )
    row = {
        "host": host, "repo_id": f"id_{repo}", "repo": repo, "number": number, "author_kind": "human",
        "state": "open", "base_ref_kind": "other", "head_ref_kind": "feature",
        "created_at": created, "first_review_at": review,
        "updated_at": "2026-03-01 00:00:00", "fetched_at": "2026-03-02 00:00:00",
        "rules_version": "v1",
    }  # fmt: skip
    return {**row, **over}


def test_created_monthly_counts_by_creation_month_with_the_splits(s):
    for row in (
        _pr(1),
        _pr(2, author_kind="bot", is_revert=1),
        _pr(3, author_kind="agent"),
        _pr(4, author_kind="ghost", author_key=""),
        _pr(5, head_ref_kind="promotion"),
        _pr(6, head_ref_kind="backport"),
        _pr(7, author_kind="bot", head_ref_kind="backport"),
        _pr(8, created="2026-02-01 00:00:00"),
        _pr(9, repo="org/r2"),
        _pr(10, host="h2", repo="org/z1"),
        _pr(11, state="closed", closed_at="2026-01-12 00:00:00"),
    ):
        _insert(s, row)
    got = {
        (r["host"], r["repo"], r["month"]): r
        for r in _rows(s, "SELECT * FROM v_gh_pr_created_monthly")
    }
    r1 = got[("h1", "org/r1", "2026-01-01")]
    assert {k: r1[k] for k in r1 if k.startswith("created")} == {
        "created": 8, "created_revert": 1, "created_human": 4, "created_bot": 2, "created_agent": 1, "created_ghost": 1,
        "created_promotion": 1, "created_backport": 2,
        "created_human_promotion": 1, "created_human_backport": 1,
    }  # fmt: skip
    assert got[("h1", "org/r1", "2026-02-01")]["created"] == 1
    assert got[("h1", "org/r2", "2026-01-01")]["created"] == 1
    assert got[("h2", "org/z1", "2026-01-01")]["created"] == 1
    assert len(got) == 4


def test_created_monthly_uses_the_newest_version_and_the_utc_month(s):
    _insert(s, _pr(1, created="2026-01-31 23:30:00", updated_at="2026-01-02 00:00:00"))
    _insert(
        s,
        _pr(
            1,
            created="2026-01-31 23:30:00",
            updated_at="2026-02-01 00:00:00",
            head_ref_kind="backport",
        ),
    )
    _insert(
        s,
        _pr(
            1,
            created="2026-01-31 23:30:00",
            updated_at="2026-01-05 00:00:00",
            head_ref_kind="promotion",
        ),
    )
    got = _rows(
        s,
        "SELECT month, created, created_backport, created_promotion FROM v_gh_pr_created_monthly",
    )
    assert got == [
        {
            "month": "2026-01-01",
            "created": 1,
            "created_backport": 1,
            "created_promotion": 0,
        }
    ]


def test_first_review_medians_and_lower_rank_p90(s):
    # human hours 1 2 4 8 100 (n=5): median 4, p90 = sorted[int(0.9 * 4)] = sorted[3] = 8
    for n, h in enumerate((1, 2, 4, 8, 100), start=1):
        _insert(s, _pr(n, review_h=h))
    # a bot at 50 h: all = 1 2 4 8 50 100 (n=6): median (4 + 8) / 2 = 6, p90 = sorted[int(0.9 * 5)] = sorted[4] = 50
    _insert(s, _pr(6, review_h=50, author_kind="bot"))
    # never reviewed, and another host and month
    _insert(s, _pr(7))
    _insert(s, _pr(8, host="h2", repo="org/z1", review_h=3))
    _insert(s, _pr(9, created="2026-02-05 00:00:00", review_h=6, state="merged",
                   merged_at="2026-02-06 00:00:00", closed_at="2026-02-06 00:00:00"))  # fmt: skip
    got = {
        (r["host"], r["month"]): r
        for r in _rows(s, "SELECT * FROM v_gh_pr_first_review_monthly")
    }
    jan = got[("h1", "2026-01-01")]
    assert (jan["reviewed"], jan["reviewed_human"]) == (6, 5)
    assert jan["ttfr_h_median_human"] == pytest.approx(4.0)
    assert jan["ttfr_h_p90_human"] == pytest.approx(8.0)
    assert jan["ttfr_h_median_all"] == pytest.approx(6.0)
    assert jan["ttfr_h_p90_all"] == pytest.approx(50.0)
    assert got[("h2", "2026-01-01")]["ttfr_h_median_all"] == pytest.approx(3.0)
    assert got[("h1", "2026-02-01")]["ttfr_h_p90_all"] == pytest.approx(6.0)
    assert len(got) == 3


def test_first_review_human_cut_is_nan_when_only_bots_were_reviewed(s):
    _insert(s, _pr(1, review_h=2, author_kind="bot"))
    row = _rows(s, "SELECT * FROM v_gh_pr_first_review_monthly")[0]
    assert (row["reviewed"], row["reviewed_human"]) == (1, 0)
    assert row["ttfr_h_median_all"] == pytest.approx(2.0)
    # JSON renders nan as null, so ask the engine: NaN, not NULL
    nan = _rows(
        s,
        "SELECT isNaN(ttfr_h_median_human) AS m, isNaN(ttfr_h_p90_human) AS p, "
        "isNull(ttfr_h_median_human) AS mn FROM v_gh_pr_first_review_monthly",
    )
    assert nan == [{"m": 1, "p": 1, "mn": 0}]


def test_a_review_before_creation_is_left_out(s):
    _insert(s, _pr(1, review_h=4))
    _insert(s, _pr(2, review_h=-5))
    row = _rows(s, "SELECT * FROM v_gh_pr_first_review_monthly")[0]
    assert row["reviewed"] == 1
    assert row["ttfr_h_median_all"] == pytest.approx(4.0)
    assert row["ttfr_h_p90_all"] == pytest.approx(4.0)


def test_first_review_month_is_the_utc_creation_month(s):
    _insert(s, _pr(1, created="2026-01-31 23:30:00", review_h=48))
    _insert(s, _pr(2, created="2026-02-01 00:00:00", review_h=1))
    got = _rows(
        s, "SELECT month, reviewed FROM v_gh_pr_first_review_monthly ORDER BY month"
    )
    assert got == [
        {"month": "2026-01-01", "reviewed": 1},
        {"month": "2026-02-01", "reviewed": 1},
    ]


def test_first_review_uses_the_newest_version(s):
    _insert(s, _pr(1, review_h=10, updated_at="2026-02-01 00:00:00"))
    _insert(s, _pr(1, review_h=99, updated_at="2026-01-20 00:00:00"))
    got = _rows(s, "SELECT ttfr_h_median_all FROM v_gh_pr_first_review_monthly")
    assert got == [{"ttfr_h_median_all": 10.0}]


def test_the_parity_query_is_per_host_and_month_in_order(s):
    merged = {"state": "merged", "closed_at": "2026-01-12 00:00:00"}
    rows = (
        _pr(1, merged_at="2026-01-12 00:00:00", review_h=None, **merged),
        _pr(2, merged_at="2026-01-12 00:00:00", author_kind="bot", **merged),
        _pr(
            3,
            merged_at="2026-01-12 10:00:00",
            author_kind="ghost",
            author_key="",
            repo="org/r2",
            **merged,
        ),
        _pr(4, merged_at="2026-01-12 00:00:00", author_kind="agent", **merged),
        _pr(5, merged_at="2026-02-12 00:00:00", **merged),
        _pr(6, merged_at="2026-01-12 00:00:00", host="h0", repo="org/z1", **merged),
        _pr(7, merged_at="2025-12-12 00:00:00", **merged),
    )
    for row in rows:
        _insert(s, row)
    sql = (
        (SCHEMA_DIR / "parity" / "gh_pr_merged_by_host.sql")
        .read_text()
        .rstrip()
        .rstrip(";")
    )
    s.query("SET param_from_month = '2026-01-01'")
    s.query("SET param_to_month = '2026-02-01'")
    got = _rows(s, sql)
    assert [(r["host"], r["month"]) for r in got] == [
        ("h0", "2026-01"),
        ("h1", "2026-01"),
        ("h1", "2026-02"),
    ]
    jan = got[1]
    assert (jan["merged"], jan["merged_excl_bot"], jan["merged_excl_bot_ghost"]) == (
        4,
        3,
        2,
    )
    assert (jan["merged_human"], jan["merged_agent"]) == (1, 1)
    # human hours: PR1 created 2026-01-10 merged 01-12 = 48 h, the only human PR in h1/2026-01
    assert jan["tt_merge_h_median"] == pytest.approx(48.0)
    assert jan["tt_merge_h_p90"] == pytest.approx(48.0)
    assert got[0]["merged"] == 1
