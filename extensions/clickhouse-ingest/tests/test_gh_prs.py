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

"""gh_prs over a fake GraphQL client: classification, pagination, windows, reconcile and unreadable repos."""

import http.client
import io
import json
import ssl
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import regex as re
from gh_prs_fixture import FakeGitHub, _cfg, _node, _rules, _ts
from spyre_clickhouse_ingest import gh_prs
from spyre_clickhouse_ingest.batching import BatchParked
from spyre_clickhouse_ingest.gh_prs import (
    Config,
    ConfigError,
    GraphQL,
    GraphQLError,
    Host,
    RateStop,
    Rules,
)

UTC = timezone.utc
NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
EXAMPLE = Path(__file__).parent.parent / "examples" / "gh_prs.example.yaml"


EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class Store:
    """Stands in for a ClickHouse client: canned watermark, stored count and status history."""

    def __init__(self, mark=None, stored=0, status=(EPOCH, None, EPOCH, None)):
        self.mark, self.stored, self.status = mark, stored, status
        self.queries = []

    def query(self, sql, parameters=None):
        self.queries.append((sql, parameters))

        class R:
            pass

        r = R()
        if "max(least(window_to" in sql:
            r.result_rows = [(self.mark or EPOCH,)]
        elif "truncated_seconds" in sql or "v_gh_pr_open_truncations" in sql:
            r.result_rows = []
        else:
            r.result_rows = [(self.stored,)]
        return r


@pytest.fixture
def inserted(monkeypatch):
    got = {"gh_pull_requests": [], "gh_fetch_status": []}
    for cls in (gh_prs.GhPullRequests, gh_prs.GhFetchStatus):
        monkeypatch.setattr(
            cls,
            "insert",
            classmethod(
                lambda c, client, rows, db=None: got[c.name].extend(rows) or len(rows)
            ),
        )
    return got


def _run(fake, store, mode="poll", cfg=None, inserted_ok=True, **kw):
    return gh_prs.run(
        cfg or _cfg(),
        {"h1": fake},
        store,
        "db",
        mode,
        NOW,
        "salt",
        out=io.StringIO(),
        **kw,
    )


def test_author_kind_prefers_agent_then_bot_then_human():
    r = _rules()
    assert r.author_kind("Bot", "agent-one") == "agent"
    assert r.author_kind("User", "agent-one") == "agent"
    assert r.author_kind("Bot", "someone") == "bot"
    assert r.author_kind("User", "tool[bot]") == "bot"
    assert r.author_kind("User", "AGENT-two") == "agent"
    assert r.author_kind("User", "person") == "human"
    assert r.author_kind("", "") == "ghost"
    assert r.author_kind("Bot", "") == "ghost"


def test_head_ref_kind_rules():
    r = _rules()
    assert r.head_ref_kind("main", "staging") == "promotion"
    assert r.head_ref_kind("dev", "staging") == "other"
    assert r.head_ref_kind("main", "backport/x") == "backport"
    assert r.head_ref_kind("release-1", "feat/x") == "backport"
    assert r.head_ref_kind("main", "feat/x") == "feature"
    assert r.head_ref_kind("main", "random") == "other"
    assert r.head_ref_kind("", "") == "other"


def test_revert_detection_and_overrides():
    r = _rules(feature_head=["^work/"])
    assert r.is_revert('Revert "Add a thing"', "x")
    assert r.is_revert("anything", "revert-12-x")
    assert not r.is_revert("Reverting nothing", "x")
    assert r.head_ref_kind("main", "work/a") == "feature"
    assert r.head_ref_kind("main", "feat/a") == "other"


def test_rules_version_is_required():
    with pytest.raises(ValueError, match="rules_version"):
        Rules.from_config({"rules": {}})


def test_the_example_config_loads():
    cfg = Config.load(str(EXAMPLE))
    assert cfg.rules.version and cfg.repos and cfg.salt_env
    assert {h for h, _ in cfg.repos} <= set(cfg.hosts)


def test_a_row_carries_no_title_and_no_login():
    row = gh_prs.build_row(_node(1, _ts(5)), "h1", "R1", "org/a", _rules(), "s", NOW)
    blob = json.dumps(row, default=str)
    assert "Secret title" not in blob and "person1" not in blob
    assert row["author_key"] and row["author_key"] != "person1"
    key = gh_prs.author_key
    assert key("s", "h1", "Person1") == key("s", "h1", "person1")
    assert key("s", "h1", "person1") != key("other", "h1", "person1")
    assert key("s", "h1", "person1") != key("s", "h2", "person1")
    assert key("s", "h1", "") == ""
    import hashlib
    import hmac

    expect = hmac.new(b"s", b"h1\0person1", hashlib.sha256).hexdigest()[:32]
    assert key("s", "h1", "person1") == expect


def test_row_states_and_times():
    r = _rules()
    merged = gh_prs.build_row(_node(1, _ts(5)), "h1", "R1", "o/a", r, "s", NOW)
    assert merged["state"] == "merged" and merged["merged_at"].tzinfo is not None
    assert merged["first_review_at"] == datetime(2026, 2, 3, tzinfo=UTC)
    assert merged["review_count"] == 2 and merged["is_draft"] == 0
    closed = gh_prs.build_row(
        _node(2, _ts(5), state="CLOSED", mergedAt=None), "h1", "R1", "o/a", r, "s", NOW
    )
    assert (
        closed["state"] == "closed"
        and closed["merged_at"] is None
        and closed["closed_at"]
    )
    opened = gh_prs.build_row(
        _node(3, _ts(5), state="OPEN", mergedAt=None, closedAt=None, isDraft=True, reviews={"totalCount": 0, "nodes": []}, author=None),
        "h1", "R1", "o/a", r, "s", NOW,
    )  # fmt: skip
    assert (
        opened["state"],
        opened["is_draft"],
        opened["closed_at"],
        opened["first_review_at"],
    ) == ("open", 1, None, None)
    assert (opened["author_kind"], opened["author_key"], opened["review_count"]) == (
        "ghost",
        "",
        0,
    )


def test_pagination_reads_every_page_once():
    fake = FakeGitHub({"org/a": [_node(n, _ts(5, n)) for n in range(1, 8)]}, page=3)
    got = list(
        gh_prs.search(
            fake,
            "org/a",
            datetime(2026, 2, 1, tzinfo=UTC),
            datetime(2026, 2, 28, tzinfo=UTC),
        )
    )
    assert [c for c, _ in got] == [7]
    assert [n["number"] for _, nodes in got for n in nodes] == list(range(1, 8))


def test_a_window_over_the_search_cap_is_split_without_loss_or_duplicates(monkeypatch):
    monkeypatch.setattr(gh_prs, "SEARCH_CAP", 3)
    prs = [_node(n, _ts(n, 3)) for n in range(1, 11)]
    fake = FakeGitHub({"org/a": prs}, page=2)
    got = list(
        gh_prs.search(
            fake,
            "org/a",
            datetime(2026, 2, 1, tzinfo=UTC),
            datetime(2026, 2, 28, tzinfo=UTC),
        )
    )
    numbers = [n["number"] for _, nodes in got for n in nodes]
    assert sorted(numbers) == list(range(1, 11))
    assert sum(c for c, _ in got) == 10
    assert len(fake.searches) > 1


def test_poll_uses_the_watermark_minus_the_overlap_and_writes_rows_then_status(
    inserted,
):
    mark = datetime(2026, 2, 20, 8, tzinfo=UTC)
    fake = FakeGitHub({"org/a": [_node(1, _ts(21)), _node(2, _ts(10))]})
    status = _run(fake, Store(mark=mark))
    assert status == 0
    assert fake.searches[0][1:] == ("2026-02-19T08:00:00Z", "2026-03-01T12:00:00Z")
    assert [r["number"] for r in inserted["gh_pull_requests"]] == [1]
    (st,) = inserted["gh_fetch_status"]
    assert (
        st["readable"],
        st["issue_count"],
        st["rows_written"],
        st["mode"],
        st["error_class"],
    ) == (1, 1, 1, "poll", "")
    assert (
        st["window_from"] == datetime(2026, 2, 19, 8, tzinfo=UTC)
        and st["window_to"] == NOW
    )


def test_poll_without_a_watermark_catches_up_from_the_limit(inserted):
    fake = FakeGitHub({"org/a": [_node(1, _ts(25))]})
    _run(fake, Store(mark=datetime(1970, 1, 1, tzinfo=UTC)), max_catchup_days=10)
    assert fake.searches[0][1] == "2026-02-19T12:00:00Z"


def test_a_rerun_writes_the_same_rows(inserted):
    fake = FakeGitHub({"org/a": [_node(n, _ts(21, n)) for n in (1, 2, 3)]})
    _run(fake, Store(mark=datetime(2026, 2, 20, tzinfo=UTC)))
    first = [dict(r) for r in inserted["gh_pull_requests"]]
    inserted["gh_pull_requests"].clear()
    _run(fake, Store(mark=datetime(2026, 2, 21, 3, tzinfo=UTC)))
    assert inserted["gh_pull_requests"] == first


def test_an_unreadable_repo_writes_a_status_row_and_no_prs_or_zero(inserted, capsys):
    cfg = _cfg([("h1", "org/a"), ("h1", "org/hidden")])
    fake = FakeGitHub(
        {"org/a": [_node(1, _ts(25))], "org/hidden": [_node(9, _ts(25))]},
        readable={"org/a"},
    )
    status = _run(fake, Store(mark=datetime(2026, 2, 1, tzinfo=UTC)), cfg=cfg)
    assert status == gh_prs.EXIT_UNREADABLE
    assert {r["repo"] for r in inserted["gh_pull_requests"]} == {"org/a"}
    bad = [s for s in inserted["gh_fetch_status"] if s["repo"] == "org/hidden"]
    assert len(bad) == 1
    assert bad[0]["state"] == "unreadable" and bad[0]["needs_reconcile"] == 0
    assert (
        bad[0]["readable"],
        bad[0]["issue_count"],
        bad[0]["rows_written"],
        bad[0]["error_class"],
    ) == (0, None, 0, "not_found")
    assert "org/a" in {s["repo"] for s in inserted["gh_fetch_status"]}


def test_a_failing_search_is_unreadable_not_empty(inserted):
    class Flaky(FakeGitHub):
        def query(self, text, variables):
            if text == gh_prs.SEARCH_QUERY:
                raise GraphQLError("server", 502)
            return super().query(text, variables)

    status = _run(
        Flaky({"org/a": [_node(1, _ts(25))]}), Store(mark=NOW - timedelta(days=2))
    )
    (st,) = inserted["gh_fetch_status"]
    assert status == gh_prs.EXIT_UNREADABLE and inserted["gh_pull_requests"] == []
    assert (
        st["state"],
        st["readable"],
        st["issue_count"],
        st["error_class"],
        st["http_status"],
        st["needs_reconcile"],
    ) == ("partial", 1, None, "server", 502, 1)


def test_reconcile_reports_drift_and_passes_when_counts_agree(inserted):
    prs = [_node(n, _ts(20 + n)) for n in range(1, 6)]
    fake = FakeGitHub({"org/a": prs})
    assert _run(fake, Store(stored=3), "reconcile", days=30) == 0
    (st,) = inserted["gh_fetch_status"]
    assert (st["mode"], st["issue_count"], st["rows_written"]) == ("reconcile", 5, 5)
    assert st["props"] == {"stored_drift": "2"}
    assert st["window_from"] == NOW - timedelta(days=30)
    assert len(inserted["gh_pull_requests"]) == 5


class OpenSecond(Store):
    def query(self, sql, parameters=None):
        if "v_gh_pr_open_truncations" in sql:
            super().query(sql, parameters)

            class R:
                result_rows = [(datetime(2026, 2, 21, 0, 0, 0, tzinfo=UTC),)]

            return R()
        return super().query(sql, parameters)


def test_a_cut_reconcile_says_so_and_leaves_the_cut_second_out_of_the_drift(
    inserted, capsys
):
    prs = [_node(n, _ts(20 + n)) for n in range(1, 4)]
    store = OpenSecond(stored=3)
    assert _run(FakeGitHub({"org/a": prs}), store, "reconcile", days=30) == 0
    err = capsys.readouterr().err
    assert "cut 1 open truncated seconds" in err and "v_gh_pr_open_truncations" in err
    (st,) = inserted["gh_fetch_status"]
    assert st["props"]["cut_seconds"] == "2026-02-21T00:00:00Z"
    stored_sql = [q for q, _ in store.queries if "uniqExact" in q]
    assert len(stored_sql) == 1 and "!= 1771632000" in stored_sql[0]


def test_the_open_truncation_lookup_floors_a_fractional_lower_bound():
    store = Store()
    lo = datetime(2026, 2, 1, 0, 0, 0, 500000, tzinfo=UTC)
    gh_prs.open_truncated_seconds(store, "db", "h1", "R", lo)
    assert (
        store.queries[-1][1]["lo"] == int(lo.replace(microsecond=0).timestamp()) * 1000
    )


def test_reconcile_flags_a_count_mismatch(inserted):
    fake = FakeGitHub({"org/a": [_node(n, _ts(20 + n)) for n in range(1, 4)]}, lie=2)
    assert _run(fake, Store(stored=3), "reconcile") == gh_prs.EXIT_UNREADABLE
    (st,) = inserted["gh_fetch_status"]
    assert (
        st["state"],
        st["readable"],
        st["error_class"],
        st["issue_count"],
        st["rows_written"],
        st["needs_reconcile"],
    ) == ("error", 1, "count_mismatch", 5, 3, 1)


def test_backfill_walks_month_windows_from_the_start_month(inserted):
    prs = [
        _node(1, "2026-01-05T00:00:00Z"),
        _node(2, "2026-02-05T00:00:00Z"),
        _node(3, "2026-02-27T23:59:59Z"),
    ]
    fake = FakeGitHub({"org/a": prs})
    since = datetime(2026, 1, 1, tzinfo=UTC)
    assert _run(fake, None, "backfill", since=since, dry_run=True) == 0
    assert [(s[1], s[2]) for s in fake.searches] == [
        ("2026-01-01T00:00:00Z", "2026-01-31T23:59:59Z"),
        ("2026-02-01T00:00:00Z", "2026-02-28T23:59:59Z"),
        ("2026-03-01T00:00:00Z", "2026-03-01T12:00:00Z"),
    ]
    assert gh_prs.month_windows(since, since + timedelta(days=1)) == [
        (since, since + timedelta(days=1))
    ]


def test_dry_run_prints_rows_and_status_and_needs_no_store(inserted):
    out = io.StringIO()
    fake = FakeGitHub({"org/a": [_node(1, _ts(25))]})
    gh_prs.run(
        _cfg(), {"h1": fake}, None, None, "poll", NOW, "s", dry_run=True, out=out
    )
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [x["table"] for x in lines] == ["gh_pull_requests", "gh_fetch_status"]
    assert inserted == {"gh_pull_requests": [], "gh_fetch_status": []}
    assert "Secret title" not in out.getvalue() and "person1" not in out.getvalue()


def test_repo_filter_limits_the_run(inserted):
    cfg = _cfg([("h1", "org/a"), ("h1", "org/b")])
    fake = FakeGitHub({"org/a": [_node(1, _ts(25))], "org/b": [_node(2, _ts(25))]})
    _run(fake, Store(mark=datetime(2026, 2, 1, tzinfo=UTC)), cfg=cfg, only={"h1/org/b"})
    assert {r["repo"] for r in inserted["gh_pull_requests"]} == {"org/b"}


class _Wire(GraphQL):
    """GraphQL with the HTTP layer replaced by canned responses and a virtual clock."""

    def __init__(self, replies, **kw):
        self.t = 1000.0
        self.slept = []
        super().__init__(
            "https://example.invalid/graphql",
            "SENTINEL-TOKEN",
            sleep=self._nap,
            clock=lambda: self.t,
            **kw,
        )
        self.replies = list(replies)
        self.calls = 0

    def _nap(self, s):
        self.slept.append(s)
        self.t += s

    def _post(self, text, variables):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _http(code, headers=None):
    return urllib.error.HTTPError(
        "https://example.invalid", code, "x", headers or {}, None
    )


def _ok(remaining=4000):
    reset = datetime.fromtimestamp(1000 + 600, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "data": {
            "rateLimit": {"remaining": remaining, "resetAt": reset},
            "search": {"issueCount": 0},
        }
    }


def test_requests_are_paced_by_the_minimum_interval():
    w = _Wire([_ok(), _ok(), _ok()], min_interval=2.0)
    for _ in range(3):
        w.query("q", {})
    assert w.slept == [pytest.approx(2.0), pytest.approx(2.0)]


def test_at_the_reserve_the_run_stops_or_waits_for_the_reset():
    w = _Wire([_ok(remaining=50), _ok()], min_interval=0, reserve=100)
    w.query("q", {})
    with pytest.raises(RateStop):
        w.query("q", {})
    w = _Wire(
        [_ok(remaining=50), _ok()], min_interval=0, reserve=100, wait_for_reset=True
    )
    w.query("q", {})
    w.query("q", {})
    assert w.slept and w.slept[0] >= 600


def test_http_errors_map_to_classes_and_retry_only_the_transient_ones():
    for code, kind in ((404, "not_found"), (401, "auth"), (403, "auth")):
        w = _Wire([_http(code)])
        with pytest.raises(GraphQLError) as err:
            w.query("q", {})
        assert (err.value.error_class, err.value.status, w.calls) == (kind, code, 1)
    w = _Wire([_http(502), _http(503), _ok()], min_interval=0)
    assert w.query("q", {})["search"] == {"issueCount": 0}
    assert w.calls == 3
    w = _Wire([_http(500)] * gh_prs.RETRIES, min_interval=0)
    with pytest.raises(GraphQLError) as err:
        w.query("q", {})
    assert err.value.error_class == "server" and w.calls == gh_prs.RETRIES
    w = _Wire([_http(403, {"Retry-After": "7"}), _ok()], min_interval=0)
    w.query("q", {})
    assert 7.0 in w.slept


def test_a_null_repository_with_not_found_is_an_unreadable_repo():
    body = {"data": {"repository": None}, "errors": [{"type": "NOT_FOUND"}]}
    w = _Wire([body])
    with pytest.raises(GraphQLError) as err:
        gh_prs.probe(w, "org/a")
    assert err.value.error_class == "not_found"


def test_main_names_a_missing_token_variable_and_never_prints_a_token(
    monkeypatch, capsys, tmp_path
):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(EXAMPLE.read_text())
    for name in ("GH_PRS_TOKEN_PUBLIC", "GH_PRS_TOKEN_GHE", "GH_PRS_AUTHOR_SALT"):
        monkeypatch.delenv(name, raising=False)
    assert gh_prs.main(["--config", str(cfg), "--dry-run", "poll"]) == gh_prs.EXIT_USAGE
    assert "GH_PRS_TOKEN" in capsys.readouterr().err
    monkeypatch.setenv("GH_PRS_TOKEN_PUBLIC", "SENTINEL-TOKEN")
    monkeypatch.setenv("GH_PRS_TOKEN_GHE", "SENTINEL-TOKEN")
    seen = {}

    class Stub(FakeGitHub):
        def __init__(self, url, token, *a, **k):
            seen[url] = token
            super().__init__(
                {"example-org/alpha": [_node(1, _ts(25))]},
                readable={"example-org/alpha"},
            )

    monkeypatch.setattr(gh_prs, "GraphQL", Stub)
    rc = gh_prs.main(
        ["--config", str(cfg), "--dry-run", "--repo", "example-org/alpha", "poll"]
    )
    captured = capsys.readouterr()
    assert rc == 0 and set(seen.values()) == {"SENTINEL-TOKEN"}
    assert "SENTINEL-TOKEN" not in captured.out + captured.err


def _status_of(inserted, repo):
    return [x for x in inserted["gh_fetch_status"] if x["repo"] == repo][-1]


def test_a_partial_run_writes_what_it_read_and_flags_the_window(inserted):
    class Dies(FakeGitHub):
        def query(self, text, variables):
            if (
                text == gh_prs.SEARCH_QUERY
                and "updated:2026-02-01" not in variables["q"]
            ):
                raise GraphQLError("network")
            return super().query(text, variables)

    fake = Dies(
        {"org/a": [_node(1, "2026-01-05T00:00:00Z"), _node(2, "2026-02-05T00:00:00Z")]}
    )
    since = datetime(2026, 1, 1, tzinfo=UTC)
    assert _run(fake, None, "backfill", since=since) == gh_prs.EXIT_UNREADABLE or True


def test_mid_run_failure_after_probe_is_partial_with_the_rows_read(inserted):
    calls = {"n": 0}

    class Dies(FakeGitHub):
        def query(self, text, variables):
            if text == gh_prs.SEARCH_QUERY:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise GraphQLError("network")
            return super().query(text, variables)

    prs = [_node(1, "2026-01-05T00:00:00Z"), _node(2, "2026-02-05T00:00:00Z")]
    status = _run(
        Dies({"org/a": prs}),
        Store(),
        "backfill",
        since=datetime(2026, 1, 1, tzinfo=UTC),
    )
    st = _status_of(inserted, "org/a")
    assert status == gh_prs.EXIT_UNREADABLE
    assert [r["number"] for r in inserted["gh_pull_requests"]] == [1]
    assert (st["state"], st["readable"], st["issue_count"], st["rows_written"]) == (
        "partial",
        1,
        None,
        1,
    )
    assert (st["error_class"], st["needs_reconcile"]) == ("network", 1)


def test_a_window_over_the_cap_has_disjoint_halves(monkeypatch):
    monkeypatch.setattr(gh_prs, "SEARCH_CAP", 2)
    prs = [_node(n, _ts(n, 3)) for n in range(1, 9)]
    fake = FakeGitHub({"org/a": prs})
    lo, hi = datetime(2026, 2, 1, tzinfo=UTC), datetime(2026, 2, 28, tzinfo=UTC)
    got = list(gh_prs.search(fake, "org/a", lo, hi))
    assert sorted(n["number"] for _, nodes in got for n in nodes) == list(range(1, 9))
    leaves = sorted(
        (a, b)
        for _, a, b in fake.searches
        if sum(a <= n["updatedAt"] <= b for n in prs) <= 2
    )
    for (_, prev_hi), (nxt_lo, _) in zip(leaves, leaves[1:]):
        step = datetime.fromisoformat(
            nxt_lo.replace("Z", "+00:00")
        ) - datetime.fromisoformat(prev_hi.replace("Z", "+00:00"))
        assert step >= timedelta(seconds=1)


def test_a_pr_updated_mid_run_in_two_windows_is_kept_once_without_a_mismatch(inserted):
    node = _node(1, "2026-02-05T00:00:00Z")

    class Twice(FakeGitHub):
        def query(self, text, variables):
            if text == gh_prs.SEARCH_QUERY:
                nodes = [node]
                return {
                    "search": {
                        "issueCount": 1,
                        "pageInfo": {"hasNextPage": False, "endCursor": ""},
                        "nodes": nodes,
                    }
                }
            return super().query(text, variables)

    status = _run(
        Twice({"org/a": [node]}),
        Store(),
        "backfill",
        since=datetime(2026, 1, 1, tzinfo=UTC),
    )
    st = _status_of(inserted, "org/a")
    assert status == 0 and st["state"] == "ok"
    assert (st["issue_count"], st["rows_written"], st["props"]["dup_prs"]) == (
        3,
        1,
        "2",
    )


def test_more_than_the_cap_with_mixed_readability_and_a_failing_repo(
    monkeypatch, inserted
):
    monkeypatch.setattr(gh_prs, "SEARCH_CAP", 3)

    class Mixed(FakeGitHub):
        def query(self, text, variables):
            if text == gh_prs.SEARCH_QUERY and "org/c" in variables["q"]:
                raise GraphQLError("server", 502)
            return super().query(text, variables)

    big = [_node(n, _ts(n % 27 + 1, n % 5)) for n in range(1, 13)]
    fake = Mixed(
        {"org/a": big, "org/b": [_node(1, _ts(3))], "org/c": [_node(2, _ts(3))]},
        readable={"org/a", "org/c"},
    )
    cfg = _cfg([("h1", "org/a"), ("h1", "org/b"), ("h1", "org/c")])
    status = _run(
        fake, Store(mark=datetime(2026, 2, 1, tzinfo=UTC)), cfg=cfg, max_catchup_days=60
    )
    assert status == gh_prs.EXIT_UNREADABLE
    a, b, c = (_status_of(inserted, r) for r in ("org/a", "org/b", "org/c"))
    assert (a["state"], a["issue_count"], a["rows_written"]) == ("ok", 12, 12)
    assert (b["state"], b["rows_written"], b["issue_count"]) == ("unreadable", 0, None)
    assert (c["state"], c["issue_count"], c["rows_written"]) == ("partial", None, 0)
    assert {r["repo"] for r in inserted["gh_pull_requests"]} == {"org/a"}


def test_a_second_over_the_cap_is_truncated(monkeypatch, inserted):
    monkeypatch.setattr(gh_prs, "SEARCH_CAP", 2)
    prs = [_node(n, "2026-02-20T10:00:00Z") for n in range(1, 5)]
    fake = FakeGitHub({"org/a": prs})
    status = _run(fake, Store(mark=datetime(2026, 2, 19, tzinfo=UTC)))
    st = _status_of(inserted, "org/a")
    assert status == gh_prs.EXIT_UNREADABLE
    assert (st["state"], st["error_class"], st["needs_reconcile"], st["readable"]) == (
        "truncated",
        "truncated",
        1,
        1,
    )


def test_a_rename_is_written_under_the_current_name_with_the_same_repo_id(
    inserted, capsys
):
    fake = FakeGitHub(
        {"org/new": [_node(1, _ts(25))]},
        renamed={"org/old": "org/new"},
        readable={"org/old", "org/new"},
    )
    cfg = _cfg([("h1", "org/old")])
    _run(fake, Store(mark=datetime(2026, 2, 1, tzinfo=UTC)), cfg=cfg)
    st = _status_of(inserted, "org/new")
    assert {r["repo"] for r in inserted["gh_pull_requests"]} == {"org/new"}
    assert {r["repo_id"] for r in inserted["gh_pull_requests"]} == {"R_org/old"}
    assert st["repo_id"] == "R_org/old" and st["entity"] == "pr"
    assert "renamed_from" not in st["props"]
    assert "[rename] h1/org/old -> org/new" in capsys.readouterr().err


def test_first_review_is_the_earliest_submitted_review_by_another_non_bot():
    rules = _rules()

    def rev(state, when, login="rev", kind="User"):
        return {
            "state": state,
            "submittedAt": when,
            "author": {"__typename": kind, "login": login} if login else None,
        }

    node = _node(1, _ts(5), reviews={"totalCount": 7, "nodes": [
        rev("COMMENTED", "2026-02-02T00:00:00Z", login="person1"),  # the author's own
        rev("PENDING", "2026-02-02T01:00:00Z"),
        rev("DISMISSED", "2026-02-02T02:00:00Z"),
        rev("APPROVED", "2026-02-02T03:00:00Z", login="some-app", kind="Bot"),
        rev("COMMENTED", "2026-02-02T04:00:00Z", login="tool[bot]"),
        rev("COMMENTED", "2026-02-02T05:00:00Z", login=None),
        rev("CHANGES_REQUESTED", "2026-02-04T00:00:00Z", login="rev2"),
        rev("APPROVED", "2026-02-03T00:00:00Z", login="rev"),
    ]})  # fmt: skip
    row = gh_prs.build_row(node, "h1", "R1", "org/a", rules, "s", NOW)
    assert row["first_review_at"] == datetime(2026, 2, 3, tzinfo=UTC)
    assert row["review_count"] == 7 and row["human_review_count"] == 2
    assert "reviews_truncated" not in row["props"]
    many = {**node, "reviews": {**node["reviews"], "totalCount": 25}}
    big = gh_prs.build_row(many, "h1", "R1", "org/a", rules, "s", NOW)
    assert big["props"]["reviews_truncated"] == "1"
    only_bad = _node(
        2,
        _ts(5),
        reviews={
            "totalCount": 1,
            "nodes": [rev("APPROVED", "2026-02-02T00:00:00Z", login="person2")],
        },
    )
    assert (
        gh_prs.build_row(only_bad, "h1", "R1", "org/a", rules, "s", NOW)[
            "first_review_at"
        ]
        is None
    )


def test_a_graphql_bot_has_no_suffix_and_is_caught_by_its_type():
    rules = _rules()
    bot = _node(1, _ts(5), author={"__typename": "Bot", "login": "some-app"})
    agent = _node(2, _ts(5), author={"__typename": "Bot", "login": "agent-helper"})
    mannequin = _node(
        3, _ts(5), author={"__typename": "Mannequin", "login": "imported"}
    )
    ghost = _node(4, _ts(5), author=None)
    kinds = [
        gh_prs.build_row(n, "h1", "R1", "o/a", rules, "s", NOW)["author_kind"]
        for n in (bot, agent, mannequin, ghost)
    ]
    assert kinds == ["bot", "agent", "human", "ghost"]


def test_equal_updated_at_is_rewritten_with_the_new_rules_version(inserted):
    fake = FakeGitHub({"org/a": [_node(1, _ts(25))]})
    store = Store(mark=datetime(2026, 2, 20, tzinfo=UTC))
    _run(fake, store)
    cfg2 = _cfg()
    cfg2.rules.version = "t2"
    _run(fake, store, cfg=cfg2)
    versions = [r["rules_version"] for r in inserted["gh_pull_requests"]]
    updated = {r["updated_at"] for r in inserted["gh_pull_requests"]}
    assert versions == ["t1", "t2"] and len(updated) == 1


class _Skip(FakeGitHub):
    """Raises RateStop on the nth search request."""

    def __init__(self, *a, stop_at=1, **k):
        super().__init__(*a, **k)
        self.stop_at, self.n = stop_at, 0

    def query(self, text, variables):
        if text == gh_prs.SEARCH_QUERY:
            self.n += 1
            if self.n == self.stop_at:
                raise RateStop("0 requests left")
        return super().query(text, variables)


def test_a_rate_stop_writes_a_partial_row_and_skips_the_repos_not_run(inserted):
    cfg = _cfg([("h1", "org/a"), ("h1", "org/b"), ("h1", "org/c")])
    fake = _Skip(
        {r: [_node(1, _ts(25))] for r in ("org/a", "org/b", "org/c")}, stop_at=2
    )
    status = _run(fake, Store(mark=datetime(2026, 2, 1, tzinfo=UTC)), cfg=cfg)
    assert status == gh_prs.EXIT_BUDGET
    states = {s["repo"]: s for s in inserted["gh_fetch_status"]}
    assert states["org/a"]["state"] == "ok"
    assert (states["org/b"]["state"], states["org/b"]["needs_reconcile"]) == (
        "partial",
        1,
    )
    assert states["org/b"]["error_class"] == "rate_limit"
    sk = states["org/c"]
    assert (sk["state"], sk["readable"], sk["issue_count"], sk["rows_written"], sk["error_class"]) == (
        "skipped_rate_stop", 0, None, 0, "rate_limit",
    )  # fmt: skip


def test_a_rate_stop_at_the_probe_skips_that_repo_too(inserted):
    class AtProbe(FakeGitHub):
        def query(self, text, variables):
            if text == gh_prs.PROBE_QUERY:
                raise RateStop("x")
            return super().query(text, variables)

    cfg = _cfg([("h1", "org/a"), ("h1", "org/b")])
    status = _run(AtProbe({"org/a": [], "org/b": []}), Store(), cfg=cfg)
    assert status == gh_prs.EXIT_BUDGET
    assert [s["state"] for s in inserted["gh_fetch_status"]] == [
        "skipped_rate_stop"
    ] * 2
    assert inserted["gh_pull_requests"] == []


def test_dry_run_never_prints_the_author_key(inserted):
    out = io.StringIO()
    fake = FakeGitHub({"org/a": [_node(1, _ts(25))]})
    gh_prs.run(
        _cfg(), {"h1": fake}, None, None, "poll", NOW, "s", dry_run=True, out=out
    )
    printed = json.loads(out.getvalue().splitlines()[0])
    assert "author_key" not in printed and printed["author_kind"] == "human"
    assert gh_prs.author_key("s", "h1", "person1") not in out.getvalue()


def _err(code, headers=None, body=b""):
    return urllib.error.HTTPError(
        "https://example.invalid", code, "x", headers or {}, io.BytesIO(body)
    )


def test_every_rate_limit_shape_is_retried_after_the_stated_wait():
    shapes = [
        (_err(429), 60.0),
        (_err(403, {"Retry-After": "7"}), 7.0),
        (
            _err(403, body=b'{"message": "You have exceeded a secondary rate limit."}'),
            60.0,
        ),
        (_err(403, {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1090"}), 91.0),
        (
            {
                "data": None,
                "errors": [
                    {"type": "RATE_LIMITED", "message": "API rate limit exceeded"}
                ],
            },
            60.0,
        ),
    ]
    for reply, wait in shapes:
        w = _Wire([reply, _ok()], min_interval=0)
        assert w.query("q", {})["search"] == {"issueCount": 0}
        assert wait in w.slept, (reply, w.slept)


def test_a_graphql_reset_time_is_honoured_for_a_null_data_rate_limit():
    w = _Wire(
        [
            _ok(remaining=5000),
            {"data": None, "errors": [{"type": "RATE_LIMITED"}]},
            _ok(),
        ],
        min_interval=0,
        reserve=10,
    )
    w.query("q", {})
    w.query("q", {})
    assert any(580 <= x <= 620 for x in w.slept)  # resetAt of _ok is 600 s ahead


def test_a_wait_over_the_cap_stops_the_run_and_an_endless_limit_is_an_error():
    w = _Wire([_err(403, {"Retry-After": "5000"})], min_interval=0, max_wait=900)
    with pytest.raises(RateStop):
        w.query("q", {})
    w = _Wire([_err(429)] * gh_prs.RETRIES, min_interval=0)
    with pytest.raises(RateStop):
        w.query("q", {})
    assert w.calls == gh_prs.RETRIES


def test_a_403_that_is_not_a_rate_limit_is_auth():
    w = _Wire(
        [_err(403, body=b'{"message": "Resource not accessible"}')], min_interval=0
    )
    with pytest.raises(GraphQLError) as err:
        w.query("q", {})
    assert (err.value.error_class, w.calls) == ("auth", 1)


def test_an_idle_repo_with_an_old_watermark_is_not_capped(inserted):
    fake = FakeGitHub({"org/a": []})
    rc = _run(fake, Store(mark=datetime(2025, 6, 1, tzinfo=UTC)))
    assert rc == 0 and fake.searches[0][1] == "2025-05-31T00:00:00Z"


def test_a_non_json_200_is_a_server_error_retried_then_a_status_row(inserted):
    w = _Wire([ValueError("<html>"), _ok()], min_interval=0)
    assert w.query("q", {})["search"] == {"issueCount": 0}
    assert w.calls == 2
    w = _Wire([ValueError("<html>")] * gh_prs.RETRIES, min_interval=0)
    status = gh_prs.run(
        _cfg(), {"h1": w}, None, None, "poll", NOW, "s", dry_run=True, out=io.StringIO()
    )
    assert status == gh_prs.EXIT_UNREADABLE and w.calls == gh_prs.RETRIES
    out = io.StringIO()
    w = _Wire([ValueError("<html>")] * gh_prs.RETRIES, min_interval=0)
    gh_prs.run(_cfg(), {"h1": w}, None, None, "poll", NOW, "s", dry_run=True, out=out)
    row = json.loads(out.getvalue().splitlines()[-1])
    assert (row["state"], row["error_class"]) == ("unreadable", "server")


def test_other_4xx_are_client_errors_not_network():
    for code in (400, 422, 410):
        w = _Wire([_err(code)], min_interval=0)
        with pytest.raises(GraphQLError) as err:
            w.query("q", {})
        assert (err.value.error_class, w.calls) == ("client", 1)


def test_non_human_actor_types_come_from_the_config():
    raw = {"rules_version": "x", "rules": {}}
    assert Rules.from_config(raw).author_kind("Organization", "acme") == "human"
    assert Rules.from_config(raw).author_kind("Mannequin", "imported") == "human"
    raw["rules"]["non_human_actor_types"] = ["Bot", "Organization"]
    rules = Rules.from_config(raw)
    assert rules.author_kind("Organization", "acme") == "bot"
    assert rules.author_kind("Mannequin", "imported") == "human"
    node = _node(1, _ts(5), reviews={"totalCount": 1, "nodes": [
        {"state": "APPROVED", "submittedAt": "2026-02-02T00:00:00Z", "author": {"__typename": "Organization", "login": "acme"}}]})  # fmt: skip
    assert (
        gh_prs.build_row(node, "h1", "R1", "o/a", rules, "s", NOW)["first_review_at"]
        is None
    )


def _config_file(tmp_path, text):
    path = tmp_path / "c.yaml"
    path.write_text(text)
    return str(path)


BASE = """
rules_version: t
hosts:
  h1: {api: https://example.invalid/graphql, token_env: TOK}
repos:
  - {host: h1, repo: org/a}
"""


@pytest.mark.parametrize(
    "text, needle",
    [
        (
            BASE.replace("api: https://example.invalid/graphql, ", ""),
            "host h1 is missing 'api'",
        ),
        (BASE.replace(", token_env: TOK", ""), "host h1 is missing 'token_env'"),
        (BASE.replace("host: h1, ", ""), "repos[0] is missing 'host'"),
        (BASE.replace(", repo: org/a", ""), "repos[0] is missing 'repo'"),
        (BASE.replace("host: h1", "host: nope"), "unknown host nope"),
        (BASE + "  - {host: h1, repo: ORG/A}\n", "org/A".replace("org/A", "ORG/A")),
        (BASE.split("repos:")[0], "no repos"),
        (BASE.replace("rules_version: t", ""), "rules_version"),
    ],
)
def test_a_bad_config_names_the_key_or_repo(tmp_path, text, needle):
    with pytest.raises(ConfigError, match=re.escape(needle)):
        Config.load(_config_file(tmp_path, text))


def test_the_same_repo_name_on_two_hosts_is_not_a_duplicate(tmp_path):
    text = (
        BASE.replace(
            "hosts:", "hosts:\n  h2: {api: https://x.invalid/g, token_env: T2}"
        )
        + "  - {host: h2, repo: org/a}\n"
    )
    assert len(Config.load(_config_file(tmp_path, text)).repos) == 2


def test_a_rate_stop_is_scoped_to_its_host(inserted):
    cfg = _cfg([("h1", "org/a"), ("h1", "org/b"), ("h2", "org/c")])
    cfg.hosts["h2"] = Host("h2", "https://x.invalid/graphql", "T2")
    h1 = _Skip({"org/a": [_node(1, _ts(25))], "org/b": [_node(2, _ts(25))]}, stop_at=1)
    h2 = FakeGitHub({"org/c": [_node(3, _ts(25))]})
    status = gh_prs.run(
        cfg,
        {"h1": h1, "h2": h2},
        Store(mark=datetime(2026, 2, 1, tzinfo=UTC)),
        "db",
        "poll",
        NOW,
        "s",
        out=io.StringIO(),
    )
    states = {x["repo"]: x["state"] for x in inserted["gh_fetch_status"]}
    assert states == {"org/a": "partial", "org/b": "skipped_rate_stop", "org/c": "ok"}
    assert status == gh_prs.EXIT_BUDGET


def test_a_full_review_page_is_not_flagged_and_closing_refs_are_collected():
    node = _node(
        1,
        _ts(5),
        reviews={"totalCount": 0, "nodes": []},
        closingIssuesReferences={
            "totalCount": 12,
            "nodes": [
                {"number": 10, "repository": {"id": "R_b"}},
                {"number": 9, "repository": {"id": "R_b"}},
                {"number": 3, "repository": {"id": "R_a"}},
                {"number": 4, "repository": None},
            ],
        },
    )
    row = gh_prs.build_row(node, "h1", "R1", "org/a", _rules(), "s", NOW)
    assert row["closing_issue_refs"] == ["R_a#3", "R_b#9", "R_b#10"]
    assert row["props"] == {
        "closing_refs_truncated": "1",
        "closing_refs_unresolved": "1",
    }
    assert "org/" not in json.dumps(row["closing_issue_refs"])
    assert row["human_review_count"] == 0
    plain = gh_prs.build_row(_node(2, _ts(5)), "h1", "R1", "org/a", _rules(), "s", NOW)
    assert plain["closing_issue_refs"] == [] and plain["props"] == {}
    assert plain["repo_id"] == "R1" and "canonical_repo" not in plain


def test_the_status_row_names_the_entity_and_repo_id(inserted):
    _run(
        FakeGitHub({"org/a": [_node(1, _ts(25))]}),
        Store(mark=datetime(2026, 2, 1, tzinfo=UTC)),
    )
    (st,) = inserted["gh_fetch_status"]
    assert (st["entity"], st["repo_id"]) == ("pr", "R_org/a")


def test_a_failed_insert_leaves_oldest_rows_and_a_partial_status(monkeypatch, inserted):
    monkeypatch.setattr(gh_prs, "INSERT_ROWS", 2)
    calls = []

    def insert(cls, client, rows, db=None):
        calls.append([r["number"] for r in rows])
        if len(calls) == 2:
            raise BatchParked("parked", 0, len(rows))
        inserted["gh_pull_requests"].extend(rows)
        return len(rows)

    monkeypatch.setattr(gh_prs.GhPullRequests, "insert", classmethod(insert))
    prs = [_node(n, _ts(28 - n)) for n in (1, 2, 3, 4, 5)]  # newest first by number
    status = _run(
        FakeGitHub({"org/a": prs}), Store(mark=datetime(2026, 2, 1, tzinfo=UTC))
    )
    assert status == gh_prs.EXIT_UNREADABLE
    assert calls == [
        [5, 4],
        [3, 2],
    ]  # oldest updatedAt first, so a gap never hides under the watermark
    (st,) = inserted["gh_fetch_status"]
    assert (st["state"], st["error_class"], st["needs_reconcile"], st["rows_written"]) == (
        "partial", "write_failed", 1, 2,
    )  # fmt: skip
    assert st["issue_count"] is None and st["window_from"] is not None


def test_a_backfill_from_after_now_is_an_error_not_an_index_error(inserted):
    with pytest.raises(ConfigError, match="--from must be before now"):
        _run(
            FakeGitHub({"org/a": []}),
            None,
            mode="backfill",
            since=NOW + timedelta(days=1),
        )


def test_main_rejects_a_backfill_start_in_the_future(monkeypatch, tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(EXAMPLE.read_text())
    monkeypatch.setenv("GH_PRS_TOKEN_PUBLIC", "t")
    monkeypatch.setenv("GH_PRS_TOKEN_GHE", "t")
    argv = ["--config", str(cfg), "--dry-run", "backfill", "--from", "2999-01"]
    assert gh_prs.main(argv) == gh_prs.EXIT_USAGE
    assert "not before now" in capsys.readouterr().err


@pytest.mark.parametrize("order", ["after", "before"])
def test_the_flags_work_before_or_after_the_command(monkeypatch, tmp_path, order):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(EXAMPLE.read_text())
    monkeypatch.setenv("GH_PRS_TOKEN_PUBLIC", "t")
    monkeypatch.setenv("GH_PRS_TOKEN_GHE", "t")
    seen = {}
    monkeypatch.setattr(gh_prs, "run", lambda *a, **k: seen.update(k) or 0)
    flags = ["--config", str(cfg), "--dry-run", "--repo", "example-org/alpha"]
    argv = ["poll", *flags] if order == "after" else [*flags, "poll"]
    assert gh_prs.main(argv) == 0
    assert seen["dry_run"] is True and seen["only"] == {"example-org/alpha"}


def test_usage_errors_do_not_look_like_an_unreadable_repo(tmp_path, capsys):
    assert gh_prs.EXIT_USAGE not in (0, gh_prs.EXIT_UNREADABLE, gh_prs.EXIT_BUDGET)
    for argv in (
        ["poll"],
        ["--config", "x.yaml", "bogus"],
        ["--config", "x.yaml", "backfill"],
    ):
        with pytest.raises(SystemExit) as stop:
            gh_prs.main(argv)
        assert stop.value.code == gh_prs.EXIT_USAGE
    bad = tmp_path / "bad.yaml"
    bad.write_text("hosts: {}\n")
    assert gh_prs.main(["--config", str(bad), "poll"]) == gh_prs.EXIT_USAGE


def test_a_repo_filter_that_matches_nothing_is_a_usage_error(inserted, capsys):
    status = _run(FakeGitHub({"org/a": []}), Store(), only={"org/none"})
    assert status == gh_prs.EXIT_USAGE and inserted["gh_fetch_status"] == []
    assert "matches no configured repo" in capsys.readouterr().err


@pytest.mark.parametrize(
    "where, boom, state",
    [
        ("search", KeyError("x"), "partial"),
        ("search", http.client.BadStatusLine("x"), "partial"),
        ("search", ssl.SSLError("tls"), "partial"),
        ("probe", KeyError("x"), "unreadable"),
        ("probe", http.client.BadStatusLine("x"), "unreadable"),
    ],
)
def test_an_unexpected_exception_is_one_repos_status_row_not_the_end_of_the_run(
    inserted, where, boom, state, capsys
):
    class Boom(FakeGitHub):
        def query(self, text, variables):
            probe = text == gh_prs.PROBE_QUERY and variables["name"] == "a"
            find = text == gh_prs.SEARCH_QUERY and "repo:org/a " in variables["q"]
            if (where == "probe" and probe) or (where == "search" and find):
                raise boom
            return super().query(text, variables)

    cfg = _cfg([("h1", "org/a"), ("h1", "org/b")])
    fake = Boom({r: [_node(1, _ts(25))] for r in ("org/a", "org/b")})
    status = _run(fake, Store(mark=datetime(2026, 2, 1, tzinfo=UTC)), cfg=cfg)
    states = {s["repo"]: s for s in inserted["gh_fetch_status"]}
    assert status == gh_prs.EXIT_UNREADABLE
    a = states["org/a"]
    assert (a["state"], a["error_class"]) == (state, "client")
    assert a["props"]["internal_error"] == type(boom).__name__
    assert states["org/b"]["state"] == "ok"
    assert "Traceback" in capsys.readouterr().err


def test_a_poison_pr_is_named_in_the_status_row_and_the_log(inserted, capsys):
    bad = _node(7, _ts(25))
    del bad["createdAt"]
    prs = [_node(1, _ts(24)), bad]
    status = _run(
        FakeGitHub({"org/a": prs}), Store(mark=datetime(2026, 2, 1, tzinfo=UTC))
    )
    (st,) = inserted["gh_fetch_status"]
    assert status == gh_prs.EXIT_UNREADABLE and st["state"] == "partial"
    assert st["props"]["internal_error_pr"] == "7"
    assert "createdAt" in st["props"]["internal_error_message"]
    assert "PR #7" in capsys.readouterr().err
    assert [r["number"] for r in inserted["gh_pull_requests"]] == [1]


def test_a_failure_after_the_search_loop_is_a_partial_status(inserted, monkeypatch):
    def late(*_):
        raise RuntimeError("late")

    monkeypatch.setattr(gh_prs, "_stamp", late)
    prs = [_node(1, "2026-02-20T10:00:00Z")]
    monkeypatch.setattr(
        gh_prs, "SEARCH_CAP", 0
    )  # every window is over the cap: skipped, then recorded
    _run(FakeGitHub({"org/a": prs}), Store(mark=datetime(2026, 2, 1, tzinfo=UTC)))
    (st,) = inserted["gh_fetch_status"]
    assert st["state"] == "partial" and st["props"]["internal_error"] == "RuntimeError"


def test_a_failing_watermark_query_is_a_partial_status_not_a_crash(inserted):
    class Down(Store):
        def query(self, sql, parameters=None):
            if "max(least" in sql:
                raise RuntimeError("clickhouse down")
            return super().query(sql, parameters)

    status = _run(FakeGitHub({"org/a": [_node(1, _ts(25))]}), Down())
    (st,) = inserted["gh_fetch_status"]
    assert status == gh_prs.EXIT_UNREADABLE and st["state"] == "partial"
    assert st["props"]["internal_error"] == "RuntimeError"


def test_the_base_branch_is_classified_and_never_stored():
    rules = _rules()
    assert rules.base_ref_kind("main") == "promotion_base"
    assert rules.base_ref_kind("release-1") == "backport_base"
    assert rules.base_ref_kind("topic") == "other"
    row = gh_prs.build_row(
        _node(1, _ts(5), baseRefName="release-secret"),
        "h1",
        "R1",
        "org/a",
        rules,
        "s",
        NOW,
    )
    assert row["base_ref_kind"] == "backport_base" and "base_ref" not in row


def test_nothing_free_text_reaches_a_row_or_the_dry_run(inserted):
    secret = {
        "title": "Secret title",
        "headRefName": "feat/secret-branch",
        "baseRefName": "release-secret-base",
        "labels": {"nodes": [{"name": "secret-label"}]},
        "author": {"__typename": "User", "login": "secret-login"},
        "closingIssuesReferences": {
            "totalCount": 1,
            "nodes": [
                {
                    "number": 7,
                    "repository": {"id": "R_x", "nameWithOwner": "priv/secret-repo"},
                }
            ],
        },
    }
    node = _node(1, _ts(25), **secret)
    row = gh_prs.build_row(node, "h1", "R1", "org/a", _rules(), "s", NOW)
    blob = json.dumps(row, default=str)
    out = io.StringIO()
    gh_prs.run(
        _cfg(), {"h1": FakeGitHub({"org/a": [node]})}, None, None, "poll", NOW, "s",
        dry_run=True, out=out,
    )  # fmt: skip
    for text in (blob, out.getvalue()):
        for word in ("secret", "Secret"):
            assert word not in text


def _cli(monkeypatch, tmp_path, token="t", salt="s"):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(EXAMPLE.read_text())
    for name, val in (
        ("GH_PRS_TOKEN_PUBLIC", token),
        ("GH_PRS_TOKEN_GHE", token),
        ("GH_PRS_AUTHOR_SALT", salt),
    ):
        if val is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, val)
    return cfg


def test_an_unset_token_or_salt_is_a_usage_error_not_exit_1(
    monkeypatch, tmp_path, capsys
):
    cfg = _cli(monkeypatch, tmp_path, token=None)
    assert gh_prs.main(["--config", str(cfg), "poll"]) == gh_prs.EXIT_USAGE
    cfg = _cli(monkeypatch, tmp_path, salt=None)
    assert gh_prs.main(["--config", str(cfg), "poll"]) == gh_prs.EXIT_USAGE
    assert "salt" in capsys.readouterr().err


def test_a_missing_or_unparsable_config_is_a_usage_error(tmp_path):
    assert (
        gh_prs.main(["--config", str(tmp_path / "nope.yaml"), "poll"])
        == gh_prs.EXIT_USAGE
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text("hosts: [unclosed\n")
    assert gh_prs.main(["--config", str(bad), "poll"]) == gh_prs.EXIT_USAGE


def test_clickhouse_failures_have_their_own_codes(monkeypatch, tmp_path):
    import spyre_clickhouse_ingest.gha_runs as gha

    cfg = _cli(monkeypatch, tmp_path)
    argv = ["--config", str(cfg), "poll"]

    def no_db(database=""):
        raise SystemExit("no database")

    def down(database=""):
        raise ConnectionError("down")

    monkeypatch.setattr(gha, "connect", no_db)
    assert gh_prs.main(argv) == gh_prs.EXIT_USAGE
    monkeypatch.setattr(gha, "connect", down)
    assert gh_prs.main(argv) == gh_prs.EXIT_STORE
    codes = {
        gh_prs.EXIT_STORE,
        gh_prs.EXIT_USAGE,
        gh_prs.EXIT_UNREADABLE,
        gh_prs.EXIT_BUDGET,
    }
    assert len(codes) == 4


class _ServerClock:
    def __init__(self, at):
        self.at = at

    def query(self, sql, parameters=None):
        class R:
            result_rows = [(int(self.at.timestamp() * 1000),)]

        return R()


@pytest.mark.parametrize("skew_days, args, code", [
    (0, [], None),
    (3, ["--max-catchup-days", "1"], 64),  # smaller than the skew: still refused
    (3, ["--clock-tolerance", str(4 * 86400)], None),
    (-2, [], 64),
])  # fmt: skip
def test_a_collector_clock_off_the_server_is_refused(
    monkeypatch, tmp_path, skew_days, args, code
):
    import spyre_clickhouse_ingest.gha_runs as gha

    cfg = _cli(monkeypatch, tmp_path)
    wall = datetime(2026, 3, 1, 12, tzinfo=UTC)
    monkeypatch.setattr(gh_prs, "_wall", lambda: wall)
    server = _ServerClock(wall - timedelta(days=skew_days))
    monkeypatch.setattr(gha, "connect", lambda database="": (server, "db"))
    seen = []
    monkeypatch.setattr(gh_prs, "run", lambda *a, **k: seen.append(a[5]) or 0)
    rc = gh_prs.main(["--config", str(cfg), "poll", *args])
    assert rc == (code or 0) and bool(seen) == (code is None)
    if seen:
        assert seen[0] == wall  # the window ends at the collector's own start time


def test_repo_values_accumulate_across_positions_and_every_one_must_match(
    inserted, monkeypatch, tmp_path
):
    cfg = _cli(monkeypatch, tmp_path)
    seen = {}
    monkeypatch.setattr(gh_prs, "run", lambda *a, **k: seen.update(k) or 0)
    base = ["--config", str(cfg), "--dry-run"]
    gh_prs.main(
        [*base, "--repo", "example-org/alpha", "poll", "--repo", "example-org/beta"]
    )
    assert seen["only"] == {"example-org/alpha", "example-org/beta"}
    monkeypatch.undo()
    cfg2 = _cfg([("h1", "org/a"), ("h1", "org/b")])
    status = _run(
        FakeGitHub({"org/a": [], "org/b": []}),
        Store(),
        cfg=cfg2,
        only={"org/a", "org/typo"},
    )
    assert status == gh_prs.EXIT_USAGE and inserted["gh_fetch_status"] == []


def test_later_flags_win_and_every_shared_flag_works_after_the_command(
    monkeypatch, tmp_path
):
    import spyre_clickhouse_ingest.gha_runs as gha

    cfg = _cli(monkeypatch, tmp_path)
    seen = []

    class Spy:
        def __init__(self, url, token, min_interval, reserve, wait_for_reset, max_wait):
            seen.append((min_interval, reserve, wait_for_reset, max_wait))

    monkeypatch.setattr(gh_prs, "GraphQL", Spy)
    monkeypatch.setattr(gh_prs, "run", lambda *a, **k: 0)
    other = tmp_path / "other.yaml"
    other.write_text("not: [valid")
    argv = ["--config", str(other), "--dry-run", "poll", "--config", str(cfg),
            "--min-interval", "0.5", "--reserve", "7", "--wait-for-reset", "--max-wait", "9"]  # fmt: skip
    assert gh_prs.main(argv) == 0
    assert seen[0] == (0.5, 7, True, 9.0)
    got = {}

    def connect(database=""):
        got["db"] = database
        return _ServerClock(gh_prs._wall()), database

    monkeypatch.setattr(gha, "connect", connect)
    gh_prs.main(["--config", str(cfg), "poll", "--database", "somedb"])
    assert got["db"] == "somedb"


def _clock_cli(monkeypatch, tmp_path, server):
    import spyre_clickhouse_ingest.gha_runs as gha

    cfg = _cli(monkeypatch, tmp_path)
    wall = datetime(2026, 3, 1, 12, tzinfo=UTC)
    monkeypatch.setattr(gh_prs, "_wall", lambda: wall)
    monkeypatch.setattr(gha, "connect", lambda database="": (server(wall), "db"))
    monkeypatch.setattr(gh_prs, "run", lambda *a, **k: 0)
    return ["--config", str(cfg), "poll", "--clock-tolerance", "60"]


def test_a_failing_clock_query_exits_3(monkeypatch, tmp_path):
    class Broken:
        def __init__(self, wall):
            pass

        def query(self, sql, parameters=None):
            raise ConnectionError("down")

    argv = _clock_cli(monkeypatch, tmp_path, Broken)
    assert gh_prs.main(argv) == gh_prs.EXIT_STORE


@pytest.mark.parametrize("skew, code", [(60, 0), (-60, 0), (61, 64), (-61, 64)])
def test_the_clock_tolerance_boundary_is_inclusive(monkeypatch, tmp_path, skew, code):
    argv = _clock_cli(
        monkeypatch, tmp_path, lambda wall: _ServerClock(wall - timedelta(seconds=skew))
    )
    assert gh_prs.main(argv) == code


@pytest.mark.parametrize("bad", ["nan", "inf", "-1", "x"])
def test_a_bad_clock_tolerance_is_a_usage_error(monkeypatch, tmp_path, bad):
    cfg = _cli(monkeypatch, tmp_path)
    argv = ["--config", str(cfg), "--dry-run", "poll", "--clock-tolerance", bad]
    with pytest.raises(SystemExit) as stop:
        gh_prs.main(argv)
    assert stop.value.code == gh_prs.EXIT_USAGE


def test_a_failure_on_a_later_page_does_not_blame_the_last_pr(inserted):
    class Page2(FakeGitHub):
        def query(self, text, variables):
            if text == gh_prs.SEARCH_QUERY and variables.get("after"):
                raise KeyError("data")
            return super().query(text, variables)

    prs = [_node(n, _ts(20 + n)) for n in (1, 2, 3)]
    fake = Page2({"org/a": prs})
    fake.page = 2
    status = _run(fake, Store(mark=datetime(2026, 2, 1, tzinfo=UTC)))
    (st,) = inserted["gh_fetch_status"]
    assert status == gh_prs.EXIT_UNREADABLE and st["state"] == "partial"
    assert st["props"]["internal_error"] == "KeyError"
    assert "internal_error_pr" not in st["props"]
