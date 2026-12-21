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

import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import regex as re
from spyre_clickhouse_ingest import gh_prs
from spyre_clickhouse_ingest.gh_prs import (
    Config,
    GraphQL,
    GraphQLError,
    Host,
    RateStop,
    Rules,
)

UTC = timezone.utc
NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
EXAMPLE = Path(__file__).parent.parent / "examples" / "gh_prs.example.yaml"


def _rules(**over):
    raw = {
        "rules_version": "t1",
        "rules": {
            "bot_logins": [r"\[bot\]$"],
            "agent_logins": ["^agent-"],
            "promotion": [{"base": "^main$", "head": "^staging$"}],
            "backport_head": ["^backport/"],
            "backport_base": ["^release-"],
        },
    }
    raw["rules"].update(over)
    return Rules.from_config(raw)


def _node(number, updated, **over):
    day = datetime(2026, 2, 1, tzinfo=UTC) + timedelta(days=number)
    node = {
        "number": number, "title": f"Secret title {number}", "state": "MERGED",
        "isDraft": False, "baseRefName": "main", "headRefName": f"feat/x{number}",
        "createdAt": day.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mergedAt": (day + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "closedAt": (day + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updatedAt": updated, "additions": 3, "deletions": 1,
        "isCrossRepository": False,
        "author": {"__typename": "User", "login": f"person{number}"},
        "reviews": {"totalCount": 2, "nodes": [{"submittedAt": "2026-02-03T00:00:00Z", "createdAt": "2026-02-02T00:00:00Z"}]},
    }  # fmt: skip
    return {**node, **over}


def _ts(day, hour=0):
    return f"2026-02-{day:02d}T{hour:02d}:00:00Z"


class FakeGitHub:
    """GraphQL stand-in: per-repo PR nodes, a readable set, paging, and a record of the searches made."""

    def __init__(self, prs, readable=None, page=2, lie=0):
        self.prs, self.page, self.lie = prs, page, lie
        self.readable = set(prs) if readable is None else set(readable)
        self.searches = []

    def query(self, text, variables):
        if text == gh_prs.PROBE_QUERY:
            repo = f"{variables['owner']}/{variables['name']}"
            if repo not in self.readable:
                raise GraphQLError("not_found", 200)
            return {"repository": {"id": "R"}}
        m = re.match(r"repo:(\S+) is:pr updated:(\S+)\.\.(\S+)$", variables["q"])
        repo, lo, hi = m.group(1), m.group(2), m.group(3)
        # GitHub answers 0, not an error, for a repo the token cannot see.
        hits = sorted(
            (n for n in self.prs.get(repo, []) if lo <= n["updatedAt"] <= hi and repo in self.readable),
            key=lambda n: n["number"],
        )  # fmt: skip
        if variables["after"] is None:
            self.searches.append((repo, lo, hi))
        start = int(variables["after"] or 0)
        chunk = hits[start : start + self.page]
        more = start + self.page < len(hits)
        return {
            "search": {
                "issueCount": len(hits) + self.lie,
                "pageInfo": {"hasNextPage": more, "endCursor": str(start + self.page)},
                "nodes": chunk,
            }
        }


def _cfg(repos=(("h1", "org/a"),), salt_env="SALT"):
    return Config(
        _rules(),
        {"h1": Host("h1", "https://example.invalid/graphql", "TOK")},
        list(repos),
        salt_env,
    )


class Store:
    """Stands in for a ClickHouse client: canned watermark and stored count, and the inserts made."""

    def __init__(self, mark=None, stored=0):
        self.mark, self.stored = mark, stored
        self.queries = []

    def query(self, sql, parameters=None):
        self.queries.append((sql, parameters))

        class R:
            pass

        r = R()
        r.result_rows = [(self.mark if "max(updated_at)" in sql else self.stored,)]
        return r


@pytest.fixture
def inserted(monkeypatch):
    got = {"gh_pull_requests": [], "gh_pr_fetch_status": []}
    for cls in (gh_prs.GhPullRequests, gh_prs.GhPrFetchStatus):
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
    assert r.author_kind("", "") == "human"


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
    row = gh_prs.build_row(_node(1, _ts(5)), "h1", "org/a", _rules(), "s", NOW)
    blob = json.dumps(row, default=str)
    assert "Secret title" not in blob and "person1" not in blob
    assert row["author_key"] and row["author_key"] != "person1"
    assert gh_prs.author_key("s", "Person1") == gh_prs.author_key("s", "person1")
    assert gh_prs.author_key("s", "person1") != gh_prs.author_key("other", "person1")
    assert gh_prs.author_key("s", "") == ""


def test_row_states_and_times():
    r = _rules()
    merged = gh_prs.build_row(_node(1, _ts(5)), "h1", "o/a", r, "s", NOW)
    assert merged["state"] == "merged" and merged["merged_at"].tzinfo is not None
    assert merged["first_review_at"] == datetime(2026, 2, 3, tzinfo=UTC)
    assert merged["review_count"] == 2 and merged["is_draft"] == 0
    closed = gh_prs.build_row(
        _node(2, _ts(5), state="CLOSED", mergedAt=None), "h1", "o/a", r, "s", NOW
    )
    assert (
        closed["state"] == "closed"
        and closed["merged_at"] is None
        and closed["closed_at"]
    )
    opened = gh_prs.build_row(
        _node(3, _ts(5), state="OPEN", mergedAt=None, closedAt=None, isDraft=True, reviews={"totalCount": 0, "nodes": []}, author=None),
        "h1", "o/a", r, "s", NOW,
    )  # fmt: skip
    assert (
        opened["state"],
        opened["is_draft"],
        opened["closed_at"],
        opened["first_review_at"],
    ) == ("open", 1, None, None)
    assert (opened["author_kind"], opened["author_key"], opened["review_count"]) == (
        "human",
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
    (st,) = inserted["gh_pr_fetch_status"]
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
    bad = [s for s in inserted["gh_pr_fetch_status"] if s["repo"] == "org/hidden"]
    assert len(bad) == 1
    assert (
        bad[0]["readable"],
        bad[0]["issue_count"],
        bad[0]["rows_written"],
        bad[0]["error_class"],
    ) == (0, None, 0, "not_found")
    assert "org/a" in {s["repo"] for s in inserted["gh_pr_fetch_status"]}


def test_a_failing_search_is_unreadable_not_empty(inserted):
    class Flaky(FakeGitHub):
        def query(self, text, variables):
            if text == gh_prs.SEARCH_QUERY:
                raise GraphQLError("server", 502)
            return super().query(text, variables)

    status = _run(
        Flaky({"org/a": [_node(1, _ts(25))]}), Store(mark=NOW - timedelta(days=2))
    )
    (st,) = inserted["gh_pr_fetch_status"]
    assert status == gh_prs.EXIT_UNREADABLE and inserted["gh_pull_requests"] == []
    assert (
        st["readable"],
        st["issue_count"],
        st["error_class"],
        st["http_status"],
    ) == (0, None, "server", 502)


def test_reconcile_reports_drift_and_passes_when_counts_agree(inserted):
    prs = [_node(n, _ts(20 + n)) for n in range(1, 6)]
    fake = FakeGitHub({"org/a": prs})
    assert _run(fake, Store(stored=3), "reconcile", days=30) == 0
    (st,) = inserted["gh_pr_fetch_status"]
    assert (st["mode"], st["issue_count"], st["rows_written"]) == ("reconcile", 5, 5)
    assert st["props"] == {"stored_drift": "2"}
    assert st["window_from"] == NOW - timedelta(days=30)
    assert len(inserted["gh_pull_requests"]) == 5


def test_reconcile_flags_a_count_mismatch(inserted):
    fake = FakeGitHub({"org/a": [_node(n, _ts(20 + n)) for n in range(1, 4)]}, lie=2)
    assert _run(fake, Store(stored=3), "reconcile") == gh_prs.EXIT_UNREADABLE
    (st,) = inserted["gh_pr_fetch_status"]
    assert (
        st["readable"],
        st["error_class"],
        st["issue_count"],
        st["rows_written"],
    ) == (1, "count_mismatch", 5, 3)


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
    assert [x["table"] for x in lines] == ["gh_pull_requests", "gh_pr_fetch_status"]
    assert inserted == {"gh_pull_requests": [], "gh_pr_fetch_status": []}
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
    with pytest.raises(SystemExit) as stop:
        gh_prs.main(["--config", str(cfg), "--dry-run", "poll"])
    assert "GH_PRS_TOKEN" in str(stop.value)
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
