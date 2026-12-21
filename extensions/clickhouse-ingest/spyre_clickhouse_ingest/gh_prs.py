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

"""Collect pull requests of the configured repos into gh_pull_requests, one status row per repo and run.

    python -m spyre_clickhouse_ingest.gh_prs poll      --config prs.yaml
    python -m spyre_clickhouse_ingest.gh_prs reconcile --config prs.yaml --days 35
    python -m spyre_clickhouse_ingest.gh_prs backfill  --config prs.yaml --from 2025-11
    ... --dry-run            print the rows instead of reading or writing ClickHouse

The config (YAML or JSON) names the hosts, the repos and the classification rules; see
`examples/gh_prs.example.yaml`. Tokens are read from the environment variables the config NAMES
(`token_env`), never from the config or the command line, and are never printed.

poll       GraphQL search `repo:R is:pr updated:A..B`, A = the repo's newest stored updatedAt minus
           --overlap-days (or --max-catchup-days back with no row yet), B = now.
reconcile  the last --days days re-read whole; GitHub's issueCount must equal the PRs read, and the
           drift against what was stored is reported. A mismatch is a status row and exit 2.
backfill   every PR updated since --from, in month windows.

A window GitHub would truncate (search lists at most 1000) is split in halves until it fits. Rows
replace by (host, repo, number) with the newest updatedAt. A repo that cannot be read gets a
readable=0 status row and no PR rows: GitHub search answers 0 for a repo the token cannot see, so a
readability probe runs first and an unreadable repo is never a zero.

Exit status: 0 done, 2 a repo unreadable or a count mismatch, 4 stopped at the rate-limit reserve.
"""

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

import regex as re

from .schema import Table

EXIT_UNREADABLE = 2
EXIT_BUDGET = 4
SEARCH_CAP = 1000
PAGE = 100
RETRIES = 5
INSERT_ROWS = 500
DEFAULT_FEATURE_HEAD = (
    r"^(feat|feature|fix|chore|docs|refactor|test|ci|perf|build|style)[/-]"
)

_FIELDS = """
number title state isDraft baseRefName headRefName createdAt mergedAt closedAt updatedAt
additions deletions isCrossRepository
author { __typename login }
reviews(first: 1) { totalCount nodes { submittedAt createdAt } }
"""
SEARCH_QUERY = f"""
query($q: String!, $after: String) {{
  rateLimit {{ remaining resetAt }}
  search(query: $q, type: ISSUE, first: {PAGE}, after: $after) {{
    issueCount
    pageInfo {{ hasNextPage endCursor }}
    nodes {{ ... on PullRequest {{ {_FIELDS} }} }}
  }}
}}
"""
PROBE_QUERY = """
query($owner: String!, $name: String!) {
  rateLimit { remaining resetAt }
  repository(owner: $owner, name: $name) { id }
}
"""


class GhPullRequests(Table):
    """One PR per (host, repo, number); the newest updated_at wins. Written by gh_prs."""

    idempotent = True
    name = "gh_pull_requests"
    columns = (
        "host",
        "repo",
        "number",
        "author_kind",
        "author_key",
        "state",
        "is_draft",
        "base_ref",
        "head_ref_kind",
        "created_at",
        "merged_at",
        "closed_at",
        "first_review_at",
        "additions",
        "deletions",
        "is_revert",
        "is_cross_repo",
        "review_count",
        "updated_at",
        "fetched_at",
        "rules_version",
        "props",
    )
    required = ("host", "repo", "number", "rules_version")
    enums = (
        ("author_kind", frozenset({"human", "bot", "agent"})),
        ("state", frozenset({"open", "closed", "merged"})),
        (
            "head_ref_kind",
            frozenset({"promotion", "backport", "feature", "other"}),
        ),
    )


class GhPrFetchStatus(Table):
    """What one collector run saw of one repo; an unreadable repo is readable=0, never a zero count."""

    name = "gh_pr_fetch_status"
    columns = (
        "host",
        "repo",
        "fetched_at",
        "mode",
        "readable",
        "http_status",
        "issue_count",
        "rows_written",
        "window_from",
        "window_to",
        "error_class",
        "props",
    )
    required = ("host", "repo")
    enums = (("mode", frozenset({"poll", "reconcile", "backfill"})),)


class GraphQLError(Exception):
    """A request that did not yield data; error_class is a gh_pr_fetch_status.error_class value."""

    def __init__(self, error_class: str, status: int = 0, detail: str = ""):
        super().__init__(f"{error_class} (http {status}) {detail}".strip())
        self.error_class, self.status = error_class, status


class RateStop(Exception):
    """The rate-limit reserve was reached and the run was told not to wait for the reset."""


class Client(Protocol):
    def query(self, text: str, variables: dict[str, Any]) -> dict[str, Any]:
        """The response's `data` object; raises GraphQLError."""


def _ts(value: str | None) -> datetime | None:
    return (
        datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
        if value
        else None
    )


def _stamp(when: datetime) -> str:
    return when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class GraphQL:
    """GitHub GraphQL over stdlib HTTP, paced and bounded by the rate limit."""

    def __init__(
        self,
        url: str,
        token: str,
        min_interval: float = 1.0,
        reserve: int = 100,
        wait_for_reset: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ):
        self.url, self._token = url, token
        self.min_interval, self.reserve = min_interval, reserve
        self.wait_for_reset = wait_for_reset
        self._sleep, self._clock = sleep, clock
        self._last = 0.0
        self.remaining: int | None = None
        self.reset_at = 0.0

    def query(self, text: str, variables: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(RETRIES):
            self._pace()
            try:
                body = self._post(text, variables)
            except urllib.error.HTTPError as err:
                kind = self._classify(err)
                if kind in ("server", "rate_limit") and attempt < RETRIES - 1:
                    self._sleep(self._backoff(err, attempt))
                    continue
                raise GraphQLError(kind, err.code) from None
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.IncompleteRead,
            ):
                if attempt < RETRIES - 1:
                    self._sleep(2**attempt)
                    continue
                raise GraphQLError("network") from None
            data = body.get("data") or {}
            limit = data.get("rateLimit") or {}
            if limit:
                self.remaining = int(limit["remaining"])
                reset = _ts(limit.get("resetAt"))
                self.reset_at = reset.timestamp() if reset else 0.0
            if body.get("errors") and not data.get("repository", data.get("search")):
                types = {e.get("type") for e in body["errors"]}
                raise GraphQLError(
                    "not_found" if "NOT_FOUND" in types else "server", 200
                )
            return data
        raise GraphQLError("server")

    def _post(self, text: str, variables: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            self.url,
            data=json.dumps({"query": text, "variables": variables}).encode(),
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.load(resp)

    @staticmethod
    def _classify(err: urllib.error.HTTPError) -> str:
        if err.code == 404:
            return "not_found"
        if err.code == 429 or (
            err.code == 403 and (err.headers or {}).get("Retry-After")
        ):
            return "rate_limit"
        if err.code in (401, 403):
            return "auth"
        return "server" if err.code >= 500 else "network"

    def _backoff(self, err: urllib.error.HTTPError, attempt: int) -> float:
        retry = (err.headers or {}).get("Retry-After")
        return float(retry) if retry and retry.isdigit() else float(2**attempt)

    def _pace(self) -> None:
        """One request per min_interval; at the reserve, wait for the reset or stop the run."""
        if self.remaining is not None and self.remaining <= self.reserve:
            if not self.wait_for_reset:
                raise RateStop(f"{self.remaining} requests left")
            self._sleep(max(0.0, self.reset_at - self._clock()) + 1)
            self.remaining = None
        gap = self._last + self.min_interval - self._clock()
        if gap > 0:
            self._sleep(gap)
        self._last = self._clock()


@dataclass
class Rules:
    """Classification of a PR; every pattern is a case-insensitive regex."""

    version: str
    bot_logins: list = field(default_factory=list)
    agent_logins: list = field(default_factory=list)
    promotion: list = field(default_factory=list)  # (base pattern, head pattern) pairs
    backport_head: list = field(default_factory=list)
    backport_base: list = field(default_factory=list)
    feature_head: list = field(
        default_factory=lambda: [re.compile(DEFAULT_FEATURE_HEAD, re.IGNORECASE)]
    )
    revert_title: list = field(
        default_factory=lambda: [re.compile(r"^revert\b", re.IGNORECASE)]
    )
    revert_head: list = field(
        default_factory=lambda: [re.compile(r"^revert[/-]", re.IGNORECASE)]
    )

    @staticmethod
    def _all(patterns) -> list:
        return [re.compile(p, re.IGNORECASE) for p in patterns]

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "Rules":
        version = str(raw.get("rules_version") or "").strip()
        if not version:
            raise ValueError("config: rules_version is required")
        rules = raw.get("rules") or {}
        out = cls(
            version=version,
            bot_logins=cls._all(rules.get("bot_logins", [])),
            agent_logins=cls._all(rules.get("agent_logins", [])),
            promotion=[
                (
                    re.compile(p["base"], re.IGNORECASE),
                    re.compile(p["head"], re.IGNORECASE),
                )
                for p in rules.get("promotion", [])
            ],
            backport_head=cls._all(rules.get("backport_head", [])),
            backport_base=cls._all(rules.get("backport_base", [])),
        )
        for key in ("feature_head", "revert_title", "revert_head"):
            if key in rules:
                setattr(out, key, cls._all(rules[key]))
        return out

    @staticmethod
    def _hit(patterns, text: str) -> bool:
        return any(p.search(text or "") for p in patterns)

    def author_kind(self, typename: str, login: str) -> str:
        """agent beats bot: an agent account is often a bot-typed app."""
        if self._hit(self.agent_logins, login):
            return "agent"
        if typename == "Bot" or self._hit(self.bot_logins, login):
            return "bot"
        return "human"

    def head_ref_kind(self, base: str, head: str) -> str:
        if any(
            b.search(base or "") and h.search(head or "") for b, h in self.promotion
        ):
            return "promotion"
        if self._hit(self.backport_head, head) or self._hit(self.backport_base, base):
            return "backport"
        return "feature" if self._hit(self.feature_head, head) else "other"

    def is_revert(self, title: str, head: str) -> bool:
        return self._hit(self.revert_title, title) or self._hit(self.revert_head, head)


@dataclass
class Host:
    name: str
    api: str
    token_env: str


@dataclass
class Config:
    rules: Rules
    hosts: dict[str, Host]
    repos: list  # (host, owner/name)
    salt_env: str

    @classmethod
    def load(cls, path: str) -> "Config":
        import yaml

        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        hosts = {
            name: Host(name, h["api"], h["token_env"])
            for name, h in (raw.get("hosts") or {}).items()
        }
        repos = []
        for r in raw.get("repos") or []:
            if r["host"] not in hosts:
                raise ValueError(
                    f"config: repo {r['repo']} names unknown host {r['host']}"
                )
            repos.append((r["host"], r["repo"]))
        if not repos:
            raise ValueError("config: no repos")
        return cls(
            Rules.from_config(raw), hosts, repos, str(raw.get("author_salt_env") or "")
        )


def author_key(salt: str, login: str) -> str:
    """Salted hash that tells authors apart without naming them; '' when there is no author."""
    if not login:
        return ""
    return hashlib.sha256(f"{salt}\0{login.lower()}".encode()).hexdigest()[:32]


def build_row(
    node: dict[str, Any],
    host: str,
    repo: str,
    rules: Rules,
    salt: str,
    fetched: datetime,
) -> dict[str, Any]:
    """The gh_pull_requests row for a GraphQL PullRequest node; the title is read, never stored."""
    author = node.get("author") or {}
    login = author.get("login") or ""
    merged, closed = _ts(node.get("mergedAt")), _ts(node.get("closedAt"))
    state = "merged" if merged else "open" if node["state"] == "OPEN" else "closed"
    reviews = node.get("reviews") or {}
    first = (reviews.get("nodes") or [{}])[0] or {}
    return {
        "host": host,
        "repo": repo,
        "number": int(node["number"]),
        "author_kind": rules.author_kind(author.get("__typename") or "", login),
        "author_key": author_key(salt, login),
        "state": state,
        "is_draft": int(bool(node.get("isDraft"))),
        "base_ref": node.get("baseRefName") or "",
        "head_ref_kind": rules.head_ref_kind(
            node.get("baseRefName") or "", node.get("headRefName") or ""
        ),
        "created_at": _ts(node["createdAt"]),
        "merged_at": merged,
        "closed_at": None if state == "open" else closed,
        "first_review_at": _ts(first.get("submittedAt") or first.get("createdAt")),
        "additions": node.get("additions"),
        "deletions": node.get("deletions"),
        "is_revert": int(
            rules.is_revert(node.get("title") or "", node.get("headRefName") or "")
        ),
        "is_cross_repo": int(bool(node.get("isCrossRepository"))),
        "review_count": int(reviews.get("totalCount") or 0),
        "updated_at": _ts(node["updatedAt"]),
        "fetched_at": fetched,
        "rules_version": rules.version,
        "props": {},
    }


def probe(client: Client, repo: str) -> None:
    """Raise GraphQLError(not_found) unless the token can read the repo."""
    owner, _, name = repo.partition("/")
    data = client.query(PROBE_QUERY, {"owner": owner, "name": name})
    if not data.get("repository"):
        raise GraphQLError("not_found", 200)


def search(
    client: Client, repo: str, lo: datetime, hi: datetime
) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    """(issueCount, PR nodes) of every PR updated in [lo, hi], splitting a window GitHub would cap.

    The count of a split window is the sum of its halves', yielded with each half's own nodes.
    """
    q = f"repo:{repo} is:pr updated:{_stamp(lo)}..{_stamp(hi)}"
    first = client.query(SEARCH_QUERY, {"q": q, "after": None})["search"]
    count = first["issueCount"]
    if count > SEARCH_CAP and hi - lo >= timedelta(seconds=2):
        mid = lo + (hi - lo) / 2
        mid = mid.replace(microsecond=0)
        yield from search(client, repo, lo, mid)
        yield from search(client, repo, mid + timedelta(seconds=1), hi)
        return
    nodes, page = [], first
    while True:
        nodes += [n for n in page["nodes"] if n]
        info = page["pageInfo"]
        if not info["hasNextPage"]:
            break
        page = client.query(SEARCH_QUERY, {"q": q, "after": info["endCursor"]})[
            "search"
        ]
    yield count, nodes


@dataclass
class Outcome:
    host: str
    repo: str
    mode: str
    rows: list = field(default_factory=list)
    readable: bool = True
    http_status: int = 0
    issue_count: int | None = None
    error_class: str = ""
    window_from: datetime | None = None
    window_to: datetime | None = None
    drift: int | None = None

    def status_row(self, fetched: datetime) -> dict[str, Any]:
        ok = self.readable
        return {
            "host": self.host,
            "repo": self.repo,
            "fetched_at": fetched,
            "mode": self.mode,
            "readable": int(ok),
            "http_status": self.http_status,
            "issue_count": self.issue_count if ok else None,
            "rows_written": len(self.rows) if ok else 0,
            "window_from": self.window_from,
            "window_to": self.window_to,
            "error_class": self.error_class,
            "props": {} if self.drift is None else {"stored_drift": str(self.drift)},
        }


def collect(
    client: Client,
    cfg: Config,
    host: str,
    repo: str,
    mode: str,
    windows: list,
    salt: str,
    fetched: datetime,
    stored_count: int | None = None,
) -> Outcome:
    """Read every window of one repo; an unreadable repo yields no rows, a failed one is flagged."""
    out = Outcome(host, repo, mode, window_from=windows[0][0], window_to=windows[-1][1])
    try:
        probe(client, repo)
    except GraphQLError as err:
        out.readable, out.error_class, out.http_status = (
            False,
            err.error_class,
            err.status,
        )
        return out
    seen: dict[int, dict[str, Any]] = {}
    total = 0
    try:
        for lo, hi in windows:
            for count, nodes in search(client, repo, lo, hi):
                total += count
                for node in nodes:
                    seen[int(node["number"])] = build_row(
                        node, host, repo, cfg.rules, salt, fetched
                    )
    except GraphQLError as err:
        out.readable, out.error_class, out.http_status = (
            False,
            err.error_class,
            err.status,
        )
        return out
    out.rows, out.issue_count = list(seen.values()), total
    if stored_count is not None:
        out.drift = total - stored_count
    if len(seen) != total:
        out.error_class = "count_mismatch"
    return out


def month_windows(start: datetime, end: datetime) -> list:
    """Inclusive [lo, hi] second windows, one per calendar month from start to end."""
    out, lo = [], start
    while lo < end:
        nxt = (lo.replace(day=1) + timedelta(days=32)).replace(day=1)
        out.append((lo, min(nxt - timedelta(seconds=1), end)))
        lo = nxt
    return out


def watermark(client, db: str, host: str, repo: str) -> datetime | None:
    row = client.query(
        f"SELECT max(updated_at) FROM {GhPullRequests.qualified(db)} "
        "WHERE host = {h:String} AND repo = {r:String}",
        parameters={"h": host, "r": repo},
    ).result_rows[0][0]
    if not row or row.year <= 1970:
        return None
    return row if row.tzinfo else row.replace(tzinfo=timezone.utc)


def stored_in_window(client, db: str, host: str, repo: str, lo: datetime) -> int:
    return int(
        client.query(
            f"SELECT count() FROM {GhPullRequests.qualified(db)} FINAL "
            "WHERE host = {h:String} AND repo = {r:String} AND updated_at >= {lo:DateTime64(3, 'UTC')}",
            parameters={"h": host, "r": repo, "lo": lo},
        ).result_rows[0][0]
    )


def run(
    cfg: Config,
    clients: dict[str, Client],
    store,
    db: str | None,
    mode: str,
    now: datetime,
    salt: str,
    *,
    days: float = 35,
    since: datetime | None = None,
    overlap_days: float = 1,
    max_catchup_days: float = 35,
    only: set | None = None,
    dry_run: bool = False,
    out=sys.stdout,
) -> int:
    """Collect every configured repo; store is a ClickHouse client or None. Returns the exit status."""
    status = 0
    for host, repo in cfg.repos:
        if only and f"{host}/{repo}" not in only and repo not in only:
            continue
        stored = None
        if mode == "backfill":
            windows = month_windows(since, now)
        elif mode == "reconcile":
            lo = now - timedelta(days=days)
            windows = [(lo, now)]
            if store is not None:
                stored = stored_in_window(store, db, host, repo, lo)
        else:
            mark = watermark(store, db, host, repo) if store is not None else None
            lo = (
                mark - timedelta(days=overlap_days)
                if mark
                else now - timedelta(days=max_catchup_days)
            )
            windows = [(lo, now)]
        try:
            res = collect(
                clients[host], cfg, host, repo, mode, windows, salt, now, stored
            )
        except RateStop as stop:
            print(f"[stop] {host}/{repo}: rate limit reserve ({stop})", file=sys.stderr)
            return EXIT_BUDGET
        write(store, db, res, now, dry_run, out)
        if not res.readable or res.error_class:
            status = EXIT_UNREADABLE
            print(
                f"[error] {host}/{repo}: {res.error_class or 'unreadable'}",
                file=sys.stderr,
            )
        else:
            drift = "" if res.drift is None else f", drift vs stored {res.drift:+d}"
            print(
                f"[ok] {host}/{repo}: {len(res.rows)} PRs of {res.issue_count}{drift}",
                file=sys.stderr,
            )
    return status


def write(store, db, res: Outcome, now: datetime, dry_run: bool, out) -> None:
    """Rows first, then the status row, so a status row never promises rows that did not land."""
    status = res.status_row(now)
    if dry_run or store is None:
        for row in res.rows:
            print(
                json.dumps({"table": "gh_pull_requests", **row}, default=str), file=out
            )
        print(
            json.dumps({"table": "gh_pr_fetch_status", **status}, default=str), file=out
        )
        return
    # A count mismatch leaves its rows unwritten only in the sense that the status says so:
    # the rows are real PRs, and rewriting them is idempotent.
    for i in range(0, len(res.rows), INSERT_ROWS):
        GhPullRequests.insert(store, res.rows[i : i + INSERT_ROWS], db=db)
    GhPrFetchStatus.insert(store, [status], db=db)


def _month(value: str) -> datetime:
    when = datetime.fromisoformat(value if len(value) > 7 else value + "-01")
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--database", default="", help="default: $CLICKHOUSE_DB_V2")
    parser.add_argument(
        "--repo", action="append", help="host/owner/name or owner/name; repeatable"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--min-interval", type=float, default=1.0, help="seconds between requests"
    )
    parser.add_argument(
        "--reserve", type=int, default=100, help="stop at this many requests left"
    )
    parser.add_argument("--wait-for-reset", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("poll")
    p.add_argument("--overlap-days", type=float, default=1.0)
    p.add_argument("--max-catchup-days", type=float, default=35.0)
    r = sub.add_parser("reconcile")
    r.add_argument("--days", type=float, default=35.0)
    b = sub.add_parser("backfill")
    b.add_argument(
        "--from", dest="since", type=_month, required=True, help="YYYY-MM or a date"
    )
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    clients: dict[str, Client] = {}
    for name in {h for h, _ in cfg.repos}:
        host = cfg.hosts[name]
        token = os.environ.get(host.token_env, "").strip()
        if not token:
            sys.exit(f"[error] ${host.token_env} is unset (token for {name})")
        clients[name] = GraphQL(
            host.api,
            token,
            args.min_interval,
            args.reserve,
            args.wait_for_reset,
        )
    salt = os.environ.get(cfg.salt_env, "") if cfg.salt_env else ""
    if not salt and not args.dry_run:
        sys.exit(f"[error] author salt ${cfg.salt_env or 'author_salt_env'} is unset")
    store, db = (None, None)
    if not args.dry_run:
        from .gha_runs import connect

        store, db = connect(args.database)
    return run(
        cfg,
        clients,
        store,
        db,
        {"poll": "poll", "reconcile": "reconcile", "backfill": "backfill"}[args.cmd],
        datetime.now(timezone.utc).replace(microsecond=0),
        salt or "dry-run",
        days=getattr(args, "days", 35.0),
        since=getattr(args, "since", None),
        overlap_days=getattr(args, "overlap_days", 1.0),
        max_catchup_days=getattr(args, "max_catchup_days", 35.0),
        only=set(args.repo or ()),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
