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

poll       GraphQL search `repo:R is:pr updated:A..B sort:updated-asc`, B = now and A = the newest window end
           (B) of an earlier poll that finished ok or truncated, minus --overlap-days; a gap longer than a
           month is read in month windows. Failed (partial, error) and skipped runs never advance A, so
           everything they missed is read again by the next poll, however many fail in a row. With no such
           poll yet (an empty table) A is --max-catchup-days back: the cap applies to the first run only.
reconcile  the last --days days re-read whole, except seconds still open in v_gh_pr_open_truncations (cut out
           like a poll does, and kept open), so a known burst does not fail every run; every other PR GitHub
           counts must be delivered (a PR updated mid-run may appear in two windows and is kept once), and the drift against what was stored
           is reported. A mismatch is a status row (state error) and exit 2. Reconcile and backfill never
           advance the poll watermark (they may cover only part of the time since the last poll).
backfill   every PR updated since --from, in month windows.

A window GitHub would truncate (search lists at most 1000) is split in halves until it fits. A single
second that still exceeds it cannot be listed: it is skipped, recorded in props.truncated_seconds, and the
run ends state truncated (needs_reconcile=1, exit 2). A truncated poll does advance the watermark, and later
polls cut the remembered second out of their windows, so they do not fail on it again. The PRs of that second
are not collected; v_gh_pr_open_truncations lists such seconds until a backfill that covers one finishes ok.
A reconcile cuts the still-open seconds out of its windows like a poll and ends ok with them unread (the
[ok] line says how many, props.cut_seconds names them), so it never closes one; the collector login needs
SELECT on that view. Each leaf window is recounted after paging, and the run is an error (count_mismatch) when the PRs
delivered differ from that recount. A PR updated while paging leaves the window and is read by the next poll.
Rows are keyed by (host, repo_id, number), repo_id being the repository's immutable node id, and read as the
newest updatedAt per PR. The readability probe runs first, because GitHub search answers 0 for a repo the
token cannot see: a failed probe is state unreadable, a failure after it is state partial (rate
limit, 5xx, network), and neither writes a count. A repo renamed on the host (probe's nameWithOwner
differs from the config) is written under its current name and logged; its history stays under its repo_id.

Authors: a PR with no author (deleted account) is `ghost`, never `human`. author_key is an
HMAC-SHA256 keyed by the salt over host and login, so it is host-scoped (the same login on two hosts
differs) and rotating the salt breaks author continuity. first_review_at is the earliest submitted
APPROVED, CHANGES_REQUESTED or COMMENTED review by another, non-bot, non-agent, non-deleted account among the first 20
(approximate: props.reviews_truncated=1 when there were more; DISMISSED and PENDING reviews are excluded and the
oldest-first order of reviews(first: 20) is assumed). human_review_count counts those same reviews; review_count
is GitHub's total. closing_issue_refs holds the first 10 issues the PR closes as '<repo node id>#<number>', never a
repo name (props.closing_refs_truncated=1 beyond, closing_refs_unresolved=1 for a reference with no readable repo).
The base branch is classified into base_ref_kind and not stored.

Rate limits: HTTP 429, 403 with Retry-After or "rate limit" in the message, and a 200 with a
RATE_LIMITED error are retried after the Retry-After or reset time; a wait longer than --max-wait
stops the run (exit 4), as does reaching --reserve without --wait-for-reset. The rows already read
are written as a partial status, and each repo of the same host not yet run gets a skipped_rate_stop status row.

Exit status: 0 done, 2 a repo unreadable, partial, truncated or a count mismatch, 4 stopped by the
rate limit, 3 ClickHouse unreachable at start (connect or clock query; a failure mid-run is 2), 64 a usage
or config error (bad flags, config or config file, an unset token or salt variable, no database, a --repo
that matches nothing, a collector clock off the server's; this writes no status row).
"""

import argparse
import hashlib
import hmac
import http.client
import json
import math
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
EXIT_STORE = 3
EXIT_USAGE = 64
CLOCK_TOLERANCE = 300.0
SEARCH_CAP = 1000
PAGE = 100
WINDOW_RETRIES = 3
RETRIES = 5
INSERT_ROWS = 500
REVIEWS_FETCHED = 20
CLOSING_FETCHED = 10
REVIEW_STATES = frozenset({"APPROVED", "CHANGES_REQUESTED", "COMMENTED"})
ERROR_CLASSES = frozenset(
    {
        "",
        "not_found",
        "auth",
        "rate_limit",
        "server",
        "network",
        "client",
        "count_mismatch",
        "truncated",
        "write_failed",
    }
)
DEFAULT_FEATURE_HEAD = (
    r"^(feat|feature|fix|chore|docs|refactor|test|ci|perf|build|style)[/-]"
)

_FIELDS = f"""
number title state isDraft baseRefName headRefName createdAt mergedAt closedAt updatedAt
additions deletions isCrossRepository
author {{ __typename login }}
reviews(first: {REVIEWS_FETCHED}) {{ totalCount nodes {{ state submittedAt author {{ __typename login }} }} }}
closingIssuesReferences(first: {CLOSING_FETCHED}) {{ totalCount nodes {{ number repository {{ id }} }} }}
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
  repository(owner: $owner, name: $name) { id nameWithOwner }
}
"""


class GhPullRequests(Table):
    """One PR per (host, repo_id, number); readers take the newest updated_at. Written by gh_prs."""

    idempotent = True
    name = "gh_pull_requests"
    columns = (
        "host",
        "repo_id",
        "repo",
        "number",
        "author_kind",
        "author_key",
        "state",
        "is_draft",
        "base_ref_kind",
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
        "human_review_count",
        "closing_issue_refs",
        "updated_at",
        "fetched_at",
        "rules_version",
        "props",
    )
    required = ("host", "repo_id", "repo", "number", "rules_version")
    enums = (
        ("author_kind", frozenset({"human", "bot", "agent", "ghost"})),
        ("state", frozenset({"open", "closed", "merged"})),
        (
            "head_ref_kind",
            frozenset({"promotion", "backport", "feature", "other"}),
        ),
        ("base_ref_kind", frozenset({"promotion_base", "backport_base", "other"})),
    )


class GhFetchStatus(Table):
    """What one collector run saw of one repo and entity; an unreadable or failed repo has no count, never a zero."""

    name = "gh_fetch_status"
    columns = (
        "host",
        "repo_id",
        "repo",
        "entity",
        "fetched_at",
        "mode",
        "state",
        "readable",
        "http_status",
        "issue_count",
        "rows_written",
        "window_from",
        "window_to",
        "error_class",
        "needs_reconcile",
        "props",
    )
    required = ("host", "repo")
    enums = (
        ("entity", frozenset({"pr", "issue"})),
        ("error_class", ERROR_CLASSES),
        ("mode", frozenset({"poll", "reconcile", "backfill"})),
        (
            "state",
            frozenset(
                {
                    "ok",
                    "unreadable",
                    "partial",
                    "error",
                    "truncated",
                    "skipped_rate_stop",
                }
            ),
        ),
    )


class ConfigError(ValueError):
    """The config file is unusable; the message names the key or repo."""


class GraphQLError(Exception):
    """A request that did not yield data; error_class is a gh_fetch_status.error_class value."""

    def __init__(self, error_class: str, status: int = 0, detail: str = ""):
        super().__init__(f"{error_class} (http {status}) {detail}".strip())
        self.error_class, self.status = error_class, status


class RateStop(Exception):
    """The rate-limit reserve was reached and the run was told not to wait for the reset."""


class Truncated(Exception):
    """One second of updates that GitHub search would still cap."""

    def __init__(self, count: int):
        super().__init__(f"{count} PRs in one second")
        self.count = count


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
        max_wait: float = 900.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ):
        self.url, self._token = url, token
        self.min_interval, self.reserve = min_interval, reserve
        self.wait_for_reset, self.max_wait = wait_for_reset, max_wait
        self._sleep, self._clock = sleep, clock
        self._last = 0.0
        self.remaining: int | None = None
        self.reset_at = 0.0

    def query(self, text: str, variables: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(RETRIES):
            self._pace()
            status, kind = 200, "rate_limit"
            try:
                body = self._post(text, variables)
            except urllib.error.HTTPError as err:
                status, kind = err.code, self._classify(err)
                if kind == "rate_limit":
                    reset = (err.headers or {}).get("X-RateLimit-Reset")
                    if reset and str(reset).isdigit():
                        self.reset_at = float(reset)
                    wait = self._rate_wait(
                        attempt, (err.headers or {}).get("Retry-After")
                    )
                elif kind == "server":
                    wait = float(2**attempt)
                else:
                    raise GraphQLError(kind, err.code) from None
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                status, kind, wait = 0, "network", float(2**attempt)
            except ValueError:  # a 200 that is not JSON (a proxy's HTML page)
                status, kind, wait = 200, "server", float(2**attempt)
            else:
                if any(
                    e.get("type") == "RATE_LIMITED" for e in body.get("errors") or []
                ):
                    wait = self._rate_wait(attempt, None)
                else:
                    return self._data(body)
            if attempt == RETRIES - 1:
                if kind == "rate_limit":
                    raise RateStop("rate limited after every retry")
                raise GraphQLError(kind, status)
            self._sleep(wait)
        raise GraphQLError("server")

    def _data(self, body: dict[str, Any]) -> dict[str, Any]:
        data = body.get("data") or {}
        limit = data.get("rateLimit") or {}
        if limit:
            self.remaining = int(limit["remaining"])
            reset = _ts(limit.get("resetAt"))
            self.reset_at = reset.timestamp() if reset else 0.0
        if body.get("errors") and not data.get("repository", data.get("search")):
            types = {e.get("type") for e in body["errors"]}
            raise GraphQLError("not_found" if "NOT_FOUND" in types else "server", 200)
        return data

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
        if err.code == 429:
            return "rate_limit"
        if err.code == 403:
            headers = err.headers or {}
            try:
                message = err.read().decode("utf-8", "replace").lower()
            except Exception:  # noqa: BLE001 -- an unreadable body is just no message
                message = ""
            if (
                headers.get("Retry-After")
                or str(headers.get("X-RateLimit-Remaining")) == "0"
                or "rate limit" in message
            ):
                return "rate_limit"
            return "auth"
        if err.code == 401:
            return "auth"
        if err.code >= 500:
            return "server"
        return "client" if 400 <= err.code < 500 else "network"

    def _rate_wait(self, attempt: int, retry_after) -> float:
        """Seconds to wait out a rate limit; RateStop when that is longer than max_wait."""
        now = self._clock()
        if retry_after and str(retry_after).isdigit():
            wait = float(retry_after)
        elif self.reset_at > now:
            wait = self.reset_at - now + 1
        else:
            wait = 60.0 * (attempt + 1)
        if wait > self.max_wait:
            raise RateStop(f"rate limited for {int(wait)}s, over --max-wait")
        return wait

    def _pace(self) -> None:
        """One request per min_interval; at the reserve, wait for the reset or stop the run."""
        if self.remaining is not None and self.remaining <= self.reserve:
            if not self.wait_for_reset:
                raise RateStop(f"{self.remaining} requests left")
            wait = max(0.0, self.reset_at - self._clock()) + 1
            if wait > self.max_wait:
                raise RateStop(f"reset in {int(wait)}s, over --max-wait")
            self._sleep(wait)
            self.remaining = None
        gap = self._last + self.min_interval - self._clock()
        if gap > 0:
            self._sleep(gap)
        self._last = self._clock()


@dataclass
class Rules:
    """Classification of a PR; every pattern is a case-insensitive regex."""

    version: str
    non_human_types: frozenset = frozenset(
        {"Bot"}
    )  # GraphQL actor types that are not people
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
            raise ConfigError("config: rules_version is required")
        rules = raw.get("rules") or {}
        out = cls(
            version=version,
            non_human_types=frozenset(rules.get("non_human_actor_types") or ["Bot"]),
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
        """ghost: no account; agent beats bot (an agent account is often a bot-typed app)."""
        if not login:
            return "ghost"
        if self._hit(self.agent_logins, login):
            return "agent"
        if typename in self.non_human_types or self._hit(self.bot_logins, login):
            return "bot"
        return "human"

    def base_ref_kind(self, base: str) -> str:
        """The base branch is classified and never stored."""
        if any(b.search(base or "") for b, _ in self.promotion):
            return "promotion_base"
        return "backport_base" if self._hit(self.backport_base, base) else "other"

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
        hosts = {}
        for name, h in (raw.get("hosts") or {}).items():
            for key in ("api", "token_env"):
                if not isinstance(h, dict) or not h.get(key):
                    raise ConfigError(f"config: host {name} is missing '{key}'")
            hosts[name] = Host(name, h["api"], h["token_env"])
        repos, seen = [], set()
        for i, r in enumerate(raw.get("repos") or []):
            for key in ("host", "repo"):
                if not isinstance(r, dict) or not r.get(key):
                    raise ConfigError(f"config: repos[{i}] is missing '{key}'")
            if r["host"] not in hosts:
                raise ConfigError(
                    f"config: repo {r['repo']} names unknown host {r['host']}"
                )
            effective = (r["host"], r["repo"].lower())
            if effective in seen:
                raise ConfigError(
                    f"config: repo {r['repo']} on {r['host']} is listed twice"
                )
            seen.add(effective)
            repos.append((r["host"], r["repo"]))
        if not repos:
            raise ConfigError("config: no repos")
        return cls(
            Rules.from_config(raw),
            hosts,
            repos,
            str(raw.get("author_salt_env") or ""),
        )


def author_key(salt: str, host: str, login: str) -> str:
    """Host-scoped HMAC-SHA256 of the login, to tell authors apart without naming them; '' for none."""
    if not login:
        return ""
    msg = f"{host}\0{login.lower()}".encode()
    return hmac.new(salt.encode(), msg, hashlib.sha256).hexdigest()[:32]


def human_reviews(node: dict[str, Any], rules: Rules) -> list[datetime | None]:
    """submittedAt of each fetched review by another, non-bot account in a REVIEW_STATES state."""
    own = ((node.get("author") or {}).get("login") or "").lower()
    out = []
    for rev in (node.get("reviews") or {}).get("nodes") or []:
        who = rev.get("author") or {}
        login = who.get("login") or ""
        if (
            not login
            or login.lower() == own
            or rev.get("state") not in REVIEW_STATES
            or who.get("__typename") in rules.non_human_types
            or rules._hit(rules.bot_logins, login)
            or rules._hit(rules.agent_logins, login)
        ):
            continue
        out.append(_ts(rev.get("submittedAt")))
    return out


def first_review(node: dict[str, Any], rules: Rules) -> datetime | None:
    """Earliest of the human reviews fetched; approximate when the reviews were truncated."""
    return min((t for t in human_reviews(node, rules) if t), default=None)


def closing_refs(node: dict[str, Any]) -> tuple[list[str], bool]:
    """('<repo node id>#<number>' sorted by id then number, whether any reference had no readable repository)."""
    refs = [
        r for r in (node.get("closingIssuesReferences") or {}).get("nodes") or [] if r
    ]
    known = [r for r in refs if (r.get("repository") or {}).get("id")]
    known.sort(key=lambda r: (r["repository"]["id"], int(r["number"])))
    return [f"{r['repository']['id']}#{int(r['number'])}" for r in known], len(
        known
    ) < len(refs)


def build_row(
    node: dict[str, Any],
    host: str,
    repo_id: str,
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
    refs = node.get("closingIssuesReferences") or {}
    closing, unresolved = closing_refs(node)
    props = {}
    if unresolved:
        props["closing_refs_unresolved"] = "1"
    if int(reviews.get("totalCount") or 0) > REVIEWS_FETCHED:
        props["reviews_truncated"] = "1"
    if int(refs.get("totalCount") or 0) > CLOSING_FETCHED:
        props["closing_refs_truncated"] = "1"
    return {
        "host": host,
        "repo_id": repo_id,
        "repo": repo,
        "number": int(node["number"]),
        "author_kind": rules.author_kind(author.get("__typename") or "", login),
        "author_key": author_key(salt, host, login),
        "state": state,
        "is_draft": int(bool(node.get("isDraft"))),
        "base_ref_kind": rules.base_ref_kind(node.get("baseRefName") or ""),
        "head_ref_kind": rules.head_ref_kind(
            node.get("baseRefName") or "", node.get("headRefName") or ""
        ),
        "created_at": _ts(node["createdAt"]),
        "merged_at": merged,
        "closed_at": None if state == "open" else closed,
        "first_review_at": first_review(node, rules),
        "additions": node.get("additions"),
        "deletions": node.get("deletions"),
        "is_revert": int(
            rules.is_revert(node.get("title") or "", node.get("headRefName") or "")
        ),
        "is_cross_repo": int(bool(node.get("isCrossRepository"))),
        "review_count": int(reviews.get("totalCount") or 0),
        "human_review_count": len(human_reviews(node, rules)),
        "closing_issue_refs": closing,
        "updated_at": _ts(node["updatedAt"]),
        "fetched_at": fetched,
        "rules_version": rules.version,
        "props": props,
    }


def probe(client: Client, repo: str) -> tuple[str, str]:
    """(node id, current name) of the repo, or GraphQLError(not_found) when the token cannot read it."""
    owner, _, name = repo.partition("/")
    data = client.query(PROBE_QUERY, {"owner": owner, "name": name})
    found = data.get("repository")
    if not found:
        raise GraphQLError("not_found", 200)
    if not found.get("id"):
        raise GraphQLError("server", 200, "repository without an id")
    return found["id"], found.get("nameWithOwner") or repo


def search(
    client: Client,
    repo: str,
    lo: datetime,
    hi: datetime,
    capped: list | None = None,
) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    """(issueCount, PR nodes) of every PR updated in [lo, hi], splitting a window GitHub would cap.

    Halves are disjoint ([lo, mid] and [mid + 1 s, hi]). One second still over the cap cannot be listed:
    it is appended to `capped` as (second, count) and skipped, or raises Truncated when `capped` is None.
    """
    lo, hi = lo.replace(microsecond=0), hi.replace(microsecond=0)
    q = f"repo:{repo} is:pr updated:{_stamp(lo)}..{_stamp(hi)} sort:updated-asc"
    first = client.query(SEARCH_QUERY, {"q": q, "after": None})["search"]
    count = first["issueCount"]
    if count > SEARCH_CAP:
        span = int((hi - lo).total_seconds())
        if span < 1:
            if capped is None:
                raise Truncated(count)
            capped.append((lo, count))
            return
        mid = lo + timedelta(seconds=span // 2)
        yield from search(client, repo, lo, mid, capped)
        yield from search(client, repo, mid + timedelta(seconds=1), hi, capped)
        return
    for attempt in range(WINDOW_RETRIES):
        nodes, page = [], first
        while True:
            nodes += [n for n in page["nodes"] if n]
            info = page["pageInfo"]
            if not info["hasNextPage"]:
                break
            page = client.query(SEARCH_QUERY, {"q": q, "after": info["endCursor"]})[
                "search"
            ]
        if len(nodes) == count:
            break
        # a PR updated while paging leaves the window and shifts later pages: count again, and read the
        # window afresh whenever the count moved
        again = client.query(SEARCH_QUERY, {"q": q, "after": None})
        if again["search"]["issueCount"] == count:
            break  # stable, yet short: a real shortfall, left for the caller's count check
        if attempt == WINDOW_RETRIES - 1:
            raise GraphQLError("server", 200, "window kept changing while paged")
        first = again["search"]
        count = first["issueCount"]
    yield count, nodes


@dataclass
class Plan:
    """What one repo's run reads: the search windows, their overall span and the seconds left out of them."""

    windows: list
    span: tuple
    stored: int | None = None
    skipped: int = 0
    cut: tuple = ()


@dataclass
class Outcome:
    host: str
    repo: str
    mode: str
    repo_id: str = ""
    entity: str = "pr"
    state: str = "ok"
    rows: list = field(default_factory=list)
    http_status: int = 0
    issue_count: int | None = None
    error_class: str = ""
    window_from: datetime | None = None
    window_to: datetime | None = None
    props: dict = field(default_factory=dict)
    stopped: bool = False

    def status_row(self, fetched: datetime) -> dict[str, Any]:
        readable = self.state not in ("unreadable", "skipped_rate_stop")
        if readable and not self.repo_id:
            raise ValueError(f"{self.host}/{self.repo}: a readable repo has a repo_id")
        counted = self.state in ("ok", "error", "truncated")
        return {
            "host": self.host,
            "repo_id": self.repo_id,
            "repo": self.repo,
            "entity": self.entity,
            "fetched_at": fetched,
            "mode": self.mode,
            "state": self.state,
            "readable": int(readable),
            "http_status": self.http_status,
            "issue_count": self.issue_count if counted else None,
            "rows_written": len(self.rows) if readable else 0,
            "window_from": self.window_from,
            "window_to": self.window_to,
            "error_class": self.error_class,
            "needs_reconcile": int(self.state in ("partial", "error", "truncated")),
            "props": {k: str(v) for k, v in self.props.items()},
        }


def collect(
    client: Client,
    cfg: Config,
    host: str,
    configured: str,
    mode: str,
    plan: Callable[[str], Plan],
    salt: str,
    fetched: datetime,
) -> Outcome:
    """Probe, then read every window of the repo that plan(repo_id) returns."""
    out = Outcome(host, configured, mode)
    try:
        repo_id, current = probe(client, configured)
    except GraphQLError as err:
        out.state, out.error_class, out.http_status = (
            "unreadable",
            err.error_class,
            err.status,
        )
        return out
    except RateStop:
        out.state, out.error_class, out.stopped = (
            "skipped_rate_stop",
            "rate_limit",
            True,
        )
        return out
    except Exception as err:  # noqa: BLE001 -- one repo's surprise must not end the run
        _internal(out, err, "unreadable")
        return out
    out.repo, out.repo_id = current, repo_id
    try:
        pl = plan(repo_id)
    except Exception as err:  # noqa: BLE001 -- e.g. the watermark query failed
        _internal(out, err, "partial")
        return out
    out.window_from, out.window_to = pl.span
    if pl.skipped:
        out.props["skipped_truncated"] = pl.skipped
    if pl.cut:
        out.props["cut_seconds"] = ",".join(_stamp(sec) for sec in pl.cut)
    seen: dict[int, dict[str, Any]] = {}
    total = read = 0
    skipped: list = []
    number = None
    try:
        for lo, hi in pl.windows:
            for count, nodes in search(client, current, lo, hi, skipped):
                total += count
                read += len(nodes)
                for node in nodes:
                    number = node.get("number")
                    row = build_row(
                        node, host, repo_id, current, cfg.rules, salt, fetched
                    )
                    number = None
                    prev = seen.get(row["number"])
                    if prev is None or row["updated_at"] >= prev["updated_at"]:
                        seen[row["number"]] = row
        number = None
    except RateStop:
        out.state, out.error_class, out.stopped = "partial", "rate_limit", True
    except GraphQLError as err:
        out.state, out.error_class, out.http_status = (
            "partial",
            err.error_class,
            err.status,
        )
    except Exception as err:  # noqa: BLE001 -- keep what was read, flag the window
        _internal(out, err, "partial", number)
    out.rows = sorted(seen.values(), key=lambda r: (r["updated_at"], r["number"]))
    if skipped:
        out.props["truncated_seconds"] = ",".join(
            f"{_stamp(when)}:{n}" for when, n in skipped
        )
    if out.state != "ok":
        return out
    try:
        out.issue_count = total
        if read > len(seen):
            out.props["dup_prs"] = read - len(seen)
        if pl.stored is not None:
            out.props["stored_drift"] = len(seen) - pl.stored
        if read != total:
            out.state, out.error_class = "error", "count_mismatch"
        elif skipped:
            out.state, out.error_class = "truncated", "truncated"
            out.issue_count = total + sum(n for _, n in skipped)
    except Exception as err:  # noqa: BLE001 -- the window is read but not accounted for
        out.issue_count = None
        _internal(out, err, "partial")
    return out


def _internal(out: "Outcome", err: Exception, state: str, number=None) -> None:
    """Record an unexpected exception: repr and traceback to stderr, a short note in the status row.

    The same record failing every run keeps the poll window open at it; the note names the exception and
    the PR number when known, never any PR text beyond the exception's own first 200 characters."""
    import traceback

    out.state, out.error_class = state, "client"
    out.props["internal_error"] = type(err).__name__
    out.props["internal_error_message"] = str(err)[:200]
    if number is not None:
        out.props["internal_error_pr"] = number
    print(
        f"[error] {out.host}/{out.repo}: {err!r}"
        + (f" (PR #{number})" if number is not None else ""),
        file=sys.stderr,
    )
    traceback.print_exception(err, file=sys.stderr)


def month_windows(start: datetime, end: datetime) -> list:
    """Inclusive [lo, hi] second windows, one per calendar month from start to end."""
    out, lo = [], start
    while lo < end:
        nxt = (lo.replace(day=1) + timedelta(days=32)).replace(day=1)
        out.append((lo, min(nxt - timedelta(seconds=1), end)))
        lo = nxt
    return out


def _aware(value) -> datetime | None:
    if not value or value.year <= 1970:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def watermark(client, db: str, host: str, repo_id: str) -> datetime | None:
    """Where the next poll's window ends its coverage: the newest window_to of a poll that ended ok or truncated.

    Failed (partial, error) and skipped runs never advance it, so whatever they missed is read again; a reconcile
    or backfill never advances it either, because it may cover only part of the time since the last poll.
    window_to is the run's own clock, so the maximum is used instead of the latest row: a step back in time or
    two runs in one second cannot make a later clean run fail to count. It is capped by the server's insert time,
    so a collector clock set ahead cannot push the mark into the future and skip a later gap."""
    row = client.query(
        f"SELECT max(least(window_to, audit_timestamp)) FROM {GhFetchStatus.qualified(db)} "
        "WHERE host = {h:String} AND repo_id = {r:String} AND entity = 'pr' "
        "AND mode = 'poll' AND state IN ('ok', 'truncated')",
        parameters={"h": host, "r": repo_id},
    ).result_rows[0][0]
    return _aware(row)


def remembered_seconds(
    client, db: str, host: str, repo_id: str, lo: datetime
) -> list[datetime]:
    """Seconds an earlier run recorded as holding more PRs than search can list, from `lo` on."""
    rows = client.query(
        f"SELECT props['truncated_seconds'] FROM {GhFetchStatus.qualified(db)} "
        "WHERE host = {h:String} AND repo_id = {r:String} AND entity = 'pr' AND state = 'truncated' "
        "AND window_to >= fromUnixTimestamp64Milli({lo:Int64}, 'UTC')",
        parameters={"h": host, "r": repo_id, "lo": int(lo.timestamp() * 1000)},
    ).result_rows
    found = set()
    for (text,) in rows:
        for item in (text or "").split(","):
            if item:
                when = _ts(item.rpartition(":")[0])
                if when and when >= lo.replace(microsecond=0):
                    found.add(when)
    return sorted(found)


def open_truncated_seconds(
    client, db: str, host: str, repo_id: str, lo: datetime
) -> list[datetime]:
    """Seconds still open in v_gh_pr_open_truncations from `lo` (floored to the second) on."""
    lo = lo.replace(microsecond=0)
    view = f"{db}.v_gh_pr_open_truncations" if db else "v_gh_pr_open_truncations"
    rows = client.query(
        f"SELECT toDateTime64(sec, 3, 'UTC') FROM {view} "
        "WHERE host = {h:String} AND repo_id = {r:String} "
        "AND sec >= fromUnixTimestamp64Milli({lo:Int64}, 'UTC') ORDER BY sec",
        parameters={"h": host, "r": repo_id, "lo": int(lo.timestamp() * 1000)},
    ).result_rows
    return [_aware(sec) for (sec,) in rows]


def without_seconds(windows: list, seconds: list) -> list:
    """The windows with each listed second cut out (inclusive one-second bounds)."""
    one = timedelta(seconds=1)
    for sec in seconds:
        cut = []
        for lo, hi in windows:
            if not lo <= sec <= hi:
                cut.append((lo, hi))
                continue
            if lo <= sec - one:
                cut.append((lo, sec - one))
            if sec + one <= hi:
                cut.append((sec + one, hi))
        windows = cut
    return windows


def stored_in_window(
    client, db: str, host: str, repo_id: str, lo: datetime, cut: tuple = ()
) -> int:
    """Stored PRs updated since `lo`, leaving out those in the `cut` seconds (never read, so no drift)."""
    skip = "".join(
        f" AND toUnixTimestamp(updated_at, 'UTC') != {int(sec.timestamp())}"
        for sec in cut
    )
    return int(
        client.query(
            f"SELECT uniqExact(number) FROM {GhPullRequests.qualified(db)} "
            "WHERE host = {h:String} AND repo_id = {r:String} "
            "AND updated_at >= fromUnixTimestamp64Milli({lo:Int64}, 'UTC')" + skip,
            parameters={"h": host, "r": repo_id, "lo": int(lo.timestamp() * 1000)},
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
    if mode == "backfill" and (since is None or since >= now):
        raise ConfigError("backfill: --from must be before now")
    todo = [
        (host, repo)
        for host, repo in cfg.repos
        if not only or f"{host}/{repo}" in only or repo in only
    ]
    unmatched = sorted(
        o for o in (only or ()) if not any(o in (f"{h}/{r}", r) for h, r in cfg.repos)
    )
    if unmatched:
        print(
            f"[error] --repo matches no configured repo: {unmatched}", file=sys.stderr
        )
        return EXIT_USAGE
    status, budget, stopped = 0, False, set()
    for host, repo in todo:
        if host in stopped:
            skipped = Outcome(
                host, repo, mode, state="skipped_rate_stop", error_class="rate_limit"
            )
            write(store, db, skipped, now, dry_run, out)
            print(
                f"[skip] {host}/{skipped.repo}: stopped by the rate limit",
                file=sys.stderr,
            )
            continue

        def plan(repo_id: str, host=host) -> Plan:
            if mode == "backfill":
                return Plan(month_windows(since, now), (since, now))
            if mode == "reconcile":
                lo = now - timedelta(days=days)
                known = (
                    open_truncated_seconds(store, db, host, repo_id, lo)
                    if store is not None
                    else []
                )
                stored = (
                    stored_in_window(store, db, host, repo_id, lo, tuple(known))
                    if store is not None
                    else None
                )
                return Plan(
                    without_seconds([(lo, now)], known),
                    (lo, now),
                    stored,
                    len(known),
                    tuple(known),
                )
            mark = watermark(store, db, host, repo_id) if store is not None else None
            if mark is None:  # the cap applies to the first run only
                lo = now - timedelta(days=max_catchup_days)
            else:
                lo = min(
                    mark - timedelta(days=overlap_days),
                    now - timedelta(days=overlap_days),
                )
            windows = (
                month_windows(lo, now) if now - lo > timedelta(days=31) else [(lo, now)]
            )
            known = (
                remembered_seconds(store, db, host, repo_id, lo)
                if store is not None
                else []
            )
            return Plan(without_seconds(windows, known), (lo, now), None, len(known))

        res = collect(clients[host], cfg, host, repo, mode, plan, salt, now)
        if not write(store, db, res, now, dry_run, out):
            status = EXIT_UNREADABLE
        label = f"{host}/{res.repo}"
        if res.repo.lower() != repo.lower():
            print(f"[rename] {host}/{repo} -> {res.repo}", file=sys.stderr)
        if res.state == "ok":
            drift = res.props.get("stored_drift")
            tail = "" if drift is None else f", drift vs stored {drift:+d}"
            if res.props.get("cut_seconds"):
                tail += (
                    f", cut {res.props['skipped_truncated']} open truncated seconds"
                    " (unread, see v_gh_pr_open_truncations)"
                )
            print(
                f"[ok] {label}: {len(res.rows)} PRs of {res.issue_count}{tail}",
                file=sys.stderr,
            )
        else:
            status = EXIT_UNREADABLE
            print(f"[error] {label}: {res.state} {res.error_class}", file=sys.stderr)
        if res.stopped:
            stopped.add(host)
            budget = True
    return EXIT_BUDGET if budget else status


def write(store, db, res: Outcome, now: datetime, dry_run: bool, out) -> bool:
    """Rows oldest first, then the status row, so it never promises rows that did not land.

    A failed insert (BatchParked included) is recorded as a partial status whose window is the run's own, so
    the next poll re-reads it. Returns False when rows or the status row did not land; a rate stop keeps
    its exit-4 precedence either way.
    """
    status, ok = res.status_row(now), True
    if dry_run or store is None:
        for row in res.rows:
            shown = {k: v for k, v in row.items() if k != "author_key"}
            print(
                json.dumps({"table": "gh_pull_requests", **shown}, default=str),
                file=out,
            )
        print(json.dumps({"table": "gh_fetch_status", **status}, default=str), file=out)
        return True
    written = 0
    try:
        for i in range(0, len(res.rows), INSERT_ROWS):
            GhPullRequests.insert(store, res.rows[i : i + INSERT_ROWS], db=db)
            written = min(i + INSERT_ROWS, len(res.rows))
    except Exception as err:  # noqa: BLE001 -- any write failure leaves the window open
        res.rows, res.state = res.rows[:written], "partial"
        if not res.stopped:
            res.error_class = "write_failed"
        res.issue_count = None
        res.props["write_error"] = type(err).__name__
        ok = False
        status = res.status_row(now)
    try:
        GhFetchStatus.insert(store, [status], db=db)
    except Exception as err:  # noqa: BLE001 -- the run goes on to the next repo
        print(
            f"[error] {res.host}/{res.repo}: status not written ({type(err).__name__})",
            file=sys.stderr,
        )
        return False
    return ok


def _month(value: str) -> datetime:
    when = datetime.fromisoformat(value if len(value) > 7 else value + "-01")
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # exit 2 would read as "a repo unreadable" to a scheduler
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _common(parser, top: bool) -> None:
    """Flags shared by every command, accepted before or after it (the later spelling wins; --repo accumulates)."""
    d = (lambda v: v) if top else (lambda v: argparse.SUPPRESS)
    parser.add_argument("--config", default=d(None))
    parser.add_argument("--database", default=d(""), help="default: $CLICKHOUSE_DB_V2")
    parser.add_argument(
        "--repo",
        action="append",
        dest="repo" if top else "repo_after",
        default=d(None),
        help="host/owner/name or owner/name; repeatable, before and after the command",
    )
    parser.add_argument(
        "--clock-tolerance",
        type=_tolerance,
        default=d(CLOCK_TOLERANCE),
        help="refuse to run when this host's clock is off ClickHouse's by more than this many seconds",
    )
    parser.add_argument("--dry-run", action="store_true", default=d(False))
    parser.add_argument(
        "--min-interval", type=float, default=d(1.0), help="seconds between requests"
    )
    parser.add_argument(
        "--reserve", type=int, default=d(100), help="stop at this many requests left"
    )
    parser.add_argument("--wait-for-reset", action="store_true", default=d(False))
    parser.add_argument(
        "--max-wait",
        type=float,
        default=d(900.0),
        help="stop (exit 4) rather than wait longer than this many seconds for a rate limit",
    )


def _wall() -> datetime:
    return datetime.now(timezone.utc)


def _tolerance(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be a finite number of seconds >= 0")
    return value


def clock_skew(store) -> float:
    """Seconds this host's clock is ahead of the ClickHouse server's."""
    server_ms = store.query("SELECT toUnixTimestamp64Milli(now64(3))").result_rows[0][0]
    return _wall().timestamp() - int(server_ms) / 1000.0


def main(argv=None) -> int:
    parser = _Parser(description=__doc__.splitlines()[0])
    _common(parser, True)
    sub = parser.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    p = sub.add_parser("poll")
    _common(p, False)
    p.add_argument("--overlap-days", type=float, default=1.0)
    p.add_argument("--max-catchup-days", type=float, default=35.0)
    r = sub.add_parser("reconcile")
    _common(r, False)
    r.add_argument("--days", type=float, default=35.0)
    b = sub.add_parser("backfill")
    _common(b, False)
    b.add_argument(
        "--from", dest="since", type=_month, required=True, help="YYYY-MM or a date"
    )
    args = parser.parse_args(argv)
    if not args.config:
        parser.error("--config is required")

    try:
        cfg = Config.load(args.config)
    except Exception as err:  # noqa: BLE001 -- a missing, unparsable or invalid config file
        print(f"[error] config {args.config}: {err}", file=sys.stderr)
        return EXIT_USAGE
    clients: dict[str, Client] = {}
    for name in sorted({h for h, _ in cfg.repos}):
        host = cfg.hosts[name]
        token = os.environ.get(host.token_env, "").strip()
        if not token:
            print(
                f"[error] ${host.token_env} is unset (token for {name})",
                file=sys.stderr,
            )
            return EXIT_USAGE
        clients[name] = GraphQL(
            host.api,
            token,
            args.min_interval,
            args.reserve,
            args.wait_for_reset,
            args.max_wait,
        )
    salt = os.environ.get(cfg.salt_env, "") if cfg.salt_env else ""
    if not salt and not args.dry_run:
        print(
            f"[error] author salt ${cfg.salt_env or 'author_salt_env'} is unset",
            file=sys.stderr,
        )
        return EXIT_USAGE
    store, db = (None, None)
    if not args.dry_run:
        from .gha_runs import connect

        try:
            store, db = connect(args.database)
        except SystemExit as stop:  # no database named
            print(stop.code, file=sys.stderr)
            return EXIT_USAGE
        except Exception as err:  # noqa: BLE001 -- ClickHouse is down or refuses us
            print(f"[error] ClickHouse: {err!r}", file=sys.stderr)
            return EXIT_STORE
        try:
            skew = clock_skew(store)
        except Exception as err:  # noqa: BLE001
            print(f"[error] ClickHouse clock: {err!r}", file=sys.stderr)
            return EXIT_STORE
        if abs(skew) > args.clock_tolerance:
            print(
                f"[error] this host's clock is {skew:+.0f}s from ClickHouse's "
                f"(tolerance {args.clock_tolerance:.0f}s); fix the clock or pass --clock-tolerance",
                file=sys.stderr,
            )
            return EXIT_USAGE
    now = _wall().replace(microsecond=0)
    if args.cmd == "backfill" and args.since >= now:
        print(
            f"[error] --from {args.since:%Y-%m-%d} is not before now", file=sys.stderr
        )
        return EXIT_USAGE
    return run(
        cfg,
        clients,
        store,
        db,
        {"poll": "poll", "reconcile": "reconcile", "backfill": "backfill"}[args.cmd],
        now,
        salt or "dry-run",
        days=getattr(args, "days", 35.0),
        since=getattr(args, "since", None),
        overlap_days=getattr(args, "overlap_days", 1.0),
        max_catchup_days=getattr(args, "max_catchup_days", 35.0),
        only=set(args.repo or ()) | set(getattr(args, "repo_after", None) or ()),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
