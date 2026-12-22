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

"""Synthetic GitHub GraphQL stand-in and config helpers shared by the gh_prs tests."""

from datetime import datetime, timedelta, timezone

import regex as re
from spyre_clickhouse_ingest import gh_prs
from spyre_clickhouse_ingest.gh_prs import Config, GraphQLError, Host, Rules

UTC = timezone.utc
NOW = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)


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
        "reviews": {"totalCount": 2, "nodes": [{"state": "APPROVED", "submittedAt": "2026-02-03T00:00:00Z", "author": {"__typename": "User", "login": "reviewer"}}]},
    }  # fmt: skip
    return {**node, **over}


def _ts(day, hour=0):
    return f"2026-02-{day:02d}T{hour:02d}:00:00Z"


class FakeGitHub:
    """GraphQL stand-in: per-repo PR nodes, a readable set, paging, and a record of the searches made."""

    def __init__(self, prs, readable=None, page=2, lie=0, renamed=None):
        self.prs, self.page, self.lie = prs, page, lie
        self.renamed = renamed or {}
        self.readable = set(prs) if readable is None else set(readable)
        self.searches = []

    def query(self, text, variables):
        if text == gh_prs.PROBE_QUERY:
            repo = f"{variables['owner']}/{variables['name']}"
            if repo not in self.readable:
                raise GraphQLError("not_found", 200)
            old = {new: o for o, new in self.renamed.items()}.get(repo, repo)
            return {
                "repository": {
                    "id": f"R_{old}",
                    "nameWithOwner": self.renamed.get(repo, repo),
                }
            }
        m = re.match(
            r"repo:(\S+) is:pr updated:(\S+)\.\.(\S+) sort:updated-asc$", variables["q"]
        )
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
