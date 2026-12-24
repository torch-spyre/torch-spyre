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
    """GraphQL stand-in: per-repo PR nodes served as a pullRequests connection (updatedAt descending, offset cursors)."""

    def __init__(self, prs, readable=None, page=2, renamed=None):
        self.prs, self.page = prs, page
        self.renamed = renamed or {}
        self.readable = set(prs) if readable is None else set(readable)
        self.pages = []  # (repo, after) of every page request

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
        assert text == gh_prs.PULLS_QUERY
        repo = f"{variables['owner']}/{variables['name']}"
        self.pages.append((repo, variables["after"]))
        return self.connection(repo, variables["after"])

    def connection(self, repo, after):
        if repo not in self.readable:
            return {"repository": None}
        nodes = sorted(
            self.prs.get(repo, []),
            key=lambda n: (n["updatedAt"], n["number"]),
            reverse=True,
        )
        start = int(after or 0)
        return {
            "repository": {
                "pullRequests": {
                    "pageInfo": {
                        "hasNextPage": start + self.page < len(nodes),
                        "endCursor": str(start + self.page),
                    },
                    "nodes": nodes[start : start + self.page],
                }
            }
        }


def _cfg(repos=(("h1", "org/a"),), salt_env="SALT"):
    return Config(
        _rules(),
        {"h1": Host("h1", "https://example.invalid/graphql", "TOK")},
        list(repos),
        salt_env,
    )
