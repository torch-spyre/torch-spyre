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

"""Git helpers, the open crash-exclude PR, and its description."""

import json
import subprocess
import sys

import regex as re


# ---------------------------------------------------------------------------
# 5. Worktree, diff, PR
# ---------------------------------------------------------------------------
def git(repo, *args, check=True, capture=True):
    r = subprocess.run(
        ["git", "-C", str(repo), *args], text=True, capture_output=capture
    )
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{r.stderr.strip()}")
    return r.stdout.strip() if capture else ""


def signing_ready(repo):
    return bool(git(repo, "config", "--get", "user.signingkey", check=False))


CRASH_BRANCH = "ci-crash-excludes"


BODY_LIMIT = 60000  # GitHub caps a PR body at 65536 characters


def fork_owner(ts, remote):
    """GitHub owner of the fork remote, or None."""
    url = git(ts, "remote", "get-url", remote, check=False)
    m = re.search(r"github\.com[:/]([^/]+)/", url or "")
    return m.group(1) if m else None


def find_open_pr(repo, branch, owner, base, run=subprocess.run):
    """The open PR from <owner>:<branch> into <base> on <repo>, or None."""
    r = run(
        [
            "gh",
            "pr",
            "list",
            "--repo",
            repo,
            "--state",
            "open",
            "--limit",
            "200",
            "--json",
            "number,url,body,headRefName,headRepositoryOwner,baseRefName",
        ],
        text=True,
        capture_output=True,
    )
    if r.returncode != 0:
        sys.exit(f"gh pr list failed:\n{r.stderr.strip()}")
    for pr in json.loads(r.stdout or "[]"):
        if (
            pr.get("headRefName") == branch
            and pr.get("baseRefName") == base
            and (pr.get("headRepositoryOwner") or {}).get("login") == owner
        ):
            return pr
    return None


def _change_rows(actions):
    rows = [
        "| Config | Test | Excluded | Platforms | Mode | Crash / failure |",
        "|---|---|---|---|---|---|",
    ]

    def what(c):
        if c.kind == "crash":
            return c.signal
        return f"{'error' if c.kind == 'error' else 'fails'}: {c.message[:60]}"

    for a in actions:
        crash = "; ".join(sorted({what(c) for c in a.crashes}))
        where = ", ".join(sorted({s for c in a.crashes for s in c.sources}))
        plats = (
            ", ".join(t[len("platform__") :] for t in a.platforms)
            if a.platforms
            else "all"
        )
        if a.new_mode:
            rows.append(
                f"| `{a.config.name}` | `{a.name}` | whole test (no variant) | "
                f"{plats} | {a.new_mode} (was {a.mode}) | {crash} ({where}) |"
            )
        for kind, names in a.items.items():
            for item in names:
                rows.append(
                    f"| `{a.config.name}` | `{a.name}` | {kind[:-1]} `{item}` | "
                    f"{plats} | {a.mode} (kept) | {crash} ({where}) |"
                )
    return rows


def _details(actions, manual, sources):
    lines = ["", "<details><summary>Evidence from CI</summary>", "", "```"]
    for a in actions:
        for c in a.crashes:
            lines += c.evidence[:4]
    lines += ["```", "</details>", ""]
    if manual:
        lines += ["Not changed (needs a human):", ""]
        lines += [f"- `{c.node}`: {why}" for c, why in manual]
        lines.append("")
    lines.append(f"Sources: {', '.join(sorted(sources))}.")
    return lines


def pr_body(actions, manual, sources, issue):
    """Body of a new crash-exclude PR."""
    lines = [
        "Test variants that crash the pytest-xdist worker (a native signal, which "
        "`xfail` cannot absorb) or fail in CI are excluded here, only on the platforms "
        "where it happens, keeping each test's mode. A test with no op/dtype variant to "
        "exclude is skipped (crash) or xfailed (failure, setup error) on those "
        "platforms instead. Each row gives the crash or the failure message; check "
        "failures for real regressions before merging. Later crashes and failures "
        "are added to this PR as new commits until it is merged.",
        "",
    ]
    if issue:
        lines += [f"Partially fixes #{issue}", ""]
    lines += (
        ["#### Changes", ""]
        + _change_rows(actions)
        + _details(actions, manual, sources)
    )
    lines += ["", "Generated by `tools/exclude_crashed_variants/crashed_variants.py`."]
    return "\n".join(lines)


def pr_update(old_body, actions, manual, sources, when):
    """An open PR's body with a section for the excludes this run added."""
    section = ["", "---", "", f"#### Added {when}", ""] + _change_rows(actions)
    details = _details(actions, manual, sources)
    body = (old_body or "").rstrip() + "\n" + "\n".join(section + details)
    if len(body) > BODY_LIMIT:  # keep the table, drop the evidence
        body = (old_body or "").rstrip() + "\n" + "\n".join(section)
    if len(body) > BODY_LIMIT:
        body = body[: BODY_LIMIT - 80].rstrip() + "\n\n(truncated: see the commits)"
    return body
