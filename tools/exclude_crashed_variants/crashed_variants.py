#!/usr/bin/env python3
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

"""Turn CI worker crashes into op/dtype excludes in torch-spyre's test configs.

A test variant that crashes the pytest-xdist worker with a native signal
(SIGSEGV, SIGABRT, ...) can't be absorbed by `xfail`: xdist reports it as
FAILED ("worker 'gwN' crashed while running ..."). The fix is to exclude just
that variant and keep the test's mode, e.g. torch-spyre PR #7416:

    - names:
        - TestCommon::test_python_ref_executor
      mode: xfail
      edits:
        ops:
          exclude:
            - name: _refs_view_as_complex_executor_aten  # skip: float16 SIGABRT ...

This script does that from Jenkins output:

  1. read crashes from console logs (files or Jenkins build URLs) or a list of
     test ids;
  2. map each crashed test to its upstream_beta config entry, and its op and
     dtype the same way torch-spyre's test framework does
     (oot_test_utilities._extract_op_name_from_method,
     oot_test_matching.extract_dtype_from_name);
  3. edit the configs in a git worktree of the latest torch-spyre main: exclude
     the crashing op (or dtype, when the variant has no op) and keep the mode.
     A crash seen only on some platforms (from the source labels: power=...,
     s390x=...) is excluded only there: the test gets a sibling entry tagged
     `platform__<arch>`, which the framework prefers on that arch, and its
     untagged entry stays for the others. A crash on every platform (or from an
     unlabelled source) edits the test's entry, splitting the test into its own
     group when it shares one. Every edited config is re-parsed and the repo's
     pre-commit hooks run;
  4. print the diff (default), or with --open-pr commit it signed (-s -S) and
     push it to your fork's crash-exclude branch: as a new commit on the open
     crash-exclude PR if there is one (its excludes count as already done), else
     as a new draft PR. Safe to run after every CI build: crashes that are
     already excluded, on the base branch or in the open PR, change nothing.

Tests that crash without an op or dtype variant (nothing to exclude), tests
listed by regex, listed more than once, or not run by any config are reported
for a human instead of edited.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import regex as re

# The modules next to this script, as torch-spyre's other tools import theirs.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from crash_logs import labelled, arch_of, fetch_jenkins, parse_list, parse_log  # noqa: E402
from crash_naming import DEFAULT_DEVICE  # noqa: E402
from crash_configs import CONFIG_GLOB  # noqa: E402
from crash_plan import plan  # noqa: E402
from crash_edits import apply_action, verify  # noqa: E402
from crash_pr import (
    CRASH_BRANCH,
    find_open_pr,
    fork_owner,
    git,
    pr_body,
    pr_update,
    signing_ready,
)  # noqa: E402


# tools/exclude_crashed_variants/crashed_variants.py -> the torch-spyre checkout
REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--log",
        action="append",
        default=[],
        help="Jenkins console log file (repeatable). LABEL=path names its "
        "platform, e.g. power=power.log, s390x=z.log",
    )
    ap.add_argument(
        "--jenkins-url",
        action="append",
        default=[],
        help="Jenkins build URL (repeatable; LABEL=url names its platform). "
        "Auth: JENKINS_USER + JENKINS_TOKEN",
    )
    ap.add_argument(
        "--list",
        action="append",
        default=[],
        help='file with test ids that crash, one per line ("-" = stdin; '
        "LABEL=file names its platform)",
    )
    ap.add_argument(
        "--failures",
        action="store_true",
        help="also handle mandatory_success tests that fail (FAILED) or error "
        "(pytest ERROR) without crashing: exclude the failing variant, or "
        "xfail a test with no variant",
    )
    ap.add_argument(
        "--all-platforms",
        action="store_true",
        help="exclude on every platform, even when the crashes were seen on "
        "only some (default: only where seen)",
    )
    ap.add_argument(
        "--torch-spyre",
        default=str(REPO_ROOT),
        help="torch-spyre checkout to work from (default: the one this script is in); "
        "the edits are made in a worktree of the latest --base, not in it",
    )
    ap.add_argument(
        "--pytorch-root",
        help="local pytorch checkout, to name tests the configs do not list",
    )
    ap.add_argument(
        "--repo",
        default="torch-spyre/torch-spyre",
        help="GitHub repo to base on and open the PR against (default: torch-spyre/torch-spyre)",
    )
    ap.add_argument("--base", default="main", help="base branch (default: main)")
    ap.add_argument(
        "--issue", help="torch-spyre issue number for the comments and PR body"
    )
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument(
        "--configs",
        default=CONFIG_GLOB,
        help=f"configs to edit, a glob under the torch-spyre checkout "
        f'(default: {CONFIG_GLOB}; e.g. "tests/configs/**/*.yaml" for all)',
    )
    ap.add_argument(
        "--open-pr",
        action="store_true",
        help="commit (-s -S) and push to --fork-remote: a new commit on the open "
        "crash-exclude PR if there is one, else a new draft PR",
    )
    ap.add_argument(
        "--fork-remote", default="fork", help="remote of your fork (default: fork)"
    )
    ap.add_argument(
        "--branch",
        default=CRASH_BRANCH,
        help=f"branch of the crash-exclude PR on the fork (default: {CRASH_BRANCH})",
    )
    ap.add_argument("--keep-worktree", action="store_true")
    ap.add_argument(
        "--json",
        help="write the plan as JSON here; an edit's `platforms` lists the "
        "platforms it applies to, and is empty when it applies to every platform",
    )
    args = ap.parse_args()

    ts = Path(args.torch_spyre)
    if not (ts / ".git").exists():  # .git is a file in a worktree
        sys.exit(f"torch-spyre checkout not found: {ts} (pass --torch-spyre)")
    repo = args.repo

    crashes, sources, markers = {}, set(), False
    marker = re.compile(r"crashed while running|node down|Fatal Python error")
    for arg in args.log:
        label, path = labelled(arg)
        text = Path(path).read_text(errors="replace")
        markers |= bool(marker.search(text))
        parse_log(text, label, crashes, args.failures)
        sources.add(label)
    for arg in args.jenkins_url:
        label, url = labelled(arg)
        text = fetch_jenkins(url)
        markers |= bool(marker.search(text))
        parse_log(text, label, crashes, args.failures)
        sources.add(label)
    for arg in args.list:
        label, path = labelled(arg)
        text = sys.stdin.read() if path == "-" else Path(path).read_text()
        label = "list" if arg == "-" else label
        parse_list(text, label, crashes)
        sources.add(label)
    if not crashes:
        if markers:  # the log shows crashes we could not read: look at it
            sys.exit(
                "the input mentions worker crashes, but no crashed test could be read from it"
            )
        print(
            "nothing to do: no crashed"
            + (" or failed" if args.failures else "")
            + " tests in the input"
        )
        return
    kinds = Counter(c.kind for c in crashes.values())
    print(
        f"{kinds.get('crash', 0)} crashed test(s)"
        + (
            f", {kinds.get('failed', 0)} failed, {kinds.get('error', 0)} errored, "
            f"{kinds.get('xpass', 0)} strict-xfail passed"
            if args.failures
            else ""
        )
        + f" from {', '.join(sorted(sources))}"
    )
    unknown = sorted(s for s in sources if arch_of(s) is None)
    if unknown and not args.all_platforms:
        print(
            f"  no platform in source label(s) {', '.join(unknown)}: their crashes are "
            "excluded on every platform (label them, e.g. power=FILE, to scope)"
        )

    # Build on the open crash-exclude PR when there is one: what it already
    # excludes counts as done, so only new crashes are added (as a new commit
    # on it). Otherwise build on the latest base branch.
    owner = fork_owner(ts, args.fork_remote)
    open_pr = find_open_pr(repo, args.branch, owner, args.base) if owner else None
    if not owner:
        print(
            f"  no GitHub fork remote {args.fork_remote!r}: not checking for an open "
            "crash-exclude PR"
        )
    # the fork branch as it is now, so a new PR never overwrites a concurrent push
    lease = ""
    if owner:
        out = git(
            ts, "ls-remote", args.fork_remote, f"refs/heads/{args.branch}", check=False
        )
        lease = out.split()[0] if out else ""
    if open_pr:
        git(ts, "fetch", "--quiet", args.fork_remote, args.branch)
        where = f"open PR #{open_pr['number']} ({owner}:{args.branch})"
    else:
        git(ts, "fetch", "--quiet", f"https://github.com/{repo}.git", args.base)
        where = f"{repo}@{args.base}"
    base_sha = git(ts, "rev-parse", "FETCH_HEAD")
    wt = Path(tempfile.mkdtemp(prefix="crash-excludes-"))
    git(ts, "worktree", "add", "--quiet", "--detach", str(wt), base_sha)
    try:
        actions, manual, done = plan(
            crashes,
            wt,
            args.pytorch_root,
            args.device,
            args.issue,
            args.all_platforms,
            args.configs,
        )
        print(f"base: {where} ({base_sha[:12]})\n")
        for a in actions:
            how = {
                "sibling": "  [new platform entry]",
                "new": "  [new entry: test was unlisted]",
            }
            mode = f"{a.mode} -> {a.new_mode}" if a.new_mode else f"{a.mode}, kept"
            print(
                f"  EDIT   {a.config}: {a.name} ({mode}) {a.describe()}"
                + how.get(a.how, "")
            )

        def show(tag, rows, limit):
            for c, why in rows[:limit]:
                print(f"  {tag:6s} {c.node}: {why}")
            if len(rows) > limit:
                print(f"  {tag:6s} ... and {len(rows) - limit} more (all in --json)")

        show("MANUAL", manual, 25)
        show("DONE", done, 10)
        if args.json:
            Path(args.json).write_text(
                json.dumps(
                    {
                        "base": base_sha,
                        "repo": repo,
                        "edits": [
                            {
                                "config": str(a.config),
                                "test": a.name,
                                "exclude": a.items,
                                "mode": a.new_mode or a.mode,
                                "whole_test": a.new_mode,
                                "how": a.how,
                                # [] = every platform (see --help)
                                "platforms": [
                                    t[len("platform__") :] for t in a.platforms
                                ],
                                "crashes": [c.node for c in a.crashes],
                            }
                            for a in actions
                        ],
                        "manual": [
                            {"test": c.node, "reason": why} for c, why in manual
                        ],
                        "done": [{"test": c.node, "reason": why} for c, why in done],
                    },
                    indent=2,
                )
            )
        if not actions:
            print(
                "\nnothing to edit"
                + (
                    f": every crash is already excluded on {args.base} "
                    f"or in {open_pr['url']}"
                    if open_pr
                    else ""
                )
            )
            return
        by_file = {}
        for a in actions:
            by_file.setdefault(a.config, []).append(a)
        for rel, acts in by_file.items():
            p = wt / rel
            before = p.read_text()
            after = before
            for a in acts:
                after = apply_action(after, a)
            problems = verify(before, after, acts)
            if problems:
                sys.exit(
                    f"{rel}: the edit did not come out as intended:\n  "
                    + "\n  ".join(problems)
                )
            p.write_text(after)
        files = [str(r) for r in by_file]
        if (wt / ".pre-commit-config.yaml").exists() and shutil.which("pre-commit"):
            r = subprocess.run(
                ["pre-commit", "run", "--files", *files],
                cwd=wt,
                text=True,
                capture_output=True,
            )
            if r.returncode != 0:
                # hooks that reformat fail once; a second pass must be clean
                r = subprocess.run(
                    ["pre-commit", "run", "--files", *files],
                    cwd=wt,
                    text=True,
                    capture_output=True,
                )
            if r.returncode != 0:
                sys.exit(
                    "pre-commit hooks fail on the edited configs:\n" + r.stdout[-3000:]
                )
            for rel, acts in by_file.items():
                problems = verify(
                    git(wt, "show", f"HEAD:{rel}"), (wt / rel).read_text(), acts
                )
                if problems:
                    sys.exit(
                        f"{rel}: changed by pre-commit in a way that breaks the edit:\n  "
                        + "\n  ".join(problems)
                    )
            print("\npre-commit hooks pass; edited configs re-verified")
        print("\n" + git(wt, "diff"))

        if not args.open_pr:
            print(
                "\ndry run: nothing committed or pushed (pass --open-pr to open the PR)"
            )
            return
        if not signing_ready(wt):
            sys.exit(
                "no commit signing key (git config user.signingkey): torch-spyre needs "
                "signed commits (-S). Set one up, then re-run with --open-pr."
            )
        if not owner:
            sys.exit(
                f"remote {args.fork_remote!r} is not a GitHub fork (pass --fork-remote)"
            )
        n_items = sum(len(v) for a in actions for v in a.items.values())
        more = " more" if open_pr else ""
        n_items += sum(1 for a in actions if a.new_mode)
        verb = (
            "crash or fail in CI"
            if any(c.kind != "crash" for a in actions for c in a.crashes)
            else "crash the CI worker"
        )
        title = f"fix(tests): exclude {n_items}{more} test variant(s) that {verb}"
        msg = (
            title
            + "\n\n"
            + "\n".join(
                f"- {a.config.name}: {a.name}: {a.describe()}"
                + ("" if a.new_mode else f" ({a.mode} kept)")
                for a in actions
            )
        )
        # Commit on the worktree's detached HEAD and push HEAD to the fork branch:
        # no local branch, so a branch of that name in the user's checkout (or
        # one checked out in another worktree) is never reset or in the way.
        git(wt, "add", *files)
        git(wt, "commit", "--quiet", "-s", "-S", "-m", msg)
        if git(wt, "log", "-1", "--format=%G?") not in ("G", "U"):
            sys.exit("the commit is not signed; not pushing")
        if open_pr:
            # on top of the PR's branch: a plain push, which fails rather than
            # overwrite if someone pushed to it meanwhile (the next run retries)
            git(
                wt,
                "push",
                "--quiet",
                args.fork_remote,
                f"HEAD:refs/heads/{args.branch}",
            )
            body = pr_update(
                open_pr.get("body"),
                actions,
                manual,
                sources,
                datetime.now().strftime("%Y-%m-%d %H:%M"),
            )
            r = subprocess.run(
                [
                    "gh",
                    "pr",
                    "edit",
                    str(open_pr["number"]),
                    "--repo",
                    repo,
                    "--body",
                    body,
                ],
                text=True,
                capture_output=True,
            )
            if r.returncode != 0:
                print(
                    f"warning: the commit is pushed, but the PR description was not "
                    f"updated:\n{r.stderr.strip()}"
                )
            print(f"\nadded a commit to {open_pr['url']}")
            return
        # No open PR uses the branch: start it fresh from the base. The lease
        # refuses the push if the branch changed since we looked (e.g. another
        # job just opened the PR); the next run then adds to that PR.
        git(
            wt,
            "push",
            "--quiet",
            f"--force-with-lease=refs/heads/{args.branch}:{lease}",
            args.fork_remote,
            f"HEAD:refs/heads/{args.branch}",
        )
        body = pr_body(actions, manual, sources, args.issue)
        r = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--repo",
                repo,
                "--base",
                args.base,
                "--head",
                f"{owner}:{args.branch}",
                "--draft",
                "--title",
                title,
                "--body",
                body,
            ],
            text=True,
            capture_output=True,
        )
        if r.returncode != 0:
            sys.exit(
                f"gh pr create failed (branch {args.branch} is pushed):\n{r.stderr}"
            )
        print(f"\nopened {r.stdout.strip()}")
    finally:
        if args.keep_worktree:
            print(f"\nworktree kept: {wt}")
        else:
            git(ts, "worktree", "remove", "--force", str(wt), check=False)


if __name__ == "__main__":
    main()
