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

"""Run the perf suite on the sendnn stack in a pod, to compare with torch-spyre.

The only module here that knows a pod exists. Downstream already works: the
ingest writes the report as benchmark_runs rows at backend='sendnn' under
torch-spyre's own benchmark_id, and v_benchmark_backend_compare pairs the two.

    sendnn_bench.py up                    # apply the manifests, wait for Ready
    sendnn_bench.py status
    sendnn_bench.py provision --suite ~/spyre-perf-suite
    sendnn_bench.py run --ops-only --out sendnn-results
    sendnn_bench.py shrink                # back to the manifest's floor, surplus cards released
    sendnn_bench.py down                  # scale to 0, give the cards back

`--cases-file` is what makes this the *same* benchmark as the new stack's: it
takes `spyre-bench list --cases --selection <name> --json`, derives the suite
scope from it, and keeps only that selection's sections of the report. The suite
has no flag for a subset of ops, so it runs the lot and the report is filtered --
the same way the new stack's `run_kernel_case.py` keeps one case's testcases out
of one whole-suite report.

Parallel shards, one model each, so a long model list neither runs end to end in
one pod (where one model's footprint is the next one's problem) nor two at once
on one card (where each perturbs the other's numbers):

    sendnn_bench.py shards --cases-file cases.json     # one shard per model
    sendnn_bench.py scale  --cases-file cases.json     # a replica per shard
    POD=$(sendnn_bench.py claim --owner "$GITHUB_RUN_ID-granite" | cut -d= -f2)
    sendnn_bench.py run --cases-file cases.json --shard granite --pod "$POD"
    sendnn_bench.py release --pod "$POD"

`run` prints `triggered-at=`, which is the run's own start and what the
ingest's --triggered-at wants, plus `matched=`/`missing=`: a selection the old
stack cannot measure says so rather than quietly recording a short report.

It runs the suite in `--mode fms`, the only mode that reads `--stacks`; see
SUITE_MODE. `--ops-only` becomes that mode's `--no-granite`, and `--hf-only`
measures the operators too, because fms has no models-only run.

Stdlib only, plus a cluster client (`oc`, or kubectl via OC_BIN): this has to
work on a CI runner with no venv of its own.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPLOY_DIR = HERE.parent / "deploy" / "sendnn"
# Every verb used here is spelled the same in kubectl, so OC_BIN=kubectl works.
OC_BIN = os.environ.get("OC_BIN", "oc")
NAMESPACE = os.environ.get("SENDNN_BENCH_NAMESPACE", "torch-spyre-cicd")
SELECTOR = "app=sendnn-bench"
DEPLOYMENT = "deployment/sendnn-bench"
# Matches deployment.yaml: scratch on an emptyDir, the checkout on the RWX PVC.
WORK = "/tmp/bench"
SUITE_DIR = "/opt/bench/suite/spyre-perf-suite"
OUT_DIR = f"{WORK}/out"
# Asked for by name. The suite's `_sendnn` suffix applies only to its default
# path; an explicit --report is used verbatim, so we name it ourselves.
REPORT = "report_sendnn.txt"
SUITE_LOG = "suite.log"
# The ONLY mode that reads `--stacks`. The suite's default (hf_adapters) calls both
# its halves with `stacks=["torch-spyre"]` hardcoded (run_benchmark.py), so
# `--stacks sendnn` there measures the NEW stack -- which in this pod has no
# torch-spyre at all, and its environment validation says so:
#   x Spyre Device: ... device type at start of device string: spyre
# fms is also the mode the stored sendnn reports came from: `Op:` sections plus
# `Granite Config:`, the two shapes spyre_clickhouse_ingest.sendnn parses.
SUITE_MODE = "fms"
# Without this the runtime refuses with CFGERR and sees no card.
PROFILE = "/etc/profile.d/ibm-aiu-setup.sh"
SUITE_SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "inductor-logs"}
# The whole report, kept beside the filtered one so a `missing` case can be looked into.
REPORT_ALL = "report_sendnn.all.txt"
# How a report names a section. `Granite Config:` heads every MODEL section, granite or not.
OP_HEAD = "Op:"
MODEL_HEAD = "Granite Config:"
# The layer and run mode the suite packs into one config string, spelled as the suite spells them
# (_run_mode / _GENERIC_MODE_TAGS in its core/report_generator.py) and as the ingest reads them
# back out (spyre_clickhouse_ingest.sendnn). Both must agree or a kept section lands on an id no
# torch-spyre row shares, which is the one thing this filtering exists to prevent.
MODE_NEEDLES = (
    ("prefill_only", "prefill_only"),
    ("decode_only", "decode_only"),
    ("generate", "generate"),
    ("prefill-mode", "prefill_only"),
    ("decode-mode", "decode_only"),
    ("full-mode", "generate"),
)
LAYER_NEEDLES = ("full_model", "one_block")
# One shard holds a replica for the length of its measurement. A label, not a file or a local
# convention, because the parallel shards are separate GHA jobs on separate runners and the pods
# are the only thing they share. `release` clears it; a crashed shard leaves it behind, which
# `claim --steal-after` reaps, since nothing else can tell that apart from a long measurement.
CLAIM_LABEL = "sendnn-bench.spyre.ibm.com/claim"
# How wide the pool may get. One replica holds one card for as long as it is up, so this is quota
# spent, not quota requested: `scale` sizes the pool to the shards a selection actually has and
# `down` gives it back. The floor is the manifest's own replicas -- failover, so a wedged pod costs
# a retry rather than the leg. The ceiling is a guard, not a quota grant: the cards come from the
# shared spyre-x1 claim and the `dev` Kueue queue that spyre-frameworks publishes into this
# namespace, so going above what that queue admits leaves the extra replicas Pending, not running.
# Raising SENDNN_MAX_REPLICAS is a conversation with the frameworks owners, as deployment.yaml says.
MIN_REPLICAS = int(os.environ.get("SENDNN_MIN_REPLICAS", "2"))
MAX_REPLICAS = int(os.environ.get("SENDNN_MAX_REPLICAS", "6"))


class Fail(RuntimeError):
    """For the operator to act on; main() prints it without a traceback."""


def log(msg):
    print(f"[sendnn-bench] {msg}", flush=True)


def oc(*args, check=True, capture=True, timeout=600):
    """Run one cluster-client command against the namespace."""
    # Before the subcommand: a trailing -n lands past `exec`'s `--`.
    argv = [OC_BIN, "-n", NAMESPACE, *args]
    try:
        proc = subprocess.run(
            argv,
            check=False,
            text=True,
            timeout=timeout,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
        )
    except FileNotFoundError:
        raise Fail(
            f"`{OC_BIN}` is not on PATH. Install the OpenShift client, or set OC_BIN=kubectl "
            "if that is what the image ships."
        ) from None
    except subprocess.TimeoutExpired:
        raise Fail(f"`{OC_BIN} {' '.join(args)}` did not finish within {timeout}s") from None
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() if capture else ""
        raise Fail(f"`{OC_BIN} {' '.join(args)}` failed ({proc.returncode}): {detail}")
    return proc


def pods(detail=False):
    """[(name, ready, phase)] of the Deployment's pods, by label; with `detail`, + (claim, resource version)."""
    out = oc("get", "pods", "-l", SELECTOR, "-o", "json").stdout
    found = []
    for item in json.loads(out).get("items", []):
        status, meta = item.get("status", {}), item.get("metadata", {})
        ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in status.get("conditions") or [])
        # A terminating pod can still report Ready; not a place to measure.
        if meta.get("deletionTimestamp"):
            ready = False
        row = (meta["name"], ready, status.get("phase", "?"))
        if detail:
            claim = (meta.get("labels") or {}).get(CLAIM_LABEL, "")
            row += (claim, meta.get("resourceVersion", ""))
        found.append(row)
    return sorted(found)


def why_not_ready():
    """Why a leg found no Ready replica, not just that it did not."""
    lines = []
    for name, ready, phase in pods():
        lines.append(f"  {name}: phase={phase} ready={ready}")
        if ready:
            continue
        tail = oc("logs", name, "--tail", "15", check=False).stdout or ""
        for line in tail.strip().splitlines():
            lines.append(f"    | {line}")
    if not lines:
        lines = [f"  no pod matches {SELECTOR} (is the Deployment applied and scaled up?)"]
    return "\n".join(lines)


def _refused(proc):
    """Whether the API refused this for want of a grant, read from what the client said.

    Not a SelfSubjectAccessReview: this account may not create one, and `oc auth can-i` then
    answers `no` for things it can in fact do -- gating on that would refuse every claim on a
    correctly granted cluster. A real refusal is unambiguous in the output ("Error from server
    (Forbidden): ... cannot patch resource ..."), so the attempt itself is the question.
    """
    text = ((proc.stderr or "") + (proc.stdout or "")).lower()
    return "forbidden" in text or "cannot " in text


def _grant_hint(verb, resource, subresource=""):
    """What to run when a grant is missing. The Role ships beside the workload, so the usual
    cause is a cluster copy left behind by a manifest change rather than a policy decision."""
    sub = f" --subresource={subresource}" if subresource else ""
    return (
        f"the leg's ServiceAccount cannot {verb} {resource}{sub} in {NAMESPACE}; the cluster's "
        f"Role is behind {DEPLOY_DIR.name}/rbac.yaml. Apply it, then confirm:\n"
        f"  oc apply -f extensions/spyre-bench/deploy/sendnn/rbac.yaml\n"
        f"  oc auth can-i {verb} {resource}{sub} -n {NAMESPACE} "
        f"--as=system:serviceaccount:{NAMESPACE}:sendnn-bench"
    )


def _safe_owner(owner):
    """`owner` as the tail of a label value: alphanumerics and `-_.`, short enough to leave room."""
    safe = "".join(c if (c.isalnum() or c in "-_.") else "-" for c in owner).strip("-_.")
    return (safe or "anon")[:40]


def _claim_value(owner):
    """`<epoch>-<owner>` as a label value (63 chars, alphanumerics and `-_.` only).

    The epoch leads so staleness is readable without a second mutation -- the claim has to be taken
    in ONE write for the compare-and-set below to mean anything.
    """
    return f"{int(time.time())}-{_safe_owner(owner)}"


def _claim_parts(value):
    """(age in seconds or None, owner) of a claim label value."""
    head, _, owner = (value or "").partition("-")
    return (int(time.time()) - int(head) if head.isdigit() else None), owner


def claim_pod(owner, wait=0, steal_after=0):
    """Claim a Ready, unclaimed replica for `owner` and return its name.

    One shard, one card: the Deployment's own note is that a second measurement on another replica
    at the same time perturbs the first, so parallel shards must land on DIFFERENT pods and never
    two on one. Taken with --resource-version, which makes the label write a compare-and-set: two
    runners that both read the same pod as free cannot both win it -- the loser's write is rejected
    and it moves on to the next.
    """
    deadline = time.monotonic() + wait
    while True:
        for name, ready, _, claim, version in pods(detail=True):
            if not ready:
                continue
            age, holder = _claim_parts(claim)
            if claim and holder == _safe_owner(owner):
                return name  # already ours (a retried step)
            stale = bool(steal_after and age is not None and age > steal_after)
            if claim and not stale:
                continue
            if claim:
                log(f"{name}: taking over a claim {age}s old (over --steal-after {steal_after}s)")
            took = oc(
                "label", "pod", name, f"{CLAIM_LABEL}={_claim_value(owner)}",
                "--overwrite", f"--resource-version={version}", check=False,
            )  # fmt: skip
            if took.returncode == 0:
                log(f"claimed {name}")
                return name
            # A refusal is not contention: every retry is refused the same way, so waiting the
            # full --wait and then reporting "no free replica" would blame the wrong thing.
            if _refused(took):
                raise Fail("a shard cannot claim a replica: " + _grant_hint("patch", "pods"))
            # Lost the race, or the pod changed under us; the next read sees the winner's label.
            log(f"{name}: claim not taken ({(took.stderr or '').strip()[:120]})")
        if time.monotonic() >= deadline:
            free = sum(1 for _, r, _, c, _ in pods(detail=True) if r and not c)
            raise Fail(
                f"no free Ready sendnn-bench replica after {wait}s ({free} free now).\n"
                f"{why_not_ready()}\n"
                "Replicas cap how many shards can measure at once; raising them is a quota "
                "conversation with the spyre-frameworks owners (deploy/sendnn/deployment.yaml)."
            )
        time.sleep(10)


def release_pod(name, owner=""):
    """Drop our claim on a pod. Never fails the caller: a stale claim is reaped by --steal-after."""
    got = oc("label", "pod", name, f"{CLAIM_LABEL}-", check=False)
    log(f"released {name}" if got.returncode == 0 else f"{name}: claim not released ({owner})")


def ready_pod(wait=0):
    """The name of a Ready replica, waiting up to `wait` seconds for one."""
    deadline = time.monotonic() + wait
    while True:
        for name, is_ready, _ in pods():
            if is_ready:
                return name
        if time.monotonic() >= deadline:
            raise Fail(f"no Ready sendnn-bench replica.\n{why_not_ready()}")
        time.sleep(5)


def exec_in(pod, script, timeout=7200, capture=True):
    """Run a bash login shell in the pod; a plain shell would see no card."""
    return oc("exec", pod, "--", "bash", "-lc", script, timeout=timeout, capture=capture, check=False)


def cmd_up(a):
    """Apply the manifests and wait for a Ready replica."""
    if not DEPLOY_DIR.is_dir():
        raise Fail(f"no manifests at {DEPLOY_DIR}")
    oc("apply", "-f", str(DEPLOY_DIR), "--dry-run=server", capture=False)
    oc("apply", "-f", str(DEPLOY_DIR), capture=False)
    if a.image:
        log(f"pinning image {a.image}")
        oc("set", "image", DEPLOYMENT, f"sendnn={a.image}", capture=False)
    if a.replicas is not None:
        oc("scale", DEPLOYMENT, f"--replicas={a.replicas}", capture=False)
    log(f"waiting up to {a.wait}s for a Ready replica")
    log(f"ready: {ready_pod(wait=a.wait)}")
    return 0


def cmd_down(a):
    """Scale to zero so the cards go back, keeping the objects for next time."""
    oc("scale", DEPLOYMENT, "--replicas=0", capture=False)
    log("scaled to 0; cards released. `up` brings it back.")
    return 0


def cmd_shrink(a):
    """Scale back to the manifest's floor once the run that widened the pool is over.

    `scale` sizes the pool to the selection's shards (one replica per card), and nothing
    took the surplus back afterwards, so every run left one card per shard checked out
    until the next run or a manual `down`. The floor is the manifest's own replicas, kept
    for failover.

    Skipped while any replica is still claimed: the pool is shared with other legs, and a
    claim is the only thing that says someone is measuring on it right now.
    """
    rows = pods(detail=True)
    claimed = [name for name, _, _, claim, _ in rows if claim]
    if claimed:
        log(f"{len(claimed)} replica(s) still claimed ({', '.join(claimed)}); leaving the pool as it is")
        print(f"replicas={len(rows)}")
        return 0
    oc("scale", DEPLOYMENT, f"--replicas={MIN_REPLICAS}", capture=False)
    log(f"scaled back to {MIN_REPLICAS}; the surplus cards are released")
    print(f"replicas={MIN_REPLICAS}")
    return 0


def cmd_status(a):
    rows = pods()
    log(f"{sum(1 for _, r, _ in rows if r)}/{len(rows)} replica(s) Ready")
    for name, ready, phase in rows:
        print(f"  {name}: phase={phase} ready={ready}")
    if not rows:
        print(f"  no pod matches {SELECTOR}")
    return 0


def _suite_tar(suite):
    """The checkout as a filtered tar stream; `oc cp` of a tree is slow."""
    import tarfile
    import io

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in sorted(suite.rglob("*")):
            rel = path.relative_to(suite)
            if any(part in SUITE_SKIP for part in rel.parts):
                continue
            if path.is_symlink() and not path.exists():
                continue
            if path.is_file():
                tar.add(path, arcname=str(rel))
    return buf.getvalue()


def cmd_provision(a):
    """Copy a perf-suite checkout in, and report whether it runs there."""
    suite = Path(a.suite).expanduser().resolve()
    if not (suite / "run_benchmark.py").is_file():
        raise Fail(f"{suite} is not a spyre-perf-suite checkout (no run_benchmark.py)")
    pod = a.pod or ready_pod(wait=a.wait)
    blob = _suite_tar(suite)
    log(f"copying {suite} ({len(blob) / 1e6:.1f} MB packed) into {pod}:{SUITE_DIR}")
    proc = subprocess.run(
        [OC_BIN, "exec", "-i", pod, "-n", NAMESPACE, "--", "bash", "-lc",
         f"rm -rf {SUITE_DIR} && mkdir -p {SUITE_DIR} && tar -xzf - -C {SUITE_DIR}"],
        input=blob, check=False, capture_output=True,
    )  # fmt: skip
    if proc.returncode != 0:
        raise Fail(f"unpacking the suite failed: {proc.stderr.decode(errors='replace').strip()}")
    probe = exec_in(
        pod,
        f"source {PROFILE} >/dev/null 2>&1 || true; cd {SUITE_DIR} && "
        "echo python3=$(python3 --version 2>&1) && "
        "python3 -c 'import torch_sendnn; print(\"torch_sendnn\", torch_sendnn.__file__)' && "
        "python3 run_benchmark.py --help >/dev/null && echo 'suite --help: ok' && "
        # --stacks is the premise; without it the suite cannot select a stack.
        "python3 run_benchmark.py --help | grep -q -- --stacks && echo 'suite --stacks: present' && "
        "{ python3 run_benchmark.py --help | grep -q -- --ops-only && echo 'suite --ops-only: present' "
        "  || echo 'suite --ops-only: ABSENT (drop --ops-only, or update the suite)'; }",
        timeout=600,
    )
    print((probe.stdout or "").strip())
    if probe.returncode != 0:
        raise Fail(
            "the suite does not run in this pod:\n"
            f"{(probe.stderr or probe.stdout or '').strip()}\n"
            "Most likely the suite's own dependencies are missing under the image's python3. "
            "Install them in the pod, or use an image that carries the perf suite."
        )
    log("provisioned")
    return 0


def suite_entry(pod):
    """How to invoke the suite here: a provisioned checkout, or a wheel."""
    probe = exec_in(
        pod,
        f"if [ -f {SUITE_DIR}/run_benchmark.py ]; then echo checkout; "
        "elif command -v spyre-perf-suite >/dev/null 2>&1; then echo wheel; "
        "else echo none; fi",
        timeout=120,
    )
    kind = (probe.stdout or "").strip().splitlines()[-1] if probe.stdout else "none"
    if kind == "checkout":
        return f"cd {SUITE_DIR} && python3 run_benchmark.py"
    if kind == "wheel":
        return "spyre-perf-suite"
    raise Fail(
        f"{pod} has neither {SUITE_DIR}/run_benchmark.py nor a spyre-perf-suite on PATH.\n"
        "Provision it once -- the checkout lands on a PVC and survives restarts:\n"
        "  sendnn_bench.py provision --suite /path/to/spyre-perf-suite"
    )


def cmd_shards(a):
    """Print the shard names of a selection, one per line (a GHA matrix reads them as JSON).

    Also the replica count those shards want, because the leg has to agree with itself: a matrix
    whose max-parallel is below the pool it brought up holds cards it is not measuring on.
    """
    shards = shards_of(load_cases(a.cases_file))
    want = replicas_for(shards, a.min, a.max)
    print(json.dumps(shards) if a.json else "\n".join(shards))
    _github_output({"shards": json.dumps(shards), "count": str(len(shards)), "replicas": str(want)})
    return 0


def replicas_for(shards, minimum=None, maximum=None):
    """How many replicas a run of `shards` shards wants: one per shard, floored and capped.

    hf-adapters measures a model per shard and spyre-inference a configuration per shard, so the
    width that matters is the selection's, not a number anyone maintains by hand.
    """
    low = MIN_REPLICAS if minimum is None else minimum
    high = MAX_REPLICAS if maximum is None else maximum
    if low > high:
        raise Fail(f"--min {low} is above --max {high}")
    return max(low, min(len(shards), high))


def cmd_scale(a):
    """Size the pool to a selection's shards and wait until that many replicas are Ready."""
    shards = shards_of(load_cases(a.cases_file)) if a.cases_file else []
    want = a.replicas if a.replicas is not None else replicas_for(shards, a.min, a.max)
    if shards and want < len(shards):
        log(f"{len(shards)} shard(s) but at most {want} replica(s): they will queue, not run short")
    # Widening the pool is an optimisation; measuring is the job. A cluster that will not let this
    # leg scale still has replicas to measure on, and `claim` below waits for a free one -- so a
    # refusal costs width, not the run, and must not fail an advisory leg. Only the claim is
    # load-bearing, and it reports its own grant.
    scaled = oc("scale", DEPLOYMENT, f"--replicas={want}", check=False)
    if scaled.returncode != 0:
        standing = len([n for n, r, _ in pods() if r])
        # `oc scale` is the one call that hides a refusal: it reports `error: no objects passed
        # to scale` with the Forbidden nowhere in its output, because it could not read the
        # Deployment first. So say what it said AND what the usual cause is, rather than guess.
        why = (
            (scaled.stderr or scaled.stdout or "").strip()[:200]
            + "\n"
            + _grant_hint("patch", "deployments.apps/sendnn-bench", "scale")
        )
        log(f"the pool stays at {standing} Ready replica(s); shards will share those.\n{why}")
        print(f"replicas={standing}")
        _github_output({"replicas": str(standing), "ready": str(standing), "scaled": "false"})
        return 0
    log(f"scaled to {want}; waiting up to {a.wait}s for {want} Ready replica(s)")
    deadline = time.monotonic() + a.wait
    while True:
        ready = [n for n, r, _ in pods() if r]
        if len(ready) >= want:
            break
        if time.monotonic() >= deadline:
            # Not a failure: a shard waits for a free replica anyway, so a pool that came up short
            # runs the same work less widely. Saying so beats a leg that looks mysteriously serial.
            log(f"only {len(ready)}/{want} Ready after {a.wait}s; shards will share what there is")
            log(why_not_ready())
            break
        time.sleep(10)
    print(f"replicas={want}")
    _github_output({"replicas": str(want), "ready": str(len([n for n, r, _ in pods() if r])), "scaled": "true"})
    return 0


def cmd_claim(a):
    """Claim a replica for this shard and print its name, so `run --pod` uses that one."""
    name = claim_pod(a.owner, wait=a.wait, steal_after=a.steal_after)
    print(f"pod={name}")
    _github_output({"pod": name})
    return 0


def cmd_release(a):
    """Give a claimed replica back, so the next shard can take it."""
    release_pod(a.pod, a.owner)
    return 0


def suite_scope_args(scope):
    """`scope_flag`'s answer, as the flags SUITE_MODE takes.

    `--ops-only`/`--hf-only` are the default mode's flags and fms ignores them: there the op
    suite always runs and `--no-granite` is what drops the models. So ops-only maps onto that,
    and there is no models-only -- a models run measures the ops too, and the report filter
    keeps only what the selection asked for.
    """
    if scope == "--ops-only":
        return ["--no-granite"]
    if scope == "--hf-only":
        log("the old stack has no models-only run: the operators are measured as well")
    return []


def cmd_run(a):
    """Run the suite on the sendnn stack and bring the report back."""
    cases = in_shard(load_cases(a.cases_file), a.shard) if a.cases_file else []
    if a.shard and not a.cases_file:
        raise Fail("--shard needs --cases-file: the shards are the selection's, not the suite's")
    pod = a.pod or ready_pod(wait=a.wait)
    entry = suite_entry(pod)
    started = datetime.now(timezone.utc).replace(microsecond=0)
    # An explicit scope wins, so the selection-free legacy callers are unchanged; otherwise the
    # cases decide, because asking the suite for models when the selection holds only ops measures
    # the wrong half for an hour before the filter below throws all of it away.
    asked = "--ops-only" if a.ops_only else ("--hf-only" if a.hf_only else scope_flag(cases) if cases else "")
    if cases:
        log(f"{len(cases)} case(s) selected; suite scope {asked or 'ops and models'}")
    # What the scope is, above; how SUITE_MODE spells it, here.
    scope = " ".join(suite_scope_args(asked))
    extra = " ".join(a.suite_arg or [])
    # --no-experimental matches the new stack's `make tests TEST_TYPE=perf`.
    # HOME is "/" in the pod (the image's non-root uid has no writable home) and the
    # root filesystem is read-only, so anything that caches under ~/. fails before it
    # measures: the granite launcher's dependency checkout first of all, with
    #   mkdir: cannot create directory '//.cache': Permission denied
    # and then "sendnn setup failed". The emptyDir scratch is writable; point HOME there.
    suite_cmd = (
        f"source {PROFILE} >/dev/null 2>&1 || true; "
        f"export HOME={WORK}; "
        f"rm -rf {OUT_DIR} && mkdir -p {OUT_DIR} && "
        f"{entry} --mode {SUITE_MODE} --no-experimental --stacks sendnn {scope} {extra} "
        f"--report {OUT_DIR}/{REPORT} 2>&1 | tee {OUT_DIR}/{SUITE_LOG}; "
        f"exit ${{PIPESTATUS[0]}}"
    )
    log(f"running on {pod} (this holds the card until it finishes)")
    proc = exec_in(pod, suite_cmd, timeout=a.timeout, capture=False)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name in (REPORT, SUITE_LOG):
        got = oc("cp", f"{pod}:{OUT_DIR}/{name}", str(out / name), check=False)
        if got.returncode == 0 and (out / name).is_file():
            fetched.append(name)
    if proc.returncode != 0:
        raise Fail(
            f"the suite exited {proc.returncode}. "
            + (f"Its log is at {out / SUITE_LOG}." if SUITE_LOG in fetched else "No log came back.")
        )
    if REPORT not in fetched:
        raise Fail(
            f"the suite wrote no {REPORT}. With --stacks sendnn it names the report after the "
            f"stack, so a missing file usually means the suite skipped sendnn entirely. "
            + (f"See {out / SUITE_LOG}." if SUITE_LOG in fetched else "")
        )

    report = out / REPORT
    matched, missing = [], []
    if cases:
        matched, missing = select_sections(report, cases)
        log(f"{len(matched)}/{len(cases)} selected case(s) measured; the whole report is at {out / REPORT_ALL}")
        if missing:
            # Named, not just counted: the old stack measures nothing for an HF model (its suite
            # looks for a sendnn counterpart only for granite), so a short report is expected for
            # some selections and has to be readable as that rather than as a broken run.
            log("not measured on the old stack: " + ", ".join(missing))
    # A shard whose every selected case is absent from the old stack has nothing to record.
    # That is an expected N/A, not a broken run: name the gap, record nothing (an empty report
    # must not reach the ingest), and let the shard finish green with its `missing` output.
    if cases and not matched:
        stamp = started.isoformat().replace("+00:00", "Z")
        log(f"none of this shard's {len(cases)} case(s) are measured on the old stack; nothing to record")
        print("report=")
        print(f"triggered-at={stamp}")
        print("image=")
        _github_output({
            "report": "", "triggered-at": stamp, "sections": "0", "image": "",
            "matched": "0", "missing": ",".join(missing),
        })  # fmt: skip
        return 0
    # After the filter, so a selection whose sections all got dropped fails here rather than
    # recording an empty report as a successful comparison.
    n = check_report(report)
    log(f"{report}: {n} section(s) with a sendnn measurement")
    stamp = started.isoformat().replace("+00:00", "Z")
    image = image_digest(pod)
    print(f"report={report}")
    print(f"triggered-at={stamp}")
    print(f"image={image}")
    _github_output({
        "report": str(report), "triggered-at": stamp, "sections": str(n), "image": image,
        "matched": str(len(matched)), "missing": ",".join(missing),
    })  # fmt: skip
    return 0


def image_digest(pod):
    """The image the pod is running, by digest, or '' when it cannot be read.

    Taken from the pod rather than the manifest, so it names the bytes that
    produced these numbers even after the tag has moved. `artifacts ensure`
    keys on it, which is what lets the leg register its own subject instead of
    being handed one.
    """
    got = oc(
        "get", "pod", pod, "-o",
        "jsonpath={.status.containerStatuses[0].imageID}",
        check=False, timeout=120,
    )  # fmt: skip
    digest = (got.stdout or "").strip()
    if "@sha256:" not in digest:
        log(f"warning: no image digest for {pod}; the run cannot register its subject")
        return ""
    return digest


def check_report(path):
    """Number of parsable sendnn sections; raises when there are none.

    Guards the empty-but-present report: the suite warns and carries on when
    torch_sendnn is absent, so without this the leg would exit 0 and record
    nothing. Uses the ingest's own parser where installed.
    """
    try:
        from spyre_clickhouse_ingest import sendnn
    except ImportError:
        sendnn = None
    if sendnn is not None:
        records = sendnn.parse(path)
        if not records:
            raise Fail(
                f"{path} holds no sendnn measurement the ingest can read. "
                "The suite ran but produced no sendnn numbers (N/A in every row)."
            )
        return len(records)
    # No ingest here: count sections instead, and say so.
    text = path.read_text(errors="replace")
    n = sum(1 for line in text.splitlines() if line.startswith(("Op:", "Granite Config:")))
    if not n:
        raise Fail(f"{path} has no `Op:` or `Granite Config:` section")
    log("note: spyre-clickhouse-ingest is not installed, so the report was only counted, not parsed")
    return n


# ----------------------------------------------------------------- the selection's cases
def digits(text):
    """The integers of a shape string, so `[[1, 512]]` and `1x512` compare equal.

    The report spells a shape the way the case does, but only the numbers are load-bearing;
    benchmarks/tools/run_kernel_case.py normalises the new stack's side the same way.
    """
    return tuple("".join(c if c.isdigit() else " " for c in text or "").split())


def section_key(line):
    """The comparison key of a report section header, or None when the line is not one."""
    text = line.strip()
    if text.startswith(OP_HEAD) and "Shape:" in text:
        op, _, shape = text[len(OP_HEAD) :].partition("Shape:")
        return ("op", op.strip().lower(), digits(shape))
    if text.startswith(MODEL_HEAD):
        config = text[len(MODEL_HEAD) :].strip()
        mode = next((m for needle, m in MODE_NEEDLES if needle in config), None)
        layer = next((lay for lay in LAYER_NEEDLES if lay in config), None)
        # Mirrors the ingest: a config naming both is read as (layer, mode); one naming only part
        # of it stays whole, matches no case, and shows up as `missing` rather than as the wrong row.
        if layer and mode:
            return ("model", "granite", layer, mode)
        return ("model", "granite", config, "")
    return None


def case_key(disc):
    """The same key from one case's ingest discriminators (`spyre-bench list --cases --json`)."""
    name = (disc.get("operation_name") or "").lower()
    if disc.get("record_type") == "model":
        return ("model", name, disc.get("config_name") or "", disc.get("run_mode") or "")
    return ("op", name, digits(disc.get("input_shapes")))


def load_cases(path):
    """[(case name, disc)] of a `spyre-bench list --cases --json` document."""
    doc = json.loads(Path(path).read_text())
    rows = [(c["name"], c.get("disc")) for c in doc.get("cases") or []]
    missing_disc = [n for n, d in rows if not d]
    if missing_disc:
        raise Fail(
            f"{path}: {len(missing_disc)} case(s) carry no ingest discriminators, so their report rows "
            f"cannot be identified (first: {missing_disc[0]}). Only a Benchmark with "
            "`identity: {mode: ingest}` can be measured on the old stack."
        )
    if not rows:
        raise Fail(f"{path} names no case; the selection resolved to nothing")
    return rows


def scope_flag(cases):
    """The suite's scope flag for these cases: ops only, models only, or both (no flag)."""
    kinds = {(d.get("record_type") or "op") for _, d in cases}
    if kinds == {"op"}:
        return "--ops-only"
    if kinds == {"model"}:
        return "--hf-only"
    return ""


def shards_of(cases):
    """Shard names for these cases: one per model, plus `ops` when any op is selected.

    A model per shard because models are what exhaust a pod's memory when they follow one
    another; ops are one suite invocation however many are selected, so they stay together.
    """
    models = sorted({(d.get("operation_name") or "") for _, d in cases if d.get("record_type") == "model"})
    ops = ["ops"] if any((d.get("record_type") or "op") == "op" for _, d in cases) else []
    return ops + models


def in_shard(cases, shard):
    """The cases of one shard name, or every case when no shard is named."""
    if not shard:
        return cases
    if shard == "ops":
        return [(n, d) for n, d in cases if (d.get("record_type") or "op") == "op"]
    picked = [(n, d) for n, d in cases if d.get("record_type") == "model" and d.get("operation_name") == shard]
    if not picked:
        raise Fail(f"shard {shard!r} names no case of this selection (shards: {', '.join(shards_of(cases)) or 'none'})")
    return picked


def filter_report(text, keys):
    """(filtered text, matched keys) -- the preamble plus only the sections whose key is wanted.

    The report is blank-line separated blocks, each opening with a section header; anything before
    the first header is the suite's version info, which the summary and the operator both read.
    """
    out, matched, keep = [], set(), True
    for block in text.split("\n\n"):
        head = next((line for line in block.splitlines() if section_key(line)), None)
        if head is None:
            # Preamble, or a continuation of the block before it.
            if keep:
                out.append(block)
            continue
        key = section_key(head)
        keep = key in keys
        if keep:
            matched.add(key)
            out.append(block)
    return "\n\n".join(out), matched


def select_sections(report, cases):
    """Rewrite `report` in place to hold only `cases`, keeping the whole one beside it.

    -> (matched case names, missing case names).
    """
    whole = Path(report).read_text(errors="replace")
    Path(report).with_name(REPORT_ALL).write_text(whole)
    wanted = {case_key(d): n for n, d in cases}
    text, matched = filter_report(whole, set(wanted))
    Path(report).write_text(text)
    return (
        sorted(wanted[k] for k in matched),
        sorted(n for k, n in wanted.items() if k not in matched),
    )


def _github_output(values):
    """Expose the run's facts as step outputs when running under Actions."""
    dest = os.environ.get("GITHUB_OUTPUT")
    if not dest:
        return
    with open(dest, "a", encoding="utf-8") as fh:
        for key, value in values.items():
            fh.write(f"{key}={value}\n")


def parser():
    ap = argparse.ArgumentParser(
        prog="sendnn_bench.py", description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    ap.set_defaults(needs_client=True)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, wait=0):
        p.add_argument("--pod", help="use this pod instead of picking a Ready replica")
        p.add_argument("--wait", type=int, default=wait, metavar="S",
                       help=f"seconds to wait for a Ready replica (default {wait})")  # fmt: skip

    up = sub.add_parser("up", help="apply the manifests and wait for a Ready replica")
    up.add_argument("--image", help="pin this image before scaling up")
    up.add_argument("--replicas", type=int, help="override the manifest's replica count")
    up.add_argument("--wait", type=int, default=900, metavar="S")
    up.set_defaults(fn=cmd_up)

    down = sub.add_parser("down", help="scale to 0 and release the cards")
    down.set_defaults(fn=cmd_down)

    shr = sub.add_parser("shrink", help="scale back to the manifest's floor after a run")
    # No arguments: the floor is the manifest's own replica count (SENDNN_MIN_REPLICAS).
    shr.set_defaults(fn=cmd_shrink)

    st = sub.add_parser("status", help="which replicas are Ready")
    st.set_defaults(fn=cmd_status)

    def owner_flag(p):
        p.add_argument("--owner", default=os.environ.get("SENDNN_CLAIM_OWNER", ""), metavar="ID",
                       help="who holds the claim (default $SENDNN_CLAIM_OWNER); one shard, one owner")  # fmt: skip

    def cases_flag(p):
        p.add_argument("--cases-file", metavar="FILE",
                       help="`spyre-bench list --cases --selection <name> --json`: the cases to measure")  # fmt: skip

    def pool_flags(p):
        p.add_argument("--min", type=int, default=MIN_REPLICAS, metavar="N",
                       help=f"never fewer replicas than this (default {MIN_REPLICAS}: failover)")  # fmt: skip
        p.add_argument("--max", type=int, default=MAX_REPLICAS, metavar="N",
                       help=f"never more than this (default {MAX_REPLICAS}; each replica holds a card)")  # fmt: skip

    sc = sub.add_parser("scale", help="size the pool to a selection's shards (one replica per shard)")
    cases_flag(sc)
    pool_flags(sc)
    sc.add_argument("--replicas", type=int, help="this many, instead of one per shard")
    sc.add_argument("--wait", type=int, default=900, metavar="S")
    sc.set_defaults(fn=cmd_scale)

    cl = sub.add_parser("claim", help="claim a free Ready replica for one shard, race-free")
    owner_flag(cl)
    cl.add_argument("--wait", type=int, default=1800, metavar="S",
                    help="seconds to wait for a free replica (default 1800)")  # fmt: skip
    cl.add_argument("--steal-after", type=int, default=14400, metavar="S",
                    help="take over a claim older than this; a crashed shard leaves one behind (default 14400)")  # fmt: skip
    cl.set_defaults(fn=cmd_claim)

    rl = sub.add_parser("release", help="drop a claim so the next shard can take the replica")
    rl.add_argument("--pod", required=True)
    owner_flag(rl)
    rl.set_defaults(fn=cmd_release)

    pr = sub.add_parser("provision", help="copy a spyre-perf-suite checkout into the pod")
    pr.add_argument("--suite", required=True, metavar="DIR",
                    help="path to a spyre-perf-suite checkout")  # fmt: skip
    common(pr, wait=300)
    pr.set_defaults(fn=cmd_provision)

    sh = sub.add_parser("shards", help="the shard names of a selection (one model per shard, ops together)")
    cases_flag(sh)
    pool_flags(sh)
    sh.add_argument("--json", action="store_true", help="as a JSON array, for a GHA matrix")
    # needs_client: it reads a file and prints names. The leg plans its matrix before it has
    # fetched a client, and a cluster it never talks to must not be a reason to fail.
    sh.set_defaults(fn=cmd_shards, needs_client=False)

    rn = sub.add_parser("run", help="run the suite on the sendnn stack and fetch the report")
    rn.add_argument("--out", default="sendnn-results", metavar="DIR")
    scope = rn.add_mutually_exclusive_group()
    scope.add_argument("--ops-only", action="store_true", help="operators only (the torch-spyre half)")
    scope.add_argument("--hf-only", action="store_true", help="models only (the hf-adapters half)")
    cases_flag(rn)
    rn.add_argument("--shard", metavar="NAME",
                    help="only this shard of --cases-file (see the `shards` verb)")  # fmt: skip
    rn.add_argument("--suite-arg", action="append", metavar="ARG",
                    help="extra argument passed through to run_benchmark.py (repeatable)")  # fmt: skip
    rn.add_argument("--timeout", type=int, default=7200, metavar="S")
    common(rn, wait=300)
    rn.set_defaults(fn=cmd_run)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.needs_client and not shutil.which(OC_BIN):
        print(
            f"[sendnn-bench] `{OC_BIN}` is not on PATH (set OC_BIN=kubectl if that is what is installed)",
            file=sys.stderr,
        )
        return 2
    try:
        return a.fn(a)
    except Fail as e:
        print(f"[sendnn-bench] {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("[sendnn-bench] interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
