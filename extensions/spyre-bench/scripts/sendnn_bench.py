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
    sendnn_bench.py down                  # scale to 0, give the cards back

`run` prints `triggered-at=`, which is the run's own start and what the
ingest's --triggered-at wants.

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


def pods():
    """[(name, ready, phase)] of the Deployment's pods, by label."""
    out = oc("get", "pods", "-l", SELECTOR, "-o", "json").stdout
    found = []
    for item in json.loads(out).get("items", []):
        status = item.get("status", {})
        ready = any(c.get("type") == "Ready" and c.get("status") == "True" for c in status.get("conditions") or [])
        # A terminating pod can still report Ready; not a place to measure.
        if item.get("metadata", {}).get("deletionTimestamp"):
            ready = False
        found.append((item["metadata"]["name"], ready, status.get("phase", "?")))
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


def suite_scope_args(ops_only, hf_only):
    """The scope asked for, as the flags SUITE_MODE takes.

    `--ops-only`/`--hf-only` are the default mode's flags and fms ignores them: there the op
    suite always runs and `--no-granite` is what drops the models. So ops-only maps onto that,
    and there is no models-only -- a models run measures the ops too and reports both.
    """
    if ops_only:
        return ["--no-granite"]
    if hf_only:
        log("the old stack has no models-only run: the operators are measured as well")
    return []


def cmd_run(a):
    """Run the suite on the sendnn stack and bring the report back."""
    pod = a.pod or ready_pod(wait=a.wait)
    entry = suite_entry(pod)
    started = datetime.now(timezone.utc).replace(microsecond=0)
    scope = " ".join(suite_scope_args(a.ops_only, a.hf_only))
    extra = " ".join(a.suite_arg or [])
    # --no-experimental matches the new stack's `make tests TEST_TYPE=perf`.
    suite_cmd = (
        f"source {PROFILE} >/dev/null 2>&1 || true; "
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
    n = check_report(report)
    log(f"{report}: {n} section(s) with a sendnn measurement")
    stamp = started.isoformat().replace("+00:00", "Z")
    image = image_digest(pod)
    print(f"report={report}")
    print(f"triggered-at={stamp}")
    print(f"image={image}")
    _github_output({"report": str(report), "triggered-at": stamp, "sections": str(n), "image": image})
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

    st = sub.add_parser("status", help="which replicas are Ready")
    st.set_defaults(fn=cmd_status)

    pr = sub.add_parser("provision", help="copy a spyre-perf-suite checkout into the pod")
    pr.add_argument("--suite", required=True, metavar="DIR",
                    help="path to a spyre-perf-suite checkout")  # fmt: skip
    common(pr, wait=300)
    pr.set_defaults(fn=cmd_provision)

    rn = sub.add_parser("run", help="run the suite on the sendnn stack and fetch the report")
    rn.add_argument("--out", default="sendnn-results", metavar="DIR")
    scope = rn.add_mutually_exclusive_group()
    scope.add_argument("--ops-only", action="store_true", help="operators only (the torch-spyre half)")
    scope.add_argument("--hf-only", action="store_true", help="models only (the hf-adapters half)")
    rn.add_argument("--suite-arg", action="append", metavar="ARG",
                    help="extra argument passed through to run_benchmark.py (repeatable)")  # fmt: skip
    rn.add_argument("--timeout", type=int, default=7200, metavar="S")
    common(rn, wait=300)
    rn.set_defaults(fn=cmd_run)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if not shutil.which(OC_BIN):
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
