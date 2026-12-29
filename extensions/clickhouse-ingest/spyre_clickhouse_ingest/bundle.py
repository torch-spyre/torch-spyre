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

"""`results --from-bundle <dir|tgz>`: record an offline results bundle in spyre_v2.

The bundle (offline.py) goes through the path a connected run takes -- `results` for JUnit,
vllm.py for vLLM bench JSON -- so its rows link exactly as that run's do. It writes no
artifact: the artifact must already be recorded, found by artifact_id, else by image digest.
What a minimal bundle.json leaves out is derived here: arch and component from the artifact,
the run key as manual:<uploader>:<bundle sha256>, so a re-upload stays one run.
Exit codes: 0 ingested or already ingested, 1 failed (retry), 2 rejected, 3 incomplete.
"""

import contextlib
import getpass
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from . import bench_invalidation, sendnn, vllm
from .identity import DerivedId, RunId
from .junit import RunCoordinates
from .offline import (
    ADMIN_KINDS,
    FAILED,
    MANUAL_PREFIX,
    REJECTED,
    STATUS,
    CHANNEL_TRUST,
    BundleError,
    benchmark_entries,
    check,
    current_user,
    digest,
    effective_trust,
    inbox_keys,
    is_manual,
    opened,
    receipt_id,
    run_key,
    specs,
)

SOURCE = "bundle"
TRUST_PROP = "run.trust"


def run_id(meta: dict, args=None) -> str:
    """The run_id the bundle's rows land under: a Jenkins key hashes as a connected run's.

    A threaded --run-id wins for --bench-env-only, as it does on the xml route (RunId.for_args):
    that ingest IS the environment half of the threaded leg, so hashing the bundle's own key files
    its fingerprint and placements under an id the measured rows never carry. No other kind may
    follow it -- they each write a verdict, which under the measured leg's id reads as a second
    run of it and is refused as "already recorded by another run or bundle".
    """
    if getattr(args, "bench_env_only", False):
        threaded = RunCoordinates.threaded_run_id(args)
        if threaded:
            return threaded
    key = meta["run_key"]
    source = SOURCE if is_manual(key) else "jenkins"
    return RunId.derive(source, key, meta["arch"], meta["test_type"])


def resolve_artifact(client, db: str, meta: dict):
    """(Resolution, the field that named it): the id first, else the image, lookup only.

    Each named field must resolve to the same artifact; one that names none (an unknown id)
    is passed over when another resolves.
    """
    from .resolver import resolve

    found, missed = {}, []
    for field, sp in specs(meta):
        try:
            r = resolve(sp, meta.get("arch", ""), client=client, db=db, lookup="only")
        except ValueError as err:
            missed.append(f"{field} {sp!r}: {err}")
            continue
        if r is None:
            missed.append(f"{field} {sp!r}: not recorded in {db}")
        else:
            found.setdefault(r.artifact_id, (r, field))
    if len(found) > 1:
        names = {aid: field for aid, (_, field) in found.items()}
        raise BundleError(
            f"the bundle's artifact fields name different artifacts: {names}"
        )
    if not found:
        raise BundleError("artifact not recorded: " + "; ".join(missed))
    return next(iter(found.values()))


def create_artifact(client, db: str, meta: dict, dry_run: bool):
    """The bundle's image recorded as an upstream artifact, for an image no pipeline of ours
    built (a dry run records nothing). Its identity is the image digest, as for any image."""
    from .resolver import ensure

    want = meta["create_artifact"]
    name = want.get("name") or meta["image"].split("@")[0].rsplit("/", 1)[-1]
    spec = f"image:{meta['image']};component={want['component']};name={name}"
    try:
        res = ensure(client, db, spec, meta["arch"], origin="upstream", registry="off",
                     props={"created_by": "results-upload"}, dry_run=dry_run)  # fmt: skip
    except ValueError as err:
        raise BundleError(f"create_artifact: {err}") from None
    ident = res.identity
    return SimpleNamespace(
        artifact_id=ident.artifact_id, arch=ident.arch, component=ident.component
    )


def existing_run(client, db: str, rid: str, component: str) -> tuple:
    """(bundle digests of the run's recorded verdicts, the source files of its cases)."""
    verdicts = client.query(
        f"SELECT props['bundle_sha256'] FROM {db}.artifact_results "
        "WHERE run_id = {rid:UUID} AND state != 'running'",
        parameters={"rid": rid},
    ).result_rows
    files = client.query(
        f"SELECT DISTINCT props['source_file'] FROM {db}.test_case_runs "
        "WHERE component = {c:String} AND run_id = {rid:UUID}",
        parameters={"rid": rid, "c": component},
    ).result_rows
    return {r[0] for r in verdicts}, {r[0] for r in files}


def append_target(client, db: str, rid: str, component: str, upload_id: str) -> tuple:
    """(the run's first verdict as (artifact_id, arch, test_type, result_kind, bundle_kind) or
    None, file names its other uploads hold). A retried upload's own rows are not counted."""
    first = client.query(
        "SELECT artifact_id, arch, test_type, result_kind, props['bundle_kind'] "
        f"FROM {db}.artifact_results WHERE run_id = {{rid:UUID}} AND state != 'running' "
        "ORDER BY ts, audit_timestamp LIMIT 1",
        parameters={"rid": rid},
    ).result_rows
    params = {"rid": rid, "c": component, "u": upload_id}
    names = {
        r[0]
        for table in ("test_case_runs", "benchmark_runs")
        for r in client.query(
            f"SELECT DISTINCT props['source_file'] FROM {db}.{table} WHERE component = "
            "{c:String} AND run_id = {rid:UUID} AND props['upload_id'] != {u:String}",
            parameters=params,
        ).result_rows
    }
    for (listed,) in client.query(
        f"SELECT props['bundle_files'] FROM {db}.artifact_results "
        "WHERE run_id = {rid:UUID} AND state != 'running'",
        parameters=params,
    ).result_rows:
        names |= set(listed.split("\n"))
    return (tuple(map(str, first[0])) if first else None), names - {""}


def check_append(
    target, names: set, taken: set, meta: dict, aid: str, rid: str
) -> None:
    """Refuse a round that is not for this run's artifact, arch, tier and kind, or that
    repeats a file name the run holds."""
    key = meta["run_key"]
    if not is_manual(key):
        raise BundleError(f"--append-to-run: {key!r} is not a manual run")
    if target is None:
        raise BundleError(
            f"--append-to-run: run {key!r} ({rid}) has no recorded results"
        )
    t_aid, t_arch, t_type, t_result, t_kind = target
    kind = meta.get("kind", "junit")
    # A run recorded before bundle_kind was written is compared by result_kind alone.
    if t_kind and t_kind != kind:
        raise BundleError(
            f"--append-to-run: run is a {t_kind} run, the bundle is {kind}"
        )
    if not t_kind and t_result != ("functional" if kind == "junit" else "performance"):
        raise BundleError(f"--append-to-run: run is {t_result}, the bundle is {kind}")
    for what, have, want in (
        ("artifact", t_aid, aid),
        ("arch", DerivedId.arch(t_arch), DerivedId.arch(meta["arch"])),
        ("test_type", t_type, meta["test_type"]),
    ):
        if have != want:
            raise BundleError(
                f"--append-to-run: run has {what} {have}, the bundle {want}"
            )
    if names & taken:
        raise BundleError(
            f"--append-to-run: run {rid} already has {sorted(names & taken)}"
        )


def prior_trust(client, db: str, aid: str, rid: str, test_type: str) -> str:
    """The lowest run.trust the run's earlier verdicts carry; '' when none is recorded."""
    rows = client.query(
        f"SELECT DISTINCT props['{TRUST_PROP}'] FROM {db}.v_artifact_results_published "
        "WHERE artifact_id = {aid:UUID} AND run_id = {rid:UUID} AND test_type = {t:String}",
        parameters={"aid": aid, "rid": rid, "t": test_type},
    ).result_rows
    return min(
        (r[0] for r in rows if r[0] in CHANNEL_TRUST),
        key=CHANNEL_TRUST.index,
        default="",
    )


def verdict_recorded(client, db: str, aid: str, rid: str, test_type: str) -> bool:
    return (
        client.query(
            f"SELECT count() FROM {db}.artifact_results WHERE artifact_id = {{aid:UUID}} "
            "AND run_id = {rid:UUID} AND test_type = {t:String} AND state != 'running'",
            parameters={"aid": aid, "rid": rid, "t": test_type},
        ).result_rows[0][0]
        > 0
    )


def results_argv(meta: dict, root: Path, aid: str, rid: str, props: dict, strict: bool):
    """The `results` argv recording this bundle: the artifact by id, lookup only."""
    key = meta["run_key"]
    argv = [
        "--schema", "v2", "--xml-dir", str(root / "results"),
        "--component", meta["component"], "--arch", meta["arch"],
        "--trigger-type", meta["test_type"], "--run-id", rid,
        "--artifact", f"id:{aid}", "--lookup", "only", "--registry", "off",
        "--run-url", meta.get("run_url") or props.get("bundle_url", ""),
    ]  # fmt: skip
    if meta.get("started_at"):
        argv += ["--triggered-at", meta["started_at"]]
    if not is_manual(key):
        argv += ["--jenkins-run-key", key]
    for flag, value in (
        ("--workflow", meta.get("workflow")),
        ("--tag-family", meta.get("tag_family")),
    ):
        if value:
            argv += [flag, value]
    for tag in meta.get("tags", []):
        argv += ["--tag", tag]
    for k, v in props.items():
        if v and k != TRUST_PROP:
            argv += ["--result-prop", f"{k}={v}"]
    from .writer import upload_row_props

    for k, v in upload_row_props(props).items():
        argv += ["--case-prop", f"{k}={v}"]
    return argv + (["--strict"] if strict else [])


def vllm_rows(root: Path, meta: dict) -> list:
    """The bundle's flat vLLM rows, exactly as the live ingest extracts them."""
    perf = meta.get("perf", {})
    with contextlib.redirect_stdout(sys.stderr):
        return vllm.extract_rows(
            str(root / "results"), perf.get("head_branch", ""), perf.get("head_sha", ""),
            "", "0", meta.get("workflow") or "vLLM Benchmark", 0, arch=meta["arch"],
            model=perf.get("model", ""),
            # `or`, not a default: an absent key and an empty one both mean the new stack.
            device=perf.get("device") or "spyre",
        )  # fmt: skip


def ingest(args) -> int:
    try:
        with opened(Path(args.from_bundle)) as root:
            report = _ingest(root, args)
    except BundleError as err:
        print(json.dumps({"status": STATUS[err.code], "reason": str(err)}))
        return err.code
    if report.get("status") != "ingested":
        report.pop("receipt", None)
    print(json.dumps(report, sort_keys=True))
    if report.get("receipt"):
        print(receipt_text(report), file=sys.stderr)
    return 0


def receipt_text(report: dict) -> str:
    """The printable receipt: what was recorded and the id to quote when asking about it."""
    rows = [("receipt", report["receipt"]), ("status", report.get("status", "")),
            ("bundle sha256", report.get("bundle_sha256", "")), ("run id", report.get("run_id", "")),
            ("artifact", report.get("artifact_id", "")), ("trust", report.get("trust", ""))]  # fmt: skip
    return "\n".join(f"{k:<14} {v}" for k, v in rows if v)


def _ingest_reference(root: Path, meta: dict, args) -> dict:
    """A bench-reference bundle at approval: the one writer of component `reference`.

    An authorised-caller-only entry point: the approval route (or the reference credential's job) has
    already checked who may approve and passes the outcome as --bundle-prop approved_by / upload_id /
    submitted_by [/ approval_reason, approval_override, terms_ack_by, approved_at, promote=0,
    register_missing=1]; none of it is verified here beyond the self-approval backstop. Without
    approved_by only a dry run is allowed. The submitter comes from the stored upload (submitted_by),
    never from the bundle.
    """
    import uuid

    from . import reference as ref
    from .client import ClickHouse, ClickHouseEnv

    extra = dict(getattr(args, "bundle_prop", None) or [])
    sha = digest(root)
    submitter = extra.get("submitted_by", "")
    approver = extra.get("approved_by", "")
    if not args.dry_run:
        if not (approver and extra.get("upload_id") and submitter):
            raise BundleError(
                "a reference is written at approval: pass --bundle-prop approved_by=<login>, "
                "submitted_by=<login> and upload_id=<id>"
            )
        if (
            ref.norm_login(approver) == ref.norm_login(submitter)
            and extra.get("approval_override") != "1"
        ):
            raise BundleError(
                "the submitter cannot approve their own reference; an admin approval is flagged approval_override=1"
            )
        if extra.get("approved_at"):
            try:
                datetime.fromisoformat(extra["approved_at"].replace("Z", "+00:00"))
            except ValueError:
                raise BundleError("approved_at is not an ISO-8601 time") from None
    submitter = submitter or args.uploader or getpass.getuser()
    upload_id = extra.get("upload_id") or str(uuid.uuid5(uuid.NAMESPACE_URL, sha))
    try:
        upload_id = str(uuid.UUID(upload_id))
    except ValueError:
        raise BundleError(f"upload_id {upload_id!r} is not a UUID") from None
    db = ClickHouseEnv.target_database()
    if not db:
        raise BundleError("no database: set CLICKHOUSE_DB_V2", FAILED)
    try:
        client = ClickHouse.connect(database=db)
        if args.dry_run:
            client.set_client_setting("readonly", "2")
    except Exception as err:  # noqa: BLE001 -- unreachable is a retry, not a verdict on the bundle
        raise BundleError(f"spyre_v2 unreachable: {err!r}", FAILED) from None
    selfie = ref.norm_login(approver) == ref.norm_login(submitter)
    # The override flag is an audit record the caller asserts; only a self-approval is forced to carry it.
    approval = {"ref.approved_by": ref.norm_login(approver), "ref.approval_reason": extra.get("approval_reason", ""),
                "ref.approval_override": "1" if selfie else extra.get("approval_override", ""),
                "ref.approval_self": "1" if selfie else extra.get("approval_self", ""),
                "ref.terms_ack_by": extra.get("terms_ack_by", "")}  # fmt: skip
    ctx = ref.WriteContext(submitter=submitter, upload_id=upload_id, approval=approval, bundle_sha256=sha,
                           bundle_url=args.bundle_url, promote=extra.get("promote", "1") != "0",
                           register_missing=extra.get("register_missing") == "1", approved_at=extra.get("approved_at", ""))  # fmt: skip
    try:
        out = ref.write(
            client, db, ref.load(root / "results" / ref.FILE), ctx, args.dry_run
        )
    except ref.ReferenceError as err:
        raise BundleError(str(err), FAILED if err.retry else REJECTED) from None
    except Exception as err:  # noqa: BLE001 -- never a traceback after a partial write: the same upload resumes
        raise BundleError(f"reference write crashed: {err!r}", FAILED) from None
    return {
        **out,
        "bundle_sha256": sha,
        "test_type": meta["test_type"],
        "run_key": f"manual:{ref.norm_login(submitter)}:{upload_id}",
    }


def _ingest_invalidation(root: Path, args) -> dict:
    """The invalidation writer owns the kind; the channel rules of the other admin kinds still apply."""
    if args.expect_key:
        raise BundleError(
            "a bench-invalidation bundle is not an inbox bundle: only a CI job or an operator ingests it directly"
        )
    meta = check(root)
    trust = effective_trust(meta.get("trust", ""), getattr(args, "channel_trust", ""))
    if trust not in ("ci", "lab"):
        raise BundleError(
            f"a bench-invalidation bundle needs a channel of trust ci or lab, not {trust or 'none'}"
        )
    report = bench_invalidation.ingest(root, args)
    upload_id = dict(getattr(args, "bundle_prop", None) or []).get("upload_id", "")
    return {
        **report,
        "trust": trust,
        "receipt": receipt_id(report["bundle_sha256"], upload_id),
    }


def _ingest(root: Path, args) -> dict:
    if bench_invalidation.is_bundle(root):
        return _ingest_invalidation(root, args)
    meta = check(root)
    if meta.get("kind") == "bench-reference":
        if getattr(args, "append_to_run", False):
            raise BundleError(
                "--append-to-run does not apply to a bench-reference bundle"
            )
        return _ingest_reference(root, meta, args)
    key = run_key(meta)
    if not is_manual(key) and args.trusted_job_prefix:
        if not any(key.startswith(p) for p in args.trusted_job_prefix):
            raise BundleError(
                f"run key {key!r} is not from a trusted job ({args.trusted_job_prefix}); "
                f"leave run_key out, or use {MANUAL_PREFIX}<who>:<token>"
            )
    if args.expect_key and args.expect_key not in inbox_keys(meta):
        raise BundleError(
            f"its folder {args.expect_key!r} is not its artifact_id or sha256-<image digest> "
            f"({sorted(inbox_keys(meta))})"
        )
    extra = dict(getattr(args, "bundle_prop", None) or [])
    if TRUST_PROP in extra:
        raise BundleError(
            f"{TRUST_PROP} is assigned by the receiving channel, not passed in"
        )
    from .client import ClickHouse, ClickHouseEnv

    db = ClickHouseEnv.target_database()
    if not db:
        raise BundleError("no database: set CLICKHOUSE_DB_V2", FAILED)
    try:
        client = ClickHouse.connect(database=db)
        if args.dry_run:
            client.set_client_setting("readonly", "2")
    except Exception as err:  # noqa: BLE001 -- unreachable is a retry, not a verdict on the bundle
        raise BundleError(f"spyre_v2 unreachable: {err}", FAILED) from None
    if meta.get("kind") in ADMIN_KINDS:
        return _ingest_admin(client, db, root, meta, args, extra)
    try:
        r, via = resolve_artifact(client, db, meta)
    except BundleError:
        if not meta.get("create_artifact"):
            raise
        r, via = create_artifact(client, db, meta, args.dry_run), "create_artifact"
    sha = digest(root)
    uploader = args.uploader or meta.get("uploader") or current_user()
    meta.setdefault("arch", DerivedId.arch(r.arch))
    meta.setdefault("component", r.component)
    meta["run_key"] = key or f"{MANUAL_PREFIX}{uploader}:{sha}"
    if not (meta["arch"] and meta["component"]):
        raise BundleError(
            f"artifact {r.artifact_id} has no arch/component to default to; set them"
        )
    aid, rid = r.artifact_id, run_id(meta, args)
    report = {"run_key": meta["run_key"], "run_id": rid, "artifact_id": aid, "artifact_from": via,
              "test_type": meta["test_type"], "arch": meta["arch"], "bundle_sha256": sha}  # fmt: skip
    trust = effective_trust(meta.get("trust", ""), getattr(args, "channel_trust", ""))
    if trust:
        report["trust"] = trust
    report["receipt"] = receipt_id(sha, extra.get("upload_id", ""))
    if meta.get("kind") == "bench":
        return _ingest_bench(
            client, db, root, meta, args, report, aid, rid, extra, uploader, sha
        )
    seen, files = existing_run(client, db, rid, meta["component"])
    names = {Path(p).name for p in (root / "results").iterdir()}
    append = getattr(args, "append_to_run", False)
    if append:
        if sha in seen:
            return {**report, "status": "duplicate"}
        if not extra.get("upload_id"):
            raise BundleError(
                "--append-to-run needs --bundle-prop upload_id=<id>, which names the round"
            )
        target, taken = append_target(
            client, db, rid, meta["component"], extra["upload_id"]
        )
        check_append(target, names, taken, meta, aid, rid)
        earlier = prior_trust(client, db, aid, rid, meta["test_type"])
        if earlier:
            trust = effective_trust(trust, earlier)
            report["trust"] = trust
        report["append"] = True
    elif seen == {sha}:
        return {**report, "status": "duplicate"}
    elif seen:
        raise BundleError(
            f"run {meta['run_key']!r} ({rid}) is already recorded by another run or bundle"
        )
    elif files - names:
        raise BundleError(f"run {rid} already has cases from {sorted(files - names)}")
    if args.dry_run:
        return {**report, "status": "would-ingest"}
    props = {**extra, "source": SOURCE, "uploader": uploader, "bundle_sha256": sha,
             "bundle_url": args.bundle_url, "bundle_kind": meta.get("kind", "junit"),
             "bundle_files": "\n".join(sorted(names)),
             **({"round": "1"} if append else {}), **({TRUST_PROP: trust} if trust else {})}  # fmt: skip
    if meta.get("kind") == "vllm":
        report["benchmark_runs"] = write_vllm(client, db, root, meta, aid, rid, props)
    elif meta.get("kind") == "sendnn":
        report["benchmark_runs"] = write_sendnn(client, db, root, meta, aid, rid, props)
    elif meta.get("kind") == "benchmarks":
        report["benchmark_runs"] = write_generic(
            client, db, root, meta, aid, rid, props
        )
    elif meta.get("kind") == "tables":
        report["rows"] = write_tables(client, db, root, meta, aid, rid, props)
    else:
        write_junit(db, root, meta, aid, rid, props, args.strict)
        if append:
            recount_junit(client, db, meta, aid, rid, props)
    if not verdict_recorded(client, db, aid, rid, meta["test_type"]):
        raise BundleError(
            f"no {meta['test_type']} verdict landed for {aid} under {rid}", FAILED
        )
    return {**report, "status": "ingested"}


def _ingest_bench(
    client, db, root, meta, args, report, aid, rid, extra, uploader, sha
) -> dict:
    from . import bench_bundle

    if getattr(args, "append_to_run", False):
        raise BundleError(
            "--append-to-run is for the other kinds: a bench bundle's repeats are idempotent, "
            "so re-send the bundle with more repeats"
        )
    props = {**extra, "source": SOURCE, "uploader": uploader, "bundle_sha256": sha,
             "bundle_url": args.bundle_url}  # fmt: skip
    try:
        out = bench_bundle.ingest(
            client,
            db,
            root,
            meta,
            aid,
            rid,
            props,
            report,
            args.dry_run,
            env_only=getattr(args, "bench_env_only", False),
        )
    except BundleError:
        raise
    except Exception as err:  # noqa: BLE001 -- a write error is a retry; the writes are keyed by content
        raise BundleError(f"bench write failed: {err!r}", FAILED) from None
    if out["status"] == "ingested" and not verdict_recorded(
        client, db, aid, rid, meta["test_type"]
    ):
        raise BundleError(
            f"no {meta['test_type']} verdict landed for {aid} under {rid}", FAILED
        )
    return out


def _ingest_admin(client, db, root, meta, args, extra) -> dict:
    from . import bench_bundle

    if args.expect_key:
        raise BundleError(
            f"a {meta['kind']} bundle is not an inbox bundle: only a CI job ingests it directly"
        )

    sha = digest(root)
    uploader = (
        args.uploader or current_user()
    )  # the verified login, never a name the bundle gives
    trust = effective_trust(meta.get("trust", ""), getattr(args, "channel_trust", ""))
    try:
        out = bench_bundle.ingest_admin(
            client, db, root, meta, args, trust, uploader, sha, args.dry_run
        )
    except BundleError:
        raise
    except Exception as err:  # noqa: BLE001 -- a write error is a retry; the records are keyed
        raise BundleError(f"{meta['kind']} write failed: {err!r}", FAILED) from None
    return {**out, "receipt": receipt_id(sha, extra.get("upload_id", ""))}


def write_junit(db, root, meta, aid, rid, props, strict) -> None:
    from .results import main as results

    os.environ["CLICKHOUSE_DB_V2"] = db
    # stdout carries only this command's one-line JSON report.
    try:
        with contextlib.redirect_stdout(sys.stderr):
            results(
                results_argv(meta, root, aid, rid, props, strict),
                assigned_trust=props.get(TRUST_PROP, ""),
            )
    except SystemExit as exit_:
        if exit_.code not in (0, None):
            raise BundleError(f"results exited {exit_.code}", FAILED) from None


def is_append(props: dict) -> bool:
    return props.get("round") == "1"


def record_verdict(
    client, db, meta, aid, rid, props, state, duration_s, **extra
) -> None:
    """A benchmark kind's verdict. A round's is written over the whole run: the worst state of
    its own and the run's, the durations added; the views read the newest row of the key."""
    from .writer import ArtifactWriter, insert_artifact_result

    append = is_append(props)
    if append:
        # The insert below writes 'performance' at every tier, so the prior
        # round is read under that kind, not the one the tier implies.
        state, duration_s = ArtifactWriter.over_prior(
            client, db, aid, rid, meta["test_type"], state, duration_s, "performance"
        )
    insert_artifact_result(
        client, db, artifact_id=aid, run_id=rid, test_type=meta["test_type"], state=state,
        arch=meta["arch"], result_kind="performance", duration_s=duration_s, supersede=append,
        props={**{k: v for k, v in props.items() if v}, **extra,
               "run_url": meta.get("run_url") or props.get("bundle_url", "")},
    )  # fmt: skip


def recount_junit(client, db, meta, aid, rid, props) -> None:
    """The junit verdict of a run after a round: recounted from every case the run holds, the
    round's own case time added to the run's duration."""
    from .results import _leg_failure, _leg_state
    from .writer import ArtifactWriter, insert_artifact_result

    where = "component = {c:String} AND run_id = {rid:UUID}"
    params = {"c": meta["component"], "rid": rid, "u": props["upload_id"]}
    failed, total, added = client.query(
        "SELECT countIf(status IN ('failed', 'error')), count(), "
        f"sumIf(duration_s, props['upload_id'] = {{u:String}}) FROM {db}.test_case_runs "
        f"WHERE {where} AND props['upload_id'] NOT IN "
        f"(SELECT toString(upload_id) FROM {db}.v_retracted_rounds)",
        parameters=params,
    ).result_rows[0]
    prior = ArtifactWriter.latest_result(client, db, aid, rid, meta["test_type"])
    state = _leg_state(failed, total)
    acc = {"failed": failed, "total": total}
    try:
        insert_artifact_result(
            client, db, artifact_id=aid, run_id=rid, test_type=meta["test_type"], state=state,
            arch=meta["arch"], duration_s=(prior[1] if prior else 0.0) + float(added or 0),
            supersede=True,
            props={**{k: v for k, v in props.items() if v}, **_leg_failure(state, acc, {}),
                   "run_url": meta.get("run_url") or props.get("bundle_url", "")},
        )  # fmt: skip
    except Exception as err:  # noqa: BLE001 -- a write error is a retry; the cases dedup
        raise BundleError(f"verdict recount failed: {err!r}", FAILED) from None


def write_vllm(client, db, root, meta, aid, rid, props) -> int:
    """The live vLLM leg's v2 rows: benchmarks + benchmark_runs, then its performance verdict."""
    from .client import tables_present
    from .schema import ARTIFACT_RESULTS, BENCHMARK_RUNS, BENCHMARKS
    from .writer import run_level_bundle_props, upload_row_props

    if not tables_present(
        client, db, tables=(BENCHMARKS, BENCHMARK_RUNS, ARTIFACT_RESULTS)
    ):
        raise BundleError(f"{db} lacks the benchmark tables", FAILED)
    rows = vllm_rows(root, meta)
    if not rows:
        raise BundleError("no vLLM metric extracted from results/")
    perf = meta.get("perf", {})
    try:
        n = vllm.write_benchmarks(
            client,
            db,
            rows,
            rid,
            row_props={
                **upload_row_props(props),
                **run_level_bundle_props(props),
                **vllm.case_props(props),
            },
            append=is_append(props),
        )
        record_verdict(client, db, meta, aid, rid, props, perf.get("state", "passed"),
                       vllm.duration_s(rows),
                       **{k: v for k, v in perf.items() if k.startswith("failure_")})  # fmt: skip
    except Exception as err:  # noqa: BLE001 -- a write error is a retry; the writes dedup
        raise BundleError(f"vLLM write failed: {err!r}", FAILED) from None
    return n


GENERIC_KIND = "benchmarks"


def generic_entries(rows: list) -> list:
    """A benchmarks file's rows in insert_benchmarks' entry shape: every prop is an identity key,
    hashed in sorted order, so two rows differing in any prop are two benchmarks."""
    out = []
    for b in rows:
        props = {k: str(v) for k, v in (b.get("props") or {}).items()}
        out.append({
            "name": b["name"].strip(), "tags": b.get("tags") or [], "backend": b.get("backend", ""),
            "props": props, "disc": props, "disc_keys": tuple(sorted(props)),
            "measurements": {k: [float(x) for x in (v if isinstance(v, list) else [v])]
                             for k, v in b["measurements"].items()},
            "iterations": b.get("iterations", 0), "run_props": b.get("run_props") or {},
        })  # fmt: skip
    return out


def write_generic(client, db, root, meta, aid, rid, props) -> int:
    """Generic benchmark rows (evals, harnesses with no runner format) under the bundle's own
    component, then its verdict: any benchmark tier (offline.BENCHMARK_TIERS),
    the result_kind performance -- a measuring fvt*/svt* leg keeps its tier."""
    from .client import tables_present
    from .schema import ARTIFACT_RESULTS, BENCHMARK_RUNS, BENCHMARKS
    from .writer import (
        benchmarks_already_ingested,
        insert_benchmarks,
        run_level_bundle_props,
        upload_row_props,
    )

    if not tables_present(
        client, db, tables=(BENCHMARKS, BENCHMARK_RUNS, ARTIFACT_RESULTS)
    ):
        raise BundleError(f"{db} lacks the benchmark tables", FAILED)
    component = meta["component"]
    try:
        n = 0
        for path in sorted((root / "results").glob("*.json")):
            # Per file, as a retry after a failed verdict insert must not double the rows.
            if benchmarks_already_ingested(
                client, db, rid, component, GENERIC_KIND, path.name
            ):
                continue
            n += insert_benchmarks(client, db, component, rid, generic_entries(benchmark_entries(path)),
                                   report_kind=GENERIC_KIND, source_file=path.name,
                                   row_props={**upload_row_props(props),
                                              **run_level_bundle_props(props)})  # fmt: skip
        record_verdict(client, db, meta, aid, rid, props, "passed", 0.0)
    except Exception as err:  # noqa: BLE001 -- a write error is a retry; the writes dedup
        raise BundleError(f"benchmarks write failed: {err!r}", FAILED) from None
    return n


def _case(row: dict) -> dict:
    """A test_case_runs row as the writer's case dict: its tags, measurements and result.* props
    ride as the JUnit properties the writer already reads."""
    props = [("tag", t) for t in row.get("tags", [])]
    props += [(f"metric.{k}", v) for k, v in row.get("measurements", {}).items()]
    props += [(k, v) for k, v in row.get("props", {}).items()]
    return {"classname": row.get("classname", ""), "name": row["name"], "status": row["status"],
            "duration_s": row.get("duration_s", 0), "fail_message": row.get("fail_message", ""),
            "properties": props}  # fmt: skip


def _capability_case(row: dict) -> dict:
    """A capability_runs row as the case that declares it: a passed case for a passed verdict, the
    outcome the writer maps to the same status otherwise."""
    outcome = {
        "passed": "passed",
        "failed": "failed",
        "not_implemented": "xfail",
        "undetermined": "error",
    }
    props = [("capability.test_type", row["test_type"]), ("capability.subject", row["subject"]),
             ("capability.name", row["name"]), ("capability.backend", row.get("backend", ""))]  # fmt: skip
    props += [(f"capability.sig.{k}", v) for k, v in row.get("sig", {}).items()]
    props += [("capability.tag", t) for t in row.get("tags", [])]
    props += [(f"capability.prop.{k}", v) for k, v in row.get("props", {}).items()]
    if row.get("arch"):
        props.append(("tag", f"platform__{DerivedId.arch(row['arch'])}"))
    return {"classname": "", "name": f"{row['subject']}/{row['name']}", "status": outcome[row["status"]],
            "duration_s": 0, "fail_message": row.get("fail_reason", ""), "properties": props}  # fmt: skip


def _bench_entry(row: dict) -> dict:
    """A benchmark_runs row as insert_benchmarks' entry. Every prop is identity unless the row
    names a subset, so `identity: []` keys a benchmark by name alone."""
    props = {k: str(v) for k, v in (row.get("props") or {}).items()}
    keys = props if "identity" not in row else {k: props[k] for k in row["identity"]}
    return {"name": row["name"].strip(), "tags": row.get("tags") or [], "backend": row.get("backend", ""),
            "props": props, "disc": keys, "disc_keys": tuple(sorted(keys)),
            "measurements": {k: [float(x) for x in (v if isinstance(v, list) else [v])]
                             for k, v in row["measurements"].items()},
            "iterations": row.get("iterations", 0), "run_props": row.get("run_props") or {}}  # fmt: skip


def write_tables(client, db, root, meta, aid, rid, props) -> dict:
    """results/<table>.json files as rows of those tables, through the same writers a connected
    run uses, then the leg's verdict: the file's own, else one derived from the rows."""
    from .client import tables_present
    from . import schema
    from .tables import load_rows
    from .writer import insert_artifact_result, insert_benchmarks, insert_test_results

    test_type, component = meta["test_type"], meta["component"]
    loaded = dict(load_rows(f) for f in sorted((root / "results").iterdir()))
    needed = {"test_case_runs": (schema.TestCases, schema.TestCaseRuns),
              "capability_runs": (schema.TestCases, schema.TestCaseRuns, schema.Capabilities, schema.CapabilityRuns),
              "benchmark_runs": (schema.Benchmarks, schema.BenchmarkRuns)}  # fmt: skip
    wanted = {t for name in loaded for t in needed.get(name, ())} | {
        schema.ArtifactResults
    }
    if not tables_present(client, db, tables=tuple(wanted)):
        raise BundleError(f"{db} lacks the tables this bundle writes", FAILED)
    out, failed, total = {}, 0, 0
    try:
        if "test_case_runs" in loaded:
            cases = [_case(r) for r in loaded["test_case_runs"]]
            out["test_case_runs"] = insert_test_results(client, db, component, rid, cases, "test_case_runs.json",
                                                         arch=meta["arch"])  # fmt: skip
            failed += sum(c["status"] in ("failed", "error") for c in cases)
            total += len(cases)
        if "benchmark_runs" in loaded:
            out["benchmark_runs"] = insert_benchmarks(
                client, db, component, rid, [_bench_entry(r) for r in loaded["benchmark_runs"]],
                report_kind="tables", source_file="benchmark_runs.json")  # fmt: skip
        if "capability_runs" in loaded:
            cases = [_capability_case(r) for r in loaded["capability_runs"]]
            out["capability_runs"] = insert_test_results(client, db, component, rid, cases, "capability_runs.json",
                                                          arch=meta["arch"])  # fmt: skip
            failed += sum(r["status"] == "failed" for r in loaded["capability_runs"])
            total += len(cases)
        verdict = (loaded.get("artifact_results") or [{}])[0]
        state = verdict.get("state") or ("failed" if failed else "passed")
        insert_artifact_result(
            client, db, artifact_id=aid, run_id=rid, test_type=test_type, state=state, arch=verdict.get("arch") or meta["arch"],
            result_kind=verdict.get("result_kind") or ("performance" if "benchmark_runs" in loaded else ""), duration_s=verdict.get("duration_s", 0.0),
            props={**verdict.get("props", {}), **{k: v for k, v in props.items() if v},
                   "run_url": meta.get("run_url") or props.get("bundle_url", "")},
        )  # fmt: skip
    except Exception as err:  # noqa: BLE001 -- a write error is a retry; the writes dedup
        raise BundleError(f"tables write failed: {err!r}", FAILED) from None
    return out


def write_sendnn(client, db, root, meta, aid, rid, props) -> int:
    """report_sendnn.txt as benchmark_runs on torch-spyre's own benchmark ids, then the verdict."""
    from .client import tables_present
    from .schema import ARTIFACT_RESULTS, BENCHMARK_RUNS, BENCHMARKS
    from .writer import upload_row_props

    if not tables_present(
        client, db, tables=(BENCHMARKS, BENCHMARK_RUNS, ARTIFACT_RESULTS)
    ):
        raise BundleError(f"{db} lacks the benchmark tables", FAILED)
    run_props = {"platform": meta["arch"]}
    if meta.get("started_at"):
        run_props["run_utc"] = sendnn.run_utc(meta["started_at"])
    reports = sorted((root / "results").glob("*.txt"))
    # Judged on what parses, not on what is written: a retry after a failed verdict insert
    # writes nothing new, since the benchmark rows are already in.
    if not any(sendnn.parse(p) for p in reports):
        raise BundleError("no sendnn metric parsed from results/")
    try:
        row_props = upload_row_props(props)
        n = sum(sendnn.write(client, db, rid, p, run_props, row_props) for p in reports)
        record_verdict(client, db, meta, aid, rid, props, "passed", 0.0)
    except Exception as err:  # noqa: BLE001 -- a write error is a retry; the writes dedup
        raise BundleError(f"sendnn write failed: {err!r}", FAILED) from None
    return n
