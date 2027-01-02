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

"""bench / bench-definitions / bench-qualification / bench-invalidation bundles through the real offline
sealer and the real ingest, against schema 10-84 on chdb."""

import json
import types
import uuid

import pytest
import regex as re
from spyre_clickhouse_ingest import bench_bundle, bundle, client as client_mod, offline
from spyre_clickhouse_ingest.apply_schema import SCHEMA_DIR, SchemaApplier
from spyre_clickhouse_ingest.identity import RunId

session = pytest.importorskip("chdb.session")

FILES = (
    "10-functional-tests", "20-artifacts", "30-benchmarks", "49-result-uploads", "50-artifact-views",
    "60-benchmark-views", "81-bench-environments", "82-run-placements", "83-result-invalidations", "84-bench-views",
)  # fmt: skip
AID = "93c0abb3-ed25-5934-b811-31b6c149ba47"
ENV = "eeeeeeee-0000-5000-8000-000000000001"
RUN = "4b2b2c4e-1a7e-5c8e-9d2f-0a1b2c3d4e5f"
NODE = "n-01"
DEVICE = ("node", "serial", "pci", "firmware", "link")


class Chdb:
    """A chdb session behind the clickhouse_connect calls the writers make. chdb shares one engine across sessions
    and tests, so every table and view of the schema files is dropped before and after each test."""

    def __init__(self):
        self.s = session.Session()
        statements = [
            st
            for name in FILES
            for st in SchemaApplier.statements((SCHEMA_DIR / f"{name}.sql").read_text())
        ]
        self.objects = [
            (m.group(1), m.group(2))
            for st in statements
            if (
                m := re.match(
                    r"\s*CREATE\s+(TABLE|VIEW|MATERIALIZED VIEW)\s+IF NOT EXISTS\s+(\w+)",
                    st,
                )
            )
        ]
        self.name = "default"
        self.drop()
        for st in statements:
            self.s.query(st)
        self.s.query(
            "INSERT INTO artifacts (artifact_id, component, kind, artifact_name, arch, origin, props) VALUES "
            f"('{AID}', 'comp', 'image', 'img', 'x86_64', 'upstream', map())"
        )

    def drop(self):
        for kind, name in reversed(self.objects):
            self.s.query(
                f"DROP {'VIEW' if 'VIEW' in kind else 'TABLE'} IF EXISTS {name}"
            )

    @staticmethod
    def lit(v):
        if isinstance(v, (list, tuple)):
            return "[" + ",".join(Chdb.lit(x) for x in v) + "]"
        if isinstance(v, (int, float)):
            return repr(v)
        return "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'"

    def sql(self, sql, parameters):
        return re.sub(
            r"\{(\w+):[\w()]+\}", lambda m: self.lit(parameters[m.group(1)]), sql
        )

    def query(self, sql, parameters=None, **kw):
        out = self.s.query(self.sql(sql, parameters or {}), "JSONCompact").data()
        out = out.decode() if isinstance(out, bytes) else out
        rows = json.loads(out)["data"] if out.strip() else []
        return types.SimpleNamespace(result_rows=[tuple(r) for r in rows])

    def command(self, sql, parameters=None, **kw):
        sql = self.sql(sql, parameters or {})
        if sql.lstrip().upper().startswith("EXISTS"):
            return int(self.s.query(sql, "TabSeparated").data().strip() or 0)
        self.s.query(sql)

    def insert(self, table, rows, column_names=None, database=None, **kw):
        def val(v):
            if hasattr(v, "isoformat"):
                return v.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            if isinstance(v, list):
                return [dict(zip(DEVICE, x)) if isinstance(x, tuple) else x for x in v]
            return v

        body = "\n".join(
            json.dumps({c: val(v) for c, v in zip(column_names, r)}) for r in rows
        )
        self.s.query(f"INSERT INTO {table} FORMAT JSONEachRow\n{body}")

    def set_client_setting(self, *a):
        pass

    def rows(self, sql):
        return self.query(sql).result_rows


@pytest.fixture
def db(monkeypatch):
    d = Chdb()
    monkeypatch.setattr(client_mod.ClickHouse, "connect", staticmethod(lambda **k: d))
    monkeypatch.setattr(
        client_mod.ClickHouseEnv, "target_database", staticmethod(lambda: d.name)
    )
    monkeypatch.setattr(client_mod, "tables_present", lambda *a, **k: True)
    found = types.SimpleNamespace(artifact_id=AID, arch="x86_64", component="comp")
    monkeypatch.setattr(
        bundle, "resolve_artifact", lambda *a, **k: (found, "artifact_id")
    )
    yield d
    d.drop()


def result(
    name="decode", samples=((10.0, 11.0), (12.0,), (10.5,)), placement=None, **over
):
    """An engine-shaped Result, run.trust included as the engine writes it."""
    reps = [
        {"run.repeat": i + 1, "status": "ok", "samples": {"latency_ms": list(s)}, "props": {"cache": "warm"},
         "placement": placement or {"nodes": [NODE], "devices": [{"node": NODE, "serial": f"SN{i}", "pci": "0000:1d:00.0"}]},
         "clean": {"exclusive": "observed"}, "started_at": f"2026-11-16T10:0{i}:00Z"}
        for i, s in enumerate(samples)
    ]  # fmt: skip
    status = {
        "case": {"component": "comp", "name": name, "tags": ["Nightly"], "disc": {"batch": "4"}, "props": {"model": "m"}},
        "subject": {"artifact_id": AID},
        "environment": {"env_id": ENV, "fingerprint_version": 1, "fingerprint": {"env.fp.kernel": "6.1"},
                        "labels": {"env.label.node.class": "std"}},
        "repeats": reps,
        "run_props": {"run.purpose": "nightly", "run.validity": "valid", "run.trust": "internal"},
    }  # fmt: skip
    status.update(over)
    return {
        "apiVersion": "bench/v1alpha1",
        "kind": "Result",
        "metadata": {"name": f"{RUN}.{name}"},
        "status": status,
    }


def run_dir(tmp_path, *results, name="run"):
    root = tmp_path / name
    for r in results:
        d = root / "cases" / r["metadata"]["name"]
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(r))
    return root


def seal(tmp_path, src, out="b.tgz", *extra):
    args = offline.parser().parse_args(["--offline", "--bench-dir", str(src), "--arch", "x86_64",
                                         "--out", str(tmp_path / out), *extra])  # fmt: skip
    return offline.write(args)


def ingest(path, trust="", dry_run=False, **over):
    args = types.SimpleNamespace(from_bundle=str(path), trusted_job_prefix=[], expect_key="", bundle_prop=[],
                                 dry_run=dry_run, uploader="alice", bundle_url="", channel_trust=trust,
                                 append_to_run=False, strict=False)  # fmt: skip
    args.__dict__.update(over)
    with offline.opened(path) as root:
        return bundle._ingest(root, args)


@pytest.mark.parametrize("tier", offline.BENCHMARK_TEST_TYPES)
def test_a_bench_bundle_seals_at_every_benchmark_tier(tmp_path, tier):
    """Its own two tiers included: spyre-bench's timing and score legs are what `bench` is for, so
    refusing to seal them was the last thing stopping a leg from labelling its upload honestly."""
    out = seal(
        tmp_path, run_dir(tmp_path, result()), f"{tier}.tgz", "--trigger-type", tier
    )
    with offline.opened(out) as root:
        meta = offline.check(root)
    assert (meta["kind"], meta["test_type"]) == ("bench", tier)


def test_sealing_drops_the_engines_trust_claim_and_keys_the_run_by_the_engine_run(
    tmp_path, capsys
):
    out = seal(tmp_path, run_dir(tmp_path, result()))
    assert "run.trust" in capsys.readouterr().err
    with offline.opened(out) as root:
        meta = offline.check(root)
        assert (meta["kind"], meta["artifact_id"], meta["run_key"]) == (
            "bench",
            AID,
            f"manual:spyre-bench:{RUN}",
        )
        assert "run.trust" not in json.dumps(
            [p.read_text() for p in (root / "results").iterdir()]
        )


def test_a_bundle_that_carries_a_channel_key_is_refused(tmp_path):
    out = seal(tmp_path, run_dir(tmp_path, result()))
    with offline.opened(out) as root:
        f = next((root / "results").iterdir())
        data = json.loads(f.read_text())
        data["status"]["repeats"][0]["props"]["run.channel"] = "ci"
        f.write_text(json.dumps(data))
        meta = json.loads((root / "bundle.json").read_text())
        meta["files"] = [
            {"path": p, "sha256": offline.sha256(root / p)}
            for p in offline.bundle_files(root)
        ]
        (root / "bundle.json").write_text(json.dumps(meta))
        with pytest.raises(offline.BundleError, match="run.channel"):
            offline.check(root)


@pytest.mark.parametrize("edit,problem", [
    (lambda r: r["status"]["repeats"].clear(), "at least one repeat"),
    (lambda r: r["status"]["repeats"][0]["samples"].update(latency_ms=[float("nan")]), "finite"),
    (lambda r: r["status"]["repeats"].append(dict(r["status"]["repeats"][0])), "appears twice"),
    (lambda r: r["status"]["subject"].update(artifact_id="x"), "artifact_id"),
    (lambda r: r["status"]["environment"].update(env_id="x"), "env_id"),
])  # fmt: skip
def test_a_bad_result_is_refused(tmp_path, edit, problem):
    r = result()
    edit(r)
    with pytest.raises(offline.BundleError, match=problem):
        seal(tmp_path, run_dir(tmp_path, r))


def test_two_results_for_one_case_are_refused(tmp_path):
    a, b = result(), result()
    b["metadata"]["name"] += "-2"
    with pytest.raises(offline.BundleError, match="same case"):
        seal(tmp_path, run_dir(tmp_path, a, b))


def test_ingest_writes_every_table_derives_trust_and_is_idempotent(tmp_path, db):
    out = seal(tmp_path, run_dir(tmp_path, result(), result("prefill")))
    dry = ingest(out, dry_run=True)
    assert (dry["status"], dry["repeats"], dry["trust"]) == (
        "would-ingest",
        6,
        "external",
    )
    assert db.rows("SELECT count() FROM benchmark_runs") == [(0,)]
    rep = ingest(out)
    assert (
        rep["status"],
        rep["benchmark_runs"],
        rep["new_benchmarks"],
        rep["new_environments"],
    ) == ("ingested", 6, 2, 1)
    assert db.rows("SELECT count() FROM benchmarks") == [(2,)]
    assert db.rows("SELECT count() FROM environment_fingerprints") == [(1,)]
    assert db.rows("SELECT count() FROM run_placements") == [
        (3,)
    ]  # one per repeat number across both cases
    props = db.rows(
        "SELECT props['run.trust'], props['run.repeat'], props['env.id'] FROM benchmark_runs ORDER BY props['run.repeat'] LIMIT 1"
    )
    assert props == [("external", "1", ENV)]
    verdict = db.rows(
        "SELECT state, result_kind, test_type, props['run.trust'], props['bundle_kind'] FROM artifact_results"
    )
    assert verdict == [("passed", "performance", "perf", "external", "bench")]
    assert ingest(out)["status"] == "duplicate"
    again = seal(
        tmp_path,
        run_dir(tmp_path, result(), result("prefill"), name="again"),
        "again.tgz",
    )
    assert (
        offline.report(again)["content_sha256"] == offline.report(out)["content_sha256"]
    )
    assert ingest(again)["status"] == "duplicate"
    assert db.rows("SELECT count() FROM benchmark_runs") == [(6,)]


def test_an_environment_with_no_fingerprint_keys_is_named_in_the_report(tmp_path, db):
    """env_id is the fingerprint map's own hash, so a probe that read nothing hands every host the
    one id. The rows still land -- placement references them, and a leg must not lose its numbers to
    a dead probe -- but an ingest that says nothing lets that shared id pass for an identified host."""
    bare = result()
    bare["status"]["environment"]["fingerprint"] = {}
    out = seal(tmp_path, run_dir(tmp_path, bare))
    dry = ingest(out, dry_run=True)
    assert "no fingerprint keys" in dry["empty_fingerprints"]
    assert ENV in dry["empty_fingerprints"], "the report does not name the environment"
    rep = ingest(out)
    assert "naming no host" in rep["empty_fingerprints"]
    assert db.rows("SELECT count() FROM environment_fingerprints") == [(1,)]
    assert db.rows("SELECT count() FROM benchmark_runs") == [(3,)]


def test_a_recorded_fingerprint_is_not_reported_as_empty(tmp_path, db):
    out = seal(tmp_path, run_dir(tmp_path, result()))
    assert "empty_fingerprints" not in ingest(out, dry_run=True)
    assert "empty_fingerprints" not in ingest(out)


def test_a_measuring_svt_leg_is_performance_at_its_own_tier(tmp_path, db):
    """torch-spyre#7437: an SVT suite that measures keeps test_type 'svt' on a performance
    verdict, and v_benchmark_results_enriched reports its rows under that tier -- so a reader
    can tell SVT performance from a vLLM perf run instead of seeing one perf class."""
    out = seal(
        tmp_path, run_dir(tmp_path, result()), "svt.tgz", "--trigger-type", "svt"
    )
    assert ingest(out)["status"] == "ingested"
    assert db.rows("SELECT result_kind, test_type FROM artifact_results") == [
        ("performance", "svt")
    ]
    assert db.rows("SELECT DISTINCT test_type FROM v_benchmark_results_enriched") == [
        ("svt",)
    ]
    # The perf class is untouched: nothing of this run is recorded at the perf tier.
    assert db.rows("SELECT count() FROM artifact_results WHERE test_type = 'perf'") == [
        (0,)
    ]


def test_a_repeat_with_other_content_is_refused_and_new_repeats_are_added(tmp_path, db):
    ingest(seal(tmp_path, run_dir(tmp_path, result())))
    changed = seal(
        tmp_path,
        run_dir(tmp_path, result(samples=((99.0,), (12.0,), (10.5,))), name="r2"),
        "c.tgz",
    )
    with pytest.raises(offline.BundleError, match="different content"):
        ingest(changed)
    more = seal(
        tmp_path,
        run_dir(
            tmp_path,
            result(samples=((10.0, 11.0), (12.0,), (10.5,), (10.7,))),
            name="r3",
        ),
        "m.tgz",
    )
    rep = ingest(more)
    assert (rep["status"], rep["new_repeats"], rep["existing_repeats"]) == (
        "ingested",
        1,
        3,
    )
    assert db.rows("SELECT count() FROM benchmark_runs") == [(4,)]
    assert db.rows("SELECT count() FROM run_placements") == [(4,)]
    newest = "SELECT props['repeats'] FROM artifact_results ORDER BY ts DESC, audit_timestamp DESC LIMIT 1"
    assert db.rows(newest) == [
        ("4",)
    ]  # the verdict over the whole run supersedes the first


def test_a_lower_trust_channel_downgrades_claims(tmp_path, db):
    out = seal(tmp_path, run_dir(tmp_path, result()), "b.tgz", "--seal-trust", "lab")
    ingest(out, trust="lab")
    row = db.rows(
        "SELECT props['run.trust'], props['run.purpose'], props['claim.run.purpose'], props['run.validity'], props['claim.run.validity'] FROM benchmark_runs LIMIT 1"
    )
    assert row == [("lab", "on-demand", "nightly", "unknown", "valid")]
    assert db.rows(
        "SELECT clean['exclusive'], clean['claim.exclusive'], props['placement.source'] FROM run_placements LIMIT 1"
    ) == [("unknown", "observed", "self_reported")]
    assert db.rows("SELECT labels FROM environment_fingerprints") == [
        ({"env.label.origin": "lab"},)
    ]


def test_a_ci_channel_keeps_purpose_validity_labels_and_clean_claims(tmp_path, db):
    ingest(
        seal(tmp_path, run_dir(tmp_path, result()), "b.tgz", "--seal-trust", "none"),
        trust="ci",
    )
    row = db.rows(
        "SELECT props['run.trust'], props['run.purpose'], props['run.validity'], props['claim.run.purpose'] FROM benchmark_runs LIMIT 1"
    )
    assert row == [("ci", "nightly", "valid", "")]
    assert db.rows(
        "SELECT clean['exclusive'], props['placement.source'] FROM run_placements LIMIT 1"
    ) == [("observed", "probe")]
    assert db.rows("SELECT labels FROM environment_fingerprints") == [
        ({"env.label.node.class": "std"},)
    ]


def test_a_ci_bundle_files_its_rows_in_the_workflow_series(tmp_path, db):
    src = run_dir(tmp_path, result(), result("prefill"))
    ci = seal(
        tmp_path,
        src,
        "ci.tgz",
        "--seal-trust",
        "none",
        "--workflow",
        "jenkins-comp-bench-s390x",
    )
    ingest(ci, trust="ci")
    assert db.rows(
        "SELECT DISTINCT extract(props['source_file'], '^([^/]+)/') FROM benchmark_runs"
    ) == [("jenkins-comp-bench-s390x",)]


def test_a_lower_channel_cannot_name_a_series(tmp_path, db):
    src = run_dir(tmp_path, result())
    ingest(
        seal(tmp_path, src, "lab.tgz", "--workflow", "jenkins-comp-bench-s390x"),
        trust="lab",
    )
    assert db.rows(
        "SELECT DISTINCT extract(props['source_file'], '^([^/]+)/') FROM benchmark_runs"
    ) == [("",)]


def test_a_connected_results_run_ingests_a_bench_dir_as_the_channel_says(
    tmp_path, db, capsys
):
    from spyre_clickhouse_ingest.__main__ import main as cli

    src = run_dir(tmp_path, result())
    common = ["results", "--bench-dir", str(src), "--arch", "x86_64", "--trigger-type", "perf",
              "--workflow", "jenkins-comp-bench-s390x", "--run-url", "https://ci/run/1"]  # fmt: skip
    assert cli([*common, "--channel-trust", "ci"]) == 0
    assert db.rows(
        "SELECT DISTINCT props['run.trust'], extract(props['source_file'], '^([^/]+)/') FROM benchmark_runs"
    ) == [("ci", "jenkins-comp-bench-s390x")]
    assert cli(common) == 0
    assert "duplicate" in capsys.readouterr().out


def test_a_legacy_workflow_name_with_spaces_is_a_series_and_none_is_the_unprefixed_one(
    tmp_path, db
):
    src = run_dir(tmp_path, result())
    ingest(
        seal(
            tmp_path,
            src,
            "a.tgz",
            "--seal-trust",
            "none",
            "--workflow",
            "Perf Suite (nightly)",
        ),
        trust="ci",
    )
    assert db.rows(
        "SELECT DISTINCT extract(props['source_file'], '^([^/]+)/') FROM benchmark_runs"
    ) == [("Perf Suite (nightly)",)]
    src2 = run_dir(tmp_path, result("other"), name="run2")
    ingest(seal(tmp_path, src2, "b.tgz", "--seal-trust", "none"), trust="ci")
    assert db.rows(
        "SELECT DISTINCT extract(props['source_file'], '^([^/]+)/') FROM benchmark_runs WHERE position(props['source_file'], 'other') > 0"
    ) == [("",)]


@pytest.mark.parametrize("bad", [5, ["a"], "a/b", "a\nb", "x" * 129, "a\ud800"])
def test_a_malformed_workflow_is_a_rejection_for_ci_and_ignored_below(bad):
    with pytest.raises(offline.BundleError, match="workflow"):
        bench_bundle.series_prefix({"workflow": bad}, "ci")
    assert bench_bundle.series_prefix({"workflow": bad}, "lab") == ""


def test_a_series_name_with_a_slash_is_refused_for_a_ci_channel(tmp_path, db):
    src = run_dir(tmp_path, result())
    out = seal(tmp_path, src, "bad.tgz", "--seal-trust", "none", "--workflow", "a/b")
    with pytest.raises(offline.BundleError, match="series name"):
        ingest(out, trust="ci")


def test_the_sealed_bundles_own_label_can_only_lower_the_channel(tmp_path, db):
    ingest(
        seal(tmp_path, run_dir(tmp_path, result()), "l.tgz", "--seal-trust", "lab"),
        trust="ci",
    )
    assert db.rows("SELECT DISTINCT props['run.trust'] FROM benchmark_runs") == [
        ("lab",)
    ]


def test_a_retracted_bench_upload_leaves_the_readers(tmp_path, db):
    rep = ingest(seal(tmp_path, run_dir(tmp_path, result())))
    uid = "01a13151-2096-79bf-bd9c-311b8c8bc729"
    row = {"upload_id": uid, "state": "published", "actor": "alice", "artifact_id": AID, "run_id": rep["run_id"],
           "format": "bench", "result_kind": "performance", "test_type": "perf", "arch": "x86_64", "filename": "b.tgz",
           "size_bytes": 1, "content_sha256": "c", "bundle_url": "u", "ts": "2026-11-16 10:00:00.000"}  # fmt: skip
    db.s.query("INSERT INTO result_uploads FORMAT JSONEachRow\n" + json.dumps(row))
    assert db.rows("SELECT count() FROM v_invalidated_runs") == [(0,)]
    db.s.query(
        "INSERT INTO result_uploads FORMAT JSONEachRow\n"
        + json.dumps({**row, "state": "retracted", "ts": "2026-11-16 11:00:00.000"})
    )
    assert db.rows("SELECT run_id, reason_code FROM v_invalidated_runs") == [
        (rep["run_id"], "retracted_upload")
    ]


def admin_bundle(tmp_path, kind, payload, name="a.tgz"):
    f = tmp_path / f"{kind}.json"
    f.write_text(json.dumps(payload))
    args = offline.parser().parse_args(
        [
            "--offline",
            "--kind",
            kind,
            "--records-file",
            str(f),
            "--out",
            str(tmp_path / name),
        ]
    )
    return offline.write(args)


DEFS = {"source": {"repo": "r", "ref": "main"}, "records": [
    {"kind": "Environment", "name": "std", "spec_digest": "sha256:aa", "spec": {"labels": {"env.label.node.class": "std"}, "devices": {"n": 4}}},
    {"kind": "NodeClass", "name": "std", "spec_digest": "sha256:bb", "spec": {"host_profile": {"cpus": "192"}}}]}  # fmt: skip


def test_definitions_need_a_ci_channel_and_are_keyed_by_name_and_digest(tmp_path, db):
    out = admin_bundle(tmp_path, "bench-definitions", DEFS)
    assert "trust" not in json.loads(
        offline.opened(out).__enter__().joinpath("bundle.json").read_text()
    )
    for trust in ("", "lab", "external"):
        with pytest.raises(offline.BundleError, match="trust ci"):
            ingest(out, trust=trust)
    assert ingest(out, trust="ci", dry_run=True)["new_records"] == 2
    assert ingest(out, trust="ci")["status"] == "ingested"
    assert ingest(out, trust="ci")["status"] == "duplicate"
    assert db.rows("SELECT name, spec_digest FROM v_environments") == [
        ("std", "sha256:aa")
    ]


def test_a_catalog_kind_without_a_table_is_refused_at_seal(tmp_path):
    bad = {"records": [{"kind": "Benchmark", "name": "x", "spec_digest": "d"}]}
    with pytest.raises(offline.BundleError, match="only Environment, NodeClass"):
        admin_bundle(tmp_path, "bench-definitions", bad)


def qual(outcome="pass", limit=5.0, node=NODE, metric="latency_ms"):
    return {"records": [{"node": node, "env_id": ENV, "probe": "canary", "outcome": outcome, "metric": metric, "cv_pct": 0.1,
                         "limit_pct": limit, "evidence_run_id": rid(), "qualified_at": "2026-11-16T12:00:00Z",
                         "expires_at": "2026-11-23T12:00:00Z"}]}  # fmt: skip


RUN_ID = [""]  # the evidence run, set by the test that ingests it


def rid():
    return RUN_ID[0]


def test_a_qualification_recomputes_the_cv_from_the_evidence_run_and_refuses_an_unsupported_pass(
    tmp_path, db
):
    ev = ingest(
        seal(
            tmp_path,
            run_dir(tmp_path, result(samples=((10.0,), (10.1,), (9.9,)))),
            "b.tgz",
            "--seal-trust",
            "none",
        ),
        trust="ci",
    )
    RUN_ID[0] = ev["run_id"]
    ok = admin_bundle(tmp_path, "bench-qualification", qual(limit=5.0))
    assert ingest(ok, trust="ci")["status"] == "ingested"
    row = db.rows(
        "SELECT outcome, repeats, round(cv_pct, 2), props['claimed_cv_pct'], props['run.trust'] FROM environment_qualifications"
    )
    assert row == [("pass", 3, 1.0, "0.1", "ci")]
    tight = admin_bundle(
        tmp_path,
        "bench-qualification",
        {
            "records": [
                {
                    **qual(limit=0.5)["records"][0],
                    "qualified_at": "2026-11-16T13:00:00Z",
                }
            ]
        },
        "t.tgz",
    )
    with pytest.raises(offline.BundleError, match="within it"):
        ingest(tight, trust="ci")
    elsewhere = admin_bundle(
        tmp_path, "bench-qualification", qual(node="other"), "e.tgz"
    )
    with pytest.raises(offline.BundleError, match="not placed on other"):
        ingest(elsewhere, trust="ci")


def test_a_qualification_from_a_non_ci_run_is_refused(tmp_path, db):
    ev = ingest(seal(tmp_path, run_dir(tmp_path, result())), trust="lab")
    RUN_ID[0] = ev["run_id"]
    with pytest.raises(offline.BundleError, match="not a CI-trusted"):
        ingest(admin_bundle(tmp_path, "bench-qualification", qual()), trust="ci")


def event(state="invalidated", iid="018f0000-0000-7000-8000-000000000001", **scope):
    return {"events": [{"invalidation_id": iid, "scope_kind": "node", "scope": scope or {"node": NODE}, "state": state,
                        "reason_code": "faulty_hardware", "reason": "r"}]}  # fmt: skip


def test_admin_bundles_cannot_be_uploaded(tmp_path):
    out = admin_bundle(tmp_path, "bench-definitions", DEFS)
    with pytest.raises(offline.BundleError, match="ingested by its CI job"):
        offline.upload(
            out,
            types.SimpleNamespace(
                base_url="http://x",
                repo="r",
                token="t",
                root="{arch}",
                inbox="inbox",
                as_folder=False,
                wait=0,
            ),
        )


def test_a_qualification_without_a_metric_uses_the_evidence_runs_only_metric(
    tmp_path, db
):
    ev = ingest(
        seal(
            tmp_path,
            run_dir(tmp_path, result(samples=((10.0,), (10.1,), (9.9,)))),
            "b.tgz",
            "--seal-trust",
            "none",
        ),
        trust="ci",
    )
    RUN_ID[0] = ev["run_id"]
    record = {k: v for k, v in qual()["records"][0].items() if k != "metric"}
    assert (
        ingest(
            admin_bundle(tmp_path, "bench-qualification", {"records": [record]}),
            trust="ci",
        )["status"]
        == "ingested"
    )
    assert db.rows(
        "SELECT repeats, round(cv_pct, 2) FROM environment_qualifications"
    ) == [(3, 1.0)]


def placement(run_id, **update):
    return {"updates": [{"run_id": run_id, **update}]}


def test_a_ci_placement_update_sets_the_clean_decision_over_the_provisional_one(
    tmp_path, db
):
    ev = ingest(
        seal(tmp_path, run_dir(tmp_path, result()), "b.tgz", "--seal-trust", "none"),
        trust="ci",
    )
    clean = {"exclusive": "enforced", "co_tenants": "0/0", "lease": "L1", "node": NODE}
    out = admin_bundle(
        tmp_path, "bench-placement", placement(ev["run_id"], clean=clean)
    )
    for trust in ("", "lab", "external"):
        with pytest.raises(offline.BundleError, match="trust ci"):
            ingest(out, trust=trust)
    assert ingest(out, trust="ci", dry_run=True)["new_records"] == 3
    assert ingest(out, trust="ci")["status"] == "ingested"
    assert ingest(out, trust="ci")["status"] == "duplicate"
    row = "SELECT repeat, clean['exclusive'], clean['lease'], nodes FROM v_run_placements_effective ORDER BY repeat"
    assert db.rows(row) == [(n, "enforced", "L1", [NODE]) for n in (1, 2, 3)]
    assert db.rows(
        "SELECT count() FROM run_placements WHERE props['placement.source'] = 'ci_update'"
    ) == [(3,)]
    only = admin_bundle(
        tmp_path,
        "bench-placement",
        placement(ev["run_id"], repeats=[2], clean={"exclusive": "unknown"}),
        "o.tgz",
    )
    assert ingest(only, trust="ci")["new_records"] == 1
    assert db.rows(
        "SELECT repeat, clean['exclusive'] FROM v_run_placements_effective ORDER BY repeat"
    ) == [(1, "enforced"), (2, "unknown"), (3, "enforced")]


def test_a_placement_update_can_replace_devices_and_needs_an_existing_run(tmp_path, db):
    ev = ingest(
        seal(tmp_path, run_dir(tmp_path, result()), "b.tgz", "--seal-trust", "none"),
        trust="ci",
    )
    devs = [{"node": NODE, "serial": "SN-A", "pci": "0000:1d:00.0"}]
    out = admin_bundle(
        tmp_path, "bench-placement", placement(ev["run_id"], devices=devs, repeats=[1])
    )
    ingest(out, trust="ci")
    assert db.rows(
        "SELECT arrayMap(d -> d.serial, devices) FROM v_run_placements_effective WHERE repeat = 1"
    ) == [(["SN-A"],)]
    with pytest.raises(offline.BundleError, match="no placement rows"):
        ingest(
            admin_bundle(
                tmp_path,
                "bench-placement",
                placement(str(uuid.uuid4()), clean={"exclusive": "enforced"}),
                "n.tgz",
            ),
            trust="ci",
        )
    with pytest.raises(offline.BundleError, match="repeat\\(s\\) \\[9\\]"):
        ingest(
            admin_bundle(
                tmp_path,
                "bench-placement",
                placement(ev["run_id"], repeats=[9], clean={"a": "b"}),
                "m.tgz",
            ),
            trust="ci",
        )


@pytest.mark.parametrize("update,problem", [
    ({"run_id": "x", "clean": {"a": "b"}}, "run_id is a UUID"),
    ({"run_id": RUN, "repeats": []}, "non-empty list"),
    ({"run_id": RUN}, "nothing to update"),
    ({"run_id": RUN, "clean": {"run.trust": "ci"}}, "run.trust"),
])  # fmt: skip
def test_a_bad_placement_update_is_refused_at_seal(tmp_path, update, problem):
    with pytest.raises(offline.BundleError, match=problem):
        admin_bundle(tmp_path, "bench-placement", {"updates": [update]})


def test_per_repeat_props_cannot_skip_the_downgrade(tmp_path, db):
    r = result()
    r["status"]["repeats"][0]["props"] = {
        "run.purpose": "official",
        "run.validity": "valid",
    }
    ingest(
        seal(tmp_path, run_dir(tmp_path, r), "b.tgz", "--seal-trust", "lab"),
        trust="lab",
    )
    row = "SELECT props['run.purpose'], props['run.validity'], props['claim.run.purpose'] FROM benchmark_runs WHERE props['run.repeat'] = '1'"
    assert db.rows(row) == [("on-demand", "unknown", "official")]


def test_two_cases_that_share_one_id_are_refused_at_ingest(tmp_path, db):
    b = result()
    b["status"]["case"]["disc"] = {"batch": "4", "x": "Foo"}
    c = result()
    c["status"]["case"]["disc"] = {"batch": "4", "x": "foo"}
    c["status"]["case"]["disc_keys"] = ["batch"]
    b["status"]["case"]["disc_keys"] = ["batch"]
    b["metadata"]["name"] += "-b"
    out = seal(tmp_path, run_dir(tmp_path, b, c), "b.tgz")
    with pytest.raises(offline.BundleError, match="two cases share one id"):
        ingest(out)


def test_ci_describes_an_environment_a_lower_channel_registered_first(tmp_path, db):
    ingest(
        seal(tmp_path, run_dir(tmp_path, result()), "b.tgz", "--seal-trust", "none"),
        trust="external",
    )
    assert db.rows("SELECT labels FROM v_environment_fingerprints") == [
        ({"env.label.origin": "external"},)
    ]
    ci = result()
    ci["metadata"]["name"] = f"{RUN[:-1]}0.decode"
    rep = ingest(
        seal(
            tmp_path, run_dir(tmp_path, ci, name="ci"), "c.tgz", "--seal-trust", "none"
        ),
        trust="ci",
    )
    assert rep["new_environments"] == 1
    assert db.rows("SELECT labels FROM v_environment_fingerprints") == [
        ({"env.label.node.class": "std"},)
    ]


def test_a_lower_channel_cannot_add_repeats_to_a_higher_trust_run(tmp_path, db):
    ingest(
        seal(tmp_path, run_dir(tmp_path, result()), "b.tgz", "--seal-trust", "none"),
        trust="ci",
    )
    more = result(samples=((10.0, 11.0), (12.0,), (10.5,), (10.7,)))
    out = seal(
        tmp_path, run_dir(tmp_path, more, name="m"), "m.tgz", "--seal-trust", "none"
    )
    with pytest.raises(offline.BundleError, match="cannot add repeats"):
        ingest(out, trust="external")
    assert ingest(out, trust="ci")["new_repeats"] == 1


def test_a_lower_channel_with_no_purpose_is_not_baseline_eligible(tmp_path, db):
    r = result()
    r["status"]["run_props"] = {}
    ingest(seal(tmp_path, run_dir(tmp_path, r)), trust="external")
    row = (
        "SELECT props['run.purpose'], props['run.validity'] FROM benchmark_runs LIMIT 1"
    )
    assert db.rows(row) == [("external", "unknown")]


def test_a_lower_channel_cannot_outrank_ci_with_a_high_fingerprint_version(
    tmp_path, db
):
    low = result()
    low["status"]["environment"]["fingerprint_version"] = 65535
    low["status"]["environment"]["fingerprint"] = {"env.fp.kernel": "EVIL"}
    ingest(
        seal(tmp_path, run_dir(tmp_path, low), "l.tgz", "--seal-trust", "none"),
        trust="external",
    )
    ci = result()
    ci["metadata"]["name"] = f"{RUN[:-1]}0.decode"
    ingest(
        seal(
            tmp_path, run_dir(tmp_path, ci, name="ci"), "c.tgz", "--seal-trust", "none"
        ),
        trust="ci",
    )
    assert db.rows(
        "SELECT fingerprint['env.fp.kernel'] FROM v_environment_fingerprints"
    ) == [("6.1",)]


def test_an_admin_bundle_is_refused_when_it_arrives_through_an_inbox(tmp_path, db):
    out = admin_bundle(tmp_path, "bench-definitions", DEFS)
    with pytest.raises(offline.BundleError, match="is not its artifact_id"):
        ingest(out, trust="ci", expect_key="whatever")


def test_a_new_case_with_no_ok_repeat_updates_the_verdict(tmp_path, db):
    ingest(seal(tmp_path, run_dir(tmp_path, result())))
    both = result("prefill")
    both["status"]["repeats"] = [
        {
            "run.repeat": 1,
            "status": "failed",
            "samples": {},
            "placement": {"nodes": [NODE]},
        }
    ]
    out = seal(tmp_path, run_dir(tmp_path, result(), both, name="two"), "t.tgz")
    assert ingest(out)["status"] == "ingested"
    newest = "SELECT state FROM artifact_results ORDER BY ts DESC, audit_timestamp DESC LIMIT 1"
    assert db.rows(newest) == [("failed",)]


def test_a_failed_repeat_does_not_make_every_resend_new(tmp_path, db):
    r = result()
    r["status"]["repeats"].append(
        {
            "run.repeat": 9,
            "status": "failed",
            "samples": {},
            "placement": {"nodes": [NODE]},
        }
    )
    out = seal(tmp_path, run_dir(tmp_path, r))
    assert ingest(out)["status"] == "ingested"
    assert ingest(out)["status"] == "duplicate"
    assert ingest(out, dry_run=True)["status"] == "duplicate"


def test_a_pass_needs_enough_repeats_in_the_same_environment(tmp_path, db):
    ev = ingest(
        seal(
            tmp_path,
            run_dir(tmp_path, result(samples=((10.0,), (10.1,)))),
            "b.tgz",
            "--seal-trust",
            "none",
        ),
        trust="ci",
    )
    RUN_ID[0] = ev["run_id"]
    with pytest.raises(offline.BundleError, match="at least 3 repeats"):
        ingest(admin_bundle(tmp_path, "bench-qualification", qual()), trust="ci")
    other = {
        "records": [
            {**qual()["records"][0], "env_id": "eeeeeeee-0000-5000-8000-000000000002"}
        ]
    }
    with pytest.raises(offline.BundleError, match="another environment"):
        ingest(
            admin_bundle(tmp_path, "bench-qualification", other, "o.tgz"), trust="ci"
        )


@pytest.mark.parametrize("edit,problem", [
    (lambda r: r["status"]["repeats"][0].update(started_at="garbage"), "started_at"),
    (lambda r: r["status"]["repeats"][0].update(iterations="x"), "iterations"),
    (lambda r: r["status"]["repeats"][0]["placement"].update(links="ab"), "links"),
    (lambda r: r["status"]["case"].update(disc_keys="batch"), "disc_keys"),
])  # fmt: skip
def test_malformed_result_fields_are_rejected_not_retried(tmp_path, edit, problem):
    r = result()
    edit(r)
    with pytest.raises(offline.BundleError, match=problem) as err:
        seal(tmp_path, run_dir(tmp_path, r))
    assert err.value.code == offline.REJECTED


@pytest.mark.parametrize("event_edit,problem", [
    ({"scope_kind": "run", "scope": {"run_id": "x"}}, "run_id is a UUID"),
    ({"scope_kind": "run", "scope": {"run_id": RUN, "repeat": 1}}, "neither benchmark_id nor repeat"),
    ({"scope": {"node": "n", "repeat": 70000}}, "repeat is a count"),
])  # fmt: skip
def test_a_malformed_invalidation_is_rejected_at_seal(tmp_path, event_edit, problem):
    with pytest.raises(offline.BundleError, match=problem):
        admin_bundle(
            tmp_path,
            "bench-invalidation",
            {"events": [{**event()["events"][0], **event_edit}]},
        )


def test_env_only_writes_the_environment_and_leaves_the_measurements_alone(
    tmp_path, db
):
    """A leg on the `xml` route ingests its measurements as report.xml, because a bundle carries no
    per-kernel rows. That left it with no environment at all: fingerprint, cleanliness and placement
    reached nothing. These tables are keyed by env_id and run_id and share no row with benchmark_runs
    or artifact_results, so writing them beside an xml ingest adds the missing half and nothing else."""
    out = seal(tmp_path, run_dir(tmp_path, result(), result("prefill")))
    rep = ingest(out, bench_env_only=True)
    assert rep["status"] == "environment"
    # The half that was missing.
    assert db.rows("SELECT count() FROM environment_fingerprints") == [(1,)]
    assert db.rows("SELECT count() FROM run_placements") == [(3,)]
    # The half the xml route owns: untouched, so nothing is double-counted.
    assert db.rows("SELECT count() FROM benchmark_runs") == [(0,)]
    assert db.rows("SELECT count() FROM benchmarks") == [(0,)]
    assert rep["benchmark_runs"] == 0
    assert db.rows("SELECT count() FROM artifact_results") == [(0,)], (
        "no verdict is claimed"
    )


def test_the_placement_carries_the_probe_block_an_env_only_pass_would_otherwise_drop(
    tmp_path, db
):
    """Throttling, the cgroup budget and pinning are in each repeat's props, and props reach
    ClickHouse through benchmark_runs alone -- which env_only does not write. Read from prod
    spyre_v2 on 30 Dec 2026: of 14 torch-spyre and 12 hf-adapters x86_64 bench runs on the xml
    route, none recorded a throttle percentage, a CPU quota or a pinning policy, against 5 of 5 for
    the bundle route. The placement row is the one per-repeat row env_only writes, and schema 82
    already describes `clean` as holding "exclusive, co_tenants, idle load before/after, throttled".
    """
    probe = {"run.clean.throttled": "true", "run.clean.throttled_pct": "22.981",
             "run.clean.throttle_periods": "124", "run.exec.cpu_quota_cores": "9.375",
             "run.exec.cpu_pinning": "device_local", "run.exec.cpu_set": "0-191",
             "run.exec.pinning_violations": "0", "run.exec.cpu_set_source": "",
             "run.clean.exclusive": "enforced"}  # fmt: skip
    res = result(run_props={"run.purpose": "nightly", **probe})
    rep = ingest(
        seal(tmp_path, run_dir(tmp_path, res)), trust="ci", bench_env_only=True
    )
    assert rep["status"] == "environment" and rep["benchmark_runs"] == 0
    (row,) = db.rows("SELECT clean FROM run_placements ORDER BY repeat LIMIT 1")
    got = row[0]
    assert got["throttled_pct"] == "22.981" and got["throttle_periods"] == "124"
    assert got["cpu_quota_cores"] == "9.375" and got["cpu_pinning"] == "device_local"
    assert got["cpu_set"] == "0-191" and got["pinning_violations"] == "0"
    assert "cpu_set_source" not in got, "an empty reading is not a reading"
    # The bundle's own clean object is the direct reading, so it wins where both name a key: the
    # repeat declares `observed` (stored as the trust allows) against the prop's `enforced`.
    assert got["exclusive"] != "enforced", (
        "the clean object outranks the same reading as a prop"
    )
    assert "purpose" not in got and "trust" not in got, (
        "only the probe block is carried"
    )


def test_a_repeat_whose_cases_read_the_cgroup_differently_keeps_what_they_agree_on(
    tmp_path, db
):
    """The readings above are per CASE -- the engine samples the cgroup either side of each one -- and
    the placement row is per (run, repeat). The rule here used to be all-or-nothing, so one differing
    percentage collapsed the whole map to `{"exclusive": "unknown"}`: carrying the probe block to the
    xml route therefore cost those legs the `node` and `co_tenants` they had recorded all along, and
    torch-spyre's 1 Jan 2027 x86_64 nightly stored one key where its 30 Dec run stored three.
    """
    shared = {"run.exec.cpu_quota_cores": "9.375", "run.exec.cpu_pinning": "device_local",
              "run.clean.throttled": "true"}  # fmt: skip
    res = [result(name=n, run_props={"run.purpose": "nightly", **shared,
                                     "run.clean.throttled_pct": pct,
                                     "run.clean.throttle_periods": periods})
           for n, pct, periods in (("decode", "22.981", "124"), ("prefill", "48.495", "101"))]  # fmt: skip
    # The clean object a leg actually writes (bench-on-demand.yml): the node it ran on, beside the
    # exclusivity. It is the half the collapse took with it.
    for r in res:
        for rep in r["status"]["repeats"]:
            rep["clean"] = {
                "exclusive": "observed",
                "co_tenants": "unknown",
                "node": NODE,
            }
    ingest(seal(tmp_path, run_dir(tmp_path, *res)), trust="ci", bench_env_only=True)
    (row,) = db.rows("SELECT clean FROM run_placements ORDER BY repeat LIMIT 1")
    got = row[0]
    assert got["cpu_quota_cores"] == "9.375" and got["cpu_pinning"] == "device_local"
    assert got["throttled"] == "true", "the cases agree that the kernel froze the run"
    assert got["node"] == NODE, (
        "the placement's own reading is not a casualty of the probe's"
    )
    # No figure for the repeat, so none is stored: the first case's reading is not the repeat's.
    assert "throttled_pct" not in got and "throttle_periods" not in got, (
        "a per-case reading the cases disagree on is not the repeat's"
    )


def test_cases_that_disagree_on_how_clean_the_node_was_read_as_unknown(tmp_path, db):
    """Absent would be the wrong answer for this one key: a baseline filter reads a run with no
    cleanliness against it as one with nothing against it."""
    res = [result(name="decode"), result(name="prefill")]
    res[1]["status"]["repeats"][0]["clean"] = {"exclusive": "enforced"}
    ingest(seal(tmp_path, run_dir(tmp_path, *res)), trust="ci", bench_env_only=True)
    (row,) = db.rows("SELECT clean FROM run_placements ORDER BY repeat LIMIT 1")
    assert row[0]["exclusive"] == "unknown"


def test_env_only_is_idempotent_and_never_conflicts_with_recorded_repeats(tmp_path, db):
    """Re-sending is a retry, and a bundle whose rows already landed through the xml route must not
    read as a repeat conflict: env_only adds no repeats, so it has nothing to conflict about."""
    out = seal(tmp_path, run_dir(tmp_path, result()))
    first = ingest(out, bench_env_only=True)
    again = ingest(out, bench_env_only=True)
    assert (first["status"], again["status"]) == ("environment", "environment")
    assert db.rows("SELECT count() FROM environment_fingerprints") == [(1,)]
    assert db.rows("SELECT count() FROM benchmark_runs") == [(0,)]


def test_env_only_files_the_environment_under_the_threaded_run_id(tmp_path, db):
    """The two halves have to agree on a run_id or they are not one run. The measurements land
    through the xml route under the orchestrator's --run-id while the bundle hashes its own key, so
    the environment arrived as a placement-only run with an env_id beside a measured run with none.
    Threaded, the placement is the measured leg's, which is the only thing that joins them."""
    out = seal(tmp_path, run_dir(tmp_path, result()))
    leg = "7f1f4d2a-0f3c-5a7b-9c2e-5d6f7a8b9c01"
    rep = ingest(out, bench_env_only=True, run_id=leg)
    assert rep["run_id"] == leg
    assert leg != RunId.derive("bundle", rep["run_key"], rep["arch"], rep["test_type"])
    assert db.rows("SELECT DISTINCT toString(run_id) FROM run_placements") == [(leg,)]


def test_env_only_without_a_threaded_run_id_derives_the_run_as_before(tmp_path, db):
    """Only an explicitly threaded uuid moves the rows: no --run-id, or one that is not a uuid,
    keeps the id the bundle's own key has always hashed to."""
    out = seal(tmp_path, run_dir(tmp_path, result()))
    first = ingest(out, bench_env_only=True)
    derived = RunId.derive(
        "bundle", first["run_key"], first["arch"], first["test_type"]
    )
    assert first["run_id"] == derived
    assert ingest(out, bench_env_only=True, run_id="not-a-uuid")["run_id"] == derived
    assert db.rows("SELECT DISTINCT toString(run_id) FROM run_placements") == [
        (derived,)
    ]


def test_env_only_dry_run_reports_what_the_environment_would_add(tmp_path, db):
    out = seal(tmp_path, run_dir(tmp_path, result()))
    dry = ingest(out, dry_run=True, bench_env_only=True)
    assert dry["status"] == "would-ingest"
    assert db.rows("SELECT count() FROM environment_fingerprints") == [(0,)]


def test_the_full_route_still_writes_everything(tmp_path, db):
    """env_only is opt-in: without it the bundle records exactly what it always did."""
    out = seal(tmp_path, run_dir(tmp_path, result()))
    rep = ingest(out)
    assert rep["status"] == "ingested"
    assert db.rows("SELECT count() FROM environment_fingerprints") == [(1,)]
    assert db.rows("SELECT count() FROM benchmarks") == [(1,)]
    assert db.rows("SELECT count() FROM benchmark_runs") != [(0,)]


# ── the leg's planned count ──────────────────────────────────────────────────────────────────────
# A Result says what one case measured, so the Results alone can only say what landed. The planned
# total is the one thing that tells a case that failed or never ingested from one never selected,
# and the engine already counts it in run.json beside them.


def run_json(root, **counts):
    """The engine's run manifest, as run.py writes it beside the cases."""
    (root / "run.json").write_text(
        json.dumps(
            {
                "counts": {
                    "planned": 5,
                    "run": 2,
                    "ok": 2,
                    "failed": 0,
                    "not_selected": 3,
                    **counts,
                }
            }
        )
    )
    return root


def test_the_bundle_declares_what_the_leg_was_asked_to_run(tmp_path):
    src = run_json(run_dir(tmp_path, result(name="a"), result(name="b")))
    with offline.opened(seal(tmp_path, src)) as root:
        meta = json.loads((root / "bundle.json").read_text())
    # The leg planned five; this bundle holds two. The planned total is about the leg, not the bundle.
    assert meta["plan"] == {"cases": 5, "not_selected": 3}


def test_the_planned_count_reaches_the_legs_own_row(tmp_path, db):
    src = run_json(run_dir(tmp_path, result()))
    ingest(seal(tmp_path, src), trust="ci")
    assert db.rows(
        "SELECT props['plan.cases'], props['plan.not_selected'], props['cases'] FROM artifact_results"
    ) == [("5", "3", "1")]


def test_a_run_directory_with_no_manifest_declares_no_plan(tmp_path, db):
    """Sealing a single Result or a hand-assembled folder is a supported way in and has no run.json;
    the bundle stays exactly as valid as it was, and simply claims nothing about a plan."""
    src = run_dir(tmp_path, result())
    bundle_path = seal(tmp_path, src)
    with offline.opened(bundle_path) as root:
        assert "plan" not in json.loads((root / "bundle.json").read_text())
    ingest(bundle_path, trust="ci")
    assert db.rows("SELECT props['plan.cases'] FROM artifact_results") == [("",)]


def test_an_unreadable_manifest_omits_the_plan_rather_than_failing_the_seal(
    tmp_path, capsys
):
    src = run_dir(tmp_path, result())
    (src / "run.json").write_text("{not json")
    with offline.opened(seal(tmp_path, src)) as root:
        assert "plan" not in json.loads((root / "bundle.json").read_text())
    assert "declares no plan" in capsys.readouterr().err


def test_a_count_that_is_not_a_whole_number_is_left_out(tmp_path):
    """Nothing is hashed from the plan and no id depends on it, so a malformed count is dropped on
    its own rather than refused -- but it is never carried through as a number it is not."""
    src = run_dir(tmp_path, result())
    (src / "run.json").write_text(
        json.dumps({"counts": {"planned": "nineteen", "not_selected": -1}})
    )
    with offline.opened(seal(tmp_path, src)) as root:
        assert "plan" not in json.loads((root / "bundle.json").read_text())


def test_the_planned_count_is_the_same_on_every_bundle_of_one_leg(tmp_path, db):
    """A bench leg seals one bundle per case, so the leg accumulates one artifact_results row per
    case, each saying cases: 1. The planned total is what they all agree on and what a reader can
    subtract the cases that landed from."""
    src = run_json(run_dir(tmp_path, result(name="a"), name="one"))
    other = run_json(run_dir(tmp_path, result(name="b"), name="two"))
    ingest(seal(tmp_path, src, "a.tgz"), trust="ci")
    ingest(seal(tmp_path, other, "b.tgz"), trust="ci")
    assert db.rows("SELECT DISTINCT props['plan.cases'] FROM artifact_results") == [
        ("5",)
    ]
    # Two cases landed of the five planned; the gap is what never got ingested.
    assert db.rows("SELECT uniqExact(benchmark_id) FROM benchmark_runs") == [(2,)]
