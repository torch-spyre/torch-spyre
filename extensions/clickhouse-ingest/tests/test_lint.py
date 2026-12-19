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

"""`lint`: the checks beyond bundle integrity, as a report a reviewer reads."""

import hashlib
import json

from spyre_clickhouse_ingest import lint

AID = "93c0abb3-ed25-5934-b811-31b6c149ba47"

# A serve record in the shape the runner writes: aggregates the extractor stores, plus
# percentile fields it does not (the coverage-by-diff check's reason to exist).
SERVE = {
    "date": "20261212-084257",
    "endpoint_type": "vllm",
    "backend": "vllm",
    "model_id": "unsloth/gpt-oss-20b-BF16",
    "num_prompts": 200,
    "completed": 200,
    "failed": 0,
    "duration": 1307.9,
    "request_throughput": 0.153,
    "output_throughput": 35.08,
    "total_token_throughput": 742.09,
    "mean_ttft_ms": 1084.4,
    "median_ttft_ms": 354.2,
    "p99_ttft_ms": 10135.7,
    "mean_tpot_ms": 122.6,
    "median_tpot_ms": 119.1,
    "p99_tpot_ms": 191.2,
    "mean_itl_ms": 120.4,
    "median_itl_ms": 115.8,
    "p99_itl_ms": 260.2,
    "mean_e2el_ms": 28579.5,
    "median_e2el_ms": 7692.9,
    "p99_e2el_ms": 497403.7,
    # dropped by design: percentiles beyond the extractor's set, and a null
    "p10_ttft_ms": 45.6,
    "p25_ttft_ms": 89.1,
    "p50_ttft_ms": 354.2,
    "std_ttft_ms": 1696.2,
    "request_goodput": None,
}


def _bundle(tmp_path, files: dict, started_at="2026-12-12T08:42:00Z") -> object:
    """A vllm bundle dir with a consistent bundle.json (real per-file sha256s)."""
    root = tmp_path / "bundle"
    (root / "results").mkdir(parents=True)
    listed = []
    for name, record in files.items():
        data = json.dumps(record)
        (root / "results" / name).write_text(data)
        listed.append(
            {
                "path": f"results/{name}",
                "sha256": hashlib.sha256(data.encode()).hexdigest(),
            }
        )
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "arch": "s390x",
                "artifact_id": AID,
                "kind": "vllm",
                "schema_version": 1,
                "run_key": "manual:someone@example.com:0123456789abcdef",
                "started_at": started_at,
                "files": listed,
            }
        )
    )
    return root


def _by_check(report):
    return {c["check"]: c for c in report["checks"]}


def test_serve_bundle_lints_clean_except_coverage(tmp_path):
    report = lint.lint_bundle(_bundle(tmp_path, {"serve_gptoss_c5.json": SERVE}))
    by = _by_check(report)
    assert by["entries-present"]["status"] == "pass"
    assert by["zero-valued-measurements"]["status"] == "pass"
    assert by["name-vs-record-shape"]["status"] == "pass"
    assert by["started-at-consistency"]["status"] == "pass"
    # iterations: the serve record's completed=200 must reach the entry
    assert (
        "iterations-vs-samples" not in by
        or by["iterations-vs-samples"]["status"] == "pass"
    )
    dropped = by["dropped-numeric-fields"]
    assert dropped["status"] == "warn"
    for field in ("p10_ttft_ms", "p25_ttft_ms", "std_ttft_ms"):
        assert field in dropped["actual"]
    assert "request_goodput" not in dropped["actual"]  # null, not a number
    assert report["schema_version"] == 1 and report["provenance"]["package"]


def test_name_shape_mismatch_warns(tmp_path):
    files = {"latency_gptoss_c5.json": SERVE}  # serve records under a latency_ name
    by = _by_check(lint.lint_bundle(_bundle(tmp_path, files)))
    got = by["name-vs-record-shape"]
    assert got["status"] == "warn" and got["severity"] == "review"
    assert "serve" in got["fix"] and "latency" in got["actual"]


def test_zero_placeholder_warns(tmp_path):
    record = {**SERVE, "mean_ttft_ms": 0.0}
    by = _by_check(
        lint.lint_bundle(_bundle(tmp_path, {"serve_gptoss_c5.json": record}))
    )
    got = by["zero-valued-measurements"]
    assert got["status"] == "warn" and "mean_ttft_ms" in got["actual"]


def test_counted_zeros_are_not_placeholders(tmp_path):
    record = {**SERVE, "failed": 0, "completed": 0}
    by = _by_check(
        lint.lint_bundle(_bundle(tmp_path, {"serve_gptoss_c5.json": record}))
    )
    assert (
        "zero-valued-measurements" not in by
        or by["zero-valued-measurements"]["status"] == "pass"
    )


def test_started_at_mismatch_warns(tmp_path):
    by = _by_check(
        lint.lint_bundle(
            _bundle(
                tmp_path,
                {"serve_gptoss_c5.json": SERVE},
                started_at="2026-12-13T08:42:00Z",
            )
        )
    )
    got = by["started-at-consistency"]
    assert got["status"] == "warn" and "2026-12-12" in got["actual"]


def test_no_measurements_fails(tmp_path):
    # The signature key stays (integrity accepts the file) but is null, so nothing extracts.
    record = {k: None for k in SERVE}
    by = _by_check(
        lint.lint_bundle(_bundle(tmp_path, {"serve_gptoss_c5.json": record}))
    )
    assert by["entries-present"]["status"] == "fail"
    assert by["entries-present"]["severity"] == "blocker"


def test_other_kinds_report_skipped(tmp_path):
    root = tmp_path / "bundle"
    (root / "results").mkdir(parents=True)
    (root / "results" / "junit.xml").write_text(
        '<testsuites><testsuite name="s" tests="1"><testcase classname="a" name="t"/></testsuite></testsuites>'
    )
    (root / "bundle.json").write_text(
        json.dumps(
            {
                "arch": "s390x",
                "artifact_id": AID,
                "kind": "junit",
                "test_type": "fvt",
                "schema_version": 1,
            }
        )
    )
    by = _by_check(lint.lint_bundle(root))
    assert by["kind-lint"]["status"] == "skipped"


def test_cli_prints_report(tmp_path, capsys):
    code = lint.lint(_bundle(tmp_path, {"serve_gptoss_c5.json": SERVE}))
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kind"] == "vllm" and report["checks"]


def test_integrity_error_exits_two(tmp_path, monkeypatch):
    root = _bundle(tmp_path, {"serve_gptoss_c5.json": SERVE})
    (root / "bundle.json").write_text("{not json")
    assert lint.lint(root) == 2
