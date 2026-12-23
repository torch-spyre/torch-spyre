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

"""Lint a results bundle: the checks integrity cannot make, as a report a reviewer reads.

`check()` (offline) proves a bundle is WELL-FORMED; this proves it is SENSIBLE before a human
approves it: no zero placeholders, no silently-dropped metrics, name/shape agreement, sample
counts carried. Every result says where, what was expected, and how to fix it, so an uploader
can act on it at preview time and an approver reads verdicts instead of re-deriving them.

The checks are structural (diffs and scans over what the extractors already parsed), never a
hardcoded metric list, so they hold as suites change; suite-specific expectations belong to
the catalogs (spyre-bench) and are a separate hook.
"""

import json
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import vllm
from .bundle import generic_entries, vllm_rows
from .offline import BundleError, check, opened, read_records

SCHEMA_VERSION = 1
# Counts whose measured 0 is a healthy value, not a placeholder for "not computed".
ZERO_OK_METRICS = frozenset({"completed", "failed", "num_prompts"})
# The record shape vllm.extract_vllm_metrics matches, keyed by its signature keys.
_SHAPES = (
    ("avg_latency", "latency"),
    ("requests_per_second", "throughput"),
    ("tokens_per_second", "throughput"),
    ("request_throughput", "serve"),
    ("output_throughput", "serve"),
)
_DATE = re.compile(r"^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$")


def _pkg_version() -> str:
    try:
        return version("spyre-clickhouse-ingest")
    except PackageNotFoundError:
        return "unknown"


def _res(check, status, severity, expected, actual, why, fix, **where):
    return {
        "check": check,
        "status": status,
        "severity": severity,
        "where": where,
        "expected": expected,
        "actual": actual,
        "why": why,
        "fix": fix,
    }


def _records_shape(records: list) -> str:
    for key, shape in _SHAPES:
        if any(key in r for r in records if isinstance(r, dict)):
            return shape
    return ""


def _vllm_checks(root: Path, meta: dict, rows: list, entries: list) -> list:
    out, seen = [], set()
    results = sorted(
        p
        for p in (root / "results").glob("*.json")
        if not p.name.endswith((".pytorch.json", ".host_resources.json"))
    )
    stored = {r["metric"] for r in rows}

    def _once(check, result):
        # One verdict per check across files: the reviewer reads the report top to bottom.
        if result["status"] == "warn" or check not in seen:
            out.append(result)
            seen.add(check)

    for p in results:
        records = [r for r in read_records(p) if isinstance(r, dict)]
        where_file = {"file": f"results/{p.name}"}

        # The name's mode token vs the schema the records actually match: both valid names,
        # but a latency_-named serve benchmark forks identity from any later serve_ upload.
        token, shape = p.name.split("_")[0], _records_shape(records)
        if shape and token != shape:
            _once(
                "name-vs-record-shape",
                _res(
                    "name-vs-record-shape",
                    "warn",
                    "review",
                    f"the name's first token to be the records' schema ({shape})",
                    f"name starts with {token!r}, records match {shape!r}",
                    "the name is permanent benchmark identity; a later upload of the "
                    "same config under its true mode name starts a separate history",
                    f"rename to {shape}_{p.name.split('_', 1)[1]} before submitting",
                    **where_file,
                ),
            )
        elif shape:
            _once(
                "name-vs-record-shape",
                _res(
                    "name-vs-record-shape",
                    "pass",
                    "review",
                    "the name's first token to be the records' schema",
                    f"{token} == {shape}",
                    "",
                    "",
                    **where_file,
                ),
            )

        # Coverage by diff: numeric fields the source carries but the extractors will not
        # store. A diff, not a list: it shrinks by itself when an extractor learns a metric.
        numeric = {
            k
            for r in records
            for k, v in r.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        dropped = sorted(numeric - stored - ZERO_OK_METRICS)
        if dropped:
            out.append(
                _res(
                    "dropped-numeric-fields",
                    "warn",
                    "review",
                    "every numeric field in the source to be stored as a measurement",
                    f"{len(dropped)} field(s) will not be stored: {', '.join(dropped[:12])}"
                    + (" ..." if len(dropped) > 12 else ""),
                    "the extractors store the aggregates each schema defines; raw "
                    "arrays and fields outside it are dropped by design",
                    "if these are needed, also emit the .pytorch.json "
                    "(SAVE_TO_PYTORCH_BENCHMARK_FORMAT=1) and include it",
                    **where_file,
                )
            )
        elif numeric:
            out.append(
                _res(
                    "dropped-numeric-fields",
                    "pass",
                    "review",
                    "every numeric field in the source to be stored as a measurement",
                    "all stored",
                    "",
                    "",
                    **where_file,
                )
            )

        # The n behind the aggregates: the source says how many samples; an entry that
        # carries none charts means with no denominator.
        for r in records:
            n = vllm.sample_count(r)
            if n and "date" in r:
                name = p.name.removesuffix(".json")
                it = next((e["iterations"] for e in entries if e["name"] == name), None)
                _once(
                    "iterations-vs-samples",
                    _res(
                        "iterations-vs-samples",
                        "pass" if it == n else "warn",
                        "review",
                        "the entry's iterations to be the record's sample count",
                        f"record counts {n} samples, the entry carries {it}",
                        "iterations is the denominator behind the aggregate",
                        "include the count the runner reported",
                        **where_file,
                    ),
                )
                break

        # A bundle that dates a run must agree with the records' own date field.
        started = str(meta.get("started_at") or "")
        date = str(records[0].get("date", "")) if records else ""
        m = _DATE.match(date)
        if started[:10].replace("-", "") and m:
            from_file = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
            verdict = "pass" if started[:10] == from_file else "warn"
            _once(
                "started-at-consistency",
                _res(
                    "started-at-consistency",
                    verdict,
                    "review",
                    "bundle started_at to be the records' own date",
                    f"started_at {started[:10]}, records say {from_file}",
                    "a wrong date places the run on the wrong day in trends",
                    "set started_at to the run's date",
                    **where_file,
                ),
            )
    return out


def _entry_checks(kind: str, entries: list) -> list:
    out = []
    if not any(e.get("measurements") for e in entries):
        out.append(
            _res(
                "entries-present",
                "fail",
                "blocker",
                "at least one entry with measurements",
                f"{len(entries)} entry(ies), none with measurements",
                "an upload with no measurements records nothing",
                "fix or drop the files",
            )
        )
        return out
    out.append(
        _res(
            "entries-present",
            "pass",
            "blocker",
            "at least one entry with measurements",
            f"{len(entries)} entr(ies), {sum(bool(e.get('measurements')) for e in entries)} with measurements",
            "",
            "",
        )
    )
    zeros = []
    for e in entries:
        for metric, values in (e.get("measurements") or {}).items():
            if metric in ZERO_OK_METRICS:
                continue
            if any(v == 0 for v in values if isinstance(v, (int, float))):
                zeros.append({"name": e["name"], "field": metric})
    if zeros:
        out.append(
            _res(
                "zero-valued-measurements",
                "warn",
                "review",
                "no measurement stored as 0 (a 0 charts as a real value)",
                f"{len(zeros)} zero-valued: "
                + ", ".join(f"{z['name']}.{z['field']}" for z in zeros[:8]),
                "v1's disease was 0-for-not-computed; a stored 0 is charted as measured",
                "omit the metric, or confirm 0 is the true measured value",
            )
        )
    else:
        out.append(
            _res(
                "zero-valued-measurements",
                "pass",
                "review",
                "no measurement stored as 0",
                "none found",
                "",
                "",
            )
        )
    identities = sorted(
        {
            (e["name"], json.dumps(e.get("props", {}), sort_keys=True))
            for e in entries
            if e.get("measurements")
        }
    )
    out.append(
        _res(
            "identity-summary",
            "pass" if len(identities) == 1 else "warn",
            "info",
            "the identity the reviewer vouches for",
            "; ".join(i[0] for i in identities[:8])
            + (f" (+{len(identities) - 8} more)" if len(identities) > 8 else ""),
            "every prop is benchmark identity: a changed prop starts a new history",
            "check the names and props are what the team means to record",
        )
    )
    return out


def lint_bundle(root: Path) -> dict:
    """The lint report of the bundle at `root`; BundleError (integrity) propagates to the caller."""
    meta = check(root)
    kind = meta.get("kind", "junit")
    entries: list = []
    if kind == "vllm":
        rows = vllm_rows(root, meta)
        entries = vllm.bench_entries(rows)
        checks = _entry_checks(kind, entries) + _vllm_checks(root, meta, rows, entries)
    elif kind == "benchmarks":
        path = next((root / "results").glob("*.json"))
        data = json.loads(path.read_text())
        entries = generic_entries(data.get("benchmarks", []))
        checks = _entry_checks(kind, entries)
    else:
        checks = [
            _res(
                "kind-lint",
                "skipped",
                "info",
                f"checks for the {kind} kind",
                f"the lint covers vllm and benchmarks; {kind} is not linted yet",
                "no check ran; approval rests on the reviewer alone",
                "ask for the kind's checks to be added",
            )
        ]
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "provenance": {"package": "spyre-clickhouse-ingest", "version": _pkg_version()},
        "checks": checks,
    }


def lint(path: Path) -> int:
    """CLI: print the lint report of a bundle dir or .tgz; integrity errors exit non-zero."""
    try:
        with opened(path) as root:
            report = lint_bundle(root)
    except BundleError as err:
        print(json.dumps({"status": "invalid", "reason": str(err)}))
        return 2
    print(json.dumps(report, sort_keys=True, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(lint(Path(sys.argv[1])))
