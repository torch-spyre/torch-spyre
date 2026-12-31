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

"""`python -m spyre_clickhouse_ingest results`: parses pytest JUnit XML files produced by the
Spyre CI pipelines and batch-inserts the results into ClickHouse.

Supports two XML types:
  1. Pytest JUnit Test-result XMLs  --> test_runs / test_cases / run_properties
  2. Performance benchmark XMLs (every classname contains "benchmark",
     or an empty spyre-perf-suite / report.xml envelope) --> benchmark_runs / perf_benchmarks

Usage (called by the GHA workflow):
    python -m spyre_clickhouse_ingest results \
        --xml-dir xml_artifacts \
        --workflow "model-module-tests" \
        --branch   "main" \
        --sha      "abcdef1234..." \
        --run-id   "12345678" \
        --triggered-at "2026-04-25T14:20:45Z" \
        --pr-number 2271
"""

import argparse
import json
import os
import platform as _platform
import sys
import tempfile
import uuid
import xml.etree.ElementTree as etree
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path


# Aliased to `schema_model` so the call sites below read unchanged.
from spyre_clickhouse_ingest import multi_aiu
from spyre_clickhouse_ingest import schema as schema_model
from spyre_clickhouse_ingest import (
    error_case_names,
    extract_properties,
    get_client,
    insert_artifact_result,
    insert_benchmarks,
    promote_xpass,
    capability_declaration,
    replace_case_attempt,
    benchmarks_already_ingested,
    component_of,
    target_database,
    run_id_for,
    source_and_external_run_id,
    tables_present,
)
from spyre_clickhouse_ingest.batching import BatchParked, insert_chunks
from spyre_clickhouse_ingest import writes
from spyre_clickhouse_ingest.writer import TestResultWriter
from spyre_clickhouse_ingest.junit import _runner_run_id, _threaded_run_id
from spyre_clickhouse_ingest.offline import add_offline_options
from spyre_clickhouse_ingest.offline import main as offline_main
from spyre_clickhouse_ingest.options import (
    pair,
    add_artifact_options,
    artifact_options,
    artifact_spec,
    ci_tags,
)
from spyre_clickhouse_ingest.registry import MISC
from spyre_clickhouse_ingest.resolver import (
    ensure,
    is_misc_fallback,
    misc_warning,
    named,
)
from spyre_clickhouse_ingest.writer import DryRunClient
import regex as re

# ---------------------------------------------------------------------------
# Helpers shared by both pipelines
# ---------------------------------------------------------------------------


def _tag_props(tc_el) -> dict:
    """Return a flat dict of tag__ → value parsed from <properties>."""
    result = {}
    props_el = tc_el.find("properties")
    if props_el is None:
        return result
    for p in props_el.findall("property"):
        name = p.get("name", "").strip()
        value = p.get("value", "").strip()
        if name == "tag" and "__" in value:
            key, _, val = value.partition("__")
            result[key] = val
    return result


def _opt_float(d: dict, key: str):
    try:
        return float(d[key])
    except (KeyError, ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
#  BENCHMARK XML detection & parsing
# ---------------------------------------------------------------------------

# Pattern:  perf_{op_name}_{metric}_{ms|MB}_{input_shapes}
# `compiler?` accepts both spellings the perf suite emits: op reports label the
# row "compiler_ms", Granite reports "compile_ms".
# `runtime_launch` is its own metric, not a `runtime` alias: perf-suite #146
# renamed the row and added the prepare_kernel cost to what it sums.
_PERF_NAME_RE = re.compile(
    r"^perf_(?P<op>.+?)"
    r"_(?P<metric>wall_clock|cpu|spyre|kernel|memory_transfer"
    r"|runtime_launch|runtime|compiler?|mem_size)"
    r"_(?:ms|MB)(?:_(?P<shapes>.+))?$"
)

# measurement_<value> is on every metric name. scope_region / scope_request is
# only on kernel and memory. They are series labels, not the shape, so leaving
# them in the group key splits one file into two rows. Strip a leading token
# only, at most once each, and only when text remains, so an op shape is left
# as it was. <value> is a hyphenated token plus an optional _v<digits>
# (generate-v1, generate_v2). Stopping at the first underscore would leave
# v2_<shape> in the key.
_SERIES_TOKEN_RE = re.compile(
    # Possessive `_vN`: otherwise the engine gives `_v2` back and the
    # following `_` splits the value, turning a bare token into `v2`.
    r"^(?:measurement_[A-Za-z0-9-]+(?:_v\d+)?+"
    r"|scope_(?:region|request))_(?P<rest>.+)$"
)

_GRANITE_CONFIG_RE = re.compile(r"bs(?P<batch_size>\d+)(?:_pl(?P<prompt_length>\d+))?")

# Testcase tags that describe how a model was RUN, not what was measured: the cards it ran on and
# the persistent storage (PVC) it took. A perf runner can write them per model. They land
# in the row's run props (benchmark_runs.props), never in the benchmark identity: a model
# run on another card or with a bigger cache is the same benchmark.
_RUN_CONTEXT_TAGS = (
    "num_cards",
    "spyre_devices",
    "download_gib",
    "pvc_hf_gib",
    "pvc_inductor_gib",
    "pvc_traces_gib",
    "pvc_total_gib",
)


def _group_shapes(shapes: str) -> str:
    rest = shapes
    # scope_* is only a series label when measurement_ is on the same name.
    # A shape that itself starts with scope_region_ must not be rewritten.
    saw_measurement = "measurement_" in shapes
    for _ in range(2):
        match = _SERIES_TOKEN_RE.match(rest)
        if not match:
            break
        peeled = rest[: match.start("rest")]
        if peeled.startswith("scope_") and not saw_measurement:
            break
        rest = match.group("rest")
    return rest


def _is_model_record(op_name: str, tags: dict) -> bool:
    # The explicit model tag wins; the granite_ prefix covers reports that predate it.
    return bool(tags.get("model")) or op_name.startswith("granite_")


# The name a model record gets when its report names no model at all: only the perf suite's
# FMS Granite run wrote such rows, and it labels its own output
# `granite_8b` whatever variant it loaded (8b-base, a local tiny 8b and 8b-instruct over its
# history, or any GRANITE_MODEL_PATH), so the variant is not recorded and is not guessed here.
LEGACY_GRANITE_MODEL = "granite-8b-fms"
# hf-adapters' granite op names carry the model: granite_<model>_bs1_pl512_prefill_only_full_model.
# The model is whatever sits between `granite_` and `_bs<N>`, and may itself contain underscores
# (granite_granite-4.0_h-tiny_bs1_...). benchmarks/tools/run_kernel_case.py keeps a copy of this
# pattern; tests/test_model_name_parity.py fails when the two disagree.
_GRANITE_OP_MODEL_RE = re.compile(r"^granite_(?P<model>.+?)_bs\d")
# The FMS run's op name has no model at all: granite_bs4_pl128_...
_GRANITE_LEGACY_OP_RE = re.compile(r"^granite_bs\d")


def _model_operation_name(op_name: str, tags: dict) -> str:
    """The model a model record measured: its `model` tag, else the model in a granite_ op name.

    Never the bare family "granite": two granite models (granite-3.3-2b-instruct and
    granite-4.0-1b-base in one weekly report) would share one name and so one benchmark id,
    and one model's numbers would hide the other's.

    LEGACY_GRANITE_MODEL is only for the FMS run's `granite_bs<N>_...` names, which carry no
    model. An op name that names a model gets that model; one that matches neither shape keeps
    its own name, so it is its own series and is never merged into another model's.
    """
    if tags.get("model"):
        return tags["model"]
    if _GRANITE_LEGACY_OP_RE.match(op_name):
        return LEGACY_GRANITE_MODEL
    m = _GRANITE_OP_MODEL_RE.match(op_name)
    return m["model"] if m else op_name


def _model_shape(op_name: str, tags: dict):
    """batch_size, prompt_length: explicit tags first, else parsed from the granite_ op name."""
    batch = _opt_float(tags, "batch_size")
    prompt = _opt_float(tags, "prompt_length")
    if batch is None and prompt is None:
        m = _GRANITE_CONFIG_RE.search(op_name)
        if m:
            batch = float(m.group("batch_size"))
            pl_raw = m.group("prompt_length")
            prompt = float(pl_raw) if pl_raw and pl_raw.isdigit() else None
    return (
        int(batch) if batch is not None else None,
        int(prompt) if prompt is not None else None,
    )


KERNEL_CLASSNAME = "kernel_benchmark"
PERF_SUITE_NAME = "spyre-perf-suite"
# The subject class's prop root, as spyre_bench.engine.ATTR_ROOTS spells it; a key outside it
# belongs to another class and the store keeps none.
SUBJECT_ROOT = "subject."
# version_info must name these four with a real commit. spyre-perf-suite is
# not required until that SHA is emitted (#150).
_REQUIRED_PROVENANCE_KEYS = ("torch-spyre", "flex", "deeptools", "spyre-comms")
# Prod report.xml often uses RPM-style keys; bare keys remain valid (#4896).
_PROVENANCE_KEY_ALIASES = {
    "flex": ("flex/ibm-flex",),
    "deeptools": ("deeptools/ibm-deeptools",),
    "spyre-comms": ("spyre-comms/ibm-spyre-comms",),
}
_MISSING_COMMIT = {"", "null", "N/A", "None"}


def is_benchmark_xml(root, xml_path: Path | None = None) -> bool:
    """Return True for op/model benchmark XML, including an empty envelope.

    Non-empty files still require every classname to contain 'benchmark' so a
    mixed pytest junit is never stolen. An empty file (0 testcases) has no
    classname to inspect: treat it as a benchmark envelope only when the
    filename is report.xml or the suite names itself spyre-perf-suite. Call
    is_kernel_benchmark_xml() first — those classnames also contain
    'benchmark'.
    """
    cases = root.findall(".//testcase")
    if cases:
        return all("benchmark" in (tc.get("classname", "")) for tc in cases)
    if xml_path is not None and xml_path.name == "report.xml":
        return True
    suite = root.find(".//testsuite")
    return root.get("name") == PERF_SUITE_NAME or (
        suite is not None and suite.get("name") == PERF_SUITE_NAME
    )


def is_kernel_benchmark_xml(root) -> bool:
    """Return True for spyre-perf-suite's per-kernel breakdown XMLs.

    Must be tested BEFORE is_benchmark_xml(), which also matches these — their
    classname contains 'benchmark' — and would parse them as op benchmarks,
    yielding a run row with zero measurements.
    """
    cases = root.findall(".//testcase")
    if not cases:
        return False
    return all(KERNEL_CLASSNAME in (tc.get("classname", "")) for tc in cases)


def parse_benchmark_xml(
    xml_path: Path, workflow: str = "", ci_run_id: str = "", platform: str = ""
):
    """
    Parse a performance-benchmark XML into (run_meta, list[benchmark_row]).

    Groups the per-op-shape metric cases into one perf_benchmarks row each,
    pivoting the metric values into the appropriate columns.

    Returns:
        run_meta  : dict  – data for benchmark_runs
        benchmarks: list[dict] – data for perf_benchmarks (one row per op+shape)
    """
    tree = etree.parse(str(xml_path))
    root = tree.getroot()

    suite = root.find(".//testsuite")
    if suite is None:
        print(f"  [warn] No <testsuite> in {xml_path.name}", file=sys.stderr)
        return None, []

    ts_str = suite.get("timestamp", "")
    # Whether created_at is the report's own time: only then is it the measurement's date (run_utc).
    created_measured = True
    try:
        created_at = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        created_at = datetime.now(UTC)
        created_measured = False

    # ── extract testsuite-level version_info ───────────────────────────────
    version_info = None
    suite_props = suite.find("properties")
    if suite_props is not None:
        for p in suite_props.findall("property"):
            if p.get("name") == "version_info":
                version_info = p.get("value", "").strip() or None
                break

    # ── group cases by (op_name, input_shapes) ─────────────────────────────
    groups: dict[tuple, dict] = defaultdict(dict)  # (op, shapes) -> {metric: tc_el}

    for tc in suite.findall(".//testcase"):
        name = tc.get("name", "")
        m = _PERF_NAME_RE.match(name)
        if not m:
            print(
                f"  [warn] Unrecognised benchmark name pattern: {name}", file=sys.stderr
            )
            continue
        op = m.group("op")
        metric = m.group("metric")
        if metric == "compiler":  # normalise the op-report spelling to Granite's
            metric = "compile"
        shapes = _group_shapes(m.group("shapes") or "")
        bucket = groups[(op, shapes)]
        # Last-wins: a retry later in the file replaces an earlier attempt.
        if metric in bucket:
            dropped = bucket[metric].get("name", "")
            print(
                f"  [warn] duplicate {metric} for op={op!r} "
                f"shapes={shapes!r}: replacing {dropped!r} with {name!r}",
                file=sys.stderr,
            )
        bucket[metric] = tc

    # ── build one row per group ─────────────────────────────────────────────
    benchmarks = []
    for (op_name, shapes_str), metric_cases in groups.items():
        # Use the first available case to read shared tag props
        first_tc = next(iter(metric_cases.values()))
        tags = _tag_props(first_tc)

        # total_duration_ms: prefer wall_clock, fall back to cpu
        total_ms = None
        for preferred in ("wall_clock", "cpu"):
            if preferred in metric_cases:
                total_ms = float(metric_cases[preferred].get("time", 0) or 0)
                break

        cpu_ms = None
        if "cpu" in metric_cases:
            cpu_ms = float(metric_cases["cpu"].get("time", 0) or 0)

        spyre_ms = None
        if "spyre" in metric_cases:
            spyre_ms = float(metric_cases["spyre"].get("time", 0) or 0)

        kernel_ms = None
        if "kernel" in metric_cases:
            kernel_ms = float(metric_cases["kernel"].get("time", 0) or 0)

        mem_ms = None
        if "memory_transfer" in metric_cases:
            mem_ms = float(metric_cases["memory_transfer"].get("time", 0) or 0)

        compile_ms = None
        if "compile" in metric_cases:
            compile_ms = float(metric_cases["compile"].get("time", 0) or 0)

        runtime_ms = None
        if "runtime" in metric_cases:
            runtime_ms = float(metric_cases["runtime"].get("time", 0) or 0)

        runtime_launch_ms = None
        if "runtime_launch" in metric_cases:
            launch = metric_cases["runtime_launch"]
            runtime_launch_ms = float(launch.get("time", 0) or 0)

        # mem_size is a footprint in MB, not a duration, but it still travels in
        # the testcase `time` attribute like every other metric.
        mem_size_mb = None
        if "mem_size" in metric_cases:
            mem_size_mb = float(metric_cases["mem_size"].get("time", 0) or 0)

        # torch_spyre_ms lives in tags of individual cases
        torch_spyre_ms = _opt_float(tags, "torch_spyre_ms")
        ratio = _opt_float(tags, "ratio")

        # regression_status and kernel_scope: prefer the kernel testcase; fall
        # back to memory_transfer when the report has no kernel row.
        regression_status = None
        measurement = tags.get("measurement") or None
        kernel_tags = (
            _tag_props(metric_cases["kernel"]) if "kernel" in metric_cases else {}
        )
        mem_tags = (
            _tag_props(metric_cases["memory_transfer"])
            if "memory_transfer" in metric_cases
            else {}
        )
        if kernel_tags:
            regression_status = kernel_tags.get("regression_status")
            if regression_status == "N/A":
                regression_status = None
            if not measurement:
                measurement = kernel_tags.get("measurement") or None
        if not measurement:
            measurement = mem_tags.get("measurement") or None
        scope_kernel = kernel_tags.get("kernel_scope") or ""
        scope_mem = mem_tags.get("kernel_scope") or ""
        if scope_kernel and scope_mem and scope_kernel != scope_mem:
            print(
                f"  [warn] kernel_scope disagrees for op={op_name!r} "
                f"shapes={shapes_str!r}: kernel={scope_kernel!r} "
                f"memory_transfer={scope_mem!r}; dropping both metrics",
                file=sys.stderr,
            )
            kernel_ms = None
            mem_ms = None
            kernel_scope = None
        else:
            kernel_scope = scope_kernel or scope_mem or None

        is_granite = _is_model_record(op_name, tags)
        if is_granite:
            batch_size, prompt_length = _model_shape(op_name, tags)
            config_name = tags.get("config")
            run_mode = tags.get("mode")
            pt_util = _opt_float(tags, "pt_util")
            num_runs_val = _opt_float(tags, "num_runs")
            num_runs_int = int(num_runs_val) if num_runs_val is not None else None
        else:
            batch_size = None
            prompt_length = None
            config_name = None
            run_mode = "op_benchmark"
            pt_util = _opt_float(tags, "pt_util")
            num_runs_val = _opt_float(tags, "num_runs")
            num_runs_int = int(num_runs_val) if num_runs_val is not None else None

        model = (
            _model_operation_name(op_name, tags) if is_granite else tags.get("model")
        )
        benchmarks.append(
            {
                "benchmark_id": uuid.uuid4().int >> 64,
                "record_type": "model" if is_granite else "op",
                "operation_name": _model_operation_name(op_name, tags)
                if is_granite
                else op_name,
                "model": model,
                "config_name": config_name,
                "input_shapes": None if is_granite else (shapes_str or None),
                "batch_size": batch_size,
                "prompt_length": prompt_length,
                "run_mode": run_mode,
                "total_duration_ms": total_ms,
                "cpu_ms": cpu_ms,
                "spyre_ms": spyre_ms,
                "kernel_mean_ms": kernel_ms,
                "memory_transfer_mean_ms": mem_ms,
                "compile_ms": compile_ms,
                "runtime_ms": runtime_ms,
                "runtime_launch_ms": runtime_launch_ms,
                "mem_size_mb": mem_size_mb,
                "pt_util_percent": pt_util,
                "num_runs": num_runs_int,
                "custom_op_file": None,
                "regression_status": regression_status,
                "measurement": measurement,
                "kernel_scope": kernel_scope,
                "created_at": created_at,
                "created_measured": created_measured,
                "torch_spyre_ms": torch_spyre_ms,
                "ratio": ratio,
                "run_context": {
                    k: tags[k] for k in _RUN_CONTEXT_TAGS if tags.get(k, "") != ""
                },
            }
        )

    # dedup key: bare basename collides across arches and nights. ci_run_id is
    # stable per run, so a re-ingest of the same file is still a no-op.
    run_key = ci_run_id or created_at.strftime("%Y%m%dT%H%M%SZ")
    source_file = "/".join(p for p in (workflow, run_key, xml_path.name) if p)

    run_meta = {
        "source_file": source_file,
        "created_at": created_at,
        "version_info": version_info,
        "workflow": workflow,
        "platform": platform,
    }
    return run_meta, benchmarks


def parse_kernel_xml(
    xml_path: Path, workflow: str = "", ci_run_id: str = "", platform: str = ""
):
    """Parse a per-kernel breakdown XML into (run_meta, list[kernel_row]).

    One testcase is already one row, so unlike parse_benchmark_xml there is no
    grouping or metric pivoting. Every field is read from the testcase's own
    tag properties rather than parsed out of its name.
    """
    tree = etree.parse(str(xml_path))
    root = tree.getroot()

    suite = root.find(".//testsuite")
    if suite is None:
        print(f"  [warn] No <testsuite> in {xml_path.name}", file=sys.stderr)
        return None, []

    created_measured = True
    try:
        created_at = datetime.fromisoformat(
            suite.get("timestamp", "").replace("Z", "+00:00")
        )
    except ValueError:
        created_at = datetime.now(UTC)
        created_measured = False

    version_info = None
    suite_props = suite.find("properties")
    if suite_props is not None:
        for p in suite_props.findall("property"):
            if p.get("name") == "version_info":
                version_info = p.get("value", "").strip() or None
                break

    kernels = []
    for tc in suite.findall(".//testcase"):
        tags = _tag_props(tc)
        kernel_name = tags.get("kernel")
        if not kernel_name:
            print(
                f"  [warn] testcase without a kernel tag: {tc.get('name')}",
                file=sys.stderr,
            )
            continue

        operation_name = tags.get("op", "")
        is_granite = _is_model_record(operation_name, tags)
        num_runs = _opt_float(tags, "num_runs")

        # config__/mode__ carry only full_model|one_block and prefill|decode, so
        # without bs/pl two Granite configs would be indistinguishable here.
        batch_size = prompt_length = None
        if is_granite:
            batch_size, prompt_length = _model_shape(operation_name, tags)

        model = (
            _model_operation_name(operation_name, tags)
            if is_granite
            else tags.get("model")
        )
        kernels.append(
            {
                "kernel_id": uuid.uuid4().int >> 64,
                "record_type": "model" if is_granite else "op",
                "operation_name": _model_operation_name(operation_name, tags)
                if is_granite
                else (operation_name or None),
                "model": model,
                "kernel_name": kernel_name,
                # A section's Total is the sum of its siblings; flagged so
                # queries can aggregate without double-counting.
                "is_total": 1 if kernel_name == "Total" else 0,
                "metric": _null_tag(tags.get("metric")),
                "config_name": _null_tag(tags.get("config")),
                "batch_size": batch_size,
                "prompt_length": prompt_length,
                "run_mode": _null_tag(tags.get("mode"))
                or (None if is_granite else "op_benchmark"),
                "input_shapes": None
                if is_granite
                else _null_tag(tags.get("input_shape")),
                "duration_ms": _opt_float({"t": tc.get("time")}, "t"),
                "torch_spyre_ms": _opt_float(tags, "torch_spyre_ms"),
                "sendnn_ms": _opt_float(tags, "sendnn_ms"),
                "ratio": _opt_float(tags, "ratio"),
                "pt_util_percent": _opt_float(tags, "pt_util"),
                "num_runs": int(num_runs) if num_runs is not None else None,
                "created_at": created_at,
                "created_measured": created_measured,
            }
        )

    run_key = ci_run_id or created_at.strftime("%Y%m%dT%H%M%SZ")
    source_file = "/".join(p for p in (workflow, run_key, xml_path.name) if p)

    run_meta = {
        "source_file": source_file,
        "created_at": created_at,
        "version_info": version_info,
        "workflow": workflow,
        "platform": platform,
        "run_type": "kernel",
    }
    return run_meta, kernels


def _null_tag(value):
    """The perf suite writes the literal 'null'/'N/A' for absent tag values."""
    return None if value in (None, "", "null", "N/A") else value


def _has_provenance_commit(info: dict, key: str) -> bool:
    """True if bare key or a known RPM alias has a non-empty commit str."""
    for candidate in (key,) + _PROVENANCE_KEY_ALIASES.get(key, ()):
        comp = info.get(candidate)
        if not isinstance(comp, dict):
            continue
        commit = comp.get("commit")
        if isinstance(commit, str) and commit.strip() not in _MISSING_COMMIT:
            return True
    return False


def classify_run_quality(version_info: str | None) -> tuple[str, int]:
    """Return (quality, regression_eligible) from testsuite version_info JSON.

    Incomplete provenance is still ingested (visible on Benchmark Runs) but
    must not feed regression views. version may be JSON null; commit must be
    a non-empty Python str. Unparseable / missing version_info is incomplete.
    For flex / deeptools / spyre-comms, bare keys or RPM-style aliases
    (flex/ibm-flex, …) both count (#4896).
    """
    if not version_info:
        return "incomplete", 0
    try:
        info = json.loads(version_info)
    except (TypeError, ValueError):
        return "incomplete", 0
    if not isinstance(info, dict):
        return "incomplete", 0
    for key in _REQUIRED_PROVENANCE_KEYS:
        if not _has_provenance_commit(info, key):
            return "incomplete", 0
    return "valid", 1


def _exit_if_perf_zero(
    trigger_type: str, parsed_benchmarks: int, expected: bool = True
) -> None:
    """Perf ingest that was handed benchmark XML and parsed none of it is a failed validation.

    `parsed_benchmarks` is records the XML produced, including files skipped as
    already ingested. Using the insert counter would fail an idempotent retry.

    `expected` is whether this invocation had benchmark XML to parse at all. The tier
    name alone does not imply it: a perf tier whose measuring leg writes its benchmark
    rows inline (spyre-inference's vLLM legs, which must not publish numbers as
    world-readable artifacts) uploads only test-result XML, so 0 records is that tier's
    steady state rather than lost data. Keyed on the tier, this refused every such
    ingest -- 100% of spyre-inference's perf tier -- after its verdict rows had landed.
    """
    if (trigger_type or "").strip() != "perf" or parsed_benchmarks:
        return
    if not expected:
        print(
            "  trigger-type=perf parsed 0 benchmark records, and no benchmark XML "
            "reached this ingest (the measuring leg writes those rows inline) — not a refusal"
        )
        return
    print(
        "[error] trigger-type=perf parsed 0 benchmark records — refusing ingest=ok",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# ── BENCHMARK ClickHouse insertion ─────────────────────────────────────────
# ---------------------------------------------------------------------------
# schema-v2 benchmark write path. Same dimension+fact split as test_cases /
# test_case_runs, and the SAME derived run_id, which is what finally lets a perf
# number name the artifact it measured: v1 minted run_id = uuid4().int >> 64 per XML
# file, unrecomputable by anyone, and artifact_results.run_id consequently joined
# benchmark_runs.run_id in 0 of 34 rows.
# ---------------------------------------------------------------------------

# Identity discriminators, NOT measurements: these say which benchmark this is, so
# they belong in the dimension's props and in its hash. batch_size is set on 40/40
# model rows and 0/297 op rows -- a discriminator, not a number measured.
_V2_BENCH_PROP_KEYS = (
    "record_type",
    "model",
    "config_name",
    "input_shapes",
    "run_mode",
    "kernel_name",
    "is_total",
    "batch_size",
    "prompt_length",
)
# Deliberately NOT here and NOT in the id hash: `metric`. It selects the backend, so
# the same kernel measured on cpu and on spyre is ONE benchmark with two backend
# rows -- putting it in the identity would split them and make the comparison a
# cross-identity join instead of a self-join.

# Everything the producer measured, keyed verbatim. A Map, not columns: the v1
# sparsity is per record_type (mem_size_mb 152/297 op vs 0/40 model, batch_size the
# inverse), so no wide column set fits and each new metric would need a DDL change.
_V2_BENCH_METRIC_KEYS = (
    "total_duration_ms",
    "cpu_ms",
    "spyre_ms",
    "kernel_mean_ms",
    "memory_transfer_mean_ms",
    "compile_ms",
    "runtime_ms",
    "runtime_launch_ms",
    "mem_size_mb",
    "pt_util_percent",
    "duration_ms",
    "sendnn_ms",
    "ratio",
)
# Scope is only on kernel and memory. When a report carries kernel_scope, those
# two metrics get their own benchmark_id (measurement + kernel_scope in the
# hash) so region and request do not share a baseline. Wall-clock stays on the
# unscoped id: flipping the kernel headline must not move its history.
# measurement alone (no scope) stays on one id for every metric, so generate-v1
# does not share a baseline with a legacy file. Absent both: one entry, same
# disc_keys as before (sendnn / pre-generate reports).
_SCOPE_METRIC_KEYS = ("kernel_mean_ms", "memory_transfer_mean_ms")
# Not stored: torch_spyre_ms is the tsp time of the case whose tags were read, so it only
# ever repeats duration_ms (kernel rows) or total_duration_ms (report rows).

# The harness writes 0.0 for these when it did not capture them (no trace, no compile or
# launch timing), so a report where every record has 0 carries no measurement of them.
_ZERO_WHEN_UNCAPTURED = (
    "pt_util_percent",
    "compile_ms",
    "runtime_ms",
    "runtime_launch_ms",
)


# In the benchmark_id hash, not merely in props: one operation_name occurs at more
# than one record_type in prod (granite as model AND op, matmul/attention likewise),
# and the config keys separate the granite variants, so hashing name+tags alone
# merges genuinely different benchmarks into one identity.
_V2_BENCH_ID_KEYS = (
    "record_type",
    "config_name",
    "input_shapes",
    "run_mode",
    "kernel_name",
    "is_total",
)


_BENCH_TABLES = (schema_model.BENCHMARKS, schema_model.BENCHMARK_RUNS)


def _v2_unavailable(
    failed: list, name: str, db: str, tables: str = "benchmark"
) -> None:
    failed.append(name)
    print(
        f"  [error] {name} not written: the {db} {tables} tables are absent, incomplete "
        "or not readable by this login",
        file=sys.stderr,
    )


def _already_ingested_v2(
    client, db, run_id, component, kind, source_file, failed, incomplete, name
):
    """True when the report is already in v2; None when the read itself failed (recorded as a v2 failure)."""
    try:
        return benchmarks_already_ingested(
            client, db, run_id, component, kind, source_file
        )
    except Exception as err:
        failed.append(name)
        incomplete.add(str(run_id))
        print(f"  [warn] v2 dedup read failed: {err!r}", file=sys.stderr)
        return None


def benchmark_tables_present(client, db: str) -> bool:
    """Both benchmark tables exist in `db` AND carry every column the writer inserts.

    Delegates the existence+column diff to the shared tables_present so the
    functional-test and benchmark write paths get the same drift protection; only the
    per-table warning naming the missing columns is specific to this call site.
    """
    if tables_present(client, db, tables=_BENCH_TABLES):
        return True
    for t in _BENCH_TABLES:
        if not bool(client.command(f"EXISTS TABLE {t.qualified(db)}")):
            print(
                f"  [warn] v2 skipped: {db}.{t.name} does not exist "
                "-- apply the v2 benchmark DDL",
                file=sys.stderr,
            )
            continue
        rows = client.query(
            "SELECT name FROM system.columns "
            "WHERE database = {db:String} AND table = {t:String}",
            parameters={"db": db, "t": t.name},
        ).result_rows
        missing = sorted(set(t.columns) - {r[0] for r in rows})
        if missing:
            print(
                f"  [warn] v2 skipped: {db}.{t.name} is missing {', '.join(missing)} "
                "-- apply the v2 benchmark DDL",
                file=sys.stderr,
            )
    return False


# perf_kernels.metric is the real backend axis: cpu_kernel_ms on 16,734 prod rows,
# spyre_kernel_ms on 3,475. Its torch_spyre_ms/sendnn_ms/ratio columns are NULL on all
# 20,209 rows, so the comparison v1 looks like it stores was never actually written.
_BACKEND_BY_METRIC = {
    "cpu_kernel_ms": "cpu",
    "spyre_kernel_ms": "spyre",
    "sendnn_ms": "sendnn",
}


def _bench_backend(rec: dict) -> str:
    """Which implementation produced these numbers, so the same benchmark measured on
    two backends compares by self-join instead of by a stored ratio that can disagree
    with its operands."""
    metric = (rec.get("metric") or "").strip()
    if metric in _BACKEND_BY_METRIC:
        return _BACKEND_BY_METRIC[metric]
    if rec.get("sendnn_ms") is not None and rec.get("torch_spyre_ms") is None:
        return "sendnn"
    # report.xml records are torch-spyre's own run on the card.
    return "spyre"


def _bench_entry(
    rec: dict, metric_keys, disc_keys, extra_props=(), run_props: dict | None = None
) -> dict:
    """One writer entry for `rec`, keeping only `metric_keys` and hashing `disc_keys`.

    `run_props` (e.g. run.purpose) is merged into the entry's run-level props with
    the report's own time and how the model ran; none of that reaches the identity.
    """
    num_runs = rec.get("num_runs")
    prop_keys = _V2_BENCH_PROP_KEYS + tuple(extra_props)
    # The report's own time (testsuite timestamp), so a late or back-filled ingest is still
    # dated by the measurement: v_benchmark_results_enriched reads run_ts from run_utc.
    created = rec.get("created_at")
    row_run_props = {
        # Not when the report had no timestamp of its own: created_at is then the ingest's
        # clock, and a back-filled run would be dated by the day it was loaded.
        **(
            {"run_utc": created.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")}
            if isinstance(created, datetime)
            and created.tzinfo
            and rec.get("created_measured", True)
            else {}
        ),
        # how the model was run (cards, PVC storage): per row, never identity
        **(rec.get("run_context") or {}),
        **(run_props or {}),
    }
    props = {
        k: str(rec[k])
        for k in prop_keys
        if rec.get(k) is not None and str(rec[k]) != ""
    }
    model_val = rec.get("model") or (
        rec.get("operation_name") if rec.get("record_type") == "model" else None
    )
    if model_val and "model" not in props:
        props["model"] = str(model_val)
    return {
        "name": rec.get("operation_name") or "",
        "tags": sorted({t for t in (rec.get("tags") or []) if t}),
        "backend": _bench_backend(rec),
        "props": props,
        "measurements": {
            k: [float(rec[k])] for k in metric_keys if rec.get(k) is not None
        },
        "iterations": int(num_runs) if num_runs is not None else 0,
        "disc": rec,
        "disc_keys": disc_keys,
        **({"run_props": row_run_props} if row_run_props else {}),
    }


def _purpose_value(raw: str) -> str:
    """The validated, lower-cased run purpose, or '' when none was given."""
    value = (raw or "").strip().lower()
    if value and not (
        len(value) <= 32
        and value[0].isalpha()
        and all(c.isascii() and (c.isalnum() or c in "-_") for c in value)
    ):
        raise SystemExit(
            f"--purpose {raw!r}: use lower-case letters, digits, '-' or '_' (at most 32)"
        )
    return value


def _purpose_props(args) -> dict:
    """run.purpose as a run-level prop; baseline eligibility reads it (schema 62/85)."""
    value = _purpose_value(getattr(args, "purpose", ""))
    return {"run.purpose": value} if value else {}


def _attr_pair(value: str) -> tuple:
    """KEY=VALUE under the `subject.` root, which is the only class this flag may write."""
    key, sep, val = value.partition("=")
    key, val = key.strip(), val.strip()
    if not (sep and key):
        raise argparse.ArgumentTypeError(f"wants KEY=VALUE, got {value!r}")
    if not key.startswith(SUBJECT_ROOT):
        raise argparse.ArgumentTypeError(
            f"{key!r}: a subject attribute key starts with {SUBJECT_ROOT!r}"
        )
    return key, val


def _subject_attr_props(args) -> dict:
    """The subject's attrs as run-level props, under the keys the engine already writes them by.

    The engine records these itself on the one bundle kind that carries a Result (`bench`), but a
    run ingested as measurements -- the perf XML, or a vLLM/benchmarks bundle -- has no Result and
    so no record of which commit each component was at. The flag is how a caller supplies them.
    """
    return {k: v for k, v in sorted(getattr(args, "subject_attr", None) or []) if v}


def _bundle_run_props(args) -> dict:
    """The run-level facts a bundle kind has to carry as bundle props, under the keys the engine
    writes them by.

    A bundle kind with no Result of its own -- vLLM, benchmarks -- has no run_props document to
    merge run-level facts into, and `extra` is the one channel into props. Both of these need it:
    the subject's attrs (which commit each component was at) and the run's cadence. Without the
    cadence the rows reach the warehouse with no `run.purpose`, which reads as baseline-eligible
    but names no cadence, so no purpose-scoped reader can tell what the run was.
    """
    attrs = _subject_attr_props(args)
    purpose = _purpose_value(getattr(args, "purpose", ""))
    return {**attrs, "run.purpose": purpose} if purpose else attrs


def _refuse_purpose(why: str) -> None:
    """--purpose that cannot reach benchmark_runs.props is an error, not a silent drop."""
    print(f"  [error] --purpose cannot be recorded: {why}", file=sys.stderr)
    sys.exit(2)


def _purpose_state(args) -> dict:
    return args.__dict__.setdefault("_purpose_state", {"rows": 0, "skips": 0})


def _purpose_skipped(args, why: str) -> None:
    if getattr(args, "purpose", ""):
        _purpose_state(args)["skips"] += 1
        print(
            f"  [warn] --purpose {args.purpose} not recorded for this file: {why}",
            file=sys.stderr,
        )


# The model list a run was measured against (hf-adapters tests/model_lists/perf.yaml at one commit), as the
# runner recorded it: kept as run props on every row of the run, so the list changes with the commit the run
# used and a page can name that commit. Never part of a benchmark's identity.
MODEL_LIST_PREFIX = "model_list."


def _model_list_props(args) -> dict:
    """{model_list.name, .commit, .source, .models (comma-joined)} from --model-list-json; {} without it."""
    path = getattr(args, "model_list_json", "") or ""
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    models = [str(m).strip() for m in data.get("models") or [] if str(m).strip()]
    if not data.get("name") or not models:
        raise SystemExit(
            f"--model-list-json {path}: needs a name and a non-empty models list"
        )
    out = {
        f"{MODEL_LIST_PREFIX}name": str(data["name"]),
        f"{MODEL_LIST_PREFIX}models": ", ".join(models),
    }
    for key in ("commit", "source", "committed_at"):
        if data.get(key):
            out[f"{MODEL_LIST_PREFIX}{key}"] = str(data[key])
    return out


def _run_level_props(args) -> dict:
    """Every run-level prop a CLI flag gives: run.purpose, the model list and the subject's attrs."""
    return {
        **_purpose_props(args),
        **_model_list_props(args),
        **_subject_attr_props(args),
    }


def _workload_description(path: str) -> dict:
    """The producer's RUN.json from --workload-json; {} without the flag. It must be a JSON object."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise SystemExit(
            f"--workload-json {path}: needs a JSON object, got {type(data).__name__}"
        )
    return data


def _bench_entries(records: list, run_props: dict | None = None) -> list:
    """This producer's perf records in the shared writer's entry shape.

    Measurements become single-element ARRAYS: benchmark_runs stores a metric's samples, and
    this harness reports one pre-averaged value per metric, so `iterations` carries the n
    behind it.

    `run_props` (e.g. run.purpose) is merged into every entry's run-level props; it never
    reaches the benchmark identity.

    Dropped from v2 deliberately: regression_status and ratio (verdicts with no recorded
    baseline -- derived in v_benchmark_metric_verdicts / v_benchmark_backend_compare instead), and
    every run-context column (reached through run_id).
    """
    uncaptured = {
        k
        for k in _ZERO_WHEN_UNCAPTURED
        if all(rec[k] == 0 for rec in records if rec.get(k) is not None)
    }
    entries = []
    for rec in records:
        metrics = tuple(k for k in _V2_BENCH_METRIC_KEYS if k not in uncaptured)
        measurement = rec.get("measurement")
        kernel_scope = rec.get("kernel_scope")
        if kernel_scope:
            wall_keys = tuple(k for k in metrics if k not in _SCOPE_METRIC_KEYS)
            scope_keys = tuple(k for k in metrics if k in _SCOPE_METRIC_KEYS)
            wall_disc = _V2_BENCH_ID_KEYS + (("measurement",) if measurement else ())
            if wall_keys and any(rec.get(k) is not None for k in wall_keys):
                entries.append(
                    _bench_entry(
                        rec,
                        wall_keys,
                        wall_disc,
                        ("measurement",) if measurement else (),
                        run_props,
                    )
                )
            if scope_keys and any(rec.get(k) is not None for k in scope_keys):
                scope_extra = tuple(
                    k for k in ("measurement", "kernel_scope") if rec.get(k)
                )
                entries.append(
                    _bench_entry(
                        rec,
                        scope_keys,
                        _V2_BENCH_ID_KEYS + scope_extra,
                        scope_extra,
                        run_props,
                    )
                )
            continue
        disc = _V2_BENCH_ID_KEYS + (("measurement",) if measurement else ())
        extra = ("measurement",) if measurement else ()
        entries.append(_bench_entry(rec, metrics, disc, extra, run_props))
    return entries


# ---------------------------------------------------------------------------


# quality / regression_eligible come from a spyre-dashboard migration.
# Soft-omit rather than ALTER ADD when they have not been applied (forward runs).
_BENCHMARK_RUN_OPTIONAL_COLUMNS = (
    "run_type",
    "quality",
    "regression_eligible",
)

# Backfill scalars for Spyre View Run Evidence. When a run carries these, they
# are REQUIRED — soft-omitting then inserting would source_file-dedup a later
# retry and permanently lose the metadata. Check before insert; fail until present.
_BENCHMARK_RUN_BACKFILL_COLUMNS = (
    "is_backfill",
    "historical_measurement_timestamp",
    "replay_timestamp",
)


class BackfillSchemaIncomplete(RuntimeError):
    """benchmark_runs is missing columns required for a deliberate backfill insert."""


def parse_historical_measurement(value: str) -> datetime:
    """Parse YYYY-MM-DD as UTC midnight. Rejects unpadded dates (e.g. 2026-9-6)."""
    raw = (value or "").strip()
    if len(raw) != 10 or raw[4] != "-" or raw[7] != "-":
        raise ValueError(f"historical measurement must be YYYY-MM-DD, got {value!r}")
    y, m, d = raw.split("-")
    if not (y.isdigit() and m.isdigit() and d.isdigit()):
        raise ValueError(f"historical measurement must be YYYY-MM-DD, got {value!r}")
    if len(y) != 4 or len(m) != 2 or len(d) != 2:
        raise ValueError(f"historical measurement must be YYYY-MM-DD, got {value!r}")
    try:
        return datetime(int(y), int(m), int(d), tzinfo=UTC)
    except ValueError as e:
        raise ValueError(
            f"historical measurement must be YYYY-MM-DD, got {value!r}"
        ) from e


def parse_replay_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 / ClickHouse-friendly timestamp to aware UTC datetime.

    Rejects date-only values (e.g. ``2026-10-07``): fromisoformat would accept
    them as midnight, which is not a real replay wall-clock. Require a time
    component (``T`` or a space before HH:MM).
    """
    raw = (value or "").strip()
    if not raw:
        raise ValueError(f"replay timestamp must be non-empty ISO-8601, got {value!r}")
    # Date-only YYYY-MM-DD — fromisoformat accepts it as 00:00:00; refuse.
    if "T" not in raw and " " not in raw:
        raise ValueError(
            f"replay timestamp must include a time component (not date-only), got {value!r}"
        )
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as e:
        raise ValueError(f"replay timestamp must be ISO-8601, got {value!r}") from e
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _require_nonblank_cli(name: str, value) -> str | None:
    """None = option omitted; non-None must strip to a non-empty value or raise.

    Distinguishes omitted (forward nightly) from ``--flag ' '`` / ``--flag ''``,
    which must fail before connect so source_file dedup cannot lock out a retry.
    """
    if value is None:
        return None
    stripped = str(value).strip()
    if not stripped:
        raise ValueError(
            f"{name} was supplied blank (whitespace/empty); "
            f"omit the flag for a forward run, or pass a real value"
        )
    return stripped


def build_backfill_meta(
    *,
    is_backfill: bool = False,
    historical_measurement=None,
    replay_timestamp=None,
) -> dict:
    """Parse CLI backfill args once. Empty dict = forward nightly (no scalars).

    ``None`` means the option was omitted. A supplied blank (``''`` / ``' '``)
    raises ValueError before any ClickHouse connect or XML write. Does not touch
    created_at — historical day lives only in historical_measurement_timestamp.
    """
    hist = _require_nonblank_cli("--historical-measurement", historical_measurement)
    replay = _require_nonblank_cli("--replay-timestamp", replay_timestamp)
    if not is_backfill and hist is None and replay is None:
        return {}
    meta: dict = {}
    if is_backfill or hist is not None or replay is not None:
        # Timestamps without the flag still mark the row; drawer needs the bit.
        meta["is_backfill"] = 1
    if is_backfill and hist is None:
        print(
            "  [warn] --is-backfill without --historical-measurement — "
            "drawer Historical measurement will be empty",
            file=sys.stderr,
        )
    if hist is not None:
        meta["historical_measurement_timestamp"] = parse_historical_measurement(hist)
    if replay is not None:
        meta["replay_timestamp"] = parse_replay_timestamp(replay)
    return meta


def apply_backfill_meta(run_meta: dict, meta: dict) -> None:
    """Merge pre-parsed backfill scalars onto a benchmark/kernel run_meta."""
    if meta:
        run_meta.update(meta)


def apply_backfill_args(
    run_meta: dict,
    *,
    is_backfill: bool = False,
    historical_measurement=None,
    replay_timestamp=None,
) -> None:
    """Parse + attach backfill scalars (test helper; main uses build_backfill_meta)."""
    apply_backfill_meta(
        run_meta,
        build_backfill_meta(
            is_backfill=is_backfill,
            historical_measurement=historical_measurement,
            replay_timestamp=replay_timestamp,
        ),
    )


def _naive_utc(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _run_meta_wants_backfill(run_meta: dict) -> bool:
    return any(k in run_meta for k in _BENCHMARK_RUN_BACKFILL_COLUMNS)


def require_backfill_columns(client, run_meta: dict) -> None:
    """Raise BackfillSchemaIncomplete if run_meta needs columns the table lacks.

    Must run before insert so a missing-migration attempt does not write a row
    that source_file-dedup would block on retry after the schema migration.
    """
    if not _run_meta_wants_backfill(run_meta):
        return
    absent = _absent_columns(client, "benchmark_runs", _BENCHMARK_RUN_BACKFILL_COLUMNS)
    if absent:
        raise BackfillSchemaIncomplete(
            "benchmark_runs missing backfill columns "
            f"{', '.join(sorted(absent))} — apply the dashboard migration "
            "before retrying; not inserting so source_file stays free"
        )


def insert_benchmark_run(client, run_id: int, run_meta: dict) -> None:
    # Refuse to soft-drop backfill scalars: that would lock out a corrected retry.
    require_backfill_columns(client, run_meta)

    quality, eligible = classify_run_quality(run_meta.get("version_info"))
    values = {
        "run_id": run_id,
        "source_file": run_meta["source_file"],
        "version_info": run_meta.get("version_info"),
        "created_at": run_meta["created_at"].replace(tzinfo=None),
        "workflow": run_meta.get("workflow", ""),
        "platform": run_meta.get("platform", ""),
        # Marks the two kernel rows so they don't read as runs that measured
        # nothing. Dropped when the migration adding it has not been applied.
        "run_type": run_meta.get("run_type", "benchmark"),
        "quality": quality,
        "regression_eligible": eligible,
    }
    # Backfill scalars only when the caller set them — forward nightly omit so
    # CH defaults (0 / NULL) keep the drawer Unavailable.
    if "is_backfill" in run_meta:
        values["is_backfill"] = int(run_meta["is_backfill"])
    if "historical_measurement_timestamp" in run_meta:
        values["historical_measurement_timestamp"] = _naive_utc(
            run_meta["historical_measurement_timestamp"]
        )
    if "replay_timestamp" in run_meta:
        values["replay_timestamp"] = _naive_utc(run_meta["replay_timestamp"])
    columns = list(values)
    absent = _absent_columns(client, "benchmark_runs", _BENCHMARK_RUN_OPTIONAL_COLUMNS)
    if absent:
        print(
            f"  [warn] benchmark_runs has no {', '.join(sorted(absent))} — "
            "storing this run without them. Apply the spyre-dashboard "
            "migration to capture them.",
            file=sys.stderr,
        )
        columns = [c for c in columns if c not in absent]
    client.insert(
        "benchmark_runs",
        [[values[c] for c in columns]],
        column_names=columns,
    )


_PERF_BENCHMARK_COLUMNS = [
    "benchmark_id",
    "run_id",
    "record_type",
    "operation_name",
    "config_name",
    "input_shapes",
    "batch_size",
    "prompt_length",
    "run_mode",
    "total_duration_ms",
    "cpu_ms",
    "spyre_ms",
    "kernel_mean_ms",
    "memory_transfer_mean_ms",
    "compile_ms",
    "runtime_ms",
    "mem_size_mb",
    "pt_util_percent",
    "num_runs",
    "custom_op_file",
    "regression_status",
    "created_at",
]

# Added to perf_benchmarks by a spyre-dashboard migration, which deploys
# independently of this script. See insert_perf_benchmarks.
_PERF_BENCHMARK_OPTIONAL_COLUMNS = ("compile_ms", "runtime_ms", "mem_size_mb")


def _absent_columns(client, table: str, columns) -> set[str]:
    rows = client.query(
        "SELECT name FROM system.columns "
        "WHERE database = currentDatabase() AND table = {t:String}",
        parameters={"t": table},
    ).result_rows
    present = {r[0] for r in rows}
    return {c for c in columns if c not in present}


def _table_exists(client, table: str, db: str = "") -> bool:
    """Does `table` exist in `db` (default: the connection's own database)?

    Explicit db rather than currentDatabase(): one client now serves both generations, so
    "which database" is a property of the CALL, not of the connection.
    """
    rows = client.query(
        "SELECT count() FROM system.tables "
        "WHERE database = {db:String} AND name = {t:String}",
        parameters={"db": db or client.database, "t": table},
    ).result_rows
    return bool(rows and rows[0][0])


def insert_perf_benchmarks(client, run_id: int, benchmarks: list[dict]) -> None:
    if not benchmarks:
        return

    columns = list(_PERF_BENCHMARK_COLUMNS)

    # Drop the op-cost columns rather than failing when the migration adding them
    # has not been applied to this database. The benchmark_runs row is already
    # committed by now and the dedup check keys on it, so raising here would skip
    # the run on every retry and lose its metrics for good.
    absent = _absent_columns(
        client, "perf_benchmarks", _PERF_BENCHMARK_OPTIONAL_COLUMNS
    )
    if absent:
        print(
            f"  [warn] perf_benchmarks has no {', '.join(sorted(absent))} — "
            f"storing this run without them. Apply the spyre-dashboard migration "
            f"to capture them.",
            file=sys.stderr,
        )
        columns = [c for c in columns if c not in absent]

    def cell(b: dict, column: str):
        if column == "run_id":
            return run_id
        if column == "created_at":
            return b["created_at"].replace(tzinfo=None)
        return b[column]

    client.insert(
        "perf_benchmarks",
        [[cell(b, c) for c in columns] for b in benchmarks],
        column_names=columns,
    )


# perf_kernels and benchmark_runs.run_type come from a spyre-dashboard migration,
# not from this script. The two repos deploy independently, so the inserts below
# check what the target database actually has and degrade with a warning rather
# than raise: the benchmark_runs row is committed before the kernel insert and the
# dedup check keys on it, so raising would skip the run on every retry.
_PERF_KERNEL_COLUMNS = [
    "kernel_id",
    "run_id",
    "record_type",
    "operation_name",
    "kernel_name",
    "is_total",
    "metric",
    "config_name",
    "batch_size",
    "prompt_length",
    "run_mode",
    "input_shapes",
    "duration_ms",
    "torch_spyre_ms",
    "sendnn_ms",
    "ratio",
    "pt_util_percent",
    "num_runs",
    "created_at",
]


def insert_perf_kernels(client, run_id: int, kernels: list[dict]) -> None:
    if not kernels:
        return
    client.insert(
        "perf_kernels",
        [
            [
                k["kernel_id"],
                run_id,
                k["record_type"],
                k["operation_name"],
                k["kernel_name"],
                k["is_total"],
                k["metric"],
                k["config_name"],
                k["batch_size"],
                k["prompt_length"],
                k["run_mode"],
                k["input_shapes"],
                k["duration_ms"],
                k["torch_spyre_ms"],
                k["sendnn_ms"],
                k["ratio"],
                k["pt_util_percent"],
                k["num_runs"],
                k["created_at"].replace(tzinfo=None),
            ]
            for k in kernels
        ],
        column_names=_PERF_KERNEL_COLUMNS,
    )


# ---------------------------------------------------------------------------
# TEST-RESULT XML
# ---------------------------------------------------------------------------


def classify_testcase(tc_el):
    failure_el = tc_el.find("failure")
    error_el = tc_el.find("error")
    skipped_el = tc_el.find("skipped")

    if error_el is not None:
        msg = (error_el.get("message", "") + "\n" + (error_el.text or "")).strip()
        return "error", msg

    if failure_el is not None:
        ftype = (failure_el.get("type") or "").lower()
        msg = (failure_el.get("message", "") + "\n" + (failure_el.text or "")).strip()
        if "xfail" in ftype:
            return "xpass", msg
        return "failed", msg

    if skipped_el is not None:
        stype = (skipped_el.get("type") or "").lower()
        msg = (skipped_el.get("message") or skipped_el.text or "").strip()
        if "xfail" in stype:
            return "xfail", msg
        return "skipped", msg

    return "passed", ""


def extract_op_dtype_platform(name: str, properties: list[tuple[str, str]]):
    op_name = ""
    dtype = ""
    platform = ""
    for pname, pvalue in properties:
        if pname.startswith("op__"):
            op_name = pname[4:]
        elif pname.startswith("dtype__"):
            dtype = pname[7:]
        elif pname.startswith("platform__"):
            platform = pname[10:]
        elif pname == "tag":
            if pvalue.startswith("op__"):
                op_name = pvalue[4:]
            elif pvalue.startswith("dtype__"):
                dtype = pvalue[7:]
            elif pvalue.startswith("platform__"):
                platform = pvalue[10:]

    if not dtype:
        for d in [
            "float16",
            "float32",
            "float64",
            "bfloat16",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "bool",
            "complex64",
            "complex128",
        ]:
            if d in name:
                dtype = d
                break
    return op_name, dtype, platform


def parse_test_xml(xml_path: Path):
    tree = etree.parse(str(xml_path))
    root = tree.getroot()

    suites = root.findall(".//testsuite")
    if not suites:
        print(f"  [warn] No <testsuite> found in {xml_path.name}", file=sys.stderr)
        return None, []

    suite = suites[0]
    suite_attrs = suite.attrib

    ts_str = suite_attrs.get("timestamp", "")
    try:
        triggered_at = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        triggered_at = datetime.now(UTC)

    # One row per exact (classname, name); a repeat is a re-run, so the last attempt wins
    # and the earlier attempts are kept only as its result.reruns count.
    testcases = suite.findall(".//testcase")
    names = error_case_names(
        (
            (tc.get("classname", ""), tc.get("name", ""), classify_testcase(tc)[0])
            for tc in testcases
        ),
        xml_path.stem,
    )
    by_key: dict = {}
    seen: Counter = Counter()
    for tc, name in zip(testcases, names):
        key = (tc.get("classname", ""), name)
        by_key[key] = tc
        seen[key] += 1
    raw_cases = []
    for key, tc in by_key.items():
        status, fail_msg = classify_testcase(tc)
        properties = extract_properties(tc)
        if seen[key] > 1:
            properties = [*properties, ("result.reruns", str(seen[key] - 1))]
        op_name, dtype, platform = extract_op_dtype_platform(key[1], properties)
        raw_cases.append(
            {
                "case_id": str(uuid.uuid4()),
                "classname": key[0],
                "name": key[1],
                "op_name": op_name,
                "dtype": dtype,
                "platform": platform,
                "status": status,
                "duration_s": float(tc.get("time", 0) or 0),
                "fail_message": fail_msg,
                "properties": properties,
                "_is_bare": (status == "passed"),
                "triggered_at": triggered_at,
            }
        )

    promote_xpass(raw_cases, suite_attrs)

    counts = Counter(c["status"] for c in raw_cases)
    platform = next((c["platform"] for c in raw_cases if c["platform"]), "")
    run = {
        "suite_name": suite_attrs.get("name", xml_path.stem),
        "filename": xml_path.name,
        "platform": platform,
        "triggered_at": triggered_at,
        "total_tests": len(raw_cases),
        "passed": counts.get("passed", 0),
        # error is counted INSIDE failed on purpose, and `errors` below is a subset,
        # not an additional bucket: passed+failed+skipped+xfail+xpass must equal
        # total_tests, which holds on all 341,161 prod test_runs rows. Splitting error
        # out of failed would break that invariant for every consumer.
        "failed": counts.get("failed", 0) + counts.get("error", 0),
        "skipped": counts.get("skipped", 0),
        "xfail": counts.get("xfail", 0),
        "errors": counts.get("error", 0),
        "xpass": counts.get("xpass", 0),
        "duration_s": float(suite_attrs.get("time", 0) or 0),
    }
    return run, raw_cases


# ---------------------------------------------------------------------------
# ── TEST-RESULT ClickHouse insertion (unchanged) ───────────────────────────
# ---------------------------------------------------------------------------


def insert_run(client, run_id: str, run: dict, args):
    client.insert(
        "test_runs",
        [
            [
                run_id,
                args.workflow,
                run["suite_name"],
                run["filename"],
                run["platform"],
                args.branch,
                (args.sha or "").ljust(40)[:40],
                int(args.pr_number) if args.pr_number.strip() else 0,
                _runner_run_id(args, run_id),
                run["triggered_at"].replace(tzinfo=None),
                run["total_tests"],
                run["passed"],
                run["failed"],
                run["skipped"],
                run["xfail"],
                run["errors"],
                run["xpass"],
                run["duration_s"],
                getattr(args, "trigger_type", "") or "unknown",
            ]
        ],
        column_names=[
            "run_id",
            "workflow",
            "suite_name",
            "filename",
            "platform",
            "branch",
            "commit_sha",
            "pr_number",
            "runner_run_id",
            "triggered_at",
            "total_tests",
            "passed",
            "failed",
            "skipped",
            "xfail",
            "errors",
            "xpass",
            "duration_s",
            "test_type",
        ],
    )


def _count_rows(client, sql: str, params: dict) -> int:
    """Row count for a v1 insert's scope. Another writer sharing the scope makes a failed
    batch look kept, which fails safe as BatchAmbiguous; case ids cannot narrow it (fresh
    uuids, and a 35k-id list exceeds http_max_field_value_size)."""
    return int(client.query(sql, parameters=params).result_rows[0][0])


def insert_cases(client, run_id: str, cases: list[dict], workflow: str = ""):
    if not cases:
        return
    insert_chunks(
        client,
        "test_cases",
        [
            [
                run_id,
                c["case_id"],
                c["classname"],
                c["name"],
                c["op_name"],
                c["dtype"],
                c["status"],
                c["duration_s"],
                c["fail_message"][:8192],
                c["triggered_at"].replace(tzinfo=None),
                workflow,
            ]
            for c in cases
        ],
        column_names=[
            "run_id",
            "case_id",
            "classname",
            "name",
            "op_name",
            "dtype",
            "status",
            "duration_s",
            "fail_message",
            "triggered_at",
            "workflow",
        ],
        already_landed=lambda: _count_rows(
            client,
            "SELECT count() FROM test_cases WHERE run_id = {r:String} AND workflow = {w:String}",
            {"r": run_id, "w": workflow},
        ),
    )


def insert_properties(client, run_id: str, cases: list[dict]):
    rows = [
        {
            "run_id": run_id,
            "case_id": c["case_id"],
            "prop_name": pname,
            "prop_value": pvalue,
            "triggered_at": c["triggered_at"],
        }
        for c in cases
        for pname, pvalue in c["properties"]
    ]
    if rows:
        insert_chunks(
            client,
            "run_properties",
            [
                [
                    r["run_id"],
                    r["case_id"],
                    r["prop_name"],
                    r["prop_value"],
                    r["triggered_at"].replace(tzinfo=None),
                ]
                for r in rows
            ],
            column_names=[
                "run_id",
                "case_id",
                "prop_name",
                "prop_value",
                "triggered_at",
            ],
            already_landed=lambda: _count_rows(
                client,
                "SELECT count() FROM run_properties WHERE run_id = {r:String}",
                {"r": run_id},
            ),
        )


# ---------------------------------------------------------------------------
# ── SCHEMA v2: test_cases + test_case_runs ─────────────────────────────────
#
# ADDITIVE. Everything above still writes the v1 tables exactly as before; this
# path writes the two v2 tables alongside them and is skipped entirely if they do
# not exist, so the script is safe to deploy before the v2 migration lands.
#
# Both ids are DERIVED, never minted. Four writers (this script, the two sibling
# product ingests, and the orchestrator's pushToClickhouse.pushArtifactResult)
# compute them independently with no threading contract -- which is the only thing
# that makes the tables joinable: v1 minted four unrelated identity schemes and
# artifact_results.run_id consequently joined test_runs.run_id in 2 of 1,266 rows.
#
# BYTE-EXACTNESS IS THE CONTRACT. Disagree about the namespace, the separator, the
# field order or the normalisation and you mint a different uuid for the same row --
# and an orphaned row is indistinguishable from "no tests ran", so the failure is
# silent. The reference implementation, its rule list and the golden values every
# port must reproduce live in spyre-frameworks pipelines/lib/run_identity.py and
# pipelines/lib/test_run_identity.py. Keep this block in sync with it.
# ---------------------------------------------------------------------------

# The product this script ingests for by DEFAULT. Replaces v1's hf_/si_ table-name prefixes:
# one v2 table pair serves all three products, discriminated by this column. It is also a
# test_case_id hash input, so it cannot drift from the identity it is stamped on.
#
# A default, not a constant: a test cell may run ANOTHER component's suite through this script
# (hf-adapters' perf cell already does -- `ingest_script: ../torch-spyre/.github/scripts/
# ingest_xml.py` in its config.yaml), and hardcoding the owner stamped those rows
# 'torch-spyre'. Because component is a test_case_id hash input, that does not merely
# mislabel: the same test reconciles to a DIFFERENT identity depending on whose script ran it,
# and the docstring's own rule (group trends on (component, classname, name)) then splits one
# suite across two components. --component lets the caller name the component whose suite this
# actually is; product-test already knows it (config.yaml's `PRODUCT`).
COMPONENT_DEFAULT = "torch-spyre"


def copy_reused_cases(client, db: str, run_id: str, component: str, covered) -> int:
    """Copy a covering run's case rows into THIS run, so a delta run reports its whole tier.

    A delta run executes only the set difference of a tier -- measured on torch-spyre, a
    regression run that reuses integration runs 75 of 136 configs, and 19 of 136 if it also
    reuses unit. The other rows would simply be absent, so every reader sees a small green
    run instead of a fully covered tier. Writing them makes `GROUP BY run_id` correct with
    no union view and nothing for the UI to know about.

    `props['ran_in']` is PRESERVED, never overwritten with this run_id. That is what makes
    this recursive for free: a copy of a copy still names the run that really executed the
    case, so there is no chain to walk and no cycle to guard against.

    `covered` is [(tier, covering_run_id), ...]. Idempotent by the same dedup the executed
    rows use -- (component, run_id, props['source_file']) -- because the copies land under a
    NEW run_id, so re-running refuses them rather than doubling the counts.
    """
    if not covered:
        return 0
    total = 0
    runs = schema_model.TEST_CASE_RUNS.qualified(db)
    for tier, src_run in covered:
        if not src_run:
            continue
        # Guard on the SOURCE run, not the tier: cases_already_ingested keys on
        # props['source_file'], which these copies inherit from the source row, so it cannot
        # see a re-copy -- without a guard here a second call doubled 4 rows to 8.
        #
        # Keyed on ran_in rather than on the tier tag because the tags OVERLAP: the same case
        # commonly carries testtype__integration AND testtype__regression, so a tier-keyed
        # check refused a legitimate second tier copy from the same run. Asking "have this
        # run's rows already arrived here" is the question that actually needs answering, and
        # a second tier from the same source adds no rows anyway -- the case set is already
        # present, which is exactly the dedup this table needs.
        already = client.query(
            f"SELECT count() FROM {runs} "
            "WHERE run_id = {run_id:UUID} AND component = {component:String} "
            "  AND props['ran_in'] = {src:String}",
            parameters={"run_id": run_id, "component": component, "src": str(src_run)},
        ).result_rows
        if already and already[0][0] > 0:
            print(
                f"  v2: cases from {src_run} already present in {run_id} "
                f"({already[0][0]} rows) -- skipping {tier}",
                file=sys.stderr,
            )
            continue
        # Only the cases carrying this tier's tag: the covering run may have executed a
        # wider set, and importing all of it would credit this tier with foreign cases.
        client.command(
            f"INSERT INTO {runs} "
            "(run_id, test_case_id, component, status, duration_s, fail_message, props, tags, "
            "measurements) "
            "SELECT {run_id:UUID}, cr.test_case_id, cr.component, cr.status, cr.duration_s, "
            # mapContains rather than a bare lookup: an older row predating ran_in has no
            # such key, and defaulting it to the SOURCE run keeps that row honest instead of
            # silently claiming this run executed it.
            "       cr.fail_message, "
            "       mapUpdate(cr.props, map('ran_in', "
            "           if(mapContains(cr.props,'ran_in'), cr.props['ran_in'], toString(cr.run_id)))), "
            "       cr.tags, cr.measurements "
            f"FROM {runs} AS cr "
            "WHERE cr.run_id = {src:UUID} AND cr.component = {component:String} "
            "  AND has(cr.tags, concat('testtype__', {tier:String})) "
            # Only a case this run executed itself replaces the copy; a local skip does not.
            f"  AND cr.test_case_id NOT IN (SELECT test_case_id FROM {runs} "
            "      WHERE run_id = {run_id:UUID} AND component = {component:String} "
            "        AND status != 'skipped' "
            "        AND props['ran_in'] IN ('', toString({run_id:UUID})))",
            parameters={
                "run_id": run_id,
                "src": src_run,
                "component": component,
                "tier": tier,
            },
        )
        total += 1
    return total


# ---------------------------------------------------------------------------
# The leg's artifact, and its verdict. A GHA leg's id is derived on the RUNNER (only it can
# read the image's stamped base id and knows the installed delta) and arrives as --artifact-id.
# ---------------------------------------------------------------------------


def _leg_state(failed: int, total: int, incomplete: str = "") -> str:
    """artifact_results.state. 'error' for no cases: that suite did not run, it did not regress.

    A failed case is 'failed' whatever else is missing: `incomplete` (why a perf leg's numbers
    are missing) must not turn a real failure into an infrastructure error. With nothing
    failed it is 'error' too: the leg measured, but not what it set out to, so it must not
    read as a pass."""
    if total <= 0:
        return "error"
    if failed > 0:
        return "failed"
    return "error" if incomplete else "passed"


def _leg_failure(state: str, acc: dict, result_props: dict) -> dict:
    """The failure_* props the cases themselves explain, ranked as a default (confidence 1) so a
    later collector's reason still wins. Any caller-given failure_* replaces all of them."""
    if any(k.startswith("failure_") for k in result_props):
        return {}
    if state == "failed":
        first = acc.get("first_failure", "")
        return {
            "failure_reason": "test_failure",
            "failure_detail": f"{acc['failed']} of {acc['total']} failed"
            + (f": {first}" if first else "")
            + (
                f" (also incomplete: {acc['incomplete']})"
                if acc.get("incomplete")
                else ""
            ),
            "failure_confidence": "1",
        }
    if state == "error" and acc.get("incomplete"):
        return {
            "failure_reason": "infra_env",
            "failure_subreason": "no_device_spans",
            "failure_detail": acc["incomplete"],
            "failure_confidence": "1",
        }
    if state == "error":
        return {
            "failure_reason": "ingest_error",
            "failure_subreason": "no_cases",
            "failure_detail": "the leg reported no test cases",
            "failure_confidence": "1",
        }
    return {}


def _first_failure(acc: dict, cases: list) -> None:
    """Remember the leg's first failing case, as `name: first message line`; a capability case
    is named by its capability.name. Nothing is stored for a case that names nothing."""
    if acc.get("first_failure"):
        return
    for case in cases:
        if case.get("status") not in ("failed", "error"):
            continue
        name = case.get("name") or dict(case.get("properties") or []).get(
            "capability.name", ""
        )
        line = (case.get("fail_message") or "").strip().splitlines()
        text = name + (f": {line[0]}" if line else "")
        if text:
            acc["first_failure"] = text
            return


def _opt(args, name: str):
    """An optional flag's value; '' when the caller built `args` without it (tests do)."""
    return getattr(args, name, "") or ""


def _perf_leg(legs: dict, args, run_id: str, measured: int) -> None:
    """A perf leg's verdict: it measured something. There is no pass/fail to read."""
    if artifact_spec(args):
        acc = legs.setdefault(
            (run_id, "perf"), {"failed": 0, "total": 0, "duration_s": 0.0}
        )
        acc["total"] += measured


def _capability_legs(legs: dict, run_id: str, cases: list) -> None:
    """A leg per `capability.test_type` the cases declare, beside the run's functional one.

    The verdicts themselves land in capability_runs; this is what ties them to the artifact.
    """
    for case in cases:
        decl, _ = capability_declaration(case)
        if not decl or case.get("status") == "skipped":
            continue
        acc = legs.setdefault(
            (run_id, decl["test_type"]), {"failed": 0, "total": 0, "duration_s": 0.0}
        )
        acc["total"] += 1
        acc["failed"] += case.get("status") in ("failed", "error")
        acc["duration_s"] += float(case.get("duration_s", 0) or 0)


def _write_artifact_verdicts(
    client, v2db: str, args, legs: dict, incomplete=frozenset()
) -> bool:
    """Write the artifact and one artifact_results row per (run_id, tier) of this leg; False
    when a named artifact's verdicts were not all recorded.

    A run in `incomplete` (a file of it parked or failed in v2; "" stands for any run) gets no
    verdict: the first terminal verdict wins, and one built from the files that landed could be
    green for a run that is not.
    """
    if not legs or not v2db or not (artifact_spec(args)):
        return True
    withheld = {k for k in legs if "" in incomplete or str(k[0]) in incomplete}
    if withheld:
        print(
            f"  [warn] v2: verdict withheld for {len(withheld)} leg(s): a file of the run was "
            "parked or failed. Re-run this ingest over the whole leg to record it",
            file=sys.stderr,
        )
        legs = {k: v for k, v in legs.items() if k not in withheld}
    try:
        return _write_named_artifact_verdicts(client, v2db, args, legs) and not withheld
    except Exception as err:
        # The cases are already in; losing the verdict must not also lose them.
        print(
            f"  [warn] v2: artifact verdict write failed, rows unaffected: {err!r}",
            file=sys.stderr,
        )
        return False


def _admitted_legs(legs: dict):
    """(run_id, tier, acc) for the tiers the DDL admits; the rest are skipped loudly."""
    for (run_id, tier), acc in sorted(legs.items()):
        if tier not in schema_model.TEST_TYPE_VALUES:
            # Loud: this is the last thing between a derived id and its verdict.
            print(
                f"  [warn] v2: artifact verdict skipped for run_id={run_id} -- "
                f"test_type {tier!r} is not a tier the DDL admits "
                f"({sorted(schema_model.TEST_TYPE_VALUES)}); --trigger-type is the "
                "field usually missing",
                file=sys.stderr,
            )
            continue
        yield run_id, tier, acc


def _write_named_artifact_verdicts(client, v2db: str, args, legs: dict) -> bool:
    """Register what the leg ran (and tag it), then its verdicts."""
    result_props = dict(_opt(args, "result_props") or [])
    if "run.trust" in result_props:
        raise SystemExit(
            "run.trust is assigned by the receiving channel, not passed in"
        )
    run_url = _opt(args, "run_url") or _gha_run_url(args)
    if _opt(args, "assigned_trust"):
        result_props["run.trust"] = args.assigned_trust
    source = result_props.pop("source", "") or (
        "jenkins" if _opt(args, "jenkins_run_key") else "gha"
    )
    spec = artifact_spec(args)
    admitted = list(_admitted_legs(legs))
    if _opt(args, "capability_legs_only"):
        # The leg's own tier is another writer's (the orchestrator's) on the same run_id.
        own = _opt(args, "trigger_type").strip()
        admitted = [
            a
            for a in admitted
            if a[1] in schema_model.CAPABILITY_TYPE_VALUES and a[1] != own
        ]
        if not admitted:
            return True
    if not (admitted or _opt(args, "artifact")):
        # A GHA delta exists only through its verdicts; a named artifact is tagged regardless.
        return True
    options = artifact_options(args)
    options["tags"] += ci_tags(
        *(
            _opt(args, k)
            for k in ("ci_event", "repository", "branch", "sha", "pr_number")
        ),
        day=_opt(args, "tag_date"),
    )
    # A bad tag (or tag family) costs only itself, never the other tags or the verdicts.
    kept, args.misc_tags = [], []
    for tag in options["tags"]:
        if is_misc_fallback(tag, options["tag_family"]):
            # Warned once here; --strict fails on it.
            print(misc_warning(tag), file=sys.stderr)
            args.misc_tags.append(tag)
            tag = (tag, MISC)
        try:
            named("", options["tag_family"], [tag])
            kept.append(tag)
        except ValueError as err:
            print(f"  [warn] v2: {err}; tag skipped", file=sys.stderr)
    options["tags"] = kept
    # A test leg did not build what it ran; the build's own record (write-once) wins.
    # A GHA delta is the leg's own build.
    if spec.startswith("gha:"):
        options["origin"] = "built"
    options["run_url"] = run_url
    options["sources"] = [(args.repository, args.branch, args.sha), *options["sources"]]
    options["props"] = {"source": source, **options["props"]}
    options["tag_props"] = {"source": source, **options["tag_props"]}
    try:
        r = ensure(
            client,
            v2db,
            spec,
            args.arch,
            component=component_of(args, COMPONENT_DEFAULT),
            **options,
        )
    except ValueError as err:
        print(
            f"  [warn] v2: artifact {spec!r} names no artifact: {err}", file=sys.stderr
        )
        return False
    if r.dry_run:
        print(f"  v2: dry run -- {r.artifact_id} [{r.source}]")
    identity = r.identity
    aid = identity.artifact_id
    recorded = True
    for run_id, tier, acc in admitted:
        state = _leg_state(acc["failed"], acc["total"], acc.get("incomplete", ""))
        if insert_artifact_result(
            client,
            v2db,
            artifact_id=aid,
            run_id=run_id,
            test_type=tier,
            state=state,
            arch=args.arch,
            duration_s=acc["duration_s"],
            props={
                **_leg_failure(state, acc, result_props),
                **result_props,
                "run_url": run_url,
                "source": source,
            },
            attempt=getattr(args, "run_attempt", 0),
        ):
            print(
                f"  v2: artifact_results {aid} [{tier}] state={state} under run_id={run_id}"
            )
        else:
            recorded = False
    return recorded


def _gha_run_url(args) -> str:
    """`run_url` -- the ONE url key in v2: the CI run behind the row."""
    repo, rid = (args.repository or "").strip(), (args.gha_run_id or "").strip()
    if not (repo and rid):
        return ""
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    return f"{server}/{repo}/actions/runs/{rid}"


def build_parser() -> argparse.ArgumentParser:
    """`results`' flags, the offline bundle ones included (offline.add_offline_options)."""
    parser = argparse.ArgumentParser(prog="spyre_clickhouse_ingest results")
    parser.add_argument("--xml-dir", default=None)
    parser.add_argument("--xml-file", default=None)
    parser.add_argument("--workflow", default="")
    parser.add_argument("--branch", default="")
    parser.add_argument("--sha", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument(
        "--component",
        default="",
        help="Component to stamp on v2 rows. Defaults to this repo's own product; set it "
        "when a cell runs ANOTHER component's suite through this script, so the rows (and "
        "the test_case_id they hash into) name the suite's real owner.",
    )
    parser.add_argument("--gha-run-id", default="")
    parser.add_argument(
        "--model",
        default="",
        help="Model a Multi-AIU run measured, for report XMLs that do not name it; a model "
        "the XML declares wins. Part of each benchmark's identity. Only Multi-AIU reports "
        "read it; --strict refuses a Multi-AIU run that has no model.",
    )
    parser.add_argument(
        "--model-list-json",
        default="",
        help="The model list the run was measured against (JSON: name, models, commit, source), e.g. "
        "hf-adapters perf.yaml's weekly list at one commit. Stored as model_list.* run props on every "
        "perf row of the run; never part of a benchmark's identity.",
    )
    parser.add_argument(
        "--workload-json",
        default="",
        help="A Multi-AIU run's workload description (JSON: command, prompt, decode steps, "
        "dtype, versions, ...). Stored as workload.* run props on every row of the run; "
        "never part of a benchmark's identity.",
    )
    parser.add_argument(
        "--run-attempt",
        type=int,
        default=0,
        help="GitHub run attempt the XMLs came from. A re-run reuses the run_id and file "
        "names, so given, a newer attempt's cases replace an older attempt's in v2 instead "
        "of being refused as already ingested. 0 (default) keeps first-write-wins.",
    )
    parser.add_argument(
        "--repository",
        default=os.environ.get("GITHUB_REPOSITORY", ""),
        help="owner/repo the tested commit came from, recorded in artifacts.sources -- the "
        "column resolve_covered_tiers.py reaches an artifact through.",
    )
    parser.add_argument("--triggered-at", default="")
    parser.add_argument("--pr-number", default="")
    parser.add_argument(
        "--capability-legs-only",
        action="store_true",
        help="Write only the capability-typed artifact_results legs (model_ops, ...) other than "
        "--trigger-type's: for a Jenkins leg whose own verdict the orchestrator writes under "
        "the same run_id.",
    )
    parser.add_argument(
        "--ci-event",
        default="",
        help="The CI event that built the leg's artifact (push | pull_request | schedule | ...); "
        "tags it as options.ci_tags() spells, beside any --tag.",
    )
    parser.add_argument(
        "--purpose",
        default="",
        help="Why this run happened (nightly | weekly | merge | on-demand | pr-check | ...); "
        "recorded as the run prop run.purpose on benchmark_runs. Only nightly, weekly and "
        "merge runs join verdict baselines (benchmark_baseline_purposes); empty records none.",
    )
    parser.add_argument(
        "--subject-attr",
        action="append",
        type=_attr_pair,
        default=[],
        metavar="KEY=VALUE",
        help="What rode on the artifact, as the engine's own --subject-attr spells it "
        "(subject.dep.<component>=<sha>, subject.lineage=<branch>); recorded as run props on "
        "benchmark_runs so a regression can be read back to the component that moved. "
        "Repeatable. A key outside the subject. root belongs to another class and is refused.",
    )
    parser.add_argument(
        "--jenkins-run-key",
        default="",
        help="This leg's own Jenkins externalizable id, e.g. 'Spyre/component-build#417'. "
        "Hashed into the schema-v2 run_id, which is how the orchestrator's "
        "artifact_results row and these per-case rows join without threading a uuid.",
    )
    parser.add_argument(
        "--trigger-type",
        default="",
        help="Suite tier that produced this run, e.g. regression | integration | unit | smoke",
    )
    # --arch: the hardware arch the run executed on. The benchmark XML carries no per-case
    # platform tag, so the caller supplies it; default: the ingest host's arch.
    add_artifact_options(
        parser,
        origin="promoted",
        tag_date_help="default: the run's start day (its earliest suite timestamp), else today (UTC)",
        platform_alias=True,
        arch_required=False,
    )
    parser.add_argument(
        "--result-prop",
        dest="result_props",
        action="append",
        type=pair,
        default=[],
        help="artifact_results prop k=v, repeatable; `source` replaces the jenkins/gha default",
    )
    parser.add_argument(
        "--case-prop",
        dest="case_props",
        action="append",
        type=pair,
        default=[],
        help="test_case_runs prop k=v added to every case row, repeatable (not part of any id)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 when a v2 write failed, or when --artifact/--artifact-id named an artifact "
        "but its verdicts were not all recorded; by default those are warnings and the cases "
        "still land",
    )
    # Backfill/replay — deliberate replays only. Forward nightlies leave these unset so
    # Run Evidence shows Unavailable. Never rewrite created_at.
    parser.add_argument(
        "--is-backfill",
        action="store_true",
        help="Mark this ingest as a deliberate historical replay (Is backfill).",
    )
    parser.add_argument(
        "--historical-measurement",
        default=None,
        help="UTC calendar day YYYY-MM-DD being filled (Historical measurement). "
        "Not created_at. Omit on forward nightlies; blank/whitespace is rejected.",
    )
    parser.add_argument(
        "--replay-timestamp",
        default=None,
        help="Wall-clock ISO-8601 UTC when the replay/ingest ran (Replay timestamp). "
        "Must include a time (e.g. 2026-10-07T15:30:00Z); date-only is rejected. "
        "Omit on forward nightlies; blank/whitespace is rejected.",
    )
    # Which schema generation to write; v2 unless asked otherwise. v1 and both stay as an explicit
    # opt-in for a caller that still needs the legacy tables (test_runs, run_properties,
    # perf_benchmarks, perf_kernels), which v2 replaces with test_case_runs and benchmark_runs.
    parser.add_argument(
        "--schema",
        choices=["v1", "v2", "both"],
        default=os.environ.get("INGEST_SCHEMA", "v2"),
        help="Which schema generation to write: v2 (default, the replacement tables only), v1 (the "
        "legacy tables) or both (the migration window). Also settable via "
        "INGEST_SCHEMA so a workflow can set it once for every leg.",
    )
    add_offline_options(parser)
    return parser


def _ingest_kind(argv, args) -> int:
    """vllm, sendnn and benchmarks, connected: the bundle `--offline` would write, recorded as
    the relay records it, so a direct run and an uploaded bundle leave the same v2 rows."""
    from spyre_clickhouse_ingest import bundle, offline

    off, _ = offline.parser().parse_known_args(argv)
    extra = _bundle_run_props(args)
    if extra:
        args.bundle_prop = list(getattr(args, "bundle_prop", None) or []) + sorted(
            extra.items()
        )
    with tempfile.TemporaryDirectory(prefix="results-") as tmp:
        off.out = str(Path(tmp) / "bundle")
        try:
            off.seal_trust = ""
            off.ended_at = off.ended_at or offline._now()
            args.from_bundle = str(offline.write(off, validate_times=False))
        except offline.BundleError as err:
            print(json.dumps({"status": offline.STATUS[err.code], "reason": str(err)}))
            return err.code
        return bundle.ingest(args)


def main(argv=None, assigned_trust=""):
    """`assigned_trust` is for bundle.write_junit only: no command-line flag can set it."""
    args = build_parser().parse_args(argv)
    args.assigned_trust = assigned_trust
    args.purpose = _purpose_value(args.purpose)
    # --vllm-results-dir and --benchmarks-dir are absent here: _ingest_kind carries the purpose into
    # their rows as a bundle prop, the same channel --subject-attr already uses for the same reason.
    # The kinds below still have nowhere to put it -- `bench` and `reference` carry the engine's own
    # Result, which records its purpose itself, and the rest write no benchmark_runs row at all.
    if args.purpose and (
        args.offline
        or args.validate_only
        or args.upload
        or args.check is not None
        or args.from_bundle
        or args.kind != "junit"
        or args.sendnn_report
        or args.tables_dir
        or getattr(args, "bench_dir", "")
        or getattr(args, "reference_dir", "")
    ):
        sys.exit(
            "--purpose is recorded for the perf report.xml, vLLM and benchmarks ingests "
            "(--xml-dir/--xml-file/--vllm-results-dir/--benchmarks-dir); "
            "refusing to drop it for this input kind"
        )
    if args.offline or args.validate_only or args.upload or args.check is not None:
        return offline_main(argv)
    if args.from_bundle:
        from spyre_clickhouse_ingest.bundle import ingest

        return ingest(args)
    if getattr(args, "reference_dir", ""):
        sys.exit(
            "--reference-dir seals a reference bundle (--offline); a reference is recorded at approval, not by a direct ingest"
        )
    if (
        args.kind != "junit"
        or args.vllm_results_dir
        or args.sendnn_report
        or args.benchmarks_dir
        or args.tables_dir
        or getattr(args, "bench_dir", "")
    ):
        return _ingest_kind(argv, args)
    if args.channel_trust:
        raise SystemExit(
            "--channel-trust applies to --from-bundle and the vllm/sendnn/benchmarks/tables direct ingests"
        )
    args.arch = args.arch or _platform.machine() or ""
    args.platform = args.arch
    # Resolved once here rather than re-tested at each call site, so the two paths cannot
    # drift into disagreeing about what was asked for.
    args.write_v1 = args.schema in ("v1", "both")
    args.write_v2 = args.schema in ("v2", "both")
    print(f"  schema={args.schema} (v1={args.write_v1} v2={args.write_v2})")
    if args.write_v1:
        writes.note_v1_written()
    if args.purpose and not args.write_v2:
        _refuse_purpose("--schema must include v2 (v1 rows carry no run props)")

    # Validate backfill CLI once before any connect / XML write. Invalid values must
    # fail even when the dir has only test-result XML, and must not let a preceding
    # junit file commit first.
    try:
        backfill_meta = build_backfill_meta(
            is_backfill=args.is_backfill,
            historical_measurement=args.historical_measurement,
            replay_timestamp=args.replay_timestamp,
        )
    except ValueError as e:
        print(f"  [error] backfill args: {e}", file=sys.stderr)
        sys.exit(2)

    if args.xml_file:
        xml_files = [Path(args.xml_file)]
    elif args.xml_dir:
        xml_files = sorted(Path(args.xml_dir).glob("*.xml"))
    else:
        print("Error: provide --xml-dir or --xml-file")
        sys.exit(1)

    if not xml_files:
        print("No XML files found — nothing to ingest.")
        # Stays a refusal: a perf run with no XML at all has lost its artifact, whereas
        # the narrowed guard below only forgives XML that was never benchmark-shaped.
        _exit_if_perf_zero(args.trigger_type, 0, expected=True)
        sys.exit(0)

    # Multi-AIU input is checked before anything connects or writes. The files given are one
    # run (one card count, one run key), so a directory that shows it holds several is refused
    # rather than merged; and a run that names no model would be an anonymous series.
    multi_aiu_xmls = multi_aiu.multi_aiu_files(xml_files)
    multi_aiu_cards = multi_aiu_model = None
    if multi_aiu_xmls:
        conflicts = multi_aiu.run_conflicts(multi_aiu_xmls)
        if conflicts:
            for why in conflicts:
                print(
                    f"  [error] multi-AIU input is not one run: {why}", file=sys.stderr
                )
            print(
                "  Ingest one run per directory (or per --xml-file set); nothing was written.",
                file=sys.stderr,
            )
            sys.exit(2)
        multi_aiu_cards = multi_aiu.num_cards_of(multi_aiu_xmls)
        multi_aiu_model = (
            multi_aiu.model_of(multi_aiu_xmls) or (_opt(args, "model")).strip()
        )
        if not multi_aiu_model:
            print(
                "  [error] multi-AIU run names no model: the reports do not declare one and "
                "--model is not given. The model is part of every benchmark's identity, so "
                "rows written without it would be an anonymous series that a later "
                "--model ingest of the same data cannot join.",
                file=sys.stderr,
            )
            if args.strict:
                sys.exit(2)
            print(
                "::warning title=ClickHouse::multi-AIU run has no model; strict is false, "
                "so rows are written without one"
            )

    print(
        f"Connecting to ClickHouse at "
        f"{os.environ['CLICKHOUSE_HOST']}:{os.environ.get('CLICKHOUSE_PORT', '443')} ..."
    )
    client = get_client()
    if args.dry_run:
        # Every write below goes through this one client, so none reaches the database.
        client = DryRunClient(client)
        print("  dry run: reads only, nothing is written")
    # One client, both generations: v2 is reached by QUALIFYING every statement with this
    # database name (see target_database). "" means v2 is not configured, which every v2 site
    # treats as "skip".
    v2db = target_database() if args.write_v2 else ""
    if args.write_v2 and not v2db:
        print(
            "  WARN --schema asked for v2 but CLICKHOUSE_DB_V2 is unset — v2 rows skipped",
            file=sys.stderr,
        )
        if args.strict and not args.write_v1:
            print(
                "  [error] v2: --strict, and no v2 database is configured",
                file=sys.stderr,
            )
            sys.exit(1)
    client.command("SELECT 1")
    print("Connected.\n")
    if args.purpose and not v2db:
        _refuse_purpose("CLICKHOUSE_DB_V2 is unset, so no v2 row would be written")

    # No schema mutation here, deliberately. This used to ALTER benchmark_runs on EVERY run to
    # add workflow/platform -- a migration in the wrong place: it demanded DDL rights on every
    # invocation, reshaped a table other producers share, and ran before any XML was read, so
    # under --schema v2 it failed the whole ingest with UNKNOWN_TABLE for a v1 table nothing
    # was going to write. Both columns have been live on prod for months, and the v2 tables
    # have neither and need neither. Schema changes belong in the DDL, not in the writer;
    # _absent_columns() below already degrades gracefully if a column really is missing.

    # Deliberate backfill must not soft-drop columns then insert: source_file dedup would
    # block a post-migration retry. Fail before any XML write when columns are absent.
    if backfill_meta and args.write_v1:
        try:
            require_backfill_columns(client, backfill_meta)
        except BackfillSchemaIncomplete as e:
            print(f"  [error] {e}", file=sys.stderr)
            sys.exit(2)

    total_cases = 0
    total_benchmarks = 0
    parsed_benchmarks = 0
    # Files that dispatched as benchmark or kernel XML, i.e. that the perf-zero guard
    # below had something to measure. Counted at dispatch, not after parsing, so a
    # benchmark XML that yields no rows still counts as a refusal.
    benchmark_xmls = 0
    total_kernels = 0
    v2_failed_files = []
    v2_parked_files: list = []
    # v2 run_ids with a parked or failed file; "" = unknown.
    incomplete_runs: set = set()

    # (run_id, tier) -> aggregate outcome, written AFTER the loop: a sharded run is many
    # files under one run_id, so a per-file write would report only the first shard's verdict.
    artifact_legs = {}
    run_started = None

    # Hoisted: the gate costs round trips and v2db is fixed for the invocation.
    try:
        bench_ready = bool(v2db) and benchmark_tables_present(client, v2db)
    except Exception as err:  # a v2 host that is down must not cost the v1 rows
        print(
            f"  [warn] v2 benchmark gate failed, v1 unaffected: {err!r}",
            file=sys.stderr,
        )
        bench_ready = False
    if args.purpose and not bench_ready:
        _refuse_purpose("the v2 benchmark tables are absent or incomplete")
    # One id for the whole run: a Multi-AIU run is several files (a report per rank, kernel
    # reports, a summary) and, with no CI coordinate, must stay one run. Derived from the
    # files' content on first need, so a retry of the same files is the same run.
    multi_aiu_local_id = None
    unreadable_files: list = []  # not well-formed XML: skipped, and a --strict failure
    _flag_props = _run_level_props(
        args
    )  # run.purpose and the model list, fixed per ingest
    # The run's workload description. Read before any file is written, so a bad
    # --workload-json fails the ingest up front and not part-way through.
    multi_aiu_workload = _workload_description(getattr(args, "workload_json", ""))

    for xml_path in xml_files:
        print(f"Processing: {xml_path.name}")

        # Read through multi_aiu.read_root so the multi-AIU helpers' pre-scan and this loop
        # share one parse of each file.
        root = multi_aiu.read_root(xml_path)
        if root is None:
            # One truncated or unrelated .xml must not lose the files that are fine. Counted
            # as a benchmark XML: it may have been one, and a perf run whose only XML is
            # unreadable has parsed nothing, which the perf-zero guard refuses.
            print(
                f"  [warn] {xml_path.name} is not well-formed XML — skipped",
                file=sys.stderr,
            )
            unreadable_files.append(xml_path.name)
            benchmark_xmls += 1
            _purpose_skipped(args, "it is not well-formed XML")
            continue

        # ── Dispatch: multi-AIU vs kernel breakdown vs benchmark vs test-result ──
        # Multi-AIU first: its classnames contain 'benchmark', so is_benchmark_xml() would
        # take it and parse zero records. Kernel next: is_benchmark_xml() also matches those.
        if multi_aiu.is_multi_aiu_xml(root):
            print("  Detected: multi-AIU report XML")
            # Counted at dispatch, like the kernel and benchmark XML: a file that parses to
            # nothing must still trip the perf-zero guard below.
            benchmark_xmls += 1
            if multi_aiu_local_id is None:
                multi_aiu_local_id = multi_aiu.run_key(
                    multi_aiu_xmls, multi_aiu_cards, multi_aiu_model
                )
            entries = multi_aiu.parse(
                xml_path, multi_aiu_cards, multi_aiu_model, multi_aiu_workload
            )
            if not entries:
                print(f"  No benchmark records in {xml_path.name} — skipping")
                _purpose_skipped(args, "it holds no benchmark records")
                continue
            parsed_benchmarks += len(entries)
            # run.purpose and the model list, on every row like the kernel and benchmark XML.
            if _flag_props:
                for _entry in entries:
                    _entry["run_props"] = {**_entry.get("run_props", {}), **_flag_props}
            # v2 only: there is no v1 table shape for per-card, per-step rows.
            if not bench_ready:
                if v2db:
                    _v2_unavailable(v2_failed_files, xml_path.name, v2db)
                else:
                    print(
                        "  [warn] multi-AIU XML needs the v2 benchmark tables "
                        "(--schema v2 and CLICKHOUSE_DB_V2) — nothing written",
                        file=sys.stderr,
                    )
                _purpose_skipped(args, "the v2 benchmark tables are not available")
                continue
            _v2_run_id = run_id_for(
                args, multi_aiu_local_id, args.platform or "", "perf"
            )
            _stored = False
            _deduped = False
            if not _v2_run_id:
                print("  [warn] v2 skipped: run_id not derivable", file=sys.stderr)
                v2_failed_files.append(xml_path.name)
                _purpose_skipped(args, "no v2 run id could be derived")
                continue
            if (
                _dedup := _already_ingested_v2(
                    client,
                    v2db,
                    _v2_run_id,
                    component_of(args, COMPONENT_DEFAULT),
                    multi_aiu.REPORT_KIND,
                    xml_path.name,
                    v2_failed_files,
                    incomplete_runs,
                    xml_path.name,
                )
            ) is None:
                _purpose_skipped(args, "its v2 dedup read failed")
            elif _dedup:
                _deduped = True
                print(
                    f"  v2: already ingested multi-AIU report for "
                    f"run_id={_v2_run_id} — skipping"
                )
                _purpose_skipped(args, "the report was already ingested")
            else:
                try:
                    _n = insert_benchmarks(
                        client,
                        v2db,
                        component_of(args, COMPONENT_DEFAULT),
                        _v2_run_id,
                        entries,
                        report_kind=multi_aiu.REPORT_KIND,
                        source_file=xml_path.name,
                    )
                    print(f"  v2: {_n} benchmark_runs under run_id={_v2_run_id}")
                    _purpose_state(args)["rows"] += _n if args.purpose else 0
                    _stored = True
                except BatchParked as _v2_parked:
                    v2_parked_files.append(xml_path.name)
                    incomplete_runs.add(str(_v2_run_id))
                    print(
                        f"  [warn] v2 rows parked, not stored: {_v2_parked}",
                        file=sys.stderr,
                    )
                    _purpose_skipped(args, "its v2 rows were parked")
                except Exception as _v2_err:
                    v2_failed_files.append(xml_path.name)
                    incomplete_runs.add(str(_v2_run_id))
                    print(
                        f"  [warn] v2 write failed: {_v2_err!r}",
                        file=sys.stderr,
                    )
                    _purpose_skipped(args, "its v2 write failed")
            _perf_leg(artifact_legs, args, _v2_run_id, len(entries))
            if (
                multi_aiu.lacks_device_spans(entries)
                and (_v2_run_id, "perf") in artifact_legs
            ):
                # The generator printed 0 for flex_rt / aiu_rt / aiu_hw: the trace has no
                # flexRoundTrip / aiuRoundtrip spans, so the layer split was not measured.
                # Every file's reason is kept (a run is many files), not just the last one's.
                _leg = artifact_legs[(_v2_run_id, "perf")]
                _leg["incomplete"] = "; ".join(
                    filter(
                        None,
                        [
                            _leg.get("incomplete", ""),
                            f"{xml_path.name}: flex_rt, aiu_rt and aiu_hw are all 0 -- the trace has no "
                            "flexRoundTrip / aiuRoundtrip spans, so only the torch-spyre totals are measured",
                        ],
                    )
                )
                print(
                    f"  [warn] {xml_path.name}: no device spans in the trace; "
                    "the layer split is not measured",
                    file=sys.stderr,
                )
            if _stored:
                total_benchmarks += len(entries)
            elif not _deduped:
                print(
                    f"  No benchmark rows stored from {xml_path.name} (see the v2 lines above)"
                )

        elif is_kernel_benchmark_xml(root):
            print("  Detected: per-kernel breakdown XML")
            benchmark_xmls += 1
            # The v1 kernel tables are a precondition only for the v1 write; checked before
            # anything is written, so the skip stays retryable (no source_file is recorded).
            missing = []
            if args.write_v1:
                if not _table_exists(client, "perf_kernels"):
                    missing.append("no perf_kernels table")
                if _absent_columns(client, "benchmark_runs", ("run_type",)):
                    missing.append("no benchmark_runs.run_type column")
            if missing:
                print(
                    f"  [warn] {' and '.join(missing)} — skipping this kernel XML. "
                    "Apply the spyre-dashboard migration to capture it.",
                    file=sys.stderr,
                )
                continue
            run_meta, kernels = parse_kernel_xml(
                xml_path, args.workflow, args.run_id, args.platform
            )
            if run_meta is None:
                continue
            apply_backfill_meta(run_meta, backfill_meta)

            # v1-table read, so it only applies when v1 is being written. The v2 path has its
            # own dedup (benchmarks_already_ingested) against its own table.
            if args.write_v1:
                existing = client.query(
                    "SELECT count() FROM benchmark_runs WHERE source_file = {sf:String}",
                    parameters={"sf": run_meta["source_file"]},
                )
                if existing.result_rows[0][0] > 0:
                    print(
                        f"  Already ingested kernels — skipping {run_meta['source_file']}"
                    )
                    _purpose_skipped(args, "the report was already ingested")
                    continue

            run_id = uuid.uuid4().int >> 64
            print(f"  run_id={run_id}  kernels={len(kernels)}")
            _stored = args.write_v1

            if args.write_v1:
                insert_benchmark_run(client, run_id, run_meta)
                insert_perf_kernels(client, run_id, kernels)

            # Additive v2 write: the same measurements under a DERIVED run_id, so a
            # perf number can name the artifact it measured. Guarded on both tables
            # existing so this deploys before the migration.
            if bench_ready:
                _src, _ext = source_and_external_run_id(args, str(run_id))
                _v2_run_id = run_id_for(args, str(run_id), args.platform or "", "perf")
                if not _v2_run_id:
                    print(
                        "  [warn] v2 skipped: run_id not derivable "
                        f"(source={_src!r} external_run_id={_ext!r})",
                        file=sys.stderr,
                    )
                    if not args.write_v1:
                        v2_failed_files.append(xml_path.name)
                    _purpose_skipped(args, "no v2 run id could be derived")
                elif (
                    _dedup := _already_ingested_v2(
                        client,
                        v2db,
                        _v2_run_id,
                        component_of(args, COMPONENT_DEFAULT),
                        "kernel",
                        run_meta["source_file"],
                        v2_failed_files,
                        incomplete_runs,
                        xml_path.name,
                    )
                ) is None:
                    _purpose_skipped(args, "its v2 dedup read failed")
                elif _dedup:
                    print(
                        f"  v2: already ingested kernel report for "
                        f"run_id={_v2_run_id} — skipping"
                    )
                    _purpose_skipped(args, "the report was already ingested")
                else:
                    try:
                        _n = insert_benchmarks(
                            client,
                            v2db,
                            component_of(args, COMPONENT_DEFAULT),
                            _v2_run_id,
                            _bench_entries(kernels, _run_level_props(args)),
                            report_kind="kernel",
                            source_file=run_meta["source_file"],
                        )
                        print(f"  v2: {_n} benchmark_runs under run_id={_v2_run_id}")
                        _purpose_state(args)["rows"] += _n if args.purpose else 0
                        _stored = True
                    except BatchParked as _v2_parked:
                        v2_parked_files.append(xml_path.name)
                        incomplete_runs.add(str(_v2_run_id))
                        print(
                            f"  [warn] v2 rows parked, not stored: {_v2_parked}",
                            file=sys.stderr,
                        )
                        _purpose_skipped(args, "its v2 rows were parked")
                    except Exception as _v2_err:
                        v2_failed_files.append(xml_path.name)
                        incomplete_runs.add(str(_v2_run_id))
                        print(
                            f"  [warn] v2 write failed: {_v2_err!r}",
                            file=sys.stderr,
                        )
                        _purpose_skipped(args, "its v2 write failed")
                if _v2_run_id:
                    _perf_leg(artifact_legs, args, _v2_run_id, len(kernels))

            if not bench_ready and v2db and not args.write_v1:
                _v2_unavailable(v2_failed_files, xml_path.name, v2db)

            if _stored:
                total_kernels += len(kernels)
                print(f"  Inserted {len(kernels)} kernel rows")
            else:
                print(
                    f"  No kernel rows stored from {xml_path.name} (see the v2 lines above)"
                )

        elif is_benchmark_xml(root, xml_path):
            print("  Detected: performance benchmark XML")
            benchmark_xmls += 1
            run_meta, benchmarks = parse_benchmark_xml(
                xml_path, args.workflow, args.run_id, args.platform
            )
            if run_meta is None:
                continue
            apply_backfill_meta(run_meta, backfill_meta)

            # A perf run uploads report.xml alongside the spyre/cpu kernel-report
            # XMLs. Those kernel reports are benchmark XMLs (classname carries
            # "benchmark") but their testcase names do not match _PERF_NAME_RE, so
            # they parse to zero rows. Inserting a run header for them creates an
            # empty benchmark_runs entry that shows as a "run" with 0 ops/models on
            # the dashboard. Skip the header when there is nothing to record; the
            # kernel timings are already folded into report.xml's kernel_mean_ms.
            if not benchmarks:
                print(f"  No benchmark records in {xml_path.name} — skipping header")
                continue

            parsed_benchmarks += len(benchmarks)

            # Deduplication: skip if source_file already in benchmark_runs
            # Same as the kernel path above: a v1-table read, gated on v1 being written.
            if args.write_v1:
                existing = client.query(
                    "SELECT count() FROM benchmark_runs WHERE source_file = {sf:String}",
                    parameters={"sf": run_meta["source_file"]},
                )
                if existing.result_rows[0][0] > 0:
                    print(
                        f"  Already ingested benchmark — skipping {run_meta['source_file']}"
                    )
                    _purpose_skipped(args, "the report was already ingested")
                    continue

            # benchmark_runs.run_id is UInt64 — use a random 64-bit int
            run_id = uuid.uuid4().int >> 64  # positive 64-bit int
            print(f"  run_id={run_id}  benchmarks={len(benchmarks)}")
            _stored = args.write_v1

            if args.write_v1:
                insert_benchmark_run(client, run_id, run_meta)
                insert_perf_benchmarks(client, run_id, benchmarks)

            # Additive v2 write: the same measurements under a DERIVED run_id, so a
            # perf number can name the artifact it measured. Guarded on both tables
            # existing so this deploys before the migration.
            if bench_ready:
                _src, _ext = source_and_external_run_id(args, str(run_id))
                _v2_run_id = run_id_for(args, str(run_id), args.platform or "", "perf")
                if not _v2_run_id:
                    print(
                        "  [warn] v2 skipped: run_id not derivable "
                        f"(source={_src!r} external_run_id={_ext!r})",
                        file=sys.stderr,
                    )
                    if not args.write_v1:
                        v2_failed_files.append(xml_path.name)
                    _purpose_skipped(args, "no v2 run id could be derived")
                elif (
                    _dedup := _already_ingested_v2(
                        client,
                        v2db,
                        _v2_run_id,
                        component_of(args, COMPONENT_DEFAULT),
                        "benchmark",
                        run_meta["source_file"],
                        v2_failed_files,
                        incomplete_runs,
                        xml_path.name,
                    )
                ) is None:
                    _purpose_skipped(args, "its v2 dedup read failed")
                elif _dedup:
                    print(
                        f"  v2: already ingested benchmark report for "
                        f"run_id={_v2_run_id} — skipping"
                    )
                    _purpose_skipped(args, "the report was already ingested")
                else:
                    try:
                        _n = insert_benchmarks(
                            client,
                            v2db,
                            component_of(args, COMPONENT_DEFAULT),
                            _v2_run_id,
                            _bench_entries(benchmarks, _run_level_props(args)),
                            report_kind="benchmark",
                            source_file=run_meta["source_file"],
                        )
                        print(f"  v2: {_n} benchmark_runs under run_id={_v2_run_id}")
                        _purpose_state(args)["rows"] += _n if args.purpose else 0
                        _stored = True
                    except BatchParked as _v2_parked:
                        v2_parked_files.append(xml_path.name)
                        incomplete_runs.add(str(_v2_run_id))
                        print(
                            f"  [warn] v2 rows parked, not stored: {_v2_parked}",
                            file=sys.stderr,
                        )
                        _purpose_skipped(args, "its v2 rows were parked")
                    except Exception as _v2_err:
                        v2_failed_files.append(xml_path.name)
                        incomplete_runs.add(str(_v2_run_id))
                        print(
                            f"  [warn] v2 write failed: {_v2_err!r}",
                            file=sys.stderr,
                        )
                        _purpose_skipped(args, "its v2 write failed")
                if _v2_run_id:
                    _perf_leg(artifact_legs, args, _v2_run_id, len(benchmarks))

            if not bench_ready and v2db and not args.write_v1:
                _v2_unavailable(v2_failed_files, xml_path.name, v2db)

            if _stored:
                total_benchmarks += len(benchmarks)
                print(f"  Inserted {len(benchmarks)} benchmark rows")
            else:
                print(
                    f"  No benchmark rows stored from {xml_path.name} (see the v2 lines above)"
                )

        else:
            print("  Detected: test-result XML")
            _purpose_skipped(args, "it is a test-result report, not a perf report")
            run, cases = parse_test_xml(xml_path)
            if run is None:
                continue
            _ts = run["triggered_at"]
            _ts = _ts.astimezone(UTC) if _ts.tzinfo else _ts.replace(tzinfo=UTC)
            run_started = min(run_started or _ts, _ts)

            # One run_id per TEST RUN, not per XML file: the dispatching orchestrator
            # generates a uuid and threads it down as --run-id, and stamps the SAME value on
            # artifact_results, so the two tables join. `filename` stays the per-file
            # discriminator among the rows that share it.
            # Falls back to a fresh uuid4 when --run-id is absent or not a uuid (a standalone
            # or GHA-only run): the rows are still valid, just not linked to an artifact.
            # Resolved BEFORE dedup, which keys on it.
            run_id = _threaded_run_id(args) or str(uuid.uuid4())

            # Dedup on (run_id, filename): re-ingesting the SAME test run must be idempotent,
            # but two distinct runs must never collapse. runner_run_id mirrors run_id for a Jenkins/standalone leg, so it's only an independent signal for a GHA numeric id.
            runner_run_id = _runner_run_id(args, run_id)
            # v1-table reads, so gated on v1 being written. v2 dedups on its own table via
            # cases_already_ingested(run_id, component).
            v1_seen = False
            if args.write_v1:
                existing = client.query(
                    "SELECT count() FROM test_runs "
                    "WHERE run_id = {run_id:String} AND filename = {filename:String}",
                    parameters={"run_id": run_id, "filename": run["filename"]},
                )
                if (
                    existing.result_rows[0][0] == 0
                    and runner_run_id
                    and runner_run_id != run_id
                ):
                    # A GHA re-ingest mints a fresh uuid4, so fall back to the numeric run id
                    # to keep that path idempotent.
                    existing = client.query(
                        "SELECT count() FROM test_runs WHERE "
                        "runner_run_id = {runner_run_id:String} AND filename = {filename:String}",
                        parameters={
                            "runner_run_id": runner_run_id,
                            "filename": run["filename"],
                        },
                    )
                v1_seen = existing.result_rows[0][0] > 0
                if v1_seen:
                    print(f"  Already ingested — skipping {run['filename']}")
                    # v1 stays first-write-wins; a re-run attempt still reaches v2, whose
                    # attempt-aware dedup lets the newer results replace the older.
                    if not args.run_attempt:
                        continue
            # `errors` is printed separately from `failed` even though it is a SUBSET of
            # it: a run whose outcomes are pytest errors could not start (bad import,
            # unloadable model), which is a different triage path from N regressions.
            # Observed reading as "failed=581" for 581 errors.
            print(
                f"  run_id={run_id}  tests={run['total_tests']}  "
                f"passed={run['passed']}  failed={run['failed']}"
                + (f" (of which errors={run['errors']})" if run["errors"] else "")
                + f"  xpass={run['xpass']}  xfail={run['xfail']}  skipped={run['skipped']}"
            )

            if args.write_v1 and not v1_seen:
                insert_run(client, run_id, run, args)

                # The (run_id, filename) dedup above already covers this file; a run_id-only recheck here would skip a second file sharing the same run_id.
                insert_cases(client, run_id, cases, workflow=args.workflow)
                insert_properties(client, run_id, cases)

            # v2 tables, alongside v1. Failure here must never cost a v1 row: v1 is still
            # authoritative, so the experimental write is contained rather than allowed to
            # abort the loop and drop every remaining file's v1 insert.
            _v2_run_id = ""
            try:
                if v2db and not tables_present(client, v2db):
                    if not args.write_v1:
                        _v2_unavailable(
                            v2_failed_files,
                            xml_path.name,
                            v2db,
                            "functional-test (test_cases, test_case_runs)",
                        )
                elif v2db:
                    _v2_source, _v2_ext = source_and_external_run_id(args, run_id)
                    _v2_tier = (getattr(args, "trigger_type", "") or "").strip()
                    _v2_run_id = run_id_for(
                        args, run_id, args.platform or run["platform"], _v2_tier
                    )
                    if not _v2_run_id:
                        # Loud, because a blank run_id means these cases reach v2 unjoinable
                        # to any artifact -- and that reads downstream as "no tests ran".
                        print(
                            f"  [warn] v2 skipped: run_id not derivable "
                            f"(source={_v2_source} ext={_v2_ext!r} "
                            f"arch={args.platform or run['platform']!r} tier={_v2_tier!r}); "
                            f"--trigger-type is the field usually missing",
                            file=sys.stderr,
                        )
                        if not args.write_v1:
                            v2_failed_files.append(xml_path.name)
                    elif not args.run_attempt and TestResultWriter.rows_of_file(
                        client,
                        v2db,
                        _v2_run_id,
                        component_of(args, COMPONENT_DEFAULT),
                        xml_path.name,
                    ) >= len(cases):
                        # No attempt to tell runs apart: a complete file keeps its first write.
                        print(f"  v2: already ingested run_id={_v2_run_id} — skipping")
                    else:
                        # The replace path: the writer skips cases already stored, so a re-run
                        # finishes a file that parked or failed part way. Insert, then drop the
                        # earlier attempts: one that parks or fails keeps the previous attempt.
                        _n = replace_case_attempt(
                            client,
                            v2db,
                            component_of(args, COMPONENT_DEFAULT),
                            _v2_run_id,
                            cases,
                            xml_path.name,
                            attempt=args.run_attempt,
                            arch=args.platform or run["platform"],
                            row_props=dict(_opt(args, "case_props") or []),
                        )
                        print(f"  v2: {_n} test_case_runs under run_id={_v2_run_id}")

                    # Accumulated even when the cases were already ingested, so a re-ingest
                    # can still land a verdict that failed to write. The writer dedups.
                    if _v2_run_id and (artifact_spec(args)):
                        _acc = artifact_legs.setdefault(
                            (_v2_run_id, _v2_tier),
                            {"failed": 0, "total": 0, "duration_s": 0.0},
                        )
                        _acc["failed"] += int(run.get("failed", 0) or 0)
                        _acc["total"] += int(run.get("total_tests", 0) or 0)
                        _acc["duration_s"] += float(run.get("duration_s", 0) or 0)
                        _first_failure(_acc, cases)
                        _capability_legs(artifact_legs, _v2_run_id, cases)
            except BatchParked as _v2_parked:
                v2_parked_files.append(xml_path.name)
                incomplete_runs.add(str(_v2_run_id))
                print(
                    f"  [warn] v2 rows parked, not stored: {_v2_parked}",
                    file=sys.stderr,
                )
            except Exception as _v2_err:
                v2_failed_files.append(xml_path.name)
                incomplete_runs.add(str(_v2_run_id))
                print(
                    f"  [warn] v2 write failed, v1 unaffected: {_v2_err!r}",
                    file=sys.stderr,
                )

            total_cases += len(cases)
            if args.write_v1 and not v1_seen:
                print(
                    f"  Inserted {len(cases)} test cases + "
                    f"{sum(len(c['properties']) for c in cases)} properties"
                )

    if not _opt(args, "tag_date"):
        # The run's own day, not the ingest's: a run past midnight keeps its start date.
        args.tag_date = (run_started or datetime.now(UTC)).date()
    verdicts_recorded = _write_artifact_verdicts(
        client, v2db, args, artifact_legs, incomplete_runs
    )

    state = _purpose_state(args)
    if args.purpose and not state["rows"] and not state["skips"]:
        # Every file took a path that wrote no perf row and said nothing about the purpose.
        _refuse_purpose("no perf row was written, so run.purpose is recorded nowhere")
    print(f"\nDone. {len(xml_files)} file(s) processed.")
    print(f"  Test cases ingested:  {total_cases}")
    print(f"  Benchmarks ingested:  {total_benchmarks}")
    print(f"  Kernels ingested:     {total_kernels}")
    # Repeated here because the per-file warning goes to stderr, where the console
    # interleaves it far from the file it belongs to.
    if v2_failed_files:
        print(
            f"  [warn] v2 write FAILED for {len(v2_failed_files)} file(s): "
            + ", ".join(v2_failed_files)
        )
    if v2_parked_files:
        print(
            f"  [warn] v2 rows PARKED for {len(v2_parked_files)} file(s): "
            + ", ".join(v2_parked_files)
        )
    if unreadable_files:
        print(
            f"  [warn] {len(unreadable_files)} file(s) are not well-formed XML and were skipped: "
            + ", ".join(unreadable_files)
        )
    if args.dry_run:
        print("  dry run -- nothing written; would write:\n" + client.report())
    if args.strict and v2_failed_files:
        print("  [error] v2: --strict, and a v2 write failed", file=sys.stderr)
        sys.exit(1)
    if args.strict and unreadable_files:
        print(
            "  [error] --strict, and a file is not well-formed XML: "
            + ", ".join(unreadable_files),
            file=sys.stderr,
        )
        sys.exit(1)
    if not args.strict:
        for failed, what in (
            (v2_failed_files, f"v2 write failed for {len(v2_failed_files)} file(s)"),
            (
                unreadable_files,
                f"{len(unreadable_files)} file(s) are not well-formed XML",
            ),
            (not verdicts_recorded, "the artifact's verdicts were not all recorded"),
            (getattr(args, "misc_tags", None), "a tag fell back to misc"),
        ):
            if failed:
                print(
                    f"::warning title=ClickHouse::{what}; strict is false, so the step passes"
                )
    if args.strict and not verdicts_recorded:
        print(
            "  [error] v2: --strict, and the artifact's verdicts were not all recorded"
        )
        sys.exit(1)
    if args.strict and getattr(args, "misc_tags", None):
        print(f"  [error] v2: --strict, and tag(s) {args.misc_tags} fell back to misc")
        sys.exit(1)
    _exit_if_perf_zero(args.trigger_type, parsed_benchmarks, bool(benchmark_xmls))


if __name__ == "__main__":
    main()
