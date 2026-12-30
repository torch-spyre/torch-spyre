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

"""vLLM bench JSON -> spyre_v2 benchmarks / benchmark_runs (report_kind 'vllm').

The one shaping of spyre-inference's perf results, used by its live ingest
(.github/scripts/ingest_vllm_benchmarks.py) and by offline results bundles, so a bundled run's
rows cannot differ from a live one's. The runner writes native `<test_name>.json` (latency /
throughput / serve schemas) and, with SAVE_TO_PYTORCH_BENCHMARK_FORMAT set, vLLM's
`<test_name>.pytorch.json`. test_name is `<run_mode>_<model>_tp<N>_in<N>_out<N>`.
Its host resource sampler adds `<test_name>.host_resources.json`: one
`{test_name, metric, value[, model]}` record per line.
"""

import glob
import json
import logging
import os
import time
from json import JSONDecodeError
from typing import Any

import regex as re

from .client import tables_present
from .writer import benchmarks_already_ingested, insert_benchmarks
from . import schema

log = logging.getLogger(__name__)

BENCH_COMPONENT = "spyre-inference"
REPORT_KIND = "vllm"
RUN_MODES = ("latency", "throughput", "serve", "serving")
# In the hash, not merely in props: mode and the input shapes are what separate two runs of
# the same model. Positional: reordering re-keys every benchmark.
BENCH_ID_KEYS = (
    "record_type",
    "run_mode",
    "tensor_parallel",
    "input_len",
    "output_len",
)
# A concurrency sweep's name (serving_<model>_c<N>_n<N>_..._len<N>_seqs<N>) also carries these.
# A separate tuple, not appended to BENCH_ID_KEYS: every key emits into the hash even when
# absent, so appending would re-key every existing vLLM benchmark.
SWEEP_ID_KEYS = BENCH_ID_KEYS + (
    "concurrency",
    "num_prompts",
    "max_model_len",
    "max_num_seqs",
)
# Case facts recorded as props on the benchmark and its runs, never among the hash inputs: the
# dataset the prompts came from and the hardware configuration measured. disc_keys is positional,
# so a key here re-keys nothing -- and the case name and tensor_parallel already keep the series apart.
CASE_PROPS = ("dataset", "machine_config")


def case_props(props) -> dict:
    """The case facts among a bundle's props, or {}: recorded for reading, never hashed."""
    return {k: str(props[k]) for k in CASE_PROPS if (props or {}).get(k)}


# Serving shape, recorded as run props only: never hash inputs, so no benchmark is re-keyed.
# Names are the registered ones (metric-context.yaml facets; tensor_parallel is the stored spelling
# of the `tp` facet). The runner writes SHAPE_CONFIG_KEYS under `serve_shape`; the rest is read off
# vLLM's own record, the measured token means as actual_*_len, never as the hashed input_len/output_len.
# A reader takes if(run.props[k] != '', run.props[k], bench.props[k]): a missing Map key is '', not NULL.
SHAPE_CONFIG_KEYS = (
    "tensor_parallel",
    "spyre_devices",
    "max_model_len",
    "dtype",
    "kv_cache_dtype",
    "prefix_caching_enabled",
    "speculative_decoding",
)
SHAPE_VALUE_MAX = 64
SPYRE_DEVICES_MAX = 128
_SHAPE_ENUMS = {
    "dtype": {"fp32", "bf16", "fp16", "fp8", "fp4", "int8", "int4"},
    "kv_cache_dtype": {"auto", "fp16", "bf16", "fp8", "fp8_e4m3", "fp8_e5m2"},
    "prefix_caching_enabled": {"true", "false"},
}
_DEVICE_LIST = re.compile(r"[0-9]+(,[0-9]+)*")
_DROPPED: set[tuple[str, str]] = set()


def _drop(key: str, why: str) -> None:
    if (key, why) not in _DROPPED:
        _DROPPED.add((key, why))
        log.warning("serve_shape key %r dropped: %s", key, why)


def _scalar(key: str, value: Any) -> str | None:
    """A runner config value as a short string; None (logged once per key and reason per ingest) unless a
    plain scalar the key accepts. spyre_devices is validated whole, never truncated."""
    if isinstance(value, bool):
        text = str(value).lower()
    elif isinstance(value, (str, int, float)):
        text = str(value)
    else:
        _drop(key, f"not a scalar ({type(value).__name__})")
        return None
    if key == "spyre_devices":
        if len(text) > SPYRE_DEVICES_MAX or not _DEVICE_LIST.fullmatch(text):
            _drop(key, "not a comma-separated device list within the length cap")
            return None
        return text
    text = text[:SHAPE_VALUE_MAX]
    if key in _SHAPE_ENUMS:
        text = text.lower()
    if not text:
        _drop(key, "empty")
    elif key in _SHAPE_ENUMS and text not in _SHAPE_ENUMS[key]:
        _drop(key, f"{text!r} is not one of the registered values")
    else:
        return text
    return None


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_serve(record: dict[str, Any]) -> bool:
    return "request_throughput" in record or "output_throughput" in record


def shape_props(record: dict[str, Any]) -> dict[str, str]:
    """The serving shape of one native serve record, {} for any other record: the runner's
    `serve_shape` block plus num_prompts, concurrency (the client cap, absent when unbounded) and
    the mean input/output tokens per completed request."""
    if not _is_serve(record):
        return {}
    given = record.get("serve_shape")
    shape = {
        k: text
        for k, v in (given if isinstance(given, dict) else {}).items()
        if k in SHAPE_CONFIG_KEYS and (text := _scalar(k, v)) is not None
    }
    for key, field in (
        ("num_prompts", "num_prompts"),
        ("concurrency", "max_concurrency"),
    ):
        if (n := _count(record.get(field))) is not None:
            shape[key] = str(n)
    done = _count(record.get("completed"))
    for key, field in (
        ("actual_input_len", "total_input_tokens"),
        ("actual_output_len", "total_output_tokens"),
    ):
        total = record.get(field)
        if done and isinstance(total, (int, float)) and not isinstance(total, bool):
            shape[key] = f"{total / done:.1f}"
    return shape


# Scalar metrics per vLLM bench schema; list fields (latencies, itls, ttfts, ...) are the raw
# samples behind these aggregates and are skipped.
_LATENCY_METRICS = ("avg_latency",)
_THROUGHPUT_METRICS = ("elapsed_time", "requests_per_second", "tokens_per_second")
_SERVE_METRICS = (
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "p99_itl_ms",
    "mean_e2el_ms",
    "median_e2el_ms",
    "p99_e2el_ms",
)
_UNITS = {
    "elapsed_time": "s",
    "requests_per_second": "req/s",
    "request_throughput": "req/s",
    "tokens_per_second": "tok/s",
    "output_throughput": "tok/s",
    "total_token_throughput": "tok/s",
}
# The HUD view cannot see the CI coordinates, so it reads them off benchmark_runs.props.
# A repeat is one execution of a benchmark; the engine writes each into its own subdir of raw_dir.
REPEAT_DIR_PREFIX = "repeat-"
REPEAT_PROP = "run.repeat"
_RUN_PROP_COLUMNS = ("repo", "head_branch", "workflow_id", "run_attempt", "job_id")
_RUN_PROP_EXTRA_KEYS = ("head_sha", "arch", "hardware_type")
_BENCH_TABLES = (schema.BENCHMARKS, schema.BENCHMARK_RUNS)


def read_benchmark_results(filepath: str) -> list[dict[str, Any]]:
    """The records of one JSON file, standard or JSONEachRow."""
    results: list = []
    with open(filepath) as f:
        try:
            r = json.load(f)
            if isinstance(r, dict):
                results.append(r)
            elif isinstance(r, list):
                results = r
        except JSONDecodeError:
            f.seek(0)
            for line in f:
                try:
                    r = json.loads(line)
                    if isinstance(r, dict):
                        results.append(r)
                    elif isinstance(r, list):
                        results.extend(r)
                except JSONDecodeError:
                    pass
    return results


def extract_vllm_metrics(record: dict[str, Any]) -> list[tuple[str, float]]:
    """(metric, value) pairs of one vLLM-native record.

    The three schemas are disjoint on their signature keys, so a record maps to exactly one.
    `percentiles` (latency) is flattened to `p{percentile}_latency`.
    """
    pairs: list[tuple[str, float]] = []

    def _add(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        pairs.append((name, float(value)))

    if "avg_latency" in record:
        for key in _LATENCY_METRICS:
            if key in record:
                _add(key, record[key])
        percentiles = record.get("percentiles")
        if isinstance(percentiles, dict):
            for pct, value in percentiles.items():
                _add(f"p{pct}_latency", value)
    elif "requests_per_second" in record or "tokens_per_second" in record:
        for key in _THROUGHPUT_METRICS:
            if key in record:
                _add(key, record[key])
    elif _is_serve(record):
        for key in _SERVE_METRICS:
            if key in record:
                _add(key, record[key])
    return pairs


def sample_count(record: dict[str, Any]) -> int:
    """The n behind a native record's aggregates: latency iterations, serve requests, or the
    one timed pass of a throughput run. 0 when the record does not say."""
    if "avg_latency" in record:
        latencies = record.get("latencies")
        return len(latencies) if isinstance(latencies, list) else 0
    if "requests_per_second" in record or "tokens_per_second" in record:
        return 1
    if _is_serve(record):
        completed = record.get("completed")
        return (
            completed
            if isinstance(completed, int) and not isinstance(completed, bool)
            else 0
        )
    return 0


def metric_unit(metric: str) -> str:
    """vLLM's own unit for a metric; its names encode ms but not seconds (latency, p99_latency).
    Host-resource metrics: *_pct_* are %, *_mb_* are MB."""
    if metric.endswith("_ms"):
        return "ms"
    if metric.endswith("latency"):
        return "s"
    if "_pct_" in metric:
        return "%"
    if "_mb_" in metric or metric.endswith("_mb"):
        return "MB"
    return _UNITS.get(metric, "")


def extract_pytorch_metrics(record: dict[str, Any]) -> list[tuple[str, float]]:
    """(metric, value) pairs of one `*.pytorch.json` record."""
    if "benchmark" not in record or "metric" not in record:
        return []
    metric = record["metric"]
    metric_name = metric.get("name", "unknown")
    return [(metric_name, float(v)) for v in metric.get("benchmark_values", [])]


def extract_host_resource_metrics(record: dict[str, Any]) -> list[tuple[str, float]]:
    """Return (metric_name, value) pairs from one *.host_resources.json record.

    Expected shape: {"test_name": "...", "metric": "host_cpu_pct_total_mean", "value": 42.1}
    """
    if "metric" not in record or "value" not in record:
        return []
    try:
        return [(record["metric"], float(record["value"]))]
    except (TypeError, ValueError):
        return []


def bench_name(filename: str) -> str:
    return (
        filename.removesuffix(".host_resources.json")
        .removesuffix(".pytorch.json")
        .removesuffix(".json")
    )


def repeat_of(path: str) -> str:
    """The repeat a results file sits under (`.../repeat-003/x.json` -> '3'), '' at the top level."""
    parent = os.path.basename(os.path.dirname(path))
    stem = parent.removeprefix(REPEAT_DIR_PREFIX)
    return (
        str(int(stem))
        if parent.startswith(REPEAT_DIR_PREFIX) and stem.isdigit()
        else ""
    )


def results_json(results_dir: str) -> tuple[list[str], set[str], set[str]]:
    """(native, pytorch, host-resource) JSON under `results_dir` and its repeat-NNN subdirs."""
    bases = (f"{results_dir}/", f"{results_dir}/{REPEAT_DIR_PREFIX}*/")
    found = {
        suffix: {p for b in bases for p in glob.glob(f"{b}*{suffix}")}
        for suffix in (".json", ".pytorch.json", ".host_resources.json")
    }
    pytorch, host = found[".pytorch.json"], found[".host_resources.json"]
    return sorted(found[".json"] - pytorch - host), pytorch, host


def model_from_record(record: dict[str, Any], filename: str) -> str:
    """Best-effort model name from a record, falling back to the file's test name."""
    raw_model = record.get("model")
    if isinstance(raw_model, str) and raw_model:
        return raw_model
    benchmark = record.get("benchmark", {})
    if not isinstance(benchmark, dict):
        benchmark = {}
    model_info = raw_model if isinstance(raw_model, dict) else {}
    return (
        benchmark.get("model")
        or benchmark.get("model_name")
        or model_info.get("name")
        or record.get("model_id")
        or bench_name(filename)
    )


def branch_or_blank(branch: str) -> str:
    """The branch, or '' when a caller passed a commit sha in its place: a 7-40 hex string
    would chart as a branch of its own."""
    b = (branch or "").strip()
    return (
        ""
        if 7 <= len(b) <= 40 and all(c in "0123456789abcdef" for c in b.lower())
        else b
    )


def extract_rows(
    results_dir: str,
    branch: str,
    sha: str,
    run_id: str,
    job_id: str,
    workflow: str,
    pr_number: int,
    arch: str = "x86_64",
    model: str = "",
    device: str = "spyre",
) -> list[dict[str, Any]]:
    """The flat (results_v3-shaped) rows of every benchmark JSON in `results_dir`.

    The `.pytorch.json` file is the source for every metric it carries (its names are what
    the HUD reads); the native file adds only the metrics it lacks, so no measurement is
    stored twice. `model` names a benchmark whose records name none (a native file with no
    `.pytorch.json` sibling). The host resource sampler writes `{test_name}.host_resources.json`.

    `device` is the stack these numbers came from, and becomes the `backend` column
    (bench_entries). It defaults to the new stack, so every existing caller is unchanged;
    `sendnn` is what lets the old stack's vLLM run land on the same benchmark_id as the new
    stack's, which is what v_benchmark_backend_compare joins on.
    """
    rows = []
    _DROPPED.clear()
    ts = int(time.time() * 1000)
    native_files, pytorch_files, host_resource_files = results_json(results_dir)
    log.info(
        "Found %d vLLM-native, %d PyTorch-format, and %d host-resource JSON files in %s",
        len(native_files),
        len(pytorch_files),
        len(host_resource_files),
        results_dir,
    )

    def _emit(
        filename: str,
        model: str,
        metric_name: str,
        value: float,
        n: int = 0,
        test_name: str = "",
        repeat: str = "",
    ) -> None:
        info = {
            "device": device,
            "arch": arch,
            "hardware_type": "IBM_Spyre",
            "model": model,
            "test_name": test_name or bench_name(filename),
            "head_sha": sha,
            "pr_number": pr_number,
            "value": value,
        }
        if repeat:
            info["repeat"] = repeat
        if n:
            info["iterations"] = n
        rows.append(
            {
                "timestamp": ts,
                "schema_version": "v3",
                "name": "spyre_e2e_benchmark",
                "metric": metric_name,
                "actual": float(value),
                "target": 0.0,
                "repo": "spyre-inference",
                "head_branch": branch_or_blank(branch),
                "workflow_id": int(run_id) if run_id.isdigit() else 0,
                "job_id": int(job_id) if job_id.isdigit() else 0,
                "run_attempt": 1,
                "extra": json.dumps(info),
            }
        )

    # Native latency/throughput JSON has no model key: take it from the sibling .pytorch.json.
    model_by_test: dict[str, str] = {}
    pytorch_metrics: dict[str, set[str]] = {}
    # Kept apart from the rows: a native record whose metrics all dedup away still has an n.
    samples_by_test: dict[str, int] = {}
    shape_by_test: dict[tuple[str, str], dict[str, str]] = {}

    for file, extractor in [
        *[(f, extract_pytorch_metrics) for f in sorted(pytorch_files)],
        *[(f, extract_vllm_metrics) for f in native_files],
        *[(f, extract_host_resource_metrics) for f in sorted(host_resource_files)],
    ]:
        filename = os.path.basename(file)
        test_name = bench_name(filename)
        repeat = repeat_of(file)
        try:
            records = read_benchmark_results(file)
        except Exception:
            log.exception("Failed to read benchmark results from %s", filename)
            continue
        if not records:
            log.warning("No results in %s", filename)
            continue
        before_rows = len(rows)

        is_pytorch = filename.endswith(".pytorch.json")
        is_host_resource = filename.endswith(".host_resources.json")

        for record in records:
            if not isinstance(record, dict):
                continue
            # host_resources records embed test_name; use it directly to avoid
            # filename-derived corruption.
            effective_test_name = (
                record.get("test_name") if is_host_resource else None
            ) or test_name
            # host_resources records carry 'model' directly; fall back to the
            # model_by_test cache (populated from pytorch files) rather than to
            # the mangled filename stem that model_from_record would produce.
            if is_host_resource:
                raw = record.get("model")
                record_model = (
                    raw if isinstance(raw, str) and raw else None
                ) or model_by_test.get(
                    (effective_test_name, repeat), effective_test_name
                )
            else:
                record_model = model_from_record(record, filename)
            if is_pytorch:
                if record_model != test_name:
                    model_by_test[(test_name, repeat)] = record_model
            elif not is_host_resource and record_model == test_name:
                record_model = (
                    model_by_test.get((test_name, repeat)) or model or record_model
                )
            # Dedup set is keyed on the resolved test_name and repeat, not the filename stem:
            # each repeat is its own measurement, so one must not dedup away against another.
            covered = pytorch_metrics.setdefault((effective_test_name, repeat), set())
            n = 0 if (is_pytorch or is_host_resource) else sample_count(record)
            if not (is_pytorch or is_host_resource) and (shape := shape_props(record)):
                shape_by_test[(effective_test_name, repeat)] = shape
            if n:
                samples_by_test.setdefault((effective_test_name, repeat), n)
            for metric_name, value in extractor(record):
                if is_pytorch:
                    covered.add(metric_name)
                elif metric_name in covered:
                    continue
                _emit(
                    filename,
                    record_model,
                    metric_name,
                    value,
                    n,
                    test_name=effective_test_name,
                    repeat=repeat,
                )
        extracted = len(rows) - before_rows
        if extracted:
            log.info("Extracted %d rows from %s", extracted, filename)
        else:
            log.warning("No usable metrics in %s", filename)

    counted = set()
    for r in rows:
        extra = json.loads(r["extra"])
        if extra.get("iterations"):
            counted.add((extra.get("test_name"), extra.get("repeat", "")))
    for r in rows:
        extra = json.loads(r["extra"])
        key = (extra.get("test_name"), extra.get("repeat", ""))
        if key in samples_by_test and key not in counted:
            extra["iterations"] = samples_by_test[key]
            counted.add(key)
        if shape := shape_by_test.get(key):
            extra["shape"] = shape
        r["extra"] = json.dumps(extra)

    log.info("Total rows extracted: %d", len(rows))
    return rows


def parse_input_shapes(test_name: str) -> dict[str, str]:
    """tp1_in64_out64 -> {tensor_parallel, input_len, output_len}: identity discriminators,
    without which tp1 and tp4 are one benchmark; a sweep's c/n/len/seqs tokens too."""
    out: dict[str, str] = {}
    for token in (test_name or "").split("_"):
        for prefix, key in (
            ("tp", "tensor_parallel"),
            ("in", "input_len"),
            ("out", "output_len"),
            ("c", "concurrency"),
            ("n", "num_prompts"),
            ("len", "max_model_len"),
            ("seqs", "max_num_seqs"),
        ):
            rest = token[len(prefix) :]
            if token.startswith(prefix) and rest.isdigit():
                out[key] = rest
    return out


def bench_entries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The flat rows in insert_benchmarks' entry shape: one entry per (benchmark, metric),
    merged by the writer into one benchmark_runs row per (benchmark, backend).

    iterations is set on ONE entry per benchmark: insert_benchmarks sums it across entries.

    `repeat` rides on the entry, never in `props`/`disc`: disc_keys is positional, so adding a
    key there would re-key every vLLM benchmark already stored.
    """
    entries = []
    counted: set[tuple[str, str]] = set()
    mismatched: set[tuple[str, str]] = set()
    for r in rows:
        extra = json.loads(r["extra"])
        name = extra.get("test_name") or ""
        if not name:
            continue
        repeat = str(extra.get("repeat", ""))
        props = {"record_type": "model", "run_mode": name.split("_")[0]}
        props.update(parse_input_shapes(name))
        model = extra.get("model", "")
        # Kept only when it says something the name does not already.
        if model and model != name:
            props["model"] = model
        run_props = {k: str(r.get(k, "")) for k in _RUN_PROP_COLUMNS}
        run_props.update({k: str(extra.get(k, "")) for k in _RUN_PROP_EXTRA_KEYS})
        shape = extra.get("shape") or {}
        run_props.update(shape)
        for k in props.keys() & shape.keys():
            if props[k] != shape[k] and (name, k) not in mismatched:
                mismatched.add((name, k))
                log.warning(
                    "%s: the name says %s=%s, the run reports %s; the benchmark keeps the name's",
                    name,
                    k,
                    props[k],
                    shape[k],
                )
        # One key per metric: the writer merges run_props by update.
        unit = metric_unit(r["metric"])
        if unit:
            run_props[f"unit.{r['metric']}"] = unit
        iterations = 0
        if extra.get("iterations") and (name, repeat) not in counted:
            counted.add((name, repeat))
            iterations = int(extra["iterations"])
        entries.append(
            {
                "name": name,
                "repeat": repeat,
                "tags": [],
                # A column, never a hash input: the axis a cross-backend comparison pivots on.
                "backend": extra.get("device", ""),
                "props": props,
                "measurements": {r["metric"]: [float(r["actual"])]},
                "iterations": iterations,
                "run_props": run_props,
                "disc": props,
                "disc_keys": SWEEP_ID_KEYS
                if set(props) - set(BENCH_ID_KEYS) - {"model"}
                else BENCH_ID_KEYS,
            }
        )
    return entries


def duration_s(rows: list[dict[str, Any]]) -> float:
    """The verdict's duration: each throughput run's own elapsed_time."""
    return sum(r["actual"] for r in rows if r.get("metric") == "elapsed_time")


def write_benchmarks(
    client, db: str, rows, run_id: str, row_props=None, append=False
) -> int:
    """benchmarks + benchmark_runs for one leg; 0 when the tables are absent or the leg's
    rows already landed. Raises on a write error: the caller decides what it costs."""
    if not tables_present(client, db, tables=_BENCH_TABLES):
        log.info(
            "benchmarks/benchmark_runs absent or stale in %s — v2 perf rows skipped", db
        )
        return 0
    if append:
        # A round adds to rows the run already holds; only its own earlier attempt is skipped.
        landed = (row_props or {}).get("upload_id") and schema.BenchmarkRuns.count_rows(
            client, db,
            "component = {c:String} AND run_id = {r:UUID} AND props['upload_id'] = {u:String}",
            {"c": BENCH_COMPONENT, "r": run_id, "u": row_props["upload_id"]},
        )  # fmt: skip
    else:
        landed = benchmarks_already_ingested(
            client, db, run_id, BENCH_COMPONENT, REPORT_KIND
        )
    if landed:
        log.info("v2 perf rows already present for run_id=%s — skipping", run_id)
        return 0
    # One insert per repeat: the writer merges to one row per (benchmark, backend), so a single
    # call would collapse a benchmark's repeats into one row. The dimension dedups identities, so
    # the benchmark's identity row is still written once. Unrepeated rows take the single-group
    # path and are byte-identical to before.
    # The case facts ride on the identity row too (a copy: bench_entries shares props and disc), and
    # on the fact rows through row_props. They are labels, never hash inputs.
    case = case_props(row_props)
    by_repeat: dict[str, list] = {}
    for entry in bench_entries(rows):
        if case:
            entry["props"] = {**entry["props"], **case}
        by_repeat.setdefault(entry.pop("repeat", ""), []).append(entry)
    by_repeat = by_repeat or {
        "": []
    }  # no rows still makes the one call, as it always did
    n = 0
    for repeat, entries in sorted(by_repeat.items()):
        n += insert_benchmarks(
            client,
            db,
            BENCH_COMPONENT,
            run_id,
            entries,
            report_kind=REPORT_KIND,
            row_props={
                **(row_props or {}),
                **({REPEAT_PROP: repeat} if repeat else {}),
            },
        )
    log.info(
        "Inserted %d benchmark_runs row(s) across %d repeat(s) under run_id=%s",
        n,
        len(by_repeat),
        run_id,
    )
    return n
