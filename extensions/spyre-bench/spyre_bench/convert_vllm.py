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

"""spyre-bench convert-vllm: native `vllm bench` JSON -> the generic "benchmarks" results shape.

  spyre-bench convert-vllm FILE [FILE ...] [--model NAME] [--arch A] [--out PATH] [--repeats]

Reads what `vllm bench {latency,throughput,serve} --output-json` wrote and emits
`{"benchmarks": [...]}` -- the shape the ingest's `kind: "benchmarks"` bundle carries in
`results/*.json`, validated by its `offline.benchmark_entries` and keyed by its
`bundle.generic_entries`. That kind hashes a benchmark's identity over EVERY prop it carries, so a
row naming its model in props can never collide with another model's; the ingest's own
filename-driven `kind: "vllm"` path keys on name tokens alone and silently merges two models
uploaded under one filename, which is what this exists to avoid.

Repeats: `--repeats` folds inputs that convert to the SAME benchmark -- same name, same props --
into one row, so three runs of one configuration upload as one three-sample row rather than three
rows the store cannot tell apart. `--repeat-metrics mean` averages them instead. See fold_repeats
for why that has to happen here, and DEFAULT_REPEAT_METRICS for why samples is the default.

Trust: a converted run is one we did not orchestrate, so every row is stamped `run.validity=external`
and `run.purpose=upload`. That keeps it out of every baseline window and caps any regression it is
given at `suspected`. `--purpose` is the only part an uploader may change, and only
`--purpose nightly|weekly|merge` makes the run build baselines. `run.trust` is not written here at
all -- the receiving channel assigns it. See EXTERNAL_RUN_PROPS.

Scope: this writes results content only. It does not seal a bundle.json around it and never talks
to Artifactory or ClickHouse -- `spyre-bench upload` does that with the output. It is also not the
catalog-side `identity: {mode: ingest}` feature (docs/README.md), which keys a benchmark spyre-bench
itself ran; this converts results spyre-bench never orchestrated.
"""

import argparse
import json
import sys
from pathlib import Path

import regex as re

from spyre_bench import cliutil
from spyre_bench.cliutil import UsageError

# Signature keys and metric names mirror spyre_clickhouse_ingest.vllm (extract_vllm_metrics,
# _LATENCY_METRICS/_THROUGHPUT_METRICS/_SERVE_METRICS, sample_count). They are copied, not imported:
# the ingest is an optional extra here (pyproject [project.optional-dependencies] ingest) and only
# ingest_adapter.py may reach for it, so importing it would turn an optional dependency into a hard
# one for every install. tests/test_convert_vllm.py pins the two in step where they must agree.
LATENCY_SIGNATURE = ("avg_latency",)
THROUGHPUT_SIGNATURE = ("requests_per_second", "tokens_per_second")
SERVE_SIGNATURE = ("request_throughput", "output_throughput")

_LATENCY_METRICS = ("avg_latency",)
_THROUGHPUT_METRICS = ("elapsed_time", "requests_per_second", "tokens_per_second")
_SERVE_SCALARS = ("request_throughput", "output_throughput", "total_token_throughput")
# vLLM names its percentile metrics from --metric-percentiles, so the set varies per run: a run
# with `--metric-percentiles 50,95` emits p50_*/p95_* and nothing else. Matching the shape rather
# than a fixed list keeps whatever the run actually measured, including the std_*/p100_* fields the
# ingest's own 15-entry _SERVE_METRICS omits.
_SERVE_PERCENTILE_RE = re.compile(r"^(?:mean|median|std|p\d+)_(?:ttft|tpot|itl|e2el)_ms$")

# The schema a run_mode label names, for --run-mode on a record whose shape we do not recognise.
_SCHEMA_OF_RUN_MODE = {"latency": "latency", "throughput": "throughput", "serve": "serve", "serving": "serve"}
# The label a schema carries by default. `serve` is what every serving case under
# suites/llm-serving/ declares, and what the DimensionRegistry's run_mode enum names;
# `serving` is an accepted input alias only.
RUN_MODE_OF_SCHEMA = {"latency": "latency", "throughput": "throughput", "serve": "serve"}
RUN_MODES = tuple(_SCHEMA_OF_RUN_MODE)

# Identity dimensions vLLM's client-side JSON reports itself, per schema: prop name <- record field.
_REPORTED_DIMS = {
    "serve": (("concurrency", "max_concurrency"), ("num_prompts", "num_prompts")),
    # Its own count field: a throughput run reports num_requests, never num_prompts.
    "throughput": (("num_requests", "num_requests"),),
    "latency": (),
}
# Dimensions only a flag can supply: these are server launch parameters, which the benchmark client
# never sees. An absent one is left out entirely rather than defaulted -- a fabricated tp1 would
# key a 4-card run as a 1-card one.
_FLAG_DIMS = ("tensor_parallel", "max_model_len", "max_num_seqs", "input_len", "output_len")
# String dimensions a flag adds that also key a benchmark: the dataset the prompts came from and the
# hardware configuration measured. One model on two datasets, or on two card counts, stays two series.
_FLAG_STRING_DIMS = ("dataset", "machine_config")
# Run facts: where it ran, but never what separates one series (the host label and free notes).
_RUN_STRING_FIELDS = ("machine", "machine_notes")
# The trust chain of a converted run, stamped by the converter because the producer cannot state it.
#
# A file reaching this command is by construction a run we did not orchestrate: there is no placement
# probe behind it, no environment fingerprint, and no ValidityPolicy that judged it, so the engine's
# usual validity block (engine._validity_block) is never written for it. Left unstated, both failure
# directions are silent. The verdict view (schema 85) treats an ABSENT `run.purpose` as
# baseline-eligible, so the run joins the baseline window of its series and becomes the median later
# runs are judged against; and the readers' validity cap is guarded on a non-empty validity, so an
# absent one caps nothing and the run can be reported `regressed` on no judgement at all.
#
# `external` is the engine's own word for exactly this (core/pack.yaml admits it for run.validity, and
# engine.VALIDITY_ORDER ranks it below `unqualified_env`), so a converted run caps any regression at
# `suspected` with reason `validity_external`.
#
# Validity alone does NOT keep the run out of baselines -- the view's `eligible` reads purpose and
# invalidation state, never validity -- so the off-baseline PURPOSE is what does that work:
# benchmark_baseline_purposes is ('nightly', 'weekly', 'merge') and `upload` is in none of them.
#
# `run.trust` is deliberately NOT written here: it is in the ingest's RESERVED_RUN_KEYS
# (spyre_clickhouse_ingest.offline), assigned by the receiving channel from the upload's own trust and
# REFUSED outright in a results file. That is the same rule for the same reason -- a producer must not
# be able to assert its own trustworthiness -- and it is why validity is not a flag either. Purpose is
# a flag because it declares INTENT, not trustworthiness.
VALIDITY_PROP, PURPOSE_PROP = "run.validity", "run.purpose"
EXTERNAL_RUN_PROPS = {VALIDITY_PROP: "external"}
DEFAULT_PURPOSE = "upload"
# prop -> name token prefix for the string dimensions, read in this order after the model.
_NAME_SLUG_TOKENS = (("dataset", "ds"), ("machine_config", "mc"))
# prop -> name token prefix, in the order the catalog's case names spell them
# (serving_<model>_tp<N>_c<N>_n<N>_len<N>_seqs<N>, latency_<model>_tp<N>_in<N>_out<N>).
_NAME_TOKENS = (
    ("tensor_parallel", "tp"), ("concurrency", "c"), ("num_prompts", "n"),
    ("max_model_len", "len"), ("max_num_seqs", "seqs"), ("input_len", "in"), ("output_len", "out"),
)  # fmt: skip

_SLUG_STRIP_RE = re.compile(r"[^a-z0-9.-]+")

# How many repeats a folded row averaged, recorded as a RUN prop. Never a prop: props are identity
# (`bundle.generic_entries` hashes `sorted(props)`), so a 3-repeat row and a later 4-repeat row of
# the same configuration have to stay one series. Spelled apart from the ingest's own `run.repeat`
# (spyre_clickhouse_ingest.vllm.REPEAT_PROP), which is a repeat's INDEX on an unfolded row.
REPEAT_COUNT_PROP = "run.repeat_count"
# What a metric becomes when repeats are folded.
REPEAT_METRICS = ("mean", "samples")
# Matches the envelope's own `fold` default, so one configuration resolves the same either way.
DEFAULT_REPEAT_METRICS = "samples"


def detect_schema(record):
    """'latency' | 'throughput' | 'serve' | '' -- the disjoint signature-key test the ingest's
    extract_vllm_metrics uses, so a record this calls `serve` is a record it calls `serve`."""
    for schema, signature in (
        ("latency", LATENCY_SIGNATURE),
        ("throughput", THROUGHPUT_SIGNATURE),
        ("serve", SERVE_SIGNATURE),
    ):
        if any(key in record for key in signature):
            return schema
    return ""


def resolve_schema(record, run_mode_flag):
    """detect_schema(record), else the schema --run-mode names, else ''. The flag is a fallback for
    a shape we do not recognise, never an override: a record carrying serve's keys is read as serve
    even under --run-mode latency, so --run-mode only ever relabels, never remaps the fields."""
    return detect_schema(record) or _SCHEMA_OF_RUN_MODE.get(run_mode_flag or "", "")


def _number(value):
    """value as a float, or None when it is not one. Bools are not measurements."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def extract_metrics(record, schema):
    """metric -> value for the schema's scalars. The list fields (latencies, ttfts, itls,
    generated_texts, ...) are the raw samples behind these aggregates and are never carried."""
    out = {}
    if schema == "latency":
        for key in _LATENCY_METRICS:
            value = _number(record.get(key))
            if value is not None:
                out[key] = value
        percentiles = record.get("percentiles")
        for pct, raw in percentiles.items() if isinstance(percentiles, dict) else ():
            value = _number(raw)
            if value is not None:
                out[f"p{pct}_latency"] = value
    elif schema == "throughput":
        for key in _THROUGHPUT_METRICS:
            value = _number(record.get(key))
            if value is not None:
                out[key] = value
    elif schema == "serve":
        for key, raw in record.items():
            if key not in _SERVE_SCALARS and not _SERVE_PERCENTILE_RE.match(key):
                continue
            value = _number(raw)
            if value is not None:
                out[key] = value
    return out


def sample_count(record, schema):
    """The n behind the aggregates: latency iterations, serve requests, or a throughput run's one
    timed pass. 0 when the record does not say. Mirrors the ingest's vllm.sample_count."""
    if schema == "latency":
        latencies = record.get("latencies")
        return len(latencies) if isinstance(latencies, list) else 0
    if schema == "throughput":
        return 1
    completed = record.get("completed")
    return completed if isinstance(completed, int) and not isinstance(completed, bool) else 0


def resolve_model(record, model_flag):
    """--model, else the record's own model_id. Raises when neither says: the model is the prop
    that keeps two runs apart, so guessing it is how rows collide."""
    if model_flag and model_flag.strip():
        return model_flag.strip()
    reported = record.get("model_id")
    if isinstance(reported, str) and reported.strip():
        return reported.strip()
    raise UsageError("no model: the record carries no model_id, so name it with --model")


def slugify(value):
    """The value as a name token: lower-cased, anything else a '-'."""
    return _SLUG_STRIP_RE.sub("-", value.lower()).strip("-")


def slugify_model(model):
    """The model as a name token: the part after the last '/', lower-cased, anything else a '-'.

    Not the catalog's abbreviations -- it spells qwen2.5-0.5b-instruct as `qwen05b`, which is a
    judgement call this cannot make. Pass --model qwen05b to reproduce one of those names.
    """
    return slugify(model.rsplit("/", 1)[-1]) or "model"


def build_run_props(a):
    """The row's run facts: where it ran, the uploader's notes, and the trust chain of a converted run.

    None of these key a benchmark, so two hosts measuring the same dataset stay one series unless the
    hardware config differs. See EXTERNAL_RUN_PROPS for why `external` and an off-baseline purpose are
    the defaults, and why only the purpose is a flag.
    """
    run_props = {"arch": a.arch} if a.arch else {}
    for key in _RUN_STRING_FIELDS:
        value = getattr(a, key, None)
        if isinstance(value, str) and value.strip():
            run_props[key] = value.strip()
    purpose = getattr(a, "purpose", None)
    purpose = purpose.strip() if isinstance(purpose, str) and purpose.strip() else DEFAULT_PURPOSE
    return {**run_props, **EXTERNAL_RUN_PROPS, PURPOSE_PROP: purpose}


def build_props(record, schema, run_mode, model, a):
    """The row's props: its model, its run mode, and every identity dimension that is known.

    All of them, not just the ones the name spells. `bundle.generic_entries` keys a benchmark over
    `sorted(props)`, so a dimension living only in the name string stops separating two runs the
    moment --name is reused across a sweep -- the same way the ingest's filename-keyed vllm path
    merges two models. In props it keeps them apart whatever the name says.
    """
    props = {"model": model, "run_mode": run_mode}
    for prop, field in _REPORTED_DIMS[schema]:
        value = record.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            props[prop] = value
        elif isinstance(value, str) and value.strip():
            props[prop] = value.strip()
    for prop in _FLAG_DIMS:
        value = getattr(a, prop, None)
        if value is not None:
            props[prop] = value
    for prop in _FLAG_STRING_DIMS:
        value = getattr(a, prop, None)
        if isinstance(value, str) and value.strip():
            props[prop] = value.strip()
    return props


def case_name(run_mode, model, props):
    """{run_mode}_{model}[_ds-{dataset}][_mc-{config}][_tp{N}][_c{N}][_n{N}][_len{N}][_seqs{N}][_in{N}][_out{N}].

    Read off props, so the name can never claim a dimension props does not carry, or omit one it
    does. num_requests is deliberately not a token: the catalog's throughput cases carry none.
    """
    tokens = [run_mode, slugify_model(model)]
    tokens += [f"{prefix}-{slugify(props[prop]) or 'other'}" for prop, prefix in _NAME_SLUG_TOKENS if prop in props]
    tokens += [f"{prefix}{props[prop]}" for prop, prefix in _NAME_TOKENS if prop in props]
    return "_".join(tokens)


def convert_record(record, where, a):
    """One native record -> one generic-bundle row. Raises UsageError naming `where` when the
    record is not a vLLM result, measures nothing, or names no model."""
    schema = resolve_schema(record, a.run_mode)
    if not schema:
        raise UsageError(
            f"{where}: not a vllm bench result (no {', '.join(LATENCY_SIGNATURE + THROUGHPUT_SIGNATURE + SERVE_SIGNATURE)}); "  # noqa: E501
            "say which it is with --run-mode"
        )
    measurements = extract_metrics(record, schema)
    if not measurements:
        raise UsageError(f"{where}: a {schema} record with no metric in it")
    try:
        model = resolve_model(record, a.model)
    except UsageError as e:
        raise UsageError(f"{where}: {e}") from None
    run_mode = a.run_mode or RUN_MODE_OF_SCHEMA[schema]
    props = build_props(record, schema, run_mode, model, a)
    return {
        "name": a.name or case_name(run_mode, model, props),
        "measurements": {k: [v] for k, v in measurements.items()},
        "backend": a.backend,
        "iterations": sample_count(record, schema),
        "props": props,
        "run_props": build_run_props(a),
        "tags": [],
    }


def identity(row):
    """What makes two converted rows the same benchmark: its name and every prop, stringified and
    sorted -- the key `bundle.generic_entries` hashes. Two rows sharing it are one benchmark
    measured twice, whatever the files they came from were called."""
    return (row["name"], tuple(sorted((k, str(v)) for k, v in row["props"].items())))


def fold_repeats(batch, how=DEFAULT_REPEAT_METRICS, warn=None):
    """One row from repeats of one benchmark, or `batch[0]` when there is only the one.

    `how` says what a metric becomes: "mean" its arithmetic mean across the repeats that measured
    it, "samples" every repeat's value, in the order the files were read. Either is honest in the
    results shape, whose `measurements` is a metric's SAMPLES (spyre_clickhouse_ingest.schema
    BenchmarkRunRow), and the store means a multi-sample metric for display -- so "samples" shows
    the same headline number and keeps the spread, while "mean" is the one the file itself states.

    `iterations` is summed: the aggregates now stand for every repeat's requests together, which is
    how the writer's own `_merge_fact` totals them. The repeat count lands in `run_props`.

    Folding belongs here rather than being left to the store. The writer merges one row per
    (benchmark, backend), so repeats left as separate rows in ONE generic results file collapse
    there anyway -- samples concatenated, iterations summed, nobody told. The ingest's native vLLM
    path escapes that by inserting once per repeat under `run.repeat` (spyre_clickhouse_ingest
    .vllm, "One insert per repeat"), which the generic `benchmarks` bundle has no equivalent of.
    Doing the arithmetic here makes it explicit and keeps the row count honest.
    """
    if len(batch) == 1:
        return batch[0]
    samples = {}
    for r in batch:
        for metric, values in r["measurements"].items():
            samples.setdefault(metric, []).extend(values)
    if warn is not None:
        for metric in sorted(samples):
            measured = sum(metric in r["measurements"] for r in batch)
            if measured != len(batch):
                warn.append(
                    f"{batch[0]['name']}: {metric} was measured by {measured} of {len(batch)} repeats, so its "
                    f"{how} is over those {measured} (a run's --metric-percentiles decide which percentiles it has)"
                )
    return {
        **batch[0],
        "measurements": {m: [sum(v) / len(v)] if how == "mean" else list(v) for m, v in sorted(samples.items())},
        "iterations": sum(r["iterations"] for r in batch),
        "run_props": {**batch[0]["run_props"], REPEAT_COUNT_PROP: str(len(batch))},
    }


def group_repeats(path_rows, how=DEFAULT_REPEAT_METRICS, warn=None):
    """`path_rows` regrouped by identity: [(sources, [one folded row]), ...], first-seen order.

    Keyed on the converted identity, never on the file name -- repeats of one run are commonly
    written by one script under one name, and the dashboard renames duplicate uploads apart before
    they ever reach this, so a name is neither necessary nor sufficient for telling repeats apart.
    """
    groups = {}
    for sources, rows in path_rows:
        for r in rows:
            found = groups.setdefault(identity(r), ([], []))
            found[0].extend(sources)
            found[1].append(r)
    return [(sources, [fold_repeats(rows, how, warn)]) for sources, rows in groups.values()]


def refuse_duplicates(rows):
    """Raise when two rows are the same benchmark: written as they are, the store would merge them
    with their samples concatenated and say nothing, which is `--repeats` without the arithmetic."""
    seen, repeated = set(), []
    for r in rows:
        key = identity(r)
        if key in seen and r["name"] not in repeated:
            repeated.append(r["name"])
        seen.add(key)
    if repeated:
        raise UsageError(
            f"{', '.join(repeated)}: converted more than once from these inputs. Pass --repeats to fold repeats of "
            "one run into a single averaged row, or tell them apart with the launch parameter they differ in "
            "(--tensor-parallel/--max-model-len/--dataset/...)"
        )


def read_records(path):
    """The records in one --output-json file: its object, or the objects of a list of them."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise UsageError(f"{path}: not readable as JSON: {e}") from None
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        records = [r for r in data if isinstance(r, dict)]
        if records:
            return records
    raise UsageError(f"{path}: holds no vllm bench result object")


def convert_paths(paths, a):
    """[(path, [row, ...]), ...], in the order the paths were given."""
    return [(path, [convert_record(r, path.name, a) for r in read_records(path)]) for path in paths]


def _fan_out(path_rows, out):
    """One <name>.json per input, under `out`: a directory of results files, ready for
    `results --benchmarks-dir`."""
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for sources, rows in path_rows:
        target = out / f"{rows[0]['name']}.json"
        if target in written:
            raise UsageError(
                f"{', '.join(str(p) for p in sources)} and {written[target]} both convert to {target.name}: they are "
                "either repeats of one run, which --repeats folds into a single averaged row, or they differ in "
                "something this cannot see (a server launch parameter), so give each its own "
                "--model/--tensor-parallel/..., or merge them by passing --out as a single .json file"
            )
        written[target] = ", ".join(str(p) for p in sources)
        target.write_text(json.dumps({"benchmarks": rows}, indent=2, sort_keys=True) + "\n")
        print(f"wrote {target} ({len(rows)} row(s))", file=sys.stderr)


def execute(a):
    if a.repeat_metrics and not a.repeats:
        raise UsageError("--repeat-metrics describes how --repeats folds a metric, so it needs --repeats")
    paths = [Path(p) for p in a.inputs]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise UsageError(f"{', '.join(missing)}: no such file")
    path_rows = [([path], rows) for path, rows in convert_paths(paths, a)]
    if a.repeats:
        warn = []
        path_rows = group_repeats(path_rows, a.repeat_metrics or DEFAULT_REPEAT_METRICS, warn)
        for message in warn:
            print(f"warning: {message}", file=sys.stderr)
    rows = [row for _, batch in path_rows for row in batch]
    # After folding: --repeats is how three inputs legitimately become the one row --name can name.
    if a.name and len(rows) != 1:
        raise UsageError(f"--name names one benchmark, but {len(rows)} rows were converted")
    if not a.out:
        if len(paths) > 1 and len(rows) != 1:
            raise UsageError("--out PATH: more than one input has nowhere to print to")
        refuse_duplicates(rows)
        print(json.dumps({"benchmarks": rows}, indent=2, sort_keys=True))
        return cliutil.EXIT_OK
    out = Path(a.out)
    if a.out.endswith(("/", "\\")) or out.is_dir():
        _fan_out(path_rows, out)
        return cliutil.EXIT_OK
    refuse_duplicates(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"benchmarks": rows}, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out} ({len(rows)} row(s))", file=sys.stderr)
    return cliutil.EXIT_OK


def parser():
    ap = argparse.ArgumentParser(prog="spyre-bench convert-vllm", description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", metavar="FILE",
                    help="what `vllm bench {latency,throughput,serve} --output-json` wrote")  # fmt: skip
    ap.add_argument("--out",
                    help="a .json results file to write (rows of every input merged), or a directory "
                         "(one <name>.json per input); default: print to stdout")  # fmt: skip
    ap.add_argument("--model", help="the model measured (default: the record's model_id; required when it has none)")
    ap.add_argument("--run-mode", choices=RUN_MODES,
                    help="the run mode to record (default: the record's own shape)")  # fmt: skip
    ap.add_argument("--tensor-parallel", type=int, metavar="N", help="cards the server ran on (tp<N> in the name)")
    ap.add_argument("--max-model-len", type=int, metavar="N", help="the server's --max-model-len (len<N>)")
    ap.add_argument("--max-num-seqs", type=int, metavar="N", help="the server's --max-num-seqs (seqs<N>)")
    ap.add_argument("--input-len", type=int, metavar="N", help="fixed prompt length, if the run used one (in<N>)")
    ap.add_argument("--output-len", type=int, metavar="N", help="fixed generation length, if the run used one (out<N>)")
    ap.add_argument("--dataset",
                    help="the dataset the prompts came from: part of the row's identity (ds-<slug> in the name); "
                         "any name is accepted, or see `spyre-bench catalogs --datasets` for the packaged ones")  # fmt: skip
    ap.add_argument("--machine-config",
                    help="the hardware configuration measured, e.g. spyre-4card: part of the row's identity (mc-<slug>)")  # fmt: skip
    ap.add_argument("--machine", help="the machine or host that measured it (run context, not identity)")
    ap.add_argument("--machine-notes", help="free-text notes about the machine (run context, not identity)")
    ap.add_argument(
        "--purpose",
        help=f"what the run was for, as run_props[{PURPOSE_PROP!r}] (default {DEFAULT_PURPOSE}, which builds no "
        "baseline). A baseline purpose (nightly, weekly, merge) lets the run join its series' baseline window: "
        "say it only for a run you orchestrated as one. run.trust and run.validity stay external either way",
    )
    ap.add_argument("--backend", default="spyre", help="the stack measured (default spyre)")
    ap.add_argument("--arch", help="where it ran, e.g. s390x: recorded as run_props.arch (default: unrecorded)")
    ap.add_argument("--name", help="the benchmark name, overriding the one built from the model and the dimensions")
    ap.add_argument("--repeats", action="store_true",
                    help="fold inputs that convert to the same benchmark (same model, same launch parameters, same "
                         "client dimensions) into one row: every repeat's value kept as a sample, iterations summed, "
                         f"the count recorded as run_props[{REPEAT_COUNT_PROP!r}]")  # fmt: skip
    ap.add_argument("--repeat-metrics", choices=REPEAT_METRICS,
                    help=f"with --repeats, what a metric becomes: {DEFAULT_REPEAT_METRICS!r} (default) every repeat's "
                         "value, which the store means for display and keeps the spread of, 'mean' the mean over the "
                         "repeats, which is the one number the file itself states")  # fmt: skip
    return ap


def main(argv=None):
    return cliutil.run_main(execute, parser(), argv)


if __name__ == "__main__":
    sys.exit(main())
