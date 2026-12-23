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

"""spyre-bench resolve-results: a `BenchmarkResults` envelope -> the generic "benchmarks" shape.

  spyre-bench resolve-results FILE [FILE ...] [--out PATH] [--strict]

Reads a `bench/v1alpha1` `kind: BenchmarkResults` file (docs/proposals/portable-results-schema.md)
and emits `{"benchmarks": [...]}` -- the same shape `convert-vllm` writes and the only shape the
ingest's `offline.benchmark_entries` accepts. That refusal is deliberate and stays: the envelope is
resolved here, before the ingest ever sees a file, rather than becoming a second accepted shape.

What resolving is, in one list, because every item of it is identity:

- **Merge**, per flattened leaf: a case's `system`/`load`/`props` override `defaults`' leaf by leaf,
  so a sweep states the varying dimension and nothing else.
- **Canonicalise**: the grouped authoring path (`system.parallelism.tensor`) is an ALIAS of the flat
  registry name (`tensor_parallel`), which is what the store hashes. A dotted key never reaches
  `props` unless the path is unregistered, which warns and fails under `--strict`.
- **Omit if default**: a value equal to the registry default is not written as a prop at all. That is
  what lets `serve` require `load.{model_type,token_count_source,warmup_included}` without re-keying
  a benchmark that was already implicitly running with those values.
- **Rewrite metrics**: a known alias becomes the canonical name, a `unit_aliases` entry is also
  CONVERTED by its factor, and a `renamed_to` deprecation is rewritten with a warning.
- **Derive the name** from the registry's `name_token`/`name_token_style`/`name_order`, which must
  equal `convert_vllm.case_name` -- tests/test_resolve_results.py pins that, because the name is a
  hash input (`BenchmarkId.derive(component, name, tags, disc, disc_keys)`) and one changed token is
  a new `benchmark_id`.
- **Fold repeats** per `fold`, through `convert_vllm.fold_repeats` so the arithmetic is one
  implementation, and stamp the trust chain the same way `convert_vllm.build_run_props` does.

Strictness: an unknown PROP name warns and fails under `--strict`, because an unregistered spelling
is how one dimension becomes three incomparable series. An unknown RUN prop name only ever warns:
run props are never hashed, so an unregistered one cannot split anything, and refusing them would
block importing a harness whose provenance fields we do not own. A different spelling of a dimension
already named fails always, whatever `--strict` says.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from spyre_bench import cliutil, convert_vllm, engine
from spyre_bench.cliutil import UsageError

REGISTRY_DIR = Path(__file__).resolve().parent / "core" / "registries"
DIMENSIONS_PATH = REGISTRY_DIR / "dimension-registry.json"
METRICS_PATH = REGISTRY_DIR / "metric-registry.json"
SCHEMA_PATH = REGISTRY_DIR / "results.schema.json"

API_VERSION = "bench/v1alpha1"
KIND = "BenchmarkResults"
# The authoring blocks the resolver flattens into flat prop spellings, and the one it does not.
GROUPED_BLOCKS = ("system", "load")
NATIVE_BLOCK = "native"
NATIVE_PREFIX = "native."
# A team-private dimension: never a standard name, so it is not an "unknown" one either.
PRIVATE_PREFIX = "x-"
# What a repeat becomes. `samples` is the envelope's default (review question 5).
FOLDS = ("mean", "samples", "separate")
DEFAULT_FOLD = "samples"
# Input spellings of the serving kind, whose required set the per-kind contract fires on.
SERVE_MODES = ("serve", "serving")
# A repeat's INDEX on an unfolded row, spelled as the ingest spells it
# (spyre_clickhouse_ingest.vllm.REPEAT_PROP); convert_vllm.REPEAT_COUNT_PROP is the folded COUNT.
REPEAT_PROP = "run.repeat"
# Refused outright in an authored file, matched case-insensitively, mirroring the ingest's
# offline.RESERVED_RUN_KEYS / RESERVED_PREFIXES: a producer must not assert its own provenance.
RESERVED_PREFIXES = ("run.", "claim.")
RESERVED_NAMES = ("upload_id", "round")
# Which producer fields become run props. `command` and `adapter` deliberately do not: a command line
# carries paths and sometimes tokens, and the redaction rule for it is not specified.
PRODUCER_FIELDS = ("tool", "tool_version")
# Unit conversions a `renamed_to` rewrite may need; an unlisted pair is refused rather than guessed.
UNIT_FACTORS = {("s", "ms"): 1000.0, ("ms", "s"): 0.001}


class Notes:
    """Warnings collected while resolving one file; `flag` is the subset `--strict` refuses.

    Deduplicated, because every warning here is about a SPELLING and a sweep states the same
    spelling once per case -- thirty copies of one line is how a warning stops being read.
    """

    def __init__(self, strict=False):
        self.strict, self.warnings, self.flagged = strict, [], []
        self.unregistered_metrics = set()

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def flag(self, message):
        """A warning `--strict` turns into a refusal (unknown name, missing accelerator)."""
        self.warn(message)
        if message not in self.flagged:
            self.flagged.append(message)

    def unregistered_metric(self, metric):
        """Collected rather than warned one by one: a vLLM serve run carries 23 metrics against the
        registry's 13, so the percentiles alone would bury every warning that matters."""
        self.unregistered_metrics.add(metric)

    def report(self, where):
        if self.unregistered_metrics:
            names = ", ".join(sorted(self.unregistered_metrics))
            self.warn(f"not registered metrics, resolved as development: {names}")
        for message in self.warnings:
            print(f"warning: {where}: {message}", file=sys.stderr)
        if self.strict and self.flagged:
            raise UsageError(f"{where}: --strict refuses:\n  " + "\n  ".join(self.flagged))


def _read_json(path, what):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise UsageError(f"{path}: not readable as {what}: {e}") from None


class DimensionRegistry:
    """`core/registries/dimension-registry.json`: the flat canonical name of every spelling."""

    def __init__(self, doc):
        self.version = (doc.get("metadata") or {}).get("version", "")
        self.by_name = {d["name"]: d for d in doc.get("dimensions", [])}
        # An alias never shadows a canonical name: `backend` is both, and the entry wins.
        self.of_alias = {}
        for entry in self.by_name.values():
            for alias in entry.get("aliases", ()):
                if alias not in self.by_name:
                    self.of_alias.setdefault(alias, entry["name"])
        self.name_tokens = sorted(
            (e.get("name_order", 0), e["name"], e["name_token"], e.get("name_token_style", "num"))
            for e in self.by_name.values()
            if e.get("name_token")
        )

    def canonical(self, spelling, notes, identity_position):
        """The canonical flat name of one authored spelling, warning as the stability rules say."""
        entry = self.by_name.get(spelling)
        if entry is None and spelling in self.of_alias:
            entry = self.by_name[self.of_alias[spelling]]
            # A grouped path is the RECOMMENDED authoring spelling, not a legacy one, so flattening
            # it is silent. Only a foreign flat alias is worth a line.
            if not spelling.startswith(tuple(f"{g}." for g in GROUPED_BLOCKS)):
                notes.warn(f"{spelling} is an alias of {entry['name']}, written as {entry['name']}")
        if entry is None:
            if not spelling.startswith(PRIVATE_PREFIX):
                unknown = f"{spelling} is not a registered dimension, resolved as development"
                notes.flag(unknown) if identity_position else notes.warn(unknown)
            return spelling, None
        if entry.get("stability") == "deprecated" and entry.get("renamed_to"):
            target = entry["renamed_to"]
            notes.warn(f"{spelling} is deprecated, written as {target}")
            return target, self.by_name.get(target)
        return entry["name"], entry


class MetricRegistry:
    """`core/registries/metric-registry.json`: the canonical metric name and its unit factor."""

    def __init__(self, doc):
        self.version = (doc.get("metadata") or {}).get("version", "")
        self.by_name = {m["name"]: m for m in doc.get("metrics", [])}
        self.of_alias, self.of_unit_alias = {}, {}
        for entry in self.by_name.values():
            for alias in entry.get("aliases", ()):
                if alias not in self.by_name:
                    self.of_alias.setdefault(alias, entry["name"])
            for alias, conversion in (entry.get("unit_aliases") or {}).items():
                if alias not in self.by_name:
                    self.of_unit_alias.setdefault(alias, (entry["name"], conversion))

    def _factor(self, metric, from_unit, to_unit):
        if from_unit == to_unit:
            return 1.0
        factor = UNIT_FACTORS.get((from_unit, to_unit))
        if factor is None:
            raise UsageError(f"{metric}: no conversion from {from_unit or '?'} to {to_unit or '?'}")
        return factor

    def canonical(self, metric, notes):
        """(canonical name, factor to multiply every sample by)."""
        entry = self.by_name.get(metric)
        if entry is not None and entry.get("renamed_to"):
            target = self.by_name.get(entry["renamed_to"])
            if target is None:
                raise UsageError(f"{metric}: renamed_to {entry['renamed_to']}, which is not a metric")
            notes.warn(f"{metric} is deprecated, written as {target['name']} in {target.get('unit', '')}")
            return target["name"], self._factor(metric, entry.get("unit", ""), target.get("unit", ""))
        if entry is not None:
            return metric, 1.0
        if metric in self.of_alias:
            target = self.of_alias[metric]
            notes.warn(f"{metric} is an alias of {target}, written as {target}")
            return target, 1.0
        if metric in self.of_unit_alias:
            target, conversion = self.of_unit_alias[metric]
            notes.warn(f"{metric} is {target} in {conversion.get('from_unit', '')}, converted")
            return target, float(conversion.get("factor", 1.0))
        # Never flagged: a run's --metric-percentiles decide which percentiles exist, so an
        # unregistered metric name is normal and nothing about it keys a benchmark.
        notes.unregistered_metric(metric)
        return metric, 1.0

    def unit(self, metric):
        """The metric's unit for a `unit.<metric>` run prop; the suffix rules mirror
        spyre_clickhouse_ingest.vllm.metric_unit, so the two upload routes label alike."""
        entry = self.by_name.get(metric)
        if entry and entry.get("unit"):
            return entry["unit"]
        if metric.endswith("_ms"):
            return "ms"
        if metric.endswith("latency"):
            return "s"
        if "_pct_" in metric:
            return "%"
        if "_mb_" in metric or metric.endswith("_mb"):
            return "MB"
        return ""


def registries():
    """The packaged dimension and metric registries."""
    return (
        DimensionRegistry(_read_json(DIMENSIONS_PATH, "the dimension registry")),
        MetricRegistry(_read_json(METRICS_PATH, "the metric registry")),
    )


def flatten(tree, prefix=""):
    """{'model': {'name': 'x'}} -> {'system.model.name': 'x'} under prefix 'system'."""
    out = {}
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        out.update(flatten(value, path) if isinstance(value, dict) else {path: value})
    return out


def _reserved(name):
    lowered = name.lower()
    return lowered in RESERVED_NAMES or lowered.startswith(RESERVED_PREFIXES)


def _check_value(name, value, where):
    """Raise unless the value is one the ingest will accept as a prop."""
    if isinstance(value, bool):
        raise UsageError(f"{where}: {name} is a boolean; the ingest refuses booleans in props")
    if value is None:
        raise UsageError(f"{where}: {name} is null; a dimension that does not apply is omitted")
    if isinstance(value, str) and not value.strip():
        raise UsageError(f"{where}: {name} is empty; an empty value is not a dimension")
    if not isinstance(value, (str, int, float)):
        raise UsageError(f"{where}: {name} is {type(value).__name__}; props are strings or numbers")


def prop_sources(block):
    """[(authored spelling, registry lookup, value), ...] of one defaults or case block.

    The flat `props` map is looked up under the bare name and reported under `props.<name>`, so
    stating one dimension twice -- `run_mode` beside `props.run_mode`, `system.parallelism.tensor`
    beside `props.tensor_parallel` -- is caught rather than silently resolved to one of them.
    """
    out = []
    if "run_mode" in block:
        out.append(("run_mode", "run_mode", block["run_mode"]))
    for group in GROUPED_BLOCKS:
        if isinstance(block.get(group), dict):
            out += [(k, k, v) for k, v in flatten(block[group], group).items()]
    if isinstance(block.get("props"), dict):
        out += [(f"props.{k}", k, v) for k, v in flatten(block["props"]).items()]
    return out


def resolve_props(block, reg, notes, where):
    """One block's flat canonical props: aliases rewritten, defaults omitted, values checked."""
    out, origin = {}, {}
    for spelling, lookup, value in prop_sources(block):
        if _reserved(lookup):
            raise UsageError(f"{where}: {spelling} is reserved; the receiving channel assigns it")
        name, entry = reg.canonical(lookup, notes, identity_position=True)
        if name in out:
            raise UsageError(f"{where}: {origin[name]} and {spelling} are both {name}; name a dimension once")
        origin[name] = spelling
        if entry is not None:
            value = (entry.get("value_aliases") or {}).get(value, value)
        _check_value(spelling, value, where)
        if entry is not None:
            if entry.get("type") == "integer" and isinstance(value, float):
                raise UsageError(
                    f"{where}: {spelling} is {value}, not an integer; identity hashes the string, so "
                    f'{value} would key as "{value}" and not as "{int(value)}"'
                )
            if entry.get("enum") and value not in entry["enum"]:
                raise UsageError(f"{where}: {spelling} is {value!r}, not one of {', '.join(map(str, entry['enum']))}")
            if entry.get("role") == "context":
                notes.flag(f"{spelling} is run context, not identity; state it under run_props")
            if entry.get("omit_if_default") and "default" in entry:
                if engine.norm(str(value)) == engine.norm(str(entry["default"])):
                    continue
        out[name] = value
    return out


def resolve_run_props(block, reg, notes, where):
    """One block's run props, plus its `native` tree flattened under `native.<tool>.<flag>`."""
    out, origin = {}, {}
    for spelling, value in (block.get("run_props") or {}).items():
        if _reserved(spelling):
            raise UsageError(f"{where}: {spelling} is reserved; the receiving channel assigns it")
        name, entry = reg.canonical(spelling, notes, identity_position=False)
        if name in out:
            raise UsageError(f"{where}: {origin[name]} and {spelling} are both {name}; name a dimension once")
        origin[name] = spelling
        _check_value(spelling, value, where)
        if entry is not None and entry.get("role") == "identity":
            notes.flag(f"{spelling} is identity, not run context; state it under props")
        out[name] = value
    if isinstance(block.get(NATIVE_BLOCK), dict):
        for flag, value in flatten(block[NATIVE_BLOCK]).items():
            _check_value(f"{NATIVE_BLOCK}.{flag}", value, where)
            out[f"{NATIVE_PREFIX}{flag}"] = value
    return out


def resolve_measurements(raw, metrics, notes, where):
    """metric -> samples, with aliases rewritten and `unit_aliases` converted by their factor."""
    out, origin = {}, {}
    for metric in sorted(raw):
        samples = raw[metric]
        samples = samples if isinstance(samples, list) else [samples]
        if not samples:
            raise UsageError(f"{where}: {metric} measures nothing; omit a metric rather than send it empty")
        name, factor = metrics.canonical(metric, notes)
        if name in out:
            raise UsageError(f"{where}: {origin[name]} and {metric} are both {name}; name a metric once")
        origin[name] = metric
        values = []
        for value in samples:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise UsageError(f"{where}: {metric} sample {value!r} is not a finite number")
            values.append(value if factor == 1.0 else float(value) * factor)
        out[name] = values
    return out


def derive_name(props, reg, where):
    """{run_mode}_{model}[_ds-...][_mc-...][_tp<N>]... from the registry's own name tokens.

    Equal to `convert_vllm.case_name` by construction and by test: the registry's `name_token`,
    `name_token_style` and `name_order` are that function's two hard-coded tables restated as data,
    and the name is a hash input, so a single changed token is a new benchmark.
    """
    run_mode, model = props.get("run_mode"), props.get("model")
    if not run_mode:
        raise UsageError(f"{where}: no run_mode; it is the benchmark kind and the first name token")
    if not model:
        raise UsageError(f"{where}: no model; it is the prop that keeps two runs apart")
    tokens = [str(run_mode), convert_vllm.slugify_model(str(model))]
    for _, name, token, style in reg.name_tokens:
        if name not in props:
            continue
        value = props[name]
        if style == "slug":
            tokens.append(f"{token}-{convert_vllm.slugify(str(value)) or 'other'}")
        else:
            tokens.append(f"{token}{value}")
    return "_".join(tokens)


def _iterations(case, where):
    value = case.get("iterations", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise UsageError(f"{where}: iterations is {value!r}; it is the count behind the aggregates")
    return value


def _tags(block, case):
    """Hashed as a deduplicated set, so it is written as one."""
    return sorted({*(block.get("tags") or ()), *(case.get("tags") or ())})


def resolve_case(case, defaults, reg, metrics, notes, where):
    """One case -> one unfolded generic row, with every identity decision already taken."""
    props = {**resolve_props(defaults, reg, notes, f"{where}: defaults"), **resolve_props(case, reg, notes, where)}
    run_props = {
        **resolve_run_props(defaults, reg, notes, f"{where}: defaults"),
        **resolve_run_props(case, reg, notes, where),
    }
    measurements = resolve_measurements(case.get("measurements") or {}, metrics, notes, where)
    for metric in measurements:
        unit = metrics.unit(metric)
        if unit:
            run_props[f"unit.{metric}"] = unit
    name = case.get("name")
    if name:
        notes.warn(f"name {name!r} overrides the derived name, which changes the benchmark_id")
    return {
        "name": name or derive_name(props, reg, where),
        "measurements": measurements,
        "backend": case.get("backend", defaults.get("backend", "")),
        "iterations": _iterations(case, where),
        "props": props,
        "run_props": run_props,
        "tags": _tags(defaults, case),
    }


def _trust_chain(doc, reg, notes):
    """What the resolver stamps and a producer may not: provenance and the trust chain.

    Identical to `convert_vllm.build_run_props`' chain, so a `BenchmarkResults` upload is trusted no
    more than a converted one: `run.validity=external` caps any regression it is given, and the
    off-baseline `run.purpose` keeps it out of every baseline window.
    """
    out = {}
    producer = dict(doc.get("producer") or {})
    # The schema declares `harness` a deprecated alias of `tool`; honouring it here is the difference
    # between a v1 file keeping its provenance and losing it silently.
    if producer.get("harness") and not producer.get("tool"):
        notes.warn("producer.harness is a deprecated alias of producer.tool, recorded as tool")
        producer["tool"] = producer.pop("harness")
    for field in PRODUCER_FIELDS:
        value = producer.get(field)
        if isinstance(value, str) and value.strip():
            out[f"producer.{field}"] = value.strip()
    stated = doc.get("registry_version")
    if isinstance(stated, str) and stated.strip() and stated.strip() != reg.version:
        notes.warn(f"registry_version {stated.strip()} was resolved against {reg.version}")
    out["registry_version"] = (stated or reg.version) if isinstance(stated, str) else reg.version
    purpose = doc.get("purpose")
    purpose = purpose.strip() if isinstance(purpose, str) and purpose.strip() else convert_vllm.DEFAULT_PURPOSE
    return {**out, **convert_vllm.EXTERNAL_RUN_PROPS, convert_vllm.PURPOSE_PROP: purpose}


def _fold(batch, how, notes):
    """A group of repeats -> the rows it becomes. `separate` keeps one row per repeat."""
    if how == "separate":
        if len(batch) == 1:
            return list(batch)
        # The INDEX rides on the row, never in props: disc_keys is positional, so a key there would
        # re-key every benchmark already stored. v_bench_views groups on it.
        return [{**row, "run_props": {**row["run_props"], REPEAT_PROP: str(i)}} for i, row in enumerate(batch, 1)]
    warn = []
    folded = convert_vllm.fold_repeats(batch, how, warn)
    for message in warn:
        notes.warn(message)
    if len({tuple(sorted((k, str(v)) for k, v in r["run_props"].items())) for r in batch}) > 1:
        notes.warn(f"{batch[0]['name']}: the folded repeats differ in run_props; the first repeat's are kept")
    return [folded]


def resolve_document(doc, reg, metrics, notes, where):
    """One `BenchmarkResults` envelope -> its generic rows, folded as `fold` says."""
    if doc.get("apiVersion") != API_VERSION or doc.get("kind") != KIND:
        raise UsageError(f"{where}: not a {API_VERSION} {KIND} ({doc.get('apiVersion')} {doc.get('kind')})")
    defaults = doc.get("defaults")
    cases = doc.get("cases")
    if not isinstance(defaults, dict) or not isinstance(cases, list) or not cases:
        raise UsageError(f"{where}: a {KIND} needs a defaults object and a non-empty cases list")
    how = doc.get("fold", DEFAULT_FOLD)
    if how not in FOLDS:
        raise UsageError(f"{where}: fold {how!r} is not one of {', '.join(FOLDS)}")
    chain = _trust_chain(doc, reg, notes)
    rows = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise UsageError(f"{where}: cases[{index}] is not an object")
        row = resolve_case(case, defaults, reg, metrics, notes, f"{where}: cases[{index}]")
        row["run_props"] = {**row["run_props"], **chain}
        rows.append(row)
    if any(str(r["props"].get("run_mode", "")) in SERVE_MODES for r in rows):
        missing = [p for p in ("accelerator", "accelerator_count") if not any(p in r["props"] for r in rows)]
        if missing:
            notes.flag(
                f"a serve file states no {' or '.join(missing)}; it is recommended, not required, because it has "
                "no registry default, so adding it later re-keys the benchmark"
            )
    groups = {}
    for row in rows:
        groups.setdefault(convert_vllm.identity(row), []).append(row)
    return [row for batch in groups.values() for row in _fold(batch, how, notes)]


def schema_validator():
    """A Draft 2020-12 validator for the envelope, or None when jsonschema is not installed.

    `engine.SUBSET` is deliberately not extended for this: the envelope schema uses `not`, `oneOf`,
    `propertyNames` and `minProperties`, none of which that stdlib fallback has, and growing the
    validator every shipped schema runs through would be a cost paid by all of them for one.
    """
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        return None
    return Draft202012Validator(_read_json(SCHEMA_PATH, "the envelope schema"))


def resolve_file(path, reg, metrics, strict, validator):
    """One envelope file -> its rows, validated against the schema when jsonschema is installed."""
    doc = _read_json(path, f"a {KIND} envelope")
    notes = Notes(strict)
    if validator is not None:
        errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
        if errors:
            where = lambda e: "/".join(str(p) for p in e.absolute_path) or "(root)"  # noqa: E731
            raise UsageError(
                f"{path}: does not validate:\n  " + "\n  ".join(f"{where(e)}: {e.message}" for e in errors)
            )
    elif strict:
        raise UsageError(f"{path}: --strict needs jsonschema to validate the envelope (pip install 'jsonschema>=4')")
    rows = resolve_document(doc, reg, metrics, notes, str(path))
    notes.report(str(path))
    return rows


def resolve(paths, strict=False, validate=True):
    """The generic rows of every path, for a caller that is not the CLI (the tests, a script).

    Folding is per file: `fold` is a field of the envelope, so two files may legitimately disagree
    about it. A benchmark resolved twice ACROSS files is refused rather than left for the writer to
    merge silently with its samples concatenated. `fold: separate` is the one case where rows share
    an identity on purpose, so the check runs per `run.repeat` cohort rather than over every row.
    """
    paths = [Path(p) for p in paths]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise UsageError(f"{', '.join(missing)}: no such file")
    if strict and not validate:
        raise UsageError("--strict and --no-schema contradict: strict resolving includes the schema")
    reg, metrics = registries()
    validator = schema_validator() if validate else None
    if validator is None and validate and not strict:
        print("warning: jsonschema is not installed, so the envelope was not validated", file=sys.stderr)
    rows = [row for path in paths for row in resolve_file(path, reg, metrics, strict, validator)]
    cohorts = {}
    for row in rows:
        cohorts.setdefault(row["run_props"].get(REPEAT_PROP, ""), []).append(row)
    for cohort in cohorts.values():
        convert_vllm.refuse_duplicates(cohort)
    return rows


def execute(a):
    rows = resolve(a.inputs, strict=a.strict, validate=not a.no_schema)
    text = json.dumps({"benchmarks": rows}, indent=2, sort_keys=True)
    if not a.out:
        print(text)
        return cliutil.EXIT_OK
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(f"wrote {out} ({len(rows)} row(s))", file=sys.stderr)
    return cliutil.EXIT_OK


def parser():
    ap = argparse.ArgumentParser(prog="spyre-bench resolve-results", description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", metavar="FILE", help=f"a {API_VERSION} {KIND} file")
    ap.add_argument("--out", help="a .json results file to write; default: print to stdout")
    ap.add_argument("--strict", action="store_true",
                    help="refuse what is only warned about otherwise: an unknown prop name, a prop that the registry "
                         "calls run context, and a serve file that states no accelerator. CI uploads should run this")  # fmt: skip
    ap.add_argument("--no-schema", action="store_true",
                    help="skip JSON Schema validation (for a draft file under review); the resolver's own checks stay")  # fmt: skip
    return ap


def main(argv=None):
    return cliutil.run_main(execute, parser(), argv)


if __name__ == "__main__":
    sys.exit(main())
