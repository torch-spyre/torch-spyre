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

"""`spyre-bench resolve-results`: a `BenchmarkResults` envelope resolved to generic rows.

Everything the resolver does is identity, so everything here is about a hash input:

  * the registry-driven name builder equals `convert_vllm.case_name` over every combination of the
    dimensions that carry a token -- the proposal's precondition 4, because the derived name is
    itself an input to `BenchmarkId.derive`
  * each of the proposal's seven envelopes resolves to the `resolved/` file beside it, which is the
    pinned output contract and the only thing proving the two registries say what the prose claims
  * the three examples aimed at the row already in the store still key to it
  * what `--strict` refuses, and -- just as load-bearing -- what it does not: an unregistered RUN
    prop stays a warning, because run props are never hashed and refusing them would block the
    llm-d import entirely

    python -m pytest -q -p no:cacheprovider tests/test_resolve_results.py
"""

import copy
import itertools
import json
from pathlib import Path

import pytest

from spyre_bench import convert_vllm, resolve_results as rr
from spyre_bench.cliutil import UsageError

EXT = Path(__file__).resolve().parent.parent
PKG = EXT / "docs" / "proposals" / "portable-results-schema"
EXAMPLES = PKG / "examples"
RESOLVED = EXAMPLES / "resolved"

# The component the proposal derives its ids under. Stated here because it is a hash input.
COMPONENT = "spyre-inference"
# The id of the serving row already in the store, which three examples exist to land on.
STORED_ID = "a8cd9900-4e75-53a7-8efa-9a928f43b46f"

jsonschema = pytest.importorskip("jsonschema", reason="the full validator is needed for this schema")


def _load(path):
    return json.loads(Path(path).read_text())


def _examples():
    """Every authored envelope that has a pinned resolved counterpart."""
    return sorted(p for p in EXAMPLES.glob("*.json") if (RESOLVED / p.name).is_file())


def _resolve(doc, tmp_path, name="envelope.json", **kw):
    """Resolve an in-memory envelope, through the real file path the CLI would take."""
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return rr.resolve([path], **kw)


# --------------------------------------------------------------------------- the packaged data


def test_the_packaged_registries_are_the_proposals_own_files():
    """Copied, not imported, like every other schema the package ships -- so a test keeps them equal.

    A drift here is silent and total: the registry is what decides which spelling is canonical, so a
    package resolving against a different one would write a different benchmark under the same name.
    """
    for packaged, source in (
        (rr.DIMENSIONS_PATH, EXAMPLES / "well-known-names.json"),
        (rr.METRICS_PATH, EXAMPLES / "metric-registry.json"),
        (rr.SCHEMA_PATH, PKG / "results.schema.json"),
    ):
        if not source.is_file():
            pytest.skip("the proposal folder ships only in a source checkout")
        assert packaged.read_text() == source.read_text(), f"{packaged.name} has drifted from {source}"


def test_the_registries_load_and_agree_on_their_version():
    reg, metrics = rr.registries()
    assert reg.version and reg.version == metrics.version
    assert reg.by_name["tensor_parallel"]["name_token"] == "tp"
    assert metrics.by_name["mean_ttft_ms"]["unit"] == "ms"


# --------------------------------------------------------------------------- precondition 4

# The dimensions `convert_vllm.case_name` itself tokenises, with a value that slugs to something
# different from itself, so a token built the wrong way round cannot pass by coincidence.
TOKEN_VALUES = {
    "dataset": "Trace DB2/32k",
    "machine_config": "spyre-4card",
    "tensor_parallel": 4,
    "concurrency": 5,
    "num_prompts": 200,
    "max_model_len": 32768,
    "max_num_seqs": 32,
    "input_len": 200,
    "output_len": 128,
}


def test_the_registry_tokens_are_the_converters_tables_restated_as_data():
    """`name_token`/`name_token_style`/`name_order` must be `case_name`'s two tables, in its order.

    The registry is a strict superset by exactly one entry: `request_rate`, which the converter has
    no flag for. Anything else appearing here changes a derived name, and so re-keys a benchmark.
    """
    reg, _ = rr.registries()
    got = [(name, token, style) for _, name, token, style in reg.name_tokens]
    want = [(n, t, "slug") for n, t in convert_vllm._NAME_SLUG_TOKENS]
    want += [(n, t, "num") for n, t in convert_vllm._NAME_TOKENS]
    assert [e for e in got if e[0] != "request_rate"] == want
    assert ("request_rate", "r", "num") in got, "the registry's one extra token has gone"
    # The slug tokens must still sort ahead of the numeric ones, which is what makes the two equal.
    styles = [style for _, _, _, style in reg.name_tokens]
    assert styles == sorted(styles, key="slug num".split().index)


@pytest.mark.parametrize("model", ["unsloth/gpt-oss-20b-BF16", "qwen05b", "ibm-granite/granite-3.3-8b-instruct"])
@pytest.mark.parametrize("run_mode", ["serve", "throughput", "latency"])
def test_the_registry_builds_the_same_name_as_the_converter(model, run_mode):
    """Precondition 4, over every subset of the tokenised dimensions rather than a sample of them.

    The derived name is a hash input, so this is the test that stops the resolver and the converter
    writing two series for one benchmark. 512 subsets x 3 models x 3 run modes.

    Every mismatch is collected before failing, not just the first: one wrong token looks the same as
    a wholly wrong builder until you can see which subsets survived.
    """
    reg, _ = rr.registries()
    names = sorted(TOKEN_VALUES)
    wrong = {}
    for size in range(len(names) + 1):
        for chosen in itertools.combinations(names, size):
            props = {"run_mode": run_mode, "model": model, **{k: TOKEN_VALUES[k] for k in chosen}}
            got, want = rr.derive_name(props, reg, "test"), convert_vllm.case_name(run_mode, model, props)
            if got != want:
                wrong[",".join(chosen) or "(no tokens)"] = f"{got} != {want}"
    assert not wrong, f"{len(wrong)} of 512 prop subsets build a different name:\n  " + "\n  ".join(
        f"{k}: {v}" for k, v in sorted(wrong.items())[:10]
    )


def test_a_name_is_refused_rather_than_derived_without_its_first_two_tokens():
    reg, _ = rr.registries()
    with pytest.raises(UsageError, match="no model"):
        rr.derive_name({"run_mode": "serve"}, reg, "test")
    with pytest.raises(UsageError, match="no run_mode"):
        rr.derive_name({"model": "m"}, reg, "test")


# --------------------------------------------------------------------------- the output contract


@pytest.mark.skipif(not RESOLVED.is_dir(), reason="the proposal folder ships only in a source checkout")
@pytest.mark.parametrize("path", _examples() or [pytest.param(None, marks=pytest.mark.skip)], ids=lambda p: p.name)
def test_every_example_resolves_to_the_file_beside_it(path):
    """The `resolved/` files are this resolver's output, regenerated from the envelopes by it.

    They were hand-written illustrations while the proposal was under review; now they are the
    pinned contract, so a change to any resolution rule shows up here as a diff rather than as a
    quietly re-keyed benchmark.
    """
    assert rr.resolve([path]) == _load(RESOLVED / path.name)["benchmarks"]


@pytest.mark.skipif(not RESOLVED.is_dir(), reason="the proposal folder ships only in a source checkout")
def test_the_three_examples_aimed_at_the_stored_row_reach_it():
    """single, repeats-existing and legacy-run-mode must all key to the id already in the store.

    Derived through `bundle.generic_entries`, which is what actually keys an uploaded row, so this
    is the adoption argument itself and not a restatement of it.
    """
    derive = pytest.importorskip("spyre_clickhouse_ingest.identity").BenchmarkId.derive
    entries = pytest.importorskip("spyre_clickhouse_ingest.bundle").generic_entries
    for name in ("vllm-serve-single.json", "vllm-serve-repeats-existing.json", "vllm-serve-legacy-run-mode.json"):
        (row,) = rr.resolve([EXAMPLES / name])
        (entry,) = entries([row])
        got = derive(COMPONENT, entry["name"], entry["tags"], entry["disc"], entry["disc_keys"])
        assert got == STORED_ID, name


@pytest.mark.skipif(not RESOLVED.is_dir(), reason="the proposal folder ships only in a source checkout")
def test_the_real_ingest_accepts_every_resolved_file():
    """The validator an upload actually meets: a non-empty `benchmarks` list of the closed key set.

    `offline.benchmark_entries` refuses the envelope itself twice over, which is the point -- the
    resolver runs before the ingest ever sees a file, so that refusal never has to be relaxed.
    """
    entries = pytest.importorskip("spyre_clickhouse_ingest.offline").benchmark_entries
    for path in sorted(RESOLVED.glob("*.json")):
        got = entries(path)
        assert got, path.name
        for entry in got:
            assert entry["measurements"], f"{path.name}: {entry['name']} carries no measurements"


@pytest.mark.skipif(not RESOLVED.is_dir(), reason="the proposal folder ships only in a source checkout")
def test_the_legacy_run_mode_alias_resolves_to_the_same_rows():
    """`run_mode: serving` is an input alias, so it must not reach the row -- it is the first name
    token and a hashed prop, and the two files differ in nothing else."""
    assert rr.resolve([EXAMPLES / "vllm-serve-legacy-run-mode.json"]) == rr.resolve(
        [EXAMPLES / "vllm-serve-single.json"]
    )


# --------------------------------------------------------------------------- resolution rules

SINGLE = {
    "apiVersion": rr.API_VERSION,
    "kind": rr.KIND,
    "producer": {"tool": "vllm", "tool_version": "0.11.0", "command": "vllm bench serve --max-concurrency 5"},
    "registry_version": "2026.12",
    "defaults": {
        "run_mode": "serve",
        "system": {"model": {"name": "unsloth/gpt-oss-20b-BF16"}, "accelerator": {"model": "spyre", "count": 4}},
        "load": {"model_type": "closed_loop", "token_count_source": "server", "warmup_included": 0},
        "run_props": {"arch": "s390x"},
    },
    "cases": [{"props": {"concurrency": 5}, "measurements": {"request_throughput": [1.2]}, "iterations": 200}],
}


def _merge(into, over):
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(into.get(key), dict):
            _merge(into[key], value)
        else:
            into[key] = value
    return into


def _single(**defaults):
    """`SINGLE` with `defaults` merged leaf by leaf, so a test states only the leaf it is about.

    A replacing update would drop the three `load` fields and `system.model` the serve contract
    requires, and every test would fail on the schema instead of on its own subject.
    """
    return _merge(copy.deepcopy(SINGLE), {"defaults": copy.deepcopy(defaults)})


def test_a_grouped_path_never_reaches_the_row(tmp_path):
    """The dotted authoring path is an ALIAS of the flat registry name, which is what gets hashed.

    Storing `system.parallelism.tensor` instead of `tensor_parallel` is a different benchmark, and
    by extension a re-keying of every serving row ever recorded.
    """
    (row,) = _resolve(_single(system={"parallelism": {"tensor": 4}}), tmp_path)
    assert row["props"]["tensor_parallel"] == 4
    assert not [k for k in row["props"] if "." in k and not k.startswith(rr.PRIVATE_PREFIX)]


def test_a_value_equal_to_its_registry_default_is_not_written_at_all(tmp_path):
    """omit-if-default is what lets the serve contract require the three semantics fields without
    re-keying a benchmark that was already implicitly running with those values."""
    (row,) = _resolve(SINGLE, tmp_path)
    assert not {"load_model_type", "token_count_source", "warmup_included"} & set(row["props"])
    (changed,) = _resolve(_single(load={"model_type": "open_loop"}), tmp_path, "b.json")
    assert changed["props"]["load_model_type"] == "open_loop"


def test_omit_if_default_compares_on_the_normalised_string(tmp_path):
    """Compared with `engine.norm`, so `"0"` and `0` are one value -- the ingest hashes the string,
    so a default written the other way round would key a second series for one benchmark.

    Resolved without the schema on purpose: the schema types `warmup_included` an integer and so
    refuses `"0"` outright. This is the belt to that braces, for the `--no-schema` route and for an
    integral dimension the overlay does not cover.
    """
    (row,) = _resolve(_single(load={"warmup_included": "0"}), tmp_path, validate=False)
    assert "warmup_included" not in row["props"]


def test_a_case_overrides_a_default_leaf_by_leaf(tmp_path):
    """A sweep states the varying dimension and nothing else; the rest must survive the merge."""
    doc = _single(system={"parallelism": {"tensor": 4, "pipeline": 2}})
    # A case that opens a grouped block stays grouped: `props` beside `system` in one object is the
    # two-spellings-for-one-dimension shape the schema refuses outright.
    doc["cases"][0] = {
        "system": {"parallelism": {"tensor": 8}},
        "load": {"concurrency": 5},
        "measurements": {"request_throughput": [1.2]},
        "iterations": 200,
    }
    (row,) = _resolve(doc, tmp_path)
    assert row["props"]["tensor_parallel"] == 8
    assert row["props"]["pipeline_parallel"] == 2


def test_one_dimension_under_two_spellings_is_refused(tmp_path):
    """Refused whatever --strict says: it is not a warning, it is two names for one hash input."""
    doc = _single(system={"parallelism": {"tensor": 4}})
    doc["defaults"]["props"] = {"tensor_parallel": 8}
    with pytest.raises(UsageError, match="both tensor_parallel"):
        _resolve(doc, tmp_path, validate=False)


def test_a_float_in_an_integer_dimension_is_refused(tmp_path):
    """JSON Schema calls 4.0 an integer, so the schema cannot catch this and the resolver must.

    Identity hashes `str(v)`, so 4.0 would key as "4.0" against every stored row's "4".
    """
    with pytest.raises(UsageError, match="not an integer"):
        _resolve(_single(system={"parallelism": {"tensor": 4.0}}), tmp_path, validate=False)
    (row,) = _resolve(_single(system={"parallelism": {"tensor": 4}}), tmp_path, "ok.json")
    assert row["props"]["tensor_parallel"] == 4


@pytest.mark.parametrize("value", [True, None, "", "   "])
def test_a_value_the_ingest_would_refuse_is_refused_here(tmp_path, value):
    doc = _single()
    doc["defaults"]["props"] = {"kv_cache_dtype": value}
    with pytest.raises(UsageError):
        _resolve(doc, tmp_path, validate=False)


def test_a_value_outside_a_registry_enum_is_refused(tmp_path):
    with pytest.raises(UsageError, match="not one of"):
        _resolve(_single(load={"token_count_source": "guessed"}), tmp_path, validate=False)


def test_a_reserved_key_is_refused_wherever_it_is_authored(tmp_path):
    """`run.*` and `claim.*` belong to the receiving channel; a producer asserting its own trust or
    repeat count is the thing the whole authored/emitted split exists to prevent."""
    for block in ("props", "run_props"):
        doc = _single()
        doc["defaults"][block] = {"run.repeat_count": "3"}
        with pytest.raises(UsageError, match="reserved"):
            _resolve(doc, tmp_path, f"{block}.json", validate=False)


def test_a_team_private_dimension_is_neither_rewritten_nor_warned(tmp_path):
    """`x-<team>.` is the escape hatch: it cannot collide with a standard name, so it is not unknown."""
    doc = _single()
    doc["defaults"]["props"] = {"x-aiops.trace_window": "2026-11-peak"}
    (row,) = _resolve(doc, tmp_path, strict=True)
    assert row["props"]["x-aiops.trace_window"] == "2026-11-peak"


def test_native_flags_land_in_run_props_under_their_tool(tmp_path):
    """Raw harness flags are kept without being promoted to identity just to survive. They are the
    only dotted keys that reach the store, and nothing hashes them."""
    doc = _single()
    doc["defaults"]["native"] = {"vllm": {"--scheduling-policy": "fcfs", "--max-num-batched-tokens": 8192}}
    (row,) = _resolve(doc, tmp_path, validate=False)
    assert row["run_props"]["native.vllm.--scheduling-policy"] == "fcfs"
    # The JSON type survives: the ingest stringifies run props itself, and 8192 is not "8192.0".
    assert row["run_props"]["native.vllm.--max-num-batched-tokens"] == 8192
    assert not [k for k in row["props"] if k.startswith(rr.NATIVE_PREFIX)]


# --------------------------------------------------------------------------- metrics


def test_a_metric_alias_is_rewritten_and_a_unit_alias_is_converted(tmp_path):
    doc = _single()
    doc["cases"][0]["measurements"] = {"req_per_sec": [1.2], "mean_ttft_s": [0.38], "avg_latency_ms": [1500]}
    (row,) = _resolve(doc, tmp_path, validate=False)
    assert row["measurements"]["request_throughput"] == [1.2]
    assert row["measurements"]["mean_ttft_ms"] == [380.0]
    assert row["measurements"]["avg_latency"] == [1.5]


def test_a_renamed_metric_is_rewritten_with_its_unit(tmp_path):
    """A `renamed_to` deprecation renames a name THIS registry published, so the statistic is known
    from its own history -- which is why it converts where aliasing a foreign `ttft_s` is refused."""
    doc = _single()
    doc["cases"][0]["measurements"] = {"time_to_first_token_s": [0.38]}
    (row,) = _resolve(doc, tmp_path, validate=False)
    assert row["measurements"] == {"mean_ttft_ms": [380.0]}


def test_two_spellings_of_one_metric_are_refused(tmp_path):
    doc = _single()
    doc["cases"][0]["measurements"] = {"request_throughput": [1.2], "req_per_sec": [1.2]}
    with pytest.raises(UsageError, match="both request_throughput"):
        _resolve(doc, tmp_path, validate=False)


def test_every_metric_gets_a_unit_run_prop(tmp_path):
    """Precondition 5. The registry's unit first, then `metric_unit`'s suffix rules, so the resolver
    labels what the native path labels instead of leaving the generic route silently unitful."""
    doc = _single()
    doc["cases"][0]["measurements"] = {"request_throughput": [1.2], "p99_ttft_ms": [9.0], "unknown_pct_x": [1.0]}
    (row,) = _resolve(doc, tmp_path, validate=False)
    assert row["run_props"]["unit.request_throughput"] == "req/s"
    assert row["run_props"]["unit.p99_ttft_ms"] == "ms"
    assert row["run_props"]["unit.unknown_pct_x"] == "%"


def test_a_unit_run_prop_cannot_change_an_id(tmp_path):
    """Stated as a test because it is the reason precondition 5 could land at all: run props are not
    hashed, so adding one to every row re-keys nothing."""
    bare, (row,) = _resolve(_single(), tmp_path), _resolve(_single(), tmp_path, "b.json")
    assert convert_vllm.identity(bare[0]) == convert_vllm.identity(row)
    assert [k for k in row["run_props"] if k.startswith("unit.")]


@pytest.mark.parametrize("samples", [[], ["x"], [float("inf")], [True]])
def test_a_measurement_that_is_not_a_finite_number_is_refused(tmp_path, samples):
    doc = _single()
    doc["cases"][0]["measurements"] = {"request_throughput": samples}
    with pytest.raises(UsageError):
        _resolve(doc, tmp_path, validate=False)


# --------------------------------------------------------------------------- fold


def _repeats(fold, count=3):
    doc = _single()
    doc["fold"] = fold
    doc["cases"] = [
        {"props": {"concurrency": 5}, "measurements": {"request_throughput": [1.2 + i / 10]}, "iterations": 200}
        for i in range(count)
    ]
    return doc


def test_fold_mean_averages_and_states_the_count_it_averaged(tmp_path):
    (row,) = _resolve(_repeats("mean"), tmp_path)
    assert row["measurements"]["request_throughput"] == [pytest.approx(1.3)]
    assert row["iterations"] == 600
    assert row["run_props"][convert_vllm.REPEAT_COUNT_PROP] == "3"


def test_fold_samples_keeps_the_spread(tmp_path):
    (row,) = _resolve(_repeats("samples"), tmp_path)
    assert row["measurements"]["request_throughput"] == [pytest.approx(x) for x in (1.2, 1.3, 1.4)]
    assert row["iterations"] == 600 and row["run_props"][convert_vllm.REPEAT_COUNT_PROP] == "3"


def test_samples_is_the_default_fold(tmp_path):
    doc = _repeats("samples")
    del doc["fold"]
    assert _resolve(doc, tmp_path) == _resolve(_repeats("samples"), tmp_path, "b.json")


def test_fold_separate_keeps_one_row_per_repeat_with_its_index(tmp_path):
    """Mirrors the native path: the index rides on the row as `run.repeat`, never in props or disc,
    because disc_keys is positional and a key there would re-key every benchmark already stored."""
    rows = _resolve(_repeats("separate"), tmp_path)
    assert [r["run_props"][rr.REPEAT_PROP] for r in rows] == ["1", "2", "3"]
    assert {convert_vllm.identity(r) for r in rows} == {convert_vllm.identity(rows[0])}
    assert all(convert_vllm.REPEAT_COUNT_PROP not in r["run_props"] for r in rows)


def test_a_single_case_is_folded_into_nothing(tmp_path):
    """One case is not a repeat, so no count and no index is stated about it."""
    for fold in rr.FOLDS:
        doc = _repeats(fold, count=1)
        (row,) = _resolve(doc, tmp_path, f"{fold}.json")
        assert convert_vllm.REPEAT_COUNT_PROP not in row["run_props"]
        assert rr.REPEAT_PROP not in row["run_props"]


def test_cases_that_differ_in_a_prop_are_not_folded_together(tmp_path):
    """A sweep is not a repeat. Folding keys on identity, never on position in the file."""
    doc = _repeats("mean")
    for i, case in enumerate(doc["cases"]):
        case["props"] = {"concurrency": 5 * (i + 1)}
    rows = _resolve(doc, tmp_path)
    assert len(rows) == 3
    assert all(convert_vllm.REPEAT_COUNT_PROP not in r["run_props"] for r in rows)


def test_an_unknown_fold_is_refused(tmp_path):
    with pytest.raises(UsageError, match="fold"):
        _resolve({**SINGLE, "fold": "median"}, tmp_path, validate=False)


# --------------------------------------------------------------------------- the trust chain


def test_every_row_is_stamped_external_and_off_baseline(tmp_path):
    """The resolver stamps what `convert_vllm.build_run_props` stamps, so a `BenchmarkResults`
    upload is trusted no more than a converted one."""
    (row,) = _resolve(SINGLE, tmp_path)
    assert row["run_props"][convert_vllm.VALIDITY_PROP] == "external"
    assert row["run_props"][convert_vllm.PURPOSE_PROP] == convert_vllm.DEFAULT_PURPOSE
    assert row["run_props"]["producer.tool"] == "vllm"
    assert row["run_props"]["producer.tool_version"] == "0.11.0"


def test_the_command_is_authored_and_dropped(tmp_path):
    """`producer.command` is not stamped: a command line carries paths and sometimes tokens, and the
    redaction rule for it is not specified. Asserted so the drop stays deliberate."""
    (row,) = _resolve(SINGLE, tmp_path)
    assert SINGLE["producer"]["command"]
    assert not [k for k in row["run_props"] if k.startswith("producer.") and "command" in k]


def test_the_deprecated_harness_spelling_still_records_the_tool(tmp_path):
    """The schema calls `producer.harness` a deprecated alias of `tool`, so the resolver must honour
    it: ignoring an alias the schema accepts loses a v1 file's provenance without saying anything."""
    doc = _single()
    doc["producer"] = {"harness": "sglang", "tool_version": "0.4.6"}
    (row,) = _resolve(doc, tmp_path)
    assert row["run_props"]["producer.tool"] == "sglang"
    assert "producer.harness" not in row["run_props"]


def test_tool_wins_over_the_deprecated_spelling(tmp_path):
    doc = _single()
    doc["producer"] = {"tool": "vllm", "harness": "sglang"}
    (row,) = _resolve(doc, tmp_path)
    assert row["run_props"]["producer.tool"] == "vllm"


def test_a_top_level_purpose_reaches_the_row(tmp_path):
    """The one part of the trust chain an uploader may set, and only `nightly|weekly|merge` build
    baselines -- so `upload` is the default and anything else is the uploader's own claim."""
    (row,) = _resolve({**SINGLE, "purpose": "nightly"}, tmp_path)
    assert row["run_props"][convert_vllm.PURPOSE_PROP] == "nightly"


def test_the_registry_version_is_always_stamped(tmp_path):
    """A row resolved without it cannot later be told apart from one resolved against an early
    registry, and retrofitting the stamp means guessing at rows already in the store."""
    doc = copy.deepcopy(SINGLE)
    del doc["registry_version"]
    (row,) = _resolve(doc, tmp_path)
    assert row["run_props"]["registry_version"] == rr.registries()[0].version


def test_a_run_prop_the_registry_calls_identity_is_flagged(tmp_path):
    """Authoring position decides; the registry's `role` is the cross-check that it was not an
    accident. Stating a hashed dimension as context silently drops it out of identity."""
    doc = _single()
    doc["defaults"]["run_props"] = {"tensor_parallel": 4}
    with pytest.raises(UsageError, match="identity, not run context"):
        _resolve(doc, tmp_path, strict=True)


# --------------------------------------------------------------------------- strictness


def test_strict_refuses_an_unregistered_prop_name(tmp_path):
    """An unregistered spelling is how one dimension becomes three incomparable series."""
    doc = _single()
    doc["defaults"]["props"] = {"attention_impl": "flash"}
    with pytest.raises(UsageError, match="not a registered dimension"):
        _resolve(doc, tmp_path, strict=True)
    (row,) = _resolve(doc, tmp_path, "warn.json")
    assert row["props"]["attention_impl"] == "flash"


def test_strict_still_accepts_an_unregistered_run_prop(tmp_path):
    """The deliberate asymmetry. Run props are never hashed, so an unregistered one cannot split a
    series; refusing them would make the llm-d import (`br_*`, `failed_requests`) unresolvable under
    strict, which is the one import the proposal exists to support.
    """
    doc = _single()
    doc["defaults"]["run_props"] = {"br_stage": 3, "failed_requests": 0}
    (row,) = _resolve(doc, tmp_path, strict=True)
    assert row["run_props"]["br_stage"] == 3 and row["run_props"]["failed_requests"] == 0


def test_strict_refuses_a_serve_file_that_states_no_accelerator(tmp_path):
    """Recommended, not required: accelerator has no registry default, so requiring it would add two
    props to the examples that exist to land on the id already in the store. `--strict` is the
    answer to the drift that leaves, and CI uploads should run it."""
    doc = _single()
    doc["defaults"]["system"] = {"model": {"name": "unsloth/gpt-oss-20b-BF16"}}
    with pytest.raises(UsageError, match="no accelerator"):
        _resolve(doc, tmp_path, strict=True)
    assert _resolve(doc, tmp_path, "warn.json")


def test_strict_never_refuses_an_unregistered_metric(tmp_path):
    """A run's --metric-percentiles decide which percentiles it has, so an unregistered metric name
    is normal -- and no metric name is a hash input."""
    doc = _single()
    doc["cases"][0]["measurements"] = {"p97_ttft_ms": [9.0]}
    (row,) = _resolve(doc, tmp_path, strict=True)
    assert row["measurements"] == {"p97_ttft_ms": [9.0]}


def test_strict_and_no_schema_contradict(tmp_path):
    with pytest.raises(UsageError, match="contradict"):
        _resolve(SINGLE, tmp_path, strict=True, validate=False)


# --------------------------------------------------------------------------- the envelope itself


@pytest.mark.parametrize(
    "doc,match",
    [
        ({"apiVersion": "bench/v1", "kind": rr.KIND, "defaults": {}, "cases": [{}]}, "not a bench/v1alpha1"),
        ({"apiVersion": rr.API_VERSION, "kind": "Benchmark", "defaults": {}, "cases": [{}]}, "not a bench/v1alpha1"),
        ({"apiVersion": rr.API_VERSION, "kind": rr.KIND, "cases": [{}]}, "needs a defaults object"),
        ({"apiVersion": rr.API_VERSION, "kind": rr.KIND, "defaults": {}, "cases": []}, "needs a defaults object"),
    ],
)
def test_a_file_that_is_not_an_envelope_is_refused(tmp_path, doc, match):
    with pytest.raises(UsageError, match=match):
        _resolve(doc, tmp_path, validate=False)


def test_the_schema_refuses_a_bad_envelope_before_any_rule_runs(tmp_path):
    """Validation first, so the message names the field rather than whatever rule tripped over it."""
    doc = _single()
    doc["defaults"]["props"] = {"run_mode": "serve"}  # both the sibling and the flat spelling
    with pytest.raises(UsageError, match="does not validate"):
        _resolve(doc, tmp_path)


def test_the_same_benchmark_resolved_twice_across_files_is_refused(tmp_path):
    """Written as they are, the store would merge them with their samples concatenated and say
    nothing -- which is `--repeats` without the arithmetic."""
    for name in ("a.json", "b.json"):
        (tmp_path / name).write_text(json.dumps(SINGLE))
    with pytest.raises(UsageError, match="more than once"):
        rr.resolve([tmp_path / "a.json", tmp_path / "b.json"])


# --------------------------------------------------------------------------- the CLI


def test_the_cli_writes_a_results_file(tmp_path, capsys):
    src, out = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text(json.dumps(SINGLE))
    assert rr.main([str(src), "--out", str(out)]) == 0
    assert _load(out)["benchmarks"] == rr.resolve([src])
    assert out.read_text().endswith("\n")


def test_the_cli_prints_the_rows_when_no_out_is_given(tmp_path, capsys):
    src = tmp_path / "in.json"
    src.write_text(json.dumps(SINGLE))
    assert rr.main([str(src)]) == 0
    assert json.loads(capsys.readouterr().out)["benchmarks"] == rr.resolve([src])


def test_the_cli_refuses_a_missing_file_with_a_usage_exit(tmp_path):
    assert rr.main([str(tmp_path / "nope.json")]) == 2


def test_the_verb_is_registered():
    from spyre_bench import cli

    assert cli.VERBS["resolve-results"][0] == "spyre_bench.resolve_results"
    assert "resolve-results" in cli.__doc__
