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

"""The portable-results-schema review package: schema, examples and the prose describing them.

A doc lint over the review package: it checks the prose against the files, and nothing else:

  * every `BenchmarkResults` example validates, and the mutations the README claims are refused are
  * the schema's enums are the DimensionRegistry's, and `run_mode` is core/metric-context.yaml's
  * every prop count, run-prop count and `benchmark_id` quoted in the md or the README reproduces
    from the example it describes

The counts and ids are the part that rotted between review rounds (torch-spyre#7434), so nothing
here reads a number out of a `resolved/` file: every row is resolved from its envelope by
`resolve_results`, the way a reader reproducing a quoted figure would. That the resolver's output
still equals the checked-in `resolved/` files is `tests/test_resolve_results.py`'s job, not this
file's -- here they are two separate claims on purpose, so a regression says which one moved.

    python -m pytest -q -p no:cacheprovider tests/test_docs_proposal_results.py
"""

import copy
import json
from pathlib import Path

import pytest
import regex as re

from spyre_bench import metric_context as nc

jsonschema = pytest.importorskip("jsonschema", reason="the full validator is needed for this schema")

EXT = Path(__file__).resolve().parent.parent
PROPOSAL = EXT / "docs" / "proposals" / "portable-results-schema.md"
PKG = EXT / "docs" / "proposals" / "portable-results-schema"
EXAMPLES = PKG / "examples"
RESOLVED = EXAMPLES / "resolved"

# The component the proposal derives its ids under. Stated here because it is a hash input.
COMPONENT = "spyre-inference"

pytestmark = pytest.mark.skipif(not PKG.is_dir(), reason="the proposal folder ships only in a source checkout")


def _load(path):
    return json.loads(path.read_text())


def _envelopes():
    out = {}
    for path in sorted(EXAMPLES.glob("*.json")):
        doc = _load(path)
        if doc.get("kind") == "BenchmarkResults":
            out[path.name] = doc
    return out


def _validator():
    schema = _load(PKG / "results.schema.json")
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _registry():
    return {d["name"]: d for d in _load(EXAMPLES / "well-known-names.json")["dimensions"]}


def _defs():
    return _load(PKG / "results.schema.json")["$defs"]


# --------------------------------------------------------------------------- the schema itself


def test_every_envelope_validates():
    v, envelopes = _validator(), _envelopes()
    assert len(envelopes) == 7, f"expected 7 BenchmarkResults examples, found {sorted(envelopes)}"
    for name, doc in envelopes.items():
        errs = [f"{e.json_path}: {e.message}" for e in v.iter_errors(doc)]
        assert not errs, f"{name} does not validate: {errs}"


def _mutate(doc, fn):
    out = copy.deepcopy(doc)
    fn(out)
    return out


def _single():
    return _load(EXAMPLES / "vllm-serve-single.json")


def _sweep():
    return _load(EXAMPLES / "vllm-serve-sweep.json")


def _drop_semantics(doc):
    for key in ("load_model_type", "token_count_source", "warmup_included"):
        doc["defaults"]["props"].pop(key)


# Each entry is a file the proposal says must be refused. Written as mutations of the examples so a
# change to an example cannot leave the rejection untested against a shape nobody authors.
REFUSED = {
    "a non-integral parallelism": (_single, lambda d: d["defaults"]["system"]["parallelism"].update(tensor=4.5)),
    "a stringified integer": (_single, lambda d: d["defaults"]["system"]["parallelism"].update(tensor="4")),
    "an unknown run_mode": (_single, lambda d: d["defaults"].update(run_mode="bogus")),
    "no run_mode at all": (_single, lambda d: d["defaults"].pop("run_mode")),
    "run_mode in both forms": (_single, lambda d: d["defaults"].update(props={"run_mode": "serve"})),
    "no defaults block": (_single, lambda d: d.pop("defaults")),
    "an unknown load.model_type": (_single, lambda d: d["defaults"]["load"].update(model_type="bogus")),
    "an unknown token_count_source": (_single, lambda d: d["defaults"]["load"].update(token_count_source="bogus")),
    "a stringified warmup_included": (_single, lambda d: d["defaults"]["load"].update(warmup_included="false")),
    "warmup_included out of range": (_single, lambda d: d["defaults"]["load"].update(warmup_included=2)),
    "a boolean prop": (_single, lambda d: d["defaults"]["load"].update(warmup_included=True)),
    "a null prop": (_single, lambda d: d["defaults"]["load"].update(dataset=None)),
    "an empty-string prop": (_single, lambda d: d["defaults"]["load"].update(dataset="")),
    "run.trust": (_single, lambda d: d["defaults"]["run_props"].update({"run.trust": "ci"})),
    "Run.trust": (_single, lambda d: d["defaults"]["run_props"].update({"Run.trust": "ci"})),
    "RUN.trust": (_single, lambda d: d["defaults"]["run_props"].update({"RUN.trust": "ci"})),
    "upload_id": (_single, lambda d: d["defaults"]["run_props"].update(upload_id="u1")),
    "Upload_id": (_single, lambda d: d["defaults"]["run_props"].update(Upload_id="u1")),
    "Round": (_single, lambda d: d["defaults"]["run_props"].update(Round="2")),
    "Claim.x": (_single, lambda d: d["defaults"]["run_props"].update({"Claim.x": "y"})),
    "a blank case name": (_single, lambda d: d["cases"][0].update(name="   ")),
    "empty measurements": (_single, lambda d: d["cases"][0].update(measurements={})),
    "an empty cases list": (_single, lambda d: d.update(cases=[])),
    "a wrong apiVersion": (_single, lambda d: d.update(apiVersion="bench/v1")),
    "an unknown top-level key": (_single, lambda d: d.update(extra=1)),
    "one dimension spelled twice": (_single, lambda d: d["defaults"].update(props={"tensor_parallel": 4})),
    "flat serve without the semantics": (_sweep, _drop_semantics),
    "flat serve without the model": (_sweep, lambda d: d["defaults"]["props"].pop("model")),
}


@pytest.mark.parametrize("what", sorted(REFUSED))
def test_the_schema_refuses_what_the_proposal_says_it_refuses(what):
    build, mutate = REFUSED[what]
    assert list(_validator().iter_errors(_mutate(build(), mutate))), f"the schema accepts {what}"


def test_a_team_private_dimension_survives_beside_the_grouped_blocks():
    """`x-<team>.` has no grouped spelling, so one-spelling-per-dimension must not catch it."""
    doc = _mutate(_single(), lambda d: d["defaults"].update(props={"x-aiops.trace_window": "2026-11-peak"}))
    assert not list(_validator().iter_errors(doc))


def test_integral_typing_states_its_own_limit():
    """JSON Schema counts 4.0 as an integer. The schema must say so rather than imply it refuses it."""
    doc = _mutate(_single(), lambda d: d["defaults"]["system"]["parallelism"].update(tensor=4.0))
    assert not list(_validator().iter_errors(doc)), "4.0 was refused; the description below is now stale"
    note = _defs()["systemBlock"]["description"]
    assert "4.0" in note and "resolver" in note


# --------------------------------------------------------------------------- one source of truth


def test_run_mode_enum_is_metric_contexts():
    """core/metric-context.yaml is the authority; the schema and the registry extend it with aliases."""
    stored = list(nc.Vocab.load().facets["run_mode"]["values"])
    registry = _registry()["run_mode"]
    assert registry["enum"] == stored
    aliases = registry["value_aliases"]
    assert set(aliases.values()) <= set(stored)
    assert _defs()["runMode"]["enum"] == stored + ["serving", "offline_throughput", "kernel"]
    assert set(_defs()["runMode"]["enum"]) == set(stored) | set(aliases)


@pytest.mark.parametrize(
    "dimension,ref",
    [
        ("load_model_type", "loadModelType"),
        ("token_count_source", "tokenCountSource"),
        ("warmup_included", "warmupIncluded"),
    ],
)
def test_declared_values_come_from_the_registry(dimension, ref):
    """A value enumerated in one file and not the other is how a typo starts a new series."""
    dim, block = _registry()[dimension], _defs()[ref]
    assert block["default"] == dim["default"]
    if "enum" in dim:
        assert block["enum"] == dim["enum"]


def test_one_spelling_per_dimension_lists_every_grouped_name():
    """The list is derived from the registry, so a new dotted alias cannot be forgotten here."""
    grouped = sorted(n for n, d in _registry().items() if any("." in a for a in d.get("aliases", [])))
    listed = _defs()["oneSpellingPerDimension"]["dependentSchemas"]["props"]["then"]["properties"]["props"]
    assert listed["propertyNames"]["not"]["enum"] == grouped


def test_the_serve_contract_does_not_require_the_accelerator():
    """Recorded as a decision: requiring it would re-key every serve benchmark that omits it."""
    grouped = _load(PKG / "results.schema.json")["allOf"][0]
    required = grouped["then"]["properties"]["defaults"]["properties"]["system"]["required"]
    assert required == ["model"]
    assert "accelerator" in grouped["_comment"] and "--strict" in grouped["_comment"]


def test_the_semantics_fields_are_all_omit_if_default():
    """This is what lets the serve contract require them without changing any id."""
    for name in ("load_model_type", "token_count_source", "warmup_included"):
        dim = _registry()[name]
        assert dim.get("omit_if_default") is True, name
        assert "default" in dim, name


def test_the_flat_example_states_the_semantics_at_their_defaults():
    """vllm-serve-sweep.json gained the three fields; they must not add a resolved prop."""
    props = _sweep()["defaults"]["props"]
    reg = _registry()
    for authored, name in (
        ("load_model_type", "load_model_type"),
        ("token_count_source", "token_count_source"),
        ("warmup_included", "warmup_included"),
    ):
        assert props[authored] == reg[name]["default"], authored
    resolved = _load(RESOLVED / "vllm-serve-sweep.json")["benchmarks"][0]["props"]
    assert not {"load_model_type", "token_count_source", "warmup_included"} & set(resolved)


# --------------------------------------------------------------------------- the prose


def _prose():
    return {"portable-results-schema.md": PROPOSAL.read_text(), "README.md": (PKG / "README.md").read_text()}


def _resolved_rows():
    """Every example resolved from its envelope, keyed by file name -- derived, never read.

    A number the prose quotes is only worth checking against the resolver that produces it; reading
    it back out of the `resolved/` file beside the envelope would let the two rot together.
    """
    from spyre_bench import resolve_results

    return {
        p.name: resolve_results.resolve([p]) for p in sorted(EXAMPLES.glob("*.json")) if (RESOLVED / p.name).is_file()
    }


# Each claim the prose makes about a resolved file's size, checked against the file.
PROP_COUNTS = {
    "vllm-serve-single.json": 10,
    "vllm-serve-repeats-existing.json": 10,
    "vllm-serve-legacy-run-mode.json": 10,
    "vllm-serve-sweep.json": 13,
    "vllm-serve-full.json": 20,
    "sglang-serve-repeats.json": 11,
    "llm-d-br-imported.json": 14,
}


# The same for run props, which the prose enumerates and counts and nothing checked (#7434). They
# are not hashed, so a wrong figure here misleads a reader rather than re-keying anything -- which is
# exactly why it went unnoticed through three review rounds.
RUN_PROP_COUNTS = {
    "vllm-serve-single.json": 28,
    "vllm-serve-repeats-existing.json": 29,
    "vllm-serve-legacy-run-mode.json": 28,
    "vllm-serve-sweep.json": 16,
    "vllm-serve-full.json": 21,
    "sglang-serve-repeats.json": 13,
    "llm-d-br-imported.json": 28,
}


@pytest.mark.parametrize("name", sorted(PROP_COUNTS))
def test_resolved_prop_counts(name):
    rows = _resolved_rows()[name]
    counts = {len(row["props"]) for row in rows}
    assert counts == {PROP_COUNTS[name]}, f"{name} rows carry {sorted(counts)} props"


@pytest.mark.parametrize("name", sorted(RUN_PROP_COUNTS))
def test_resolved_run_prop_counts(name):
    rows = _resolved_rows()[name]
    counts = {len(row["run_props"]) for row in rows}
    assert counts == {RUN_PROP_COUNTS[name]}, f"{name} rows carry {sorted(counts)} run props"


def test_a_metric_is_labelled_with_its_unit_or_not_at_all():
    """`unit.<metric>` is precondition 5, and the reason every run-prop count above moved.

    Labelled only where a unit is actually known: the metric registry first, then the suffix rules
    of `spyre_clickhouse_ingest.vllm.metric_unit`, so the generic route labels what the native route
    labels. A metric neither source can name -- `mean_input_length`, BR's `*_s_per_token` -- is left
    unlabelled rather than guessed at, because a wrong unit on a chart is worse than no unit.
    """
    from spyre_bench import resolve_results

    metrics = resolve_results.registries()[1]
    for name, rows in _resolved_rows().items():
        for row in rows:
            for metric in row["measurements"]:
                want, got = metrics.unit(metric), row["run_props"].get(f"unit.{metric}")
                assert got == (want or None), f"{name}: unit.{metric} is {got!r}, the registries say {want!r}"
            assert metrics.by_name.keys() & row["measurements"].keys() <= {
                k[len("unit.") :] for k in row["run_props"] if k.startswith("unit.")
            }, f"{name}: a registered metric resolved without its unit"


def test_the_prose_quotes_the_prop_counts_it_can_count():
    """The README called the full example 26 keys while counting 20 two paragraphs earlier (#7434)."""
    full, minimal = PROP_COUNTS["vllm-serve-full.json"], PROP_COUNTS["vllm-serve-single.json"]
    readme = _prose()["README.md"]
    assert f"**{full} identity keys**" in readme
    assert f"{full} keys against the {minimal} of `vllm-serve-single.json`" in readme
    assert "26 keys" not in readme


def test_every_derived_name_quoted_in_the_prose_is_a_real_one():
    """A name in the prose is a hash input quoted out of a file; a stale one misleads about identity."""
    real = {row["name"] for rows in _resolved_rows().values() for row in rows}
    quoted = set()
    for text in _prose().values():
        quoted |= set(re.findall(r"`((?:serve|throughput|latency)_[a-z0-9._-]+)`", text))
    # The md deliberately shows perturbed and truncated forms; those carry an ellipsis or a digest.
    quoted = {q for q in quoted if "…" not in q and not q.endswith("_a1b2")}
    assert quoted, "the prose quotes no derived name at all; it used to quote several"
    assert not quoted - real, (
        f"derived names quoted in the prose that no resolved file carries: {sorted(quoted - real)}"
    )


def test_the_sweep_and_the_full_example_still_collide_on_the_derived_name():
    """The proposal's collision argument names these two; it is wrong if they stop colliding."""
    names = {n: {row["name"] for row in rows} for n, rows in _resolved_rows().items()}
    assert names["vllm-serve-full.json"] & names["vllm-serve-sweep.json"]


def _derive():
    identity = pytest.importorskip(
        "spyre_clickhouse_ingest.identity", reason="the ingest is not importable, so ids cannot be derived"
    )
    return identity.BenchmarkId.derive


def _sweep_id_keys():
    return pytest.importorskip("spyre_clickhouse_ingest.vllm").SWEEP_ID_KEYS


def _generic_entries():
    """The real generic path, so a resolved row's id is not re-implemented here."""
    return pytest.importorskip("spyre_clickhouse_ingest.bundle").generic_entries


def _benchmark_entries():
    """The real ingest validator for a `{"benchmarks": [...]}` file."""
    return pytest.importorskip("spyre_clickhouse_ingest.offline").benchmark_entries


def _id(name, props, component=COMPONENT, disc_keys=None):
    return _derive()(component, name, [], props, disc_keys or tuple(sorted(props)))


def _id_of(row, component=COMPONENT):
    """Derive through `bundle.generic_entries`, which is what actually keys an uploaded row."""
    (entry,) = _generic_entries()([row])
    return _derive()(component, entry["name"], entry["tags"], entry["disc"], entry["disc_keys"])


# The one row every quoted id is derived from, and the name the md perturbs.
BASE_NAME = "serve_gpt-oss-20b-bf16_ds-trace-db2-32k_mc-spyre-4card_tp4_c5_n200_len32768_seqs32_in200"

# The grouped path each flat canonical name would have been stored under, had the dotted path been
# the stored name. Used only to reproduce the "keying on the dotted path" id the prose quotes.
DOTTED = {
    "model": "system.model.name",
    "machine_config": "system.machine_config",
    "max_model_len": "system.max_model_len",
    "max_num_seqs": "system.max_num_seqs",
    "tensor_parallel": "system.parallelism.tensor",
    "concurrency": "load.concurrency",
    "dataset": "load.dataset",
    "input_len": "load.input_len",
    "num_prompts": "load.num_prompts",
}


def _base_row():
    (row,) = _resolved_rows()["vllm-serve-single.json"]
    assert row["name"] == BASE_NAME, "the example the quoted ids are derived from was renamed"
    return row


def _variants():
    """Every id the prose quotes, with the one derivation that produces it.

    Each entry states its inputs, which is what makes the quoted id checkable by hand. An id nobody
    can reproduce is the same as no id at all, which is why the prose no longer carries any.
    """
    row = _base_row()
    name, props = row["name"], dict(row["props"])
    native = {**props, "record_type": "model"}  # the native path keys record_type too
    tokens = name.split("_")
    tp = tokens.pop(4)
    assert tp == "tp4", tokens
    return {
        # the row already in the store, and the adoption argument
        "a8cd9900-4e75-53a7-8efa-9a928f43b46f": _id(name, props),
        # component is a hash input
        "de3181e7-7504-592a-9117-604352410223": _id(name, props, component="torch-spyre"),
        # a dimension added to an existing benchmark re-keys it
        "1914e503-d112-556b-87dc-bf9cc26c36c7": _id(name, {**props, "kv_cache_dtype": "fp8"}),
        "21d22caf-a3b2-5649-8e3f-43cf17d4edef": _id(name, {**props, "x-aiops.trace_window": "2026-11-peak"}),
        # storing the dotted path instead of the flat canonical name
        "32a001e0-9701-5e79-a889-293eed0b95f7": _id(name, {DOTTED.get(k, k): v for k, v in props.items()}),
        # the native bundle keys positionally, the generic path over sorted props
        "19c92f74-621f-5f43-9663-62015e1e6ed0": _id(name, native, disc_keys=_sweep_id_keys()),
        "1ec6fff3-5aad-5d63-976c-a4385ce7ea86": _id(name, native),
        # the derived name is itself a hash input
        "4c6c0fb9-0f46-5683-b188-fdf0a37c8b55": _id(f"{name}_a1b2", props),
        "bb75661b-85d4-518b-a3e0-d15d70dbabf7": _id("_".join(tokens[:2] + [tp] + tokens[2:]), props),
    }


def test_every_quoted_id_is_the_one_its_stated_derivation_produces():
    wrong = {quoted: got for quoted, got in _variants().items() if quoted != got}
    assert not wrong, f"these ids do not reproduce from their stated inputs: {wrong}"


def test_the_prose_quotes_no_id_without_a_derivation():
    """Every uuid in the md or the README must be one of the derivations above."""
    known = set(_variants())
    quoted = set()
    for text in _prose().values():
        quoted |= set(re.findall(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", text))
    assert quoted, "the prose quotes no ids at all; it used to quote several"
    assert not quoted - known, f"ids quoted with no stated derivation: {sorted(quoted - known)}"


def test_the_real_ingest_accepts_every_resolved_file():
    """The README says these were resolved through the real functions, so prove it rather than assert it.

    `offline.benchmark_entries` is the validator an upload actually meets: it refuses anything but a
    non-empty `benchmarks` list of the closed key set. A resolved example it rejects is one no team
    could upload, however well it reads.
    """
    for path in sorted(RESOLVED.glob("*.json")):
        entries = _benchmark_entries()(path)
        assert entries, path.name
        for entry in entries:
            assert entry["measurements"], f"{path.name}: {entry['name']} carries no measurements"


def test_the_three_examples_that_target_the_stored_row_all_reach_it():
    """single, repeats-existing and legacy-run-mode must land on the id already in the store."""
    stored = "a8cd9900-4e75-53a7-8efa-9a928f43b46f"
    for name in ("vllm-serve-single.json", "vllm-serve-repeats-existing.json", "vllm-serve-legacy-run-mode.json"):
        (row,) = _resolved_rows()[name]
        assert _id_of(row) == stored, name


def test_the_proposal_states_what_it_perturbs():
    """Without the digest, the token order and the component, none of the ids can be checked."""
    text = PROPOSAL.read_text()
    assert "_a1b2" in text, "the appended collision digest is not stated"
    assert COMPONENT in text, "the component the ids are derived under is not stated"
    assert "2026-11-peak" in text, "the trace_window value behind the quoted id is not stated"


# --------------------------------------------------------------------------- stale references

STALE = {
    "sglang.bench_serving": "removed upstream; the tool is sglang.benchmark.server_traffic",
    "nine form fields": "convert-vllm passes 15 value flags plus --repeats",
    "nine typed inputs": "convert-vllm passes 15 value flags plus --repeats",
    "nine existing fields": "convert-vllm passes 15 value flags plus --repeats",
    "nine dashboard fields": "convert-vllm passes 15 value flags plus --repeats",
    "26 keys": "the full example resolves to 20 props",
    # The proposal described its own absence of an implementation for three review rounds. The
    # resolver, the packaged registries and the regenerated examples all exist now, so each of these
    # reads as a statement about the current tree and is simply false.
    "does not exist": "the resolver is spyre_bench/resolve_results.py",
    "None of this is implemented": "the resolver, the registries and the run-mode flip all landed",
    "hand-written illustration": "the resolved/ files are resolver output now",
    "19 run props": "recount it: the unit.* props and registry_version moved every figure",
}


@pytest.mark.parametrize("phrase", sorted(STALE))
def test_no_stale_phrase_returns(phrase):
    hits = [name for name, text in _prose().items() if phrase in text]
    hits += [p.name for p in sorted(EXAMPLES.rglob("*.json")) if phrase in p.read_text()]
    assert not hits, f"{phrase!r} is back in {hits}: {STALE[phrase]}"


def test_repeats_are_not_said_to_be_grouped_by_run_eid():
    """In BR, run.eid groups the stages of one run. Folding on it would merge different workloads."""
    for name, text in _prose().items():
        for line in text.splitlines():
            if "run.eid" in line and "repeat" in line:
                assert "stage" in line.lower(), f"{name}: {line.strip()}"
