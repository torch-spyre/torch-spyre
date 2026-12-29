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

"""spyre-bench convert-vllm: schema detection, the metrics kept, the name and props built, the CLI.
python -m pytest -q -p no:cacheprovider tests/test_convert_vllm.py   (the real-ingest tests skip without it)
"""

import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from spyre_bench import cli, convert_vllm

# What `vllm bench serve --output-json` writes, cut to the fields that matter here. The raw
# per-request arrays are present on purpose: nothing may carry them into a measurement.
SERVE = {
    "date": "20261212-084257", "endpoint_type": "vllm", "backend": "vllm",
    "model_id": "unsloth/gpt-oss-20b-BF16", "num_prompts": 200, "max_concurrency": 5,
    "duration": 1307.94, "completed": 200, "failed": 0,
    "request_throughput": 0.1529, "output_throughput": 35.08, "total_token_throughput": 742.09,
    "mean_ttft_ms": 1084.4, "median_ttft_ms": 354.2, "std_ttft_ms": 1696.2,
    "p99_ttft_ms": 10135.6, "p100_ttft_ms": 11383.8,
    "mean_itl_ms": 120.4, "median_itl_ms": 115.8, "std_itl_ms": 34.9, "p99_itl_ms": 260.2,
    "input_lens": [2293, 4438], "output_lens": [729, 392], "ttfts": [5.8, 1.9],
    "itls": [[0.11, 0.12]], "generated_texts": ["a", "b"], "errors": ["", ""],
}  # fmt: skip
LATENCY = {"model_id": "org/qwen", "avg_latency": 2.5, "latencies": [2.4, 2.5, 2.6],
           "percentiles": {"50": 2.5, "99": 2.6}}  # fmt: skip
THROUGHPUT = {"model_id": "org/qwen", "elapsed_time": 12.0, "num_requests": 64,
              "requests_per_second": 5.3, "tokens_per_second": 1200.0}  # fmt: skip
# The trust chain every converted row carries: a run we did not orchestrate builds no baseline and
# supports no regression. Spelled out here rather than read off the module, so a change to the
# defaults has to be made twice on purpose. run.trust is absent by design -- the channel assigns it.
CONTEXT = {"run.validity": "external", "run.purpose": "upload"}


def args(**over):
    """The parsed flags, defaulted as the parser defaults them."""
    base = {"model": None, "run_mode": None, "backend": "spyre", "arch": None, "name": None,
            "tensor_parallel": None, "max_model_len": None, "max_num_seqs": None,
            "input_len": None, "output_len": None, "dataset": None, "machine": None,
            "machine_config": None, "machine_notes": None, "repeats": False,
            "repeat_metrics": None, "purpose": None}  # fmt: skip
    return SimpleNamespace(**{**base, **over})


def row(record=SERVE, where="f.json", **over):
    return convert_vllm.convert_record(record, where, args(**over))


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["convert-vllm", *argv])
    return code, out.getvalue(), err.getvalue()


def write(tmp_path, record, name="bench.json"):
    path = tmp_path / name
    path.write_text(json.dumps(record))
    return path


# -- what the record is ------------------------------------------------------------------------


@pytest.mark.parametrize("record,schema", [(LATENCY, "latency"), (THROUGHPUT, "throughput"),
                                           (SERVE, "serve"), ({"model_id": "m"}, "")])  # fmt: skip
def test_the_schema_is_read_off_the_signature_keys(record, schema):
    assert convert_vllm.detect_schema(record) == schema


def test_run_mode_only_names_a_shape_we_cannot_recognise():
    """A fallback, never an override: a serve record stays serve under --run-mode latency, so the
    flag can relabel a row but can never make it read serve's fields as latency's."""
    assert convert_vllm.resolve_schema({"model_id": "m"}, "serving") == "serve"
    assert convert_vllm.resolve_schema(SERVE, "latency") == "serve"
    assert convert_vllm.resolve_schema({"model_id": "m"}, None) == ""


# -- what it measures --------------------------------------------------------------------------


def test_every_percentile_the_run_configured_is_kept():
    """vLLM names these from --metric-percentiles, so the set varies per run; matching the shape
    keeps whatever it measured instead of a list that silently drops the rest."""
    record = {**SERVE, "p50_e2el_ms": 7692.8, "p95_tpot_ms": 191.1, "std_e2el_ms": 66494.9}
    got = convert_vllm.extract_metrics(record, "serve")
    assert {"p50_e2el_ms", "p95_tpot_ms", "std_e2el_ms", "p100_ttft_ms", "std_ttft_ms"} <= set(got)
    assert got["mean_ttft_ms"] == 1084.4


def test_the_raw_per_request_arrays_are_never_a_measurement():
    got = convert_vllm.extract_metrics(SERVE, "serve")
    assert not {"input_lens", "output_lens", "ttfts", "itls", "generated_texts", "errors"} & set(got)
    assert all(isinstance(v, float) for v in got.values())


def test_latency_percentiles_are_flattened_and_throughput_keeps_its_scalars():
    assert convert_vllm.extract_metrics(LATENCY, "latency") == {
        "avg_latency": 2.5, "p50_latency": 2.5, "p99_latency": 2.6,
    }  # fmt: skip
    assert convert_vllm.extract_metrics(THROUGHPUT, "throughput") == {
        "elapsed_time": 12.0, "requests_per_second": 5.3, "tokens_per_second": 1200.0,
    }  # fmt: skip


def test_a_bool_is_not_a_measurement():
    assert "request_throughput" not in convert_vllm.extract_metrics(
        {"request_throughput": True, "mean_ttft_ms": 1.0}, "serve"
    )


@pytest.mark.parametrize("record,schema,n", [(LATENCY, "latency", 3), (THROUGHPUT, "throughput", 1),
                                             (SERVE, "serve", 200), ({}, "serve", 0)])  # fmt: skip
def test_iterations_is_the_n_behind_the_aggregates(record, schema, n):
    assert convert_vllm.sample_count(record, schema) == n


def test_the_ingest_drops_the_fields_this_keeps():
    """The gap this closes: the ingest's kind:"vllm" path carries 15 serve metrics and omits every
    std_* and p100_*, so a run measuring them loses them. Pins both sides so a change to either is
    visible here."""
    vllm = pytest.importorskip("spyre_clickhouse_ingest.vllm")
    theirs = {k for k, _ in vllm.extract_vllm_metrics(SERVE)}
    ours = set(convert_vllm.extract_metrics(SERVE, "serve"))
    dropped = {"std_ttft_ms", "p100_ttft_ms", "std_itl_ms"}
    assert not dropped & theirs, "the ingest started keeping these; drop them from this test"
    assert dropped <= ours


# -- what it is called, and what keys it ---------------------------------------------------------


def test_the_model_comes_from_the_flag_then_the_record():
    assert convert_vllm.resolve_model(SERVE, "override") == "override"
    assert convert_vllm.resolve_model(SERVE, None) == "unsloth/gpt-oss-20b-BF16"
    with pytest.raises(convert_vllm.UsageError, match="--model"):
        convert_vllm.resolve_model({"request_throughput": 1.0}, None)


@pytest.mark.parametrize("model,slug", [("ibm-granite/granite-3.3-8b-instruct", "granite-3.3-8b-instruct"),
                                        ("granite-3.3-8b", "granite-3.3-8b"),
                                        ("unsloth/gpt-oss-20b-BF16", "gpt-oss-20b-bf16"),
                                        ("qwen05b", "qwen05b")])  # fmt: skip
def test_the_model_token_is_the_name_after_the_org(model, slug):
    assert convert_vllm.slugify_model(model) == slug


def test_a_sweep_name_matches_the_catalogs_own():
    """examples/real-vllm-bench/decoder/serving-qwen05b-tp1-c16.yaml names the same sweep point with
    the legacy `serving` token; the converted row carries the same tokens after the run-mode one,
    which is now `serve` -- the only spelling the DimensionRegistry's enum names."""
    got = row(model="qwen05b", tensor_parallel=1, max_model_len=4096, max_num_seqs=4,
              record={**SERVE, "max_concurrency": 16, "num_prompts": 100})  # fmt: skip
    assert got["name"] == "serve_qwen05b_tp1_c16_n100_len4096_seqs4"


@pytest.mark.parametrize("record,mode,name", [
    (LATENCY, "latency", "latency_qwen05b_tp1_in64_out64"),
    (THROUGHPUT, "throughput", "throughput_qwen05b_tp1_in64_out64"),
])  # fmt: skip
def test_latency_and_throughput_names_match_the_catalogs_own(record, mode, name):
    got = row(record=record, model="qwen05b", tensor_parallel=1, input_len=64, output_len=64)
    assert got["name"] == name and got["props"]["run_mode"] == mode


def test_a_launch_parameter_nobody_gave_is_left_out_rather_than_guessed():
    """vLLM's client-side JSON never reports tp or the server's limits. Defaulting one would key a
    four-card run as a one-card run, which is worse than not recording it."""
    got = row()
    assert "tensor_parallel" not in got["props"] and "tp" not in got["name"]
    assert not {"max_model_len", "max_num_seqs", "input_len", "output_len"} & set(got["props"])


def test_every_dimension_is_a_prop_even_when_the_name_is_overridden():
    """`bundle.generic_entries` keys a benchmark over sorted(props), so a dimension living only in
    the name stops separating two runs the moment --name is reused across a sweep."""
    got = row(name="whatever", tensor_parallel=4)
    assert got["name"] == "whatever"
    assert got["props"] == {"model": "unsloth/gpt-oss-20b-BF16", "run_mode": "serve",
                            "concurrency": 5, "num_prompts": 200, "tensor_parallel": 4}  # fmt: skip


def test_throughput_records_its_own_count_field():
    assert row(record=THROUGHPUT)["props"]["num_requests"] == 64


def test_the_arch_is_recorded_only_when_given():
    assert row()["run_props"] == CONTEXT
    assert row(arch="s390x")["run_props"] == {"arch": "s390x", **CONTEXT}


def test_the_dataset_and_hardware_config_key_the_benchmark_and_the_name():
    """One model on two datasets (or two card counts) is two series, so both are identity props and
    both name-token: the ingest hashes sorted(props) into benchmark_id."""
    got = row(dataset="trace-cics", machine_config="spyre-4card")
    assert got["name"] == "serve_gpt-oss-20b-bf16_ds-trace-cics_mc-spyre-4card_c5_n200"
    assert got["props"]["dataset"] == "trace-cics"
    assert got["props"]["machine_config"] == "spyre-4card"


def test_the_machine_and_notes_are_run_context_not_identity():
    got = row(machine="spyre-node7", machine_notes="warm cache")
    assert got["run_props"] == {"machine": "spyre-node7", "machine_notes": "warm cache", **CONTEXT}
    assert not {"machine", "machine_notes"} & set(got["props"])
    assert "node7" not in got["name"]


def test_a_converted_run_is_external_and_builds_no_baseline():
    """The whole point of the converter: these results were not orchestrated, so they must not become
    the baseline later runs are judged against, and must not support a regression on their own."""
    got = row()["run_props"]
    assert got["run.validity"] == "external"
    assert got["run.purpose"] == convert_vllm.DEFAULT_PURPOSE == "upload"
    # benchmark_baseline_purposes (schema 62) is ('nightly', 'weekly', 'merge'); the default is in none.
    assert got["run.purpose"] not in ("nightly", "weekly", "merge")


def test_run_trust_is_never_written_because_the_channel_assigns_it():
    """spyre_clickhouse_ingest.offline refuses a results file carrying run.trust (RESERVED_RUN_KEYS),
    so writing one here would make every converted upload unloadable."""
    assert "run.trust" not in row()["run_props"]
    assert "run.trust" not in convert_vllm.EXTERNAL_RUN_PROPS


def test_purpose_can_be_declared_and_then_builds_baselines():
    """An uploader who really did orchestrate the run says so explicitly; validity stays external."""
    got = row(purpose="nightly")["run_props"]
    assert got["run.purpose"] == "nightly"
    assert got["run.validity"] == "external"


def test_a_blank_purpose_falls_back_to_the_off_baseline_default():
    for given in ("", "   ", None):
        assert row(purpose=given)["run_props"]["run.purpose"] == convert_vllm.DEFAULT_PURPOSE


def test_the_purpose_flag_reaches_the_written_file(tmp_path):
    src = write(tmp_path, SERVE)
    out = tmp_path / "results.json"
    code, _, err = run_cli(str(src), "--purpose", "weekly", "--out", str(out))
    assert code == 0, err
    (got,) = json.loads(out.read_text())["benchmarks"]
    assert got["run_props"]["run.purpose"] == "weekly"
    assert got["run_props"]["run.validity"] == "external"


def test_a_blank_metadata_flag_is_not_recorded_at_all():
    assert row(dataset="  ", machine="", machine_config="\t", machine_notes=" ") == row()


def test_a_free_text_dataset_is_kept_verbatim_and_slugged_in_the_name():
    got = row(dataset="aiops_200 prompts")
    assert got["props"]["dataset"] == "aiops_200 prompts"
    assert got["name"] == "serve_gpt-oss-20b-bf16_ds-aiops-200-prompts_c5_n200"


def test_a_name_override_keeps_the_metadata_props():
    got = row(name="whatever", dataset="trace-ims")
    assert got["name"] == "whatever"
    assert got["props"]["dataset"] == "trace-ims"


@pytest.mark.parametrize("record,problem", [
    ({"model_id": "m"}, "not a vllm bench result"),
    ({"request_throughput": "nope"}, "no metric in it"),
    ({"request_throughput": 1.0}, "--model"),
])  # fmt: skip
def test_a_record_it_cannot_convert_says_which_file(record, problem):
    with pytest.raises(convert_vllm.UsageError, match=problem) as e:
        row(record=record, where="partner.json")
    assert "partner.json" in str(e.value)


# -- the shape the ingest reads -------------------------------------------------------------------


def test_the_row_is_the_shape_the_bundle_carries():
    got = row(arch="s390x")
    assert set(got) == {"name", "measurements", "backend", "iterations", "props", "run_props", "tags"}
    assert got["backend"] == "spyre" and got["iterations"] == 200 and got["tags"] == []
    assert all(isinstance(v, list) and len(v) == 1 for v in got["measurements"].values())


def test_the_ingest_validator_accepts_what_this_writes(tmp_path):
    offline = pytest.importorskip("spyre_clickhouse_ingest.offline")
    out = tmp_path / "results.json"
    code, _, _ = run_cli(str(write(tmp_path, SERVE)), "--arch", "s390x", "--out", str(out))
    assert code == 0
    (entry,) = offline.benchmark_entries(out)
    assert entry["name"] == "serve_gpt-oss-20b-bf16_c5_n200"


def test_the_ingest_validator_accepts_the_dataset_and_machine_metadata(tmp_path):
    offline = pytest.importorskip("spyre_clickhouse_ingest.offline")
    out = tmp_path / "results.json"
    code, _, _ = run_cli(str(write(tmp_path, SERVE)), "--arch", "s390x", "--dataset", "trace-cics",
                         "--machine-config", "spyre-4card", "--machine", "spyre-node7",
                         "--machine-notes", "warm cache", "--out", str(out))  # fmt: skip
    assert code == 0
    (entry,) = offline.benchmark_entries(out)
    assert entry["props"]["dataset"] == "trace-cics"
    assert entry["props"]["machine_config"] == "spyre-4card"
    assert entry["run_props"] == {"arch": "s390x", "machine": "spyre-node7", "machine_notes": "warm cache", **CONTEXT}


def test_two_datasets_are_two_benchmarks():
    """The use case: the same model measured on two datasets must not merge into one trend line.
    dataset is in disc_keys, so the ingest derives a different benchmark_id for each."""
    bundle = pytest.importorskip("spyre_clickhouse_ingest.bundle")
    identity = pytest.importorskip("spyre_clickhouse_ingest.identity")
    a, b = row(dataset="trace-cics"), row(dataset="trace-db2")
    ea, eb = bundle.generic_entries([a, b])
    assert "dataset" in ea["disc_keys"]
    ids = {identity.BenchmarkId.derive("spyre-inference", e["name"], e["tags"], e["disc"], e["disc_keys"])
           for e in (ea, eb)}  # fmt: skip
    assert len(ids) == 2


def test_two_models_under_one_reused_name_are_two_benchmarks():
    """The whole point. The ingest's filename-keyed vllm path merges these onto one benchmark_id
    because model is not one of its identity keys; keying over props keeps them apart."""
    bundle = pytest.importorskip("spyre_clickhouse_ingest.bundle")
    identity = pytest.importorskip("spyre_clickhouse_ingest.identity")
    name = "latency_bench_allseq_c5"  # the filename the real colliding uploads used
    a, b = row(name=name, model="unsloth/gpt-oss-20b-BF16"), row(name=name, model="meta-llama/Llama-3-70b")
    ea, eb = bundle.generic_entries([a, b])
    assert ea["name"] == eb["name"] == name
    assert "model" in ea["disc_keys"]
    ids = {identity.BenchmarkId.derive("spyre-inference", e["name"], e["tags"], e["disc"], e["disc_keys"])
           for e in (ea, eb)}  # fmt: skip
    assert len(ids) == 2


# -- repeats of one run ---------------------------------------------------------------------------


def repeats(*throughputs, **over):
    """Rows of the same configuration measured once per `throughputs` value."""
    return [row(record={**SERVE, "request_throughput": t}, **over) for t in throughputs]


def test_repeats_of_one_run_are_one_identity():
    """What makes three files repeats: not their name (the engine's own repeats and the dashboard's
    renamed uploads share none), but converting to the same benchmark."""
    a, b = repeats(1.0, 2.0)
    assert convert_vllm.identity(a) == convert_vllm.identity(b)


def test_runs_differing_in_any_dimension_are_not_repeats():
    a = row(record={**SERVE, "max_concurrency": 5})
    b = row(record={**SERVE, "max_concurrency": 16})
    assert convert_vllm.identity(a) != convert_vllm.identity(b)
    assert convert_vllm.group_repeats([(["a.json"], [a]), (["b.json"], [b])]) == [
        (["a.json"], [a]), (["b.json"], [b]),
    ]  # fmt: skip


def test_folding_means_the_metrics_and_sums_the_iterations():
    got = convert_vllm.fold_repeats(repeats(1.0, 2.0, 6.0), "mean")
    assert got["measurements"]["request_throughput"] == [3.0]
    assert got["iterations"] == 600  # three runs of 200 completed requests
    assert got["run_props"][convert_vllm.REPEAT_COUNT_PROP] == "3"


def test_folding_keeps_every_repeats_value_as_samples():
    got = convert_vllm.fold_repeats(repeats(1.0, 2.0, 6.0), "samples")
    assert got["measurements"]["request_throughput"] == [1.0, 2.0, 6.0]
    assert got["iterations"] == 600


def test_folding_keeps_the_samples_by_default():
    """The default is `samples`, matching the envelope's own `fold`, so one configuration lands the
    same whether it arrived through this converter or through `resolve-results`. A mean would show
    the same headline number but throw the spread away, which is what `cv_pct` is computed from."""
    assert convert_vllm.DEFAULT_REPEAT_METRICS == "samples"
    got = convert_vllm.fold_repeats(repeats(1.0, 2.0, 6.0))
    assert got["measurements"]["request_throughput"] == [1.0, 2.0, 6.0]


def test_a_lone_run_is_not_folded_and_claims_no_repeat_count():
    (one,) = repeats(1.0)
    assert convert_vllm.fold_repeats([one]) is one
    assert convert_vllm.REPEAT_COUNT_PROP not in one["run_props"]


def test_the_repeat_count_is_run_context_so_it_never_splits_a_series():
    """Three repeats today and four next week are one trend line: the count rides in run_props,
    which `generic_entries` does not hash, so it stays out of disc_keys."""
    bundle = pytest.importorskip("spyre_clickhouse_ingest.bundle")
    three = convert_vllm.fold_repeats(repeats(1.0, 2.0, 3.0))
    four = convert_vllm.fold_repeats(repeats(1.0, 2.0, 3.0, 4.0))
    assert convert_vllm.REPEAT_COUNT_PROP not in three["props"]
    ea, eb = bundle.generic_entries([three, four])
    assert ea["disc_keys"] == eb["disc_keys"]
    assert convert_vllm.REPEAT_COUNT_PROP not in ea["disc_keys"]
    assert ea["disc"] == eb["disc"]


def test_a_metric_only_some_repeats_measured_says_so():
    """A run's --metric-percentiles decide which percentiles it has, so a mean over 2 of 3 repeats
    is not the mean the metric name suggests. It is still folded, but never silently."""
    batch = repeats(1.0, 2.0)
    del batch[1]["measurements"]["p99_ttft_ms"]
    warn = []
    got = convert_vllm.fold_repeats(batch, "mean", warn)
    assert got["measurements"]["p99_ttft_ms"] == [SERVE["p99_ttft_ms"]]
    assert any("p99_ttft_ms was measured by 1 of 2 repeats" in w for w in warn)


def test_folding_carries_the_identity_fields_through_unchanged():
    batch = repeats(1.0, 2.0, 3.0, dataset="trace-aiops", machine_config="spyre-4card",
                    tensor_parallel=4, arch="s390x")  # fmt: skip
    got = convert_vllm.fold_repeats(batch)
    assert got["name"] == batch[0]["name"] and got["props"] == batch[0]["props"]
    assert got["backend"] == "spyre" and got["run_props"]["arch"] == "s390x"


def test_the_ingest_validator_accepts_a_folded_row(tmp_path):
    offline = pytest.importorskip("spyre_clickhouse_ingest.offline")
    out = tmp_path / "results.json"
    out.write_text(json.dumps({"benchmarks": [convert_vllm.fold_repeats(repeats(1.0, 2.0, 3.0), "samples")]}))
    (entry,) = offline.benchmark_entries(out)
    assert entry["measurements"]["request_throughput"] == [1.0, 2.0, 3.0]
    assert entry["run_props"][convert_vllm.REPEAT_COUNT_PROP] == "3"


# -- the command ----------------------------------------------------------------------------------


def test_the_verb_is_registered():
    assert cli.VERBS["convert-vllm"][0] == "spyre_bench.convert_vllm"


def test_one_file_prints_what_it_would_write(tmp_path):
    code, out, _ = run_cli(str(write(tmp_path, SERVE)))
    assert code == 0
    (got,) = json.loads(out)["benchmarks"]
    assert got["name"] == "serve_gpt-oss-20b-bf16_c5_n200"


def test_a_directory_gets_one_results_file_per_input(tmp_path):
    inputs = [str(write(tmp_path, SERVE, "a.json")),
              str(write(tmp_path, {**SERVE, "max_concurrency": 16}, "b.json"))]  # fmt: skip
    code, _, err = run_cli(*inputs, "--out", str(tmp_path / "out") + "/")
    assert code == 0 and err.count("wrote") == 2
    assert sorted(p.name for p in (tmp_path / "out").glob("*.json")) == [
        "serve_gpt-oss-20b-bf16_c16_n200.json", "serve_gpt-oss-20b-bf16_c5_n200.json",
    ]  # fmt: skip


def test_one_file_merges_the_rows_of_every_input(tmp_path):
    inputs = [str(write(tmp_path, SERVE, "a.json")), str(write(tmp_path, LATENCY, "b.json"))]
    out = tmp_path / "merged.json"
    code, _, _ = run_cli(*inputs, "--model", "qwen05b", "--out", str(out))
    assert code == 0
    assert len(json.loads(out.read_text())["benchmarks"]) == 2


def test_the_same_model_on_two_datasets_writes_two_results_files(tmp_path):
    """Each --dataset is its own invocation, so the two runs land in one directory under names the
    dataset token keeps apart -- neither overwrites the other."""
    out = tmp_path / "out"
    source = str(write(tmp_path, SERVE))
    codes = [run_cli(source, "--dataset", dataset, "--out", str(out) + "/")[0] for dataset in ("trace-cics", "trace-db2")]  # fmt: skip
    assert codes == [0, 0]
    assert sorted(p.name for p in out.glob("*.json")) == [
        "serve_gpt-oss-20b-bf16_ds-trace-cics_c5_n200.json",
        "serve_gpt-oss-20b-bf16_ds-trace-db2_c5_n200.json",
    ]  # fmt: skip


@pytest.mark.parametrize("argv,problem", [
    (("--out", "x/"), "no such file"),
    ((), "--out"),                                  # two inputs, nowhere to print
    (("--name", "one"), "--name names one benchmark"),
])  # fmt: skip
def test_the_command_refuses_what_it_cannot_do(tmp_path, argv, problem):
    paths = [str(write(tmp_path, SERVE, "a.json")), str(write(tmp_path, SERVE, "b.json"))]
    if problem == "no such file":
        paths = [str(tmp_path / "nope.json")]
    code, _, err = run_cli(*paths, *argv)
    assert code == 2 and problem in err


def test_two_inputs_converging_on_one_filename_are_refused(tmp_path):
    """They differ in something this cannot see -- a launch parameter -- so writing one over the
    other would quietly keep whichever ran last."""
    inputs = [str(write(tmp_path, SERVE, "a.json")), str(write(tmp_path, SERVE, "b.json"))]
    code, _, err = run_cli(*inputs, "--out", str(tmp_path / "out") + "/")
    assert code == 2 and "both convert to" in err


def _three_runs(tmp_path):
    """One script run three times writes bench_all_seq_c5.json three times, so the three uploads
    differ in nothing but their directory. The reported case behind --repeats."""
    inputs = []
    for i, throughput in enumerate((0.6, 0.7, 0.8), 1):
        run = tmp_path / f"run{i}"
        run.mkdir()
        inputs.append(str(write(run, {**SERVE, "request_throughput": throughput}, "bench_all_seq_c5.json")))
    return inputs


def test_repeats_fold_identical_filenames_into_one_row(tmp_path):
    out = tmp_path / "results.json"
    inputs = _three_runs(tmp_path)
    code, _, _ = run_cli(*inputs, "--repeats", "--tensor-parallel", "4", "--arch", "s390x", "--out", str(out))
    assert code == 0
    (got,) = json.loads(out.read_text())["benchmarks"]
    assert got["measurements"]["request_throughput"] == [0.6, 0.7, 0.8]
    assert got["iterations"] == 600
    assert got["run_props"] == {"arch": "s390x", convert_vllm.REPEAT_COUNT_PROP: "3", **CONTEXT}
    assert got["props"]["tensor_parallel"] == 4


def test_repeat_metrics_mean_still_averages_in_the_file(tmp_path):
    """`mean` is no longer the default, so the flag is the only way to get it: a row whose metric
    is the one number the file states rather than the three the runs measured."""
    out = tmp_path / "results.json"
    code, _, _ = run_cli(*_three_runs(tmp_path), "--repeats", "--repeat-metrics", "mean", "--out", str(out))
    assert code == 0
    (got,) = json.loads(out.read_text())["benchmarks"]
    assert got["measurements"]["request_throughput"] == [pytest.approx(0.7)]
    assert got["iterations"] == 600


def test_repeats_fan_out_to_one_results_file_not_three(tmp_path):
    inputs = [str(write(tmp_path, SERVE, f"r{i}.json")) for i in (1, 2, 3)]
    code, _, err = run_cli(*inputs, "--repeats", "--out", str(tmp_path / "out") + "/")
    assert code == 0 and err.count("wrote") == 1
    assert [p.name for p in (tmp_path / "out").glob("*.json")] == ["serve_gpt-oss-20b-bf16_c5_n200.json"]


def test_repeats_print_to_stdout_since_they_are_one_row(tmp_path):
    inputs = [str(write(tmp_path, SERVE, f"r{i}.json")) for i in (1, 2, 3)]
    code, out, _ = run_cli(*inputs, "--repeats")
    assert code == 0
    (got,) = json.loads(out)["benchmarks"]
    assert got["run_props"][convert_vllm.REPEAT_COUNT_PROP] == "3"


def test_the_same_benchmark_converted_twice_is_refused_without_repeats(tmp_path):
    """Written as two rows the store would merge them with their samples concatenated and say
    nothing, which is --repeats without the arithmetic."""
    inputs = [str(write(tmp_path, SERVE, f"r{i}.json")) for i in (1, 2)]
    code, _, err = run_cli(*inputs, "--out", str(tmp_path / "merged.json"))
    assert code == 2 and "converted more than once" in err and "--repeats" in err


def test_a_metric_missing_from_some_repeats_is_reported_on_stderr(tmp_path):
    thin = {k: v for k, v in SERVE.items() if k != "p99_ttft_ms"}
    inputs = [str(write(tmp_path, SERVE, "a.json")), str(write(tmp_path, thin, "b.json"))]
    code, _, err = run_cli(*inputs, "--repeats", "--out", str(tmp_path / "r.json"))
    assert code == 0 and "p99_ttft_ms was measured by 1 of 2 repeats" in err


def test_repeat_metrics_without_repeats_is_refused(tmp_path):
    code, _, err = run_cli(str(write(tmp_path, SERVE)), "--repeat-metrics", "mean")
    assert code == 2 and "needs --repeats" in err


def test_repeats_let_name_rename_the_one_folded_row(tmp_path):
    inputs = [str(write(tmp_path, SERVE, f"r{i}.json")) for i in (1, 2, 3)]
    code, out, _ = run_cli(*inputs, "--repeats", "--name", "serving_mycase")
    assert code == 0
    (got,) = json.loads(out)["benchmarks"]
    assert got["name"] == "serving_mycase" and got["run_props"][convert_vllm.REPEAT_COUNT_PROP] == "3"


def test_a_file_that_is_not_json_says_so(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    code, _, err = run_cli(str(path))
    assert code == 2 and "not readable as JSON" in err


def test_it_converts_without_the_ingest_installed():
    """The ingest is an optional extra: only ingest_adapter may reach for it, so this must not
    import it even lazily."""
    blocked = dict.fromkeys(
        ("spyre_clickhouse_ingest", "spyre_clickhouse_ingest.vllm", "spyre_clickhouse_ingest.bundle")
    )
    with mock.patch.dict(sys.modules, blocked):
        assert row()["name"] == "serve_gpt-oss-20b-bf16_c5_n200"


def test_the_module_never_imports_the_ingest():
    source = Path(convert_vllm.__file__).read_text()
    assert "import spyre_clickhouse_ingest" not in source
    assert "from spyre_clickhouse_ingest" not in source
