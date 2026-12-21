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

"""The serving shape lands as run props on benchmark_runs and never touches a benchmark's identity."""

import json
import uuid

import pytest
from spyre_clickhouse_ingest import benchmark_id_for, vllm

TEST = "serve_granite33-8b_tp4_cics"
RUN = str(uuid.uuid5(uuid.NAMESPACE_URL, "serve-shape-test"))
SHAPE = {
    "tensor_parallel": 4,
    "spyre_devices": "0,1,2,3",
    "max_model_len": 8192,
    "dtype": "bf16",
    "kv_cache_dtype": "auto",
    "prefix_caching": True,
    "speculative_decoding": "none",
}


def _record(**extra):
    return {
        "model_id": "org/model",
        "request_throughput": 1.5,
        "output_throughput": 40.0,
        "mean_ttft_ms": 12.5,
        "num_prompts": 50,
        "max_concurrency": 4,
        "completed": 50,
        "total_input_tokens": 12500,
        "total_output_tokens": 6400,
        **extra,
    }


def _entries(tmp_path, record):
    (tmp_path / f"{TEST}.json").write_text(json.dumps(record))
    rows = vllm.extract_rows(str(tmp_path), "main", "abc1234", "", "0", "wf", 0)
    return vllm.bench_entries(rows)


def _run_props(entries):
    merged = {}
    for e in entries:
        merged.update(e["run_props"])
    return merged


def test_serve_record_yields_the_observed_and_configured_shape(tmp_path):
    props = _run_props(_entries(tmp_path, _record(serve_shape=SHAPE)))
    assert props["num_prompts"] == "50"
    assert props["concurrency"] == "4"
    assert props["actual_input_len"] == "250.0"
    assert props["actual_output_len"] == "128.0"
    assert props["prefix_caching"] == "true"
    for key, value in SHAPE.items():
        if key != "prefix_caching":
            assert props[key] == str(value)


def test_old_record_without_shape_adds_no_shape_props_beyond_the_observed(tmp_path):
    props = _run_props(_entries(tmp_path, _record()))
    assert not set(props) & set(vllm.SHAPE_CONFIG_KEYS)
    assert props["num_prompts"] == "50"


def test_unbounded_concurrency_and_no_completions_are_left_out(tmp_path):
    props = _run_props(
        _entries(
            tmp_path,
            _record(
                max_concurrency=None, completed=0, serve_shape={"tensor_parallel": 1}
            ),
        )
    )
    assert "concurrency" not in props
    assert "actual_input_len" not in props and "actual_output_len" not in props
    assert props["tensor_parallel"] == "1"


def test_unknown_shape_keys_are_dropped(tmp_path):
    props = _run_props(
        _entries(tmp_path, _record(serve_shape={"tensor_parallel": 2, "hostname": "x"}))
    )
    assert "hostname" not in props


def test_only_valid_short_scalars_survive_through_the_bundle_path(tmp_path):
    from spyre_clickhouse_ingest import bundle

    results = tmp_path / "results"
    results.mkdir()
    shape = {
        "tensor_parallel": 4,
        "speculative_decoding": "x" * 10_000,
        "max_model_len": {"a": 1},
        "dtype": "float16",
        "kv_cache_dtype": ["auto"],
        "prefix_caching": True,
        "spyre_devices": "0,1; rm -rf",
    }
    (results / f"{TEST}.json").write_text(json.dumps(_record(serve_shape=shape)))
    rows = bundle.vllm_rows(tmp_path, {"arch": "x86_64"})
    props = _run_props(vllm.bench_entries(rows))
    assert props["speculative_decoding"] == "x" * vllm.SHAPE_VALUE_MAX
    assert props["prefix_caching"] == "true" and props["tensor_parallel"] == "4"
    # nested values, enum misses (float16 is spelled fp16) and a malformed device list are dropped
    assert not {"max_model_len", "dtype", "kv_cache_dtype", "spyre_devices"} & set(
        props
    )
    assert all(len(v) <= vllm.SHAPE_VALUE_MAX for v in props.values())


@pytest.mark.parametrize(
    "devices",
    ["0,1,2,3", ",".join(str(n) for n in range(40))[:100].rstrip(",")],
)
def test_a_valid_device_list_is_kept_whole(tmp_path, devices):
    props = _run_props(
        _entries(tmp_path, _record(serve_shape={"spyre_devices": devices}))
    )
    assert props["spyre_devices"] == devices


@pytest.mark.parametrize(
    "devices", ["0,1,", ",0", "0,,1", "a,b", "0;1", ",".join(str(n) for n in range(60))]
)
def test_a_malformed_or_overlong_device_list_is_dropped_not_truncated(
    tmp_path, devices, caplog
):
    props = _run_props(
        _entries(tmp_path, _record(serve_shape={"spyre_devices": devices}))
    )
    assert "spyre_devices" not in props
    assert caplog.text.count("serve_shape key 'spyre_devices' dropped") == 1


def test_a_dropped_key_is_logged_once_per_ingest(tmp_path, caplog):
    (tmp_path / f"{TEST}.json").write_text(
        json.dumps(_record(serve_shape={"dtype": "float16"}))
    )
    (tmp_path / "serve_other_tp1.json").write_text(
        json.dumps(_record(serve_shape={"dtype": "float16"}))
    )
    vllm.extract_rows(str(tmp_path), "main", "abc1234", "", "0", "wf", 0)
    assert caplog.text.count("serve_shape key 'dtype' dropped") == 1


def test_the_specific_fp8_kv_cache_dtypes_are_kept(tmp_path):
    props = _run_props(
        _entries(tmp_path, _record(serve_shape={"kv_cache_dtype": "fp8_e4m3"}))
    )
    assert props["kv_cache_dtype"] == "fp8_e4m3"


def test_run_values_are_never_identity_even_when_they_differ_from_the_name(tmp_path):
    plain = tmp_path / "plain"
    shaped = tmp_path / "shaped"
    plain.mkdir()
    shaped.mkdir()
    other = {"tensor_parallel": 8, "max_model_len": 99, "speculative_decoding": "ngram"}

    def identity(d, record):
        return {
            (
                e["name"],
                tuple(sorted(e["props"].items())),
                tuple(sorted(e["disc"].items())),
            )
            for e in _entries(d, record)
        }

    before = identity(plain, _record(max_concurrency=9))
    after = identity(shaped, _record(max_concurrency=9, serve_shape=other))
    assert before == after
    (name_props,) = {p for _, p, _ in after}
    assert dict(name_props)["tensor_parallel"] == "4"
    assert not {"concurrency", "max_model_len"} & set(dict(name_props))
    run = _run_props(_entries(shaped, _record(max_concurrency=9, serve_shape=other)))
    assert (run["tensor_parallel"], run["max_model_len"], run["concurrency"]) == (
        "8",
        "99",
        "9",
    )


def test_a_valid_device_list_is_kept(tmp_path):
    props = _run_props(
        _entries(tmp_path, _record(serve_shape={"spyre_devices": "0,1,2,3"}))
    )
    assert props["spyre_devices"] == "0,1,2,3"


def test_measured_means_never_alias_into_identity(tmp_path):
    entries = _entries(tmp_path, _record(serve_shape=SHAPE))
    keys = set(vllm.SWEEP_ID_KEYS)
    for e in entries:
        assert "actual_input_len" in e["run_props"]
        assert not {"actual_input_len", "actual_output_len"} & (
            set(e["props"]) | set(e["disc"])
        )
        assert "input_len" not in e["props"] and "output_len" not in e["props"]
    assert not {"actual_input_len", "actual_output_len"} & keys


def test_latency_record_carries_no_shape(tmp_path):
    (tmp_path / "latency_m_tp1_in8_out8.json").write_text(
        json.dumps({"avg_latency": 1.0, "num_prompts": 5, "serve_shape": SHAPE})
    )
    rows = vllm.extract_rows(str(tmp_path), "main", "abc1234", "", "0", "wf", 0)
    assert not set(_run_props(vllm.bench_entries(rows))) & {
        "num_prompts",
        "tensor_parallel",
    }


def test_benchmark_identity_is_unchanged_by_the_shape(tmp_path):
    plain = tmp_path / "plain"
    shaped = tmp_path / "shaped"
    plain.mkdir()
    shaped.mkdir()

    def ids(d, record):
        return {
            (
                e["name"],
                tuple(sorted(e["props"].items())),
                benchmark_id_for(
                    vllm.BENCH_COMPONENT,
                    e["name"],
                    e["tags"],
                    e["disc"],
                    e["disc_keys"],
                ),
            )
            for e in _entries(d, record)
        }

    before = ids(plain, _record())
    after = ids(shaped, _record(serve_shape=SHAPE))
    assert before == after and before


def _chdb_client():
    pytest.importorskip("chdb.session")
    from bench_chdb import ChdbClient, Db

    class Client(ChdbClient):
        def insert(self, table, rows, column_names=None, database=None, **kw):
            super().insert(table, rows, column_names)

    db = Db()
    return db, Client(db)


def test_shape_reaches_benchmark_runs_and_not_benchmarks_on_chdb(tmp_path):
    from spyre_clickhouse_ingest import insert_benchmarks

    db, client = _chdb_client()
    entries = _entries(tmp_path, _record(serve_shape=SHAPE))
    insert_benchmarks(
        client, "default", vllm.BENCH_COMPONENT, RUN, entries, report_kind="vllm"
    )
    (run,) = db.rows("SELECT props FROM benchmark_runs")
    (bench,) = db.rows("SELECT props FROM benchmarks")
    assert run["props"]["tensor_parallel"] == "4"
    assert run["props"]["actual_input_len"] == "250.0"
    assert run["props"]["dtype"] == "bf16"
    for key in ("actual_input_len", "actual_output_len", "dtype", "spyre_devices"):
        assert key not in bench["props"]


def test_a_reader_falls_back_with_if_not_with_coalesce_on_chdb(tmp_path):
    from spyre_clickhouse_ingest import insert_benchmarks

    db, client = _chdb_client()
    entries = _entries(tmp_path, _record(max_concurrency=None))
    for e in entries:
        e["props"] = {**e["props"], "concurrency": "5"}
    insert_benchmarks(
        client, "default", vllm.BENCH_COMPONENT, RUN, entries, report_kind="vllm"
    )
    (row,) = db.rows(
        "SELECT r.props['concurrency'] AS run_value,"
        " coalesce(r.props['concurrency'], b.props['concurrency']) AS coalesced,"
        " if(r.props['concurrency'] != '', r.props['concurrency'], b.props['concurrency']) AS fell_back"
        " FROM benchmark_runs r JOIN benchmarks b ON b.benchmark_id = r.benchmark_id"
    )
    assert row["run_value"] == "" and row["coalesced"] == ""
    assert row["fell_back"] == "5"


def test_a_bundles_case_dataset_lands_in_run_props_on_chdb(tmp_path):
    from spyre_clickhouse_ingest import insert_benchmarks

    db, client = _chdb_client()
    entries = _entries(tmp_path, _record(serve_shape=SHAPE))
    insert_benchmarks(
        client, "default", vllm.BENCH_COMPONENT, RUN, entries,
        report_kind="vllm", row_props=vllm.case_props({"dataset": "trace-synthetic"}),
    )  # fmt: skip
    (row,) = db.rows("SELECT props FROM benchmark_runs")
    assert row["props"]["dataset"] == "trace-synthetic"
    assert row["props"]["tensor_parallel"] == "4"
