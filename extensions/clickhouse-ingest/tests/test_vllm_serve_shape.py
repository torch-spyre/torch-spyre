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
    "tp": 4,
    "device_count": 4,
    "max_model_len": 8192,
    "precision_flag": "auto",
    "kv_cache_dtype_flag": "auto",
    "prefix_caching": "true",
    "speculative_decoding": "none",
    "dataset": "custom",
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
    assert props["input_tokens"] == "250.0"
    assert props["output_tokens"] == "128.0"
    for key, value in SHAPE.items():
        assert props[key] == str(value)


def test_old_record_without_shape_adds_no_shape_props_beyond_the_observed(tmp_path):
    props = _run_props(_entries(tmp_path, _record()))
    assert not set(props) & set(vllm.SHAPE_CONFIG_KEYS)
    assert props["num_prompts"] == "50"


def test_unbounded_concurrency_and_no_completions_are_left_out(tmp_path):
    props = _run_props(
        _entries(
            tmp_path, _record(max_concurrency=None, completed=0, serve_shape={"tp": 1})
        )
    )
    assert "concurrency" not in props
    assert "input_tokens" not in props and "output_tokens" not in props
    assert props["tp"] == "1"


def test_unknown_shape_keys_are_dropped(tmp_path):
    props = _run_props(
        _entries(tmp_path, _record(serve_shape={"tp": 2, "hostname": "x"}))
    )
    assert "hostname" not in props


def test_only_short_scalars_survive_through_the_bundle_path(tmp_path):
    from spyre_clickhouse_ingest import bundle

    results = tmp_path / "results"
    results.mkdir()
    shape = {"tp": 4, "dataset": "x" * 10_000, "max_model_len": {"a": 1}, "precision_flag": ["f16"],
             "prefix_caching": True, "kv_cache_dtype_flag": ""}  # fmt: skip
    (results / f"{TEST}.json").write_text(json.dumps(_record(serve_shape=shape)))
    rows = bundle.vllm_rows(tmp_path, {"arch": "x86_64"})
    props = _run_props(vllm.bench_entries(rows))
    assert props["dataset"] == "x" * vllm.SHAPE_VALUE_MAX
    assert props["prefix_caching"] == "true" and props["tp"] == "4"
    assert not {"max_model_len", "precision_flag", "kv_cache_dtype_flag"} & set(props)
    assert all(len(v) <= vllm.SHAPE_VALUE_MAX for v in props.values())


def test_latency_record_carries_no_shape(tmp_path):
    (tmp_path / "latency_m_tp1_in8_out8.json").write_text(
        json.dumps({"avg_latency": 1.0, "num_prompts": 5, "serve_shape": SHAPE})
    )
    rows = vllm.extract_rows(str(tmp_path), "main", "abc1234", "", "0", "wf", 0)
    assert not set(_run_props(vllm.bench_entries(rows))) & {"num_prompts", "tp"}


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

    before = ids(
        plain,
        {
            k: v
            for k, v in _record().items()
            if k not in ("num_prompts", "max_concurrency")
        },
    )
    after = ids(shaped, _record(serve_shape=SHAPE))
    assert before == after and before


chdb = pytest.importorskip("chdb.session")


def test_shape_reaches_benchmark_runs_and_not_benchmarks_on_chdb(tmp_path):
    from bench_chdb import ChdbClient, Db
    from spyre_clickhouse_ingest import insert_benchmarks

    class Client(ChdbClient):
        def insert(self, table, rows, column_names=None, database=None, **kw):
            super().insert(table, rows, column_names)

    db = Db()
    entries = _entries(tmp_path, _record(serve_shape=SHAPE))
    insert_benchmarks(
        Client(db), "default", vllm.BENCH_COMPONENT, RUN, entries, report_kind="vllm"
    )
    (run_props,) = db.rows("SELECT props FROM benchmark_runs")
    (bench_props,) = db.rows("SELECT props FROM benchmarks")
    assert run_props["props"]["tp"] == "4"
    assert run_props["props"]["input_tokens"] == "250.0"
    assert run_props["props"]["precision_flag"] == "auto"
    assert (
        "input_tokens" not in bench_props["props"]
        and "precision_flag" not in bench_props["props"]
    )


def test_a_bundles_own_dataset_wins_over_the_runners_on_chdb(tmp_path):
    from bench_chdb import ChdbClient, Db
    from spyre_clickhouse_ingest import insert_benchmarks

    class Client(ChdbClient):
        def insert(self, table, rows, column_names=None, database=None, **kw):
            super().insert(table, rows, column_names)

    db = Db()
    entries = _entries(tmp_path, _record(serve_shape=SHAPE))
    insert_benchmarks(
        Client(db), "default", vllm.BENCH_COMPONENT, RUN, entries,
        report_kind="vllm", row_props=vllm.case_props({"dataset": "trace-synthetic"}),
    )  # fmt: skip
    (row,) = db.rows("SELECT props FROM benchmark_runs")
    assert row["props"]["dataset"] == "trace-synthetic"
    assert row["props"]["tp"] == "4"
