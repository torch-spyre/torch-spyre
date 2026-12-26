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

"""compile_cost: the perf suite's compile summaries as a benchmarks results file."""

import json

import pytest
from spyre_clickhouse_ingest import compile_cost, offline


def summary(op="matmul", shape="[[1, 512, 4096]]", pid=101, **over):
    body = {
        "v": 1,
        "pid": pid,
        "source": "trace",
        "timing_enabled": True,
        "op": op,
        "stack": "torch-spyre",
        "shape": shape,
        "total_s": 100.0,
        "frontend_s": 75.0,
        "backend_s": 25.0,
        "passes": {"CustomPostFusionPasses:prepare_spyre_kernels": 7.0},
        "cache": {"entries": 33, "hits": 1, "misses": 33},
    }
    body.update(over)
    return body


def write(tmp_path, *summaries):
    for i, body in enumerate(summaries):
        pid = body.get("pid", 100 + i)
        (tmp_path / f"compile_summary.{pid}.json").write_text(json.dumps(body))
    return tmp_path


def rows_by_scope(recs):
    out = {}
    for row in compile_cost.emit(recs)["benchmarks"]:
        out.setdefault(row["props"]["scope"], []).append(row)
    return out


def test_reads_every_summary_of_a_directory(tmp_path):
    write(tmp_path, summary(pid=1), summary(op="softmax", pid=2))
    recs, counts = compile_cost.read_dir(tmp_path)
    assert len(recs) == 2
    assert counts == {"files": 2, "summaries": 2, "skipped": 0}


def test_an_empty_directory_is_an_error(tmp_path):
    with pytest.raises(compile_cost.CompileCostError, match="no compile_summary"):
        compile_cost.read_dir(tmp_path)


def test_a_torn_file_is_skipped_not_raised(tmp_path):
    write(tmp_path, summary(pid=1))
    (tmp_path / "compile_summary.2.json").write_text('{"v": 1, "total_s"')
    recs, counts = compile_cost.read_dir(tmp_path)
    assert len(recs) == 1
    assert counts["skipped"] == 1


def test_a_summary_of_another_version_is_skipped(tmp_path):
    write(tmp_path, summary(pid=1), summary(pid=2, v=2))
    recs, counts = compile_cost.read_dir(tmp_path)
    assert [r["pid"] for r in recs] == [1]
    assert counts["skipped"] == 1


def test_only_unusable_summaries_is_an_error(tmp_path):
    write(tmp_path, summary(pid=1, total_s=-1.0))
    with pytest.raises(compile_cost.CompileCostError, match="no usable summary"):
        compile_cost.read_dir(tmp_path)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"total_s": float("inf")}, "total_s"),
        ({"passes": {"P:a": -1.0}}, r"passes\['P:a'\]"),
        ({"passes": {"": 1.0}}, "non-empty string"),
        ({"passes": []}, "passes is an object"),
        ({"cache": {"hits": -2}}, r"cache\['hits'\]"),
        ({"cache": 7}, "cache is an object or null"),
        ({"v": 99}, "v must be 1"),
    ],
)
def test_validate_rejects(over, match):
    with pytest.raises(compile_cost.CompileCostError, match=match):
        compile_cost.validate(summary(**over), "where")


def test_a_null_cache_is_allowed(tmp_path):
    compile_cost.validate(summary(cache=None), "where")


def test_the_run_row_sums_every_process(tmp_path):
    recs = [summary(pid=1), summary(op="softmax", pid=2, total_s=40.0,
                                    frontend_s=30.0, backend_s=10.0)]  # fmt: skip
    run = rows_by_scope(recs)["run"][0]
    assert run["name"] == "compile/total"
    assert run["measurements"]["total_s"] == 140.0
    assert run["measurements"]["frontend_s"] == 105.0
    assert run["measurements"]["backend_s"] == 35.0
    assert run["measurements"]["n_processes"] == 2.0
    assert run["measurements"]["cache_entries"] == 66.0


def test_the_run_row_carries_no_op_so_one_exists_per_build():
    run = rows_by_scope([summary()])["run"][0]
    assert "op" not in run["props"]
    assert run["props"]["record_type"] == "compile_pass"


def test_processes_of_one_op_fold_into_one_row():
    recs = [summary(pid=1), summary(pid=2)]
    procs = rows_by_scope(recs)["process"]
    assert len(procs) == 1
    assert procs[0]["measurements"]["total_s"] == 200.0
    assert procs[0]["iterations"] == 2


def test_a_different_shape_is_a_different_row():
    recs = [summary(shape="[[1, 64]]"), summary(shape="[[1, 128]]", pid=2)]
    procs = rows_by_scope(recs)["process"]
    assert len(procs) == 2
    assert {p["props"]["input_shapes"] for p in procs} == {"[[1, 64]]", "[[1, 128]]"}


def test_a_pass_row_names_the_pass_and_its_self_seconds():
    row = rows_by_scope([summary()])["pass"][0]
    assert row["props"]["pass"] == "CustomPostFusionPasses:prepare_spyre_kernels"
    assert row["props"]["pipeline"] == "CustomPostFusionPasses"
    assert row["measurements"]["self_s"] == 7.0


def test_a_pass_without_a_pipeline_keeps_the_whole_name():
    row = rows_by_scope([summary(passes={"lone": 1.0})])["pass"][0]
    assert row["props"]["pass"] == "lone"
    assert "pipeline" not in row["props"]


def test_pass_seconds_sum_across_the_processes_of_an_op():
    recs = [summary(pid=1), summary(pid=2)]
    row = rows_by_scope(recs)["pass"][0]
    assert row["measurements"]["self_s"] == 14.0
    assert row["iterations"] == 2


def test_a_warm_cache_leaves_no_pass_row():
    rows = rows_by_scope([summary(passes={})])
    assert "pass" not in rows
    assert len(rows["run"]) == 1


def test_a_cache_none_everywhere_leaves_the_counters_out():
    run = rows_by_scope([summary(cache=None)])["run"][0]
    assert not [k for k in run["measurements"] if k.startswith("cache_")]


def test_a_summary_without_an_op_still_makes_a_row():
    recs = [summary(op=None, shape=None)]
    proc = rows_by_scope(recs)["process"][0]
    assert proc["name"] == "compile/op/unknown"
    assert "op" not in proc["props"]


def test_every_row_passes_the_benchmarks_file_contract(tmp_path):
    write(tmp_path, summary(pid=1), summary(op="softmax", pid=2))
    recs, _ = compile_cost.read_dir(tmp_path)
    target = compile_cost.write(recs, tmp_path / "out")
    assert len(offline.benchmark_entries(target)) == len(
        compile_cost.emit(recs)["benchmarks"]
    )


def test_each_scope_is_a_distinct_identity(tmp_path):
    recs = [summary()]
    discs = [
        tuple(sorted(r["props"].items())) for r in compile_cost.emit(recs)["benchmarks"]
    ]
    assert len(discs) == len(set(discs))


def test_the_file_is_reproducible(tmp_path):
    write(tmp_path, summary(pid=1), summary(op="softmax", pid=2))
    recs, _ = compile_cost.read_dir(tmp_path)
    first = compile_cost.write(recs, tmp_path / "a").read_text()
    second = compile_cost.write(list(reversed(recs)), tmp_path / "b").read_text()
    assert first == second


def test_writing_over_an_existing_file_needs_force(tmp_path):
    write(tmp_path, summary())
    recs, _ = compile_cost.read_dir(tmp_path)
    out = tmp_path / "out"
    compile_cost.write(recs, out)
    with pytest.raises(compile_cost.CompileCostError, match="--force"):
        compile_cost.write(recs, out)
    assert compile_cost.write(recs, out, force=True).is_file()


def test_main_writes_and_reports(tmp_path, capsys):
    write(tmp_path, summary())
    assert compile_cost.main([str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summaries"] == 1
    assert report["rows"] == 3


def test_main_says_why_there_are_no_pass_rows(tmp_path, capsys):
    write(tmp_path, summary(passes={}, timing_enabled=False))
    assert compile_cost.main([str(tmp_path), "--out", str(tmp_path / "out")]) == 0
    assert "TORCH_SPYRE_TIMING_TRACE=1" in capsys.readouterr().err


def test_main_on_an_empty_directory_fails_cleanly(tmp_path, capsys):
    assert compile_cost.main([str(tmp_path), "--out", str(tmp_path / "out")]) == 2
    assert "compile_cost:" in capsys.readouterr().err
