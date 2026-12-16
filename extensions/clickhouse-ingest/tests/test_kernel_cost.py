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

"""kernel_cost: per-kernel cost sidecars folded by provenance key into a benchmarks results file."""

import json

import pytest
from spyre_clickhouse_ingest import bundle, kernel_cost, offline, schema
from spyre_clickhouse_ingest.identity import BenchmarkId
from spyre_clickhouse_ingest.writer import BenchmarkWriter, DryRunClient

K1 = "abcdefghijklmnop"
K2 = "qrstuvwxyz234567"


def rec(key=K1, kernel="spyre_kernel_a", reason="ok", cost=True, **over):
    body = {
        "v": 2,
        "provenance_key": key,
        "kernel": kernel,
        "aten_ops": ["aten.mm", "aten.add"],
        "reason": reason,
        "cost": None,
    }
    if cost:
        body["cost"] = {
            "predicted_us": 12.5,
            "hbm_read_bytes": 4096,
            "hbm_write_bytes": 2048,
            "lx_bytes": 1024,
            "macs": 65536,
            "cores": 32,
            "ops": 3,
            "buffers": 3,
            "groups": [0, 1],
            "floor_inputs": {
                "bw_peak_gbps": 150.0,
                "mac_peak_per_core_ns": 1140.0,
                "fill_ns": 500.0,
            },
            **over.pop("cost_over", {}),
        }
    return {**body, **over}


def sidecars(tmp_path, **by_pid):
    """{pid: [record]} as kernel_cost.<pid>.jsonl files; returns the directory."""
    d = tmp_path / "sidecars"
    d.mkdir(parents=True)
    for pid, records in by_pid.items():
        (d / f"kernel_cost.{pid}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
    return d


def only(records):
    """The single row of the emitted file, for a one-kernel fixture."""
    rows = kernel_cost.emit(records)["benchmarks"]
    assert len(rows) == 1
    return rows[0]


def test_one_row_per_key_with_identity_separated_from_the_volatile_fields(tmp_path):
    records, counts = kernel_cost.read_dir(sidecars(tmp_path, p1=[rec()]))
    assert counts == {"files": 1, "records": 1, "skipped": 0, "replaced": 0}
    row = only(records)
    # props is hashed into benchmark_id, so only what is stable for the key may be in it.
    assert row["props"] == {"record_type": "kernel_cost", "provenance_key": K1}
    assert row["name"] == f"kernel/{K1}"
    assert row["measurements"] == {
        "priced": 1.0, "predicted_us": 12.5, "hbm_read_bytes": 4096.0, "hbm_write_bytes": 2048.0,
        "lx_bytes": 1024.0, "macs": 65536.0, "cores": 32.0, "ops": 3.0, "buffers": 3.0,
        "bw_peak_gbps": 150.0, "mac_peak_per_core_ns": 1140.0, "fill_ns": 500.0,
    }  # fmt: skip
    assert row["run_props"] == {
        "reason": "ok", "kernel_name": "spyre_kernel_a", "aten_ops": "aten.mm,aten.add",
        "cost_v": "2", "groups": "0,1",
    }  # fmt: skip


def test_the_benchmark_id_survives_a_recompile_that_renames_the_kernel(tmp_path):
    """The raw kernel name and the reason change between runs of the same build; the key does not,
    so the same kernel must stay one benchmark rather than splitting into several."""
    first = only(kernel_cost.read_dir(sidecars(tmp_path / "a", p1=[rec()]))[0])
    again = only(
        kernel_cost.read_dir(
            sidecars(tmp_path / "b", p1=[rec(kernel="spyre_kernel_a_7f3c")])
        )[0]
    )

    def bid(row):
        return BenchmarkId.derive(
            "torch-spyre", row["name"], [], row["props"], tuple(sorted(row["props"]))
        )

    assert first["run_props"]["kernel_name"] != again["run_props"]["kernel_name"]
    assert bid(first) == bid(again) != ""


def test_a_key_seen_by_several_pids_is_folded_keeping_the_record_that_priced_most(
    tmp_path,
):
    # The same kernel compiled in three workers: a cache replay prices nothing, one prices part.
    d = sidecars(
        tmp_path,
        p1=[rec(reason="no_report", cost=False)],
        p2=[rec(reason="partial", cost_over={"ops": 1, "buffers": 3})],
        p3=[rec(reason="ok")],
    )
    records, counts = kernel_cost.read_dir(d)
    assert (counts["files"], counts["records"]) == (3, 3)
    assert len(records) == 1
    assert only(records)["run_props"]["reason"] == "ok"
    assert only(records)["measurements"]["predicted_us"] == 12.5


def test_a_partial_record_beats_an_unpriced_one_and_more_ops_beats_fewer(tmp_path):
    d = sidecars(
        tmp_path,
        p1=[rec(reason="unmatched", cost=False)],
        p2=[rec(reason="partial", cost_over={"ops": 1})],
        p3=[rec(reason="partial", cost_over={"ops": 2})],
    )
    records, _ = kernel_cost.read_dir(d)
    assert only(records)["measurements"]["ops"] == 2.0


def test_an_unpriced_record_is_kept_as_a_counted_reason_not_dropped(tmp_path):
    """`reason` is why the cost is null; a dropped row would make a blind spot look like coverage."""
    records, _ = kernel_cost.read_dir(
        sidecars(tmp_path, p1=[rec(reason="no_report", cost=False)])
    )
    row = only(records)
    assert row["measurements"] == {"priced": 0.0}
    assert row["run_props"]["reason"] == "no_report"


def test_rows_are_sorted_by_key_so_the_file_is_reproducible(tmp_path):
    records, _ = kernel_cost.read_dir(
        sidecars(tmp_path, p2=[rec(key=K2)], p1=[rec(key=K1)])
    )
    assert [
        r["props"]["provenance_key"] for r in kernel_cost.emit(records)["benchmarks"]
    ] == sorted([K1, K2])


def test_a_torn_line_is_skipped_and_counted_rather_than_losing_the_file(tmp_path):
    # A process killed mid-append leaves a truncated last line.
    d = sidecars(tmp_path, p1=[rec(), rec(key=K2)])
    f = d / "kernel_cost.p1.jsonl"
    f.write_text(f.read_text()[:-20])
    records, counts = kernel_cost.read_dir(d)
    assert counts["skipped"] == 1
    assert list(records) == [K1]


@pytest.mark.parametrize(
    "bad",
    [
        {"provenance_key": "TOOSHORT"},
        {"provenance_key": "ABCDEFGHIJKLMNOP"},  # uppercase is not the key alphabet
        {"provenance_key": "abcdefghijklmno1"},  # 0, 1, 8, 9 are not base32 here
        {"cost_over": {"predicted_us": -1.0}},
        {"cost_over": {"macs": float("inf")}},
    ],
)
def test_an_unusable_record_is_rejected_by_validate_and_skipped_by_the_reader(
    bad, tmp_path
):
    r = rec(**bad)
    with pytest.raises(kernel_cost.KernelCostError):
        kernel_cost.validate(r, "x:1")
    with pytest.raises(kernel_cost.KernelCostError, match="no usable record"):
        kernel_cost.read_dir(sidecars(tmp_path, p1=[r]))


def test_an_empty_directory_is_an_error_not_an_empty_file(tmp_path):
    d = tmp_path / "none"
    d.mkdir()
    with pytest.raises(kernel_cost.KernelCostError, match="no kernel_cost"):
        kernel_cost.read_dir(d)


def test_the_file_is_what_the_benchmarks_bundle_check_accepts(tmp_path):
    records, _ = kernel_cost.read_dir(
        sidecars(tmp_path, p1=[rec(), rec(key=K2, reason="no_buffers", cost=False)])
    )
    out = kernel_cost.write(records, tmp_path / "out")
    assert offline.benchmark_entries(out) == json.loads(out.read_text())["benchmarks"]


def test_the_writer_lands_identity_in_benchmarks_and_the_rest_in_benchmark_runs(
    tmp_path,
):
    """The split the whole design rests on: a reader joins on props['provenance_key'], and the
    volatile fields must be run-level, where kernel_name is the raw_kernel_name slot."""
    records, _ = kernel_cost.read_dir(
        sidecars(tmp_path, p1=[rec(), rec(key=K2, reason="no_report", cost=False)])
    )
    c = DryRunClient()
    BenchmarkWriter.insert(
        c,
        "d",
        "torch-spyre",
        "r",
        bundle.generic_entries(kernel_cost.emit(records)["benchmarks"]),
        report_kind="benchmarks",
        source_file=kernel_cost.OUT_NAME,
    )
    ident = {b["name"]: b for b in c.rows[schema.BENCHMARKS.name]}
    runs = {r["benchmark_id"]: r for r in c.rows[schema.BENCHMARK_RUNS.name]}
    assert len(ident) == len(runs) == 2
    priced = ident[f"kernel/{K1}"]
    assert priced["props"] == {"record_type": "kernel_cost", "provenance_key": K1}
    row = runs[priced["benchmark_id"]]
    assert row["measurements"]["predicted_us"] == [12.5]
    assert row["props"]["kernel_name"] == "spyre_kernel_a"
    assert row["props"]["reason"] == "ok"
    unpriced = runs[ident[f"kernel/{K2}"]["benchmark_id"]]
    assert unpriced["measurements"] == {"priced": [0.0]}
    assert unpriced["props"]["reason"] == "no_report"


def test_writing_twice_refuses_rather_than_leaving_two_files_to_ingest(tmp_path):
    records, _ = kernel_cost.read_dir(sidecars(tmp_path, p1=[rec()]))
    kernel_cost.write(records, tmp_path / "out")
    with pytest.raises(kernel_cost.KernelCostError, match="--force"):
        kernel_cost.write(records, tmp_path / "out")
    assert kernel_cost.write(records, tmp_path / "out", force=True).exists()


def test_cli_reports_what_it_wrote(tmp_path, capsys):
    d = sidecars(tmp_path, p1=[rec()], p2=[rec(key=K2)])
    assert kernel_cost.main([str(d), "--out", str(tmp_path / "out")]) == 0
    got = json.loads(capsys.readouterr().out)
    assert (got["kernels"], got["files"], got["skipped"]) == (2, 2, 0)
    assert got["out"].endswith(kernel_cost.OUT_NAME)


def test_cli_fails_with_a_reason_on_an_unreadable_directory(tmp_path, capsys):
    assert (
        kernel_cost.main([str(tmp_path / "nope"), "--out", str(tmp_path / "out")]) == 2
    )
    assert "kernel_cost:" in capsys.readouterr().err
