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

"""spyre-perf-suite's Multi-AIU report XMLs: detected, parsed per card, and written to spyre_v2."""

import xml.etree.ElementTree as etree

import json

import pytest

from spyre_clickhouse_ingest import multi_aiu, results, schema
from spyre_clickhouse_ingest.identity import BenchmarkId

RUN = "1a6080e8-d061-547f-ab63-1af99b18ad0c"
# A Multi-AIU run must name its model; the helpers pass this one first, so a test's own --model wins.
DEFAULT_MODEL = "org/test-model"


def _case(name, ms, **tags):
    props = "".join(f'<property name="tag" value="{k}__{v}"/>' for k, v in tags.items())
    return (
        f'<testcase classname="spyre_perf_suite.benchmark" name="{name}" time="{ms}">'
        f"<properties>{props}</properties></testcase>"
    )


def _xml(suites_name, suite_name, cases, props=""):
    return (
        f'<?xml version="1.0" ?><testsuites name="{suites_name}">'
        f'<testsuite name="{suite_name}" tests="{len(cases)}" time="1.0"'
        ' timestamp="2026-11-10T11:12:59+00:00">'
        f"<properties>{props}</properties>{''.join(cases)}</testsuite></testsuites>"
    )


RANK_PROPS = (
    '<property name="card_rank" value="{r}"/>'
    '<property name="source_report" value="/host/path/report.txt"/>'
    '<property name="pid" value="41000"/><property name="workload_id" value="3"/>'
)


def _latency(rank):
    return _xml(
        "spyre-perf-suite",
        f"multi_aiu_decode_trace_rank_{rank}",
        [
            _case(
                f"summary_mean_rank_{rank}_ttft_torch_spyre_ms",
                1362.5 + rank,
                card_rank=rank, scope="summary_mean", metric="ttft_torch_spyre_ms",
            ),
            _case(
                f"step_rank_{rank}_itl_0001_n_flex",
                7,
                card_rank=rank, step="itl_0001", metric="n_flex",
            ),
        ],
        RANK_PROPS.format(r=rank),
    )  # fmt: skip


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


@pytest.fixture
def reports(tmp_path):
    return {
        "report_rank_0.xml": _write(tmp_path, "report_rank_0.xml", _latency(0)),
        "report_rank_1.xml": _write(tmp_path, "report_rank_1.xml", _latency(1)),
        "spyre_kernel_report_rank_0.xml": _write(
            tmp_path,
            "spyre_kernel_report_rank_0.xml",
            _xml(
                "spyre-kernel-suite",
                "spyre_kernel_rank_0",
                [
                    _case(
                        "kernel_rank_0_ttft_sdsc_softmax_fp16",
                        2.044,
                        card_rank=0,
                        step="ttft",
                        kernel="sdsc_softmax_fp16",
                    )
                ],
                RANK_PROPS.format(r=0),
            ),
        ),  # fmt: skip
        "cpu_kernel_report_rank_0.xml": _write(
            tmp_path,
            "cpu_kernel_report_rank_0.xml",
            _xml(
                "cpu-kernel-suite",
                "cpu_kernel_rank_0",
                [
                    _case(
                        "cpu_kernel_rank_0_ttft_aten__mm",
                        1.419,
                        card_rank=0,
                        step="ttft",
                        kernel="aten::mm",
                    )
                ],
                RANK_PROPS.format(r=0),
            ),
        ),  # fmt: skip
        "multi_aiu_summary.xml": _write(
            tmp_path,
            "multi_aiu_summary.xml",
            _xml(
                "spyre-multi-aiu-summary",
                "multi_aiu_4card_summary",
                [
                    _case(
                        "multi_card_mean_ttft_torch_spyre_ms_rank_0",
                        1362.5,
                        card_rank=0,
                        metric="ttft_torch_spyre_ms",
                    )
                ],
                '<property name="total_cards" value="4"/>',
            ),
        ),  # fmt: skip
    }


def _root(path):
    return etree.parse(str(path)).getroot()


def test_the_four_report_files_are_detected(reports):
    assert all(multi_aiu.is_multi_aiu_xml(_root(p)) for p in reports.values())


@pytest.mark.parametrize(
    "root",
    [
        # CI's own report.xml shares the suite name but has no card_rank
        '<testsuites name="spyre-perf-suite"><testsuite name="s">'
        '<testcase classname="spyre_perf_suite.benchmark" name="perf_add_wall_clock_ms_x" time="1"/>'
        "</testsuite></testsuites>",
        '<testsuites name="spyre-perf-suite"/>',
        '<testsuites><testsuite name="s"><testcase classname="T" name="t"/></testsuite></testsuites>',
    ],
)
def test_other_xml_is_not_taken(root):
    assert not multi_aiu.is_multi_aiu_xml(etree.fromstring(root))


def test_a_latency_report_is_one_benchmark_per_testcase_per_card(reports):
    mean, flex = multi_aiu.parse(reports["report_rank_1.xml"])
    assert (mean["name"], mean["backend"]) == (
        "multi_aiu/latency/summary_mean_ttft_torch_spyre_ms",
        "spyre",
    )
    assert mean["tags"] == [
        "card_rank__1", "metric__ttft_torch_spyre_ms", "scope__summary_mean",
    ]  # fmt: skip
    assert mean["measurements"] == {"duration_ms": [1363.5]}
    # a span count the generator carries in `time` is not a duration
    assert flex["measurements"] == {"n_flex": [7.0]}
    # host paths stay out of the run row; the trace facts go in
    assert mean["run_props"] == {
        "pid": "41000",
        "workload_id": "3",
        "num_cards": "1",
        "run_utc": "2026-11-10 11:12:59",
    }


def test_cpu_kernels_are_a_cpu_backend_and_spyre_kernels_a_spyre_one(reports):
    (cpu,) = multi_aiu.parse(reports["cpu_kernel_report_rank_0.xml"])
    (spyre,) = multi_aiu.parse(reports["spyre_kernel_report_rank_0.xml"])
    assert (cpu["backend"], cpu["props"]["kernel"]) == ("cpu", "aten::mm")
    assert (spyre["backend"], spyre["props"]["run_mode"]) == ("spyre", "spyre_kernel")


def test_each_card_is_its_own_benchmark(reports):
    def ids(name):
        return {
            e["name"]: BenchmarkId.derive("torch-spyre", e["name"], e["tags"], e["disc"], e["disc_keys"])
            for e in multi_aiu.parse(reports[name])
        }  # fmt: skip

    r0, r1 = ids("report_rank_0.xml"), ids("report_rank_1.xml")
    assert set(r0) == set(r1)
    assert all(r0[n] != r1[n] for n in r0)
    # and a re-ingest of the same card lands on the same ids
    assert ids("report_rank_0.xml") == r0


def test_the_run_size_comes_from_the_summary_and_is_part_of_every_benchmark(
    reports, tmp_path
):
    files = sorted(tmp_path.glob("*.xml"))
    assert multi_aiu.num_cards_of(files) == 4  # the summary's total_cards
    # a report read alone knows only its own card
    assert multi_aiu.num_cards_of([reports["report_rank_1.xml"]]) == 1

    four = multi_aiu.parse(reports["report_rank_1.xml"], 4)
    one = multi_aiu.parse(reports["report_rank_1.xml"], 1)
    assert {e["props"]["config_name"] for e in four} == {"4-card"}
    assert {e["props"]["num_cards"] for e in four} == {"4"}
    assert four[0]["run_props"]["num_cards"] == "4"

    def ident(e):
        return BenchmarkId.derive(
            "torch-spyre", e["name"], e["tags"], e["disc"], e["disc_keys"]
        )

    # card 1 of a 4-card run and of a 1-card run are not the same series
    assert all(ident(a) != ident(b) for a, b in zip(four, one))


def test_a_declared_card_count_beats_the_ranks_that_happen_to_be_present(tmp_path):
    # A strict producer writes `num_cards` on every rank file (from its `# cards: N, rank: R`
    # header), so a 4-card run with only rank 1 on disk is still a 4-card run, not a 1-card one.
    rank_1 = _write(
        tmp_path,
        "report_rank_1.xml",
        _xml(
            "spyre-perf-suite",
            "multi_aiu_decode_trace_rank_1",
            [_case("summary_mean_rank_1_ttft_torch_spyre_ms", 1363.5, card_rank=1)],
            RANK_PROPS.format(r=1) + '<property name="num_cards" value="4"/>',
        ),
    )
    assert multi_aiu.num_cards_of([rank_1]) == 4
    (entry,) = multi_aiu.parse(rank_1)
    assert (entry["props"]["config_name"], entry["props"]["num_cards"]) == (
        "4-card",
        "4",
    )


def test_the_model_is_read_from_the_xml_and_is_part_of_every_benchmark(tmp_path):
    rank_0 = _write(
        tmp_path,
        "report_rank_0.xml",
        _xml(
            "spyre-perf-suite",
            "multi_aiu_decode_trace_rank_0",
            [_case("summary_mean_rank_0_ttft_torch_spyre_ms", 1362.5, card_rank=0)],
            RANK_PROPS.format(r=0) + '<property name="model" value="org/m-8b"/>',
        ),
    )
    assert multi_aiu.model_of([rank_0]) == "org/m-8b"
    (entry,) = multi_aiu.parse(rank_0, 4)
    assert "model__org/m-8b" in entry["tags"]
    assert (entry["props"]["model"], entry["run_props"]["model"]) == ("org/m-8b",) * 2
    # a caller's model is only a fallback for a file that names none ...
    (other,) = multi_aiu.parse(rank_0, 4, "org/other")
    assert other["props"]["model"] == "org/other"

    def ident(e):
        return BenchmarkId.derive(
            "torch-spyre", e["name"], e["tags"], e["disc"], e["disc_keys"]
        )

    # ... and two models are two series
    assert ident(entry) != ident(other)


def test_no_model_anywhere_leaves_it_out(reports):
    assert multi_aiu.model_of(list(reports.values())) == ""
    entries = multi_aiu.parse(reports["report_rank_0.xml"])
    assert all("model" not in e["props"] for e in entries)
    assert not any(t.startswith("model__") for e in entries for t in e["tags"])


def test_a_report_with_no_timestamp_or_cards_still_parses(tmp_path):
    bare = _write(
        tmp_path,
        "bare.xml",
        '<testsuites name="spyre-kernel-suite"><testsuite name="k"><properties/>'
        '<testcase classname="c" name="kernel_x" time="1.5"/></testsuite></testsuites>',
    )
    (entry,) = multi_aiu.parse(bare)
    assert entry["props"]["config_name"] == ""
    assert entry["run_props"] == {}


class RecordingClient:
    """A v2 database with every table and column present; records what is inserted."""

    def __init__(self):
        self.rows = {}

    def command(self, sql, parameters=None):
        return 1

    def query(self, sql, parameters=None):
        columns = [(c,) for t in schema.Table.__subclasses__() for c in t.columns]
        if "system.columns" in sql:
            rows = columns
        elif "count()" in sql:
            seen = [
                r
                for r in self.rows.get("benchmark_runs", [])
                if r["props"].get("source_file") == (parameters or {}).get("sf")
            ]
            rows = [(len(seen),)]
        else:
            rows = []

        class R:
            result_rows = rows

        return R()

    def insert(self, table, rows, column_names=None, database=None, **_):
        self.rows.setdefault(table, []).extend(dict(zip(column_names, r)) for r in rows)


def _ingest(monkeypatch, where, *extra):
    ch = RecordingClient()
    monkeypatch.setenv("CLICKHOUSE_HOST", "ch.invalid")
    monkeypatch.setenv("CLICKHOUSE_DB_V2", "spyre_v2")
    monkeypatch.setattr(results, "get_client", lambda: ch)
    argv = ["--schema", "v2", "--strict", "--run-id", RUN, "--trigger-type", "perf",
            "--arch", "x86_64", "--model", DEFAULT_MODEL, *extra]  # fmt: skip
    results.main(argv + ["--xml-dir" if where.is_dir() else "--xml-file", str(where)])
    return ch


def test_results_ingests_multi_aiu_xml_instead_of_parsing_zero_records(
    monkeypatch, reports, capsys
):
    # --trigger-type perf exits non-zero when a perf XML yields no records; it must not here.
    ch = _ingest(monkeypatch, reports["report_rank_0.xml"])
    out = capsys.readouterr().out
    assert "Detected: multi-AIU report XML" in out
    runs = ch.rows["benchmark_runs"]
    assert len(runs) == 2
    assert {r["props"]["report_kind"] for r in runs} == {multi_aiu.REPORT_KIND}
    assert {r["props"]["source_file"] for r in runs} == {"report_rank_0.xml"}
    assert {"duration_ms", "n_flex"} == {k for r in runs for k in r["measurements"]}
    assert len(ch.rows["benchmarks"]) == 2


def test_every_report_file_of_one_run_lands_under_one_run_id(
    monkeypatch, reports, tmp_path
):
    ch = _ingest(monkeypatch, tmp_path)
    runs = ch.rows["benchmark_runs"]
    assert len(runs) == 7  # 2 + 2 latency, 1 + 1 kernel, 1 summary
    assert len({r["run_id"] for r in runs}) == 1
    assert {r["backend"] for r in runs} == {"spyre", "cpu"}


def test_results_model_flag_names_the_model_when_the_xml_does_not(
    monkeypatch, reports, tmp_path
):
    ch = _ingest(monkeypatch, tmp_path, "--model", "org/m-8b")
    runs = ch.rows["benchmark_runs"]
    assert {r["props"]["model"] for r in runs} == {"org/m-8b"}


def test_a_model_the_xml_declares_beats_the_model_flag(monkeypatch, tmp_path):
    _write(
        tmp_path,
        "report_rank_0.xml",
        _xml(
            "spyre-perf-suite",
            "multi_aiu_decode_trace_rank_0",
            [_case("summary_mean_rank_0_ttft_torch_spyre_ms", 1362.5, card_rank=0)],
            RANK_PROPS.format(r=0) + '<property name="model" value="org/declared"/>',
        ),
    )
    ch = _ingest(monkeypatch, tmp_path, "--model", "org/flag")
    assert {r["props"]["model"] for r in ch.rows["benchmark_runs"]} == {"org/declared"}


def test_the_workload_description_is_kept_as_run_props_not_identity(
    monkeypatch, reports, tmp_path
):
    wl = tmp_path / "RUN.json"
    wl.write_text(json.dumps({
        "model": "org/m-8b", "num_cards": 4, "decode_steps": 8, "prompt": "The capital of France is",
        "versions": {"torch": "2.14.1", "torch-spyre": "0.6.0"}, "empty": "", "dtype": "float16",
        "spyre_perf_suite": {"commit": "a5cbc21", "uncommitted_files": 1},
    }))  # fmt: skip
    plain = _ingest(monkeypatch, tmp_path)
    described = _ingest(monkeypatch, tmp_path, "--workload-json", str(wl))
    props = described.rows["benchmark_runs"][0]["props"]
    assert props["workload.decode_steps"] == "8"
    assert props["workload.prompt"] == "The capital of France is"
    assert props["workload.versions.torch-spyre"] == "0.6.0"
    assert props["workload.spyre_perf_suite.commit"] == "a5cbc21"
    assert "workload.empty" not in props
    # the same benchmarks: a description never changes what a benchmark is
    ids = lambda ch: sorted(r["benchmark_id"] for r in ch.rows["benchmarks"])  # noqa: E731
    assert ids(plain) == ids(described)


def test_a_dry_run_writes_nothing(monkeypatch, reports, capsys):
    ch = _ingest(monkeypatch, reports["report_rank_0.xml"], "--dry-run")
    assert ch.rows == {}
    assert "row(s) -> spyre_v2.benchmark_runs" in capsys.readouterr().out


def _layers(rank, flex, rt, hw):
    """A latency report with the three device layers set to the given values."""
    cases = [
        _case(
            f"summary_mean_rank_{rank}_ttft_torch_spyre_ms",
            7636.95,
            card_rank=rank,
            scope="summary_mean",
            metric="ttft_torch_spyre_ms",
        ),  # fmt: skip
    ]
    for layer, ms in (("flex_rt", flex), ("aiu_rt", rt), ("aiu_hw", hw)):
        cases.append(
            _case(
                f"summary_mean_rank_{rank}_ttft_{layer}_ms",
                ms,
                card_rank=rank,
                scope="summary_mean",
                metric=f"ttft_{layer}_ms",
            )  # fmt: skip
        )
        cases.append(
            _case(
                f"step_rank_{rank}_ttft_{layer}_ms",
                ms,
                card_rank=rank,
                step="ttft",
                metric=f"{layer}_ms",
            )  # fmt: skip
        )
    return _xml(
        "spyre-perf-suite",
        f"multi_aiu_decode_trace_rank_{rank}",
        cases,
        RANK_PROPS.format(r=rank),
    )


@pytest.mark.parametrize(
    "layers, lacks",
    [
        ((0, 0, 0), True),  # no flexRoundTrip / aiuRoundtrip spans in the trace
        ((12.5, 10.25, 8.0), False),
        ((0, 0, 8.0), False),  # one layer measured is enough to trust the others' zeros
    ],
)
def test_all_zero_device_layers_mean_the_layers_were_not_measured(
    tmp_path, layers, lacks
):
    path = _write(tmp_path, "report_rank_0.xml", _layers(0, *layers))
    assert multi_aiu.lacks_device_spans(multi_aiu.parse(path)) is lacks


def test_a_report_with_no_device_layer_says_nothing_about_them(reports):
    # kernel reports and the summary have no flex_rt / aiu_rt / aiu_hw to be zero
    for name in ("spyre_kernel_report_rank_0.xml", "cpu_kernel_report_rank_0.xml"):
        assert not multi_aiu.lacks_device_spans(multi_aiu.parse(reports[name]))
    assert not multi_aiu.lacks_device_spans([])


def test_n_flex_is_not_a_device_layer(tmp_path):
    # n_flex counts spans and is 0 whenever there are none; it must not decide on its own
    path = _write(
        tmp_path,
        "report_rank_0.xml",
        _xml(
            "spyre-perf-suite",
            "multi_aiu_decode_trace_rank_0",
            [_case("step_rank_0_itl_0001_n_flex", 0, card_rank=0, step="itl_0001", metric="n_flex")],
            RANK_PROPS.format(r=0),
        ),
    )  # fmt: skip
    assert not multi_aiu.lacks_device_spans(multi_aiu.parse(path))


class _Verdicts:
    """results.insert_artifact_result and ensure, recording the verdicts written."""

    def __init__(self, monkeypatch):
        from types import SimpleNamespace

        self.written = []
        monkeypatch.setattr(
            results,
            "ensure",
            lambda *a, **kw: SimpleNamespace(
                dry_run=False,
                identity=SimpleNamespace(
                    artifact_id="81051064-eb94-5a50-a4bd-8445065e2d5d"
                ),
            ),
        )
        monkeypatch.setattr(
            results,
            "insert_artifact_result",
            lambda *a, **kw: self.written.append(kw) or True,
        )


def _ingest_with_artifact(monkeypatch, where):
    verdicts = _Verdicts(monkeypatch)
    _ingest(
        monkeypatch, where,
        "--artifact", "id:81051064-eb94-5a50-a4bd-8445065e2d5d",
        "--jenkins-run-key", "local#1", "--registry", "off",
    )  # fmt: skip
    return verdicts.written


def test_a_run_without_device_spans_is_not_recorded_as_passed(monkeypatch, tmp_path):
    _write(tmp_path, "report_rank_0.xml", _layers(0, 0, 0, 0))
    (verdict,) = _ingest_with_artifact(monkeypatch, tmp_path)
    assert (verdict["test_type"], verdict["state"]) == ("perf", "error")
    assert verdict["props"]["failure_reason"] == "infra_env"
    assert verdict["props"]["failure_subreason"] == "no_device_spans"
    assert "report_rank_0.xml" in verdict["props"]["failure_detail"]
    assert "flexRoundTrip" in verdict["props"]["failure_detail"]


def test_a_run_with_device_spans_is_recorded_as_passed(monkeypatch, tmp_path):
    _write(tmp_path, "report_rank_0.xml", _layers(0, 12.5, 10.25, 8.0))
    (verdict,) = _ingest_with_artifact(monkeypatch, tmp_path)
    assert (verdict["state"], "failure_reason" in verdict["props"]) == ("passed", False)


def test_one_card_missing_its_spans_fails_the_whole_run(monkeypatch, tmp_path):
    # the verdict is the run's, so a card with spans does not hide one without
    _write(tmp_path, "report_rank_0.xml", _layers(0, 12.5, 10.25, 8.0))
    _write(tmp_path, "report_rank_1.xml", _layers(1, 0, 0, 0))
    (verdict,) = _ingest_with_artifact(monkeypatch, tmp_path)
    assert verdict["state"] == "error"
    assert "report_rank_1.xml" in verdict["props"]["failure_detail"]


def test_the_leg_state_reads_an_incomplete_run_as_error():
    assert results._leg_state(0, 8) == "passed"
    assert results._leg_state(0, 8, "why") == "error"
    assert results._leg_state(0, 0) == "error"
    assert results._leg_state(2, 8) == "failed"


# ── The multi-AIU branch follows the kernel branch's guards ────────────────────────────────────


def _purpose_rows(ch):
    return [r["props"].get("run.purpose") for r in ch.rows.get("benchmark_runs", [])]


def test_a_purpose_is_recorded_on_every_multi_aiu_row(monkeypatch, tmp_path, reports):
    # Was: the 7 rows were written without it, then the run exited 2 "no perf row was written".
    ch = _ingest(monkeypatch, tmp_path, "--purpose", "nightly")
    assert len(ch.rows["benchmark_runs"]) == 7
    assert set(_purpose_rows(ch)) == {"nightly"}


def test_a_purpose_never_changes_a_multi_aiu_benchmark_id(
    monkeypatch, tmp_path, reports
):
    plain = _ingest(monkeypatch, tmp_path)
    tagged = _ingest(monkeypatch, tmp_path, "--purpose", "nightly")
    ids = lambda ch: sorted(r["benchmark_id"] for r in ch.rows["benchmarks"])  # noqa: E731
    assert ids(plain) == ids(tagged)


def test_an_already_ingested_multi_aiu_report_warns_that_the_purpose_was_not_recorded(
    monkeypatch, reports, capsys
):
    # the same file twice: the second pass is a dedup skip, which must say so, not exit 2
    first = reports["report_rank_0.xml"]
    ch = RecordingClient()
    monkeypatch.setenv("CLICKHOUSE_HOST", "ch.invalid")
    monkeypatch.setenv("CLICKHOUSE_DB_V2", "spyre_v2")
    monkeypatch.setattr(results, "get_client", lambda: ch)
    argv = ["--schema", "v2", "--run-id", RUN, "--trigger-type", "perf", "--arch", "x86_64",
            "--purpose", "nightly", "--xml-file", str(first)]  # fmt: skip
    results.main(argv)
    capsys.readouterr()
    results.main(argv)
    err = capsys.readouterr().err
    assert "not recorded for this file" in err and "already ingested" in err
    assert len(ch.rows["benchmark_runs"]) == 2


def test_a_purpose_without_the_v2_tables_is_refused_for_multi_aiu_input(
    monkeypatch, reports, capsys
):
    monkeypatch.setenv("CLICKHOUSE_HOST", "ch.invalid")
    monkeypatch.delenv("CLICKHOUSE_DB_V2", raising=False)
    monkeypatch.setattr(results, "get_client", lambda: RecordingClient())
    with pytest.raises(SystemExit) as err:
        results.main(["--schema", "v2", "--run-id", RUN, "--trigger-type", "perf", "--arch", "x86_64",
                      "--purpose", "nightly", "--xml-file", str(reports["report_rank_0.xml"])])  # fmt: skip
    assert err.value.code == 2
    assert "--purpose cannot be recorded" in capsys.readouterr().err


def test_the_model_list_reaches_every_multi_aiu_row(monkeypatch, tmp_path, reports):
    lst = tmp_path / "list.json"
    lst.write_text(
        json.dumps(
            {"name": "perf.yaml", "commit": "abc1234", "models": ["a/m1", "b/m2"]}
        )
    )
    ch = _ingest(monkeypatch, tmp_path, "--model-list-json", str(lst))
    runs = ch.rows["benchmark_runs"]
    assert len(runs) == 7
    for r in runs:
        assert r["props"]["model_list.name"] == "perf.yaml"
        assert r["props"]["model_list.commit"] == "abc1234"
        assert r["props"]["model_list.models"] == "a/m1, b/m2"
    # a list describes the run, it is not part of what a benchmark is
    plain = _ingest(monkeypatch, tmp_path)
    ids = lambda c: sorted(r["benchmark_id"] for r in c.rows["benchmarks"])  # noqa: E731
    assert ids(plain) == ids(ch)


class _FailingWrites(RecordingClient):
    """A v2 database whose INSERTs into the named table fail (or park) for chosen source files."""

    def __init__(self, fail_for, error):
        super().__init__()
        self.fail_for, self.error = fail_for, error

    def insert(self, table, rows, column_names=None, database=None, **kw):
        if table == "benchmark_runs":
            files = {
                dict(zip(column_names, r))["props"].get("source_file") for r in rows
            }
            if files & self.fail_for:
                raise self.error
        super().insert(table, rows, column_names, database, **kw)


def _ingest_into(monkeypatch, ch, where, *extra, strict=True):
    monkeypatch.setenv("CLICKHOUSE_HOST", "ch.invalid")
    monkeypatch.setenv("CLICKHOUSE_DB_V2", "spyre_v2")
    monkeypatch.setattr(results, "get_client", lambda: ch)
    argv = ["--schema", "v2", "--run-id", RUN, "--trigger-type", "perf", "--arch", "x86_64", "--model", DEFAULT_MODEL, *extra]  # fmt: skip
    if strict:
        argv.append("--strict")
    results.main(argv + ["--xml-dir", str(where)])


def test_a_write_error_on_one_file_does_not_lose_the_others(
    monkeypatch, tmp_path, reports, capsys
):
    # Was: the exception aborted main(), so the remaining files and the verdict were never written.
    ch = _FailingWrites({"report_rank_0.xml"}, RuntimeError("boom"))
    with pytest.raises(SystemExit) as err:
        _ingest_into(monkeypatch, ch, tmp_path)
    assert err.value.code == 1  # --strict: the run is not clean...
    out = capsys.readouterr()
    assert "v2 write failed" in out.err
    assert "report_rank_0.xml" in out.out  # ...and the summary names the file
    stored = {r["props"]["source_file"] for r in ch.rows["benchmark_runs"]}
    assert "report_rank_0.xml" not in stored
    assert {"report_rank_1.xml", "multi_aiu_summary.xml"} <= stored


def test_a_write_error_passes_with_a_warning_when_strict_is_off(
    monkeypatch, tmp_path, reports, capsys
):
    ch = _FailingWrites({"report_rank_0.xml"}, RuntimeError("boom"))
    _ingest_into(monkeypatch, ch, tmp_path, strict=False)
    out = capsys.readouterr().out
    assert "::warning title=ClickHouse::v2 write failed for 1 file(s)" in out


def test_parked_rows_are_reported_and_the_rest_of_the_run_lands(
    monkeypatch, tmp_path, reports, capsys
):
    from spyre_clickhouse_ingest.batching import BatchParked

    # The writer raises BatchParked itself once a batch is spooled (a client error is wrapped in
    # BatchFailed on the way), so it is simulated at insert_benchmarks.
    real = results.insert_benchmarks

    def parking(client, db, component, run_id, entries, **kw):
        if kw.get("source_file") == "report_rank_1.xml":
            raise BatchParked("spooled", 0, 2)
        return real(client, db, component, run_id, entries, **kw)

    monkeypatch.setattr(results, "insert_benchmarks", parking)
    ch = RecordingClient()
    _ingest_into(monkeypatch, ch, tmp_path, strict=False)
    cap = capsys.readouterr()
    assert "v2 rows parked" in cap.err
    assert "v2 rows PARKED for 1 file(s): report_rank_1.xml" in cap.out
    assert "report_rank_0.xml" in {
        r["props"]["source_file"] for r in ch.rows["benchmark_runs"]
    }


def test_a_failed_write_is_a_purpose_skip_not_a_silent_drop(
    monkeypatch, tmp_path, reports, capsys
):
    # one file fails, the others land: the run is not refused, and the failed file is named
    ch = _FailingWrites({"report_rank_0.xml"}, RuntimeError("boom"))
    _ingest_into(monkeypatch, ch, tmp_path, "--purpose", "nightly", strict=False)
    err = capsys.readouterr().err
    assert "--purpose nightly not recorded for this file: its v2 write failed" in err
    assert set(_purpose_rows(ch)) == {"nightly"}


def test_a_file_that_parses_to_nothing_still_trips_the_perf_zero_guard(
    monkeypatch, tmp_path, capsys
):
    # Was: benchmark_xmls was never counted for multi-AIU, so 0 records passed as "no benchmark XML expected".
    _write(tmp_path, "report_rank_0.xml", _xml("spyre-perf-suite", "multi_aiu_decode_trace_rank_0", [],
                                                RANK_PROPS.format(r=0)))  # fmt: skip
    with pytest.raises(SystemExit) as err:
        _ingest(monkeypatch, tmp_path, "--trigger-type", "perf")
    assert err.value.code == 1
    assert "parsed 0 benchmark records" in capsys.readouterr().err


def test_incomplete_v2_tables_fail_a_strict_multi_aiu_ingest(
    monkeypatch, tmp_path, reports, capsys
):
    # Was: a warning only, so --strict passed with nothing written.
    class NoTables(RecordingClient):
        def command(self, sql, parameters=None):
            return 0  # EXISTS TABLE -> false

        def query(self, sql, parameters=None):
            class R:
                result_rows = []

            return R()

    ch = NoTables()
    with pytest.raises(SystemExit) as err:
        _ingest_into(monkeypatch, ch, tmp_path)
    assert err.value.code == 1
    assert (
        "not written: the spyre_v2 benchmark tables are absent"
        in capsys.readouterr().err
    )
    assert ch.rows == {}


def test_a_retry_with_no_ci_coordinate_is_the_same_run(monkeypatch, tmp_path, reports):
    # Was: a new uuid4 per ingest, so a retry wrote the whole run a second time under a new run_id.
    first = _ingest(monkeypatch, tmp_path)
    again = _ingest(monkeypatch, tmp_path)
    assert {r["run_id"] for r in again.rows["benchmark_runs"]} == {
        r["run_id"] for r in first.rows["benchmark_runs"]
    }


def test_the_run_key_is_stable_across_file_order(reports):
    paths = list(reports.values())
    assert multi_aiu.run_key(paths, 2, "m") == multi_aiu.run_key(
        list(reversed(paths)), 2, "m"
    )


def test_runs_with_the_same_stamp_but_other_traces_are_other_runs(tmp_path):
    # Was: the key was the summary's timestamp, so two runs stamped alike merged.
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    one = _write(a, "report_rank_0.xml", _latency(0))
    two = _write(
        b,
        "report_rank_0.xml",
        _latency(0).replace('name="pid" value="41000"', 'name="pid" value="41001"'),
    )
    assert multi_aiu.run_key([one], 2, "m") != multi_aiu.run_key([two], 2, "m")


def test_the_card_count_and_the_model_are_part_of_the_run_key(reports):
    paths = list(reports.values())
    base = multi_aiu.run_key(paths, 2, "m")
    assert multi_aiu.run_key(paths, 4, "m") != base
    assert multi_aiu.run_key(paths, 2, "other") != base


def test_a_subset_of_a_runs_files_is_another_run(reports):
    # Documented: the derived key covers the files it is given.
    paths = list(reports.values())
    assert multi_aiu.run_key(paths[:1], 2, "m") != multi_aiu.run_key(paths, 2, "m")


def test_a_different_run_gets_a_different_key(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    one = _write(a, "report_rank_0.xml", _latency(0))
    two = _write(
        b,
        "report_rank_0.xml",
        _latency(0).replace("2026-11-10T11:12:59", "2026-11-11T08:00:00"),
    )
    assert multi_aiu.run_key([one]) != multi_aiu.run_key([two])


def test_files_with_no_timestamp_have_no_stable_key_and_still_ingest(tmp_path):
    bare = _write(
        tmp_path,
        "report_rank_0.xml",
        _latency(0).replace(' timestamp="2026-11-10T11:12:59+00:00"', ""),
    )
    assert multi_aiu.run_key([bare]).isdigit()


def test_a_report_with_no_timestamp_is_not_dated_by_the_ingest_clock(
    monkeypatch, tmp_path
):
    # the kernel/benchmark XML fall back to now() for created_at; that is not the measurement's date
    stampless = (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        '<testcase classname="op_benchmark" name="perf_op-alpha_wall_clock_ms_1_8" time="1.0"/></testsuite></testsuites>'
    )
    dated = stampless.replace('name="s"', 'name="s" timestamp="2026-01-01T00:00:00Z"')
    for text, expected in ((stampless, False), (dated, True)):
        for p in tmp_path.glob("*.xml"):
            p.unlink()
        (tmp_path / "r.xml").write_text(text)
        ch = _ingest(monkeypatch, tmp_path)
        (row,) = ch.rows["benchmark_runs"]
        assert ("run_utc" in row["props"]) is expected


@pytest.mark.parametrize("payload", ["[1, 2]", '"text"', "7", "null"])
def test_a_workload_json_that_is_not_an_object_is_refused_before_anything_is_written(
    monkeypatch, tmp_path, reports, payload
):
    wl = tmp_path / "RUN.json"
    wl.write_text(payload)
    ch = RecordingClient()
    with pytest.raises(SystemExit) as err:
        _ingest_into(monkeypatch, ch, tmp_path, "--workload-json", str(wl))
    assert "needs a JSON object" in str(err.value)
    assert ch.rows == {}


# ── PR #6749 review (Ashok, 2026-12-07) ────────────────────────────────────────────────────────


def _ingest_without_a_model(monkeypatch, ch, where, *extra, strict=True):
    monkeypatch.setenv("CLICKHOUSE_HOST", "ch.invalid")
    monkeypatch.setenv("CLICKHOUSE_DB_V2", "spyre_v2")
    monkeypatch.setattr(results, "get_client", lambda: ch)
    argv = ["--schema", "v2", "--run-id", RUN, "--trigger-type", "perf", "--arch", "x86_64", *extra]  # fmt: skip
    if strict:
        argv.append("--strict")
    results.main(argv + ["--xml-dir", str(where)])


# item 2: one unparseable XML must not abort the ingest


def test_the_helpers_skip_a_file_that_is_not_well_formed(tmp_path, reports):
    junk = _write(tmp_path, "junk.xml", "<testsuites><testsuite")
    paths = [junk, *reports.values()]
    assert multi_aiu.read_root(junk) is None
    assert junk not in multi_aiu.multi_aiu_files(paths)
    assert multi_aiu.num_cards_of(paths) == 4
    assert multi_aiu.model_of(paths) == ""
    assert multi_aiu.run_key(paths, 4, "m") == multi_aiu.run_key(
        list(reports.values()), 4, "m"
    )
    assert multi_aiu.run_conflicts(paths) == []


def test_a_truncated_xml_in_the_directory_loses_nothing_else(
    monkeypatch, tmp_path, reports, capsys
):
    _write(tmp_path, "truncated.xml", _latency(1)[:80])
    ch = RecordingClient()
    with pytest.raises(SystemExit) as err:
        _ingest_into(monkeypatch, ch, tmp_path)  # --strict
    assert err.value.code == 1  # not a clean run...
    cap = capsys.readouterr()
    assert "truncated.xml is not well-formed XML" in cap.err
    assert "not well-formed XML and were skipped: truncated.xml" in cap.out
    assert len(ch.rows["benchmark_runs"]) == 7  # ...but every good file was written


def test_a_truncated_xml_is_a_warning_when_strict_is_off(
    monkeypatch, tmp_path, reports, capsys
):
    _write(tmp_path, "truncated.xml", "not xml at all")
    ch = RecordingClient()
    _ingest_into(monkeypatch, ch, tmp_path, strict=False)
    assert len(ch.rows["benchmark_runs"]) == 7
    assert "::warning title=ClickHouse::1 file(s) are not well-formed XML" in (
        capsys.readouterr().out
    )


def test_a_directory_of_only_unreadable_xml_still_trips_the_perf_zero_guard(
    monkeypatch, tmp_path
):
    _write(tmp_path, "truncated.xml", "<oops")
    ch = RecordingClient()
    with pytest.raises(SystemExit) as err:
        _ingest_into(monkeypatch, ch, tmp_path, strict=False)
    assert err.value.code == 1
    assert ch.rows == {}


# item 3: a Multi-AIU run with no model must not get ids without one


def test_a_run_naming_no_model_is_refused_under_strict_and_nothing_is_written(
    monkeypatch, tmp_path, reports, capsys
):
    ch = RecordingClient()
    with pytest.raises(SystemExit) as err:
        _ingest_without_a_model(monkeypatch, ch, tmp_path)
    assert err.value.code == 2
    assert "names no model" in capsys.readouterr().err
    assert ch.rows == {}


def test_a_run_naming_no_model_is_a_warning_when_strict_is_off(
    monkeypatch, tmp_path, reports, capsys
):
    ch = RecordingClient()
    _ingest_without_a_model(monkeypatch, ch, tmp_path, strict=False)
    cap = capsys.readouterr()
    assert "names no model" in cap.err
    assert "::warning title=ClickHouse::multi-AIU run has no model" in cap.out
    assert all("model" not in r["props"] for r in ch.rows["benchmark_runs"])


def test_a_model_the_reports_declare_needs_no_flag(monkeypatch, tmp_path):
    declared = RANK_PROPS.format(r=0) + '<property name="model" value="org/declared"/>'
    _write(
        tmp_path,
        "report_rank_0.xml",
        _latency(0).replace(RANK_PROPS.format(r=0), declared),
    )
    ch = RecordingClient()
    _ingest_without_a_model(monkeypatch, ch, tmp_path)
    assert {r["props"]["model"] for r in ch.rows["benchmark_runs"]} == {"org/declared"}


# item 4: a failed case is 'failed' even when the device layers are also missing


def test_the_leg_state_does_not_let_incomplete_hide_a_failure():
    assert results._leg_state(2, 8, "why") == "failed"
    assert results._leg_state(0, 8, "why") == "error"  # unchanged
    assert results._leg_state(0, 0, "why") == "error"  # unchanged
    assert results._leg_state(0, 8) == "passed"  # unchanged


def test_a_failed_leg_still_says_what_was_incomplete():
    acc = {
        "failed": 2,
        "total": 8,
        "incomplete": "r.xml: no spans",
        "first_failure": "x",
    }
    props = results._leg_failure("failed", acc, {})
    assert props["failure_reason"] == "test_failure"
    assert "2 of 8 failed" in props["failure_detail"]
    assert "also incomplete: r.xml: no spans" in props["failure_detail"]


def test_every_file_without_spans_is_named_not_only_the_last(monkeypatch, tmp_path):
    for rank in (0, 1):
        _write(tmp_path, f"report_rank_{rank}.xml", _layers(rank, 0, 0, 0))
    (verdict,) = _ingest_with_artifact(monkeypatch, tmp_path)
    detail = verdict["props"]["failure_detail"]
    assert "report_rank_0.xml" in detail and "report_rank_1.xml" in detail


# item 5: several runs in one directory are refused, not merged


def test_a_directory_of_two_runs_with_other_card_counts_is_refused(
    monkeypatch, tmp_path, reports, capsys
):
    other = _xml(
        "spyre-multi-aiu-summary",
        "multi_aiu_2card_summary",
        [_case("multi_card_mean_ttft_torch_spyre_ms_rank_0", 900.0, card_rank=0)],
        '<property name="total_cards" value="2"/>',
    )
    _write(tmp_path, "second_run_summary.xml", other)
    ch = RecordingClient()
    with pytest.raises(SystemExit) as err:
        _ingest_into(monkeypatch, ch, tmp_path)
    assert err.value.code == 2
    msg = capsys.readouterr().err
    assert "not one run" in msg and "different card counts" in msg
    assert "4 in multi_aiu_summary.xml" in msg and "2 in second_run_summary.xml" in msg
    assert ch.rows == {}  # refused before anything was written


def test_the_same_card_reported_in_two_files_is_refused(
    monkeypatch, tmp_path, reports, capsys
):
    # a second report_rank_0.xml (here from another directory's run) would be dropped as
    # "already ingested" and its numbers lost
    _write(tmp_path, "report_rank_0_again.xml", _latency(0))
    ch = RecordingClient()
    with pytest.raises(SystemExit) as err:
        _ingest_into(monkeypatch, ch, tmp_path)
    assert err.value.code == 2
    assert "card 0 has a spyre-perf-suite report in more than one file" in (
        capsys.readouterr().err
    )
    assert ch.rows == {}


def test_two_summaries_are_two_runs(tmp_path, reports):
    summary = reports["multi_aiu_summary.xml"].read_text()
    _write(tmp_path, "multi_aiu_summary_2.xml", summary)
    problems = multi_aiu.run_conflicts(
        [*reports.values(), tmp_path / "multi_aiu_summary_2.xml"]
    )
    assert any("more than one summary file" in p for p in problems)


def test_one_whole_run_is_not_a_conflict(reports):
    assert multi_aiu.run_conflicts(list(reports.values())) == []


def test_an_explicit_run_id_keeps_two_runs_of_one_size_apart(monkeypatch, tmp_path):
    # The case the content check cannot see: two runs of the same size, one file per card. The
    # producer's answer is one directory per run, each ingested under its own --run-id.
    other_id = "2b7091f9-e172-5c8e-bc7d-2be29cc19e2d"
    runs = {}
    for label, run_id in (("a", RUN), ("b", other_id)):
        where = tmp_path / label
        where.mkdir()
        for rank in (0, 1):
            _write(where, f"report_rank_{rank}.xml", _latency(rank))
        # the argparse default is the last --run-id given, so this one wins over _ingest's RUN
        runs[label] = _ingest(monkeypatch, where, "--run-id", run_id)
    ids = {
        label: {r["run_id"] for r in ch.rows["benchmark_runs"]}
        for label, ch in runs.items()
    }
    assert ids["a"] == {RUN} and ids["b"] == {other_id}


def test_a_refusal_comes_before_any_connection(monkeypatch, tmp_path, reports):
    _write(tmp_path, "report_rank_0_again.xml", _latency(0))

    def no_connection():
        raise AssertionError("connected before refusing")

    monkeypatch.setenv("CLICKHOUSE_HOST", "ch.invalid")
    monkeypatch.setattr(results, "get_client", no_connection)
    with pytest.raises(SystemExit) as err:
        results.main(["--schema", "v2", "--xml-dir", str(tmp_path), "--model", "m"])
    assert err.value.code == 2


# ── Ashok's smaller follow-ups ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "stamp, expected",
    [
        ("2026-11-10T11:12:59+00:00", "2026-11-10 11:12:59"),
        ("2026-11-10T13:12:59+02:00", "2026-11-10 11:12:59"),
        (
            "2026-11-10T11:12:59",
            "",
        ),  # no offset: the zone is not known, so not dated by a guess
        ("not a date", ""),
        ("", ""),
    ],
)
def test_a_timestamp_with_no_offset_is_not_given_a_run_utc(stamp, expected):
    # results._bench_entries writes no run_utc for a naive stamp; this reader now agrees
    assert multi_aiu._utc(stamp) == expected


def test_a_run_whose_stamp_has_no_offset_has_no_run_utc(tmp_path):
    naive = _write(
        tmp_path,
        "report_rank_0.xml",
        _latency(0).replace("2026-11-10T11:12:59+00:00", "2026-11-10T11:12:59"),
    )
    entries = multi_aiu.parse(naive, 2, "m")
    assert entries and all("run_utc" not in e["run_props"] for e in entries)


def test_each_file_is_parsed_once_however_many_helpers_read_it(
    monkeypatch, tmp_path, reports
):
    calls = []
    real = multi_aiu.etree.parse
    monkeypatch.setattr(
        multi_aiu.etree,
        "parse",
        lambda p, *a, **k: calls.append(str(p)) or real(p, *a, **k),
    )
    multi_aiu._parsed.cache_clear()
    paths = list(reports.values())
    multi_aiu.multi_aiu_files(paths)
    multi_aiu.run_conflicts(paths)
    multi_aiu.num_cards_of(paths)
    multi_aiu.model_of(paths)
    multi_aiu.run_key(paths, 4, "m")
    for p in paths:
        multi_aiu.parse(p, 4, "m")
    assert sorted(calls) == sorted(str(p) for p in paths)


def test_a_file_that_changes_is_read_again(tmp_path):
    path = _write(tmp_path, "report_rank_0.xml", _latency(0))
    assert multi_aiu.read_root(path) is not None
    path.write_text("<truncated")
    assert multi_aiu.read_root(path) is None


def test_parse_of_an_unreadable_file_is_empty_not_an_error(tmp_path):
    assert multi_aiu.parse(_write(tmp_path, "junk.xml", "<oops")) == []
