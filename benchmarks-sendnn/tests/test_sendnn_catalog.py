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

"""The sendnn catalog measures the same benchmarks, on the other backend.

Worth asserting rather than eyeballing: the comparison joins the two stacks on
(component, benchmark_id, arch, metric), so a drifted id fails nothing anywhere
-- the rows just land on their own identity and the comparison returns nothing.
These tests make that loud.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NEW = ROOT / "benchmarks"
OLD = ROOT / "benchmarks-sendnn"
pytest.importorskip("spyre_bench")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def central():
    """The shared catalog the engine ships; both Projects name it."""
    out = subprocess.run(
        [sys.executable, "-m", "spyre_bench", "catalogs", "--path", "llm"],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return out.stdout.strip()


def catalog(path):
    from spyre_bench import engine

    cat = engine.Catalog([str(path)], [], [central()])
    assert not cat.errors, f"{path.name}: {cat.errors}"
    return cat


@pytest.fixture(scope="module")
def old():
    return catalog(OLD)


@pytest.fixture(scope="module")
def new():
    return catalog(NEW)


def ids_of(cat, suite):
    """{case name: stored benchmark_id}, or skip without the ingest."""
    from spyre_bench import ingest_adapter

    if not ingest_adapter.available():
        pytest.skip(
            "spyre-clickhouse-ingest is not installed; the stored ids cannot be derived"
        )
    return {
        c["name"]: cat.ids(c)["benchmark_id"] for c in cat.cases if c["suite"] == suite
    }


def test_ops_cases_match_the_new_stack(old, new):
    """Both catalogs expand to the same cases, so each has a counterpart."""
    assert ids_of(old, "ops").keys() == ids_of(new, "ops").keys()


def test_stored_ids_are_identical(old, new):
    """The point of the arrangement: one identity, two backends.

    `component` and the six discriminators hold it true; change either and
    this fails, which is the intent.
    """
    assert ids_of(old, "ops") == ids_of(new, "ops")


def test_backend_is_the_only_system_difference(old, new):
    """Only `backend` and `library` differ.

    A difference in precision, harness or type would mean the two stacks are
    not measuring the same thing, making a ratio meaningless.
    """
    a = old.effective("System", "op-library", "old")
    b = new.effective("System", "op-library", "new")
    assert a["backend"] == "sendnn" and b["backend"] == "spyre"
    assert {k: v for k, v in a.items() if k not in ("backend", "library")} == {
        k: v for k, v in b.items() if k not in ("backend", "library")
    }


def test_backend_is_recorded_as_a_run_prop(old):
    """`system.backend` must reach props, or a run cannot say which stack it was.

    Asserts the value arrives, not merely that the key is declared.
    """
    case = next(c for c in old.cases if c["suite"] == "ops")
    assert old.identity(case)["props"]["system.backend"] == "sendnn"


def test_backend_never_reaches_the_identity(old):
    """A hashed backend would split the stacks into separate histories.

    The engine refuses it outright; this pins the consequence, not the message.
    """
    case = next(c for c in old.cases if c["suite"] == "ops")
    ident = old.identity(case)
    assert not any("backend" in str(k) for k in ident["disc"])
    assert "sendnn" not in [str(t) for t in ident["tags"]]


def test_selections_resolve(old):
    """Each Selection names at least one case; the workflow routes on them."""
    for name in ("sendnn-smoke", "sendnn-core", "sendnn-extended"):
        assert old.select({"selection": name}), name


def test_case_runner_keeps_only_its_own_section(tmp_path):
    """The slicer must not let one case claim another's numbers.

    Two shapes of one op is the case that matters: only the `Shape:` text
    separates them, so a sloppy match would read decode as prefill.
    """
    runner = load("run_sendnn_case", OLD / "tools" / "run_sendnn_case.py")
    report = tmp_path / "report_sendnn.txt"
    report.write_text(
        "Op: matmul  Shape: [[1, 512, 4096], [4096, 4096]]\n"
        "Metric                             sendnn\n"
        "------------------------------------------\n"
        "wall_clock_ms.mean_ms                  9.000\n"
        "spyre_ms.mean_ms                       3.000\n"
        "\n"
        "Op: matmul  Shape: [[4, 1, 4096], [4096, 4096]]\n"
        "Metric                             sendnn\n"
        "------------------------------------------\n"
        "wall_clock_ms.mean_ms                  1.000\n"
        "spyre_ms.mean_ms                       0.500\n"
    )
    raw, rep = tmp_path / "raw", tmp_path / "rep"
    rc = runner.main(
        ["--op", "matmul", "--shape", "[[4, 1, 4096], [4096, 4096]]",
         "--raw-dir", str(raw), "--repeat-dir", str(rep), "--report", str(report)],
    )  # fmt: skip
    assert rc == 0
    kept = (raw / "report_sendnn.txt").read_text()
    assert "[[4, 1, 4096], [4096, 4096]]" in kept
    assert "[[1, 512, 4096]" not in kept
    import json

    assert json.loads((rep / "metrics.json").read_text())["samples"]["spyre_ms"] == [
        0.5
    ]


def test_case_runner_refuses_a_missing_section(tmp_path):
    """An op the old stack did not measure is a failure, never a zero.

    The suite writes a section only for an op it ran, so a missing one means
    there is no old-stack number; a 0 would make the new stack look infinitely
    slower.
    """
    runner = load("run_sendnn_case", OLD / "tools" / "run_sendnn_case.py")
    report = tmp_path / "report_sendnn.txt"
    report.write_text(
        "Op: softmax  Shape: [[1, 512, 4096]]\n"
        "Metric                             sendnn\n"
        "------------------------------------------\n"
        "wall_clock_ms.mean_ms                  4.900\n"
    )
    rc = runner.main(
        ["--op", "matmul", "--shape", "[[1, 512, 4096], [4096, 4096]]",
         "--raw-dir", str(tmp_path / "raw"), "--report", str(report)],
    )  # fmt: skip
    assert rc == 3


def test_case_runner_reads_the_sendnn_column_of_a_merged_report(tmp_path):
    """A dual-stack report must yield the sendnn column, not torch-spyre's.

    The suite emits both columns, and `N/A` where a stack has no number.
    Taking the wrong one would compare a stack with itself.
    """
    runner = load("run_sendnn_case", OLD / "tools" / "run_sendnn_case.py")
    report = tmp_path / "report_sendnn.txt"
    report.write_text(
        "Op: matmul  Shape: [[1, 512, 4096], [4096, 4096]]\n"
        "Metric                             torch-spyre          sendnn tsp/sendnn\n"
        "-----------------------------------------------------------------------\n"
        "wall_clock_ms.mean_ms                 22.955          11.500       1.996\n"
        "spyre_ms.mean_ms                       7.298             N/A         N/A\n"
    )
    raw, rep = tmp_path / "raw", tmp_path / "rep"
    assert runner.main(
        ["--op", "matmul", "--shape", "[[1, 512, 4096], [4096, 4096]]",
         "--raw-dir", str(raw), "--repeat-dir", str(rep), "--report", str(report)],
    ) == 0  # fmt: skip
    import json

    samples = json.loads((rep / "metrics.json").read_text())["samples"]
    assert samples["total_duration_ms"] == [11.5], "took the torch-spyre column"
    assert "spyre_ms" not in samples, "N/A must not become a measurement"
