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

"""A sendnn measurement lands on torch-spyre's own benchmark id.

This is the premise the stack comparison rests on:
`v_benchmark_backend_compare` pairs the two backends on (component,
benchmark_id, arch, metric), so if a sendnn report ever derived a different
id, nothing would fail anywhere -- the rows would land on an identity of
their own and the comparison would simply return nothing. These tests make
that loud instead.

The fixture is the real shape `spyre-perf-suite --stacks sendnn` writes, as
captured from a pod run.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("spyre_bench")
pytest.importorskip("spyre_clickhouse_ingest")

# One op at a shape the ops suite declares, so it has a catalog counterpart.
CASE = "matmul_prefill-n4096"
SHAPE = "[[1, 512, 4096], [4096, 4096]]"
REPORT = f"""Op: matmul  Shape: {SHAPE}
Metric                             torch-spyre          sendnn tsp/sendnn
-------------------------------------------------------------------------
wall_clock_ms.mean_ms                    N/A          14.939        N/A
cpu_ms.mean_ms                           N/A          14.852        N/A
"""


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "report_sendnn.txt"
    path.write_text(REPORT)
    return path


def entry_of(report):
    from spyre_clickhouse_ingest import results, sendnn

    records = sendnn.parse(report)
    assert records, "the fixture holds no sendnn measurement"
    return results._bench_entries(records)[0]


def test_the_ingest_tags_it_as_the_sendnn_backend(report):
    """`backend` is what the comparison pivots on, and it comes from the report."""
    assert entry_of(report)["backend"] == "sendnn"


def test_the_sendnn_column_is_read_not_torch_spyres(report):
    """A merged report carries both columns; taking the wrong one self-compares."""
    assert entry_of(report)["measurements"]["total_duration_ms"] == [14.939]


def test_it_derives_the_catalog_id_for_the_same_case(report):
    """The whole point: same benchmark, two backends, one identity.

    Derived from the measured report through the ingest, and compared with
    what the catalog derives for the matching case. `component` stays
    torch-spyre for both, which is what holds this true.
    """
    from spyre_bench import engine
    from spyre_clickhouse_ingest.identity import BenchmarkId

    e = entry_of(report)
    measured = str(
        BenchmarkId.derive(
            "torch-spyre", e["name"], e["tags"], e["disc"], e["disc_keys"]
        )
    )
    central = subprocess.run(
        [sys.executable, "-m", "spyre_bench", "catalogs", "--path", "llm"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    cat = engine.Catalog([str(ROOT / "benchmarks")], [], [central])
    assert not cat.errors, cat.errors
    case = next(c for c in cat.cases if c["name"] == CASE)
    assert measured == cat.ids(case)["benchmark_id"]
