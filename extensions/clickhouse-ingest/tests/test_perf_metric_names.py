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

"""The metric vocabulary of a benchmark testcase name, and the key each metric is stored as.

A name _PERF_NAME_RE does not match is dropped with "Unrecognised benchmark name pattern", so
a metric the perf suite renames stops being stored with nothing but a warning in a log nobody
reads: spyre-perf-suite #146 renamed `runtime_ms` to `runtime_launch_ms` and the ingest kept
dropping every one of them. That rename also added the prepare_kernel cost to what the row
sums, so the new spelling is its own metric under its own key rather than an alias -- one key
for both would splice two quantities into one series -- and the old spelling still parses for
the reports that carry it.
"""

from spyre_clickhouse_ingest.results import _bench_entries, parse_benchmark_xml

# As spyre-perf-suite names a model row: every metric carries the measurement and the config
# after the unit, which is the `shapes` tail here (granite_testcase_name in report_generator).
OP = "ministral-3-14b_decode-mode_full_model_torch-spyre"
TAGS = (
    f"op__{OP}",
    "model__mistralai/ministral-3-14b",
    "config__full_model",
    "mode__decode_only",
)


def _name(metric: str) -> str:
    return f"perf_{OP}_{metric}_measurement_generate-v1_{OP}"


def _case(metric: str, time: str) -> str:
    props = "".join(f'<property name="tag" value="{t}"/>' for t in TAGS)
    return (
        f'<testcase classname="benchmark" name="{_name(metric)}" time="{time}">'
        f"<properties>{props}</properties></testcase>"
    )


def _row(tmp_path, *cases):
    path = tmp_path / "report.xml"
    path.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="spyre-perf-suite" '
        'timestamp="2026-12-10T00:00:00+00:00">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )
    _, rows = parse_benchmark_xml(path)
    assert len(rows) == 1, f"the cases parsed to {len(rows)} rows, not one"
    return rows[0]


def test_the_launch_spelling_is_read_as_its_own_metric(tmp_path):
    row = _row(
        tmp_path, _case("wall_clock_ms", "9.0"), _case("runtime_launch_ms", "2.5")
    )
    assert row["runtime_launch_ms"] == 2.5
    assert row["runtime_ms"] is None
    (entry,) = _bench_entries([row])
    assert entry["measurements"]["runtime_launch_ms"] == [2.5]
    assert "runtime_ms" not in entry["measurements"]


def test_the_runtime_spelling_still_parses(tmp_path):
    """Alternation order: `runtime` must not swallow the longer name, nor lose its own."""
    row = _row(tmp_path, _case("wall_clock_ms", "9.0"), _case("runtime_ms", "3.0"))
    assert row["runtime_ms"] == 3.0
    assert row["runtime_launch_ms"] is None


def test_an_uncaptured_launch_timing_is_not_stored_as_zero(tmp_path):
    """The harness writes 0.0 when it timed no launch; 0 ms would read as a 100% win."""
    row = _row(
        tmp_path, _case("wall_clock_ms", "9.0"), _case("runtime_launch_ms", "0.0")
    )
    (entry,) = _bench_entries([row])
    assert "runtime_launch_ms" not in entry["measurements"]
    assert entry["measurements"]["total_duration_ms"] == [9.0]
