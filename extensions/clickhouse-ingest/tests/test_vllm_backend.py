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

"""Which stack a vLLM run is recorded as: `device` -> the `backend` column, and nothing else.

spyre-inference's old-stack counterpart is a separate repository (sendnn-inference), so the old
stack's numbers arrive as ordinary vLLM bench JSON. For a ratio between the stacks to mean
anything they must land on the SAME benchmark_id and differ only in `backend` -- that is what
v_benchmark_backend_compare joins on. So the test that matters here is not "the column is set",
it is "the id did not move".
"""

import json

from spyre_clickhouse_ingest import vllm
from spyre_clickhouse_ingest.identity import BenchmarkId

TEST = "serve_granite33-8b_tp1_cics"


def _native(path, test_name=TEST):
    path.write_text(
        json.dumps(
            {
                "date": "2026-12-17",
                "model_id": "ibm-granite/granite-3.3-8b-instruct",
                "request_throughput": 1.5,
                "output_throughput": 120.0,
                "mean_ttft_ms": 90.0,
                "completed": 100,
            }
        )
    )


def _entries(results_dir, **kw):
    rows = vllm.extract_rows(
        str(results_dir), "main", "881a59d2", "", "0", "wf", 0, **kw
    )
    return vllm.bench_entries(rows)


def _ids(entries):
    return {
        BenchmarkId.derive(
            vllm.BENCH_COMPONENT, e["name"], e["tags"], e["disc"], list(e["disc_keys"])
        )
        for e in entries
    }


# ── the default is the new stack ──


def test_device_defaults_to_spyre(tmp_path):
    """Every existing caller passes no device, and must keep recording the new stack."""
    _native(tmp_path / f"{TEST}.json")
    assert {e["backend"] for e in _entries(tmp_path)} == {"spyre"}


def test_blank_device_is_not_a_backend(tmp_path):
    """bundle.py resolves an absent or empty perf.device to spyre, never to ''. An empty
    backend would pair with nothing and would read as 'stack unknown' in the stored row."""
    _native(tmp_path / f"{TEST}.json")
    assert {e["backend"] for e in _entries(tmp_path, device="spyre")} == {"spyre"}


# ── the old stack ──


def test_device_sendnn_is_recorded_as_the_backend(tmp_path):
    _native(tmp_path / f"{TEST}.json")
    assert {e["backend"] for e in _entries(tmp_path, device="sendnn")} == {"sendnn"}


def test_the_two_stacks_share_one_benchmark_id(tmp_path):
    """The whole point. Same name, same discriminators, same positional disc_keys -- so the
    stored id is byte-identical and the comparison view can join the two rows."""
    _native(tmp_path / f"{TEST}.json")
    new = _entries(tmp_path, device="spyre")
    old = _entries(tmp_path, device="sendnn")

    assert _ids(new) == _ids(old)
    assert len(_ids(new)) == 1

    # Nothing but the backend may differ: a key or a prop that moved would move the id.
    for a, b in zip(new, old, strict=True):
        assert a["name"] == b["name"]
        assert a["disc"] == b["disc"]
        assert a["disc_keys"] == b["disc_keys"]
        assert a["props"] == b["props"]
        assert a["measurements"] == b["measurements"]
        assert (a["backend"], b["backend"]) == ("spyre", "sendnn")


def test_device_is_not_a_hash_input(tmp_path):
    """`backend` is the comparison axis and is never hashed, so it appears in no disc key and
    in no prop -- otherwise the two stacks would be two benchmarks instead of two rows."""
    _native(tmp_path / f"{TEST}.json")
    for e in _entries(tmp_path, device="sendnn"):
        assert "device" not in e["disc"]
        assert "backend" not in e["disc"]
        assert "device" not in e["props"]
        assert "backend" not in e["props"]
