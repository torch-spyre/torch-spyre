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

"""The perf suite's report_sendnn.txt -> spyre_v2 benchmark_runs (report_kind 'perf-suite-sendnn-txt').

Records take parse_benchmark_xml's shape and go through the same _bench_entries / BenchmarkWriter, so
a sendnn number lands on the benchmark_id of torch-spyre's own measurement of that op or model, as
backend `sendnn`. That shared id is the whole point: it is what v_benchmark_backend_compare joins on.

Reads the single-stack report (`Metric sendnn`) and the merged one (`Metric torch-spyre sendnn ...`),
taking the sendnn column either way.
"""

from datetime import datetime
from pathlib import Path

import regex as re

# The FMS Granite run's name when no model is recorded; kept in sync with results.py's.
LEGACY_GRANITE_MODEL = "granite-8b-fms"

REPORT_KIND = "perf-suite-sendnn-txt"
COMPONENT = "torch-spyre"

# report row -> the measurement key report.xml's ingest gives the same quantity
METRICS = {
    "wall_clock_ms.mean_ms": "total_duration_ms",
    "cpu_ms.mean_ms": "cpu_ms",
    "spyre_ms.mean_ms": "spyre_ms",
    "kernel_ms.mean_ms": "kernel_mean_ms",
    "memory_transfer_ms.mean_ms": "memory_transfer_mean_ms",
    "compile_ms.mean_ms": "compile_ms",
    "compiler_ms.mean_ms": "compile_ms",
    "runtime_ms.mean_ms": "runtime_ms",
    # Its own key, not a `runtime_ms` alias: see _PERF_NAME_RE in results.py.
    "runtime_launch_ms.mean_ms": "runtime_launch_ms",
    "mem_size.MB": "mem_size_mb",
    "mem_size_MB.mean_ms": "mem_size_mb",
    "pt_util%": "pt_util_percent",
}

_OP_RE = re.compile(r"^Op:\s+(?P<op>\S+)\s+Shape:\s+(?P<shape>.+?)\s*$")
_GRANITE_RE = re.compile(r"^Granite Config:\s+(?P<config>\S+)\s*$")
_GRANITE_CONFIG_RE = re.compile(r"bs(?P<batch_size>\d+)(?:_pl(?P<prompt_length>\d+))?")
# The layer and the run mode the suite packed into one config string. report.xml carries them as
# separate `config__`/`mode__` tags, which is what report_kind 'perf-kernel' hashes into the
# benchmark_id -- so without splitting them back out here a sendnn model row lands on an id no
# torch-spyre row shares, and v_benchmark_backend_compare pairs nothing for models. The needles and
# their spellings are the suite's own (_run_mode / _GENERIC_MODE_TAGS in core/report_generator.py).
_MODE_NEEDLES = (
    ("prefill_only", "prefill_only"),
    ("decode_only", "decode_only"),
    ("generate", "generate"),
    ("prefill-mode", "prefill_only"),
    ("decode-mode", "decode_only"),
    ("full-mode", "generate"),
)
_LAYER_NEEDLES = ("full_model", "one_block")


def _granite_layer_and_mode(config: str):
    """(layer, run_mode) of a config string that names both, else (None, None).

    Both or neither: a string naming no mode cannot be attributed to one, and rewriting its
    config_name alone would move its stored id without making it pair with anything. Those keep
    the whole string, exactly as before.
    """
    mode = next((m for needle, m in _MODE_NEEDLES if needle in config), None)
    layer = next((lay for lay in _LAYER_NEEDLES if lay in config), None)
    return (layer, mode) if layer and mode else (None, None)


def _section(line: str) -> dict | None:
    m = _OP_RE.match(line)
    if m:
        return {"record_type": "op", "operation_name": m["op"], "input_shapes": m["shape"],
                "run_mode": "op_benchmark"}  # fmt: skip
    m = _GRANITE_RE.match(line)
    if m:
        cfg = _GRANITE_CONFIG_RE.search(m["config"])
        layer, mode = _granite_layer_and_mode(m["config"])
        return {
            "record_type": "model",
            # The report names no model (`Granite Config: bs1_pl512_...` only): the FMS Granite
            # run's rows take results.LEGACY_GRANITE_MODEL, never the bare family "granite".
            "operation_name": LEGACY_GRANITE_MODEL,
            "model": LEGACY_GRANITE_MODEL,
            "config_name": layer or m["config"],
            **({"run_mode": mode} if mode else {}),
            "batch_size": int(cfg["batch_size"]) if cfg else None,
            "prompt_length": int(cfg["prompt_length"])
            if cfg and cfg["prompt_length"]
            else None,
        }
    return None


def parse(path: Path) -> list:
    """One record per section that has a sendnn value; `metric` selects backend sendnn."""
    records, rec, col = [], None, None
    for raw in Path(path).read_text(errors="replace").splitlines():
        line = raw.strip()
        found = _section(line)
        if found is not None:
            rec, col = {**found, "metric": "sendnn_ms"}, None
            records.append(rec)
            continue
        tokens = line.split()
        if not tokens or rec is None or line.startswith("-"):
            continue
        if tokens[0] == "Metric":
            col = tokens[1:].index("sendnn") if "sendnn" in tokens[1:] else None
            continue
        key = METRICS.get(tokens[0])
        if key is None or col is None or col + 1 >= len(tokens):
            continue
        try:
            rec[key] = float(tokens[col + 1])
        except ValueError:  # N/A: this stack did not measure it
            pass
    return [r for r in records if any(k in r for k in set(METRICS.values()))]


def run_utc(started_at: str) -> str:
    """bundle.json started_at (ISO-8601) as the 'YYYY-MM-DD HH:MM:SS' UTC the run props carry."""
    from datetime import UTC

    ts = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    return ts.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")


def write(
    client, db: str, run_id: str, path: Path, run_props: dict, row_props=None
) -> int:
    """benchmarks + benchmark_runs for one report; nothing when this run already has it."""
    from .results import _bench_entries
    from .writer import BenchmarkWriter

    path = Path(path)
    if BenchmarkWriter.already_ingested(
        client, db, run_id, COMPONENT, REPORT_KIND, path.name
    ):
        return 0
    entries = _bench_entries(parse(path))
    for e in entries:
        e["run_props"] = run_props
    return BenchmarkWriter.insert(
        client, db, COMPONENT, run_id, entries, REPORT_KIND, path.name, row_props
    )
