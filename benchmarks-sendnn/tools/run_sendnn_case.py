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

"""Run command of a sendnn perf case: this case's section of a fetched report.

Unlike ../benchmarks/tools/run_kernel_case.py this never runs the suite. The old
stack lives in a cluster pod, so sendnn_bench.py drives the suite there and
brings back one report covering every op; each case keeps only its own section,
so the cases cannot double-count.

    BENCH_SENDNN_FROM=sendnn-results run_sendnn_case.py \\
        --op matmul --shape '[[1, 512, 4096], [4096, 4096]]' \\
        --raw-dir DIR --repeat-dir DIR

Writes <raw-dir>/report_sendnn.txt (this section alone, still ingestible) and
<repeat-dir>/metrics.json. Measurement keys come from the ingest itself, so a
Result and a stored row cannot disagree about what a column meant.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import regex as re

REPORT = "report_sendnn.txt"
# Section headers of a perf-suite report, as the ingest reads them.
OP_RE = re.compile(r"^Op:\s+(?P<op>\S+)\s+Shape:\s+(?P<shape>.+?)\s*$")
GRANITE_RE = re.compile(r"^Granite Config:\s+(?P<config>\S+)\s*$")
# Mirrors sendnn.METRICS; only used on a host with no ingest installed.
FALLBACK_KEYS = {
    "wall_clock_ms.mean_ms": "total_duration_ms",
    "cpu_ms.mean_ms": "cpu_ms",
    "spyre_ms.mean_ms": "spyre_ms",
    "kernel_ms.mean_ms": "kernel_mean_ms",
    "memory_transfer_ms.mean_ms": "memory_transfer_mean_ms",
    "compile_ms.mean_ms": "compile_ms",
    "compiler_ms.mean_ms": "compile_ms",
    "runtime_ms.mean_ms": "runtime_ms",
    "runtime_launch_ms.mean_ms": "runtime_launch_ms",
    "mem_size.MB": "mem_size_mb",
    "mem_size_MB.mean_ms": "mem_size_mb",
    "pt_util%": "pt_util_percent",
}


def ints(text):
    """The integers of a shape string, so spacing and brackets do not matter."""
    return tuple(re.findall(r"\d+", text or ""))


def source_report(explicit=None):
    """The fetched report, or a SystemExit saying how to produce one."""
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"--report {path}: no such file")
        return path
    base = os.environ.get("BENCH_SENDNN_FROM")
    if not base:
        raise SystemExit(
            "set BENCH_SENDNN_FROM to the directory holding a fetched report_sendnn.txt, or "
            "pass --report. Produce one with:\n"
            "  python3 extensions/spyre-bench/scripts/sendnn_bench.py run --ops-only --out sendnn-results\n"
            "and pass it through to the case with BENCH_PASS_ENV=BENCH_SENDNN_FROM."
        )
    path = Path(base) / REPORT
    if not path.is_file():
        raise SystemExit(f"no {REPORT} in BENCH_SENDNN_FROM={base}")
    return path


def sections(path):
    """[(header, [body line])] for every section of the report, in order."""
    found, current = [], None
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if OP_RE.match(line) or GRANITE_RE.match(line):
            current = (line, [])
            found.append(current)
        elif current is not None:
            current[1].append(raw)
    return found


def owns(header, op, shape, model, config):
    """Whether a section header belongs to the case under test."""
    m = OP_RE.match(header)
    if m:
        if model:
            return False
        return m["op"].lower() == (op or "").lower() and ints(m["shape"]) == ints(shape)
    m = GRANITE_RE.match(header)
    if m and model:
        # The suite names a model section by its config, i.e. the case's layer.
        return (config or "") in m["config"]
    return False


def samples(path):
    """{measurement key: [value]}, keyed as the ingest would store it."""
    try:
        from spyre_clickhouse_ingest import sendnn
    except ImportError:
        sendnn = None
    if sendnn is not None:
        out = {}
        for record in sendnn.parse(path):
            for key, value in record.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out.setdefault(key, [float(value)])
        # Discriminators, not measurements: they say which benchmark this is.
        for key in ("batch_size", "prompt_length", "is_total"):
            out.pop(key, None)
        return out
    out = {}
    column = None
    for raw in path.read_text(errors="replace").splitlines():
        tokens = raw.split()
        if not tokens or raw.lstrip().startswith("-"):
            continue
        if tokens[0] == "Metric":
            column = tokens[1:].index("sendnn") if "sendnn" in tokens[1:] else None
            continue
        key = FALLBACK_KEYS.get(tokens[0])
        if key is None or column is None or column + 1 >= len(tokens):
            continue
        try:
            out.setdefault(key, [float(tokens[column + 1])])
        except ValueError:
            pass  # N/A: this stack did not measure it
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--op")
    ap.add_argument(
        "--shape", help="the shape string as the case declares it (with --op)"
    )
    ap.add_argument("--model")
    ap.add_argument("--config", help="the model's config_name (with --model)")
    ap.add_argument("--raw-dir", required=True, type=Path)
    ap.add_argument("--repeat-dir", type=Path)
    ap.add_argument(
        "--report", help="read this report instead of BENCH_SENDNN_FROM/" + REPORT
    )
    a = ap.parse_args(argv)
    if bool(a.op) == bool(a.model):
        ap.error("give --op with --shape, or --model with --config")

    report = source_report(a.report)
    mine = [
        (h, b) for h, b in sections(report) if owns(h, a.op, a.shape, a.model, a.config)
    ]
    if not mine:
        # The suite writes a section only for an op it measured, so a missing
        # one means this case did not run; it must not look like a zero.
        print(
            f"no section for {a.op or a.model} {a.shape or a.config} in {report}",
            file=sys.stderr,
        )
        return 3
    if len(mine) > 1:
        print(f"warning: {len(mine)} sections matched; keeping all", file=sys.stderr)

    a.raw_dir.mkdir(parents=True, exist_ok=True)
    out = a.raw_dir / REPORT
    out.write_text("".join(f"{h}\n" + "\n".join(b).rstrip() + "\n\n" for h, b in mine))
    if a.repeat_dir:
        a.repeat_dir.mkdir(parents=True, exist_ok=True)
        (a.repeat_dir / "metrics.json").write_text(
            json.dumps({"samples": samples(out)})
        )
    print(f"{a.op or a.model}: kept {len(mine)} section(s) from {report.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
