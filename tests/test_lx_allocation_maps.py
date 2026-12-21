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

"""Contract tests for offline LX allocation summaries and interactive maps."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools/lx_planning/allocation_maps"
CAPTURE_HOOK_DIR = TOOLS / "hook"
spec = importlib.util.spec_from_file_location("lx_allocation_parse", TOOLS / "parse.py")
assert spec is not None and spec.loader is not None
parse = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(TOOLS))
spec.loader.exec_module(parse)


def _record(graph_name: str = "../../outside") -> dict:
    operations = [{"op_index": 0, "op_type": "pointwise", "origins": []}]
    # An LX buffer lives at slot 0 only; the rejected relayout candidate has
    # no LX address and must not be reported as an HBM spill.
    buffers = [
        {
            "name": "resident",
            "address_bytes": 64,
            "reserved_size_bytes": 32,
            "allocated_size_bytes": 32,
            "start_time": 0,
            "end_time": 1,
            "uses": [0],
        },
        {
            "name": "__spyre_lx_relayout__:copy:rejected",
            "address_bytes": None,
            "reserved_size_bytes": 32,
            "allocated_size_bytes": 32,
            "start_time": 1,
            "end_time": 2,
            "uses": [0],
            "is_synthetic_relayout": True,
        },
    ]
    return {
        "schema": "spyre-lx-allocation-graph-trace-v2",
        "solver": "OrToolsFamily",
        "aot_graph_name": graph_name,
        "allocation_time_unit": "solver_slot",
        "operation_count": 1,
        "buffer_count": 2,
        "resident_count": 1,
        "capacity_bytes": 128,
        "global_watermark_bytes": 96,
        "max_operation_watermark_bytes": 96,
        "timeline_matches_global_watermark": True,
        "all_resident_spans_within_capacity": True,
        "operations": operations,
        "buffers": buffers,
        "timeline": [
            {
                "op_index": 0,
                "allocation_tick": 0,
                "watermark_bytes": 96,
                "active_resident_buffers": ["resident"],
                "buffers_at_watermark": ["resident"],
            }
        ],
    }


def test_capture_hook_patch_points_match_original_signatures(tmp_path):
    hook_dir = CAPTURE_HOOK_DIR
    env = os.environ.copy()
    env["SPYRE_GRAPH_CAPTURE_DIR"] = str(tmp_path)
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(hook_dir), env.get("PYTHONPATH", "")) if value
    )
    code = """
import inspect
from pathlib import Path
import torch
from torch_spyre._inductor.optimizer.optimizer import Decide
from torch_spyre._inductor.optimizer.solver.ilp_solver_ortools import OrToolsFamily
import sitecustomize
import _spyre_allocation_capture as hook
assert Path(sitecustomize.__file__).parent == Path(hook.__file__).parent

assert Decide.solve is hook._capture_solve
assert OrToolsFamily._extract is hook._capture_extract
assert tuple(inspect.signature(hook._ORIGINAL_SOLVE).parameters) == tuple(
    inspect.signature(Decide.solve).parameters
)
assert tuple(inspect.signature(hook._ORIGINAL_EXTRACT).parameters) == tuple(
    inspect.signature(OrToolsFamily._extract).parameters
)
"""
    run = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr


def test_rendered_html_escapes_untrusted_script_data(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "lx_allocation_plot", TOOLS / "plot.py"
    )
    assert spec is not None and spec.loader is not None
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    record = _record("</script><script>alert(1)</script>&")
    output = tmp_path / "map.html"
    plot._render_interactive_html(record, output)
    rendered = output.read_text(encoding="utf-8")
    assert "</script><script>alert(1)</script>" not in rendered
    assert "\\u003c/script\\u003e" in rendered
    assert "\\u0026" in rendered
    assert rendered.count("</script>") == 2  # data block and executable script


def test_nonresident_summary_does_not_claim_spills():
    summary = parse._summary(_record(), 0)
    assert summary["resident_count"] == 1
    assert summary["nonresident_count"] == 1
    assert "spilled_count" not in summary


def test_solver_slot_timeline_checks_selected_span():
    record = _record()
    assert not parse._validate_record(record)
    record["buffers"][0]["start_time"] = 1
    assert "operation 0 timeline watermark mismatch" in parse._validate_record(record)
    # A second op's solver slot is 2, not the operation-index tick 1.
    record = _record()
    record["operations"].append({"op_index": 1, "op_type": "pointwise", "origins": []})
    record["operation_count"] = 2
    record["buffers"][0]["start_time"] = 2
    record["buffers"][0]["end_time"] = 3
    record["timeline"][0].update(
        watermark_bytes=0,
        active_resident_buffers=[],
        buffers_at_watermark=[],
    )
    record["timeline"].append(
        {
            "op_index": 1,
            "allocation_tick": 2,
            "watermark_bytes": 96,
            "active_resident_buffers": ["resident"],
            "buffers_at_watermark": ["resident"],
        }
    )
    assert not parse._validate_record(record)
    record["timeline"][1]["allocation_tick"] = 1
    assert "operation 1 allocation tick mismatch" in parse._validate_record(record)


# One tiled graph output, and the state that decides its plan: the solve is the
# real CP-SAT one. Run in a process the hook is loaded into (_run_with_hook).
_ONE_OUTPUT_PLAN = """
from types import SimpleNamespace

import torch
from torch_spyre._inductor.optimizer.graph import (
    BufferType, SpyreOptimizationGraph,
)
from torch_spyre._inductor.optimizer.hardware import SPYRE_V1
from torch_spyre._inductor.optimizer.nodes import ComputeNode
from torch_spyre._inductor.optimizer.optimizer import Decide
from torch_spyre._inductor.optimizer.solver.ilp_solver_ortools import OrToolsFamily
from torch_spyre._inductor.optimizer.solver.solver_type import SolverType
from torch_spyre._inductor.optimizer.tiling import (
    CoreDivisionAndTiling, TileAxis, TileSpec,
)

import sitecustomize
import _spyre_allocation_capture as hook


def decide(divides_later):
    buffer = ComputeNode(
        name="cut_tile", size=8192, uses=[0, 2],
        core_divisions=[CoreDivisionAndTiling(tiling=TileSpec((TileAxis(0, 2),)))],
        op_position=0, boundary=BufferType.Output,
    )
    op = SimpleNamespace(
        name="cut_tile", origins=(), data=None,
        get_operation_name=lambda: "cut_tile",
        get_read_writes=lambda: SimpleNamespace(reads=()),
    )
    lowering = SimpleNamespace(
        operations=[op], graph_input_names=[], env={},
        try_get_buffer=lambda _: None,
    )
    return Decide(
        lowering, SPYRE_V1,
        SolverType(family=OrToolsFamily, divides_work=divides_later),
        graph=SpyreOptimizationGraph(
            [buffer], 8192, SPYRE_V1, divides_later=divides_later
        ),
        program=None,
    )
"""


def _run_with_hook(script: str, capture_dir: Path) -> str:
    """The output of ``script`` after _ONE_OUTPUT_PLAN, in a process that loads
    the capture hook and writes its records to ``capture_dir``."""
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(
            value
            for value in (str(CAPTURE_HOOK_DIR), os.environ.get("PYTHONPATH", ""))
            if value
        ),
        SPYRE_GRAPH_CAPTURE_DIR=str(capture_dir),
    )
    run = subprocess.run(
        [sys.executable, "-c", _ONE_OUTPUT_PLAN + script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    return run.stdout


def test_capture_uses_solver_selected_cut_lifetime(tmp_path):
    # A tiled output is copied out after its write. Its chosen box can end
    # before the last untiled graph use: this exercises the real CP-SAT extract.
    script = """
state = decide(divides_later=True)
solver = OrToolsFamily(state.graph)
allocation = solver.plan_layout_and_core_divisions()
hook._capture_pre_commit(state, allocation, solver._capture_slot_spans, [])
print(state.graph.boxes[0].end_time)
"""
    stdout = _run_with_hook(script, tmp_path)
    capture = next(tmp_path.glob("allocations.*.jsonl"))
    record = json.loads(capture.read_text(encoding="utf-8"))
    assert stdout.strip() == "3"  # original exclusive end, in op indices
    assert record["allocation_time_unit"] == "solver_slot"
    assert record["buffers"][0]["end_time"] == 2  # selected copy slot end
    assert record["buffers"][0]["address_bytes"] is not None
    assert not parse._validate_record(record)


def test_a_solve_that_divides_work_writes_an_allocation_record(tmp_path):
    """``Decide.solve``, as the hook wraps it, records the solve that chooses the
    work divisions, and only that one. A capture that fails is only logged, in
    ``processes.<pid>.jsonl``, so the log is checked too."""
    script = """
for divides_later in (False, True):
    state = decide(divides_later)
    allocation = state.solve(OrToolsFamily(state.graph))
    assert [box.name for box in allocation] == ["cut_tile"]
    print(len(list(hook._CAPTURE_DIR.glob("allocations.*.jsonl"))))
"""
    stdout = _run_with_hook(script, tmp_path)
    (status,) = tmp_path.glob("processes.*.jsonl")
    events = [json.loads(line) for line in status.read_text("utf-8").splitlines()]
    assert not [event for event in events if event["event"] == "capture_failed"]
    assert stdout.split() == ["0", "1"]
    (capture,) = tmp_path.glob("allocations.*.jsonl")
    (line,) = capture.read_text(encoding="utf-8").splitlines()
    record = json.loads(line)
    assert record["solver"] == "OrToolsFamily"
    assert record["capacity_bytes"] == 8192
    assert [op["buffer_name"] for op in record["operations"]] == ["cut_tile"]
    assert [buffer["name"] for buffer in record["buffers"]] == ["cut_tile"]
    assert not parse._validate_record(record)


def test_plot_keeps_untrusted_graph_name_inside_output_dir(tmp_path):
    record = _record()
    capture = tmp_path / "capture.jsonl"
    capture.write_text(json.dumps(record) + "\n", encoding="utf-8")
    output = tmp_path / "plots"
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "plot.py"),
            str(capture),
            "--output-dir",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    (manifest,) = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for key in ("summary", "interactive_html", "html_ledger", "operation_ledger"):
        generated = output / manifest[key]
        assert generated.parent == output
        assert generated.is_file()
        assert ".." not in manifest[key]
    assert not list(output.glob("*.png"))
    assert "png" not in manifest
    assert not (tmp_path.parent / "outside-solve-0-interactive.html").exists()
