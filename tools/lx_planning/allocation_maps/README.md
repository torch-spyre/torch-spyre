# LX allocation map tools

Capture and inspect static CP-SAT LX allocation plans. These tools do not measure runtime occupancy, HBM traffic, or numerical correctness.

## Tool roles

- `capture.py` runs a compile or inference command with a child-only startup hook. The isolated hook is in `hook/` and records allocator results. It is not installed into the model environment.
- `parse.py` validates one `allocations.<pid>.jsonl` file. It writes `summary.json` and `graphs.tsv`. It accepts one process file per invocation.
- `plot.py` validates and renders one capture file. It writes offline interactive HTML maps, HTML and TSV operation ledgers, JSON summaries, and a manifest. It does not write PNG files and does not need Matplotlib.
- `tools/lx_planning/run_off_plan_capture.py` and `lx_semantic_plan.py` compare final OFF-plan semantics across source revisions under a matched input and compiler contract. They do not report joint CP-SAT placement.
- `tools/lx_planning/generate_residency_rules.py` regenerates residency, ownership and transfer-certificate tables in the compiler guide. It does not run a model.

## Capture workflow

Run the command from the checkout and Python environment that compile the workload. Use one new experiment directory per configuration. Keep the hook enabled only for capture; it adds compile-time and disk overhead.

```bash
TOOLS="$PWD/tools/lx_planning/allocation_maps"
RUN="$PWD/agentic-experiments/$(date -u +%Y%m%dT%H%M%SZ)-allocation-map"
mkdir -p "$RUN"
python "$TOOLS/capture.py" --output-dir "$RUN/capture" -- \
  python path/to/run_model.py --your-model-args
```

Set the normal allocation environment before launching. For joint CP-SAT placement, check `LAYOUT_SOLVER=cpsat`, `CO_OPTIMIZING_LX_PLANNING=1`, and `LX_PLANNING=1` in `capture/run.json`.

The child process tree imports this startup file through Python's normal
`sitecustomize` mechanism only while `SPYRE_GRAPH_CAPTURE_DIR` is set. With
capture disabled, the startup file does not import `torch` or `torch_spyre`.
Only the isolated hook directory is prepended to the child's `PYTHONPATH`; the
generic `parse` and `plot` modules are not exposed as child imports.

Each Python process writes separate `allocations.<pid>.jsonl` and `processes.<pid>.jsonl` files. Parse every allocation file into its own output directory. Inspect process markers for `capture_failed`; successful command exit alone does not prove every process produced records.

```bash
for capture in "$RUN"/capture/allocations.*.jsonl; do
  pid=${capture##*.}
  pid=${pid%.jsonl}
  python "$TOOLS/parse.py" "$capture" --output-dir "$RUN/parsed-$pid"
  python "$TOOLS/plot.py" "$capture" --output-dir "$RUN/plots-$pid"
done
```

A capture file with no records is not a zero-allocation result. Check `command.log`, process markers and `capture_failed` traces.

## Record semantics and limits

- One allocation record represents one allocator solve for one compiled graph. It does not represent one inference request or runtime invocation.
- The records show the frontend planner before placement is committed. They do not show final bundle placement, emitted instruction order, runtime LX occupancy, HBM traffic, or correctness.
- `global_watermark_bytes` is the highest resident buffer end address in the solve. It is not the sum of resident buffer sizes. `capacity_bytes` is the configured frontend capacity, not necessarily physical LX size.
- New captures use `allocation_time_unit: "solver_slot"`. Operation `i` writes in slot `2*i`; a coarse-tiling copy may run in slot `2*i+1`. Buffer `start_time` and `end_time` are the solver-selected half-open span `[start_time, end_time)`. `uses` records graph accesses in even slots. Older captures can use `operation` or `half_operation`. Read the time unit and timeline ticks before comparing indices.
- A nonresident buffer means only that the solve assigned no LX address. It does not prove that code generation placed the tensor in HBM or an HBM pool. A rejected synthetic relayout candidate means its optional LX-to-LX shuffle was not selected.
- `logical_size_bytes` and `allocated_size_bytes` hold the solver's total buffer footprint. They are not host tensor bytes. `logical_tensor_bytes` is the host shape times dtype size, when known. `reserved_size_bytes` is the chosen division's candidate per-core footprint and is an actual reservation only when the buffer has an LX address.
- Host tensor metadata and physical `SpyreTensorLayout` metadata are separate. Unknown or symbolic values stay unknown. A synthetic relayout destination does not inherit its source's physical layout.
- The `-1` solver-size sentinel means the planner could not compute an LX placement footprint. It is not a zero-size tensor. Check final bundle `allocation` metadata to establish HBM or HBM-pool placement. Neither a capture nor bundle placement proves measured HBM traffic.

## Interactive viewer

Open the generated `*-interactive.html` locally. It is self-contained and
offline. The horizontal axis is allocator tick / solver slot; the vertical axis
is LX address. The red line is the highest live resident address at each tick;
the dashed line is planner capacity. Teal rectangles are selected synthetic
relayout buffers; orange rectangles reach the highest address. Operation-strip
colors repeat by operation type.

`Fit full graph` fits the full timeline. The slider and `+`/`−` controls change
horizontal zoom. With the pointer over a plot, **W/S** zoom around the pointer
and **A/D** pan. Select a buffer rectangle, operation tick, nonresident point
or table row to inspect details and linked operations. Modified browser
shortcuts and typing in controls are not intercepted.

The nonresident graph-buffer view shows lifetime intervals and producer or
consumer operations when available. It shows recorded use ticks when operation
metadata is absent. Rejected synthetic relayout candidates and buffers with a
known empty consumer list are omitted from the nonresident plot and table but
remain in the raw capture. Unknown or null detail fields are hidden.
The table is searchable and has a separately scrollable body with sticky
headers. The details panel can be collapsed or scrolled without resizing plots.

Embedded JSON escapes `<`, `>` and `&` inside its script element. The viewer
builds dynamic DOM content with text nodes. A regression test checks the data
block escaping.

## Capture hook maintenance

The hook depends on `solve` in `optimizer/optimizer.py`, which runs only when the graph has choices left open, and on private methods of `OrToolsFamily`. The test suite checks the wrapped method signatures and the real CP-SAT slot-span path. Recheck these patch points when `optimizer/optimizer.py` or `ilp_solver_ortools.py` changes. Capture exceptions are recorded in `processes.<pid>.jsonl` and do not interrupt compilation.

Review raw captures before sharing. They can include source paths, graph names, tensor shapes and layout metadata.
