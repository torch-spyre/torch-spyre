---
name: lx-allocation-maps
description: "Capture CP-SAT LX buffer allocations for compiled Spyre graphs, validate and plot them, and author an agent-only Markdown report. Use when collecting or visualizing LX allocation watermarks."
---

# LX Allocation Maps

Capture static CP-SAT buffer placement records from any model compile, parse the
JSONL into graph summaries, and generate per-graph allocation maps and operation
ledgers. Capture, parse, and plot are standalone CLIs under
`tools/lx_planning/allocation_maps/`; users can run them directly without an
agent. Only the final experiment Markdown interpretation is agent-authored.

## Important semantics

Read `tools/lx_planning/allocation_maps/README.md` before interpreting records. It defines capture and time-unit semantics, metadata and size fields, nonresident and relayout limits, viewer controls, and the related LX planning tools.

- A record is one solve for one compiled graph, not one runtime
  invocation. Do not infer request counts from allocation records.
- Plots show static frontend placement only. They do not establish emitted
  bundle placement, runtime LX occupancy, HBM traffic, or numerical correctness.
- `global_watermark_bytes` is the highest resident buffer end address, not the
  sum of buffer sizes. Nonresident does not prove HBM placement.
- Read `allocation_time_unit` and `timeline[].allocation_tick`; lifetimes and
  uses can use solver slots rather than graph-operation indices.
- The hook patches `Decide.solve` (`optimizer/optimizer.py`) and private CP-SAT
  methods. Check its patch points
  and the signature regression test when those modules change.
- Capture files may contain source paths, graph names, tensor shapes and layout
  metadata. Review them before sharing.

## Manual CLI workflow

Run from the torch-spyre checkout. Set `TOOLS` to the checked-out tool
directory, and choose an experiment directory under the repository. Preserve
all outputs there; do not use `/tmp` for experiment data.

```bash
TOOLS="$PWD/tools/lx_planning/allocation_maps"
RUN="$PWD/agentic-experiments/$(date -u +%Y%m%dT%H%M%SZ)-allocation-map"
mkdir -p "$RUN"
```

### 1. Capture while compiling / running the target

The target command must actually compile the graphs of interest. For a Python
script that runs a compiled model:

```bash
python "$TOOLS/capture.py" --output-dir "$RUN/capture" -- \
  python path/to/run_model.py --your-model-args
```

Pass the normal compile configuration to the child process through exported
environment variables. For CP-SAT joint placement, the defaults are
`LAYOUT_SOLVER=cpsat`, `CO_OPTIMIZING_LX_PLANNING=1`, and `LX_PLANNING=1`;
verify them in `capture/run.json`. Require the child to use the target Python
runtime and repository. Use a distinct compiler cache when the allocation
configuration changes; preserve it under the experiment directory if graph
matching is needed. Spyre supports one device process at a time: run jobs
serially.

For vLLM, launch from its checkout using that checkout's environment and wrap
the actual benchmark command. Example one-request capture:

```bash
cd /path/to/spyre-inference
TOOLS=/path/to/torch-spyre/tools/lx_planning/allocation_maps
RUN="$PWD/agentic-experiments/<new-timestamp>-allocation-map"
mkdir -p "$RUN"
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor-cache"
env SPYRE_NUM_CPUS=8 \
  uv run --no-sync python "$TOOLS/capture.py" \
    --output-dir "$RUN/capture" -- \
    uv run --no-sync vllm bench latency \
      --model google/gemma-4-26B-A4B-it \
      --input-len 1024 --output-len 64 --batch-size 1 \
      --max-model-len 1088 --num-iters-warmup 1 --num-iters 1
```

Adjust model and shapes to the user's workload. This one-warmup/one-measurement
example is for capture smoke only, not a stable latency benchmark. Record the
requested and resolved concurrency/token-budget settings from vLLM logs.



### Startup warnings, model support and run issues
Preserve and classify the full `capture/command.log`; do not suppress warnings or
assume a warning means capture failed. vLLM can warn that a model/shape is not
in the Spyre model registry while proceeding; report it as unvalidated even if
the run succeeds. Scheduler warnings can describe a requested
`max_num_batched_tokens` later overridden by the Spyre platform; record both
requested and resolved values. Triton/CPU-Triton fallback and Hugging Face Hub
authentication/rate-limit warnings are distinct from CP-SAT capture status;
record them and state whether they affected completion. Successful execution is
not an independent numerical correctness check.

Keep an issue log with the step/command, observed message or failure, diagnosis,
resolution/workaround, and proposed skill improvement. Record compiler warnings
(including work-division/provenance warnings) rather than treating captured
allocations as correctness evidence.
For repeatable measurements, pin the compile cache and solver settings explicitly
before launching the CLI; for example:

```bash
export LAYOUT_SOLVER=cpsat CO_OPTIMIZING_LX_PLANNING=1 LX_PLANNING=1
export DXP_LX_FRAC_AVAIL=0.45 SENCORES=32 SPYRE_NUM_CPUS=8
export TORCHINDUCTOR_CACHE_DIR="$RUN/torchinductor-cache"
export TORCH_COMPILE_DEBUG=1
export TORCH_COMPILE_DEBUG_DIR="$RUN/torch_compile_debug"
```

Pass the exact interpreter and module path expected by the model:

```bash
python "$TOOLS/capture.py" --output-dir "$RUN/capture" -- \
  /path/to/python /path/to/run_model.py --your-model-args
```

Use a new empty `--output-dir` per capture run so records from multiple
processes/configurations cannot be mistaken for one capture set.

`capture.py` writes:

- `capture/allocations.<pid>.jsonl`: one complete JSON object per
  solve, with graph identity, solver, per-buffer host and Spyre layout metadata
  where available, producer/consumer graph-op indices, operation origins,
  allocation-tick timeline, address watermark, capacity, and invariant flags;
- `capture/processes.<pid>.jsonl`: confirms which Python processes loaded the
  hook; a `capture_failed` entry with traceback flags an omitted graph record
  without interrupting compilation;
- `capture/run.json`: command, working directory, Python executable and key
  compile/allocation environment values;
- `capture/command.log`: target stdout and stderr.

For a command that spawns several Python processes, parse every
`allocations.<pid>.jsonl` separately. `parse.py` accepts one capture file at a
time; give each process a separate output directory so one summary does not
overwrite another:

```bash
for capture in "$RUN"/capture/allocations.*.jsonl; do
  pid=${capture##*.}
  pid=${pid%.jsonl}
  python "$TOOLS/parse.py" "$capture" --output-dir "$RUN/parsed-$pid"
done
```

Inspect each `processes.<pid>.jsonl` for `capture_failed`. A successful target
command alone does not show that every process wrote a complete capture.

### 2. Parse and validate the raw records

```bash
python "$TOOLS/parse.py" "$RUN/capture/allocations.<pid>.jsonl" \
  --output-dir "$RUN/parsed"
```

The command validates JSON/schema, solver identity, graph operation counts,
resident-buffer spans, global watermark, and per-operation watermarks at their
allocation ticks. A transfer-only tick can set a global peak above the maximum
sampled at graph operations. A valid run exits zero and writes:

- `parsed/summary.json`: one row per captured graph with operation/source
  coverage, resident/nonresident counts (nonresident does not imply HBM
  placement), watermark, capacity and fraction;
- `parsed/graphs.tsv`: compact spreadsheet-friendly view.

Invalid records produce an error and nonzero exit; fix or explain them before
plotting or reporting. `plot.py --record N` selects a capture record by its
zero-based line order in the JSONL.

Select the largest recorded watermark from the parsed summary rather than
guessing from the order in the command's output:

```bash
python -c 'import json,sys; rows=json.load(open(sys.argv[1]))["records"]; print(max(rows,key=lambda row:row["global_watermark_bytes"])["capture_record_index"])' "$RUN/parsed/summary.json"
```

### 3. Plot every graph or select individual records

Render every valid record:

```bash
python "$TOOLS/plot.py" "$RUN/capture/allocations.<pid>.jsonl" \
  --output-dir "$RUN/plots"
```

Render one record with `--record N`; repeat the option in the **same invocation**
to render a subset into one indexed output directory:

```bash
python "$TOOLS/plot.py" "$RUN/capture/allocations.<pid>.jsonl" \
  --output-dir "$RUN/plots" --record 7 --record 12
```

The plotter uses only Python's standard library plus the project's `regex`
dependency; it does not require Matplotlib. Each rendered graph produces an
interactive offline HTML allocation map, HTML operation ledger, TSV operation
ledger, and JSON graph summary.
`plots/manifest.json` indexes the records selected in that invocation; a later
invocation using the same output directory replaces the manifest even though
previously rendered files remain. Use one invocation for the full selection or
separate output directories. The plotter uses the parser's CP-SAT, watermark,
timeline, and capacity validation before rendering. Blue
rectangles are ordinary LX-resident buffers; orange marks ordinary buffers
reaching the highest LX address, while teal identifies synthetic relayout
buffers (with an orange outline if at the highest address). The red line is
the highest live LX address at each tick; the dashed line is planner capacity.
Both plots display numeric allocation ticks on aligned x-axes. The operation
strip uses a separate repeating palette keyed to operation type. The operation
ledger includes active resident buffers, operation watermark, FX source files,
code, and operation names where available.

The interactive map, nonresident-buffer view, searchable table, details panel
and keyboard controls are described in `tools/lx_planning/allocation_maps/README.md`.

### 4. Agent-authored Markdown report — agent-dependent

Do not add a Markdown-report generator to the standalone CLIs. When the user
asks for a written report, inspect `parsed/summary.json`, the raw capture JSONL,
`capture/run.json`, and relevant compile logs. Write `report.md` manually,
recording:

- workload, shapes/dtypes, compile controls, device/runtime, repository
  revisions, commands, and number of capture runs;
- captured graph inventory and operation/source coverage;
- highest watermarks and capacities, with links to the interactive HTML, ledger,
  and TSV;
- CP-SAT and invariant validation status;
- interpretation limits: static planner address extents, no inference of runtime
  LX occupancy, final instruction schedule, dynamic transactions, or aggregate
  live peak across graphs.

Never treat plot generation or non-empty captures as correctness proof. State
whether numerical correctness was independently checked and with what method.
