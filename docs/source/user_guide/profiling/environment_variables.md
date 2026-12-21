# Environment Variables for Profiling

**Stack:** torch-spyre (new, Inductor-based).

Variables that affect profile capture, telemetry, and observability.
Debug-oriented variables (`TORCH_SPYRE_DEBUG`, `TORCH_COMPILE_DEBUG`,
`TORCHINDUCTOR_FORCE_DISABLE_CACHES`, `INDUCTOR_PROVENANCE`,
`TORCH_TRACE`) live under [Debugging](../debugging/index.md); the FFDC
table below re-lists `TORCH_COMPILE_DEBUG` only to note its effect on
captured artifacts.

## Logging

| Variable | Effect |
|---|---|
| `SPYRE_LOG_FILE=path/to/file.log` | *Deprecated*. Mapped to the top-level `spyre` logger file handler. Redirects Spyre Inductor log output to a file |
| `TORCH_LOGS="+torch_spyre.inductor"` | Preferred logging control (DEBUG level). Accepts `torch_spyre.*` namespaces |
| `TORCH_LOGS="torch_spyre.inductor"` | Same as above but at INFO level (no `+` prefix) |
| `TORCH_LOGS="-torch_spyre.inductor"` | Sets to ERROR level (suppresses INFO/DEBUG) |
| `TORCH_LOGS="+inductor"` | Verbose PyTorch Inductor logging |
| `TORCH_SPYRE_DOWNCAST_WARN=0` | Suppress `int64 → int32` downcast warnings |

### Programmatic Configuration

For log levels not supported by `TORCH_LOGS` (WARNING, CRITICAL, DISABLED), use the
programmatic API:

```python
from torch_spyre import logging_config

# Set any log level programmatically
logging_config.set_log_level('spyre.inductor', 'CRITICAL')
logging_config.set_log_level('spyre.runtime', 'WARNING')
logging_config.disable('spyre.execution')  # DISABLED level

# Convenience functions
logging_config.enable('spyre.inductor')   # INFO level
```

**Per-pass DEBUG logging** requires setting both the log level and pass filter:

```python
from torch_spyre import logging_config

# Enable DEBUG level for passes
logging_config.set_log_level('spyre.inductor.passes', 'DEBUG')

# Configure which passes to log
logging_config.set_log_passes('all')                              # All passes
logging_config.set_log_passes('split_multi_ops,insert_restickify') # Specific passes
logging_config.set_log_passes('')                                  # Disable

# Query current configuration
level = logging_config.get_log_level('spyre.inductor.passes')
log_passes = logging_config.get_log_passes()
```

Available levels: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`, `DISABLED`

**Note:** Use internal `spyre.*` namespace in programmatic calls, not `torch_spyre.*`.
The `torch_spyre.*` namespace is only for the `TORCH_LOGS` environment variable.

## Compiler configuration

| Variable | Effect |
|---|---|
| `SENCORES=<1..32>` | Number of Spyre cores to target (default 32) |
| `SPYRE_DEVICE_AGNOSTIC_CACHE=1` | Key a graph on the current card without the device index, and have its generated code allocate on the card of the process that loads it, so processes on different cards (TP ranks) share one FX graph cache entry. Assumes one card per process and `torch._inductor.config.wrap_inductor_compiled_regions` off. A graph that names another card keeps its device in the key, and code that still names a card is not cached. Off by default |

## Declared-range checks

Report when a size range declared with `tensor.to("spyre", dynamic=...)` is not
served by one compiled program. An unknown value falls back to `warn`.

| Variable | Effect |
|---|---|
| `TORCH_SPYRE_NARROWING_CHECK` | After each compile, report guards that reject some declared sizes. `warn` (default), `error` (stop the compile), `off` |
| `TORCH_SPYRE_RECOMPILE_CHECK` | Report a recompile while a declared input has a declared size. `warn` (default), `error` (stop the recompile), `all` (every recompile of user code), `off` |

## Compile-time timing

Measures how long the compiler frontend takes, per pass pipeline and per
pass, with the graph size each pass saw. This is compile time, not runtime:
nothing here reports how long a kernel takes on device.

| Variable | Effect |
|---|---|
| `TORCH_SPYRE_TIMING=1` | Record structured frontend compile timings (default off) |
| `TORCH_SPYRE_TIMING_OUT=path/rec.json` | Write the record to `path/rec.<pid>.json` at process exit. Empty keeps events in memory only |
| `TORCH_SPYRE_TIMING_TRACE=1` | Also show each timed region as a span in a `torch.profiler` trace (default off). Independent of `TORCH_SPYRE_TIMING` |

```bash
TORCH_SPYRE_TIMING=1 TORCH_SPYRE_TIMING_OUT=/tmp/rec.json python3 my_model.py
# -> /tmp/rec.<pid>.json
```

### Compile timings in a profiler trace

With `TORCH_SPYRE_TIMING_TRACE=1`, the regions in the tables below are also
spans in a running `torch.profiler` trace, apart from the two exceptions
listed after the example. A span has the same name as its
region (`pipeline:...`, `pass:...`, `stage:...`), uses category `cpu_op`, and
sits on the row of the thread that compiles. It nests under PyTorch's own
`... (dynamo_timed)` compile spans, so one trace shows the compile and the
kernels it produced:

```python
import os
os.environ["TORCH_SPYRE_TIMING_TRACE"] = "1"  # or set it in the shell

import torch
from torch.profiler import ProfilerActivity, profile

model = torch.nn.Sequential(
    torch.nn.Linear(128, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128)
).half().to("spyre").eval()
x = torch.randn(2, 128, dtype=torch.float16, device="spyre")
compiled = torch.compile(model)

activities = [ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]
with torch.no_grad(), profile(activities=activities) as prof:
    compiled(x)  # the first call compiles; profile it
prof.export_chrome_trace("trace.json")
```

- Spans appear only for compiles that run while the profiler records. A
  `schedule` that skips the first steps misses the compile, and a warm cache
  skips the passes entirely, so profile the first call of a cold compile
  (`TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`).
- This does not need `TORCH_SPYRE_TIMING`. Set both to get the trace and the
  JSON record from one run.
- The metadata a region starts with, such as `kernel` on per-kernel stages and
  `input_operations` / `input_nodes` on passes, becomes span `args` only with
  `profile(record_shapes=True)`, as the profiler requires. What a region adds
  when it ends (`output_operations`, `output_nodes`, the analysis-call counts)
  is in the JSON record only. Values the profiler cannot hold (an int wider
  than 64 bits, `nan`, `inf`, a sympy expression) are passed as strings, and
  `None` is left out. In strings, control characters become spaces, `"`
  becomes `'` and `\` becomes `/`, because the profiler writes string args
  into the trace without escaping them.
- By default only the thread that started the profiler records spans, as for
  every `torch.profiler` span: a region timed on another thread is in the JSON
  record but not in the trace, unless the profiler was started with
  `experimental_config=torch._C._profiler._ExperimentalConfig(profile_all_threads=True)`.
  Compiles run on the calling thread.
- Work in Inductor's compile worker processes is not in the trace, because the
  profiler records this process only. With Inductor's default in-process
  compile, the frontend passes all run in this process.
- `stage:torch:*` regions are not repeated as Spyre spans. Each mirrors a
  PyTorch phase that already has a span while a profiler records, named after
  the phase without the prefix: `stage:torch:entire_frame_compile` is the span
  `entire_frame_compile`. Many phases also have a `<key> (dynamo_timed)` span,
  such as `_compile.compile_inner (dynamo_timed)`.
- `stage:SpyreAsyncCompile:backend_compile` is not a span either. When the
  backend runs in this process (one compile thread, or the KTIR path), its
  call already has a `dbo-opt:<kernel>` span, with or without this setting.
  With more than one compile thread, Inductor's worker processes run the
  backend, so neither is in the trace; the time the compile spends waiting
  for them is PyTorch's `async_compile.wait` span.
- With no profiler recording, the setting adds nothing measurable to a
  compile. While one records, each span's open and close is counted in the
  enclosing region's `inclusive_ns` and `self_ns`, so compare a JSON record
  taken with spans only against another taken with spans; for a baseline,
  record without a profiler.

Each event carries `inclusive_ns` and `self_ns` (inclusive minus direct
children), so a pipeline total and its per-pass breakdown can be read from
one record. Event names have three shapes:

| Name | Region |
|---|---|
| `pipeline:<PipelineClass>` | One pass pipeline, start to finish |
| `pass:<PipelineClass>:<pass_name>` | One pass within it |
| `stage:<Owner>:<what>` | Anything else that is timed |

The `stage:` regions are:

| Name | Region |
|---|---|
| `stage:compile_fx:spyre_compile` | One whole Spyre compile; every other region in this table nests inside it |
| `stage:CustomPreSchedulingPasses:pass_loop` | The pre-scheduling pass list |
| `stage:CustomPreSchedulingPasses:validate` | The operation-order check after the last pass |
| `stage:CustomPreSchedulingPasses:cost_model` / `:cost_dump` | Predicted-runtime report and its per-op dump |
| `stage:CustomPreSchedulingPasses:finalize_work_division` | Work-division ownership handoff to the scheduler |
| `stage:CustomPreSchedulingPasses:log_before` / `:log_after` | The IR dumps, only when INFO logging is on |
| `validate:CustomPreSchedulingPasses:<pass>` | The operation-order check after one pass, only with `SPYRE_VALIDATE_EVERY_PASS=1` |
| `stage:optimize:<step>` | One step of the `optimize` pass: `generate`, `tiling_menus`, `build_options`, `decide`, `replan`, `apply_plan`, `elide_read_copies`; a run records only the steps it takes. Inside `generate`: `build_optimization_graph`, `tile_span_overflow`, `plan_sharded_hbm`, `divide_work`, `report_output_layouts` |
| `stage:CoOptimizingAllocator:span_overflow_tilings` | Under CP-SAT with span-overflow tiling on: the span-overflow planner and the menus it gives the solve, before the boxes are built (`meta` counts the ops with a menu and the groups left to the solve or kept from it) |
| `stage:Scratchpad:run_passes` | Saving and restoring LX around opaque device calls, if the solver type asks for it; recorded once per plan either way |
| `stage:Scratchpad:prepare_buffers` | The drain plans and the boxes, built over the optimization graph |
| `stage:Scratchpad:build_solver` / `:solve` | Building the solver family and its solve; absent when a greedy routine placed every box or nothing was left to solve |
| `stage:Scratchpad:cpsat_solve` | The CP-SAT engine's own search, inside `:solve`, without the Python that builds the model |
| `stage:Scratchpad:finalize_relayout` / `:post_solve` / `:spill_reasons` / `:push_allocation` / `:log_pinning` / `:elide_read_copies` | The steps of `apply_plan`, which writes the plan to the graph |
| `stage:GraphLowering:update_scheduler` | Upstream scheduler construction |
| `stage:SpyreAsyncCompile:generate_bundle` / `:generate_ktir` | Backend-input generation, per kernel |
| `stage:SpyreAsyncCompile:kernel_provenance` | Kernel provenance descriptor, per kernel |
| `stage:SpyreAsyncCompile:backend_compile` | The backend compiler, per kernel (named in `meta.tool`); distinct from [`stage:torch:backend_compile`](#upstream-pytorch-phases) |
| `stage:SpyreAsyncCompile:prepare_kernel` | Loading the backend's output |
| `stage:SpyreAsyncCompile:backend_skipped` | Marker where the backend was skipped; its duration is not a measurement |

**Frontend time is a subtraction, not a span**, because the backend runs per
kernel from inside codegen:

```
pre_backend = stage:compile_fx:spyre_compile
              - sum(stage:SpyreAsyncCompile:backend_compile under that compile)
```

A process that compiles several graphs has one `spyre_compile` event per
compile, so group by it rather than summing the whole record.

`backend_compile` is recorded only when the backend runs in-process. With more
than one compile thread the work goes to a pool worker, which does not share this
recorder, so no `backend_compile` event is emitted and the subtraction above
would charge the backend to the frontend. Measure with a single compile thread.

### Upstream PyTorch phases

PyTorch's own compile phases are recorded as `stage:torch:<phase>`, under the
names PyTorch times them with, so the full set depends on the PyTorch version.
These four are checked by torch-spyre's tests:

| Name | Region |
|---|---|
| `stage:torch:entire_frame_compile` | Dynamo, one whole frame |
| `stage:torch:create_aot_dispatcher_function` | AOTAutograd |
| `stage:torch:GraphLowering.run` | Lowering |
| `stage:torch:GraphLowering.codegen` | Codegen |

`stage:compile_fx:spyre_compile` runs inside Dynamo's
`stage:torch:entire_frame_compile`, so it has a parent: find each compile by
name, not by looking for root events. AOTAutograd, lowering and codegen run
inside `spyre_compile` and count toward `pre_backend`. Dynamo's own tracing and
guard building run outside it and do not.

`stage:torch:backend_compile` is Dynamo's call into Inductor, which encloses the
whole compile. It is not the Spyre backend, so match
`stage:SpyreAsyncCompile:backend_compile` exactly rather than by its last
segment.

A phase can nest inside itself: `GraphLowering.run` recurses into while-loop
bodies and subgraphs. Take the outermost one's `inclusive_ns` rather than
summing them.

Compiles that are not for Spyre are recorded too, as phase trees with no
`spyre_compile` inside them.

### Skipping the backend

The backend compiler -- `dbo-opt`, by either the sdsc or the `TORCH_SPYRE_KTIR=1`
route -- is invoked once per kernel and usually dominates compile
wall time, so paying for it on every frontend measurement is what makes a sweep
expensive. `TORCH_SPYRE_FRONTEND_ONLY=1` runs the frontend in
full -- all pass pipelines, scheduling, codegen, and backend-input generation --
and stops at each per-kernel backend invocation:

```bash
TORCH_SPYRE_FRONTEND_ONLY=1 TORCH_SPYRE_TIMING=1 \
  TORCH_SPYRE_TIMING_OUT=/tmp/rec.json \
  TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 python3 my_model.py
```

The compile produces **no runnable kernel**: calling one raises a `RuntimeError`
naming the variable and the bundle directory. Use it to measure, never to run --
and to measure several graphs in one process, trigger compilation without
executing the result, since the first call is what raises.

**Disable caches when measuring**, with
`TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`. A cache hit skips the frontend
altogether, so `stage:compile_fx:spyre_compile` would time a cache lookup and
the record would still look valid -- which is what the second iteration of a
sweep does by default.

The Spyre kernel cache (`SPYRE_KERNEL_CACHE=1`) is forced off for the whole run,
so the mode needs no flag of its own. A cache hit returns a compiled kernel
without running bundle generation or the backend, leaving nothing to measure
while still handing back a runnable kernel -- and a bundle with no backend output
must never be committed, because a cache entry that already exists causes every
later complete compile for that key to be discarded.

Caches stay usable afterwards. Each kernel's bundle goes to a fresh directory,
and the generated wrapper re-enters the backend step on a cache reload, so a
normal run reusing the same `TORCHINDUCTOR_CACHE_DIR` still compiles and runs.

The record makes the difference explicit. A normal compile carries one
`stage:SpyreAsyncCompile:backend_compile` event per kernel; a frontend-only
compile carries `stage:SpyreAsyncCompile:backend_skipped` instead. Every record
states the mode in its metadata (`frontend_only: true` or `false`) whether or not
a kernel was skipped, and a frontend-only one also lists
`backend_skipped_kernels`, so a truncated compile can never be mistaken for a
fast one.

What it does not measure: the backend itself, kernel execution, and anything a
later pass would have learned from a compiled artifact. Bundle generation is
inside the boundary, not outside it.

Each pipeline and pass event also carries `meta` with the graph size it saw
(`input_nodes` / `output_nodes`, or `input_operations` / `output_operations`
for the pre-scheduling pipeline) and counts of the analysis calls it made.
Timing says a pass is slow; the counts say how many times it asked the same
question, and unlike a duration they are reproducible to a fraction of a percent. A counter that
did not move is omitted rather than recorded as zero.

| Counter | Meaning |
|---|---|
| `read_writes.requests` | Calls to the memoized `op_read_writes` helper: how many times the pass asked |
| `read_writes.misses` | Of those, the ones the per-op memo could not serve |
| `read_writes.extractions` | `ComputedBuffer.get_read_writes` invocations -- the sympy dependency extraction that actually costs something, including callers that bypass the memo |
| `read_writes.extract_ns` | Nanoseconds spent inside those extractions, so a count can be sized rather than guessed |
| `device_coordinates` | Device-space coordinate constructions |
| `host_coordinates` | Host-space coordinate constructions |
| `cpsat.solves` | CP-SAT solves in LX planning: one per graph with the cost objective, one per stage with the ladder objective it falls back to |
| `cpsat.variables` | Variables of those solves' models, summed |
| `cpsat.constraints` | Constraints of those solves' models, summed |
| `cpsat.table_entries` | Entries of those models' look-up constraints, summed: each element constraint's list and each table constraint's rows. `cpsat.constraints` counts each such constraint once, however long its list |
| `cpsat.division_candidates` | Candidate core divisions the joint solve chooses from, over all its buffers |

The `cpsat.*` counters measure the size of the LX-planning solve rather than
analysis calls. `tests/inductor/test_solver_size_bounds.py` bounds them per
graph operation, and bounds how much they grow per operation when the graph
grows.

`read_writes.extractions` and `read_writes.extract_ns` cover
`ComputedBuffer.get_read_writes` only. The
scheduler extracts directly in `SchedulerNode._compute_attrs`, and so do several
`ir.py` classes (`Loops`, `BaseView`, `TemplateBuffer`), so `extractions` is a
lower bound on dependency extraction and `extract_ns` a lower bound on its cost.

Read these against a baseline record of the same workload rather than in the
absolute. Most extractions come from callers that reach past the memo by design,
so misses sitting far below extractions is the normal state and not a finding; a
*change* in that relationship for one workload is. How much the memo absorbs is
requests against misses, not against extractions. Pipeline events carry the
inclusive total, the same way `inclusive_ns` does.

The counters are one process-wide, unsynchronized store. If two threads compile
at once (a multi-threaded server such as vLLM, say), each pass's counts include
the other compile's work, and a negative delta means another compile reset the
store mid-pass. Profile with a single compiling thread to get per-compile
figures.

### Timing the backend's passes

`dbo-opt` compiles each kernel in Inductor's compile-pool workers, which the
PyTorch profiler cannot see: a cold compile's trace shows the process waiting in
`async_compile.wait`, not what the backend spent that time on. To see it, set
`SPYRE_BACKEND_PASS_TIMING=1` (`1`/`true`/`yes` or `0`/`false`/`no`; anything
else is an error): each `dbo-opt` run is then recorded in

```text
<temp dir>/spyre-pass-timing-<uid>/<pid>-<ns>/<kernel>/<bundle dir name>/
    dbo-opt.span.rank<RANK>.json      when the dbo-opt process ran
    dbo-opt.passes.rank<RANK>.json    when each of its passes ran
```

where `<temp dir>` is Python's `tempfile.gettempdir()` (`$TMPDIR`, usually
`/tmp`), and `<pid>-<ns>` is one directory per process, the one that compiled:
its pid and the time of its first backend compile. `spyre-pass-timing-<uid>` is
made readable by its user only; if another user made it first, the runs go to a
new `spyre-pass-timing-<pid>-<ns>-*` directory instead, with a warning.

`dbo-opt.span.rank<RANK>.json` is written by torch-spyre for every run,
whatever its outcome: `start_ns` and `end_ns` in nanoseconds since the epoch
(wall clock), `duration_ns` (monotonic clock), `returncode` (`null` when
`dbo-opt` did not finish), `timed_out`, the kernel name, and the pid of the
process that ran `dbo-opt`. It covers what the pass trace cannot: the start-up
before the first pass and the exit after the last.

`dbo-opt.passes.rank<RANK>.json` is written by `dbo-opt` itself, through its
`--dbo-pass-trace-to` option, when it exits. It is Chrome-trace JSON: one event
per pass execution, with its start in microseconds since the epoch (wall
clock), its duration in microseconds, and the thread it ran on, including the
threads the programs of a bundle are compiled on.

Both are on the wall clock a profiler trace is on (`baseTimeNanoseconds`, plus
each event's `ts` in microseconds), so a trace exported with
`torch.profiler`'s `export_chrome_trace` (which `tensorboard_trace_handler`
also uses) gets them added as it is written: every run of this process's rank
that overlaps the trace becomes a process `dbo-opt: <kernel> (rank N)`, after
the trace's own, with a `dbo-opt run` row and one row per `dbo-opt` thread
(`main`, then `worker 1`, `worker 2`, … for the programs compiled in
parallel). A run that failed or timed out says so in its name. Adding them
never fails the export; a malformed record is skipped with a warning.

The option is in newer deeptools only. Whether the `dbo-opt` on `PATH` has it
is checked once per process, from its `--help`; when it does not, a warning is
logged and only the spans are recorded.

Each compile has its own bundle dir, so every run gets its own record, even
when ranks race to compile the same kernel or a kernel is compiled again.
`RANK` is the variable `torchrun` sets (`0` when unset). Records are kept
outside the Inductor and Spyre kernel caches, so cache entries are never
changed, and wherever Inductor puts its cache for a compile (with
`TORCHINDUCTOR_FORCE_DISABLE_CACHES`, a new directory each time). A trace gets
only the runs of the process that exports it, however many processes share the
machine (a forked child records apart from its parent). Records are never
removed: delete a `<pid>-<ns>` directory once its process has exited, or all of
`<temp dir>/spyre-pass-timing-<uid>` when no process of yours is recording.

A kernel found in the Spyre kernel cache (`SPYRE_KERNEL_CACHE=1`) runs no
`dbo-opt` and records nothing; an Inductor FX graph cache hit still runs
`dbo-opt` unless the Spyre kernel cache is on. To measure every kernel with the
Spyre kernel cache on, point `TORCHINDUCTOR_CACHE_DIR` at a new directory for the
run. When an exported trace gets no run, a warning, once per process, says where
the runs are recorded. The setting does not change the compiled code and is not part
of the cache key.

## Kernel cost sidecar

`TORCH_SPYRE_KERNEL_COST_DIR=dir` appends one JSON line per compiled kernel to
`dir/kernel_cost.<pid>.jsonl`, joining the kernel's `provenance_key` -- the key
the device trace carries -- to the analytical cost model's prediction for it.
Off by default, at the cost of one attribute read per kernel.

Each line carries `kernel`, `aten_ops`, and under `cost`: `predicted_us`,
`hbm_read_bytes`, `hbm_write_bytes`, `lx_bytes`, `macs`, `cores`, the `groups`
it was priced from, `ops`/`buffers` (how many of the kernel's buffers got
priced, out of how many it has) and `floor_inputs` (`bw_peak_gbps`,
`mac_peak_per_core_ns`, `fill_ns` -- the roofline constants).

These are **model outputs, not measurements**: they say what the cost model
predicted, which is the point of comparing them against a measured trace.

Join on `provenance_key`, not `kernel`: kernel names repeat across the graphs
of one process, and the key is what the device trace carries.

Each kernel is priced from the ops it actually holds, summed by buffer name,
not from the whole cost group those ops were grouped into. A cost group is the
kernel the backend was *predicted* to fuse; the backend can split one across
several real kernels, and crediting each of them the whole group would count
the same microseconds and bytes more than once.

`reason` says what happened:

| `reason` | Meaning |
|---|---|
| `ok` | Every buffer in the kernel was priced |
| `partial` | Some were not -- `ops` of `buffers`; the rest were unmodellable |
| `no_report` | No cost model report for this graph: a replay from the FX graph cache |
| `no_buffers` | The kernel's OpSpecs carry no IR provenance to join on |
| `unmatched` | A report exists, but none of its priced ops is this kernel's |
| `unattributed` | Its group was priced but the per-op breakdown could not be built |

`cost` is `null` for every reason but `ok` and `partial`, never a fabricated
zero.

Setting the directory runs the cost model pass quietly; `SPYRE_DUMP_COST` still
controls whether the report is printed. The setting is kept out of the FX graph
cache key, so turning it on does not invalidate cached kernels.

## FFDC (First Failure Data Capture)

| Variable | Effect |
|---|---|
| `TORCH_SPYRE_FFDC=1` | Opt in to automatic FFDC JSON reports on Spyre frontend-compile / backend-compile / runtime / unimplemented failures. Retrieve with `torch.spyre.get_diagnostic_report()`. Separate from `USE_SPYRE_PROFILER` (the `setup.py` Kineto build flag); this env var alone gates capture at runtime and is not set by default on pods. |
| `TORCH_COMPILE_DEBUG=1` | Optional. Writes `torch_compile_debug/` artifacts that FFDC links into `artifacts.paths` (see [FFDC user guide](ffdc.md)). Not required for capture. |

`DUMP_SPYRE_CODE` is snapshotted into the FFDC JSON if set; torch-spyre
does not read it. Bundle files (`sdsc_*.json`, `bundle.mlir`) come from
`generate_bundle()`, not from that variable.

See the [FFDC user guide](ffdc.md) for the enable → fail → retrieve →
triage workflow, report schema, and pod/CI usage.

## Device enumeration

Honored by the `flex` library itself (not read directly by torch-spyre)
when [`spyre_device_enum.cpp`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_device_enum.cpp)
calls `flex::getNumDevices()` to determine how many Spyre devices are
visible to the process:

| Variable | Effect |
|---|---|
| `FLEX_DEVICE` | Device type: `PF`, `VF`, or `MOCK`. Selects how device count is determined |
| `AIU_WORLD_SIZE` | Number of devices to use; caps the total device count (or is returned directly under `FLEX_DEVICE=MOCK`) |
| `SPYRE_DEVICES` | Comma-separated list of device indices to use (e.g., `0,2,3`); overrides the default enumeration |

Read directly by torch-spyre
([`spyre_guard.cpp`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/csrc/spyre_guard.cpp))
to pick the device for the current process:

| Variable | Effect |
|---|---|
| `LOCAL_RANK` | Per-process rank set by `torchrun`; used to select the device for each child process (defaults to 0 if unset). A thread first used after the runtime started gets the runtime's card instead |

Loading the backend reads none of the rank variables (`RANK`, `WORLD_SIZE`,
`LOCAL_RANK`, `LOCAL_WORLD_SIZE`) and does not start the device runtime, so it
does not open the card. This holds for both ways of loading it: `import torch`
with backend autoload on, and, with `TORCH_DEVICE_BACKEND_AUTOLOAD=0`,
`import torch_spyre` followed by `torch_spyre._autoload()` (the import alone
does not load the backend then). The variables are read when the runtime
starts, at the first device operation or at `init_process_group` with the
`spyreccl` backend, and again by spyre-comms when that process group is
created.

A launcher therefore only has to set the variables before either of those. It
does not need `TORCH_DEVICE_BACKEND_AUTOLOAD=0` to delay the load, nor to keep
a parent process that loads the backend off the card;
`tests/distributed/test_rank_env.py` checks this. Such a parent must still
avoid device operations, including `torch.manual_seed`, which seeds the Spyre
generator and so starts the runtime.

Set by the OpenShift AIU operator (or manually); not read directly by
torch-spyre's device-enumeration code:

| Variable | Effect |
|---|---|
| `PCIDEVICE_IBM_COM_AIU_PF` | Comma-separated list of PCI bus IDs assigned to the container; consumed by [`tests/oot_framework/run_test.sh`](https://github.com/torch-spyre/torch-spyre/blob/main/tests/oot_framework/run_test.sh) |
| `AIU_WORLD_RANK_<N>` | PCI bus ID bound to rank `N`; not consumed in-tree — it is scraped back out of pod logs after the fact by [`.github/scripts/parse_hw_failures.py`](https://github.com/torch-spyre/torch-spyre/blob/main/.github/scripts/parse_hw_failures.py) |

## Runtime / driver (for `aiu-smi` and `aiu-trace-analyzer`)

| Variable | Effect |
|---|---|
| `SENLIB_DEVEL_CONFIG_FILE=<path>` | Point the Spyre driver (`senlib`) at a config file enabling hardware-counter collection; required for `aiu-smi` |
| `DTCOMPILER_KEEP_EXPORT=true` | Keep compiler export directories around after a run; required for `aiu-smi` to report `rsvmem` and for `aiu-trace-analyzer` post-processing |
| `DEEPRT_EXPORT_DIR=<dir>` | Where the runtime / compiler write export artifacts; set to the same path in the workload and monitoring shells |
| `DTCOMPILER_EXPORT_DIR=<dir>` | Override the compiler export location (defaults to CWD when unset) |
| `DT_DEEPRT_VERBOSE=0` | Quiet runtime logs when capturing traces for `aiu-trace-analyzer` |

## Quick-reference recipes

### `aiu-smi` workload shell

```bash
export DTCOMPILER_KEEP_EXPORT=true
export SENLIB_DEVEL_CONFIG_FILE=$HOME/.local/etc/senlib_config_aiusmi.json
# Optional: co-locate compiler exports and aiu-smi lookups
export DEEPRT_EXPORT_DIR=$PWD
```

### `aiu-smi` monitoring shell (run in parallel)

```bash
export DEEPRT_EXPORT_DIR=$PWD   # matches the workload shell
aiu-smi
```
