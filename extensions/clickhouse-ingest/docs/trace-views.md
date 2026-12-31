# Trace values: per-step and per-span views (schema 87, 90), and per-kernel cost records

A multi-rank decode trace is stored as values in `benchmark_runs` (no new base table; schema 90 optionally adds a copy of the unnested spans): one row per (rank, prompt, repeat) of a
`step_trace` benchmark holds aligned arrays (`step_index`, `step_kind`, `cold`, one array per signal) plus `summary.<kind>.<signal>`
and `headline.<kind>.<signal>`; one row per (span pattern, rank, prompt, repeat) of a `span` benchmark holds `step, seq, parent_seq,
depth, layer, start_ns, dur_ns`. Both record types are in `benchmark_excluded_record_types`, so trend, compare and verdict views skip them.

| View | One row per | Use |
|---|---|---|
| `v_bench_step_records` | rank x step | the unnested arrays; `metrics` map, the four role columns, rules |
| `v_bench_step_rank_agg` | step | cross-rank value of each role (total max, others mean unless `agg.<signal>` says otherwise), slowest / fastest / awaited rank |
| `v_bench_step_lag` | rank x step | total minus the fastest rank, wait spread, awaited rank |
| `v_bench_step_headline` | (run, benchmark, repeat, prompt, kind) | median of the cross-rank total over warm steps, rank medians, skew; NULL without a warm step |
| `v_bench_step_outliers` | slow step | modified z > 3.5 per rank and kind, excess split wait / compute / host |
| `v_bench_rank_coverage` | (run, benchmark, repeat, prompt) | ranks present against `run.world_size` |
| `v_bench_spans` | span | the span arrays unnested with lane, name and case id |
| `v_bench_spans_fast` (90) | span | the same rows from `bench_span_values` |

Signals are named by run props (`role.total|wait|compute|busy`, `agg.<signal>`); nothing in the views names a signal. Always filter by
`run_id`: the filter reaches the aggregation under each view. Invalidated repeats are dropped.

## Writing the rows

`python -m spyre_clickhouse_ingest.trace_bundle trace.json --out DIR --artifact-id UUID --arch ARCH` turns a neutral trace description
into a `benchmarks` bundle, one results file per (rank, prompt, repeat) (the writer folds rows of one benchmark within a file), then
`results --from-bundle DIR`. The description format is in the module docstring; `tests/trace_fixture.py` is a worked example.

## The serve-step producer (`step_trace`)

A serve run's step axis needs no profiler. `vllm serve --enable-logging-iteration-details` logs one line per engine iteration into
the case's `<case>_server.log`, and `step_trace` turns those lines into a description for the command above -- three commands end to end:

```
python -m spyre_clickhouse_ingest.step_trace CASE_server.log --out DIR --case CASE --world-size N \
    --measured-run-id MEASURED_RUN_UUID
python -m spyre_clickhouse_ingest.trace_bundle DIR/trace.json --out BUNDLE --artifact-id UUID --arch ARCH
python -m spyre_clickhouse_ingest results --from-bundle BUNDLE
```

| it writes | holds |
|---|---|
| `step_ms` (role `total`, rule `max`) | the engine iteration, host and device together -- *not* `torch_spyre_ms`, which is the region inside a step |
| `ctx_requests`, `ctx_tokens`, `gen_requests`, `gen_tokens` | unitless counts of what the iteration was asked to do; no role, they are what tells a slow prefill from a slow decode |
| `kind` | `ttft` when the iteration admitted any context request (continuous batching lets one carry both), else `itl` |
| `cold` | the first step of each kind: the first token pays the prefill, the first decode step pays the expansion |

**One rank, whatever the tensor parallelism.** One engine process logs these, so a trace read from the log is rank 0 alone and
`v_bench_rank_coverage` reports a `tp4` case as 1 of 4 present. That is the honest state of the log route; the sidecar route below
reports every rank. **One engine, too:** two engines logging into one file are two step series, and a mixed log is refused unless
`--engine` names one. A log holding two server runs (the iteration counter restarts) is refused outright.

Dropped and counted, never silently: an iteration marked `(dummy)` is a step the scheduler synthesised rather than work the model did,
and vLLM's timing half is conditional, so an iteration can be logged with no elapsed time at all. Neither is a step. The engine's own
counter runs across both kinds, so each kind is re-indexed from zero -- schema 87 wants `(kind, step_index)` unique within a rank.
Note that `v_bench_step_records.step` numbers only `itl`: every prefill step is labelled `ttft`, so select a particular one by
`step_index`.

### The per-rank sidecar (`step_trace.rank<N>.<pid>.jsonl`)

**Off cuda the log route has nothing to store.** `VllmConfig.gpu_iteration_timing` ends in `device_type == "cuda"`, so on Spyre the
`Iteration(...)` line never carries its elapsed-time clause and every fold of such a log fails with *no timed engine iteration was
logged*. spyre-inference therefore times each step in the worker and appends one JSON row per step to
`step_trace.rank<N>.<pid>.jsonl` beside the server log, in the case's `raw/repeat-NNN/`. `step_trace` reads those files **in
preference to a log in the same path** -- the positional argument is a log, a sidecar or a directory of either, and `--source`
(`auto`, the default, `log`, `sidecar`) overrides the choice. The signals, `kind`, `cold` and the per-kind re-indexing are the log
route's; only the input differs, and `reporter_version` (`spyre-worker-step-trace-1` against `engine-iteration-details-1`) tells a
reader which one a row came from.

Every rank of the world, so a `tp4` case reads as 4 of 4 present and `v_bench_step_rank_agg` has a real cross-rank `max` to take.
What the files do not say, the reader decides:

- **Two pids for one rank** are a cold-warm case's two server starts into one directory. The pid with the most rows wins, ties going
  to the newest: the cold start serves no request, so its file holds a handful of rows or none. The choice is per rank, since the
  ranks are separate processes whose pids nothing could match up across ranks.
- **Sidecars in two directories** under one path are two repeats, and are refused as two server logs are.
- **A short rank** lost its buffered tail when the server was killed, so the ranks of a repeat are cut to the shortest of them --
  `trace_bundle` wants one `(kind, step_index)` set across them. The count trimmed is reported. A rank that recorded nothing at all
  while the others did is refused instead: those files are not one server run's.
- **A torn or ill-shaped row** -- a half-written last line, a kind that is not `ttft`/`itl`, a `step_ms` that is not a finite number
  -- is dropped and counted, like a dummy iteration on the log route. An index that restarts inside one pid's file is refused.

### Linking a step trace to the run it measured

The step rows land under a **run of their own** and carry the measured run as a pointer:
`benchmark_runs.props['run.measured_run_id']`, written by `--measured-run-id` (`measured_run_id` in the trace description) on
every step *and* span row of the bundle. Omitted entirely when not passed, so a trace without it is byte-for-byte what it was.

**Sharing the measured run's `run_id` is impossible, not merely discouraged.** `bundle.existing_run` reads
`props['bundle_sha256']` from every `artifact_results` row of a run, and the measured run's own verdict is always one of them, so a
second bundle against that `run_id` raises `run ... is already recorded by another run or bundle` and exits 2. `--append-to-run`
fails on the kind mismatch, and an xml-route run is refused the same way (an empty digest is still a digest). Hence the pointer.

**The join is the reader's job.** Nothing in schema 87 or 90 exposes the prop -- the views select the `run.*` props they name, and
this is not one of them -- so a dashboard reads it straight off the base table:

```sql
SELECT DISTINCT run_id FROM benchmark_runs WHERE props['run.measured_run_id'] = {measured:String}
```

`run_id` is stored canonical (lowercase, hyphenated) however the flag was spelled, so the comparison above needs no normalising.
A measured run with no step trace yields nothing, which is the honest answer; a step run never resolves to more than one measured
run, because one trace is one serve case.

## The optional span table (90)

A sandbox seeded from prod fills the table by itself: seeding is an INSERT SELECT into `benchmark_runs`, which fires the MV. `mv_bench_span_values` copies the unnested spans of every `benchmark_runs` row inserted after it exists. Create it before the first span
row; for rows already present run once
`INSERT INTO bench_span_values SELECT <the SELECT of mv_bench_span_values, with FROM benchmark_runs AS r>` (the table collapses re-inserts
by newest `audit_timestamp`). Without the file nothing breaks: `v_bench_spans` reads the same data from `benchmark_runs`.

## Per-kernel cost records (`record_type` kernel_cost)

What the cost model *predicted* for a compiled kernel, as the counterpart to the measured
`trace_kernel` rows a profiled run writes. No new table and no view: one `benchmarks` /
`benchmark_runs` row per kernel, in `benchmark_excluded_record_types` like the trace types, so no
trend, verdict or backend-compare view counts a prediction as a measurement.

| slot | holds |
|---|---|
| `name` | `kernel/<provenance_key>` |
| `props` (identity) | `record_type` = `kernel_cost`, `provenance_key` -- nothing else |
| `measurements` | `predicted_us`, `hbm_read_bytes`, `hbm_write_bytes`, `lx_bytes`, `macs`, `cores`, `ops`, `buffers`, the roofline constants the prediction used (`bw_peak_gbps`, `mac_peak_per_core_ns`, `fill_ns`), and `priced` (1, or 0 for a row that carries only a `reason`) |
| run props | `reason`, `kernel_name` (this compile's raw name -- `raw_kernel_name` in the enriched view), `aten_ops`, `cost_v`, `groups` |

**Join on `provenance_key`, never on the kernel name.** The key is a content hash of the finalized
OpSpec tree (torch-spyre's `kernel_provenance`), so it is the same in every process and every run
that compiled that kernel, and one row describes it everywhere -- the join needs no shared
`run_id`. A kernel name recurs across the graphs of one process and its token changes on every
recompile, which is why neither it nor `reason` is in the identity props: hashing them would split
one kernel into several `benchmark_id`s.

`reason` says how much of the kernel was priced (`ok`, `partial`) or why nothing was
(`no_report` -- a replay from the FX graph cache, `no_buffers`, `unmatched`, `unattributed`). An
unpriced kernel is stored as a `priced = 0` row rather than dropped, so a blind spot in the model
is countable instead of looking like coverage.

## Writing the cost records

`TORCH_SPYRE_KERNEL_COST_DIR` makes each compiling process append to
`kernel_cost.<pid>.jsonl`. Then

```
python -m spyre_clickhouse_ingest.kernel_cost SIDECAR_DIR --out DIR
results --kind benchmarks --benchmarks-dir DIR --component torch-spyre --artifact-id UUID --arch ARCH
```

folds those files by key (a run writes one per worker pid, and a cache replay repeats a key:
of the records for one key the one that priced the most of it is kept) and records them. In
torch-spyre, `make bench-kernel-cost` is both steps. A torn last line from a process killed
mid-append is skipped and counted, not fatal.

## Compile cost records (`record_type` compile_pass)

How much of a build's nightly went into *compiling*, beside the per-kernel predictions above.
Same treatment: no new table and no view, and `compile_pass` is already in
`benchmark_excluded_record_types`, so a slower compile never reads as a slower kernel.

A vLLM trace already writes `compile_pass` rows per run; these are the perf suite's per *build*,
and the two do not collide -- a trace reader selects by the `run_id`s of its own trace heads.

| scope | `name` | identity props | measurements |
|---|---|---|---|
| `run` | `compile/total` | `record_type`, `scope` = `run` | `total_s`, `frontend_s`, `backend_s`, `n_processes`, `cache_entries`, `cache_hits`, `cache_misses` |
| `process` | `compile/op/<op>` | plus `op`, `input_shapes` | the same, for that op |
| `pass` | `compile/pass/<op>/<Pipeline>:<pass>` | plus `pass`, `pipeline` | `self_s` |

`pass` and `self_s` are the slots the vLLM trace's compile rows already use, so one reader serves
both. `iterations` counts the processes a row was folded from.

**`total_s` is not the sum of the pass times.** It includes the backend compile, which is not a
pass, and pass times are *self* time so that nesting does not double-count. `frontend_s` is
`total_s - backend_s`, a subtraction rather than a span of its own.

**An empty pass set is a real result, not a gap.** A compile served by a warm Inductor FX or Spyre
kernel cache runs no pass at all. A row's `source` run prop says `no_compile_trace` when no
profiled run compiled.

## Writing the compile records

`--compile-dir` makes each perf-suite worker write `compile_summary.<pid>.json`. Then

```
python -m spyre_clickhouse_ingest.compile_cost SUMMARY_DIR --out DIR
results --kind benchmarks --benchmarks-dir DIR --component torch-spyre --artifact-id UUID --arch ARCH
```

In torch-spyre, `make bench-compile-cost` is both steps, and the nightly cell of
`bench-on-demand.yml` runs it: collecting turns torch-spyre's compile spans on for every compile,
which is cadence work rather than every-run work (`SPYRE_PERF_COMPILE_REPORT=1`). A summary a
worker was killed mid-write of is skipped and counted, not fatal. A process is folded into its
`(op, shape)`, never kept per pid -- a pid is not stable across nights, so a row keyed by one
could never form a series.
