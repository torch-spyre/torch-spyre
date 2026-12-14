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
