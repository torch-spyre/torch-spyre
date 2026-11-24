# Analytical Cost Model

The cost model predicts how long a compiled graph will take to run, from the loop-level
IR, without running it. It exists so the compiler can compare two candidate plans —
different coarse tile sizes, different work divisions, different scratchpad placements —
cheaply enough to do it during compilation.

This page documents the **standalone reporting pass** in `cost_model_pass.py`, reached through
`SPYRE_DUMP_COST`. It is **off by default** and adds nothing to a normal compile. Turning it on
**prints** a prediction and does nothing else — the pass never changes what gets compiled. The
estimate is also returned as a value, so a pass or a tool can read it during compilation and
choose between two plans; see
[Using it as an API during compilation](#using-it-as-an-api-during-compilation). Nothing in the
compiler consumes that report yet.

The `cost_model.py` *module* is a different matter: the co-optimizer builds a symbolic
`cost_expr` out of `predict_by_bundle`/`predict_bundles` and minimizes it, so the pricing this
page describes does drive compilation on that path — it is how core divisions and LX residency
get chosen. See [The co-optimizer](co_optimizer.md#cost-model) for how each
solver consumes the expression, [Joint core-division + LX placement](sa_co_optimization.md#the-objective)
for the simulated-annealing path, and
[CpSatLayoutSolver](scratchpad_planning.md#cpsatlayoutsolver) for the CP-SAT one.

> **Not to be confused with** `work_division.cost_model_matmul_division`, an unrelated
> model that chooses a matmul work division. This page describes the whole-program
> runtime model in `cost_model.py` and the reporting pass in `cost_model_pass.py`.

## Where it runs

The pass runs after LX planning and before the final Scheduler-boundary work-division
conversion, at the point where the loop-level IR is final: layouts resolved, restickify
inserted, coarse tiling applied, symbol-keyed work division committed, scratchpad placement
done. Nothing after this changes what the program moves or computes — only how it is
packaged into kernels.

```text
                        torch.compile
                              │
                              ▼
   FX graph ──▶ Inductor lowering ──▶ graph.operations   (loop-level IR)
                                              │
     ┌────────────────────────────────────────▼────────────────────────────┐
     │                    CustomPreSchedulingPasses                        │
     │  deadcode ▸ split_multi_ops ▸ layouts ▸ restickify ▸ coarse_tile    │
     │  ▸ work_division ▸ scratchpad_planning                              │
     └────────────────────────────────────────┬────────────────────────────┘
                                              │
                          ═══════════ IR IS FINAL HERE ═══════════
                          bytes, tiling and core division all settled
                                              │
                          cost_model_pass ◀───┘   off unless config.cost_model
                                  │                is set — otherwise it returns
                                  │                before touching the graph
                          dump_cost_model
                                  │
                  finalize Scheduler transport
                                  │
      ┌───────────────────────────┴──────┐
      │ group ops into the kernels the   │
      │ backend will fuse, then price    │
      │ each ONCE with cost_model.py     │
      └───────────────────────────┬──────┘
                                  ▼
                        ┌──────────────────┐
                        │   CostReport     │──────▶ printed breakdown
                        │  .total_us       │
                        │  .groups[]       │──────▶ returned to the caller,
                        └──────────────────┘        stored as last_cost_report
                                  ╎
                                  ╎ compare plan A vs plan B without compiling
                                  ╎ or running either — tile size, work division
                                  ╎ and scratchpad placement are all chosen in
                                  ╎ CustomPreSchedulingPasses, above
                                  └╌╌╌╌╌╌╌╌╌╌╌╌╌╌▶ back to pre-scheduling

                              Inductor Scheduler
                                      │
                                      ▼
                              spyre_fuse_nodes
                                      │
                                      ▼
                                  SuperDSC ──▶ DeepTools ──▶ device
```

The estimate returns to pre-scheduling because tile size, work division and scratchpad
placement are all decided there, so a planner can price two candidate plans before
committing to either.

## Turning it on

Set `SPYRE_DUMP_COST`, or patch the config directly:

| value | effect |
|---|---|
| unset, `""`, `0`, `false`, `off` | disabled — the pass returns before touching the graph |
| `1`, `true`, `yes`, `on` | print a per-kernel breakdown and the program total after pre-scheduling |

Any example in `docs/source/user_guide/examples/` works. The smallest is a single
activation:

```bash
SPYRE_DUMP_COST=1 python docs/source/user_guide/examples/gelu.py
```

Or in Python, which is also how tests reach it:

```python
from torch_spyre._inductor import config

with config.patch({"cost_model": "1"}):
    compiled = torch.compile(model)
```

## What it prints when turned on

### A plain kernel

Softmax over a 4096 × 2048 tensor on 32 cores, not tiled:

```bash
BENCH_OP=softmax_row_tiling BENCH_ROWS=4096 BENCH_COLS=2048 BENCH_TILES=1 \
  SPYRE_DUMP_COST=1 python docs/source/user_guide/examples/profile_ops.py
```

```text
predicted total:      320.0 us over 1 kernel(s), 6 op(s)

      kernel   predicted us  ops
           0          320.0  6
                      160.0    Pointwise HBM   16.8 MB   LX   16.8 MB
                      160.0    div       HBM   16.8 MB   LX   17.3 MB
                        0.0    amax      HBM         -   LX   17.3 MB
                        0.0    sub       HBM         -   LX   34.1 MB
                        0.0    exp       HBM         -   LX   33.6 MB
                        0.0    sum_1     HBM         -   LX   17.3 MB

  Operations are grouped by the loop they run in; the count on each group
  header is that loop's iterations.  HBM = main-memory traffic for the whole
  loop, and '= T x B' breaks it into T iterations of B bytes.  LX = on-chip
  scratchpad traffic, already ONE iteration (an LX buffer is allocated per
  tile).  re-fetch = the part of HBM that is the same bytes read again on a
  later iteration.
  ...
```

The six operations fuse into one kernel: row `0` with `ops 6`, its operations indented
below. Nothing loops here.

Only two of them touch main memory. `Pointwise` — the copy that stages the input into LX —
reads the 16.8 MB argument, and `div` writes the 16.8 MB result; each therefore carries
half the kernel's predicted time. The other four show **0 HBM I/O**: their inputs and
outputs are both in LX, and LX traffic is charged 0, so they take no share of the time.
None of the six both reads and writes HBM.

That is the attribution behaving as documented, not four free operations: the kernel is
priced once as a bundle, and the per-op column splits *that* total by each op's share of
the HBM bytes.

### A coarse-tiled kernel

The same softmax, now split into 8 tiles:

```bash
BENCH_OP=softmax_row_tiling BENCH_ROWS=4096 BENCH_COLS=2048 BENCH_TILES=8 \
  SPYRE_DUMP_COST=1 python docs/source/user_guide/examples/profile_ops.py
```

```text
predicted total:      320.0 us over 1 kernel(s), 7 op(s)

      kernel   predicted us  ops
           0          320.0  7
                      320.0    loop 0, runs 8 times
                      160.0      Pointwise HBM   16.8 MB = 8 x 2.1 MB   LX    2.1 MB
                      160.0      Pointwise HBM   16.8 MB = 8 x 2.1 MB   LX    2.1 MB
                        0.0      amax      HBM         -   LX    2.2 MB
                        0.0      sub       HBM         -   LX    4.3 MB
                        0.0      exp       HBM         -   LX    4.2 MB
                        0.0      sum_1     HBM         -   LX    2.2 MB
                        0.0      div       HBM         -   LX    4.3 MB
```

Seven operations now, and everything runs inside the loop. The two `Pointwise` rows are
the coarse-tiling copies: one stages a tile of the argument into LX at the top of each
iteration, the other writes the finished tile back to HBM. They are the only two that
touch main memory, so they carry the whole predicted time between them — including `div`,
which wrote the result directly in the untiled version and now leaves it in LX for the
copy-out.

The rows report two scales at once:

| what you see | what it is |
|---|---|
| `loop 0, runs 8 times` | the block below it runs eight times |
| `320.0 µs` on that header | time for **all eight** iterations |
| `HBM 16.8 MB` | HBM traffic across **all eight** |
| `= 8 x 2.1 MB` | HBM traffic for **one** iteration |
| `LX 2.1 MB` | LX traffic for **one** iteration |

Nothing needs multiplying by the iteration count. The per-iteration figure is the one that
decides whether a tile fits in LX, and the one re-tiling moves.

The two memories are reported on different bases: an HBM operand is recorded at its untiled
size and divided down, while an LX buffer is allocated per tile and is already one
iteration.

### A kernel with both

Operations in one kernel need not run the same number of times. Under K-tiling the
accumulator's fill op sits outside the loop:

```bash
BENCH_OP=bmm_k_tiling BENCH_B=4 BENCH_ROWS=1024 BENCH_COLS=2048 BENCH_N=1024 \
  BENCH_TILES=8 SPYRE_DUMP_COST=1 python docs/source/user_guide/examples/profile_ops.py
```

```text
predicted total:   288297.4 us over 1 kernel(s), 5 op(s)

      kernel   predicted us  ops
           0       288297.4  5
                   288235.7    loop 0, runs 8 times
                   127337.0      Pointwise HBM 17314.1 MB = 8 x 2164.3 MB
                   127337.0      Pointwise HBM 17314.1 MB = 8 x 2164.3 MB
                    32081.0      bmm       HBM 4362.1 MB = 8 x 545.3 MB
                     1480.7      Pointwise HBM  201.3 MB = 8 x 25.2 MB
                       61.7    not in a loop, runs once
                       61.7      Pointwise HBM    8.4 MB
```

The fill runs **once**, so its `8.4 MB` is all of its traffic; the copies and the matmul
above it run eight times. A kernel has no single iteration count, which is why the count
sits on a block header rather than in a column — each block states it for the operations
it governs and carries their subtotal, here `288235.7 µs` of `288297.4 µs`.

Operations land in **separate** kernels only when something between them cannot be fused.
The program total is the sum over kernels.

## Using it as an API during compilation

The pass returns a `CostReport`, so another pass or a tool can compare plans. `graph` is the
`GraphLowering` any pre-scheduling pass receives; the pass reads `graph.operations` and never
mutates it:

```python
from torch_spyre._inductor.cost_model_pass import cost_model_pass


def my_planning_pass(graph):          # a GraphLowering, as any pre-scheduling pass gets
    report = cost_model_pass(graph)   # None when disabled
    if report is not None and report.total_us < best_so_far:
        ...
```

Call it after coarse tiling, work division and scratchpad placement — earlier, the
operations do not yet carry the tiling the estimate depends on. The report is also readable
afterwards as `last_cost_report` on the pipeline instance, or as
`cost_model_pass.LAST_REPORT`. Both read the same per-thread storage, so a thread always
gets the report for the graph it compiled itself and never one from a concurrent compile.

| field | meaning |
|---|---|
| `CostReport.total_us` | predicted runtime for the whole graph — the number to compare |
| `CostReport.groups` | one entry per kernel, in program order (only the printout sorts by cost) |
| `GroupCost.predicted_us` | that kernel's predicted time |
| `GroupCost.loop_group_ids` | the coarse-tiling loops inside this kernel, for labelling |
| `GroupCost.ops` | per-operation attribution, not independent predictions — see [limitations](#two-limitations-worth-knowing) |
| `GroupCost.loop_trip` | the **deepest** loop in this kernel, not a count that applies to every operation in it — read `OpCost.trip` per operation |
| `OpCost.hbm_bytes` | main-memory traffic across the **whole** loop |
| `OpCost.trip` | how many times **this** operation runs; `1` for one placed outside the loop |
| `OpCost.hbm_per_iter` | HBM traffic in **one** iteration of this operation — the working set |
| `OpCost.lx_bytes` | on-chip traffic, **already** per-iteration (LX is allocated per tile) |
| `OpCost.reread_bytes` | of `hbm_bytes`, the excess over a single pass — see the [appendix](#appendix-the-re-fetch-column) |

`OpCost.trip * hbm_per_iter` reproduces `hbm_bytes` — exactly when the count divides the
traffic, which holds on every recorded op, and otherwise short by under a byte per
iteration. A planner comparing tile counts wants `hbm_per_iter`, since that is the figure
re-tiling moves.

## How a kernel is priced

A fused kernel is the only thing that can be measured — there is no per-operation timing
inside one — so every coefficient in `cost_model.py` was fitted against whole kernels, and a
prediction is comparable to a measurement only over that unit. The pass therefore
reconstructs the kernels the backend will fuse before pricing anything.

`predict_ops` is **not additive** over the operations in a kernel: a shared input is charged
once rather than once each, and the turnaround and overlap terms are taken over kernel
totals. Per-operation prices do not sum to the kernel price, which is why the per-operation
column is an attribution.

A pointwise operation is priced as memory traffic, with one exception.
Three operations are limited by the work each core does per element, not by the bytes they move: int32 `mul` (1.87 ns per element per core), int32 `add` (0.43) and float16 `div` (0.44).
Their time is `elements * ns / cores` until the memory time exceeds it, which was measured at 32 cores for int32 `mul` and at 4 for the other two.
These are charged on the compute side (`CostParams.pointwise_core_ns_per_elem`), so an operation whose operands all stay in LX is no longer free on any number of cores.
The other float16 operations measured cost about 0.08 ns per element per core and are memory-bound from 2 cores up; they carry no compute charge.

A matmul input can be loaded separately by each consumer core or loaded once and shared.
The extractor records the consumer count as `replication` and shared loads as `broadcast`.
For separate loads, an M split repeats the right-hand input and an N split repeats the
left-hand input. The HBM bytes scale by the consumer count, and those reads use the measured
per-core rate (`mm_replicated_read_gbps_per_core`, about 2.3 GB/s).
For a shared load, count the physical HBM bytes once, then charge extra delivery time using
the existing estimate for the number of consumers. Do not turn that delivery into extra
HBM bytes. The feature rule treats a single batch or an input with a broadcast tag as shared;
it is not the standalone work chooser's dependency-based test.

Keeping an input in LX removes these HBM reads; a graph input still needs its one copy into LX.
Both matmul models use this input accounting. The bundled model keeps a separate estimate
for rereading inputs when large output tiles are split across many cores. That fitted term
has not been recalibrated together with shared-input delivery; their combined accuracy is
not established for all shapes. Pointwise broadcast inputs retain their existing one-load rule.

### Two matmul models: the planner's and the report's

The scratchpad allocator and the report price a matmul with different models, so a
fix to one is not a fix to the other.

| caller | setting | matmul compute |
|---|---|---|
| scratchpad allocator (the CP-SAT objective that chooses plans) | `use_bundled_cost_model=False` | rebuilds batch, M, N and K from the features and calls `work_division._matmul_execution_cost` without its HBM term, plus the standalone chooser's split preferences (`_matmul_split_preference_us`) once per invocation, without their batch-split term, which `_matmul_batch_split_ns` charges instead |
| report (`cost_model_pass`, `SPYRE_DUMP_COST`) | default, `use_bundled_cost_model=True` | `matmul_macs / cores / (mac_peak * pt_eff)` |

Both must count the same work over a loop. The rebuilt axes describe **one pass over the
output buffer**: batch × M × N is `out_elems`, and K is the slice of the reduction one
trip sees. `matmul_macs` is the work of the whole loop: the extractor multiplies one
pass by the write's own loop factor. The allocator's estimate is therefore charged once
per pass, `passes = matmul_macs / (out_elems * K)`, and never multiplied by the trip
count directly. Two loops of 128 experts, each expert a `[64, 128]` output with K = 64:

- a body that re-writes one `[64, 128]` buffer every trip makes 128 passes;
- a body that writes its own slice of a stacked `[128, 64, 128]` buffer makes one pass,
  because the batch already counts the 128 experts.

Both cost 128 experts of work on both models. A reduction-tiled loop makes one pass per
K slice; a loop that tiles an output dimension walks its output once and makes one pass.

The split preferences the allocator adds are not work, so they follow a different
count: they are fixed amounts per call of the body matmul and are charged once per
invocation (`loop_trip`). They are also priced on the geometry of **one call**
(`_matmul_split_preference_us`): the batch rebuilt from the output buffer is divided
by the number of calls one pass spans, `loop_trip / passes`, and the shared-weight flag
is re-derived from that batch. In the example above both loops price the preferences of
a `[64, 128]` call with batch 1, 128 times. Without this the stacked form saw batch 128,
lost the decode-scope and shared-weight branches, and was priced milliseconds apart
from the same body writing one buffer. When the buffer batch is not a whole number of
calls, the buffer-level batch and sharing are kept rather than rounded. When the trip
count, pass count or batch is symbolic, that test is a SymPy condition, and the batch
and the shared-weight flag become `Piecewise` expressions over it, which the
preferences branch on with `piecewise`.

A candidate coarse tiling, the one the co-optimizer weighs on an op that is still
untiled, gives a record at the untiled extents with one pass and the solver's tile
count as `loop_trip`. That count alone does not say which dimension the trips divide,
so the extractor also records how many pieces the candidate cuts M, N and K into
(`matmul_m_tiles`, `matmul_n_tiles`, `matmul_k_tiles`, from the write index by
`_matmul_call_tiles`). One call is then `M / m_tiles` by `N / n_tiles` over
`K / k_tiles`, and only the remaining trips divide the batch. Bound to a count, the
candidate prices as the committed tiling at that count does, for batch, M and
reduction tiling alike. A committed tiling's record carries 1 for each, since it
already describes one trip.

The preferences are ranking regularizers, not measured service times. Each is 10 to
30 µs per log2 step away from its target (`_M_LANE_UNDERUSE_PENALTY_US`,
`_M_TILE_UNDERFILL_PENALTY_US`, `_WIDE_N_TILE_PENALTY_US`,
`_LARGE_M_TILE_SHAPE_PENALTY_US`, `_SHARED_DOWN_N_SPLIT_PENALTY_US`), except core
underuse (`_CORE_UNDERUSE_PENALTY_US`), which is 150 µs per log2 step of cores left
idle: it replaced a hard fallback to all cores, so it outweighs the others. All were
tuned on the standalone chooser's device sweeps to order candidates of one matmul. On a small matmul they can be far larger than the execution
estimate: a `[16, 64, 256] @ [16, 256, 128]` BMM split 16 ways on its batch has
1.37 µs of execution and 170 µs of preferences (without the batch-split term). In the
CP-SAT objective they can therefore outweigh a small matmul's compute price, and they
have not been calibrated against the objective's memory, transfer and LX-placement
terms.

### Delivering the operand a loop walks

The single-pass delivery estimate applies only when every op in the bundle is
single-pass and the operand is partitioned and unreused (`replication == 1` and
`matmul_macs <= elems`). Symbolic replication receives this charge only where it
equals 1, complementing replicated-read pricing. Unknown reuse does not qualify.

A `for_each_tile` loop that reads one expert bank (or one KV page) per trip streams that
operand from main memory one slice per trip. When too few cores stream it, delivery is
slower than the shared peak. The allocator adds that excess time for an input of a
looped matmul only when all three hold:

1. a `for_each_tile` variable advances the read's address, by the lowering's own
   per-read verdict: its stamp, else a nonzero coefficient on the variable. This is the
   same verdict that sets the read's loop factor;
2. the loop walks the read once (loop factor 1);
3. some division in the allocator's legal menu splits a dimension the read indexes.

The excess is `bytes / (cores * rate) - bytes / peak`, and never below zero. Three reads
look similar but are not eligible: a read whose index contains the variable but does not
advance with it (the tests use the synthetic index `4096 * FloorDiv(u0, 2)`; no lowered
kernel is known to produce such a read); a read walked only by a coarse-tiled dimension
of the op; a read re-entered every trip.

Condition 3 applies to the whole legal menu, not to the selected division's replication.
Once it holds, even a candidate that replicates the read receives this estimate, using
the op's total core count. Its existing replica or shared-load delivery charge remains
additive. The expert-region screens support plan selection on the tested shapes; they
do not separately calibrate this sum for replicated looped reads or establish whether
the underlying costs overlap. Treat the sum as an empirical ranking proxy, not a
measurement of separate physical costs. The `max(delivery, requests)` rule below combines
only the loop-delivery and request estimates; it does not include the replica or
shared-load delivery charge.

The report leaves this estimate out. It extracts features without the legal menu, so
condition 3 never holds there, and its totals need not rank eligible looped-matmul plans
the way the allocator does.

The loop estimate reuses the single-pass rate, selected by the 32/128/512-token
expert-loop sweep. Scaling it by replication did not improve that screen; a
replication-aware model needs a measured multicast rate. Coarse loops are excluded
from this delivery estimate because their delivery was not measured and they have
separate re-read pricing.

### DMA requests of a loop matmul's operand reads

A core reads its slice of an operand as contiguous runs, and each run is one DMA request.
A request has a fixed cost, so a slice cut into many tiny runs is slow even when its bytes
are few. The transport term already prices this with a calibrated request law. The same
law prices each HBM input of a matmul inside a loop (`loop_trip > 1`):

- requests per trip = the read's own footprint per trip / one core's contiguous run (a
  run ends at the innermost split of the axes the read indexes), floored at one maximum
  burst and capped at one 128-byte word;
- each request costs the calibrated ns of the largest calibrated core count at or below
  the op's (22 cores take the 16-core rate, 11 take the 8-core rate);
- the excess over `bytes / peak`, times the trips, times `(1 - is_lx)`.

This includes coarse loops with proven operand geometry. They receive the request
estimate but not the `for_each_tile` delivery estimate above.

Toy example: one expert of the MoE gate bank is `[2816, 704]` in a layout that keeps each
row's 11 sticks together. Split the columns 11 ways (on 22 cores) and every core gets one
128-byte stick of every row: 2816 × 11 = 30,976 requests per trip. At 7.5 ns that is
232 µs, against 26.4 µs to move the bytes, so 206 µs per trip, 26.35 ms over 128 experts.
Split K 4 ways instead and each core reads whole rows, one long run: no excess.

The loop-delivery estimate above prices the same bytes for a different reason (too few
cores streaming them). Delivery takes as long as the slower of the two, so a read is
charged `max(delivery, requests)`, never their sum, and this term adds only the part the
estimate does not already charge. Both sides aggregate reads the same way: a graph input
read by several ops of one kernel is one load, charged once at the slowest of its reads;
any other read is charged on its own. With two reads of one graph input at (delivery,
requests) = (10, 10) and (1, 20), the load is delivered in 20: the estimate charges 10
and this term adds 10, not 19.

Where it does not apply:

- a single-pass matmul (no loop) keeps its previous price, which keeps this term disjoint
  from any single-pass delivery estimate;
- a read whose geometry is not proven (another device dtype, a gather or indirect index,
  or a stick split that some candidate of the menu cannot keep whole) keeps its previous
  price for every candidate;
- plain copies keep their existing transport term. One-input/one-output arithmetic
  ops with proven geometry use that term too, in any bundle, looped or not; the
  general read-burst term then declines them to avoid a second request charge.
  This arithmetic extension uses the per-trip footprint and the rate at the largest
  calibrated core count at or below the choice. At an uncalibrated count this adds
  pricing where the general burst term charged zero. A matmul never enters the
  transport term.

The report has no menu, so the delivery estimate is absent there and the report charges
the whole request excess. Two things are assumptions, not measurements: the rate at core
counts the calibration never visited, and that the two bottlenecks combine by `max`
rather than adding.

`spyre_fuse_nodes` fuses everything it can — contiguous Spyre nodes accumulate in order, and
only a node that is not on the device starts a new bundle. No size limit, no cost heuristic,
no reordering. The pass applies that same rule, with two differences:

- it also breaks a kernel at an operation the extractor cannot model, where the backend
  would not, so the report prices two smaller kernels where the device runs one;
- with `bundle_symbolic_args` off the backend does not fuse at all, and neither does the
  report — every operation becomes its own kernel.

`loop_group_id` labels the loop structure inside a kernel; it does not decide boundaries.

## Two limitations worth knowing

**Compute and memory do not combine by any form we can justify.** A matmul has an arithmetic
cost and a memory cost, and the kernel is charged `max(compute, memory)` — the two overlap,
so it takes the longer. That is the mechanism, but it is not the measurement: it under-charges
by 22–31 % on the mean across every matmul family, because part of the shorter stream fails to
hide behind the longer and nothing charges for it. Adding the two instead over-predicts by a
similar margin. Neither form is right, and no mechanism is known for what sits between them —
a fitted fraction closes the gap numerically but its value is unstable across populations, so
it was removed rather than shipped.

This is the largest single source of error in the model. It is confined to matmul — it is why
`matmul, split` reads 29.8 % and `bmm` up to 40.0 % above, while pointwise, broadcast,
reduction and transport all sit under 10 %. (Softmax's 21.1 % has a different cause: a
per-core throughput floor that used to cover partial-machine runs was removed for the same
reason, having no settled mechanism.) The bias runs one way, so a predicted time for a
matmul-heavy graph is a lower bound rather than an estimate. Ranking is unaffected — see the
note under [Accuracy](#accuracy).

**Per-operation times are an attribution, not predictions.** Each kernel is priced once, as
a whole; the per-op column then splits that total by each operation's share of the
main-memory bytes. The parts sum to the kernel total by construction, but they are not
separately meaningful. Two known distortions: the split carries no compute term, so it
misattributes a compute-bound kernel; and the weights are per-operation while the total
de-duplicates shared inputs, so a share can be off by up to a third of itself (measured on
recorded softmax bundles: 33.3 % where a consistent split gives 25.0 %). An operation whose
output stays in LX shows `0.0` because it adds no HBM traffic of its own — it was fused away,
not free.

## Accuracy

RMS error by category, as scored by `tools/cost_model/eval_model.py` over the recorded
sweep:

| category | RMS | category | RMS |
|---|---:|---|---:|
| broadcast | 5.0 % | softmax | 21.1 % |
| transport | 6.1 % | matmul, row-tiled | 25.1 % |
| reduction | 7.2 % | matmul, split | 29.8 % |
| pointwise | 8.5 % | bmm | 26.5–40.0 % |

The right column carries a **systematic under-prediction**, not scatter: compute and memory
are charged as `max(compute, memory)`, and nothing charges for the part of the shorter stream
that fails to hide behind the longer. Ordering survives it — rank correlation with measured
runs +0.875 to +0.998 across every category — so the model is usable for choosing between
plans and not for predicting a wall-clock number.

Two op families are excluded from these figures because nothing models them: flash attention, and the `write` outer product (`b[1,C] + c[R,1]`), whose fitted surface was removed as an unexplained black box.

## Measuring, scoring and refreshing the model

The model is calibrated against a database of measured kernels, and everything needed to
reproduce or refresh that is in the tree.

| what | where |
|---|---|
| the measurement harness — runs one op under the PyTorch profiler and prints a parseable summary | `docs/source/user_guide/examples/profile_ops.py` |
| measure the whole sweep on this machine | `docs/source/user_guide/examples/run_cost_model_sweep.py` |
| the sweep plan — which configurations the sweep measures | `tools/cost_model/sweep_plan.json` |
| the database itself — one record per measured kernel | generated by the sweep, not committed — see `tools/cost_model/records.py` |
| score the model against the database, offline, with no hardware | `tools/cost_model/eval_model.py` |
| fold a sweep log back into the database | `tools/cost_model/parse_sweep_logs.py` |

Measure one configuration:

```bash
BENCH_OP=softmax_row_tiling BENCH_ROWS=4096 BENCH_COLS=2048 BENCH_TILES=8 \
  python3 docs/source/user_guide/examples/profile_ops.py
```

**Generate the measurement database yourself.** It is measured device time, so it belongs to
the machine and toolchain that produced it, and the compiler is under active development —
kernel performance moves with it. A spot-check while preparing this feature measured 261 µs
for a configuration the reference database has at 390 µs, on the same shape and core count,
because an upstream change now pins a shared graph input into LX. Numbers taken on another
build describe that build.

The sweep needs nothing but hardware. What to measure is the **sweep plan**,
`tools/cost_model/sweep_plan.json`, which ships with the repository — a list of
environments (shapes, core counts, tilings, work divisions), not measurements. So a fresh
checkout builds its own database from zero:

```bash
python3 docs/source/user_guide/examples/run_cost_model_sweep.py --dry-run   # what it would run
python3 docs/source/user_guide/examples/run_cost_model_sweep.py --limit 20  # a timed pilot
python3 docs/source/user_guide/examples/run_cost_model_sweep.py             # 1762 configurations
python3 tools/cost_model/eval_model.py                                      # score, no hardware
```

`--limit` samples evenly across the plan rather than taking the first N, so a pilot's timing
is representative of the whole sweep; multiply it to size the full run. `--resume <log>`
continues an interrupted one, skipping the configurations that already produced a
measurement.

The sweep writes `sweep_records.json` into `tools/cost_model/`. It is not committed: ~14 MB
of JSON that grows with every re-sweep would dominate the history for a file no diff can
usefully show. Each log opens with a provenance header, so every record carries the git sha
and date of the sweep that produced it — measurements from different builds must not be
pooled.

A **reference copy** — collected on PyTorch 2.11, and the one the accuracy figures below were
computed from — is linked in `tools/cost_model/records.py` for orientation. Nothing fetches
it automatically; treat it as a starting point, not as a measurement of your build. If you
have a database elsewhere, point the scoring tools at it:

```bash
export SPYRE_COST_MODEL_RECORDS=/path/to/sweep_records.json
```

Every tool that needs the database resolves it the same way through
`tools/cost_model/records.py`, and prints these instructions if it cannot find one. The
sweep is the exception: it creates the database, so it never requires one.

Scoring is a pure computation over the stored measurements — no hardware, no re-running —
which makes it the loop to use when changing a term:

```bash
python3 tools/cost_model/eval_model.py
```

The derivation of every term, with the isolation experiment behind it, is in the module
docstring of `torch_spyre/_inductor/cost_model.py`.

## Implementation

| file | role |
|---|---|
| `cost_model.py` | the model itself: pure Python, no torch dependency, importable standalone |
| `dump_cost_model.py` | IR → `OpFeatures` extraction, and the older per-op feature dump |
| `cost_model_pass.py` | the pass: grouping, per-group pricing, the report |
| `tests/inductor/test_cost_model_pass.py` | grouping, attribution and disabled-path guards |

The pass never raises: every entry point catches and logs instead.

## Appendix: the `re-fetch` column

Most operands a loop touches are read once overall — each iteration takes a fresh slice and
the slices cover the tensor once. A row-tiled matmul is different: it splits the output rows
across iterations, but every iteration needs the **whole** B matrix. `re-fetch` reports what
that costs.

```bash
BENCH_OP=matmul_row_tiling BENCH_ROWS=4096 BENCH_COLS=2048 BENCH_N=1024 \
  BENCH_TILES=8 SPYRE_DUMP_COST=1 python docs/source/user_guide/examples/profile_ops.py
```

```text
      kernel   predicted us  ops
           0          423.1  1
                      423.1    loop 0, runs 8 times
                      423.1      mm HBM   58.7 MB = 8 x 7.3 MB   re-fetch 29.4 MB
```

The three tensors total 29.4 MB — A is 16.8, the output 8.4, B only 4.2 — yet the loop
moves 58.7 MB. A and the output are read and written once between them. B is read eight
times, 33.6 MB out of a 4.2 MB tensor, and the 29.4 MB of `re-fetch` is the seven extra
passes. It is the smallest tensor and the largest cost.

The column appears only for an input of a matmul whose loop tiles an **output** dimension,
and takes its figure from `cost_model._loop_reread_bytes`. Under **reduction** tiling the same access pattern means
the opposite — each iteration consumes a fresh slice of K, so those operands are read once
and nothing is re-fetched.
