# Work Division Planning

Work division is the compiler stage that decides how each tensor operation
runs across the Spyre cores: which slice of the iteration space each core
owns, and how many cores work on the op overall. This page describes the
algorithm, the hardware constraints that drive it, and how its output is
consumed downstream.

## What work division does

Spyre exposes 32 processing cores per card. Each operation in the
compiled graph has to be parallelised across some subset of those cores
without violating the per-core memory limits. The planner runs once per
op, looks at the iteration space, the device tensor layouts, and the
core budget (`SENCORES`, default 32), and writes a per-dimension split
plan onto the op. Downstream stages (codegen, the SDSC emitter,
scratchpad planning) consume that plan.

## Two-pass planner overview

The planner has two passes: **Pass 1 selects matmul splits from a cost
model, and Pass 2 selects a default split for every other eligible op.**
Both start from the op's span floors, the minimum splits that keep every
tensor within the 256 MB per-core span limit.

1. **Pass 1, cost-model matmul division**, runs only on `matmul` and
   `bmm` ops. It enumerates feasible `(b, m, n, k)` splits, prices
   each one with an analytic runtime estimate, and selects the
   lowest-cost combination.
2. **Pass 2, work distribution**, runs on every other eligible op and
   on matmuls the cost model declined. It distributes the remaining
   cores across the output dimensions first by decreasing size, then
   across at most one reduction dimension.

Every eligible op is finalised by either Pass 1 or Pass 2. The two passes
are implemented in
[work_division.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/work_division.py)
and dispatched from `CustomPreSchedulingPasses` in
[passes.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/passes.py).

The span floors are not a pass of their own. Whatever chooses an op's
split computes them at that point, from the op as it is then (see
[Span floors](#span-floors)).

The planner only sees ops whose IR data is `Pointwise` or `Reduction`
(TopK reductions use dedicated constraints; see [TopK work
division](#topk-work-division)). `FallbackKernel`,
`ExternKernel`, `SpyreConstantFallback`, and `SpyreEmptyFallback`
allocation kernels are filtered out earlier and never reach the passes.

## Key concepts

### Iteration space

Every operation has an iteration space: the set of loop variables and
their ranges that together enumerate all output elements (for pointwise
ops) or all input elements (for reductions). The loop variables are
named `c0`, `c1`, `c2`, ... in declaration order. For a 2D pointwise
op over an output of shape `[M, N]`, the iteration space is
`{c0: M, c1: N}`. `c0` is the outer loop variable that ranges over the
M output rows. `c1` is the inner loop variable that ranges over the N
output columns. The op fires once per `(c0, c1)` pair, for a total of
`M × N` iterations.

:::{figure} ../_static/images/work-division/iteration-space-2d.svg
:alt: 2D iteration space grid with c0 ranging over M rows and c1 ranging over N columns; one cell highlighted as a single iteration
:width: 80%
:align: center

A 2D pointwise op's iteration space is the M × N grid of output cells.
Each `(c0, c1)` pair is one iteration. For matmul, the iteration space
adds a third variable for the reduction dimension: `{c0: M, c1: K, c2: N}`.
:::

### Reductions and reduction dimensions

A reduction is an operation that collapses a dimension by combining all
the elements along it into a single value. `sum`, `max`, `mean`, and
matrix multiplication are all reductions. The dimension that gets
collapsed is the **reduction dimension**: it appears in the inputs but
not in the output. Dimensions that appear in both the inputs and the
output are **output dimensions**.

The distinction matters because splits along the two dimension types
behave differently. A split along an output dimension gives every core
a disjoint slice of the output to compute independently, so no
combination step is needed at the end. A split along a reduction
dimension gives every core a partial sum over a slice of the reduction
range, and those partial sums then have to be combined across cores
(the PSUM accumulation) to produce each final output element.

```text
Pointwise (no reduction)
  out[c0, c1] = relu(in[c0, c1])
  iteration space  {c0: M, c1: N}
  output dims      c0, c1
  reduction dims   none

Sum along the rows
  out[c1] = Σ over c0  of  in[c0, c1]
  iteration space  {c0: M, c1: N}
  output dim       c1
  reduction dim    c0          ← collapsed in the output

Matrix multiplication  A @ W
  out[c0, c2] = Σ over c1  of  A[c0, c1] · W[c1, c2]
  iteration space  {c0: M, c1: K, c2: N}
  output dims      c0 (= M), c2 (= N)
  reduction dim    c1 (= K)    ← collapsed in the output
```

### Sticks and stick variables

The unit of memory transfer between LPDDR5 and the LX scratchpad is a
**stick**: 128 bytes, which is 64 elements at fp16, 32 at fp32, 128 at
int8 (`device_dtype.elems_per_stick()`). Iteration variables whose
range maps to the innermost (stick) device dimension of some tensor are
called **stick variables**. Before planning, they are converted from
element counts to stick counts so core splits always align to stick
boundaries. When tensors of different dtypes share a stick variable,
the conversion uses the largest `elems_per_stick` across those tensors.
The one exception is an indirect index's entry dim, which keeps its element
count so a core may own less than one stick; see
[section 3 of indirect access work division](indirect_access_work_division.md#3-split-the-index-entry-dim-in-entries).

### Per-core memory span (256 MB)

Each Spyre core has a 256 MB limit on the memory span it can address.
The per-core span for a tensor is the contiguous range of device memory
(in bytes) that a single core must read or write under a particular
split assignment. The outermost device dimension a core touches sets
the span: `per_core_size × stride`, where `per_core_size` is the number
of positions along that dimension that each core covers.

If splits are not applied, a large tensor can violate this limit. The
op's span floors are the minimum number of slices on the responsible
iteration variables that bring the span back within range.
For stick variables, valid slice counts are restricted to divisors of
the stick count, so each core always receives a whole number of sticks.
If the same iteration variable is a stick variable for one tensor and a
span variable for another and no slice count satisfies both
simultaneously, the compiler raises an error at compile time.

### Hardware constants

A small set of hardware constants drives every decision the planner
makes.

:::{figure} ../_static/images/spyre-core-microarchitecture.png
:alt: Spyre core microarchitecture with two corelets, PT array, SFU, and shared LX scratchpad
:width: 50%
:align: center

A single Spyre core has two corelets sharing a 2 MB {term}`LX scratchpad`.
Each corelet has an 8 × 8 systolic {term}`PE array` driving the {term}`PT`
execution unit (so 8 PT rows per corelet) plus a 1D Special Function Unit.
A card has 32 cores connected by a bi-directional ring.
:::

| Constant | Value | Where it shows up |
|---|---|---|
| Cores per card | 32 (configurable down to 1 via `SENCORES`) | Total core budget Pass 2 distributes |
| PT rows per corelet | 8 | Pass 1's compute term and M tie-break |
| Per-core memory span | 256 MB | The span floors, which every split must meet |
| Stick size | 128 B (`BYTES_IN_STICK`); element count from `device_dtype.elems_per_stick()` | Stick-aligned splits across all passes |

For the full hardware overview see
[Spyre Accelerator](../architecture/spyre_accelerator.md).

:::{admonition} Common misconceptions
:class: warning

- **The 256 MB span is not the 2 MB LX.** The span limit is a per-core
  *addressable device memory* range. The 2 MB LX scratchpad is a
  separate on-core SRAM whose placement is decided by
  [scratchpad planning](scratchpad_planning.md), not work division.
- **Stick size is dtype dependent.** A stick is always 128 bytes, but
  the element count comes from `device_dtype.elems_per_stick()`. Code
  that hard-codes "64 fp16 elements" is fp16-specific.
- **The cost-model planner does not change correctness.** Pass 1's
  matmul split is correct on its own. The runtime benefit of any
  K-split comes from a paired core-ID permutation
  (`core_to_slice_mapping` in `core_mapping.py`, applied during
  pre-scheduling in `pass_utils.py`) that permutes physical core IDs so
  K-collaborators occupy adjacent ring positions.
:::

## Span floors

Every split the planner commits must keep each tensor's per-core memory
span within 256 MB. `span_floors(op)` computes the minimum split per
iteration dimension that does this (`must_split_vars`). The floors are
not a pass, and nothing stores them on the op. They are computed
wherever an op's split is chosen, from the op as it is at that point:

- the co-optimizing solve's split menus (`work_division_context_for_op`),
  in each candidate's own frame;
- Pass 1 and Pass 2, which start from them;
- user work-division hints, which are checked against them;
- the LX planner's starting split for an op the solve has not divided
  yet (`_seed_splits` in `scratchpad/allocator.py`).

So the floors always describe the op's current layouts, and a pass that
rebuilds an op has no floors to carry over. A coarse tiling shrinks each
tile's spans, so a tiled candidate's floors come from its per-tile frame
and can be lower than the untiled op's: the solve can pair a tiling with
smaller splits.

`must_split_vars` processes tensors one at a time. For each tensor whose
per-core span exceeds 256 MB, it iterates over device dimensions outer
to inner and searches for the best split combination (Cartesian product
of valid divisors for the variables contributing to that dimension)
that satisfies the hardware limit. The search applies a two-tier
selection: among combinations whose total core count does not exceed
`max_cores`, the planner selects the combination with the **largest
span that still fits within the limit** (fewest cores used). If no
combination brings the span within the limit, the planner instead
selects the combination with the **smallest span** (most progress
toward the limit), and `must_split_vars` logs a warning. Splits chosen
for earlier tensors are carried forward as lower bounds and narrow the
search for subsequent tensors.

The result is a symbol-keyed map of minimum splits, empty when no tensor
violates the limit. Computing the floors raises `Unsupported` when an
axis has no legal factor at all, when a floor conflicts with a hard split
domain, or when the floors split more than one reduction dimension.

Splitting the outermost dim halves each core's footprint:

```text
A: [8192, 32768] fp16, total 512 MB

Unsplit                          Split K by 2
┌───────────────────────────┐    ┌──────────────┬──────────────┐
│       512 MB per core     │    │ 256 MB / core│ 256 MB / core│
│   (violates 256 MB limit) │    │     core 0   │     core 1   │
└───────────────────────────┘    └──────────────┴──────────────┘
              ✗                                  ✓
```

The arithmetic generalises:
`per_core_span = (dim_size / split) × outer_stride × dtype_bytes`. The
floor is the smallest `split` that brings the span under 256 MB on the
outermost dimension that violates it.

## Pass 1 — Cost-Model Matmul Division (`cost_model_matmul_division`)

Pass 1 compares feasible matmul splits and picks the one with the
lowest estimated runtime. It only takes over when its choice uses at
least as many cores as the default Pass 2 split would. Otherwise the
op goes to Pass 2 unchanged.

The pass runs on ops whose data is a `Reduction` with
`reduction_type == BATCH_MATMUL_OP`. Every other op falls through.

### When the cost model declines

The planner returns the default split unchanged in any of these cases,
sending the op to Pass 2:

:::{figure} ../_static/images/work-division/cost-model-decision-tree.svg
:alt: Cost-model decision tree showing five conditions plus a final safety check; any "no" exits to Pass 2
:width: 90%
:align: center

The cost model walks five identification checks plus one safety check.
Any "no" exits to Pass 2.
:::

- The op must be a matmul or bmm (`Reduction` with
  `reduction_type == BATCH_MATMUL_OP`).
- The op's span floors must not require any split. When they do,
  Pass 1 declines and Pass 2 distributes the remaining cores on top of
  the floors.
- The output must have exactly one stickified dim (`N`) and at least
  one row dim, so `N` is unambiguous.
- Of the row dims, exactly one must appear in a single input (this is
  `M`). A bmm with a shared 2D weight produces two such candidates and
  the planner declines.
- The op must have exactly one reduction dim (`K`).
- As a final safety check, if the cost-model split would use fewer
  cores than the default Pass 2 split, the planner declines.

When all checks pass, the planner enumerates the Cartesian product of
divisors of `B`, `M`, `n_sticks`, `k_sticks`, prices each feasible
combination whose total core count does not exceed `max_cores`, and
commits the argmin. The op is added to a `cost_model_ops` list that
Pass 2 consults to skip already-divided ops.

### The cost equation

The cost is an estimated runtime in microseconds for a matmul running
with a given `(b, m, n, k)` split. Every term is additive, with no
multiplicative penalty:

```text
cost(b, m, n, k) = compute + hbm + psum + shape_penalties + batch
```

`compute`, `hbm`, and `psum` model real kernel time. `shape_penalties`
and `batch` are small additive terms that break ties between
otherwise-equivalent splits. A split that uses zero cores or more than
`max_cores` scores `inf`. Lower is better.

:::{admonition} Advanced: cost-term details
:class: note dropdown

**Compute time** is per-core work divided by per-core peak rate:

```text
compute = (B·M·N·K / (b·m·n·k)) / (peak_MACs_per_core × pt_eff)
```

`pt_eff` drops below 1 when the per-core M slice is short. The PT array
streams M in passes of `_PT_ROWS = 8` rows, and `pt_passes = (M/m) / 8`.
Below the `_TARGET_PT_PASSES = 5` target, startup and drain overhead is
amortised over too little work, so effective throughput falls off as
`(pt_passes / 5) ** 0.25`.

**HBM time** is bytes moved divided by aggregate LPDDR5 bandwidth,
scaled by a cohort penalty:

```text
hbm = (B·M·K + W·K·N + B·M·N) × 2 bytes / 204.8 GB/s × cohort_penalty
```

`W` is `1` for a shared 2D weight and `B` for a true bmm (the weight is
not replicated across batch). Each operand is broadcast to the cores
that split the orthogonal dim; up to `_COHORT_LIMIT = 8` cores share a
broadcast for free. Past that, contention makes effective bandwidth
fall off as `cohort_penalty = (fanout / 8) ** 0.75`, where `fanout` is
`n` for a true bmm and `max(m, n)` for a shared weight.

**PSUM time** is the cost of a K-split reduction:

```text
psum = max(0, k − 1) × (B·M·N / (b·m·n)) × psum_coeff
```

A K-split spreads the reduction over `k` cores at the cost of `k − 1`
partial-sum hops, charged per per-core output tile rather than the
whole output. `psum_coeff` is `1.0e-3 µs` for a shared weight and
`1.0e-4 µs` for a true bmm. The term is zero when `k = 1`, which is why
non-K splits are usually cheaper for matmuls that are not
bandwidth-bound.

**Shape and tie-break penalties** are several small additive terms that
separate compute-equivalent splits and bias the planner away from kernel
shapes the codegen handles poorly:

- The M-lane underuse term adds `10 µs` per log2 step when the M split
  exposes fewer M lanes than the target.
- The M-tile underfill term adds `30 µs` per log2 step when per-core rows
  fall below `_M_TILE_UNDERFILL_TARGET = 16`.
- The wide-N term adds `25 µs` per log2 step when the per-core N tile
  exceeds `_TARGET_N_TILE_ELEMS = 512` elements.
- The value-matmul and shared-projection shape terms penalize splitting a
  small output dim against a much larger reduction dim, using size ratios
  rather than op names.
- The core-underuse term adds a soft `150 µs` per log2 step below the full
  core budget, so a lower-core split with good measured performance can
  still win.

The batch term adds a small overhead for a true-bmm batch split, because
batch items are independent and gain nothing from being split across
cores:

```text
batch = log2(max(1, b)) × 10 µs        # 0 for a shared weight
```

A shared-weight projection has no batch dim to split, so the term is
zero.

The constants are defined in
[`work_division.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/work_division.py):
the peak MAC rate per core, HBM bandwidth, cohort limit and exponent,
PSUM coefficients, the tie-break weights, and the batch penalty. They are
internal tuning constants and are not user-configurable. The values are
fit to measured Spyre behaviour and re-tuned across hardware revisions.
:::

## Pass 2 — Work Distribution (`work_distribution`)

This pass is the default for every op Pass 1 did not claim. It runs
after Pass 1 has finished across all operations.

For each remaining op, `work_distribution_pass` does three things:

1. It computes the op's [span floors](#span-floors), which every split
   it commits must meet.
2. It ranks the dimensions for additional core assignment via
   `prioritize_dimensions`: output dimensions first by decreasing
   stick-adjusted size, reduction dimensions last. At most one reduction
   dimension is eligible for splitting, selecting largest reachable legal
   factor within remaining core budget after output dimensions have
   absorbed their share of cores. If the floors already split a reduction
   dimension, no other reduction dimension is eligible.
3. It distributes all `max_cores` across the floored and priority
   dimensions with `multi_dim_iteration_space_split`. The function
   first applies the floors as minimum requirements, then
   greedily assigns the largest valid divisor of each remaining
   dimension to the leftover core budget.

The final splits are committed to `op.iteration_space_ownership`, which
stays in operation-symbol space through LX planning.

### Hard split domains

Operation constraints may provide `allowed_splits`, the exact legal factors for
an iteration dimension. Domains are intersected when multiple constraints apply.
A domain containing `1` permits leaving that dimension unsplit. A domain that
excludes `1`, such as `{2, 4, 8}`, also establishes a mandatory baseline: the
planner reserves its smallest factor (`2`) before greedy distribution, then may
grow it to any larger legal factor (`4` or `8`) if core budget remains. Thus an
explicit legal-factor domain can encode a minimum split without a separate
constraint field. `{2}` instead pins the dimension to exactly `2`.

The [span floors](#span-floors) are separate hardware-span minimums. Each
floor must itself be a member of any applicable `allowed_splits` domain
(computing the floors raises `Unsupported` otherwise), and every division,
hint and LX candidate must meet them. A split may use any legal factor at
least as large as the floor; it need not be a multiple of it.

Overlapping view reads impose another hard domain. For example,
`x.unfold(d, 4, 2)` reads a coordinate of the form `2*w + k`: the window
variable `k` iterates over four values, but its physical device dimension
holds only two. The planner splits `k` so each core reads at most two values.
If `k` is reduced and must stay whole, each core instead gets one `w` value
and one value of every physical dimension outside it. A preceding slice adds
a base offset but does not change these restrictions. If no legal division
fits the core budget, compilation raises `Unsupported` rather than emitting
an incorrectly addressed read. A symbolic inner window extent is rejected
until the planner can prove a safe bound for every runtime size.

A view that splits a sliced dimension unevenly imposes a third
(`pitched_split_domains`). `x[:256].view(4, 64, 64)` of a `[272, 64]`
float32 tensor reads device row `64*g + h` of a 272-row axis, and a float32
row is two sticks. The backend builds every in-core stride from the
dimension sizes (with gaps only in whole units of a dimension), so the
second stick is reached 4 x 64 = 256 rows on instead of 272: 272 is not a
whole number of 64-row groups (issue #6738). Each core's start address is
exact, though, and SuperDSC writes it from the axis's true extent
(`TensorArg.pitch_scale`). So the planner gives each core a single value of
every device dimension outside such a split. Here that is one stick column
per core, and no core steps across the short stride. The rule covers the
op's output as well as its inputs. The `view`/`reshape` lowering copies the
slice into a buffer of its own first, where the parts cover the dimension
exactly, when:

- the core budget cannot cover that (a single core, or more stick columns
  than cores);
- the last stick column is only partly filled;
- the split is of the stick dimension itself, or a dimension the core count
  depends on is symbolic;
- a reader of the view cannot be divided that way. Pointwise ops, copies and
  single-axis reductions or scans can. A reduction over several axes cannot,
  because `plain_reduction_k_split_domains` keeps all its reduction variables
  on one core, and neither can a convolution or pool, which describe their
  windows through fields of their own.

:::{admonition} What gets written to `iteration_space_ownership`
:class: note

The pre-scheduler carrier is a `TensorWorkDivision`: `work_slices` maps
operation iteration symbols to slice counts, and `core_id_to_work_slice`
records the selected symbol-keyed core assignment. LX planning consumes this
ownership directly. Cost-model reporting also reads this ownership before the
final Scheduler boundary. `finalize_work_division_for_scheduler()` then converts
the splits to legacy coefficient-keyed `op_it_space_splits` transport so
Scheduler/codegen can survive iteration-symbol renaming.

For the worked example below, the pre-scheduler ownership is
`{M: 16, N: 1, K: 2}`. The M/N splits use write-index coefficients and the K
split uses a read-index coefficient. Splits with an axis absent from its index
or collisions between nontrivial axes are rejected; finalization checks again
before encoding.
:::

Two op-kind constraints apply on top of the algorithm above. For
pointwise ops there is no reduction dimension, so the ranking step
considers only output dimensions. For reductions, span-required splits
may include at most one reduction variable. If more than one reduction
variable would have to be split to satisfy the 256 MB span limit, the
compiler raises an error.

(topk-work-division)=

## TopK work division

TopK reductions use constraint-based work division:

1. **k is split, capped at 4 rows per core.** Every divisor `d` of `k` with
   `k / d <= 4` is admitted as a candidate, subject to the core budget. For
   example, `k=8` admits splits 2, 4, and 8; the planner can choose a larger
   factor when it benefits work distribution. If no valid divisor exists within
   max_cores, the compiler raises `Unsupported`.
2. **The search-space dimension is never split.** The dimension being
   searched (the `dim` argument to `torch.topk`) must stay whole on one core.

Other output/batch dimensions are distributed across the remaining core budget
under the constraint that total cores used is `k_cores * product(other_dims) <= max_cores`.

## Keep-by-index and mask-by-index work division

`keep_by_index` and `mask_by_index` apply an index-selected mask while
preserving the values shape. `keep_by_index` keeps the selected elements and
replaces the rest with `fill_value`; `mask_by_index` replaces the selected
elements with `fill_value` and keeps the rest. Both share the same work division
rules. Their index tensor adds a K axis that is absent from the output. One output
coordinate absent from the semantic indices operand is selected as the full
search axis; other absent coordinates can be broadcast batch/output axes.

1. **Index-only K uses the minimum supported split.** Its legal factor is the
   smallest divisor `d` of K that satisfies `K / d <= 4` and `d <= SENCORES`.
   The hardware supports at most four selected indices per core.
2. **The selected search axis remains whole.** Every core must search the full
   masked values dimension, so its legal split is `1`.
3. **Other output and batch axes remain eligible.** The default planner uses
   them with the remaining core budget.

The Scheduler transport uses the indices read as the reduction-split reference
for this operation because it carries K; the values read does not.

## Worked example: large matmul on 32 cores

Take a single matmul with `A: [8192, 32768]`, `W: [32768, 4096]`,
`O: [8192, 4096]`, all fp16, on `SENCORES=32`. The iteration space is
`{M: 8192, K: 32768, N: 4096}`, with output dims `M`, `N` and reduction
dim `K`.

### Before/after the planner

| Tensor | Unsplit per-core span | Violating dim | Span floor | After Pass 2 | Cores reading it |
|---|---|---|---|---|---|
| A `[8192, 32768]` fp16 | 512 MB | K (outermost) | K minimum = 2 | M = 16, K = 2 | each core reads (512 rows) × (16384 K) = 16 MB |
| W `[32768, 4096]` fp16 | 256 MB | none (at limit) | — | M = 16, K = 2 | each core reads (16384 K) × (4096 N) = 128 MB |
| O `[8192, 4096]` fp16 | 64 MB | none | — | M = 16, K = 2 | each core writes (512 rows) × 4096 = 4 MB |

The span floors require a split (`K = 2`). The cost-model planner (Pass 1)
declines whenever they do, and Pass 2 distributes the remaining cores.
Without the floor, the planner would enumerate divisors of `(B, M, N, K)`
and price each feasible combination with the cost equation.

Pass 2 keeps the `K = 2` floor as a lower bound. A split may use any legal
factor at or above that floor. With 16 cores remaining per K-slice, it ranks
output dims by size (`M = 8192`, `N = 4096`) and assigns all 16 cores to `M`.
Final split: `{M: 16, N: 1, K: 2}`.

| Dim | Size | Split | Per-core |
|---|---|---|---|
| M | 8192 | 16 | 512 rows |
| N | 4096 | 1 | 4096 cols |
| K (reduction) | 32768 | 2 | 16384 |

### Core grid

The 32 cores form a 16 × 2 grid: 16 along M, paired up across the K
split. The core-ID permutation (`core_to_slice_mapping` in
`core_mapping.py`, applied in `pass_utils.py`; see
[Codegen pairing for K-splits](#codegen-pairing-for-k-splits))
arranges the K-collaborators on adjacent ring positions, so
`(c0, c1)` accumulate M-slice 0, `(c2, c3)` accumulate M-slice 1,
and so on:

```text
M-slice:    0    1    2    3    4    5    6    7   ...   15
         ┌────┬────┬────┬────┬────┬────┬────┬────┬─────┬────┐
K = 0..  │ c0 │ c2 │ c4 │ c6 │ c8 │c10 │c12 │c14 │ ... │c30 │
K = 1..  │ c1 │ c3 │ c5 │ c7 │ c9 │c11 │c13 │c15 │ ... │c31 │
         └────┴────┴────┴────┴────┴────┴────┴────┴─────┴────┘
                                                          ↑
                              PSUM(c_{2i}, c_{2i+1}) → row i
                              (K-pair on adjacent ring positions,
                               so the PSUM hop count is 1)
```

### A small-M, narrow-N counterexample

Switch to `A: [8, 1024]`, `W: [1024, 1024]` on 32 cores. No tensor
violates the span limit, so the op has no span floors. Pass 1 enumerates
divisors of `M = 8`, `n_sticks`, and `k_sticks`, prices each feasible
combination, and commits the argmin. Pass 2 skips the op.

## Interaction with SDSC and scratchpad planning

### Codegen pairing for K-splits

When any planner selects a K-split, the compiler permutes physical
core IDs so the cores collaborating on the K reduction occupy adjacent
ring positions. The permutation is implemented in
`core_to_slice_mapping` in `core_mapping.py`, invoked from
`pass_utils.py` and `spyre_kernel.py` with a `contiguous_dim` argument.
It drops PSUM accumulation hops from
`m × n` to 1, which is what makes cross-core K reductions cheap at
runtime. The permutation runs whenever any planner
picks a K-split. It takes K as the matmul's last loop. Alignment can add
range-1 loops after K, for example for a batch-1 matmul in a `for_each_tile`
body. `simplify_op_spec` moves these batch loops to the front, so K stays last.
Split plain reductions (`K_FAST_REDUCTION_OPS`: sum, mean, max, min, prod,
exx2, absmax and quantscalepertokenfp8) get the same order unless
`SPYRE_K_FAST_PLAIN_REDUCTIONS=0`. So do direct conv2d and conv1d
(`SPYRE_CONV2D_DIRECT=1`) when they split their in-channel loop, unless
`SPYRE_K_FAST_CONV2D=0`. So do topk and the index-masking ops (keep_by_index,
mask_by_index) when they split k, unless `SPYRE_K_FAST_TOPK=0`. topk's output
indexes k, so for topk the loop is the split loop that no input indexes.

:::{figure} ../_static/images/work-division/core-id-k-mapping.svg
:alt: Default core order places the two K slices of one output tile four cores apart; contiguous_dim on K places them on adjacent cores.
:width: 100%

`contiguous_dim` selects which dimension varies fastest across `core_id`.
Setting it to the K dimension puts the cores that reduce the same output
tile next to each other, so their partial sums accumulate over one ring
hop instead of several.
:::

### Scratchpad planning

With `SPYRE_LX_PLANNER_RELAYOUT=1`, a supported LX copy can connect
different producer and consumer partitions. A matmul's split reduction makes
its output partial, not its input: input placement uses the values each
consumer actually needs. Expansion to more cores uses the same ownership
proof for pointwise and matmul consumers. One reduction can take the copy:
a sum that reads a counted-loop carry after the loop, for example the sum
over the per-group accumulators of a `for_each_tile` loop. Only a
co-optimizing solve that decides relayouts offers this copy, and only for
a carry that no other op writes after the loop. If the solve takes it and
kernel preparation keeps it, the carry and its in-loop updates stay in LX.
Existing core-domain, capacity, lifetime and whole-source fallback
restrictions still apply; this does not change the work chooser's policy.

(split-k-results-in-lx)=

#### Split-K results in LX

For `A[128,256] @ B[256,128]`, let eight producer cores use
`(M,N,K)=(1,2,4)`. Each output column half is calculated by four cores,
each adding 64 of the 256 terms. With K varying fastest, cores 0–3 calculate
columns 0–63 and cores 4–7 calculate columns 64–127. The backend combines
each group's partial sums. Only producer cores 3 and 7 write finished values.

Let a pointwise consumer use `(M,N)=(8,1)`: consumer core `c` needs rows
`16*c` through `16*c+15`, across all 128 columns.

| Finished producer | Output held | Consumers | Piece sent to consumer `c` |
|---|---|---|---|
| 3 | All 128 rows, columns 0–63 | 0–7 | Its 16 rows, columns 0–63 |
| 7 | All 128 rows, columns 64–127 | 0–7 | Its 16 rows, columns 64–127 |

Each consumer assembles two **disjoint output pieces**, not two partial sums.
No addition takes place in this copy. The reduction over K was completed by
the producer; splitting N divided the finished output into column pieces.

Planning first selects the producer cores holding finished values. It then
uses the same partition intersections as ordinary LX copies. The frontend
records only the finished producer cores, here `(3, 7)`, and exposes only
those cores as holders of the input. The existing backend derives the
connections and byte ranges from the producer and consumer placements.
There is no separate producer-consumer list stored or emitted by the frontend.

The copy keeps the source and destination physical core domains separate from
their slice counts. If several destination cores hold the same slice, the
schedule frame repeats over the destination's physical core domain, not over
the number of slices. Source-only scheduling cores do not add destination
copies.

Consumers with the same destination ownership share one copy. Different
destination ownerships require separate copies. Each copy must satisfy the LX
capacity and lifetime checks.

Different dimensions can require different movements in one copy. For an
8×8 tensor, a 2×4 producer partition holds 4×2 pieces; a 4×2 consumer partition
needs 2×4 pieces. Each producer splits its rows between two consumers, and
each consumer collects columns from two producers. Ordinary eight-core
copies support this combination without separate gather/scatter operations.
Completed-result copies use the same intersections, subject to the limits below.

**Current limits:**

- The core at the last position of each reduction group holds the finished
  value. Position, not core number, decides: the cores of a group need not be
  adjacent. The K-fast order is a placement preference, not a requirement.
- The consumer can take the producer's own ownership. With the K-fast order, a
  pointwise consumer that uses the same division reads the slice of its group
  on every core of the group, but only the last core of the group holds it. The
  copy is certified by its finished producer cores, so it is built even though
  the two ownerships are equal. An ordinary copy with equal ownerships is still
  rejected: nothing would move.
- The producer is a matmul, or a `sum`, `max`, `min`, `prod`, `mean` or
  `absmax` (`any`, `all`) reduction. It can use fewer cores than the machine.
  Other reductions keep their result in HBM, including a reduction over the
  stick dimension and a `sum` in fp32.
- The consumer core count must divide the producer's core count or be a
  multiple of it. A consumer core can collect several finished pieces, and
  several consumer cores can read the same piece. The numbers do not need to
  match across cores: with 24 cores, 12 output slices and 8 consumer cores, some
  finished pieces feed one consumer and some feed two.
- A consumer core can collect at most as many pieces as the producer has
  finishing cores. The reduction split is at least 2, so this is at most half
  of the producer's cores (16 on 32 cores). The eight-source limit of ordinary
  copies does not apply. Fan-in 16 was run on 32 cores.
- A consumer that reads only part of the result does not use this copy.
- A producer inside a counted loop needs `SPYRE_LX_SAME_TILE_GROUP_RELAYOUT=1`.
  An in-place update of a loop carry can read the copy when the producer is
  fresh storage written once in the same loop body.
- Existing LX capacity, lifetime, layout and whole-source fallback checks
  still apply. A legal copy is not a promise that LX has space or is faster.
  The solver prices these copies with the ordinary relayout cost law, which
  was not fitted for them.

Without a supported relayout, different producer and consumer partitions
prevent direct LX reuse. The following example shows that HBM fallback.
Co-optimization can instead choose matching partitions; relayout can connect
supported mismatched partitions without changing either operation's division.

```text
Aligned splits (LX reuse possible)        Mismatched splits (DDR round-trip)
──────────────────────────────────        ──────────────────────────────────
  Op A: split M=4, N=8                      Op A: split M=4, N=8
            │                                         │
            ▼                                         ▼
       ┌──────────┐                             ┌──────────┐
       │ tensor T │  stays on LX                │ tensor T │  spills to DDR
       └──────────┘                             └──────────┘
            │                                         │
            ▼                                         ▼
  Op B: split M=4, N=8                      Op B: split M=2, N=16
        ✓ reuse                                   ✗ DDR reload
```

A graph-aware co-optimisation pass runs by default
(`CO_OPTIMIZING_LX_PLANNING=0` opts out). See the
[scratchpad planning](scratchpad_planning.md) doc for details.

## User Work-Division Hints

Users can override the automatic work-distribution choice with
`spyre_hint(work_div={...})`. The hint dictionary maps named tensor dimensions
to the requested number of core slices for that dimension:

```python
from torch_spyre._inductor import spyre_hint
from torch_spyre._inductor.wsr.propagate_named_dims import (
    declare_tensor_dim,
    name_tensor_dims,
)

declare_tensor_dim("M", M)
declare_tensor_dim("K", K)
declare_tensor_dim("N", N)
name_tensor_dims(x, ["M", "K"])
name_tensor_dims(y, ["K", "N"])


def fn(x, y):
    with spyre_hint(work_div={"M": 2, "K": 4}):
        return x @ y
```

The compiler resolves each user-facing name onto the concrete iteration
variables for each operation in the hint scope. Tiling is expressed with
`for_each_tile` rather than a hint, and a `spyre_hint(work_div={...})` scope
wrapped around a `for_each_tile` call divides the operations in the loop body
across cores.

When the work-division planner sees a resolved user hint, it validates the
request and commits the accepted splits directly instead of running the
automatic priority-based distribution. Hinted dimensions are considered in user
priority order. If adding a later split would exceed `SENCORES`, the compiler
logs a warning and skips that split. For matmul reductions, a user hint also
bypasses the analytic cost-model split selection; the hint takes ownership of
the accepted split decision. Validation checks that:

- every split value is a positive integer
- accepted splits do not exceed `SENCORES`
- every accepted split evenly divides the stick-adjusted dimension size
- at most one accepted reduction dimension is split

User work-division hints are intentionally authoritative, but they cannot go
below the [span floors](#span-floors). A hinted split below its dimension's
floor raises `Unsupported`, naming the dimension and the floor. A floored
dimension the hint does not name stays unsplit, and `raise_if_per_core_overflow`
then raises `Unsupported` if the resulting per-core span exceeds the hardware
limit.

`fits_span_without_tiling(op, max_cores)` answers the same question without
committing anything: it runs the search `work_distribution_pass` runs, applies
the check above, and returns whether the span fits. Span-overflow tiling uses it
to tile only what work division cannot place on its own.

Set `SPYRE_INDUCTOR_IGNORE_WORK_DIV_HINTS=1` to ignore `spyre_hint(work_div={...})`
annotations and use the automatic work-distribution planner.

:::{note}
Work-division hints also hold under co-optimization, which is on by default. An
op whose hint resolves onto its own dimensions is pinned to the division this
pass committed, so the joint solver cannot re-slice it. The pin covers the whole
op: dimensions the hint does not name stay unsplit even when that leaves cores
idle, and a neighbouring buffer whose division no longer matches the hinted op
may be kept out of LX. Ops in the hint scope that have none of the hinted
dimensions are not pinned.
:::

## Limitations and Future Work

**Current limitations:**

- Dimensions must divide evenly by the slice count (no uneven splits).
- Named work-division hints are reliable for dimensions that remain distinct
  iteration-space dimensions. Hints that target component names inside a
  reshaped compound dimension, such as reshaping `[B, M, K]` to `[B*M, K]`
  before matmul and hinting `work_div={"M": ...}`, are not guaranteed to map to
  the requested component yet.
- Only `Pointwise` and `Reduction` IR nodes are dispatched for work
  division. `ExternKernel` and `FallbackKernel` nodes are skipped.
- TopK reductions use constraint-based work division, so `work_div` hints
  are not supported for TopK operations.
- Each pass plans one op at a time. Adjacent ops can pick incompatible
  per-core splits for a shared tensor, which the LX scratchpad planner
  then treats as a core-division mismatch.
- The cost-model planner declines on bmms with a shared 2D weight,
  because pricing the broadcast of the shared weight needs weight-rank
  awareness the current cost function does not have. Those bmms fall
  through to Pass 2.
- Stick-dim padding is approximated rather than retrieved from the
  layout: `adjust_it_space_for_sticks` rounds each stick variable up to
  a whole number of sticks (FIXME there). Non-stick dims do read their
  padding from the layout: `adjust_it_space_for_padding` grows an
  output dim into its device padding when every tensor using it agrees
  on the padded size and the output's `valid_elements` shows the extra
  rows are padding, not live data (`pad_iteration_space` in
  `padding.py`, [#741](https://github.com/torch-spyre/torch-spyre/issues/741)).

**Potential future enhancements:**

- Extend optimisation across operations to take data reuse and the
  wider memory hierarchy into account.
- Make the cost model bmm-aware so it can price shared-weight bmms
  correctly instead of declining.
- Validate the cost-model constants against more matmul shape sweeps
  and re-tune them as new Spyre hardware revisions are released.

## See Also

- [Tensor Layouts](../user_guide/tensors_and_layouts.md) covers device
  layouts and the stick memory model.
- [Scratchpad Planning](scratchpad_planning.md) covers LX placement and
  the co-optimisation work.
- [Spyre Accelerator](../architecture/spyre_accelerator.md) gives the
  full hardware overview.
