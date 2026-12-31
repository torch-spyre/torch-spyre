# Span-Overflow Hint Analysis

## Background

Spyre kernels must keep each core's memory-address span within the hardware
limit (`span_limit` of the card, `optimizer/hardware.py`: 256 MB).  Normal `work_division` splits work
across cores, but some physical layouts still expose a span that is too large
for one core.  When that happens, backend compilation can fail with Work
Division warnings, deeptools mutable-address failures, or immediate/EAR boundary
errors.

`span_overflow_hint_analysis.py` is the compiler-generated counterpart of a user-written
`for_each_tile` loop: it detects span-risky `ComputedBuffer` ops and asks existing
coarse tiling to run those ops in smaller output-range tiles.

The planner does not mutate IR directly.  It computes a `SpanOverflowTilePlan`.
The adapter in `coarse_tile_span_overflow.py` converts that plan into the same
`DimHint` and coarse-tile group format that `for_each_tile` loops use.

```text
span_overflow_hint_analysis
  -> coarse_tile_span_overflow.span_overflow_groups
  -> coarse_tile
  -> CountedLoopSchedulerNode
  -> LoopSpec codegen
```

## High-Level Contract

The planner answers this question for one op:

> If Work Division gives this op no useful span reduction, can output-range
> coarse tiling make every relevant output/input span fit under
> `span_limit`?

The important design choice is conservative validation: automatic tiles must be
safe even if Work Division later chooses a different split dimension or cannot
split the span-driving coordinate at all.  Work Division may still improve
parallelism, but correctness must not depend on it.

## Concrete Examples

This section gives examples for the main cases the pass handles.  Shapes are
representative; exact split counts can vary with Spyre physical layout, dtype,
`SENCORES`, and `span_limit`.

### 1. Pointwise Output Span Overflow

Example operation:

```python
def fn(x, y):
    return x + y


x.shape == y.shape == (1, 8195, 256, 64)
```

The output is large enough that one physical output coordinate can span more
than the limit.  The Pointwise path collects an output candidate and emits an
output-range tile, for example:

```text
selected_host_dim = 1
split_count       = 5
```

Conceptually this is equivalent to tiling the add by hand with `for_each_tile`:

```python
def body(_, tiles):
    x_tile, y_tile = tiles
    return None, x_tile + y_tile

_, out = for_each_tile(body, (x, y), dims=(1, 1), tile_size=8195 // 5, out_dim=1)
```

Code flow:

```text
plan_span_overflow_tile
  -> Pointwise branch
  -> _has_indirect_reads(op) == False
  -> _output_span_candidates_from_op
  -> _search_min_cost_tile_plan
  -> _post_tile_layout_for_splits
  -> _remaining_span_candidates_after_tile
  -> SpanOverflowTilePlan(levels=(host_dim=1, split_count=5))
```

### 2. Pointwise With Indirect/Gather Read

Example pattern:

```python
def fn(x, index):
    return x[index] + 1
```

A gather is an indirect read inside a `Pointwise` op, so the planner handles it
here.  Work division cannot bring a large gather under the span limit -- the
shared table keeps one base address on every core -- so the candidates are moved
onto the table's own data dims, which a tile can advance uniformly.

Any other indirect-access op keeps its dedicated lowering path and is skipped.

Code flow:

```text
plan_span_overflow_tile
  -> Pointwise branch
  -> _has_indirect_reads(op) == True
  -> _gather_data_dim_candidates
  -> work division first: fits_span_without_tiling -> return None if it fits
  -> otherwise the shared cost search
```

### 3. Reduction Output Span Overflow

Example operation:

```python
def fn(x):
    return x.sum(dim=-1)


x.shape == (1, 8195, 256, 64)
out.shape == (1, 8195, 256)
```

The reduction output itself can have an unsafe physical span.  The planner uses
the same output-candidate path as Pointwise, but through the Reduction branch.
If a safe output-range tile exists, it emits a normal output-dim plan.

Code flow:

```text
plan_span_overflow_tile
  -> Reduction branch
  -> _has_indirect_reads(op) == False
  -> op.data.ranges is not empty
  -> _output_span_candidates_from_op
  -> _input_span_candidates
  -> _search_min_cost_tile_plan
```

### 4. Reduction Input Span Controlled By Output Dim

Example operation:

```python
def fn(x):
    return x.sum(dim=0)


x.shape == (2, 20, 16, 64)
out.shape == (20, 16, 64)
```

The output may be smaller than the input, but reading `x` can still span too
much memory.  If the overflowing input physical coordinate is controlled by an
output symbol, such as the output `20` dimension, output-range tiling can reduce
the input span.

A small codegen test uses a patched span limit and checks for:

```text
LoopSpec(
count=sympify('10')
op='sum'
tiled_symbols=[[sympify('c0')]]
```

Code flow:

```text
plan_span_overflow_tile
  -> Reduction branch
  -> _output_span_candidates_from_op
  -> _input_span_candidates
       -> _input_span_infos_controlled_by_output_dims
          -> device coordinate contains output symbol
          -> create input-derived SpanOverflowCandidate
  -> _search_min_cost_tile_plan
```

### 5. BMM / LM-Head Input Span Controlled By Output Dim

Example operation:

```python
def lm_head(x, weight):
    return torch.nn.functional.linear(x, weight)


x.shape == (2, 64)
weight.shape == (1024, 64)
out.shape == (2, 1024)
```

Lowering can represent this as a restickify producer followed by a
batch-matmul-style reduction.  The BMM symbol model is:

```text
C[b, m, n] = reduce_k A[b, m, k] * B[b, k, n]
```

Spans controlled by `b`, `m`, or `n` are output-range tileable.  Spans
controlled by `k` are not.  In the LM-head lowering, the restickify producer is
auto-tiled on its vocab output dim, and the BMM consumer **joins that
producer's group** (see [Adapter and Coarse
Tiling](#adapter-and-coarse-tiling) below) when it tiles the
corresponding output `n` dim at the same split count — one synchronized loop
nest, the producer's per-tile weight slice feeding the consumer's per-tile
matmul.  Codegen therefore sees a restickify `LoopSpec` and a BMM sharing that
loop:

```text
LoopSpec(
count=sympify('4')
op='ReStickifyOpHBM'
tiled_symbols=[[sympify('c0')]]

op='batchmatmul'   # same loop, tiled on the corresponding output n dim
```

The join is gated: split counts must match *and* the consumer's tiled loop
variable must actually index the producer's tiled dim through the read
(`_consumer_shares_group_tiled_dim`), so unrelated dims that merely share a
split count are not fused.  A Reduction can only join on an **output**-range
tile, never the reduction (`k`) range, and each auto-tiled producer feeds at
most one reduction consumer.

The join is reduction-type-agnostic: any Reduction (`sum`, `mean`, `max`,
matmul/BMM, ...) tiled on a shared output dim may join.

The reverse direction is also supported: a Reduction that joins nothing
**opens a run of its own**, so a directly-connected consumer can fuse into its
loop — Pointwise (BMM → PW) or another Reduction (BMM → BMM, BMM → `sum`).
Tile `t` of a Reduction's output dim is self-contained just as a Pointwise tile
is, so the BMM's per-tile result feeds the consumer in the same iteration
rather than being materialized in full for a second loop nest.

`_consumer_shares_group_tiled_dim` is what keeps both directions safe, and it
is load-bearing rather than a formality in each:

- **Reduction → Pointwise.** A Reduction's output dims need not sit at the same
  positions as its consumer's, and the consumer inherits the run's `host_dim`
  positionally — so without the check it could conform against the wrong dim
  and be stamped with a desynchronizing `loop_var`.
- **Reduction → Reduction.** The producer's tiled dim may land on the
  consumer's **reduction (`k`) range**. In `bmm(bmm(q, k), v)`, a producer
  tiling its `n` dim feeds a consumer whose `k` *is* that `n`, so tile `t` of
  the producer is a partial slice of the consumer's reduction and pairing them
  per-iteration would compute a partial sum. `k` never appears in the
  consumer's output coordinates, so the intersection is empty and the pair is
  rejected — while the safe variants of the same chain (producer tiling `b` or
  `m`, or tiling `n` with the consumer reading it as its B operand) still
  verify and join.

Every read dep is checked, not just one per producer: a consumer can read the
same tiled buffer through several deps at different indices (`x @ x.T`), and
verifying only one access pattern would let a partial-result read through
whenever it was paired with a safe one.

The correspondence is checked **per tile level**, pairing producer level `i`
with consumer level `i`.  A plan can carry several levels (one per output dim
it must tile), and levels are paired by position everywhere else in the pass —
split counts are compared positionally and `_dims_to_hints` zips levels to
hint IDs in the same order.  Matching a producer level against the union of the
consumer's tiled symbols would therefore accept a *crosswise* match, where
every level corresponds to some consumer level but never the one it will share
a loop with.  The two forms are equivalent for single-level plans; per-level is
the fail-closed one once a plan has more than one level.

Code flow:

```text
plan_span_overflow_tile
  -> Reduction branch
  -> _is_batch_matmul_reduction(op) == True
  -> _bmm_output_symbol_to_dim
       -> verify exactly one reduction-only symbol, k for input-span candidates
  -> _input_span_candidates
  -> _search_min_cost_tile_plan
```

### 6. Multiple Overflowing Host Dims

Example pattern:

```python
x.shape == (4096, 4096, 4096, 64)
out = x + 1
```

More than one physical coordinate can independently exceed the span limit.  The
planner creates candidates for each overflowing host dim, generates legal split
candidates for each dim, and searches combinations.

A multi-level result looks like:

```python
SpanOverflowTilePlan(
    levels=(
        SpanOverflowTileLevel(selected_host_dim=0, split_count=2),
        SpanOverflowTileLevel(selected_host_dim=1, split_count=2),
    ),
)
```

Code flow:

```text
_output_span_candidates_from_op -> candidates for dim 0 and dim 1
_candidate_axes                 -> order output/reduction axes by pressure
_split_candidates_for_axis     -> legal divisors per axis
_iter_split_combos              -> cheapest combos first
_remaining_span_candidates_after_tile -> accept only if all spans are safe
```

### 7. Input Stick-Alignment Rejection

Example pattern:

```text
output dim m is safe to split in the output layout,
but the same m symbol maps to the within-stick dim of a transposed BMM input.
```

The planner rejects the split if it would cut through physical sticks in any
input dependency.  This prevents a plan that is legal for the output tensor but
unsafe for an input tensor.

`_input_stick_alignment_error` checks every input dimension the split symbol
contributes to, not only a dimension it controls alone.  A single input
dimension's coordinate can be jointly controlled by the symbol together with
another symbol (e.g. an interleaved/collapsed physical stride after a view or
transpose) -- checking only dimensions where the symbol is the sole free
symbol would silently skip stick alignment for that dimension entirely.

Both `_post_tile_stick_alignment_error` and `_input_stick_alignment_error`
depend on `_within_stick_host_dim` to identify which host dim is the
within-stick dim for a given layout.  If no host stride exactly matches the
device layout's stride-map entry, `_within_stick_host_dim` returns `None`
rather than guess a fallback dim, and the caller treats that as "cannot
verify, reject the split" -- matching the "skip/reject rather than guess"
discipline used elsewhere in this pass (ambiguous BMM symbol maps return
empty; `_resize_device_layout` raises rather than guess an ambiguous stick
dim by elimination).

Code flow:

```text
_split_candidates_for_host_dim
  -> _post_tile_stick_alignment_error(op.layout, host_dim, split)
       -> _within_stick_host_dim(op.layout)
  -> _input_stick_alignment_error(op, host_dim, split)
       -> map output host dim to output symbol
       -> find every input dim that symbol contributes to
       -> check that input layout's stick dim is not cut, via
          _post_tile_stick_alignment_error -> _within_stick_host_dim
```

### 8. Reduction-Controlled Span: Reduction-Range Tiling

Example operation:

```python
def fn(x):
    return x.sum(dim=1)  # x.shape == (1, 65536, 16, 64); reads all of x
```

When the only overflowing input coordinate is controlled by the reduced axis,
no output-range tile can shrink it -- the reduction range itself must be split
and accumulated in rounds.  This is supported for:

- batch-matmul `k` (the original case); and
- a non-matmul `Reduction` whose `reduction_type` is one of `sum`, `prod`,
  `max`, `min` **and** which has exactly one reduction range
  (`_supports_reduction_range_tiling`).  These recombine associatively through
  coarse tiling's identity-fill + per-tile combine + drain path
  (`coarse_tile._reduction_identity_value` / `_insert_combine_op`).

The planner emits a `SpanOverflowTileLevel(selected_host_dim=0,
is_reduction=True)` -- `selected_host_dim` is the reduction-range position,
always `0` here.  It joins the same bounded search as the output axes, so the
result can be reduction-only or a nested output+reduction plan.

Code flow:

```text
_input_span_candidates
  -> _supports_reduction_range_tiling(op) == True
  -> _bmm_k_span_infos  (name retained; now covers sum/prod/max/min too)
       -> reduction-only coordinate span > span_limit
       -> SpanOverflowCandidate(is_reduction=True)
  -> _search_min_cost_tile_plan
       -> _split_candidates_for_axis -> _bmm_k_split_candidates (exact divisors)
```

Still unsupported (raise `Unsupported` with a clear message rather than
silently dropping the overflow -- `_has_untileable_reduction_span`):

- `mean` (its per-tile scale factor needs separate handling);
- more than one reduction range on one op (coarse tiling tiles at most one
  reduction dim per level).

`xor_sum` / `any` / welford (no Spyre kernel lowering) are outside this raise's
scope (`_REDUCTION_RANGE_FAMILY`) entirely -- a reduction-only overflow on one
of these is still silently skipped, the same as before this feature existed.

### 9. Coordinate Jointly Controlled by Two Output Symbols

Example pattern:

```text
device coordinate = floor(h / 2048) + floor(2 * Mod(l, 2048))
```

Some physical layouts interleave two logical dims into one physical stride --
for example a device dimension whose coordinate is a sum of independent terms
in `h` and `l`.  Earlier this was skipped outright because coordinate
discovery only accepted a coordinate driven by exactly one output symbol; that
silently dropped the coordinate from span analysis entirely, so its span was
never checked against `span_limit` even after tiling other dims.

`_coordinate_span_elems` computes a conservative span bound by summing each
free symbol's independent contribution, so a coordinate mixing two or more
*output* symbols can be evaluated like one with a single symbol.  Plain
monotonic terms are checked at endpoints.  Mod-wrapped terms are evaluated at
a wraparound critical point in the full term expression, preserving scale
factors such as `2 * Mod(l, 2048)`.

A per-symbol term can contain more than one `Mod` atom on that same symbol
with different moduli (e.g. two overlapping/interleaved stick strides both
keyed on the same loop variable).  The term is evaluated at every such atom's
own critical point plus both domain endpoints, and the true max/min is taken
across all candidates -- evaluating only at a single critical point derived
from the smallest modulus would risk assuming that modulus's wraparound also
maximizes every other `Mod` term summed alongside it, which is not generally
true.

The critical-point trick itself is only exact when a `Mod`'s argument is the
*bare* symbol.  A coefficient on the argument (e.g. `Mod(3 * h, 64)`) wraps at
different symbol values than `modulus - 1`, and evaluating only at the naive
critical point can silently underestimate the span (confirmed: `Mod(3 * h,
64)` over `h` in `[0, 100)` has a true max of 63 at `h=21`, not the 61 found
by evaluating only at `h=63`).  `_coordinate_span_elems` detects this case and
returns `None` (the same "cannot determine, skip this candidate" signal every
caller already handles) rather than trust an unproven bound.

Discovery accepts a coordinate as long as every free symbol is
output-controlled (still rejecting any coordinate that also involves a
reduction-only symbol) and registers one candidate per contributing host dim,
so the combo search can consider splitting them together.

Code flow:

```text
_output_span_candidates_from_op / _input_span_infos_controlled_by_output_dims
  -> output_syms = symbols in coord that are output-controlled
  -> skip only if some free symbol is reduction-only
  -> split_by_symbol = {sym: split_by_host_dim[dim(sym)] for sym in output_syms}
  -> coord_span_elems = _coordinate_span_elems(coord, dep, split_by_symbol)
  -> one SpanOverflowCandidate/InputSpanInfo per symbol in output_syms
```

## Entry Point

The planner entry point is:

```python
plan = plan_span_overflow_tile(op, max_cores=config.sencores)
```

It returns:

```python
SpanOverflowTilePlan(
    levels=(
        SpanOverflowTileLevel(selected_host_dim=..., split_count=...),
        ...,
    ),
    chunking_infos=(...),
    reason="...",
)
```

or `None` if no automatic span-overflow tiling is needed or supported for that
op.

`span_overflow_groups(graph)` consumes the plan, decides synthetic `DimHint`s
for each op (without assigning them — that is left to the caller, see
"Adapter and Coarse Tiling" below), and returns groups in the standard
coarse-tile group format:

```python
[([op], [(hint_id, split_count), ...])]
```

Whether a level tiles an output range or a reduction range is stored on the
per-op `DimHint` (`is_reduction`), not in the group-level `levels` list.
Output-range automatic hints have `is_reduction=False`; reduction-range hints
have `is_reduction=True`. Plans containing a reduction-range level are emitted
as independent singleton groups, including combined output+reduction plans.

## Scope

The production planner handles:

- `ComputedBuffer` ops with `Pointwise` data;
- `ComputedBuffer` ops with non-scalar `Reduction` data;
- output layout span overflow;
- reduction/BMM input span overflow when the span is controlled by output
  symbols;
- input span overflow controlled by the single reduction symbol -- BMM `k`, or
  a `sum`/`prod`/`max`/`min` reduction with one reduction range -- searched
  together with the output dimensions to allow reduction-only or combined
  plans;
- one or more output host dimensions per op, bounded by `_MAX_TILE_DIMS`;
- static `FixedTiledLayout` metadata only.

The planner skips:

- non-`ComputedBuffer` ops;
- non-`FixedTiledLayout` ops, including mutation/copy-back intermediate layouts;
- symbolic/dynamic layout metadata;
- scalar/full reductions where `op.data.ranges` is empty;
- Reduction ops with indirect/gather/scatter-style reads (a Pointwise gather
  is planned here; see above).

It raises `Unsupported` (rather than skipping) when a reduction-only input span
overflows but the op cannot be reduction-range tiled -- `mean` or more than one
reduction range.  `xor_sum` / `any` / welford overflows are not covered by this
raise (see Known Limitations) and are silently skipped instead.

### Support Matrix

| Case | Supported? | Planner behavior |
|---|---:|---|
| Pointwise output span overflow | Yes | Emit one or more output-range tile levels |
| Pointwise indirect/gather read (a gather) | Yes | Emit tile levels on the table's data dims |
| Other indirect-access op | No | Return `None`; its own lowering path owns it |
| Reduction output span overflow | Yes | Emit output-range tile levels if post-tile layout validates |
| Reduction input span controlled by output dim | Yes | Emit tile for the matching output dim |
| Coordinate jointly controlled by 2+ output symbols | Yes | Emit a candidate for each contributing dim |
| `sum`/`prod`/`max`/`min` input span controlled by the single reduction dim | Yes | Emit reduction-range level (`is_reduction=True`); reduction-only or combined output+reduction |
| `mean` / multi-reduction-range input span on the reduction dim | No | Raise `Unsupported` with a clear message |
| `xor_sum` / `any` / welford input span on the reduction dim | No | Skip silently (outside `_REDUCTION_RANGE_FAMILY`); span may still overflow |
| BMM input span controlled by `b`, `m`, or `n` | Yes | Emit tile for matching output dim |
| BMM input span controlled by `k` | Yes | Emit reduction-only or combined output+`k` levels when full validation clears every span |
| BMM input spans needing both output dim and `k` tiling | Yes | Search and validate output+`k` split combinations together |
| BMM with ambiguous reduction symbols | No | Return no BMM input candidates |
| Scalar/full reduction | No | Return `None` |
| Symbolic layout metadata | No | Return `None` |
| More than `_MAX_TILE_DIMS` overflowing host dims | No | Raise `Unsupported` |
| No legal exact divisor / stick-safe split | No | Raise `Unsupported` |
| Op already tiled by a `for_each_tile` loop | Manual wins | Auto hint is not added for that op |

## Pointwise Flow

For `Pointwise` ops, `plan_span_overflow_tile` does:

```text
check op/layout eligibility
collect output span candidates
if indirect access: move candidates to the table's data dims, and
  return None when work division alone already fits the span
search for cheapest valid tile combination
```

The main output collector is `_output_span_candidates_from_op`.  It prefers
physical address-coordinate analysis:

1. read the output `MemoryDep`;
2. map output iteration symbols to output dimensions;
3. compute physical device coordinates for the output layout;
4. walk non-stick device coordinates;
5. create one `SpanOverflowCandidate` per output symbol that controls a
   coordinate whose span exceeds `span_limit` -- a coordinate jointly
   controlled by several output symbols contributes one candidate per
   contributing dim (see [Coordinate Jointly Controlled by Two Output
   Symbols](#9-coordinate-jointly-controlled-by-two-output-symbols)).

If output write-dep or symbol-coordinate analysis is unavailable, the planner
returns no output candidates instead of falling back to stride-map guessing.
This keeps span planning on the same `MemoryDep` address-math model used by
work division while avoiding compile failures for ops that may not need
automatic tiling.

## Reduction Flow

For `Reduction` ops, `plan_span_overflow_tile` does:

```text
check op/layout eligibility
check _has_indirect_reads(op); skip if true (Reduction keeps its own path)
skip scalar reductions
_has_untileable_reduction_span(op); raise Unsupported if true
collect output span candidates
collect input span candidates (output-controlled + reduction-range)
search for cheapest valid tile combination
```

A reduction can overflow in two ways:

1. the output layout itself is too large; or
2. the output is small, but reading an input spans too much physical memory.

For input reads, `_input_span_infos_controlled_by_output_dims` walks the input
physical device coordinates.  For each non-stick coordinate it separates free
symbols into:

- output symbols: symbols present in `_output_symbol_to_dim(op)`;
- reduction symbols: symbols not present in that output map.

If every free symbol in a coordinate is output-controlled, output-range coarse
tiling can reduce that input span, so the planner creates one input-derived
candidate per contributing output symbol -- one for a coordinate driven by a
single output dim, or several for a coordinate that jointly mixes multiple
output dims onto one physical stride.  If a coordinate involves a reduction
symbol, the output-range candidate scan skips that coordinate and continues
scanning later device coordinates.  That `continue` behavior is important: a
reduction-controlled outer coordinate must not prevent discovery of a
more-inner output-controlled overflowing coordinate.

The output-range scan does not create B/M/N candidates for a coordinate
controlled only by a reduction symbol.  Instead `_bmm_k_span_infos` collects
those as `is_reduction=True` candidates for the reduction-range search -- for
BMM `k`, or for a `sum`/`prod`/`max`/`min` reduction with one reduction range.
`mean` and multi-reduction-range ops cannot be reduction-range tiled;
`_has_untileable_reduction_span` detects an overflow they cannot fix and the
planner raises `Unsupported` rather than emitting a plan that still overflows.
`welford` (and `xor_sum` / `any`) fall outside `_REDUCTION_RANGE_FAMILY`
altogether, so this guard does not see them at all -- an overflow on one of
these is silently skipped, unchanged from before this feature existed.

## BMM-Specific Symbol Mapping

Batch matmul reductions use `BATCH_MATMUL_OP` and are treated specially when
mapping output symbols:

```text
C[b, m, n] = reduce_k A[b, m, k] * B[b, k, n]
```

`_bmm_output_symbol_to_dim` starts from `_output_symbol_to_dim`, then checks
input dependencies to identify exactly one reduction-only symbol (`k`).  If
there is not exactly one such symbol, it returns `{}` and the BMM input-span
path produces no candidates.

The reduction-symbol derivation itself is not BMM-specific -- `_bmm_k_symbol`
(name retained) resolves the single reduction-only input symbol for any op
`_supports_reduction_range_tiling` accepts.  For a non-matmul reduction the
output-symbol map is plain `_output_symbol_to_dim`; only the B/M/N naming above
is matmul-specific.

BMM input spans controlled by `b`, `m`, or `n` can be fixed by output-range
tiling.  Pure `k` spans are handled by the reduction-range search, which emits
a reduction-range tile only when validation clears every span.

## Span Calculation

For a physical device coordinate at `device_dim`, span is computed as:

```python
per_core_span = (
    coord_span_elems * math.prod(device_size[device_dim + 1 :]) * dtype.itemsize
)
```

This includes the selected physical coordinate and all inner physical
dimensions, including the stick dimension.  It does not include outer physical
dimensions because those choose separate base regions; each outer coordinate is
checked as its own candidate when it varies.

Example:

```text
device_size = [A, B, C, stick]
```

- checking `A`: span is `A * B * C * stick * itemsize`;
- checking `B`: span is `B * C * stick * itemsize`;
- checking `C`: span is `C * stick * itemsize`.

The current planner uses `core_split_estimate=1` for candidate detection and
post-tile validation.  This models the worst case where Work Division provides
no additional help for that coordinate.

## Candidate Collection

Each overflow becomes a `SpanOverflowCandidate` containing a `ChunkingInfo`:

```python
ChunkingInfo(
    total_bytes=...,
    per_core_span=...,
    core_split_estimate=1,
    selected_device_dim_size=...,
    selected_device_span_stride_elems=...,
    selected_host_dim=...,
    stick_elems=...,
    reason="output span overflow" or "input span overflow for arg0",
)
```

Candidates can come from:

- output layout span analysis;
- reduction input span analysis;
- BMM input span analysis.

A single physical coordinate jointly controlled by several output symbols
produces one candidate per contributing host dim, all sharing the same
`per_core_span` (the real joint span of that one coordinate).  Requiring a
dim's own split count from `_candidate_required_split_count` on such a
candidate is a conservative starting estimate -- it assumes that dim alone
must clear the whole joint span -- but it only seeds the bounded divisor
search; the post-tile combo is always validated exactly, so an imprecise
estimate costs extra combo attempts, not correctness.

`_candidate_axes` merges candidates by `(host dim, is_reduction)` and orders dims by
decreasing span pressure.  This ordering affects the bounded combo search when
costs tie.

## Split Candidates and Cost Search

For each candidate axis, `_split_candidates_for_axis` dispatches output axes to
`_split_candidates_for_host_dim` and the reduction axis to
`_bmm_k_split_candidates` (exact divisors of the reduction range; gated on
`_supports_reduction_range_tiling`).

A split candidate is legal only if:

- it divides the selected host range exactly;
- it does not cut through physical sticks in the output layout;
- it does not cut through physical sticks in any fixed-layout input dependency
  that is addressed by the same output symbol.

The input-layout stick check matters for BMM/transposed operands.  A split can
look safe on the output layout but misalign an input tensor whose physical stick
dimension maps differently.

The search is bounded:

```python
_MAX_TILE_DIMS = 3
_MAX_SPLITS_PER_DIM = 16
_MAX_TILE_COMBOS = 512
_MAX_AUTO_TILE_SPLIT_COUNT = 64
```

If more than `_MAX_TILE_DIMS` host dimensions overflow, the planner raises
`Unsupported`.  Split candidates per dim are capped before Cartesian product
construction, and automatic split counts above `_MAX_AUTO_TILE_SPLIT_COUNT` are
rejected because current automatic `LoopSpec` lowering can materialize one SDSC
spec per coarse tile.  A plan such as `split_count=769` can therefore generate
`sdsc_0.json` through `sdsc_768.json` instead of one compact symbolic tile loop.
A user-written `for_each_tile` loop is explicit and uses the compact loop
lowering; the automatic pass is intentionally capped until auto groups can
reuse the same compact grouped lowering.
Combinations are tried in increasing cost order:

```python
cost = (
    product(split_counts),
    number_of_tiled_dims,
    max(split_counts),
    split_counts,
)
```

So the planner prefers fewer total tiles, fewer tiled dimensions, and smaller
maximum split counts.

## Post-Tile Validation

A combo is accepted only after rebuilding the hypothetical per-tile Spyre
layout and re-running span analysis.

```python
tiled_layout = _post_tile_layout_for_splits(
    op.layout,
    split_by_host_dim,
    op.get_name(),
)
```

`_post_tile_layout_for_splits` changes one or more host sizes, recomputes
contiguous host strides, and calls `_resize_device_layout` to rebuild the real
`SpyreTensorLayout` for that tile.

Then `_remaining_span_candidates_after_tile` checks:

- output spans using the rebuilt output layout and output `MemoryDep.ranges`
  shrunk to the hypothetical per-tile domain;
- reduction/BMM input spans using the candidate split map.

Only if no output or relevant input spans remain above `span_limit` does the
planner return a `SpanOverflowTilePlan`.

This is the key safety property: the accepted tile combination is validated
against the same kind of physical layout that coarse tiling will create.

## Multi-Level Plans

The planner can emit multiple output-range tile levels for one op:

```python
SpanOverflowTilePlan(
    levels=(
        SpanOverflowTileLevel(selected_host_dim=0, split_count=2),
        SpanOverflowTileLevel(selected_host_dim=1, split_count=4),
    ),
    ...,
)
```

Levels are emitted outer-to-inner by host dimension.  The adapter creates one
synthetic `DimHint` per level.  The loop-tiling lowering then gives the ops a multi-level `LoopMember`, and
scheduler/codegen lower the resulting nested `LoopNode`s as nested counted loops.

## Adapter and Coarse Tiling

`coarse_tile_span_overflow.span_overflow_groups(graph)`:

1. with `config.ignore_span_overflow_hints` enabled, keeps only ops taking
   part in an indirect access and skips the rest;
2. skips ops that a `for_each_tile` loop already tiles (they carry dim hints);
3. calls `plan_span_overflow_tile`;
4. maps each `selected_host_dim` to a concrete output loop symbol via
   `op_out_coords(op)`;
5. fuses a contiguous run of Pointwise ops into one shared group/loop when
   either (a) each op's own independent plan produces the exact same
   `(host_dim, split_count, is_reduction)` signature as the run so far, or
   (b) an op's own plan disagrees but the op directly reads a buffer written
   by the open run and the run's split is *also* legal and sufficient for
   that op on its own (`can_conform_pointwise_tile`) — the op then adopts the
   run's split instead of its own. A Reduction op does not extend a
   Pointwise run and never conforms itself — `can_conform_pointwise_tile`
   refuses any non-Pointwise op — though a Reduction-rooted run *can* be
   conformed **to**, by a Pointwise consumer that reads it and passes
   `_consumer_shares_group_tiled_dim`
   (`test_pointwise_consumer_conforms_to_bmm_producer_split`). Any Reduction
   (matmul/BMM, `sum`, `mean`, `max`, ...) may **join** an open run's group
   when it reads a producer in that run and tiles the same shared output dim
   at the same split count(s) — verified by
   `_consumer_shares_group_tiled_dim`, which confirms the consumer's tiled
   loop variable actually indexes the producer's tiled dim through the read,
   for *every* dep it reads that producer through (matching split counts alone
   do not qualify). Only output-range tiles may join (never a reduction
   range). On joining, the group is flushed immediately, so a *joining*
   Reduction is always the last member of its group and each auto-tiled
   producer feeds at most one reduction consumer.  This says nothing about a
   Reduction that *roots* a run: that one is its group's first member, and the
   group can end on a Pointwise op (`[bmm, pointwise]`).  A Reduction that
   joins nothing instead
   **opens a Reduction-rooted run** (`current_root_is_reduction`) rather than
   being emitted as a closed singleton, so a directly-connected consumer can
   fuse into its loop — Pointwise (BMM → PW) or another Reduction (BMM → BMM,
   BMM → `sum`). A *Pointwise* consumer of such a run must additionally read
   it and clear `_consumer_shares_group_tiled_dim`, since the Pointwise fast
   paths otherwise reuse the run's `host_dim` positionally, which is unsound
   once the producer is a Reduction; a *Reduction* consumer already goes
   through that check on the join branch. If nothing joins, the run flushes to
   exactly the singleton group an unjoined Reduction produced before;
6. rejects any op that reads a buffer from an already-closed auto-tiled
   group, from a producer already tiled by a `for_each_tile` loop (checked via
   the `dim_hints` attribute carrying its `loop_var_range`, since
   this pass never clears it), or from the open run without being fusable
   into it (mismatched signature and conform fails, or a Reduction that
   cannot join per step 5), since two independent loop nests over the same
   span-overflow-sized data can desynchronize, and materializing a tiled
   Pointwise producer's full buffer for such an "outside consumer" can
   reintroduce the exact span violation tiling was meant to prevent. A second
   consumer of a producer already joined by a reduction is rejected with a
   distinct "multi-consumer not yet supported" message;
7. creates synthetic `DimHint`s with ids starting at
   `_SPAN_OVERFLOW_HINT_ID = 10000`, shared across every op in a fused group;
8. pins each member's tiling on its node of the optimization graph
   (`TilingPin`: its group, its position in it, the group's levels and its
   `dim_hints`) and returns the groups, in the same format as `for_each_tile`
   loops. `span_overflow_groups` walks the graph's nodes and never assigns
   `op.dim_hints`: the pins are the only thing it writes. The apply
   (`apply_pinned_tilings` in `scratchpad/coarse_tiling.py`) sets them from the
   pins immediately before `validate_coarse_tile_groups` and `tile_groups`
   run. It runs from `generate` in `optimizer/optimizer.py`. When CP-SAT
   chooses the divisions it runs from `tiling_menus` instead, for the groups the
   solve cannot take, and from `replan` for the other groups if the solve fails
   (see
   [Span-overflow tiling in the solve](scratchpad_planning.md#span-overflow-tiling-in-the-solve)).

From the lowering onward, automatic span-overflow groups and `for_each_tile` loops share the same path:

- rewrite `op.data.ranges` and `op.layout.size` per tile;
- build a `LoopNode` for the group;
- schedule it as one `LoopSchedulerNode` (a `CountedLoopSchedulerNode`);
- emit `LoopSpec` in codegen.

## Configuration

Automatic span-overflow hints are opt-in for most ops.  By default:

```python
config.ignore_span_overflow_hints == True
```

because `SPYRE_INDUCTOR_IGNORE_SPAN_OVERFLOW_HINTS` defaults to `1`.  Enable the
pass for every op with:

```bash
SPYRE_INDUCTOR_IGNORE_SPAN_OVERFLOW_HINTS=0
```

Indirect access is the exception: an op taking part in one is considered
whatever the setting, because work division cannot bring a large one under the
span limit on its own.  A gather is then tiled over the table's data dims, and
anything else still returns `None`.  The relayout copy
`enforce_indirect_access_layout` inserts to feed a gather carries
`INDIRECT_RELAYOUT_ATTR`, set where it is inserted, since nothing about its own
shape says what it feeds.

Ops that a `for_each_tile` loop already tiles take precedence.  Automatic hints
are not added to ops that already carry dim hints.

When span-overflow hints are explicitly enabled, copy-back elision preserves
Pointwise `FixedTiledLayout` producers instead of rewriting them to mutation
layouts.  This mirrors the old large-tensor chunking behavior: enabling the
automatic span-overflow feature opts into keeping pointwise producer layouts
visible to the span planner.  With the default disabled setting, normal
copy-back elision behavior is unchanged.

## Failure Policy

The planner returns `None` for unsupported-but-safe-to-ignore cases such as
ineligible op types, missing output address metadata, failed symbol/coordinate
analysis before any overflow candidate is proven, symbolic layouts, indirect
reads, scalar reductions, or no span overflow.

It raises `Unsupported` when it detects overflow but cannot represent a safe
automatic output-range tile plan.  Common reasons:

- too many overflowing host dims for the bounded search;
- selected host dim is not in `op.data.ranges`;
- selected range is size 1 or non-integral;
- no legal exact divisor exists;
- a reduction-only input span overflows but the op cannot be reduction-range
  tiled (`mean`, more than one reduction range -- see Known Limitations for why
  `xor_sum` / `any` / welford are not included here);
- reduction-only candidates still leave non-reduction span overflows;
- stick alignment rejects all candidates;
- `_resize_device_layout` cannot reconstruct the post-tile layout;
- every tried combination still leaves output/input spans above the limit;
- an automatically tiled op reads a producer that was already automatically
  tiled and cannot be fused into that producer's loop (a Pointwise op whose
  split does not conform, or a Reduction that does not share the producer's
  tiled output dim), since independent loop nests would require
  producer-consumer loop fusion to stay synchronized;
- a second consumer reads a producer that a reduction has already joined
  (one auto-tiled producer currently feeds at most one reduction consumer).

These failures are deliberate.  They avoid silently emitting a plan that still
violates the hardware span limit or silently creates unsynchronized tile loops.

## Known Limitations

- Reduction-range tiling covers BMM `k` and single-range `sum`/`prod`/`max`/
  `min` only.  `mean` needs per-tile scale-factor handling; more than one
  reduction range on one op is not searched (coarse tiling tiles at most one
  reduction dim per level).  A reduction-only overflow on `mean` or a
  multi-range op raises `Unsupported` (`_REDUCTION_RANGE_FAMILY` covers both).
  `xor_sum`, `any`, and welford have no Spyre kernel lowering and are outside
  that family entirely -- a reduction-only overflow on one of these is still
  silently skipped, not raised.
- Combined output+reduction plans are emitted as nested levels only (outer
  output, inner reduction) -- never a single mixed level.
- Scalar/full reductions are skipped.
- Indirect/gather/scatter-style Pointwise and Reduction ops are skipped because
  they require the indirect-access SDSC path.
- The combo search is bounded by `_MAX_TILE_DIMS`, `_MAX_SPLITS_PER_DIM`, and
  `_MAX_TILE_COMBOS`; very high-rank overflow cases can raise `Unsupported`.
- Automatic split counts are additionally capped by
  `_MAX_AUTO_TILE_SPLIT_COUNT`.  This is a lowering/codegen safety limit, not a
  mathematical span limit: current automatic coarse tiling can unroll a large
  tile count into many generated SDSC specs, which is expensive and can appear
  to hang compilation.  For example, an automatic split of `769` may emit 769
  per-tile specs.  A user-written `for_each_tile` loop is explicit and may be able
  to use the compact loop lowering more effectively; automatic
  span-overflow should grow producer-consumer/grouped loop lowering before this
  cap is relaxed.
- Reduction auto-tiling rejects splits that shrink the selected output dim's
  per-tile extent to `1`, because the reduction lowering/DDC template path can
  drop unit-size iteration dims before fixed-arity template matching.  This
  restriction is intentionally scoped to Reduction ops; Pointwise full-size
  exact divisors remain legal.
- Symbolic layout metadata is skipped because exact divisibility and post-tile
  Spyre layout validation require concrete sizes.
- A contiguous run of Pointwise ops fuses into one shared loop, either because
  each op's own independent plan already agrees, or because a disagreeing op
  directly reads the run and can legally conform to the run's split
  (`can_conform_pointwise_tile` in `span_overflow_hint_analysis.py`).
  Pointwise ops are never grouped with each other across a closed group, and a
  Reduction op never extends or conforms to a Pointwise run — but any
  Reduction (matmul/BMM, `sum`, `mean`, `max`, ...) may **join** an open run's
  group as its terminal member when it tiles the same shared output dim at the
  same split count (see step 5 above); the group is flushed immediately on
  joining, so a *joining* Reduction is always the last member of its group — a
  Reduction that *roots* a run is its first member instead, and that group can
  end on a Pointwise op. A Reduction
  that joins nothing instead opens its own run, so a consumer reading it can
  fuse into its loop — Pointwise (BMM → PW) or another Reduction (BMM → BMM,
  BMM → `sum`). What's still unsupported:
  - fusion across an already-closed group (a chain where an earlier producer's
    group already flushed before reaching the consumer);
  - a second consumer reading a producer that a Reduction has already joined
    (one auto-tiled producer feeds at most one Reduction consumer);
  - chaining *past* a Reduction consumer: the group flushes as soon as one
    joins, so a run can contain at most one Reduction consumer and nothing
    downstream of it;
  - a Reduction consumer whose own independent plan does not already produce
    matching split counts. There is no `can_conform_reduction_tile`
    counterpart to the Pointwise conform path, and adding one is not
    mechanical: Reduction auto-tiling has rules Pointwise does not, such as
    rejecting splits that shrink the selected output dim's per-tile extent
    to `1`. Tracked in
    [#3625](https://github.com/torch-spyre/torch-spyre/issues/3625) and tagged
    `TODO(span-overflow-reduction-conform)`, so this limitation and the
    `matmul -> matmul` "n/a" row in the coverage matrix below can be found and
    retired together;
  - a producer whose tiled dim lands on a Reduction consumer's reduction
    (`k`) range — tile `t` would be a partial-result slice
    (`_consumer_shares_group_tiled_dim` rejects it);
  - a Pointwise op that reads a tiled producer but cannot legally conform to
    its split, or whose tiled loop var does not index the producer's tiled dim
    (`_consumer_shares_group_tiled_dim`).

  In all of these, the adapter raises `Unsupported` instead of emitting two
  independent loop groups, since independent loop nests over the same
  span-overflow-sized data can desynchronize, and materializing a tiled
  producer's full buffer for such an unfused consumer can reintroduce the
  exact span violation tiling was meant to prevent. A producer and consumer
  that are both inside the same `for_each_tile` loop are unaffected,
  since users can explicitly group them into one shared loop; the
  conflict check only fires when an *automatically*-tiled op reads a
  `for_each_tile`-tiled producer that it was not itself grouped with.

  Two distinct rejection messages tell these cases apart. Reading a producer
  whose group has already been flushed — or one tiled by a `for_each_tile` loop —
  gives `it reads already-tiled producer(s) [...] that are not in an open group
  this op can join`. Reading a producer in the *open* group but failing a join
  condition gives `it reads auto-tiled producer(s) [...] in the open group but
  cannot join them`, followed by the conditions a consumer must satisfy.
- The planner does not yet model expected Work Division splits when choosing
  coarse-tile counts.  Candidate detection uses `core_split_estimate=1`, so
  coarse tiling must make spans safe by itself.  This is conservative and avoids
  depending on a later pass, but it can overestimate the coarse split needed
  when Work Division would already split the same high-pressure coordinate.
  Future cost-model work should validate the combined effect of planned coarse
  tiles plus committed/estimated Work Division splits, so auto coarse tiling only
  covers residual span pressure and avoids excessive `LoopSpec` counts.
- The combo search only considers host dims found by the initial untiled
  candidate scan.  Post-tile validation uses the per-tile output ranges and
  rebuilt physical layout, so it validates the same domain the tiled kernel will
  execute.  Widening the search to absorb new dims discovered only during
  re-validation remains future work if such a case appears.
- Mutation/copy-back intermediate layouts are currently outside planner scope.
  When span-overflow hints are enabled, pointwise copy-back elision preserves
  `FixedTiledLayout` producers so the planner can still see normal pointwise
  producers.  Direct planning through `MutationLayoutSHOULDREMOVE` remains a
  future eligibility question.
- A coordinate containing a `Mod` atom whose argument is not the bare split
  symbol (e.g. `Mod(3 * h, 64)`, as opposed to `Mod(h, 64)`) is skipped rather
  than bounded: `_coordinate_span_elems` returns `None` for it, since the
  critical-point trick used for bare-symbol `Mod` atoms is not exact once a
  coefficient is applied inside the `Mod`.  No concrete op/lowering path has
  been traced that produces this shape for a `FixedTiledLayout` device
  coordinate today; this is a documented fail-safe boundary rather than a
  known-reachable gap.

## Validation

Main unit/codegen coverage lives in:

```text
tests/inductor/test_span_overflow_hint_analysis.py
```

Run:

```bash
python3 -m pytest -q torch-spyre/tests/inductor/test_span_overflow_hint_analysis.py
```

Current coverage includes:

- no-op behavior under span limit;
- Pointwise output span tiling;
- Reduction output span tiling;
- Reduction/BMM input span tiling;
- generic reduction-range tiling for `sum`/`prod`/`max`/`min` (planner emits an
  `is_reduction=True` level), combined output+reduction plans, a clear
  `Unsupported` for `mean` / multi-reduction-range overflows, and the silent
  skip (no raise) for reduction types outside `_REDUCTION_RANGE_FAMILY` such
  as welford / `xor_sum` / `any`
  (`TestSpanOverflowGenericReductionRangeTiling`);
- scalar reduction skip;
- indirect-read guards for Pointwise and Reduction;
- BMM reduction-symbol validation;
- input-layout stick alignment, including a symbol that jointly controls an
  input dimension together with another symbol rather than controlling it
  alone;
- multi-level plan generation;
- coordinates jointly controlled by two output symbols producing one candidate
  per contributing dim, on both the output and reduction/BMM input paths;
- Mod-wrapped coordinate span bounds that preserve coefficients around the
  wraparound point, correctly bound a term with multiple `Mod` atoms on the
  same symbol at different moduli, and fail safe (return `None`) for a `Mod`
  whose argument is not the bare symbol;
- post-tile validation using per-tile output ranges;
- adapter and `coarse_tile` stamping;
- the LM-head pattern where an auto-tiled restickify producer's group is
  **joined** by an auto-tiled BMM consumer tiling the same shared output dim,
  and rejection when the tiled dims don't actually correspond
  (`test_matmul_joins_tiled_weight_producer_group`,
  `test_matmul_join_rejected_when_tiled_dim_not_shared`,
  `test_lm_head_matmul_joins_tiled_restickify_producer`);
- the same join and rejection behavior for a non-matmul reduction (`sum`),
  confirming the join is reduction-type-agnostic, not matmul-only
  (`test_non_matmul_reduction_joins_tiled_producer_group`,
  `test_non_matmul_reduction_join_rejected_when_tiled_dim_not_shared`);
- a reduction-range tile (`is_reduction=True`) never joins even when split
  counts and read correspondence would otherwise qualify
  (`test_reduction_range_tile_never_joins`);
- a second consumer reading a producer already joined by another reduction is
  rejected with a distinct message
  (`test_second_reduction_consumer_of_joined_producer_rejected`);
- codegen `LoopSpec` tests for Pointwise, Reduction, and LM-head restickify
  shapes;
- real end-to-end hardware execution and numeric validation (no kernel-launch
  mocking), all in `TestSpanOverflowNumericValidation`:
  - every producer/consumer join direction (see the matrix below), each
    asserting the tiled result is no worse than the same graph run untiled
    against the same CPU reference;
  - `test_lm_head_matmul_join_numeric`, the real `vocab=49152`/`sencores=32`
    LM-head shape;
  - `test_generic_{sum,max,min}_reduction_range_tile_numeric` -- a forced
    reduction-range tile on `sum`/`amax`/`amin` executed and compared to CPU,
    exercising each identity/combine path;
  - `test_generic_sum_reduction_range_tile_numeric_organic` -- the real
    planner picking a reduction-range tile from a genuine (lowered-limit)
    overflow, with no plan forcing;
  - `test_mean_reduction_range_overflow_raises_at_compile` -- a `mean`
    overflow fails the compile with the clear "not supported" message.

Producer/consumer grouping is covered at three depths -- the grouping decision
(mocked), codegen (compiled with kernel launch mocked, asserting one shared
`LoopSpec`), and execution (run against a CPU reference).  All directions
below pass; the numeric tests assert the tiled run is no worse than the same
graph run untiled against the same CPU reference, so ordinary fp16
accumulation noise is not mistaken for a tiling bug.

| Producer -> Consumer | Grouping | Codegen | Execution |
|---|---|---|---|
| pointwise -> pointwise | pass | pass | pass |
| pointwise -> reduction | pass | pass | pass |
| reduction -> pointwise | pass | pass | pass |
| reduction -> reduction | pass | pass | pass |
| reduction -> matmul | pass | pass | pass |
| pointwise -> matmul | pass | pass | pass |
| matmul -> pointwise | pass | pass | pass |
| matmul -> reduction | pass | pass | pass |
| matmul -> matmul | pass | n/a | n/a |
| matmul -> pointwise -> matmul | pass | not tested | not tested |

`matmul -> matmul` is marked n/a rather than xfail because it is refused by
design -- a Reduction consumer has no conform path, so both plans must
independently agree (`TODO(span-overflow-reduction-conform)`,
[#3625](https://github.com/torch-spyre/torch-spyre/issues/3625) — the same tag
as the `can_conform_reduction_tile` limitation above; retire both together).

Rejection behaviour is covered too: a consumer whose tiled loop var does not
index the producer's tiled dim, a producer whose tiled dim is the consumer's
reduction (`k`) range (the partial-sum case, as in `bmm(bmm(q, k), v)`), a
consumer reading the producer through several deps where only one corresponds,
a two-level plan whose levels correspond only crosswise (paired with a
same-shape test where they correspond level for level, so the per-level check
is shown to accept as well as reject), and a Reduction consumer still
terminating its group.

## Key Files

| File | Role |
|---|---|
| `torch_spyre/_inductor/wsr/span_overflow_hint_analysis.py` | Candidate collection, combo search, post-tile validation, tile-plan dataclasses |
| `torch_spyre/_inductor/wsr/coarse_tile_span_overflow.py` | `span_overflow_groups`: adapter from tile plans to synthetic `DimHint`s |
| `torch_spyre/_inductor/wsr/loop_tiling_lowering.py` | The loop-tiling lowering (`tile_groups`, `lower_loop_tiling`) |
| `torch_spyre/_inductor/passes.py` | Wires `splice_while_loops` (`for_each_tile`) into the pipeline |
| `torch_spyre/_inductor/optimizer/optimizer.py` | Runs automatic span-overflow tiling in the optimizer pass (`generate`, `tiling_menus`) |
| `torch_spyre/_inductor/propagate_layouts.py` | Preserves pointwise producer layouts from copy-back elision when automatic span-overflow is explicitly enabled |
| `torch_spyre/_inductor/ir.py` | Spyre layout resize/reconstruction helpers |
| `torch_spyre/_inductor/work_division.py` | Span limit constants and downstream per-core span diagnostics |
| `tests/inductor/test_span_overflow_hint_analysis.py` | Main unit/codegen coverage |
