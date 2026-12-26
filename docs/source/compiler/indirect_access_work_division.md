# Multi-Core Work Division for Indirect Access

## Summary

Indirect access reads or writes rows of a table at positions chosen at runtime
by an index tensor:

* **gather** (`out = x[i]`) reads rows from a value table `x`;
* **scatter** (`out[i] = src`) writes rows into a destination table `out`.

This page describes running both across multiple Spyre cores **correctly** under
work division.

The single load-bearing rule, in both directions, is: **the work-division
planner must never split along one of the shared indirect table's data
dimensions.** That table — the value table for a gather, the destination table
for a scatter — is shared at a single base across cores: every core must be able
to address any row. Slicing one of its data dimensions (e.g. the hidden dim of
an embedding, the head dim of a KV cache) per core silently returns wrong
results.

The fix makes such ops correct. It does **not** parallelise the data dimensions
themselves; that is future work (see
[Limitations](#limitations-and-future-work)).

An index entry dim is split in **entries**, not whole index sticks, so a core
may own less than one stick of the index and a partial last stick still runs on
several cores ([section 3](#3-split-the-index-entry-dim-in-entries)). Inside a
counted loop the split stays in sticks, and a short gather index is laid out one
entry per stick first to use more cores
([section 4](#4-spread-a-short-gather-index-one-entry-per-stick-in-a-counted-loop)).

Scatter carries **one extra condition** gather does not: because the
data-dependent index sits on the *output*, parallelising the index-entry
dimension is only safe when no two cores target the same destination row. We
enable it for **overwrite** scatters and leave **accumulating** scatters serial.

## Background: how indirect access is compiled

### Gather — indirect on a load

A gather is lowered to a **Pointwise `identity` op** with three tensor
arguments:

| Arg | Role | Device coordinates |
|---|---|---|
| index | the positions to read, tagged `KERNEL_IDX` | regular, statically known |
| value | the table being read from (shared) | carries an `IndirectAccess(name)` node at the gathered dimension |
| output | the gathered result | regular, statically known |

The indirection lives in a **load**: `inner_fn` reads the value table at a
runtime-computed index.

### Scatter — indirect on a store

A scatter (`out[i] = src`) is lowered to a **`Scatter` IR node** whose
`inner_fn` reads the source **directly**; the data-dependent destination lives
in `Scatter.output_indexer`:

```python
def inner_fn(index):
    i0, i1, i2 = index
    tmp0 = ops.load(arg2_1, i2 + 512*i1 + 32768*i0)   # reads src directly
    return tmp0
# the indirection is in Scatter.output_indexer, keyed on the `indices` closure
```

Its three tensor arguments mirror the gather, with the roles of value and output
swapped:

| Arg | Role | Device coordinates |
|---|---|---|
| index | the positions to write, tagged `KERNEL_IDX` | regular, statically known |
| src (input) | the values being written | regular — per-core base advances with the split |
| output | the destination table (shared) | carries an `IndirectAccess(name)` node at the scattered dimension |

### The shared model

In both cases the `IndirectAccess(name)` node (see `op_spec.IndirectAccess`)
marks the shared table's **indirect axis** — the dimension whose row is selected
at runtime by the index. That axis has **no iteration-space symbol**; its address
is resolved on the device via `SEGMENT_OFFSETS`, with `maxDimSizes == 1` for that
dimension.

Work division splits the op's iteration space across cores. For a gather over
`x : [M, K, N]` with `i : [Q]`, the iteration space is `{d0 = Q, d1 = K,
d2 = N}` and the output is `[Q, K, N]`. The value's gather axis `M` is **not** an
iteration variable — the iteration dims are the index-entry dim (`Q`) and the
value's data dims (`K`, `N`). A scatter over `out : [M, K, N]` with `i : [Q]` has
the same iteration space `{d0 = Q, d1 = K, d2 = N}`; the destination's scatter
axis `M` is the indirect axis.

### The gather already parallelises along the index — by construction

`get_mem_deps_from_rw`
([pass_utils.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/pass_utils.py))
filters indirect reads out of work division's inputs, so the planner only ever
sees the **index read** and the **output write** — both regular tensors. It
naturally distributes cores over their dimensions, which include the index-entry
dim. So index-driven parallelism works for a gather without special handling.

For a scatter : its index-entry dim is **absent** from the
destination's direct coordinates (the row is data-dependent), so it needs an
explicit nudge to become a split axis — see
[fix #2](#2-parallelise-over-the-index-entry-dim) below.

## The gap

The planner ranks dimensions by size and splits the largest. When a shared
table's data dim (`K` or `N`) is the largest — the common case for **wide rows**
(embedding `hidden`, expert weight matrices, attention `head_dim`) — it splits
that dimension. That is wrong, because the table is **shared**: every core must
address any row, so it cannot be sliced per core.

## The scatter-only correctness condition: index uniqueness

Splitting the index-entry dim `Q` hands each core a disjoint set of source rows /
index entries. For a gather the dimension being split is the *output*, so the
slices are trivially disjoint. For a scatter the destination rows are `idx[j]` —
*data-dependent*. Disjoint `Q`-ranges map to disjoint destination rows **if
`idx` is injective**. If two entries on different cores collide
(`idx[j1] == idx[j2]`), they race. Gather has no analogue — reads never conflict.

We therefore enable the index-entry split for **overwrite** scatters
(`Scatter.scatter_mode is None`, e.g. `index_put`): PyTorch already leaves
duplicate-index overwrites non-deterministic, so a per-core split stays within
that contract. **Accumulating** scatters (`atomic_add`, e.g. `scatter_add_`)
would need atomic writes to remain correct under duplicate indices, so they are
left for a single core.

## The proposed fix

Four changes, in order of importance.

### Where the rules live: the work-division constraint framework

The split rules are expressed as a single op constraint in the centralized
work-division constraint framework
([work_division_constraints.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/work_division_constraints.py)).
`indirect_access_split_domains(ctx)` maps every symbol returned by
`indirect_forbidden_split_syms(op)` to `allowed_splits={symbol: {1}}`. It also
limits each index entry dim that divides by entries to the splits whose per-core
entry count the backend accepts
([section 3](#3-split-the-index-entry-dim-in-entries)).

`allowed_splits` is the common hard-legality mechanism: it is intersected with
other constraints and consumed by the span floors, default and cost-model
planning, user hints, candidate enumeration, and split validation. A span floor
outside the domain raises `Unsupported`; the planner never splits a shared
table dimension to satisfy span.

### 1. Forbid splitting the shared table's data dims — the correctness fix

Both directions are unified behind `_shared_indirect_coords`
([pass_utils.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/pass_utils.py)),
which returns the `IndirectAccess`-aware device coordinates of every shared
indirect tensor of an op:

* gather — each indirect value *read*;
* scatter — the indirect destination *write*, applying the markers of
  `indirect_info_from_op(op).store`
  so the row axis becomes an `IndirectAccess` and only its data dims remain as
  coordinate symbols.

`shared_indirect_data_syms` then takes the non-`IndirectAccess` coordinate
symbols of those coordinates — the same extraction for both directions.
`indirect_forbidden_split_syms` combines them with the loop-only partial-last-stick
rule ([section 3](#3-split-the-index-entry-dim-in-entries)), and
`indirect_access_split_domains` restricts each to `{1}`. Every planner then
considers only the remaining legal dimensions — **divide by the index, not the
table.**

When the index dim cannot absorb all the cores, the op falls back to fewer cores
rather than splitting a data dim. **Correct-but-serial is the intended
trade-off; silent corruption is not.**

### 2. Parallelise over the index-entry dim

A gather's index-entry dim is already an output coordinate, so it is a split axis
by default. A scatter's index-entry dim is **absent** from the destination's
direct coordinates (the row is data-dependent), so `prioritize_dimensions`
classifies it as a *reduction* dim, which a non-reduction op never splits.
`indirect_store_entry_syms` returns those entry dims for overwrite scatters.
`prioritize_indirect_scatter_dimensions` promotes them to output priority. This
is heuristic policy, not constraint state.

A scatter entry dim has coefficient 0 in the indirect write index, so
`splits_by_index_coeff` encodes it via the first direct read. Split recovery,
split validation, and codegen use the same transport-index selection for that
reference.

This is gated on the [uniqueness condition](#the-scatter-only-correctness-condition-index-uniqueness):
`indirect_store_entry_syms` returns dims only for overwrite scatters.

### 3. Split the index entry dim in entries

An entry count that is not a multiple of the index stick (32 int32 entries per
128-byte stick), e.g. `Q = 40`, is a hazard if split in whole sticks: the last
core iterates the padding lanes of the last stick and uses whatever they hold as
table rows, and an invalid row faults the card.

Work division therefore counts the dim in **entries**, so no core reaches a
padding lane and a core may own less than one stick.
`indirect_index_entry_syms`
([pass_utils.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/pass_utils.py))
returns these dims. `adjust_it_space_for_sticks` keeps their element count, and
`simplify_op_spec` passes the same set to `align_tensors` (`entry_vars`) so
alignment does not round the split back up to a stick.

**Backend rule.** A per-core entry count must divide the index stick size or be
a multiple of it, unless the whole index fits in one stick.
`indirect_access_split_domains` enforces it through `allowed_splits`: a factor
`f` of `Q` is legal when `f == 1`, `Q <= 32`, `32 % (Q / f) == 0` or
`(Q / f) % 32 == 0`. `Q = 40` splits 1, 5, 10, 20 or 40 ways; a `Q` with no
legal divisor within `SENCORES` (`Q = 1000`) stays on one core.

**Still in whole sticks**, where a partial last stick keeps the dim on one core
(`indirect_forbidden_split_syms`):

* an op in a counted loop, whose per-trip index advance must stay stick-aligned
  (`SpyreKernel._check_indirect_index_step`);
* a variable that is also the stick of a non-index operand, which cannot split
  inside a stick.

An unsplit partial-stick entry dim has no per-core output base to stick-align,
so the gather output keeps its logical entry extent. Padding it to the next
index stick multiple only leaked out of the compiled graph: the returned tensor
reported the padded `device_size` and failed consumers' layout guards, and
relabeling cannot hide it because device strides are contiguous over
`device_size`.

### 4. Spread a short gather index one entry per stick, in a counted loop

This change is for speed, not correctness, and applies only to a gather in a
counted loop. Outside a loop the packed index already splits per entry
([section 3](#3-split-the-index-entry-dim-in-entries)), so
`index_core_spread` asks for no move. Inside a loop the per-trip index
advance must stay stick-aligned, so the padded copy is the only way to spread
the entries.

**The problem.** An int32 index holds 32 entries per 128-byte stick. In a
counted loop work division gives each core whole sticks, so the entry dim splits
only between sticks. A gather through a 1-D index of `Q` entries therefore runs
on at most `ceil(Q / 32)` cores, and on one if the last stick is partial
(section 3):

| Index | Sticks | Cores, of 32 |
|---|---|---|
| `Q = 32`, e.g. the query tiles of a block-slot attention call | 1 | 1 |
| `Q = 40` | 2, the last one partial | 1 |
| `Q = 256` | 8 | 8 |

A gather on one core also writes an undivided output. That output cannot reside
in LX, so a counted loop that reads it fetches it from HBM on every trip.

**The fix.** Restickify planning (`compute_restickify_needed`) asks
`index_core_spread`
([pass_utils.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/pass_utils.py))
for each index edge, and moves such an index to a layout with one entry per stick, `[Q, 32]` with
strides `[1, 0]`:

```text
before  [Q]      stick 0: i0 i1 ... i31    stick 1: i32 ... i63   ...
after   [Q, 32]  stick 0: i0 pad ... pad   stick 1: i1 pad ... pad   ...   stick Q-1: i(Q-1) pad ... pad
```

The entry dim now selects a stick instead of a lane inside a shared stick, so it
can split at any entry. The planner takes the largest divisor of `Q` within
`SENCORES`: `Q = 32` and `Q = 256` run on 32 cores, `Q = 40` on 20. Each core
reads lane 0 of its own sticks, so no core reads a padding lane, and no partial
stick is left to guard.

**When it applies.** The gather is in a counted loop. The index is 1-D int32
with a static entry count and it fills fewer sticks than there are cores. The spread must also add cores: the
largest divisor of `Q` within `SENCORES` must exceed the packed split, which is
the stick count, or 1 when the last stick is partial. So a prime `Q = 37` keeps
its layout and its one core, and so does `Q = 128` at 6 cores, which splits 4
ways either way. A gather that reads several indices keeps them packed: one left packed would
still cap the entry dim, and the other's layout is not known while one is
planned.

When the loop body computes the index itself, say a per-token MoE step packing routing ids into a
stick: the copy joins the gather's loop as a tiled member
(`insert_restickify_on_node_inputs`'s `place_copy_in_consumer_loops`) instead
of sitting in front of it, since the index changes every trip
(`_index_made_each_trip`). Excluded: a longer index, any scatter index, a
loop-invariant index, and a per-trip slice of a larger index table (left to the
companion issue, [#7036](https://github.com/torch-spyre/torch-spyre/issues/7036)) --
for either, the copy would run once per trip on a value that does not actually
change that way, and joining it as a tiled member miscounts it.

**Cost.** The move (a restickify that planning inserts) is two kernels:
`insert_restickify_padding` first pads the index to 32 sticks per index stick,
and the restickify then writes one stick per entry. Each writes about `Q`
sticks of 128 bytes, and at least 32: 4 KiB each for up to 32 entries, 32 KiB
each for 256.

## Detection: load side vs. store side

Both directions discover their indirect symbols before scheduling via
`indirect_info_from_op`
([pass_utils.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/pass_utils.py)),
which returns an `IndirectInfo` with one `IndirectSide` per direction:

* `.load`, built by `_indirect_load_side` — re-executes `inner_fn` with
  `_IndirectIndexFinder` to learn which buffer's **load** produced each indirect
  index (gather);
* `.store`, built by `_indirect_store_side` — re-executes the
  `Scatter.output_indexer` closure to recover the scatter index buffers and maps
  each indirect symbol in the **write** dep to its index access (scatter).

Each side's `symbols` maps an indirect symbol to an `IndirectSymbol`, whose
`access` is the index-buffer load that chooses it, or None for a computed
scatter index (`rows[r] + offsets[c]`) or one that could not be paired with its
`indirect_indexing()` call. The side's `names` are the index buffers, including
every buffer a computed index reads. Ask `names` (or `IndirectInfo.names` for both
sides) which buffers are index buffers.

Each side also carries the valid range of every indirect symbol, taken from the size
argument of the `indirect_indexing()` call that produced it (in `inner_fn` for a
gather, in `output_indexer` for a scatter). The ranges are resolved only when a
pass reads `sizes`, so a pass that needs only the index buffer names or the
markers never hits a refusal to size them.

Both sides' `markers` map an indirect symbol to `IndirectAccess(name)`, which
`device_coordinates` substitutes into the shared table's coordinates. A symbol
with no exact access is marked with a placeholder name, `scatter_idx_<i>`, which
names no buffer.

Use `side.present` to ask whether a side has indirect access and `side.symbols`
to ask whether any symbols were recovered. An `IndirectSide` object is always
truthy, even when empty. `layout_side` selects the store for a scatter and the
load otherwise, preserving the layout passes' choice of side; it does not
combine the two sides.

An `IndirectInfo` analyses one unchanged op under the current `V.graph`. Its
sides and their sizes are cached on first access: create and read it inside
that graph context, keep it local to the query, and build a new one after the op
or its inputs are rewritten. It is not a snapshot that can be retained across
passes. Pair its sizes with the op's own dependencies (`op_read_writes(op)`),
because scheduler dependencies may rename the symbols.

### Scatter sizing and layout behavior

Scatter sizes now come from each `indirect_indexing()` call, replacing the old
stride-based inference. Repeated loads of an index buffer retain their separate
accesses and extents; a computed index retains its extent and all buffer names
without claiming to be a single load. This improves analysis without changing
the scatter's runtime indexing semantics.

Requesting sizes raises `Unsupported` if scatter symbols cannot be paired with
their calls, or if a symbolic extent has no declared maximum. Returning `None`
would silently omit the row from coordinate analysis and could allow an invalid
work division. Names and markers remain available without resolving sizes.

Restickify planning explicitly removes scatter rows from the write coordinates.
This preserves its previous behavior, when missing scatter sizes caused those
rows to be skipped, and leaves stick-row placement to the later destination
re-tile. Mutation-layout propagation uses the op's own dependencies so their
symbols match the recovered sizes; this avoids a missing-symbol error from
mixing scheduler dependencies with pre-scheduler sizes.

## Worked examples

### Gather

`out = x[i]` with `x : [128, 64, 512]`, `i : [256]`, `SENCORES=32`. Iteration
space `{d0 = Q = 256, d1 = K = 64, d2 = N = 512}`; the value's gather axis
`M = 128` is addressed by `IndirectAccess`. The index stickifies to `256 / 32 =
8` sticks on `d0`.

| | Without the fix | With the fix |
|---|---|---|
| Largest dim | `K = 64` | legal domain `{1}` |
| Split | `K`, 32 cores | `d0` (index), 32 cores |
| Value tensor | per-core column base diverges | shared at base 0 |
| Result | wrong (every core reads column 0) | correct |

`d0` splits by entries: 8 per core divides 32, so all 32 cores are used. In a
counted loop it would stay in whole sticks (8 cores at most), so section 4
spreads the index first and `d0` again splits over 32 cores.

### Scatter

`out[i] = src` with `out, src : [5, 64, 512]`, `i : [5]` (a permutation),
`SENCORES=32`. Iteration space `{d0 = Q = 5, d1 = K = 64, d2 = N = 512}`; the
destination's scatter axis `M = 5` is addressed by `IndirectAccess`. The whole
index fits in one stick, so any divisor of 5 is an accepted per-core count.

| | Without the fix | With the fix |
|---|---|---|
| Largest dim | `K = 64` | legal domain `{1}` |
| Split | `K`, 32 cores | `d0` (index), 5 cores, one entry each |
| Destination | per-core column base pinned, all cores write columns `[0,2)` | shared at base 0, row from `IndirectAccess` |
| Result | wrong / backend abort | correct (parallel up to the 5 entries) |

In both cases the index sets the parallelism:

* **A 1-D index outside a counted loop** splits in entries, over the largest
  divisor of `Q` within `SENCORES` that meets the backend rule: `Q = 256` → 32
  cores, `Q = 40` → 20 (5 at `SENCORES = 8`, 1 at 4), a scatter's `Q = 5` → 5.
  With no such divisor it stays on one core: `Q = 1000`, `Q = 37`.
* **A gather index in a counted loop** splits in whole sticks. A short one is
  spread first, then splits over the largest divisor of `Q` within `SENCORES`;
  a partial last stick otherwise keeps it on one core.
* **A spatial non-stick index dim** splits directly.

## Limitations and future work

* **Parallelism is capped by the index size.** The current implementation
  parallelises only over the index dimension, over at most `min(Q, SENCORES)`
  cores. In a counted loop a gather without a spread index gets at most
  `ceil(Q / 32)`. Workloads
  with a small, fixed index but wide rows — MoE expert gathers (top-k routing),
  paged-attention KV reads (short block tables), wide embedding lookups at small
  batch — get few cores (often 1–2). They are **correct**, but not maximally
  parallel.

* **Accumulating scatters run serially.** `scatter_add_` / `index_put(...,
  accumulate=True)` are left on a single core because a multi-core split would
  need atomic accumulate to stay correct under duplicate indices. Enabling them
  requires backend atomic-add support.

* **The per-core entry count must suit the backend.** A `Q` with no divisor
  within `SENCORES` that meets the rule (`Q = 1000`, a prime `Q > 32`) runs on
  one core ([section 3](#3-split-the-index-entry-dim-in-entries)). An uneven
  split would need a shorter last slice, which per-core iteration cannot
  express.

* **A counted loop, or an index stick shared with another operand, keeps whole
  sticks.** A partial-last-stick index there runs on one core unless a gather's
  index is short enough to spread (section 4).

* **The spread is capped at fewer index sticks than cores.** The copy grows the
  index 32-fold, to one stick per entry. Under the cap each of its two kernels
  writes at most 992 sticks (124 KiB) at 32 cores. That is small next to the
  gather, and far too small to overflow a span, which is when span-overflow
  planning acts on a tagged relayout copy. So, in a counted loop, a
  partial-stick gather index of `SENCORES` sticks or more, such as `Q = 1000`,
  still runs on one core. Lifting the cap is future work.

* **A scatter whose index symbols cannot be paired is rejected.**
  `_indirect_store_side` pairs each indirect symbol of the write with its
  own `indirect_indexing()` call in `output_indexer`, which also works when the
  index is built from several index tensors, or from one tensor loaded twice.
  The size comes from the call, so a computed index (not a single load) is
  still sized; its sub is a placeholder, as it names no single access. When
  the symbol count does not match the call count, a caller that asks for sizes
  gets `Unsupported` rather than a destination whose rows it cannot size; a
  caller that asks only for the markers gets placeholder subs.

## Implementation

| File | Change |
|---|---|
| `_inductor/pass_utils.py` | indirect load/store discovery; partial-stick helpers; shared-table and partial-stick detection (`indirect_forbidden_split_syms`); overwrite-scatter entry detection (`indirect_store_entry_syms`); entry-counted index dims (`indirect_index_entry_syms`, `indirect_index_entry_stick_sizes`); `first_non_indirect_read_index` |
| `_inductor/work_division_constraints.py` | `indirect_access_split_domains` maps hard indirect restrictions to `allowed_splits={symbol: {1}}` and limits an entry dim to per-core counts the backend accepts |
| `_inductor/work_division.py` | consumes generic legal split domains; `prioritize_indirect_scatter_dimensions` promotes overwrite-scatter entry dims; split encoding and recovery use direct-read reference; `adjust_it_space_for_sticks` keeps `entry_vars` in entries |
| `_inductor/views.py` | `align_tensors` takes `substick_vars` and does not round an entry dim up to a stick |
| `_inductor/spyre_kernel.py` | non-indirect read index in `create_op_spec`; passes `indirect_index_entry_syms` to `simplify_op_spec` |
| `_inductor/pass_utils.py` | `index_core_spread`, in a counted loop only, moves a short 1-D int32 gather index to one entry per stick during restickify planning |

## See also

* [Work Division Planning](work_division_planning.md) — the two-pass planner
  this builds on.
