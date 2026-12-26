# Scratchpad (LX) optimization

Where LX scratchpad planning sits in the torch-spyre compiler, how it
decides, and what limits it.

:::{admonition} Defaults
:class: note

Scratchpad planning runs by default. It is gated by `lx_planning`,
which defaults to `1`. The OR-Tools CP-SAT solver
(`config.layout_solver = "cpsat"`) is the default; simulated annealing and
the greedy first-fit and best-fit routines are opt-ins, the greedy routines
with `CO_OPTIMIZING_LX_PLANNING=0`. `layout_solver` can also be set from the
`LAYOUT_SOLVER` environment variable.

Co-optimization with work distribution is on by default.
Under `config.co_optimizing_lx_planning` (`CO_OPTIMIZING_LX_PLANNING=0` to opt
out) work division leaves each op's split to the LX solve, which picks it
from the op's menu of legal work divisions within the core budget
(`enumerate_work_division_candidates`), jointly with residency and LX
addresses, to minimize the predicted runtime. Every candidate meets the
op's hard work-division constraints and span floors; an op with no legal
candidate raises `Unsupported`.
:::

**Quick navigation:**

- [Hardware context](#hardware-context)
- [Why scratchpad planning matters](#why-scratchpad-planning-matters)
- [Assumptions](#assumptions)
- [Pipeline position](#pipeline-position)
- [Optimizations on softmax](#optimizations-on-softmax)
- [Implementation](#implementation)
- [Solvers](#solvers)
- [Co-optimization with work-distribution](#co-optimization-with-work-distribution)
- [LX context switching](#lx-context-switching)
- [Current limitations](#current-limitations)
- [Target patterns](#target-patterns)
- [Future work](#future-work)

## Hardware context

Each Spyre core has a 2 MB on-core scratchpad (LX) alongside shared HBM.
LX reads are much cheaper than HBM and have no cross-core contention, so
the planner aims to keep reused tensors on-core and let HBM traffic happen
only at the graph boundary.

:::{figure} ../_static/images/lx/memory-hierarchy.svg
:alt: Spyre memory hierarchy. Large slow HBM shared by 32 cores, each with a 2 MB LX scratchpad.
:width: 480px
:align: center

HBM is plentiful but slow and shared. LX is small but fast and core-local.
The compiler picks which buffers live where.
:::

| Parameter | Value | Config |
|---|---|---|
| Total LX per core | 2 MB | fixed |
| Program/debug reservation | 64 KB | fixed |
| Backend-reserved fraction | 20% | `DXP_LX_FRAC_AVAIL` |
| Usable LX per core | ~1.55 MB | `round_up_128(int(((2<<20) - (64<<10)) * (1 - frac_avail)))` |
| Alignment | 128-byte (stick) | implicit |
| Cores | 1 to 32 | `SENCORES` |
| Per-core HBM span limit | (256 MB) | hardware, separate from LX |
| Inter-core data ring | yes | not yet used by compiler |
| Inter-core reduce-sum ring | yes | not yet used by compiler |

## Why scratchpad planning matters

Spyre is often memory-bound: compute cores stall waiting on HBM. Every byte
the compiler can keep on LX between producer and consumer is a byte the
runtime never has to fetch.

Take a single-core softmax over a `(512, 1024)` fp16 tensor, 1 MB of input.
The lowered op sequence is `max → sub → exp → sum → div`. Total HBM traffic
depends on which intermediates land on LX:

| Stage | What changes | HBM read+write | Speedup vs baseline |
|---|---|---|---|
| 1. baseline (HBM only) | every intermediate goes through HBM | 8MN + 4N | 1.0x |
| 2. pin reduction outputs to LX | `max` and `sum` outputs stay on-core | 8MN | ~1.0x (reductions are tiny) |
| 3. + in-place ops on LX | `exp`, `sub` reuse their input's address | 3MN | ~2.7x |
| 4. + clone the input to LX | one pass over HBM, everything else stays | 2MN | ~4.0x |

The ideal memory time after stage 4 is roughly 25% of baseline. End-to-end
measurements on this softmax kernel show the median runtime drop from
32.5 µs to 23.7 µs, a 27% reduction. The gap between the ideal and the
measured result is fixed per-bundle overhead.

The four stages map onto code under `torch_spyre/_inductor/scratchpad/`:
LX-eligible op outputs (stage 2), in-place reuse (stage 3), and
input-boundary cloning (stage 4), which the graph builder
(`optimizer/builder.py`) plans and `apply_plan` inserts, gated by
`clone_at_graph_boundaries()`.

## Assumptions

### LX state survives kernel boundaries

The planner assumes LX state persists across SuperDSC bundle boundaries. It
operates on the flat operations list before fusion and has no awareness of
where bundle boundaries will fall, so allocation decisions can span
multiple bundles.

There is a correctness gap under VF multi-tenancy: the runtime may wipe LX
on context switch at any bundle boundary. Once SpyreCode with symbolic
addresses is available, fusion will not be limited by the number of
tensors used by the bundle, and bundle boundaries should only land at
FallbackKernels, which are visible to the planner.

### Working sets are already right-sized

Tile size selection (BLOCK_M, BLOCK_N, BLOCK_K, etc.) to fit operands
within ~1.6 MB is a pre-Inductor concern, the same class of problem GPU
autotuners solve. Spad opt begins after tiling. Given operations whose
working sets are feasible, the planner decides which buffers to pin to
LX, at what addresses, and for how long. Tiling determines whether data
*can* fit; spad opt determines whether it *does* fit.

### No eviction from LX

Buffers placed on LX stay until end-of-life. There is no mechanism to
move a buffer to HBM and reload it later. This is deliberate. Eviction
only wins when a buffer is read many times on LX, goes dormant, then is
read many times again, which is rare in practice. Pre-Inductor tiling
already keeps per-op working sets small. The remaining problem (which
buffers to keep on LX when accumulated live buffers exceed capacity) is
better solved by smarter placement and spill decisions at allocation
time than by runtime eviction with its graph mutation complexity and
extra HBM round-trips.

## Pipeline position

Scratchpad planning runs near the end of `CustomPreSchedulingPasses`, after
work division. The pipeline from layout propagation on
(`PreSchedulingPasses` in `passes.py`; the passes before it are listed in
[Inductor Front-End](inductor_frontend.md)):

```
propagate_spyre_tensor_layouts        # assign FixedTiledLayout
validate_ops
optimize_restickify_locations
reorder_nonstick_dims                 # reorder matmul non-stick dims for work division
finalize_layouts
insert_restickify
insert_ea_shuffle
enforce_indirect_access_layout
reorder_nonstick_dims_mutation        # execute deferred reorders after insert_restickify
insert_post_mutation_restickify
insert_restickify_padding
insert_staggered_ea_padding
dedup_and_promote_constants
optimize                              # the optimizer: the steps below
```

`optimize` (`optimizer/optimizer.py`) takes the IR and leaves the IR. The pass
list is the same for every configuration. `optimize` plans the lowering for a
card (`Hardware`) with a solver type (`SolverType`). One function,
`optimize_for`, calls the steps in order. The solver type decides which steps
run, and which decisions the first one pins:

```
generate
  span_overflow_groups                # pin span-overflow tilings and apply them,
    + apply_pinned_tilings            #   unless the solve picks them
  plan_sharded_hbm                    # pin the shard plan's splits
  pin_work_divisions or divide_later  # work division: pin each split, or leave it (*)
  report_output_layouts
tiling_menus                          # ← LX PLANNING, gated by config.lx_planning
build_options                         #   (tiling_menus only when the solve picks the
decide                                #   span-overflow tilings)
apply_plan
```

With `lx_planning` off there is no solver type: `generate` pins every decision,
and one step, `elide_proven_read_copies`, follows it. [Entry point](#entry-point)
describes each step.

(*) Work division pins each op's division on its node of the
optimization graph (`pin_work_divisions`, through `optimizer/pins.py`), or
marks the ops for the LX solve to divide (`divide_later`) when the solve
chooses the splits itself (see below).

The optimization graph (`SpyreOptimizationGraph`, `optimizer/graph.py`) of a
lowering has a node per op. It keeps no copy of the program: `nodes` (the ops in
program order) and `reads` (what an op reads) look at the lowering each time, so
a step edits the lowering alone and there is nothing to bring up to date. Data
edges between the nodes are made when a solve's nodes are built
(`start_solve`).

Decisions are recorded on the graph as pins (`Pins`, `optimizer/graph.py`; the
helpers are in `optimizer/pins.py`), layout decisions and restickify steps
tagged with the pass that decided them (`PinSource`). A run of the pipeline has
one graph: `CustomPreSchedulingPasses` (`passes.py`) makes it and hands it,
after the lowering, to each layout pass and to `optimize` (`graph_passes`).
Each step of the optimizer takes it as an argument. It is not kept on the
`GraphLowering`.

On that graph, before the optimizer runs, layout propagation pins a slice write
it moves onto its target's alternate layout, the restickify beam search and
`reorder_nonstick_dims` pin each op's device layout, `insert_restickify` and
`enforce_indirect_access_layout` pin a `Restickify` step for each read that
needs one, on the node of the op that reads. In the optimizer, the span-overflow
planner pins tilings, `plan_sharded_hbm` pins the shard plan's splits and work
division pins core divisions (`pin_division`), and LX planning reads them. A
node keeps its pins as long as its op is in the program.

Every candidate split the planner considers must keep each op's per-core
span under 256 MB. Those minimum splits, the
[span floors](work_division_planning.md#span-floors), do not constrain the
order: the planner computes them when it builds each op's split menu, in
the candidate's own frame, so a coarse tiling that shrinks a span relaxes
them.

Two ordering constraints fix this slot:

- **Each op needs a committed split wherever the planner reads one.**
  Placement-only planning sizes per-core buffers from the symbol-keyed
  `iteration_space_ownership` that work division commits, and checks
  whether adjacent ops have compatible core splits. Incompatible splits
  trigger `core_div_mismatch` and disqualify shared buffers from LX (see
  [Current limitations](#current-limitations)). So without
  co-optimization, work division divides every op first.

  The co-optimizing solve (CP-SAT with ortools, or simulated annealing)
  chooses the split of every op it can enumerate, and would overwrite a
  split committed up front. When the solver type divides the work
  (`SolverType.divides_work`), `generate` only marks the ops work division
  would have divided (`divide_later`). The optimizer commits work division's
  split for one of those ops only where it is still needed:

  - when it pins the op to a fixed division (a hint, indirect access, a
    host buffer, a layout group, an op it cannot enumerate);
  - after the solve, for an op the solve committed no split to, the
    simulated annealing solve that replaces a CP-SAT solve with no plan
    (below) included.

  Every op still ends with a committed split, and a pinned op keeps the one
  work division would have given it.
- **Stickification must run first.** All buffers need `FixedTiledLayout`
  for device-memory size computation.

### Span-overflow tiling in the solve

When CP-SAT chooses the work divisions and `config.ignore_span_overflow_hints`
is off, `generate` pins no span-overflow tiling. The `tiling_menus` step runs the
planner instead, before `build_options` builds the nodes. One switch,
`SolverType.plans_span_overflow`, says which of the two runs it.
One function in `scratchpad/coarse_tiling.py`, `span_overflow_tilings`,
does the work. It runs the planner, which decides which ops tile and groups them into
loop nests. Each op of a group then gets a menu of the tilings the solve can
take (`_span_overflow_menu`), in three steps:

1. Check the op. The solve takes no tiling of an op it pins to a fixed core
   split, of an op in a `for_each_tile` region, or of a restickify it may still
   pin untiled (`_read_copy_elision_record`).
2. Generate the candidates (`_span_overflow_candidates`): the planner's tiling
   first, then the tilings auto tiling offers the op, with auto tiling's span
   filter (`_spec_within_read_distance`). Those are output tilings, and K
   tilings where the planner itself may tile the op's reduction range
   (`_reduction_range_tiling_active`). Untiled is never a candidate. The
   planner's tiling stands alone when the filter cannot rank tilings: the op's
   spans cannot be evaluated, or the untiled op is not shown to overflow.
3. Drop each candidate the solve cannot take: an axis that lowers to no loop,
   an output tiling the solver's tiling space does not admit, and one that
   leaves no legal core split per tile. The planner's own tiling need not be in
   the space, so a 2-D op's stick-dim tiling is on its menu.

The per-tile split check is what keeps every choice legal: work division checks
each split in the tile's frame against the full buffers, including the output
the copy op writes back.

A group whose every op has a non-empty menu is left to the solve. `tiling_menus`
hands the menus, a dict from op name to tilings, to `build_options`, which passes
them to `Builder.build(menus=...)`.
`_enumerate_core_divisions` (`optimizer/divisions.py`) offers an op its menu in place of auto tiling's
options. Each op's candidates are the divisions of each menu tiling's per-tile
frame, so the solve picks a tiling with the split, and `apply_chosen_tilings`
applies it after the solve.

The cost objective prices a one-tiling menu with its concrete tile counts, and
a menu of several with the symbolic counts `auto_coarse_tiling` uses. The
solver adds the cut copies' traffic, which the expression cannot see. The
model is flat in the tile count where every input follows the tiled dim, so
tilings that differ only in their count tie. The card's cost adds a tie-break term
to the objective, `CostParams.extra_tile_tiebreak_ns` for every trip past the
first (`optimizer/cost.py` `extra_tile_tiebreak`), so the tie goes to the
fewest tiles. A second, smaller term (`planner_tiling_tiebreak`) sends the ties
left after that to the tiling first on the menu: the planner's, unless the solve
refused it. Like the idle-core term (see
[co_optimizer.md](co_optimizer.md)), both are too small to outweigh a difference
the model prices.

A K tiling is a cut that no reader may share a loop with, since a reader in the
loop would read a partial result. The lowering adds an accumulator the size of
the output, a fill op that writes the reduction's identity into it once before
the loop, and a combine op in the loop that adds each trip's partial result to
it. The solver prices that traffic per trip
(`OrToolsFamily._k_tile_traffic_terms`). After the solve, the combine takes
the split of the op it drains, as a copy op does (`planned_splits`), and the
fill is left to work division (`apply_chosen_tilings`).

Every other group is tiled with the planner's tilings right away:
`tiling_menus` calls `apply_pinned_tilings` before `build_options` runs. Work
division has only marked the ops to divide later (`divide_later`), and the ops a
tiling adds are marked too. If the solve ends without a plan, `replan` tiles the
groups left to it with the planner's tilings before the simulated annealing
solver plans the graph (see [A solve with no plan](#a-solve-with-no-plan)).

A graph with sharded placements is planned the same way. The shard plan
(`plan_sharded_hbm`) runs before any tiling and checks every reader of sharded
storage. So a span-overflow group with an op on sharded storage is refused with
`Unsupported`, and the tiling adds no reader the shard plan has not checked.

The planner decides which ops tile; the solve decides how, and its nests need
not be the planner's groups (`derive_tiling_groups`). The solve compares the
planner's tiling (a 2-D op's stick dim, or K) by cost with the other tilings on
the menu (of M, say).

## Optimizations on softmax

The softmax example (`max → sub → exp → sum → div` over a `(512, 1024)`
input) is the easiest way to see what the planner does as each
optimization is added.

:::{figure} ../_static/images/lx/softmax-stages.svg
:alt: Four stages of LX optimization on softmax. Baseline, pin reductions, in-place, clone-input.
:width: 720px
:align: center

Each stage corresponds to one capability the planner gained. Nodes
coloured red touch HBM, green stays on LX, yellow is in-place reuse, and
blue is a clone inserted by the planner.
:::

**Stage 1, baseline.** No LX. Every op reads and writes HBM. For
`(M, N) = (512, 1024)` with a reduction along axis 0, total HBM I/O is
`8MN + 4N` bytes (eight full passes over the matrix plus four passes over
the reduction vector).

**Stage 2, pin reduction outputs to LX.** `max` and `sum` produce small
vectors (`1 × N`) that the next op reads immediately. Routing these
through LX instead of HBM costs almost no LX budget but eliminates
the `4N` term. On large `M × N` shapes this is a tiny relative win, but
it sets up the next two optimizations, which are large.

**Stage 3, in-place ops.** When a buffer is on LX and its last reader is
itself dying-after-this-op, the output of the next op can reuse the same
LX address. `exp` and `sub` are flagged as `torch.Tag.pointwise`
and therefore in-placeable. After stage 3, the only HBM access left is
the graph input and graph output, for `3MN` bytes total, a 62% reduction.

**Stage 4, clone the input to LX.** The graph input is read by several
ops. Without a clone each reader would re-fetch from HBM.
The graph builder (`BuildPass`, gated by `clone_at_graph_boundaries()`) gives
each graph input that more than one read would be served from LX a node for its
clone. When the plan places that node, `apply_plan` inserts a `clone` op
before the input's first reader. The clone reads HBM once and writes LX;
every subsequent op reads from LX. After stage 4 total HBM is
`2MN`, the input read plus the output write, which is the theoretical
minimum for this graph.

Numbers from a 1000-iteration measurement (after 200 warm-up runs):

| Variant | dim | M×N | cores | LX | clone | in-place | median (µs) |
|---|---|---|---|---|---|---|---|
| baseline | 0 | 512×1024 | 1 | off | n/a | off | **32.51** |
| stage 2 | 0 | 512×1024 | 1 | on | n/a | off | 27.66 |
| stage 3 | 0 | 512×1024 | 1 | on | n/a | exp,sub | 23.93 |
| stage 4 | 0 | 512×1024 | 1 | on | yes | exp,sub | **23.67** |
| 4-core | 0 | 512×1024 | 4 | on | yes | exp,sub | 32.17 |

The 4-core run is *slower* on this small shape because communication and
work-distribution overhead dominate. Multi-core LX wins on larger
tensors, see below.

### Multi-core LX

A `(1024, 2048)` fp16 tensor is 4 MB, bigger than any single core's LX.
Splitting the rows over four cores gives each core a `(256, 2048)` slice
(~1 MB per core) that fits.

:::{figure} ../_static/images/lx/multicore-tiling.svg
:alt: Splitting a 4 MB tensor across four cores so each per-core slice fits in LX
:width: 580px
:align: center

For tensors larger than 2 MB, the same shape that overflows single-core
LX fits comfortably once it has been split across cores by work
distribution.
:::

Multi-core LX is not free. Adjacent ops can request different splits (one
sliced by rows, the next by columns), in which case the shared buffer is
stuck on HBM. That mismatch is what motivates co-optimization (below).

## Implementation

### Architecture

Scratchpad planning has three parts with separate concerns: the optimization
graph, on which each step pins its decisions; the optimizer, whose steps build
the graph's nodes, get them decided and apply the result; and the solver, which
decides what is open.

:::{figure} ../_static/images/lx/allocator-architecture.svg
:alt: The optimizer's steps. generate builds the graph, tiling_menus runs only when the solve picks the span-overflow tilings, build_options builds the nodes, decide places or solves them and apply_plan writes the plan. With LX planning off, elide_proven_read_copies follows generate. A failed solve goes through replan back to build_options; an infeasible one fails the compile.
:width: 640px
:align: center

The steps of one run of the optimizer, which `optimize_for` calls in order. A
solve that fails is planned again with simulated annealing; one proven
infeasible fails the compile.
:::

The optimizer takes two parameters:

- `Hardware` (`optimizer/hardware.py`) is the card: the most bytes one core may
  span in one access (`span_limit`), the address alignment, the LX bytes a plan
  may fill (`lx_capacity`) and the objective a joint solve minimizes (`cost`).
  `target_hardware()` returns the one card defined, `SPYRE_V1`.
- `SolverType` (`optimizer/solver/solver_type.py`) says who decides, and which
  decisions `generate` leaves open for it. It names either a solver `family` or
  a greedy `placement` routine, whether the solve chooses the work divisions
  (`divides_work`), and whether LX is saved and restored around opaque device
  calls (`switches_context`). `configured_solver()` reads it from the config.

The optimizer lives in `torch_spyre/_inductor/optimizer/`:

| File | Responsibility |
|---|---|
| `optimizer.py` | `optimize` (the pass), `optimize_for`, `timed_block`, the steps |
| `hardware.py` | `Hardware`, `SPYRE_V1`, `target_hardware`, `span_limit`, and `OpFactory`, which picks each node's class |
| `memory_block.py` | `MemoryBlock`: the buffer a node writes, with its size, uses, lifetime, LX address and residency |
| `graph.py` | `SpyreOptimizationGraph` (nodes, data edges, `GraphNode`, `under_constrained`), the in-place checks (`check_in_place_edges`), `Pins`, `Pin`, `PinSource` |
| `nodes.py`, `steps.py`, `symbols.py`, `flags.py` | node types, `Restickify` and `Relayout` steps, `Sym`, `Restriction` |
| `pins.py` | `pinned_layout`, `pin_restickify`, `pin_division`, `divide_later`, `decide_division`, `decide_left_divisions` |
| `builder.py` | `Builder`, `BuildPass`: the nodes of one solve and the facts of their reads; `price_nodes` |
| `divisions.py` | `DivisionCandidates`: the core divisions and tilings each op may take |
| `division_frame.py`, `rules.py`, `tiling.py` | division frames, the work-division rules each candidate meets, tilings |
| `residency.py` | `residency_reasons` and `input_residency_reason`: which buffers may reside in LX, and why the others may not |
| `carries.py` | the buffers written in place, and the ownership edges of a loop carry |
| `matches.py` | which divisions of the ops that share a buffer agree on how they slice it |
| `relayouts.py` | the relayout copies offered on each read, and the cap on their groups |
| `cost.py`, `pricing.py` | `spyre_v1_cost` and its tie-break terms; the cost model's parameters (`COST_PARAMS`) and the view of the program it prices |
| `apply_plan.py` | `apply_plan`, which writes a decided graph into the lowering |
| `cost_record.py` | `dump_solve` and `cost_expr_record`, the dump record of one solve, and `solved_bindings` |

The solvers live in `torch_spyre/_inductor/optimizer/solver/`:

| File | Responsibility |
|---|---|
| `solver_type.py` | `SolverType`, `configured_solver`, `family_for`, `PLACEMENTS` |
| `greedy.py` | the greedy routines `first_fit` and `best_fit`, which decide every node |
| `errors.py` | `SolveError` and `InfeasiblePlan`, how a solve that ends without a plan says so |
| `firstfit_bestfit_solver.py` | the gap engine (`free_gaps`, `first_gap`, `tightest_gap`) the greedy routines and the SA seed pack with |
| `ilp_solver_ortools.py` | `OrToolsFamily` (OR-Tools CP-SAT) |
| `cpsat_table_lowering.py` | `lower_cost_with_tables`, the sympy cost expression as the CP-SAT objective: exact element tables, linear sums and `lin_min`/`lin_max` |
| `sa_cooptimizer.py` | `SAFamily`, the simulated annealing co-optimizer |
| `simulated_annealing.py` | `PackerRecord`, the packer's view of a buffer |

The annealer's packer, `NativePermutationLayoutSolver`, is C++, in
`torch_spyre/csrc/perm_layout_native.cpp`.

What the steps edit the lowering with lives in
`torch_spyre/_inductor/scratchpad/`:

| File | Responsibility |
|---|---|
| `residency_rules.py` | `BUFFER_RESIDENCY_RULES`, `buffer_residency_reason`, `TransferCertificate` |
| `boundary_clones.py` | loop-carry drain plans (`validated_drain_plans`) and clone helpers |
| `coarse_tiling.py` | span-overflow menus and tilings (`span_overflow_tilings`, `apply_pinned_tilings`, `apply_chosen_tilings`) |
| `lx_relayout.py` | relayout plans and `anchor_lx_relayout_ownership` |
| `graph_editor.py` | `GraphEditor`, the clone/rewrite helper used by input- and output-boundary cloning |
| `lx_context_switching.py` | `LxContextSwitchingPass`, which saves and restores LX around extern kernels |
| `utils.py` | liveness, mem usage, op-name/eligibility helpers |

### Entry point

```python
def optimize(lowering, graph):
    optimize_for(lowering, graph, target_hardware(), configured_solver())
```

`configured_solver()` returns the solver type the config asks for, or `None` when
`config.lx_planning` is off:

- `family_for(config.layout_solver)` names the family. `cpsat` gives
  `OrToolsFamily`, or no family when OR-Tools is not installed (with a warning;
  placement falls back to first-fit); `simulated_annealing` gives `SAFamily`;
  `firstfit` and `bestfit` give no family. Any other name raises `ValueError`.
- With `co_optimizing_lx_planning` the family also chooses the work divisions
  (`divides_work`). A family is required: without one, `configured_solver()`
  raises `ValueError`.
- Without it, every work division is pinned first. The family, if there is one,
  solves over the pinned divisions; otherwise the greedy routine places every node
  (`best_fit` for `bestfit`, `first_fit` otherwise).
- `switches_context` follows `config.enable_lx_context_switching`, except that
  it is off for `SAFamily` with `co_optimizing_lx_planning`.

`optimize_for` calls the steps below in order. Each step is a function that takes
the lowering first and the optimization graph, the one the layout passes pinned
on, as its next argument. `timed_block(step)` times the call as
`stage:optimize:<step>`, where `<step>` is the name of the function (see
[Environment variables](../user_guide/profiling/environment_variables.md)), then
builds the loop nodes the step asked for and checks the loop tree.

`generate`
: Pins on the graph every decision the solve does not take: the span-overflow
  planner's tilings, unless the solve picks them (`plans_span_overflow`), the
  shard plan, and each op's division, unless the solve chooses the divisions
  (`divides_work`).

`tiling_menus`
: Only when the solve picks the span-overflow tilings. Runs the planner, tiles
  the groups the solve cannot take, and returns the menus of the other groups
  for `build_options` (see [Span-overflow tiling in the
  solve](#span-overflow-tiling-in-the-solve)).

`build_options`
: Builds what the solver decides over. `optimize_for` first fixes the canonical
  owner order of the relayout sources (`anchor_lx_relayout_ownership`). The step
  validates the loop-carry drain plans (`validated_drain_plans`), and calls
  `Builder.build`. The builder makes a `GraphNode` for each op output and each cloned
  graph input, out of its node of the optimization graph, whose reads it keeps.
  Each node carries its liveness, its candidate core divisions and tilings, the
  relayouts its reads may take, and its `residency_reason`. Nothing is filtered
  out: `residency_reasons` decides eligibility (see [Declarative
  exclusion](#declarative-exclusion) below). `price_nodes` then prices each node
  for the family's cost. It prices nothing for a greedy routine, nor for CP-SAT
  under `auto_coarse_tiling`, which ranks tilings by an objective of its own.

`decide`
: Decides every open choice. A greedy routine decides every node: under each op's
  committed division it gives each node that may reside an LX address, and each
  other node a `spill_reason`. A family solves the graph if it is
  `under_constrained` (`plan_layout_and_core_divisions`): it chooses each open
  node's address or spill, and, where work division was left to it, each op's
  division and tiling. A graph with nothing open is not solved. With
  `config.dump_cost_expr_file` set, each solve with a cost expression appends one
  record of its objective to that file (`dump_solve`).

`apply_plan`
: Writes the decided graph into the lowering once (`apply_plan`, in
  `optimizer/apply_plan.py`), in this order: the chosen tilings, the core
  divisions the solve chose, the division work division gives every op the solve
  left undivided (`decide_left_divisions`), each resident buffer's LX view, the
  matmul outputs staged before a collective, then (`_push_allocation`) input and
  output clones, post-loop drains of loop carries, each buffer's LX allocation
  (`layout.allocation["lx"] = addr` on its `FixedTiledLayout`) and the relayout
  copies the solve fired, the pinning log, and last the removal of the read copies
  whose direct read is proven equivalent (`elide_proven_read_copies`). A greedy
  routine fires no relayout and chooses no tiling or division. If the solver type
  switches context, `LxContextSwitchingPass` then runs (see
  [LX context switching](#lx-context-switching)).

`elide_proven_read_copies` (timed as `elide_read_copies`)
: Runs as a step only without LX planning. There is no plan to apply, so it removes the
  proven read copies itself.

`replan`
: Follows a solve that failed without proving that no plan exists. It returns
  the solver type with `SAFamily`, and `build_options` and `decide` run again
  with it. See [A solve with no plan](#a-solve-with-no-plan), which also covers
  a solve that does prove it.

### Matmul output staging before a collective

When the solve chose the divisions, `apply_plan` can stage a fresh matmul output
in a gap that is free for the whole graph (`_stage_collective_outputs`). Its
first reader must be a bare in-place all-reduce. `apply_plan` inserts an HBM
clone after the matmul and makes the collective, and every later access, use that
clone.
This changes the matmul's output placement; it does not remove the HBM copy
required by the collective.

Staging uses only space left after other allocations. It cannot displace a
chosen relayout copy. Enabling another relayout can remove a free gap and change
which outputs are staged. This is a performance dependency, not a reason to
relax either path's safety checks.

Staging is a named post-solve exception to ordinary buffer residency. It requires
one fresh, untiled matmul output, a bare all-reduce as its first reader, private
single-writer storage, complete reads and an accepted ownership view. Other opaque users,
aliases, unsupported back gaps and K-split writers are refused. The selected
collective uses the HBM clone. It does not read LX directly.

`test_real_gap_solver_keeps_stages_disjoint_or_declines` checks full placed spans,
including reduction splits and relayout copies. The captured-graph test
`test_stage_push_rewrites_a_captured_matmul_collective` checks the clone and rewire.

Set `SPYRE_LX_COLLECTIVE_OUTPUT_STAGING=0` to disable staging independently of
ownership certificates. The switch clears staging state before placement and
leaves solver allocations and ordinary output clones unchanged. Its value is
part of the compile cache key. `test_staging_switch_declines_before_placement`
checks this boundary.

### Declarative exclusion

The ordinary pre-solve verdict is computed by `residency_reasons`
in `optimizer/residency.py`, and carried
to the solver as a single field, `MemoryBlock.residency_reason`:
`None` means the buffer may be pinned, any string is the reason it may not.

**No buffer is ever dropped.** A barred buffer is still handed to the
solver so it keeps participating in slicing matching and in-place chains: a
forced-out consumer keeps its producers' residency viable instead of
orphaning them, and an in-place parent reference always resolves. Honouring
the verdict is therefore each solver's responsibility, via
`SpyreOptimizationGraph.excluded`, and every greedy routine (first-fit,
best-fit) and solver family (simulated annealing, CP-SAT) routes its
exclusions through it.

**Where a check belongs.** Precomputable from the graph ⇒ it lives in
`residency_reasons` as a reason string. Depends on the solver's free variables ⇒
it stays a constraint in the solver: that is only CP-SAT's per-edge
slicing match over the division variables and its in-place merge gate.
Capacity is the exception that belongs to neither: it is the graph's, so it lives on `SpyreOptimizationGraph.excluded` alongside the tag.

The checks, in evaluation order (the first failure is the reason reported):

<!-- BEGIN GENERATED BUFFER RESIDENCY RULES -->
| Rule / reason label | Why | Requires | Exceptions / certificate | Covering tests |
|---|---|---|---|---|
| `op not allowed` | Only supported computed outputs can be placed. Mutation layouts use external storage; the debug flag only bypasses the operation-name denylist. | supported producer | None | `TestLoopCarryLxEligibility`; `test_buffer_residency_adapter_rejection_strings` |
| `unsized (no device layout)` | Without a device layout, the allocator cannot measure the LX footprint. | computable footprint | None | `TestEmptyLxEligibility`; `test_buffer_residency_adapter_rejection_strings` |
| `empty tensor` | A zero-sized tensor needs no LX reservation. | nonempty output | None | `TestEmptyLxEligibility` |
| `mutation target` | Offset writes cannot use one fixed LX base. A counted-loop carry is accepted only when the solver also chooses its update division. | no mutation target | Counted-loop carry: `_is_loop_carry_storage` (joint division choice) | `TestLoopCarryLxEligibility` |
| `tiled (advancing)` | LX addresses cannot use affine.apply symbols. The write or read advances per tile; the loop node supplies the tile geometry. | fixed LX address | None | `TestLoopCarryLxEligibility`; `test_buffer_residency_adapter_rejection_strings` |
| `read by restickify` | A transposed or uncertified local read may cross cores. The joint solver checks each candidate division, so the committed-division barrier can reject a valid candidate (#4655). | fixed divisions agree or exact local-read proof | None | `test_buffer_residency_adapter_rejection_strings` |
| `extern kernel user or live across extern kernel` | Extern kernels read HBM. PR #3683 added this guard; enable_lx_context_switching uses LxContextSwitchingPass to dump and restore LX around the call. | extern boundary protected | None | `test_buffer_residency_adapter_rejection_strings` |
| `live across multi-output extern kernel` | Multi-output extern calls need HBM under either flag setting. LxContextSwitchingPass does not bracket them; the earlier extern guard handles the disabled case. | multi-output boundary protected | None | `test_buffer_residency_adapter_rejection_strings` |
| `read by a collective` | Collectives read and reduce their operand in HBM. LxContextSwitchingPass does not bracket them, and the extern guard handles the disabled case (#6563). | collective reads HBM | Drained loop carry: `validated_drain_plans` (collective repointed at the drain) | `test_buffer_residency_adapter_rejection_strings`; `test_a_returned_carry_reduced_in_place_drains_with_its_collective` |
| `index tensor or indirectly accessed` | Data-dependent indices and the values they address resolve through HBM. | direct addressing | None | `test_buffer_residency_adapter_rejection_strings` |
| `graph output is a ReinterpretView` | A boundary output clone cannot rewrap a ReinterpretView. | rewritable output clone | None | `test_buffer_residency_adapter_rejection_strings` |
| `graph output mutated after production` | An output clone placed after its producer would copy a stale value before a later mutation. Only a validated drain plan moves that clone after the counted loop. | output clone sees final value | Validated output drain: `validated_drain_plans` (clone follows counted loop) | `TestLoopCarryLxEligibility` |
| `partial/offset read` | Sliced or multi-offset LX reads can address the wrong data. A certified zero-offset prefix needs a served full-backing gather. | complete read | Zero-offset linear prefix: `prefix_lx_gather_source` (one reader and one writer, full-backing served copy, physical stride preserved, unsplit K, disjoint LX spans); Contained local read: `local_lx_subrange_source` (rollout enabled, compact materializer or certified cache scatter, storage and lifetime permission, exact local byte coverage) | `test_buffer_residency_adapter_rejection_strings`; `test_prefix_lx_contraction_requires_exact_backing_stride`; `test_prefix_linear_reads_a_separate_full_backing_lx_gather`; `test_prefix_linear_without_served_copy_spills_the_source`; `test_prefix_linear_scheduler_demotion_retains_valid_hbm_clone`; `test_prefix_lx_contraction_requires_exact_backing_stride[second_reader]`; `test_registry_exception_keeps_later_guards` |
| `core div mismatch: ...` | Fixed divisions must agree across users. The joint solver chooses compatible divisions instead of rejecting a provisional mismatch. | compatible fixed division | None | `test_buffer_residency_adapter_rejection_strings` |
| `graph output (no clone); no consumer reads it from LX` | Without a boundary clone, a graph output must land in HBM. Residency also saves no reads when no read would be served from LX. With the division fixed first, a read counts once per loop trip that re-reads the same data and once if it walks the buffer (served_reads_by_buffer); the co-optimizing planner counts one read per use (#7373). | untiled reuse or boundary clone | None | `TestLoopCarryLxEligibility`; `test_buffer_residency_adapter_rejection_strings` |
| `lx back gap` | A generic LX back gap can misaddress a read. The prefix exception needs a full-backing copy, an unsplit-K reader and a uniform per-core gap. | no unsupported LX gap | Zero-offset linear prefix: `prefix_lx_gather_source` (one reader and one writer, full-backing served copy, physical stride preserved, unsplit K, disjoint LX spans) | `test_prefix_linear_reads_a_separate_full_backing_lx_gather`; `test_buffer_residency_adapter_rejection_strings`; `test_prefix_lx_contraction_requires_exact_backing_stride`; `test_prefix_linear_without_served_copy_spills_the_source`; `test_prefix_linear_scheduler_demotion_retains_valid_hbm_clone`; `test_prefix_lx_contraction_requires_exact_backing_stride[second_reader]` |
<!-- END GENERATED BUFFER RESIDENCY RULES -->

This table comes from `BUFFER_RESIDENCY_RULES` in
`scratchpad/residency_rules.py`. Run `python tools/lx_planning/generate_residency_rules.py`
to update it. `residency_reasons` evaluates these rules in this order. An exception
clears only its own rule. Storage, lifetime, capacity and later rules still apply.
Reason labels group related diagnostics. A returned reason can include more
detail, such as the restickify proof failure or the mismatched core division.
The adapter tests check the returned strings; the table does not replace them.

Graph inputs use `input_residency_reason`. They also require boundary cloning,
rewritable uses, complete reads and useful LX reuse, and must not be written in
place. Useful reuse means at least one read served after the clone-in. On the
placement path, where each op's core division is fixed before LX planning, the
reads are counted by `served_reads_by_buffer`: an input read at the same
addresses on each trip of a loop is served on every trip after the first. The
co-optimizing planner counts one read per use after the first
(`flat_served_reads`). It chooses divisions together with residency, and its
cost model under-prices the cores that residency can cost (#7373).

A narrow exception permits an untiled matmul to read a zero-offset prefix made
of complete storage sticks. It requires one private, full-width producer and a
separate gather of its **complete backing buffer**, with the original physical
row stride preserved. The reader must not split K. Source and copy spans must
be disjoint, and both must fit in frontend LX. Only the outermost stick axis
may have an unused tail. Other offset, strided, partial, aliased or multi-reader
cases remain excluded. The fixed placement path must already have a copy plan;
the joint solver must guarantee the copy through its relayout decision.

This untiled exception does not require same-tile-group relayout search.

That last distinction is the only difference between the two planning modes
(divisions committed before planning, or chosen by the solve), and it is a
parameter (`division_is_fixed`) rather than a second predicate.

With `auto_coarse_tiling` on, the joint path does not bar an op whose menu
offers a tiling for `graph output (no clone)` or `no consumer reads it from
LX`: both hold only while the op is untiled. The buffer carries the reason as
`untiled_bar` instead, and the CP-SAT solve keeps it out of LX unless it tiles
the op.

### Prefix demotion contract

If preparation rejects a prefix gather, scheduling retries after clearing the
source and copy LX allocations, their physical LX views and their relayout
registry entry. The ordinary HBM clone remains. It has one writer and keeps the
full physical extent and stride. Its consumers keep valid reads from that clone.
Preparation discards the rejected kernels and builds kernels for the HBM path.
Unrelated LX allocations stay unchanged.

Demotion does not remove the clone or restore the original graph topology,
and it is not a plan-exact rollback. The focused
test checks finite and NaN unused tails against the existing exact reference.
A bitwise HBM-placement comparison requires a matched same-division control;
this test does not force a solver result to create one.

### Certified exception contracts

The generated table names each exception, its certificate, its required
conditions and its tests. Add later ownership exceptions to the registry.
An ownership proof does not replace storage, lifetime or capacity checks.
The untiled prefix case does not require same-tile-group search.

The planner and final emitter share the `local_lx_subrange_geometry` gate.
Work division receives immutable facts through `local_lx_read_geometry`.
At emission, `local_lx_emission_contract` repeats the gate on the live graph.
Keep these paths on the same gate. A geometry certificate does not replace
storage, alias, lifetime or allocation checks.

The symbolic proof registry below is separate from storage permission. It
selects the existing containment proofs in order. The view-recovery caller
keeps its floor-only, single-driven-axis restriction. An emitted-access proof
alone does not authorize a recovery candidate.
`factor_slice_axis` is listed as "Factored ownership" in the transfer-certificate
table below. It is separate from `SLICE_OWNERSHIP_PROOFS`.

<!-- BEGIN GENERATED OWNERSHIP PROOFS -->
| Ownership proof | Certificate | Requires | Covering tests |
|---|---|---|---|
| Affine rectangle containment; emitted access | `project_affine_slice_axis` | one contained loop partition, complete read rectangle, unchanged physical coordinates | `test_q_rope_ownership_keeps_the_whole_pair_in_its_slice`; `test_q_projection_rope_handoff_preserves_pairs_and_other_consumer`; `test_ownership_callers_keep_their_admission_policy` |
| Floor-affine rectangle containment; floor-only recovery | `project_floor_affine_slice_axis` | one ascending affine floor, complete physical read rectangle, unchanged coordinates and caller admission | `test_floor_slice_projection_rejects_unproven_access`; `test_attention_output_repack_handoff`; `test_ownership_callers_keep_their_admission_policy` |
<!-- END GENERATED OWNERSHIP PROOFS -->

The following rows describe transfer-route checks, materializers and shortlist
selection. A route certificate is one admission gate, not permission by itself:
source eligibility, storage, lifetime, capacity and emission checks still apply.
A reserved shortlist slot is a search heuristic, not an ownership proof or a
performance guarantee.

<!-- BEGIN GENERATED TRANSFER CERTIFICATES -->
| Certificate | Function | Requires | Predicate tests | Integration tests |
|---|---|---|---|---|
| Full-replica gather | `torch_spyre._inductor.scratchpad.lx_relayout._movement_supported` | ownership flag ON; complete source partition; one destination slice; uniform fan-in/out; all source fragments; shuffle fan-in budget | `test_work_division_hint.py::test_full_replica_movement_tracks_ownership_flag`; `test_work_division_hint.py::test_movement_rule_reads_the_owner_maps` | `test_solver_relayout_e2e.py::test_attention_cache_transpose_handoff` |
| Full-replica shortlist reservation | `torch_spyre._inductor.optimizer.relayouts._cap_relayout_groups` | ownership flag ON; cheapest priced full replica; an existing unpinned slot; sibling pins, prices and cap preserved; solver may decline the copy | `test_solver_relayout_decision.py::test_relayout_full_replica_preserves_sibling_pins` | `test_solver_relayout_e2e.py::test_attention_cache_transpose_handoff` |
| Updated-input cache snapshot | `torch_spyre._inductor.scratchpad.lx_relayout._is_activation_source` | earlier direct cache mutation; immutable restickified snapshot; original cache load and dependencies preserved | `test_work_division_hint.py::test_lx_relayout_activation_policy_is_source_wide` | `test_solver_relayout_e2e.py::test_attention_cache_transpose_handoff` |
| Fewer-core complete partitions | `torch_spyre._inductor.scratchpad.lx_relayout.core_domain_rejection` | integral core ratio; complete disjoint partitions; larger domain uses every compute core; physical spans stay separate | `test_solver_relayout_candidates.py::test_consumer_rules_are_shared_with_the_committed_collector` | `test_solver_relayout_e2e.py::test_k_projection_rope_complete_contraction` |
| Completed-reduction transfer routes | `torch_spyre._inductor.scratchpad.lx_relayout.derive_completed_reduction_routes` | one supported split reduction; every output group has each reduction position once; the last-position cores alone supply finished values; complete destination coverage and an integral core-count ratio; the committed plan retains the candidate's finishing cores | `test_work_division_hint.py::test_completed_reduction_finisher_is_the_last_position_not_the_last_core`; `test_work_division_hint.py::test_completed_reduction_serves_any_destination_that_divides_the_source`; `test_work_division_hint.py::test_completed_reduction_serves_uneven_fan_in_and_fan_out` | `test_work_division_hint.py::test_split_k_result_reaches_a_consumer_on_other_cores`; `test_work_division_hint.py::test_split_reduction_result_reaches_a_consumer_with_the_same_ownership`; `test_work_division_hint.py::test_completed_result_serves_two_pointwise_consumers` |
| Persistent external cache scatter | `torch_spyre._inductor.scratchpad.lx_relayout._persistent_scatter_consumer` | fresh immutable matmul source; one external indirect overwrite; no source alias or cache read; mutation order and lifetime preserved | `test_solver_relayout_candidates.py::test_persistent_scatter_requires_independent_immutable_source` | `test_solver_relayout_e2e.py::test_v_projection_cache_handoff_preserves_persistent_alias` |
| Post-loop sum of a loop carry | `torch_spyre._inductor.scratchpad.lx_relayout._relayout_consumer_kind_supported` | co-optimizing solve that decides relayouts; carry storage with an FX origin and no writer after its loop; a sum outside every loop; in-loop accesses keep the carry's own ownership; movement, capacity and price gates unchanged | `test_solver_relayout_candidates.py::test_a_sum_takes_a_relayout_only_from_a_loop_carry`; `test_solver_relayout_candidates.py::test_an_edge_needs_an_fx_origin_at_both_ends`; `test_solver_relayout_candidates.py::test_a_sum_the_program_puts_in_a_loop_takes_no_relayout`; `test_solver_relayout_candidates.py::test_a_post_loop_sum_of_a_carry_is_a_supported_consumer` | `test_solver_relayout_e2e.py::test_post_loop_sum_reads_a_relayout_of_a_grouped_carry` |
| Contained local LX read | `torch_spyre._inductor.scratchpad.lx_relayout.local_lx_emission_contract` | ownership flag ON; shared graph and compact-read geometry gate; same-core byte certificate; fresh final access; disjoint live allocations | `test_lx_read_contracts.py::test_stale_or_unsafe_final_facts_are_rejected`; `test_work_division_hint.py::test_local_read_rollout_declines_before_graph_access` | `test_solver_relayout_e2e.py::test_gate_up_full_parent_repartition`; `test_solver_relayout_e2e.py::test_gate_up_halves_read_the_matmul_output_in_place` |
| Full-parent copy for local subranges | `torch_spyre._inductor.scratchpad.lx_relayout.materialize_lx_relayouts` | complete parent copied once per destination group; every partial reader re-certified against the destination view; positive disjoint LX spans | `test_subrange_transfer.py::test_gate_up_siblings_have_distinct_copy_identity`; `test_solver_relayout_decision.py::test_copy_is_sized_by_the_destination_span_not_the_source_share` | `test_solver_relayout_e2e.py::test_gate_up_full_parent_repartition` |
| Pointwise persistent-scatter materializer | `torch_spyre._inductor.scratchpad.lx_relayout._pointwise_scatter_materializer` | ownership flag ON; one certified compact parent subrange; complete scatter read; persistent-scatter storage, alias and ordering checks | `test_solver_relayout_candidates.py::test_pointwise_scatter_materializer_admission` | None |
| Direct cache-snapshot subrange read | `torch_spyre._inductor.scratchpad.lx_relayout._local_lx_scatter_geometry` | single-writer complete immutable snapshot; one direct partial read; other reads are scatter indices; standard 128-byte sticks; zero inner origin and exact rectangle size; external mutation target and final same-core ownership checks preserved | `test_solver_relayout_candidates.py::test_direct_cache_snapshot_scatter_geometry` | None |
| Factored ownership | `torch_spyre._inductor.slice_ownership.factor_slice_axis` | exact zero-origin dense product; independent digits; complete rectangular slices; no address rewrite or storage permission | `test_work_division_hint.py::test_factored_slice_rejects_inexact_products` | `test_solver_relayout_e2e.py::test_k_projection_rope_complete_contraction` |
<!-- END GENERATED TRANSFER CERTIFICATES -->

`SPYRE_LX_EXTENDED_OWNERSHIP=0` disables the additional ownership proofs while
keeping the base prefix-copy rules. Its default is ON. The flag does not
disable storage, alias, lifetime or capacity validation. Compare successive
revisions with this flag OFF in both; do not compare a later OFF result with
the preceding revision's ON result. The default is ON so that the contained
multi-loop affine path is enabled.

### Per-core size and core-division mismatch

A buffer's LX footprint is its **per-core** size, not its total size: a
buffer split across `N` cores only needs `total / N` bytes on each core's
scratchpad. `get_ncores_for_buffers` (in `utils.py`) decides that `N` for
each buffer and is the gate for whether a buffer is even eligible.

- **Sizing is writer-authoritative.** The op that *writes* a buffer
  determines how the data is physically spread across cores, so the
  divisor is the writer's core count, not the maximum over all users. A
  reader on more cores only touches its own (smaller) slice of that
  residency. Taking the maximum over users would under-size a buffer whose
  writer runs on fewer cores than a consumer (a 1-core producer feeding a
  32-core matmul, say) and pin an over-large buffer to a single core's LX.
  Graph inputs have no in-graph writer and fall back to the readers'
  (matching) count.
- **Mismatch detection compares per-core views.** Two ops agree on a
  buffer only if their `PerCoreView` (`core_mapping.py`, built by
  `_per_core_view_on_buf` in `pass_utils.py`), which device dim each core's slice occupies, and the
  core→slice mapping, matches. A genuine single-core "owns the whole
  buffer" access is encoded distinctly from a multi-core broadcast that
  accident. Without a planned copy, a writer/reader core-count disagreement,
  a partial-sum (K-split-reduction) writer, or any unrepresentable geometry
  yields `core_div_mismatch` (`-1`) and disqualifies the buffer from direct LX
  residency. A completed-reduction copy names only the cores that hold finished
  values as its source; it does not make unfinished partial values readable.
  See [Split-K results in LX](work_division_planning.md#split-k-results-in-lx).

:::{figure} ../_static/images/lx/core-div-mismatch-spill.svg
:alt: When writer and reader agree on the per-core split the buffer stays on LX at no off-chip cost; when they disagree it is written to HBM and read back, costing twice its size in off-chip traffic.
:width: 100%

A buffer disqualified by `core_div_mismatch` is written to HBM by its
producer and read back by its consumer. That boundary costs `2 x S`
off-chip bytes for a buffer of size `S`, where an on-LX buffer would have
cost none.
:::

### Codegen integration

Once `layout.allocation["lx"]` is set:

- `spyre_kernel.py` removes LX-allocated buffers from kernel args
  (core-local, no HBM backing needed).
- `codegen/compute_ops.py` writes `component_` as `"lx"`, `memOrg_` as
  LX only, and `startAddressCoreCorelet_` as the baked-in LX address
  (the same address per core on their respective scratchpads).

## Solvers

`config.layout_solver`
(`"firstfit" | "bestfit" | "cpsat" | "simulated_annealing"`)
picks the greedy routine or solver family; it defaults from the
`LAYOUT_SOLVER` environment variable (falling back to `"cpsat"`). The greedy
routines place over committed divisions only, so `firstfit` and `bestfit`
need `CO_OPTIMIZING_LX_PLANNING=0`; with co-optimization on they raise
`ValueError`.

### first_fit and best_fit

The greedy routines (`optimizer/solver/greedy.py`) decide every node of a graph whose
divisions are committed: its residency, under the rules for a committed
division, and its address, so nothing is left to solve. They pack with the
gap engine in `optimizer/solver/firstfit_bestfit_solver.py`.

Both routines see *all* nodes up front and place them in priority order:
topologically (an in-place parent before its child), with ties broken by
the ascending score `(span - discount) / (uses + write_bonus)`. A short-lived
buffer that is read often comes first. `discount` is 0.25 for each in-place
relationship the node takes part in, and `write_bonus` is 0.5 when its first
use is a write, which residency also keeps off HBM. A node barred from LX is
never placed.

For each node, `free_gaps` computes the free address gaps during its
lifetime by subtracting the address intervals of every overlapping placed
node. A placed in-place parent's address is tried first, so the child can
land on top of it; when a third live node blocks that slot, the parent counts
as a conflict and the ordinary gaps are tried. A node that fits in no gap
stays in HBM with the reason `no room on scratchpad` (`note_no_room`).

The two routines differ only in the gap-selection policy:

- `first_fit` picks the first gap large enough (`first_gap`).
- `best_fit` picks the gap that leaves the smallest remainder
  after placement (`tightest_gap`).

Both naturally avoid the "buffer at address 0 blocks everything else"
failure mode of a single-pass, no-lookahead allocator.

### OrToolsFamily

`config.layout_solver = "cpsat"` selects an OR-Tools CP-SAT solver that
models placement as a global 2D no-overlap (each resident buffer is an
optional `[lifetime] × [address, address + size)` rectangle). In-place
reuse is encoded by shortening a parent's lifetime by the single handoff
tick, letting the in-place child legally share its slot.

It requires the optional `ortools` package
(`pip install torch-spyre[cpsat]`); when it is missing, `family_for` logs
a warning once and returns no family, so a `"cpsat"` request without
co-optimization falls back to first-fit placement. Without
co-optimization the CP-SAT solver only *places* buffers on each op's
pre-determined core division; with `co_optimizing_lx_planning` it also
chooses each op's core division (below), and a missing `ortools` raises
`ValueError` instead -- see [The co-optimizer](co_optimizer.md).

Those two modes minimize two different objectives:

- **Placement-only** (no `co_optimizing_lx_planning`): a lexicographic
  ladder in `solve`, each level pinning the previous level's optimum as a
  constraint before optimizing the next -- (1) minimize total HBM transfer
  traffic, (2) fewest coarse-tiling loop-group cuts, (3) maximize total
  core usage, (4) prefer a balanced division (minimize the summed squared
  split factors), (5) minimize the summed tile count. The traffic term is
  *differential*: a resident buffer contributes 0, and a spill is charged
  what it adds over residency -- `(served + 1) × size` for an
  intermediate (each served read, plus the producer write residency would
  have kept on-chip), `served × size` for a graph output, and
  `served × size` for a graph input, whose clone-in read is not served. The
  served reads come from `served_reads_by_buffer`: each reader counts once
  per time its loop nest transfers the buffer, so a read at the same
  addresses on every trip counts every trip and a read that walks the buffer
  counts once. With no candidate divisions or tilings to choose, levels
  2--5 have nothing left to decide and the solve reduces to that traffic
  term.
- **Co-optimizing** (`co_optimizing_lx_planning`, the default): the
  objective is instead the symbolic `cost_expr` that `Hardware.cost` gives
  for the graph the builder priced with the analytical cost model -- predicted runtime, not traffic alone, so
  the matmul roofline term can pay for a spill.
  `_minimize_cost_expr` (`optimizer/solver/ilp_solver_ortools.py`) maps each
  sympy symbol onto the matching CP-SAT decision variable and lowers the
  whole expression into the constraint model via `lower_cost_with_tables`
  (`optimizer/solver/cpsat_table_lowering.py`): every cost value is computed in
  floating point before the solve, and CP-SAT works out which entry of a
  table applies. With span-overflow menus (see
  [Span-overflow tiling in the solve](#span-overflow-tiling-in-the-solve)),
  the cuts' copy traffic and the K accumulators' traffic are added, and two
  tie-break terms send ties between tilings to the fewest tiles, then to the
  planner's tiling. An expression the tables cannot lower raises
  `TableLoweringError`, which fails the compile unless
  `config.cpsat_table_lowering_fallback` (`CPSAT_TABLE_LOWERING_FALLBACK=1`)
  is on. When there is no usable expression -- symbolic shapes, a
  serialized capture, `auto_coarse_tiling` on (the solver ranks tilings by
  the ladder, so the builder prices nothing), or a refusal with the
  fallback on -- the solve falls back to the ladder above, which knows no
  relayout price and therefore pins every relayout copy out. See
  [The co-optimizer](co_optimizer.md#cost-model) for how both production
  solvers consume the same expression, and
  [Analytical Cost Model](cost_model.md) for the pricing itself.

### A solve with no plan

A CP-SAT solve can end without a plan in two ways, and they are handled
differently.

- **Proven infeasible.** Keeping every buffer in HBM is always a choice the model
  allows, so infeasibility does not come from LX capacity. It comes from a
  decision pinned before the solve that breaks a rule that holds wherever the
  data lives, such as a hint that splits a padded reduction. No plan can meet the
  constraints, so the solve raises `InfeasiblePlan` and the compile fails. The
  message names every op that carries a user `spyre_hint(work_div=...)`: a
  conflict among hints is a request the card cannot meet, and with no hinted op
  it is a compiler bug.
- **Anything else** (the time limit passed before any plan was found, the model
  was invalid, or an op's candidates left its span-overflow menu). Nothing has
  been written to the lowering yet, so `replan` logs a warning and tiles the
  groups the solve was to tile with the planner's tilings
  (`apply_pinned_tilings`), and the optimizer runs `build_options` and `decide`
  again with `SAFamily`. Only the family changes: the annealer chooses the
  divisions left to the failed solve when that solve was joint, and places over
  the committed divisions otherwise, and context switching stays as the solver
  type had it. A second failure fails the compile. A solve that ends at the time
  limit with a plan keeps it.

### SAFamily

`config.layout_solver = "simulated_annealing"` selects `SAFamily`, which
anneals the core divisions and the placement jointly. Without
`co_optimizing_lx_planning` every buffer's division menu holds only its
committed division, so the search only reorders the placement. See
[Joint core-division + LX placement](sa_co_optimization.md), and
[The permutation layout packer](permutation_packer.md) for the packer it
drives.

## Co-optimization with work-distribution

Work division optimizes each op independently for parallelism. Adjacent
ops sharing a buffer can get different splits (different shapes mean
different optimal decompositions), which triggers `core_div_mismatch`
and disqualifies the shared buffer from LX even when it would have fit.
Co-optimization (the default; gated by
`config.co_optimizing_lx_planning`, env var `CO_OPTIMIZING_LX_PLANNING`)
treats split choices and LX placement jointly instead of leaving this
interaction to two independent passes. See [The co-optimizer](co_optimizer.md)
for why this joint search exists, how its production solvers (CP-SAT and
simulated annealing), and (for CP-SAT)
solver-driven coarse tiling each work, and which decisions -- scratchpad
placement, work division, and coarse tiling -- it covers today.

## LX context switching

LX data corruption (clobbering) can happen when two conditions hold together: (1) two
*separate* `torch.compile`s each plan their own LX addresses independently, with no shared view
of what the other has pinned; and (2) one runs nested inside the other, a `FallbackKernel`'s
eager body launching a second, separately-compiled Spyre program (via a nested `torch.compile`,
or any eager op compiled standalone through `ops/eager.py`), while the outer graph still needs
a buffer it already has LX-resident. The inner compile has no knowledge of that buffer and may
reuse its address for its own scratch:

```
op0 (write r -> LX)  ...  FallbackKernel (opaque)  ...  op1 (read r <- LX)
```

The extern-kernel guard (added in PR #3683) closes this by refusing LX residency outright to
any buffer live across such a call (`_extern_kernel_in_live_range` in `boundary_clones.py`), correct, but
every access to that buffer then pays a full HBM round trip, not just the one crossing: cost
scales as `(1 + read_count)·size/BW`, growing with reuse.

`LxContextSwitchingPass`
(`torch_spyre/_inductor/scratchpad/lx_context_switching.py`) protects the residency directly
instead of giving it up. For each LX-resident buffer whose lifetime strictly straddles a risky
`FallbackKernel`, it inserts a **dump** clone (LX → HBM) immediately before the call and a
**restore** clone (HBM → LX, back to the buffer's exact original address) immediately after
it. The bracketed call itself is never modified; ordering is enforced purely through
`GraphLowering.additional_buffer_deps`/`additional_star_deps`, upstream's own mechanism for a
fake, non-lifetime-extending ordering dependency. Cost is a fixed `2·size/BW`, independent of
how many times the buffer is reused elsewhere.

Not every `FallbackKernel` needs bracketing. A cheap classification skips it entirely when the
op is a confirmed CPU-only fallback (`ops/fallbacks.py`'s shared, once-verified `_fallback`
body) or explicitly opted out via `mark_lx_safe(op)` for an op whose author has confirmed that
no intermediate buffers will ever write into LX. Otherwise, the buffer-lifetime check above
is the load-bearing gate. Classifying op behavior by namespace or registry proved unreliable
in general, since `ops/eager.py` compiles plenty of aten ops (`mm`, `add`, `softmax`,
`embedding`, …) standalone, and any of them can appear as the risky call.

Measured on an 8-layer, 512×512 fp16 repro (`read_count = 1` per bracketed buffer,
`tests/inductor/test_lx_context_switching.py`):

| Configuration | Correctness | `kernel_ms` | HBM crossings for `r` |
|---|---|---|---|
| No fix | ❌ (`diff > 0`) | 0.313 | 0 (fully LX, but corrupted) |
| Context switching (default) | ✅ | 0.386 to 0.388 | 2: fixed dump + restore |
| Extern-kernel guard alone | ✅ | 0.395 to 0.396 | 2: this buffer's own write + read, both via HBM |

These costs are equal in bytes moved at `read_count = 1`, yet the guard still measures
consistently slower: HBM reads/writes actually happen in small chunks, so an op processing data
directly from HBM must frequently reverse the traffic direction on the memory bus, lowering
effective bandwidth. When the data fits on LX, moving it there entirely before processing needs
no such direction-reversal. The guard pays that penalty on every touch of `r`; context
switching only pays it for the dump/restore pair.

Both mechanisms are gated by one flag, `config.enable_lx_context_switching`
(`ENABLE_LX_CONTEXT_SWITCHING`, default on): **on**, `_extern_kernel_in_live_range` is skipped
and `configured_solver` sets `SolverType.switches_context`, so `apply_plan` runs
`LxContextSwitchingPass` once the plan is applied; **off**, the guard refuses residency and the
pass does not run. The exception is `SAFamily` with `co_optimizing_lx_planning`: the flag skips
the guard there too, but the pass does not run.

## Current limitations

### No defragmentation

The greedy routines place each node once, in the gaps `free_gaps` finds
between nodes already placed; they cannot compact the address space, so
placement order can fragment LX. The CP-SAT and annealing families search
the placement globally.

### Co-optimization is still limited

The co-optimizing solve chooses each op's split from every legal work
division within the core budget, jointly with residency, tiling and LX
addresses, scored by the analytical cost model. Remaining gaps:

- **Compute-bound seeds.** The menu is the legal cross product of each
  axis's factor domain; it does not single out the splits a compute-bound
  op would prefer (the TODO in `enumerate_work_division_candidates`).
- **Placement-only greedy routines.** `firstfit` and `bestfit` place over
  committed divisions and cannot co-optimize.

### No cross-core ring utilization

The hardware has a data ring (core-to-core LX reads/writes) and a
reduce-sum ring (cross-core sum reduction, useful for matmul K-splits).
The compiler does not yet generate code that uses either ring. The
`core_div_mismatch` hard wall exists because without ring transfers, a
buffer split N ways in one op cannot be read by M cores in the next
(with M ≠ N). Ring support could remove this wall by redistributing
data across cores without going through HBM (the ring is always faster
than HBM). Enabling it requires compiler and codegen support to emit
ring transfer instructions in the SuperDSC schedule.

## Target patterns

The test suite `test_scratchpad_patterns.py` encodes patterns the
placement solvers cannot handle (`@expectedFailure`). Each documents a
class of problem to be solved:

| Pattern | Problem | What's needed |
|---|---|---|
| Simple fragmentation | A single-pass planner places A at addr 0, blocking later large allocation C | Placement aware of future deallocations |
| Staircase (up/down) | Increasing or decreasing buffer sizes overflow LX under append-only placement | Lookahead and placement-order optimization |
| GQ attention | Large/small buffer lifecycle alternation (Q_K, scores vs. max, denominators) | Size-aware packing exploiting lifecycle patterns |
| MoE MLP | Many buffers of varying sizes and lifetimes, shared hidden state | Stack-like placement with complex lifetime management |

Best-fit and first-fit pass several of these patterns. The remaining
`@expectedFailure` cases motivate the items in
[Future work](#future-work).

## Future work

The extensions below build on the current co-optimization flow through the
solver families and the optimizer's steps.

### Richer co-optimization

- **Compute-aware candidates.** Offer compute-bound ops the splits that
  saturate compute, and let the cost model weigh them against memory
  traffic.
- **Placement-only greedy routines for co-optimization.** A greedy routine
  that also picks a division from each op's menu would give a fast,
  solver-free co-optimizing mode.

### Solver-driven graph mutations

The solver does not edit the program. Edits it could drive:

- **Buffer evictions.** Move a buffer from LX to HBM and bring it back
  later. This is the counterpart of the "no eviction" assumption above
  and is only worthwhile when liveness shows it pays off.
- **Operation re-ordering.** Re-order independent ops to extend or
  shorten lifetimes for better packing.
- **Driving cloning from the solver.** The graph builder decides which
  graph inputs get a clone node from a heuristic (`input_residency_reason`);
  the solver could decide which clones pay off based on the global layout.

### Cross-core ring transfers

Remove the `core_div_mismatch` hard wall by emitting data-ring or
reduce-sum-ring transfers in the SuperDSC schedule, so a buffer split N
ways in one op can feed a different M-way split in the next without
going through HBM. Requires compiler and codegen support.

### Non-terminal kernel hints

Extend the runtime to support a non-terminal kernel annotation. A
bundle marked non-terminal guarantees no context switch before the next
bundle, preserving LX state across the boundary. The compiler emits the
annotation based on cross-bundle LX liveness.

This buys real time on tightly coupled op sequences (for example,
softmax decomposed across bundles due to the 6-tensor limit). It needs
runtime scheduler support and compiler liveness tracking across bundle
boundaries.

## Testing

Four suites cover the planner:

- `tests/inductor/test_scratchpad_solver.py`: solver-level unit tests.
  Nodes are built directly (`make_node()` in `tests/inductor/sog_nodes.py`)
  and fed to each greedy routine and solver family.
- `tests/inductor/test_scratchpad_use.py`: end-to-end op-level checks
  that LX is actually used for representative graphs.
- `tests/inductor/test_scratchpad_patterns.py`: the `@expectedFailure`
  patterns above. Promoting one to passing is the typical signal that a
  new solver or pass is doing useful work.
- `tests/inductor/test_inductor_ops_lx_planning.py`: runs the full
  Inductor op suite under `LX_PLANNING=1` to catch regressions.

An auto-generated coverage suite expands op coverage beyond the
hand-written patterns above. It composes each supported op with simple
reduction or pointwise tails, so every supported op is exercised on
the planner without a hand-written test. The suite catches planning
bugs that the hand-written cases miss.

## Related documents

- [`work_division_planning.md`](work_division_planning.md) describes how
  work distribution decides per-op core splits that scratchpad planning
  then consumes.
- [`loop_nodes.md`](loop_nodes.md) describes the counted loops by which coarse
  tiling reduces working sets so adjacent ops can fit on LX in
  the first place.
- [`hbm_pool_planning.md`](hbm_pool_planning.md) describes the
  complementary device-memory pass, which packs every intermediate that
  LX planning did not claim into a shared HBM segment.

### Physical geometry and feature extraction

`core_mapping.py` owns immutable `PerCoreView` values and physical owner
interpretation. Symbolic projections stay in `slice_ownership.py`. A caller
passes its rollout choice explicitly. Geometry cannot grant storage permission.
`pass_utils.PerCoreView` is an import alias of the same class.

The dense subrange certificate records physical domains, byte offsets, strides
and fragment coverage. It does not allocate storage, approve a reader or emit a
native shuffle. The planner must still check storage, writers, aliases,
lifetimes and supported emission.

`cost_features.py` owns feature extraction. Planning and reporting use the same
functions. `dump_cost_model.py` keeps diagnostic output and latest-report state.
This extraction does not change coefficients, units or physical core domains.

### Local-read permission and final facts

The planner checks graph structure, independent storage, writers, aliases and
lifetimes. It exports `LocalReadGeometry` for one residency edge. Work division
uses this immutable value to test physical ownership. Missing facts decline a
partial match. Geometry alone cannot authorize storage.

At the actual emitted read, the scheduler's provider repeats the planner's
live checks. It returns a frozen `LocalReadEmission` value. The emitter checks
that the final TensorArg still has the certified shape, format, owner map and
allocation. It checks addresses and overlap before rebasing the read. A missing
provider fails closed. A preparation retry creates a fresh provider and facts;
no local-read certificate is reused across demotion.

The materialized-relayout registry certifies copy identities. This interface
does not alter that contract or add a new attention operation.

### Matched OFF-plan comparison

Use `tools/lx_planning/run_off_plan_capture.py` on the same existing fixture at each adjacent
source pair, from the repository root in a clean developer checkout or Git
worktree with the native test dependencies. The driver reads that checkout's
HEAD and refuses tracked changes. It does not run from a source archive without
Git metadata. Set `SPYRE_LX_EXTENDED_OWNERSHIP=0` before either process starts.
Use fresh compile caches and the same upstream commit, inputs, hints, planner
seed, worker count and other compiler settings. The contract records the
verified input and hint hashes. Do not compare unmatched source configurations.

The read-only observer records successful final codegen. It keeps final graph
storage and physical layouts, dependencies, relayout registry, complete OpSpecs,
argument binding and HBM pool size. It does not force a layout or a division.
Unknown fields stop capture. Empty captures and cache hits cannot pass.
Buffer names and program order remain significant; differences require review.

Compare the two saved records with `tools/lx_planning/lx_semantic_plan.py`. Repeat the
adjacent OFF/OFF comparison through the final stack, then compare its OFF plan
with the matched #5160 OFF plan. Numerical checks remain separate. Receipts
for finite fixtures at pinned source revisions do not establish whole-model
equality or plan equality after later upstream changes. Host tests of the
recorder do not establish that native comparisons have passed.

The pre-flag references are #5160 at `525dfd8c` and its squash merge on main,
`10f40954`. A later main checkout is also accepted only when its recorded HEAD
matches the checkout, it descends from that squash merge, it belongs to a local
`main`, `origin/main` or `upstream/main` ref, and its config file has the same
verified hash. Fetch the baseline history and main ref before using a later
checkout. Only these verified sources may omit `lx_extended_ownership`; the
missing flag represents OFF. Other missing settings stop capture. Iteration-axis
order remains significant in the saved plan.

### Cumulative local-read rollout

`SPYRE_LX_EXTENDED_OWNERSHIP=0` also disables the optional local subrange
admissions. This includes same-core compact readers and full-parent copies
that serve them. The geometry helpers remain available for validation.
Existing prefix support remains active. Mandatory span, ownership, lifetime,
alias and final-emission checks stay active. The switch is part of the compile
cache key; reuse of an ON plan cannot establish an OFF-plan comparison.

The same switch disables the hinted compact-reader FX rewrite. Direct cache
subranges use the local-read admission gates. Their physical and final-access
validators remain active. No separate switch or relaxed cache guard is added.
