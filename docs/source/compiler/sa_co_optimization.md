# Joint core-division + LX placement (the SA co-optimizer)

`SAFamily` decides two things at once: how each buffer's work is divided across
cores, and where the resulting per-core buffers live in the LX scratchpad. The two are coupled —
a finer division shrinks a buffer's per-core footprint, which changes what fits in LX, which
changes whether the division was worth taking — so solving them separately leaves the
interaction on the table.

For the surrounding allocator and the other solvers, see
[Scratchpad Planning](scratchpad_planning.md).

## Where it sits

`config.layout_solver = "simulated_annealing"` with `co_optimizing_lx_planning` routes to
`CoOptimizingAllocator(layout_planning=SAFamily)`. `SAFamily` is a solver family, as
`OrToolsFamily` is (`family_for("simulated_annealing", hardware)`). The allocator builds one
`CoreDivisionBuffer` per graph buffer — carrying the candidate division menu, the
`cd_parent_matches` compatibility relation, and, where it could derive them, the per-candidate
machinery that stands in for both (`division_space` and `residency_edges`). `SAFamily.encode`
turns the list into an `AnnealModel`, one `AnnealNode` of plain data per buffer, and `solve`
anneals it and returns a `Solution` with one `NodeDecision` per buffer, the solve's stats, the
companion term it adds outside the cost expression (`off_expression_ns`) and the score it
minimized (`score_ns`). `write_decisions` writes each decision's `chosen_division`, `address` and
`spill_reason` onto its buffer, and the allocator's read-back puts the plan on the optimization
graph, as it does for the CP-SAT family.

It runs as a **pre-scheduling pass**: `V.graph` is live but
`V.graph.scheduler` is still `None`, so fusion has not happened yet. Anything the engine wants to
know about the kernels its decisions will land in has to be *estimated* from the ordered
operation list (see [Bundles](#bundles-are-estimates)).

The buffers, the hardware's LX capacity and alignment, and the seed are the engine's whole
interface; `solve` ignores its `SolveSettings`. Two search
parameters are config knobs, `sa_coopt_restarts` and `sa_coopt_steps_per_buffer` (see
[The search](#the-search)); the rest are module constants in `sa_family.py`.

## The search

The state is the pair `(pi, W)`: the layout permutation `pi`, held in a composed
`NativePermutationLayoutSolver` packer, and the division vector `W`, one `DivisionConfig` per
buffer. A config is a division as a *value* — the `CoreDivisionAndTiling` itself, a canonical
hashable key identifying the choice it makes, and the menu position it came from, if any. The
seed is every buffer at its first candidate with `pi` from a FirstFit pass. One geometric cool runs
`min(sn, 50000)` steps at fixed proposal weights, where `n` counts the buffers that carry a division
decision and `s` is `config.sa_coopt_steps_per_buffer` (default 100, env
`SPYRE_SA_COOPT_STEPS_PER_BUFFER`).

A solve runs `config.sa_coopt_restarts` such cools (default 8, env `SPYRE_SA_COOPT_RESTARTS`), in
parallel where it can (see [Parallel restarts](#parallel-restarts)). Restart `k` draws from seed `_SEED + k` and starts from its own copy of the same seed
state, which is built once. Each restart ends with a greedy descent from the best state it saw, and
the solve writes back the restart with the lowest `(score, seed)`, so a tie goes to the lowest seed.
The result is never worse than the seed state.

The restarts share only the per-buffer memo caches, and those return the same value whichever
restart fills them. So restart `k` is exactly the one-restart solve with `_SEED` set to `_SEED + k`,
and adding restarts never makes the result worse. Each restart costs the whole step budget, so in
sequence the solve takes about `sa_coopt_restarts` times as long. The solver records every
restart's seed, score and step count, the winner, the processes the restarts ran in (`workers`,
1 in sequence) and how many of those forked children failed (`failed_workers`), in
`last_solve_stats`, and logs the best score and its spread over the restarts at info level.

### Parallel restarts

With `config.sa_coopt_parallel` (default on, env `SPYRE_SA_COOPT_PARALLEL`), the restarts run in
`w = min(sa_coopt_restarts, config.get_rank_cpu_count())` forked child processes. Child `j` runs
seeds `j, j + w, ...` in sequence. Each child sends back, for each of its restarts, the best state
in a compact form: the score, the permutation, the addresses, one division per buffer (a menu
position, or the generated `CoreDivisionAndTiling` itself), the relayout copies switched on, and
the eligibility it tracked. The parent rebuilds only the winner. It maps each division back to its
config, builds the packer from the permutation, and raises if the rebuilt state places or scores
differently from what the child reported. It installs the tracked eligibility as sent, so the
recount the write-back starts with still checks the child's tracking.

The restarts run in sequence instead when there is one restart, when `sa_coopt_parallel` is off,
when `get_rank_cpu_count()` is 1, or where `os.fork` does not exist.

The pool forks with `os.fork` directly, for two reasons:

* The solver state cannot be pickled, so `spawn` cannot send it to a child. It holds live Inductor
  operations that the memo caches read during the anneal, and the objective is a
  `sympy.lambdify` closure.
* `multiprocessing` refuses to start children from a daemonic process, and its pools start their
  workers that way. vLLM runs each tensor-parallel rank, and so `torch.compile`, in a daemonic
  worker process. A plain fork is not subject to that rule.

Threads would not help: the step loop is Python around the native packer and holds the GIL. A child
runs only Python, sympy and the native packer: no torch op, OpenMP pool or device call. It first
freezes the objects it inherited (`gc.freeze`), so its garbage collections never touch them and copy
the parent's heap. It always ends in `os._exit`, and on Linux it asks the kernel to kill it if the
parent dies. The parent defers its Python signal handlers while it forks a child and records its
pid, and while it reaps one, so an interrupt cannot leave a child it does not know about.

The result does not depend on the number of workers. Restart `k` is the same anneal in whichever
process it runs, and the winner is still the lowest `(score, seed)`. A child that fails (the fork
is refused, it exits non-zero or by a signal, or it sends a truncated payload) costs only time:
the parent logs a warning once per process and runs that child's seeds again itself. A bug in the
anneal then raises in the parent with its own exception and traceback.

A child that hangs fails the same way. The parent reads every child's pipe as its data arrives, and
kills a child that runs past its deadline: `sa_coopt_parallel_timeout_seconds` after the fork
(default 600, env `SPYRE_SA_COOPT_PARALLEL_TIMEOUT_SECONDS`; non-positive disables it), or, once
the first child has finished, `_STRAGGLER_FACTOR` (4) times as long as that child took for the same
number of seeds, and never sooner than `_STRAGGLER_FLOOR_S` (10 s). Anneals of one graph take
about as long as each other, so only a hung or starved child gets that far. The likeliest hang is
a lock another thread of the parent held at the fork, which the child would wait on forever; the
deadline turns it into a warning and some lost time.

`get_rank_cpu_count()` is `SPYRE_NUM_CPUS` when it is set: that is already this process's budget.
Otherwise it is `get_cpu_count()`, the cgroup CPU quota or else the host's physical cores, capped by
the CPUs the affinity mask allows, divided by the ranks on this host (`LOCAL_WORLD_SIZE`, else the
process group's size). With tensor parallelism every rank on a host solves at once, so each forks
for its share of the CPUs only.

The descent (`_quench`) exists because the cool cannot resolve small differences.
Its temperature starts at the size of a typical move and ends ten thousand times lower, which on a graph with a residency worth winning is still tens of nanoseconds.
A difference far below that, such as the allocator's idle-core tie-break of under a nanosecond per op, is accepted in either direction with near equal odds, so the best state seen holds it at an arbitrary value.
The descent tries each op's one-step flips, takes any that lowers the score, and stops when none does or after as many tries as the cool had steps.
It settles what one op's own division can improve, and leaves a gain that needs two ops to move together to the cool.
On four hf-adapters models it takes 0.8% to 2.0% of the anneal's time.

### Where the candidates come from

Each buffer gets a `_DivisionSource`, and the engine asks nothing else: the seed, the divisions one
step away (`neighbours`, what a flip proposes), and a splitting division to flood from
(`anchor`, what a recolor proposes). A buffer whose producing op has an `OpSplitSpace` *generates*
those (`_GeneratedDivisions`); the rest read the enumerated menu (`_MenuDivisions`). Each
producer→consumer edge likewise gets an `_EdgeRelation`, which the residency gate and the recolor
flood ask: computed per candidate off the buffer's geometry where both ends generate
(`_ViewRelation`, which inverts the per-core view to construct the other end's division), and the
`cd_parent_matches` table projected onto choices otherwise (`_TableRelation`). Two things are still
keyed by menu position: the `chosen_division` written back, and the relayout candidates and their
prices (see [LX relayouts](#lx-relayouts)). A generated division finds its position by its key; one
the menu does not carry is unpriced for a relayout, and is appended to the menu by `write_decisions` (`NodeDecision.appended_division`),
which is the path a tiled division always takes, since the enumeration carries no tilings.

### The coarse tiling rides on the same candidate

`CoreDivisionAndTiling.tiling` is a `TileSpec`, and `OpSplitSpace` chooses it jointly with the
splits. It has to be joint: tiling rewrites index expressions and `splits_by_index_coeff` keys the
output splits by each symbol's coefficient in the write index, so a `CoreDivisionAndTiling`
carried across tilings is uninterpretable rather than merely illegal. The tiling half of the space is `TilingSpace`
(`wsr/enumerate_tilings.py`), whose predicates `enumerate_tile_options` is the cross product over.

The space is **ragged**. Each tiling is judged in its own per-tile frame, the context
`work_division_context_for_op(op, max_cores, tiling)` builds, as the CP-SAT menu is. A tile level
cuts its axis's extent, so a core split of that axis must divide the smaller extent; it cuts the
per-core span too, so `MAX_SPAN_BYTES` can admit a split map the untiled op cannot take. Each frame
also computes its own span floors (`span_floors`), so a tiling that shrinks a span lowers them. The
per-axis domains are therefore not nested: under a count that divides its axis, a divisor of the
per-tile extent divides the whole one, but a per-tile domain can hold a factor below the untiled
floor. Every move draws an axis's factors from the domain of the tiling at hand
(`OpSplitSpace.factor_domains_at`): the flip, the recolor anchor and the view inverse alike. The
joint verdict is not nested either, so whatever falls back from a tiled config to its untiled twin
checks the twin, as the recolor anchor does.

So a tiling can pair with smaller splits than the untiled op can take. An op that fits at no split
untiled is still tiled, if at all, by the opt-in span-overflow pass before the search, and an op
already tiled is offered no tiling. This search still only finds tilings that pay through LX
residency.

That payoff is not a derate. Every tiling-sensitive derate in the cost model is bounded by 1.0, and
the objective's `_COST_PARAMS` pins them at 1.0 besides, so none can rank a tiling above not
tiling. What a tiling does is divide `_per_core_size` by `output_tile_count` as well as
`output_partition`, which can bring a buffer under `_eligible`'s capacity gate and be repaid in the
HBM traffic residency then frees. A count that does not divide its axis (#741) has tiles of
`ceil(extent / count)`, so its footprint is the tile the allocator predicts
(`CoreDivisionBuffer.tile_sizes`) over `output_partition`. The padding its last tile computes is
priced through `sym_paddings`: output traffic always, compute for a pointwise op only. The companion
charge moves the padded full buffer (`CoreDivisionBuffer.padded_size`), while an outside consumer
reads only its own extent of it. Such a count is offered only where every read advancing along the
axis already holds the padding, never to a matmul (whose MACs the padding does not yet scale), and
never to relieve a span: the span check judges it by the untiled op.

The tiling half is attached only where `CoOptimizingAllocator._solver_chooses_tilings` holds: a
solver that both `generates_divisions()` and `chooses_tilings()` (this engine), and
`config.auto_coarse_tiling` (off by default; see its comment).

Four move types:

* **reorder** (weight 1.0) — a best-first reinsertion sweep. Lift one buffer out, probe every
  legal reinsertion position, and try them in descending packer-`quality()` order, accepting the
  first that clears the Metropolis test. Ranking by the `quality()` proxy rather than the true
  objective is deliberate: it costs O(1) per position, and it breaks ties among the many
  score-identical positions that a permutation move usually offers. Its weight drops to 0 while
  every eligible buffer is resident — `pi` only decides which eligible buffers win LX, so with all
  of them already in, only a structural move can still pay.
* **flip** (weight 0.3) — one step from the drawn buffer's division: a single axis's split factor,
  *or* one coarse tile level, never both. A division step is the drawn buffer's alone. A tiling step
  moves a **boundary**: `_retile_boundary` re-specs the drawn op's run from it to one end, truncated
  at the first op that refuses the spec. Runs are the groups `derive_tiling_groups` forms, measured
  over `CoreDivisionBuffer.op_position`. Tile levels are concatenated onto the neighbour list, not
  weighted against it (`OpSplitSpace.neighbours`).

* **recolor** (weight 0.1) — draw a splitting anchor division, flood the residency relation
  bidirectionally from it, and recolor everything it reaches.

  This is the search's **long-range** move: an op's legal divisions are not connected by
  one-axis moves (the core budget blocks a factor going up, a span floor blocks it coming down), so
  its anchor is drawn from the whole space. A generated anchor draws its tiling first, and the flood
  carries that tiling to each op that can take it: a coarse tiling group is a run of consecutive ops
  on one loop nest, each reading the others tile by tile (`coarse_tiling.TileReads`), so the flood
  is what forms one.

  The flood reaches producers and consumers, not a contiguous run, so
  `_trim_tilings_to_anchor_run` strips the `TileSpec` from every op outside the anchor's run and
  leaves its splits alone. Flip moves a boundary; recolor repaints a region.

* **relayout** (weight 0.1) — switch one relayout copy on or off, together with the divisions it
  needs to pay. Offered only on a graph with relayout copies and a cost objective; see
  [LX relayouts](#lx-relayouts).

The structural moves (flip, recolor and relayout) carry a short cold layout burst, so `pi` has
adapted to the new footprints before the compound move is judged as a unit by one Metropolis test.
The burst stops early for the same reason reorder does — as soon as every eligible buffer is
resident.

Once no move applies at all (every eligible buffer resident and no structural move
available), nothing can change the state again, so the cool ends there rather than spending its
remaining budget.

A solve is **bit-for-bit reproducible**. Each restart's RNG is seeded, every domain it draws from
is index-ordered, and the score is an integer fixed-point quantity, so there is no float
accumulation to reorder. The seed set is fixed by `_SEED` and `sa_coopt_restarts`, and the winner
is chosen by `(score, seed)`, so the best of them is reproducible too.

:::{warning}
Reproducible is not stable: the trajectory is chaotic, so compare two revisions over several base
seeds (`_SEED`), never one. A multi-restart solve is itself a best-of over seeds, but it compares
two revisions only once each.
:::

### What the tiling costs, as an objective symbol

`CoreDivisionBuffer.sym_tile_counts` declares one symbol per tileable axis, keyed
`(host_dim, is_reduction)`. This engine's menu lists no tiling, so its keys are every output dim the
buffer's division space may tile, and the annealer binds each through the chosen config's
`TileSpec.count_for`, 1 for an axis it leaves untiled. `optimizer.cost_inputs.extract_menu_op_features`
resolves each axis to the op's loop variable and hands the symbols to the extractor as a candidate
tiling (`dump_cost_model._candidate_tiling`). `tiles_output_dim` is then a condition over them, and
every branch on it a `Piecewise` (`cost_model._select`). With the derates pinned and the loop
re-read not double-counted (`_COST_PARAMS`), depth reaches the price mainly through the
`loop_factor` of each operand the loop re-reads.

### Residency across a tiling boundary

A coarse-tiled op reading a buffer produced outside its run reads it at an address that advances
per tile, which an LX address cannot: `_read_across_a_tiling_boundary` refuses that buffer LX.
Nothing gives that residency back yet; a tile-local staging copy, placed by the anneal, could.

### LX relayouts

The allocator hands the engine one `RelayoutCopyBuffer` per relayout group, as it does CP-SAT, and the objective carries each copy's `RelayoutCharge` price term.
A copy is the LX destination of one (source, destination view) shuffle, and its residency is the decision that the shuffle fires.
A candidate is keyed by the (source, consumer) pair of menu positions, and the consumer's division fixes the view it reads, so on a given edge the divisions alone name the copy that serves it.

The coupling CP-SAT states as constraints splits in two here.
The half that depends only on divisions is eligibility.
A source's child gate relaxes from "every child compatible" to "compatible, or a copy serves this pair and could hold it".
A copy is eligible only while some consumer it can serve does not match its source, and only while its source is eligible, which keeps the predicate consistent, so `_all_eligible_resident` stays exact.
The half that depends on placement is the packer's outcome: under capacity pressure it can place a source and spill the copy a consumer must read it through, or the reverse.
`_resident_addresses` enforces it after packing by removing, never adding: a placed source a consumer cannot read is dropped, then every copy whose source is not resident.
That is already a fixpoint, since dropping a source orphans only its own copies.
A dropped buffer's range still pushed others out while the packer ran, which teaching the packer the coupling would avoid.
It has not been needed: on the decode (ctx 512 and 2048) and prefill (128 and 512) attention graphs no final plan drops anything, and only the search's intermediate states do (21% of them on prefill 512), which the score prices.
The solution logs any drop at debug level (`_log_coupling_drops`), the signal to look for before changing the packer.
The score, the dump and the solution all read that resident set, and the solution records each relayout read in `NodeDecision.relayouts`, which `write_decisions` puts in `chosen_relayouts`, as CP-SAT does.
The eligibility that resident set rests on is kept incrementally: each move updates only the buffers it can change, and the cleanup reads only the eligible copies.
So before deciding anything, the solution recounts eligibility from scratch and raises if the tracked state disagrees (`_check_tracked_eligibility`), and raises if a resident source has a mismatched consumer with no resident copy to read it through.
Both are explicit raises, not asserts: either failure would commit a consumer reading LX in the wrong layout, and `python -O` strips an assert.
A randomized test drives every move, keeping or restoring each at random, and checks the tracking after every step against a recount, the coupling read off the graph, and the objective evaluated directly.

Residency cannot decide a shuffle on its own.
The packer places every eligible buffer that fits, which is right for a buffer whose residency only saves traffic and wrong for a copy, whose residency costs its price.
So each copy carries an on/off bit, part of the state and of every snapshot, and every copy starts off, so the seed is the plan without relayouts.
The `relayout` move draws a copy uniformly among the ones that could ever be resident: a copy that does not fit, or whose source is pinned out of LX, is never offered.
It switches a copy that is on off.
It switches a copy that is off on together with one of its candidates' divisions, for the source and for every consumer the group can serve from it.
Switching it on alone would pay only when the divisions already sat on one of its few priced pairs, so each half of the change would be worth nothing to the score on its own.
Among the copy's source divisions, it draws from those that move the fewest buffers another eligible copy is priced for (one that is on but whose source is ineligible for another reason delivers nothing, so it anchors nothing), so a chain of relayouts (a buffer that is the consumer of one copy and the source of the next) does not lose one link for every link it gains.

Every structural move also buys the seams it opened (`_seam_copies`): each edge out of a reassigned buffer, or into it from a parent, that no longer matches and whose new pair names a copy gets that copy switched on in the same step.
Only those edges: an edge from a parent to a sibling of a reassigned buffer keeps its pair of divisions, so a copy the search switched off there stays off.
The divisions, the copies and the packer's eligibility all change in one re-place, so a move pays for one re-place however many seams it opens.
A recolor's flood stops at every edge with no compatible pair, and those seams are exactly where a relayout can stand, so a region and the relayouts at its boundary are judged as one move.
On the prefill attention graphs this is what reaches CP-SAT's plans, which recolor a region and relay out into it.

A seam is a choice between two plans for its edge: the copy on and its price paid, or the copy off and its source spilled.
So a move that bought seams is scored both ways after its burst, and keeps the seams only if they score no worse (`_settle`).
Bought blind, every move would be scored with its copies on, and a move whose own gain beats the spill but not the shuffle would be rejected.
A per-copy price test cannot replace this: two copies of one source can each cost less than its spill and together cost more.
The second score costs one re-place on the moves that open a seam; a move that opens none, which is every move on a graph without copies, is unchanged.

The memory-only fallback has no price for a shuffle, so under it every copy stays off: the move is not offered and no seam is bought.
A relayout copy carries no division decision, so it buys the search no steps.
Nor does a copy that is off take layout moves, or a place in the seed order.
It is transparent to the packer, so no address depends on where it sits in `pi`, and a graph has many times more copies than buffers.
So the seed's FirstFit pass treats every copy as pinned, which sorts the copies after the buffers and orders the buffers as the solve without copies does.
The rotate and reinsertion moves draw over the buffers and the eligible copies only (`_draw_layout_buffer`), the native packer giving a buffer's position in O(1), and the reinsertion sweep stops after the last such occupant.
Drawn over every occupant, most layout moves went to copies that were off, and on the decode attention graphs with relayout prices raised tenfold the search ended 1-7% worse than the solve without relayouts, with no copy fired.
Its price term is summed directly over the resident copies rather than compiled into the score function, since a graph can carry thousands of copies and each is zero while the copy is off.

## The apply round

`apply_plan` applies the chosen `TileSpec`s before it commits the divisions, so the ownership
is built against the already-tiled op, the same apply the CP-SAT solve uses. It then checks that
each resident tiled op's applied per-core footprint fits the one it was placed at, and restates
each tiled op's splits on the symbols its tile iterates, refusing with `Unsupported` only a split
above 1 on an axis the tiling squeezed away; a copy-out takes the division of the op it drains.
The anneal's placement stands, and the companion buffers the apply mints stay in HBM.
A refusal from the apply raises: it is a defect in `OpSplitSpace.admits`, not a graph to route
around.

## The objective

**`cost_expr`** is `CoOptimizingAllocator._solve`'s symbolic prediction for the whole graph —
`sympy.sympify(predict_by_bundle(graph.operations, op_features, params=_COST_PARAMS))`, built from
every buffer's own `sym_is_lx`/`sym_core_divs` (the same symbols the CP-SAT engine's cost
expression is built from). `encode` carries it and `solve` compiles it once, per
solve, into a fast `(chosen, resident) -> fixed-point ns` callable (`_build_score_fn`): every free
symbol in the expression maps back to a getter built off THESE buffers — an argument's residency
from whether its owning buffer's name is in `resident`, a split symbol's value from the config
`chosen[idx]` itself. The compiled formula is evaluated fresh every step; unlike the
`BundleCostObjective` it replaced, there is no incremental per-bundle memoization or dirty
tracking, and so nothing to invalidate on a rejected move.

**Memory-only** is the fallback, taken when `cost_expr` is `None` (the normal case for anything
driving serialized captures, including the tests) or when it can't be compiled here — an
unrecognized free symbol (e.g. a dynamic-shape symbol the allocator's build left in), or a
construction error `_build_score_fn` catches. It counts the HBM traffic a spill adds over
residency, converted once to fixed-point microseconds. Being *differential*, a resident buffer
contributes exactly zero and only spilled buffers are summed. Its weakness is why the cost model
replaced it: a core division only matters through what it lets fit, so on a graph where
everything fits, every division scores the same and the search has nothing to optimize. The
engine logs which objective it took.

:::{warning}
Building `cost_expr` symbolically shares a real limitation with the CP-SAT path: a few cost-model
code paths (`_is_broadcast_op`, `_transport_kind`, and the standalone-reduction/loop-reread rows)
decide their branch by reading `ArgTraffic.mem`, which raises on a symbolic `is_lx` — so any op
whose special bandwidth rate depends on residency (a broadcast, `cat0`/`cat1`, `transpose_outer`,
or a `sumcol`-style reduction) either drops that rate silently or, if the read raises, sinks the
whole expression back to the memory-only fallback. There is no per-bundle escape hatch for this
the way `BundleCostObjective`'s concrete `predict_ops` calls had.
:::

**Companion traffic** is added to whichever of the two runs, at the HBM rate: the HBM reads and
writes of the full-extent buffer the apply mints for a tiled op whose output escapes its group. It
rides outside `cost_expr` because `op_features` is extracted from the untiled graph: the tile-count
symbols price the loop over each op, but that buffer exists only once the apply has run; see
`_companion_bytes`.

:::{warning}
The cost objective's plans are cheaper **by the cost model's own reckoning**. No device time has
been measured.
:::

## Bundles are estimates

The cost model scores one fused kernel at a time, and bundle membership changes the answer —
external inputs are deduplicated across a bundle, the pointwise arity derate counts its ops, the
underfill derate takes its worst tile. The co-optimizer cannot ask for the real grouping, because
fusion is decided two stages later. `fusion.estimate_bundles` reproduces the rule from the
operation list instead, sharing `group_contiguous_fusable` with the real pass so the two can only
diverge on the predicate.

:::{warning}
The estimate's accuracy has been checked against real fusion on **one** softmax graph, where the
bundle count, run structure and boundary placement were right and membership under-counted by a
node scheduling introduces later. If the real grouping splits differently, the search is
optimizing a cost that is not the cost that gets compiled. Validating the estimate across a
corpus would be valuable.
:::

## The packer

The SA co-optimizer places buffers with `NativePermutationLayoutSolver`
(`torch_spyre/csrc/perm_layout_native.cpp`), the only packer that ships. A *permutation* is an
allocation order; the packer places each buffer on top of the earlier-placed buffers it overlaps in
time (with in-place reuse) and re-places under `swap`/`rotate`/`resize`/`set_eligible`. Its
from-scratch counterpart, `ReferencePermutationBasedLayoutSolver`, lives in
`tests/inductor/reference_perm_layout.py` and is a test oracle only. First fit and best fit
(`firstfit_bestfit_solver.py`) lay out the seed permutation that primes the search.

**Native packer.** The packer is C++ only. A Python implementation was the original one and
served as the canonical spec until the C++ port took over as the default; it was measured at
roughly 14× slower end-to-end on mid-sized problems at representative capacity (see
[Native packer performance](native_packer_performance.md)) and has since been removed. Because the
`_C` extension is required for torch-spyre to function at all, a missing native packer means a
stale or incomplete build and raises rather than falling back.

**Validation philosophy:** every operation is checked against the from-scratch reference oracle in
`tests/inductor/reference_perm_layout.py` — randomized *differential* tests, a gated *stress* suite
(`TORCH_SPYRE_STRESS_SCRATCHPAD=1`, tens of thousands of seeds), and in places *exhaustive*
enumeration of all small configurations. This is what makes the subtle in-place edge cases
trustworthy. The oracle is deliberately the naive placer: it is slow, but its correctness is
meant to be evident from reading it.

**Key invariants that recur:** lifetimes are half-open; per column, address order equals permutation
order (weakly — ties only for in-place reuse); at most two buffers share one address at one tick
(in-place legality caps it); and an in-place pair overlaps at exactly one "transition" tick.

## How it works

### The placement engine

`NativePermutationLayoutSolver` is the placement engine. Given an allocation order (a permutation of
buffer indices), it places each buffer at `align_up(max top of the earlier-placed buffers it overlaps
in time)`, with an in-place child allowed to reuse a parent's slot. A buffer that would cross the
capacity line is *evicted* — its address is `None`, and eviction is upward-closed, so anything that
would rest on it is evicted too. `quality()` — the use-weighted total size of buffers that fit under
capacity — is maintained as a running sum and read in O(1).

Placement is a pure function of (permutation, sizes, eligibility, lifetimes), so every mutating
operation simply re-places every buffer in permutation order. What makes that affordable is the
static data computed once in the constructor and shared by reference with every `copy()`: the
per-buffer time-overlap sets (so a buffer's candidates are a filter over its overlaps rather than a
scan of all earlier buffers), the sparse in-place-partner sets (so placement never probes an
unrelated candidate for an in-place relationship), and the lifetime-interval decomposition.

Two things ride on that interval decomposition. A buffer with no in-place partner reads its floor
straight off a per-interval running maximum instead of gathering candidates at all. And the placement
loop carries a **saturation early-stop**: an interval is *done* once it already holds an evicted
buffer or every buffer alive on it has been placed, and once all intervals are done every remaining
buffer must rest (transitively) on an evicted one, so the tail is bulk-evicted. The early-stop is
result-identical to running the loop out; it only changes the work.

The mutators short-circuit where the re-place provably cannot change anything: a `swap` of two
buffers that do not overlap in time, or where either is ineligible (routed to HBM and so outside the
stacking order), moves no address and returns a zero delta after updating the order alone. `rotate`
does the same for an ineligible buffer.

None of this changes the asymptotics: both the packer and the naive placer are quadratic in the
worst case, and the shortcuts buy constants — which is the whole of the win, and enough of it that
porting the genuinely sub-quadratic algorithm the original Python packer used was judged not worth
the roughly 2.5× more C++ it would take (see
[Native packer performance](native_packer_performance.md)).

`ReferencePermutationBasedLayoutSolver` in `tests/inductor/reference_perm_layout.py` is the
obviously-correct counterpart: it scans all earlier-placed overlapping buffers for each placement and
takes none of the shortcuts above. It ships nowhere; it is the differential-test oracle and a
readable reference spec of the placement semantics.

### `rotate`

`rotate(i, j)` takes one permutation entry out and reinserts it at another position. The permutation
and its inverse are edited in one pass and the layout is re-placed, so the cost is independent of
`|i − j|` — which is what the annealing search's long reinsertion moves need.

## Test fixtures

`tests/inductor/cooptimization_captures.json` holds captured solver inputs (candidate menus,
`cd_parent_matches`, placement and cost fields) plus the reference solution, for the
shape-invariant guarantees — output contract, geometric validity, `>=` baseline, determinism.
`cooptimization_captures_large.json` holds 25–100 buffer graphs for the same guarantees at scale,
opt-in via `SA_COOPT_LARGE_CAPTURES=1` because they are slow.

`cost_expr` needs features as well, so building or checking one against the captured corpus needs
`cooptimization_op_features.json` alongside the buffer captures above. The two must come from the
same compile: every Inductor graph names its buffers `buf0..`, so names collide across unrelated
graphs without lining up. Regenerating it requires a Spyre machine, since the feature extractor
reads live Inductor IR.

One contract is worth stating because it was wrong for a while. The allocator sets
`parents = info["op_inputs"]` without intersecting the solver's buffer set, so an op's graph
inputs, constants and extern outputs appear there. The solver **skips** parents it does not own
rather than asserting on them — a buffer the solver does not own is never LX-resident, so the
edge has nothing to gate. Clone-eligible graph inputs are unaffected: those *are* solver buffers
and resolve normally.

## Open work

1. **Validate against device time.** Every score is the cost model's own prediction.
2. **Validate `estimate_bundles` across a corpus**, not one graph.

## Related documents

* [Scratchpad Planning](scratchpad_planning.md) — the allocator, the other solvers, and the
  co-optimization concept
* [Work Division Planning](work_division_planning.md) — where the candidate core divisions come
  from
