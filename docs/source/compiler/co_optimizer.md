# The co-optimizer

This page is the map of **why** torch-spyre co-optimizes several compiler decisions together
instead of solving each one separately, **how** that joint search works in general, and
**which** decisions it currently covers. For the full detail on any one piece, follow the links
into [Scratchpad Planning](scratchpad_planning.md), [Work Division Planning](work_division_planning.md),
[Joint core-division + LX placement](sa_co_optimization.md), and
[Analytical Cost Model](cost_model.md).

**Quick navigation:**

- [Why a co-optimizer](#why-a-co-optimizer)
- [How it works in general](#how-it-works-in-general)
- [What gets co-optimized today](#what-gets-co-optimized-today)
  - [LX placement and work division](#a-lx-placement-and-work-division)
  - [LX placement, work division, and coarse tiling](#b-lx-placement-work-division-and-coarse-tiling)
- [Cost model](#cost-model)
- [Open questions](#open-questions)
- [Related documents](#related-documents)

## Why a co-optimizer

In the `torch-spyre` compiler pipeline, work division runs before LX planning, and its
objective is simply to pick the best parallelization scheme for each op *individually*. But
consider a simplified program with two memory-bound pointwise ops in a chain: because scratchpad
is private per core, the key performance optimization is making sure op1's output is already
exactly where op2 needs it on each core's own scratchpad — not moved there after the fact,
whether through an HBM round trip or an explicit relayout copy between cores, since both are
real options but neither is free. That means the data core 0 holds in its scratchpad after op1
must be exactly what core 0 needs for op2. An awkward work division breaks this: if op1 splits
along rows and op2 along columns, the data op2 needs on a given core was never produced on
that core, and moving it there is the extra runtime cost this section is about.

Solving work division and LX placement one at a time, freezing the earlier choice before the
later pass runs, leaves exactly this interaction on the table: either compute utilization is
sacrificed for memory locality, or memory locality is sacrificed and HBM traffic balloons. In
either case, joint assignments that *reconcile* several ops onto one shared division — one
that keeps everyone's compute shape good **and** keeps the shared buffer resident — are missed
simply because the earlier pass already committed. The co-optimizer exists to search that
combined space instead of two disjoint ones.

### A simplified example of core division choices on buffer residency

Take `X - X.max(dim=0)`, a 2-op chain (`max(dim=0)` into `sub`, with input `X` feeding both).
Two cores will be used for each op, with a pre-determined work division setting for each. For
example, an input buffer of shape `M x N` with `max` set to split by columns has core0 read and
process the first half of the buffer (`M x N/2`) while core1 handles the other half. If the
columns each core needs are already pinned on that core's scratchpad, the op can read directly
from LX and process successfully. The resulting row vector is written to LX or HBM; assume the
ideal case where it resides on LX. Note that core0's scratchpad then only has half of that row,
as shown in box 1 in the figure below.

If the subsequent `sub` is unfortunately set to process by rows, each core needs the *entire*
row vector of `buf1` to perform the operation — the half row `max` left on LX is not sufficient
for each core to proceed. At compile time, `torch-spyre` recognizes the problem and tries to
remedy it. Without the co-optimizer, work division decisions are considered fixed during
scratchpad planning, so the only option at this stage is to force `max` to write to HBM instead
of LX, as shown in box 2a in the figure. Because every core can read from HBM and fetch the
entire row of `buf1`, `sub` can execute correctly and write its output to HBM (or LX — a
decision that will be made similarly when planning for the next op).

HBM read/write is more expensive than LX, so a better option is for `sub` to process by columns
instead, as shown in box 2b in the figure. More generally: work division decisions for each op
should stay consistent with prior ops' decisions when possible, so the total HBM cost is
minimized. Hence the need for co-optimization.

:::{figure} ../_static/images/lx/co-optimization-v2.svg
:alt: A 2-op chain (max then sub) and the LX scratchpad's occupancy at each step; choosing sub's division to match max's keeps every buffer pinned, choosing a mismatched division spills some of them to HBM
:width: 700px
:align: center
:::

## How it works in general

In a nutshell, the co-optimizer relies on a cost model to estimate the overall compute cost and
communication cost of a given set of work division choices. Matmul compute is the only op type
with its own compute-roofline term — a dependent fused reduction riding in the same bundle as a
matmul gets a smaller additive correction — while every other op is treated as pure memory
traffic. The data-transfer time is estimated by where each buffer lives (HBM or LX), using known
or measured bandwidth for the target hardware. Rather than committing to one work division per
op up front, it evaluates several combinations together and prices the communication cost that
each one implies, then commits only the winning combination at the end of the search. A few
different solver backends can drive this search; the sections below cover each in detail, and
[Cost model](#cost-model) covers the model itself — how it plugs into the solvers, how to
inspect it, and how to recalibrate it.

The co-optimizer runs inside the `optimize` pass
(`torch_spyre/_inductor/optimizer/optimizer.py`), gated by `config.co_optimizing_lx_planning`
(env `CO_OPTIMIZING_LX_PLANNING`, **on by default**) and selected via `config.layout_solver`;
`configured_solver` (`optimizer/solver/solver_type.py`) turns the two into a `SolverType`.
Under it, work division pins no division: it marks each op it would divide (`divide_later`),
and the `Builder` builds the graph's nodes with every legal division on each op's menu. The
graph is then `under_constrained`, and the solver family's solve
(`plan_layout_and_core_divisions`) decides residency, address and division together; a graph
with nothing open, such as an empty one, is not solved. `apply_plan` then commits the chosen
divisions, and the division work division would have given to every op the solve left
undivided. `optimize` is a pre-scheduling pass: `V.graph` is live but `V.graph.scheduler` is still `None`, so
fusion hasn't happened yet. The cost model therefore can't read a kernel's real fused grouping
off the scheduler — it has to *estimate* one from the flat, ordered operation list instead.
Without `co_optimizing_lx_planning`, each solver can still be selected on its own, but then it
only *places* buffers against divisions some earlier pass already fixed — it never searches
divisions itself. `"cpsat"` and `"simulated_annealing"` then solve the same graph with a
one-entry division menu per buffer; `"firstfit"` and `"bestfit"` are greedy routines
(`torch_spyre/_inductor/optimizer/solver/greedy.py`) that pin every buffer's residency and address,
so the graph is never `under_constrained` and nothing is solved.

`layout_solver`'s options are `"cpsat"`, `"simulated_annealing"`, `"firstfit"`, and
`"bestfit"`, but only `"simulated_annealing"`, and `"cpsat"` *with `ortools` installed*, are
natively core-division-capable and reach a purpose-built joint solver directly.
`configured_solver` rejects every other combination with a `ValueError` naming the
supported solvers; set `co_optimizing_lx_planning=False` to use placement-only solving
instead. When a solve fails with any `SolveError` other than `InfeasiblePlan`,
the optimizer plans the graph again with `SAFamily` (`replan`; see
[A solve with no plan](scratchpad_planning.md#a-solve-with-no-plan)).

### The production solvers

Two solver backends implement the joint search at scale, differing in paradigm but sharing
the same inputs and the same cost model:

- **`OrToolsFamily`** (`config.layout_solver = "cpsat"`, the default) models the problem as
  one global constraint-satisfaction model via Google OR-Tools CP-SAT. Core-division candidates
  (and, with `config.auto_coarse_tiling`, tiling candidates) are decision variables, placement is a 2D no-overlap
  packing — each resident buffer an optional `[lifetime] × [address, address+size)` rectangle —
  and producer/consumer slicing-match constraints tie divisions together across edges. CP-SAT
  searches exactly, minimizing the symbolic `cost_expr` below — predicted runtime, not HBM
  traffic alone — and falls back to a lexicographic traffic-first ladder when no usable
  expression reaches it (see
  [OrToolsFamily](scratchpad_planning.md#ortoolsfamily) for both objectives).
- **`SAFamily`** (`config.layout_solver = "simulated_annealing"` with
  `co_optimizing_lx_planning`) anneals a single joint state heuristically. The state is the pair
  `(pi, W)`: the LX layout permutation `pi` (packed by the C++ `NativePermutationLayoutSolver`)
  and the division vector `W`, one candidate-menu index per buffer. It seeds every buffer at
  menu index 0 with a first-fit placement (`first_fit` from `firstfit_bestfit_solver.py`), then runs one geometric cool, a capped number of
  steps per buffer, using three move types — **reorder** (re-place a buffer in `pi`,
  weight 0.5), **flip** (change one buffer's division, or move a coarse-tiling boundary, weight
  0.3), and **recolor** (flood a coordinated division change across a connected region via the
  edges' `division_pairs` compatibility relation, weight 0.2) — and returns the best state seen, so
  the result is never worse than the seed. See [Joint core-division + LX placement](sa_co_optimization.md) for the
  full mechanics.

### Co-optimizer will honor `spyre_hint` for work divisions

A resolved `spyre_hint(work_div=...)` is still honored under the co-optimizer, not overridden
by the joint search. `optimizer/divisions.py` pins a hinted op to the division work division gives it
(dividing it first, `decide_division`, when work division was left to the solve), so its
candidate-division list holds that one division *before* either solver runs — the hint acts
upstream of the search, not as a rule the search itself has to learn or respect. Everything else in the graph stays
co-optimized as usual; only that one op loses its freedom.

This also means the cost formula itself has no notion of a `spyre_hint` and never
special-cases one: the formula isn't biased toward the hint, the search just has nothing left
to search over for that buffer.

This holds for every hint that reaches the co-optimizer, including hints inside a
`for_each_tile` body, which are recovered across the scan-to-`while_loop` retrace (`#5057`).

Confirmed empirically, not just read in code: a pilot sweep's `bmm_wd` row requesting
`WD_B=1 WD_K=1 WD_M=8 WD_N=4` produced a compiled kernel whose dumped `MODEL FEATS` carry
exactly that split, unperturbed.

### Symbolic cost formula

Both production solvers are driven by a *single* cost expression (`cost_expr`), built once, up
front, by the graph's hardware cost function (`graph.hardware.cost`, `spyre_v1_cost` in
`optimizer/cost.py`). The builder prices each node (`price_nodes`) and groups the nodes into
the bundles a fused kernel would form; `bundle_terms` prices each bundle with the cost model's
`price_bundles`. It's a sympy expression over
two kinds of symbol, one pair per buffer: `Sym.is_lx` (1 if the buffer ends up LX-resident, 0 if
it spills to HBM) and `Sym.core_divs` (which division was chosen). Simulated annealing, choosing
coarse tilings, adds a third, `Sym.tile_counts`: one tile count per axis the buffer's op may
tile (see [b) LX placement, work division, and coarse
tiling](#b-lx-placement-work-division-and-coarse-tiling)). An output axis a candidate may tile with
a count that does not divide it also carries `Sym.paddings`: how far past the device extent the op
then runs along that dim, `count * ceil(extent / count)` less the device extent, since its last tile
runs into padding (#741). The symbol is the excess rather than the padded extent because it stays
below the count, which keeps CP-SAT's products over it within the solver's integer bound. The cost
model scales the op's output traffic by `1 + padding / device extent`, and its compute by the same
factor for a pointwise op only; matmuls are never offered such a count, since their MACs are not
scaled yet. The copy of an escaping buffer out to HBM is priced at the padded size too
(`GraphNode.padded_size`). CP-SAT's tiling ladder, which drops a graph output's write-out
as unavoidable, charges the padding on that write as a cut term, so both solvers price it.
The cost model's real pricing (`predict_ops`) has many more terms (turnaround,
replicated-read pricing, access-pattern bandwidth overrides, and per-bundle dedup for a
graph-boundary input a fused kernel's clone-in loads only once — see its docstring); simplified down
to the shape that matters for co-optimization:

```python
# Build: walk the graph once, symbols only, nothing bound yet.
cost_expr = 0
for op in ops:
    for buf in op.reads_and_writes:
        cost_expr += (1 - Sym.is_lx(buf)) * size(buf, Sym.core_divs(buf)) / bandwidth
    cost_expr += compute_cost(op, Sym.core_divs) if op_is_matmul(op) else 0

# Search: each candidate binds every buffer's symbols at once, then
# evaluates the SAME cost_expr under that one joint guess.
for candidate in candidates:  # CP-SAT's own solver vars, or SA's (chosen, placement) state
    bindings = {sym: candidate[sym] for sym in cost_expr.free_symbols}
    real_cost = cost_expr.xreplace(bindings).evalf()
    if real_cost < best_cost:
        best_cost, winner = real_cost, candidate
```

During the build phase, the inner sum is a buffer's own HBM term, linear in `Sym.is_lx` and
zero once it's pinned. `compute_cost` is zero for every op except a matmul, which adds its
roofline term keyed off the same `Sym.core_divs`. The whole graph's `cost_expr` is just this
double sum, built once as pure symbols before any decision is made.

The search phase never changes that expression; it instead scores each candidate by
substituting its guess into `cost_expr` and evaluating — CP-SAT's own decision variables, or
SA's `(chosen, placement)` state, are a *different* representation of the same decisions. Once
a winner is picked, only its guess is ever written back onto the buffers (as `.address` and
`.chosen_division`), which is what finally pins down what `Sym.is_lx` and `Sym.core_divs`
turned out to mean for that buffer.

When no cost expression is usable (symbolic shapes, serialized captures, or a construction
error), both solvers fall back to a cheaper **memory-only** objective: pure differential HBM
traffic, where a resident buffer costs zero and only spills are summed — the compute-roofline
term drops out entirely. This fallback is weaker — on a graph where everything already fits,
every division scores identically and the search has nothing left to optimize on. On the CP-SAT
side that traffic term is the first level of the lexicographic ladder in
[OrToolsFamily](scratchpad_planning.md#ortoolsfamily), whose later levels break the
remaining ties by cut count, parallelism, division balance and tile count; CP-SAT also takes
that ladder whenever `auto_coarse_tiling` is on, since it then ranks tilings by the ladder and
the builder prices nothing for it (the model ranks tilings unlike the ladder, unmeasured
on the device). An expression the table lowering cannot lower raises `TableLoweringError`
rather than falling back, unless `config.cpsat_table_lowering_fallback`
(`CPSAT_TABLE_LOWERING_FALLBACK=1`) is on: the solve then warns and takes the ladder.

:::{warning}
Even when the expression survives, parts of the model go quiet. Both engines price the *same*
expression, built once from the features the builder extracts, so both inherit the same limitation: a term cannot
branch on a decision the solver has not made yet (issue `#4233`). Terms that would branch on a
still-symbolic shape or residency guard themselves (`_is_sym`, or an
`isinstance(..., sympy.Basic)` check) and return their neutral value instead — the coarse
underfill derate (`coarse_underfill_eff`), `_lx_spill_bw_derate` (in its
`_lx_spill_working_set` helper, not the derate itself), `_matmul_mac_peak`,
`_reduction_bw_cores_factor`, the bundled model's split-reread term, and `_eff_bw`'s per-op
access-pattern overrides, which a symbolic `is_lx` drops back to the default turnaround.
Nothing raises, and nothing reports it: the plan is just ranked by a model short those
derates. The bundled matmul's array-fill derate is a different case and not a symbolic one:
it goes through `underfill_eff`, which a coarse-tiled matmul bypasses outright for want of
data to fit (`_select(tiles_output_dim, ...)` takes the un-derated branch), while the
matmul-calibrated `coarse_underfill_eff_matmul` curve reaches only the `SPYRE_DUMP_COST`
report text, never the minimized expression. A branch that cannot guard itself costs more —
reading `ArgTraffic.mem` raises on a symbolic `is_lx`, which the optimizer catches and turns
into the memory-only fallback for the whole graph; see the warning under [The
objective](sa_co_optimization.md#the-objective) for the paths that still read it.
:::

The objective adds one term to `cost_expr` that is not a latency: the idle-core tie-break (`idle_core_tiebreak` in `optimizer/cost.py`).
Most of the model does not depend on an op's core count, so plans that differ only in how many cores an op uses are priced equally, and without the term the solver returns any of them, 1 core as readily as 32 (issues `#6330` and `#6753`).
The term charges `CostParams.idle_core_tiebreak_ns` (1/32 ns) for every core an op leaves idle, at most 1 ns per op on 32 cores, so it orders ties toward more cores and cannot outweigh a difference the model does price.
It is never part of `predict_ops` or the `SPYRE_DUMP_COST` report, and the `SPYRE_DUMP_COST_EXPR_FILE` record lists it apart from the bundles as `core_tiebreak`.
CP-SAT resolves it exactly when it proves its plan optimal.
Simulated annealing scores the same term, but its coldest temperature is still far above it, so the cool alone leaves a tied op on whatever core count the walk passed through.
Its final greedy descent (`SAModel._quench`) takes every single-op step that lowers the score, which settles each tie that one op's own division can break.

A second tie-break term orders the tilings of the span-overflow menus (`extra_tile_tiebreak`).
The model is flat in the tile count where every input follows the tiled dim, so 2 and 64 tiles of such an op are priced equally.
The term charges `CostParams.extra_tile_tiebreak_ns` (1/64 ns) for every trip past the first, under 1 ns per op at 64 tiles, so the tie goes to the fewest tiles; one idle core still outweighs one trip.
It covers only the ops on a span-overflow menu, which never offers untiled: under `auto_coarse_tiling` it would also favour leaving an op untiled.
A third term breaks the ties it leaves, between tilings with as many tiles, such as the same count on two dims (`planner_tiling_tiebreak`).
It charges `CostParams.planner_tiling_tiebreak_ns` (1/256 ns) for an op that takes a tiling other than the first on its menu, so the tie goes to that tiling; one trip still outweighs it.
The first on the menu is the planner's tiling, the one the pass would apply, unless the solve refused it (`_tiling_refusal`); then it is the first of the other tilings, and the plan stays deterministic.
Like the idle-core term, neither is part of `predict_ops`, and the `SPYRE_DUMP_COST_EXPR_FILE` record lists the two together as `tile_tiebreak`.

## What gets co-optimized today

**Controlling it**: `config.co_optimizing_lx_planning` and `config.layout_solver` gate both
subsections below — see [How it works in general](#how-it-works-in-general) for their options
and the combinations `configured_solver` refuses. Those two are all (a) needs; (b) adds one more on top,
`config.auto_coarse_tiling` (env `AUTO_COARSE_TILING`, off by default) — the dedicated switch
for adding coarse tiling to the pair in (a), inert unless `layout_solver` is `"cpsat"` or
`"simulated_annealing"`. The search offers one loop level only (a nested tiling is refused when
applied, #6088), so an op whose best tiling needs two levels is tiled once or not at all.

### a) LX placement and work division

This pair is the smallest set of "joint" search, covered above in [Why a
co-optimizer](#why-a-co-optimizer) and [Symbolic cost formula](#symbolic-cost-formula): LX
placement (where a buffer's resident copy lives, or whether it spills to HBM) and work division
(how many cores an op uses and which slice each one owns) are both symbols in the same
`cost_expr`, so the solver can trade one against the other. See [Co-optimizer will honor
`spyre_hint` for work divisions](#co-optimizer-will-honor-spyre_hint-for-work-divisions) for
how a forced division interacts with that search.

**Status**: implemented and tested together — see [Scratchpad
Planning](scratchpad_planning.md) and [Work Division
Planning](work_division_planning.md) for each variable's own standalone mechanics.

### b) LX placement, work division, and coarse tiling

A Spyre has 32 cores, and each core's LX scratchpad has only ~1.5MB usable for planning (2MB,
minus other reservations). Even divided across all 32 cores, a single op's buffer can
still be too large for its most-divided per-core share to fit — and those large buffers are
usually the ones that most need LX for efficiency. `torch-spyre` handles this by breaking the
buffer into tiles and converting the op into a loop, so a working set that doesn't fit LX at
full size can fit one tile at a time. The analogy to work division is direct: work division
splits in *space* (across cores, at the same time); coarse tiling splits in *time* (across
loop iterations, on the same core). The underlying loop-IR mechanism — how a tiled run is
represented and survives scheduling and codegen — is implemented and documented in
[Counted Loops in the Spyre Compiler](loop_nodes.md); that document also
points to the design RFC. What's described here is specifically the *solver's* ability to
choose a coarse tiling as part of the joint search, which is a separate, newer effort.

At a high level: both solvers decide tiling jointly with LX placement and work division, but
rank it differently. CP-SAT does so in the *same* constraint model, just ranked by a different
objective. When `auto_coarse_tiling` is on, CP-SAT uses no `cost_expr`: a cost solve would
replace the ladder below. `OrToolsFamily.generates_divisions()` is False (it takes each
node's divisions and tilings off its menu and ranks auto coarse tilings by its own ladder), so
under `auto_coarse_tiling` the builder prices nothing (`price_nodes`) and the solve has no
expression. The model does price a tiling, through the underfill
of a smaller tile and the re-reads of an operand the loop does not advance, but it ranks
tilings unlike the ladder, and no device measurement yet says which is right; it has no fixed
per-iteration charge. Residency, division, and tiling are all still decided together, but
ranked by an ordered sequence of tie-breaks instead: HBM traffic first, then fewest tiling
cuts, then parallelism, then division shape, then tile count, each one only resolving ties the
step before leaves open. Simulated annealing picks a tiling jointly with division too, through
`OpSplitSpace`, and keeps ranking by `cost_expr`, which prices the tiling through its
tile-count symbols: the loop reaches the price mainly through the operands it re-reads, beside
the residency the tiling makes possible. Either way there is one solve: once it picks a tiling,
the graph is physically rewritten to apply it, the divisions the solve chose are committed onto
the tiled graph's ops, and the placement stands.

**Both solvers support it; it is off by default.** `CoreDivisionAndTiling.tiling`
(`optimizer/tiling.py`) / `GraphNode.min_footprint` (`optimizer/graph.py`) account for a tiling if one is present, and
`scratchpad/coarse_tiling.py`'s `apply_tilings` — taking a `TileSpec` and lowering it to
`DimHint`s — applies the chosen tilings, both shared by the two solvers:

- **CP-SAT** (`#4768`). Each op is offered a menu of
  output-axis tilings, each with its own division menu; a producer/consumer pair is only
  compatible if they agree on which slice of the shared buffer each tile and core owns.
  Consecutive ops sharing a loop nest form a loop group, and every producer/consumer edge
  inside one must be compatible. As in `derive_tiling_groups`, a group also ends before an op
  that does not read some op of its stretch tile by tile (`TileReads`). The solve ranks plans with the lexicographic ladder described
  above, not `cost_expr`. It places the graph its tilings produce: a *cut* (a tiled op whose
  value must leave its nest) gets a copy op that drains each tile into a full-sized HBM
  buffer, and the first ladder stage charges that copy's traffic. The tile itself stays an LX
  candidate, but only under a division with no reduction split, since the copy reads it core
  for core. A buffer a tiled op reads lives until that op's nest ends, and an input clone it
  reads is held from the nest's start. Once it picks a tiling, `apply_chosen_tilings`
  applies it and each op takes the division the solve chose for it, a cut's copy op that of
  the op it drains. A division that splits a dim its tile no longer iterates raises
  `Unsupported`: the tilings are already applied by then, so the simulated annealing solve
  that replaces a failed one, which catches only `SolveError`, cannot replan the graph.

- **Simulated annealing** (`#4456` through `#4894`). `OpSplitSpace`'s `TilingSpace`
  half offers each op its tilings; the **flip** move shifts a tiled run's boundary, and the
  **recolor** move (it floods a coordinated division change across a connected region of
  buffers) carries a tiling along with it. Besides the tile-count symbols in `cost_expr`, the
  anneal prices the HBM traffic of the full-extent companion buffer the apply mints for a tiled
  op whose output escapes its run, outside that expression. A buffer a tiled op reads from
  outside its run is refused LX. The chosen tilings are applied before the divisions are
  committed, keeping the anneal's placement. A tiling the apply refuses raises rather than
  falling back, since `OpSplitSpace.admits` is meant to offer only tilings the apply can build.
  See [The apply round](sa_co_optimization.md#the-apply-round) for the mechanics.

- **Span-overflow tilings (CP-SAT)**: the `tiling_menus` step runs the span-overflow planner
  before the solve. Each op it tiles is offered the planner's tiling and the other tilings auto
  tiling offers, K tilings included, less those the solve cannot take, and the solve picks one
  with the split. `cost_expr` stays the objective, with the cut copies' and K accumulators' HBM
  traffic added, and the two tiling tie-breaks below. See
  [Span-overflow tiling in the solve](scratchpad_planning.md#span-overflow-tiling-in-the-solve).

## Cost model

Both production solvers share one cost model (`torch_spyre/_inductor/cost_model.py`) — the
same `price_bundles` / `cost_expr` referenced throughout the sections above. See
[Analytical Cost Model](cost_model.md) for the model in full: how a kernel is priced, every
`SPYRE_DUMP_COST` output shape, the measure-and-score workflow, and the current accuracy
table. This section covers only what's specific to the *co-optimizer's* use of it: how each
solver consumes the same expression differently, and how to recalibrate it against real
hardware.

### How it's integrated: symbolic (CP-SAT) vs. compiled-and-evaluated (SA)

[Symbolic cost formula](#symbolic-cost-formula) covered the shape of the search: build
`cost_expr` once, then score each candidate by substituting its guess and evaluating. The two
solvers differ in what "substitute and evaluate" compiles down to:

- **CP-SAT (tabulated once, then searched)**: `_minimize_cost_expr`
  (`optimizer/solver/ilp_solver_ortools.py`) maps each sympy symbol straight onto a native OR-Tools
  decision variable (`sym_map[Sym.is_lx(t.buffer.name).name] = t.in_buffer`, and similarly for
  `Sym.core_divs`), then hands the whole expression to the constraint model
  as the objective to minimize via `lower_cost_with_tables(...)`
  (`optimizer/solver/cpsat_table_lowering.py`), which computes the expression's values at the
  decisions' candidates before the solve and hands CP-SAT exact tables of them.
- **Simulated annealing (compiled, then evaluated numerically per move)**: `_build_score_fn`
  (`optimizer/solver/sa_cooptimizer.py`) instead compiles `cost_expr` once via `sympy.lambdify` into
  a plain Python function of `(chosen, resident)`, and calls that function fresh for every
  candidate state the annealer visits — each move gets a real number back, not a symbolic
  rewrite.

### Inspecting a co-optimization decision

Two useful flags:

- `SPYRE_DUMP_COST`: the same per-bundle breakdown [What it prints when
  turned on](cost_model.md#what-it-prints-when-turned-on) covers in full, with worked
  examples — it applies unchanged here, since the co-optimizer calls the same `explain()`. A
  human-readable report, meant for reading at the terminal rather than parsing.
- `SPYRE_DUMP_COST_EXPR_FILE=<path>`: a companion machine-readable dump, one JSON line per
  solve (`cost_expr_record` in `optimizer/cost_record.py`; a graph with nothing left to solve,
  such as an empty one, writes none), recording the objective's
  per-bundle terms as lossless `sympy.srepr` strings, the symbol bindings the solver actually
  chose, every term evaluated under those bindings, the terms the solver adds outside the
  expression and the total it minimized, and the alternative divisions each buffer could have
  taken instead — a self-describing record of one solve, meant to be read without
  needing to know which flags produced it. This one is specific to a *co-optimized* solve.

### Keeping the model honest: recalibrating against real hardware

[Measuring, scoring and refreshing the model](cost_model.md#measuring-scoring-and-refreshing-the-model)
is the real workflow this subsection builds on — read it first for the full `profile_ops.py` →
`run_cost_model_sweep.py` → `sweep_records.json` → `eval_model.py` pipeline, what
`sweep_plan.json`'s 1632 configurations cover, and the [Accuracy](cost_model.md#accuracy)
table (5.0% RMS for broadcast up to 29.8% for matmul-split). The co-optimizer adds nothing to
that pipeline itself — it's the same model, same database, same scorer — so what follows is
only the parts specific to using it from here: a visual complement to the RMS% table, and two
co-optimizer-specific gaps the measure/score loop doesn't by itself cover (whether a forced
hint is honored, and whether the sweep plan tracks what the co-optimizer actually needs).

`eval_model.py --plot <path.png>` is that visual complement: a log-log scatter of predicted
vs. measured `kernel_us`, one point per scored row, colored by category, with the 1:1 line and
the overall MSE/RMSE **in time units** annotated —

```bash
python3 tools/cost_model/eval_model.py --plot /tmp/before.png   # before a cost_model.py edit
# ... edit torch_spyre/_inductor/cost_model.py, or re-run with --params k=v overrides ...
python3 tools/cost_model/eval_model.py --plot /tmp/after.png
```

:::{figure} ../_static/images/lx/cost-model-pilot-scatter.png
:alt: Log-log scatter of predicted vs. measured kernel_us for a 20-row pilot sweep, colored by category, with a 1:1 reference line
:width: 600px
:align: center

A real (not illustrative) `--plot` output from a complete 20-configuration pilot sweep
(`run_cost_model_sweep.py --limit 20`, run to completion in ~8 minutes). Most categories sit
tight on the 1:1 line; the two visible outliers are `matmul_k` (`matmul_k_tiling`, a
coarse-K-tiled matmul), over-predicted by +137% in this run, and `softmax`
(`softmax_row_tiling`'s heavily-tiled config, 8 tiles on 2 cores), under-predicted by -82% —
exactly the kind of category- and config-specific signal this plot is for, that the aggregate
RMS% table alone would not point at directly.
:::

Read the two PNGs side by side: if a shift is confined to one category, check that category's
row in the RMS% table to confirm it. The scatter is log-log because the sweep's `kernel_us`
spans about three orders of magnitude (tens of µs for `transpose`/pointwise up to several ms
for forced-split matmuls); a linear scale would collapse every small kernel into the origin and
show nothing about them. `--plot` needs matplotlib, which is **not** a torch-spyre dependency
(base or optional) — install it separately; the flag fails with a clear message instead of a
traceback when it's missing.

**Does the sweep need to disable the co-optimizer, so a `WD_*`-forced configuration isn't
silently overwritten by the joint search?** No — see [Co-optimizer will honor `spyre_hint` for
work divisions](#co-optimizer-will-honor-spyre_hint-for-work-divisions). An op with no `WD_*`
override is intentionally left for the co-optimizer to decide, since those configurations
exist to measure the *default* co-optimized behavior.

**Does anything check that the requested config is actually what got measured?** Yes.
`sweep_records.json` records `split_forced` and `split_actual` for each row.
`parse_sweep_logs.py` reads the forced split from the `WD_M=../WD_N=../WD_K=..`-style label,
and the actual split from the debug-only `op_it_space_splits` text or, when that is absent,
from the matmul's `matmul_m_split`/`matmul_n_split`/`reduction_cores` in `feats` (populated on
every run). It warns on any row where the two disagree, so a hint that silently failed to take
shows up as a loud warning instead of a quietly wrong measurement.

#### Current sweep plan distribution

**Audit of `sweep_plan.json`'s own coverage.** The plan is generated by deduplicating
whatever configurations happen to already have measurements
(`run_cost_model_sweep.py`'s `_configs()`, driven by `_env_from_record`) — there is no
code anywhere that checks the result for balance, so today's distribution is an artifact
of what got measured historically, not a deliberate weighting choice. Measured directly
from `sweep_plan.json` (1762 configs total; `run_cost_model_sweep.py --dry-run` reports
1648 of those because `_SKIP_OPS` excludes `bmm_layout` — a non-default operand layout no
released build emits — and `bmm_3d2d_k_tiling`, quarantined after a real hardware incident
on 2026-08-07 rather than for being a bad config), grouped into
[Accuracy](cost_model.md#accuracy)'s own reporting categories:

  <table>
  <thead><tr><th>group</th><th>category</th><th>configs</th><th>% of 1762</th></tr></thead>
  <tbody>
  <tr><td rowspan="9"><b>matmul/bmm</b><br/>573 (32.5%)</td><td>matmul_split (<code>mmwd</code>)</td><td align="right">281</td><td align="right">15.9%</td></tr>
  <tr><td>bmm_split</td><td align="right">113</td><td align="right">6.4%</td></tr>
  <tr><td>matmul_row</td><td align="right">93</td><td align="right">5.3%</td></tr>
  <tr><td>bmm</td><td align="right">23</td><td align="right">1.3%</td></tr>
  <tr><td>matmul</td><td align="right">18</td><td align="right">1.0%</td></tr>
  <tr><td>matmul_k</td><td align="right">15</td><td align="right">0.9%</td></tr>
  <tr><td>matmul_nested</td><td align="right">13</td><td align="right">0.7%</td></tr>
  <tr><td>bmm_3d2d (skipped)</td><td align="right">9</td><td align="right">0.5%</td></tr>
  <tr><td>bmm_nested</td><td align="right">8</td><td align="right">0.5%</td></tr>
  <tr><td rowspan="2"><b>softmax</b><br/>138 (7.8%)</td><td>softmax</td><td align="right">113</td><td align="right">6.4%</td></tr>
  <tr><td>softmax_unrolled</td><td align="right">25</td><td align="right">1.4%</td></tr>
  <tr><td rowspan="2"><b>reduction</b><br/>206 (11.7%)</td><td>reduction (plain)</td><td align="right">155</td><td align="right">8.8%</td></tr>
  <tr><td>coarse_reduction</td><td align="right">51</td><td align="right">2.9%</td></tr>
  <tr><td colspan="2">broadcast</td><td align="right">226</td><td align="right">12.8%</td></tr>
  <tr><td colspan="2">transport</td><td align="right">172</td><td align="right">9.8%</td></tr>
  <tr><td colspan="2">pointwise</td><td align="right">168</td><td align="right">9.5%</td></tr>
  <tr><td colspan="2">other (incl. <code>bmm_layout</code>, skipped)</td><td align="right">149</td><td align="right">8.5%</td></tr>
  <tr><td colspan="2"><code>relayout</code> (scored by <code>eval_model.py --relayout</code>)</td><td align="right">130</td><td align="right">7.4%</td></tr>
  </tbody>
  </table>

  Summed by family, matmul/bmm+softmax together are 711/1762 (40.4%) — well under
  broadcast+transport+pointwise+reduction's combined 921/1762 (52.3%), so "matmul-biased"
  overstates it at the top level. The real skew is *within* the matmul family: `mmwd` alone
  (15.9%) outweighs every other single op by a wide margin, while five matmul/bmm
  sub-categories — `matmul`, `matmul_k`, `matmul_nested`, `bmm_3d2d`, `bmm_nested` — each
  rest on under 20 configs (8 to 18). Their rows in the Accuracy table are the ones to treat
  as statistically thin regardless of how important those ops are architecturally; a
  category needs enough configs to average out per-run noise (the pilot sweep above shows
  single-digit `kernel_us_cv` swings even within one config's 7 reps) before its RMS% number
  means much. Before leaning on the per-category RMS% numbers for a real decision, re-derive
  what coverage and weighting the model actually *needs* — per category, per shape range,
  per core count — and check the plan against that, rather than assuming today's
  distribution reflects anyone's intent. See [Open questions](#open-questions) for a concrete
  way to act on this rather than just flagging it.

## Open questions

Known gaps in the co-optimizer and its cost model:

### Cost model-related:

- A concrete plan for rebalancing `sweep_plan.json`, picking up the coverage audit above:
  1. Set a minimum-sample floor per category before trusting its RMS% number for a real
     decision — e.g. 20 configs as a starting bar (matching the under-20 threshold already
     flagged above). `matmul`, `matmul_k`, `matmul_nested`, `bmm_3d2d`, and `bmm_nested` fall
     below it today.
  2. Add targeted configs for each under-floor category, varying the dimension most likely to
     matter for that op (core count for `matmul`/`bmm` families; tile count for the
     `_k_tiling`/`_nested` variants) rather than just repeating the same shape — a config that
     doesn't vary anything new doesn't reduce the real uncertainty, only the per-run
     measurement noise.
  3. Measure the new configs: `python3 docs/source/user_guide/examples/profile_ops.py` for a
     one-off, or add them to a local copy of `sweep_plan.json` and run
     `run_cost_model_sweep.py --configs <path>` for a batch; `BENCH_EMIT_RECORDS=1` and
     `SPYRE_DUMP_COST=1` must both be set (the sweep driver already sets them) so the new
     rows carry `feats`, not just `io`.
  4. Fold the result back into the shipped plan: once new measurements exist in a local
     `sweep_records.json`, `run_cost_model_sweep.py --from-records --export-configs
     tools/cost_model/sweep_plan.json` regenerates the committed plan from every
     configuration that database now contains, including the new ones — this is also how any
     future solver-driven-coarse-tiling knob (the gap flagged below) would get its own sweep
     coverage once one exists.
  5. Re-check with `eval_model.py`: confirm the previously-thin categories' RMS% is now
     computed over a real sample, and `--plot` the new scatter against the old one the way
     [Keeping the model honest](#keeping-the-model-honest-recalibrating-against-real-hardware)
     already describes for a `cost_model.py` edit — the same before/after comparison applies
     to a sweep-plan change, since both move the measured population the model is scored
     against.
- New co-optimized axes need their own sweep configs, deliberately added. CP-SAT's
  solver-chosen coarse tiling (`#4768`, `config.auto_coarse_tiling`, described above) has
  none: it touches neither `profile_ops.py`,
  `tools/cost_model/sweep_plan.json`, nor `eval_model.py` — the new tiling-candidate machinery
  has no sweep knob of its own yet, the same way `WD_M`/`WD_N`/`WD_K` is `mmwd`'s knob for
  forced work-division splits today. Its prediction accuracy is therefore unmeasured right now,
  not hypothetically — nothing in [Accuracy](cost_model.md#accuracy)'s table covers it. The
  same gap holds for simulated annealing's solver-chosen tiling (`#4456` through `#4894` —
  see [b) LX placement, work division, and coarse tiling](#b-lx-placement-work-division-and-coarse-tiling)),
  reachable behind the same flag since `#4602`. Combined with the point
  above (no automatic coverage check), a new optimization axis landing without a deliberate
  sweep-plan update is a real way for its prediction accuracy to go unmeasured indefinitely
  rather than loudly missing.
- Could the model tune itself? Today, fitting is manual: someone reads `eval_model.py`'s RMS%
  table and `--plot` scatter, forms a hypothesis, edits a constant or term in `cost_model.py`,
  and re-scores. Every constant in `CostParams` already carries its own fitting provenance in
  the module docstring (e.g. `alpha ~0.00574 ns/byte, calibrated so a balanced 1R+1W read
  lands at its measured ~105 GB/s effective`) — that record-keeping discipline is worth
  preserving in whatever replaces manual tuning. One direction: evolve the closed-form model
  into a small learned one (e.g. an MLP over the same `OpFeatures` fields) fit by SGD/backprop
  against `sweep_records.json`'s measured `kernel_us` directly, instead of hand-deriving each
  term. Worth weighing against the one related attempt already in the file's history: an
  empirical correction term for the `max(compute, memory)` under-charge was fitted and then
  removed rather than shipped because its fitted value proved unstable across populations
  (`cost_model.md`'s [Two limitations worth knowing](cost_model.md#two-limitations-worth-knowing)) —
  a learned model trades interpretable, individually-justified constants for exactly this kind
  of population-dependent fit, so the same instability risk would need to be addressed (e.g.
  held-out validation across categories, not just an aggregate RMS%) before trusting it over
  the current closed form.

### Tiling-related:

- Simulated annealing decides by its own objective whether a tiling pays, and can decide
  against it: `test_solver_auto_coarse_tiling.py`'s MLP stays untiled under simulated annealing
  (`sa_may_stay_untiled`). How closely the tile-count symbols track the device is not covered
  by the sweep plan (see the sweep-coverage item above).
- Terminology: "tiling" means coarse tiling (`CoreDivisionAndTiling.tiling`, a `TileSpec`),
  and "division" or "split" means a core division. Keep the two distinct in new pages.

### Solver performance:

- Nothing memoizes a co-optimizer solve across compiles. Every `torch.compile` that reaches
  the co-optimizing solve runs a full CP-SAT solve or SA anneal from scratch, even for a graph
  shape the search has already solved before. The caching that does exist
  (`torch_spyre/execution/kernel_cache.py`) is a different thing: its hash
  (`compute_specs_hash`) covers the *already-resolved* `OpSpec`/`LoopSpec` tree — the solver's
  output, not an input that could look a prior solve up — so it only skips recompiling an
  identical finished plan, never the search that produced it. A real "memorize the optimum"
  layer would need a cache keyed on something available *before* the solve (the graph's
  iteration-space shape and candidate menus, not the committed division), checked against a
  cache before `plan_layout_and_core_divisions` runs, with a defined policy for a
  near-but-not-exact shape match (reuse as a warm start vs. require an exact key). No such
  layer, warm-start or otherwise, exists today in `optimizer.py`, `ilp_solver_ortools.py`, or
  `sa_cooptimizer.py`.

## Related documents

- [Analytical Cost Model](cost_model.md) — the model in full: how a kernel is priced, every
  `SPYRE_DUMP_COST` output shape, the measure-and-score workflow, and the current accuracy
  table
- [Scratchpad Planning](scratchpad_planning.md) — the optimizer's steps, the solvers, LX
  eligibility rules, and the memory-hierarchy background
- [Work Division Planning](work_division_planning.md) — the standalone work-division planner
  and the candidate space the co-optimizer searches
- [Joint core-division + LX placement](sa_co_optimization.md) — the SA co-optimizer's search,
  objective, and test fixtures in full detail
- [The permutation layout packer](permutation_packer.md) — the packer the SA co-optimizer
  drives
- [Counted Loops in the Spyre Compiler](loop_nodes.md) — how a tiled run is
  represented and survives scheduling and codegen, independent of who chooses the tiling
