# LX Allocator Plan

This page is the in-repo summary of the plan to replace the scratchpad planner's
solvers and duplicated rules with one optimizer. Pull requests titled "LX allocator
stage N" implement it, and reviewers can check them against the stages below. The
[full plan](https://github.com/spectre-ns/spyre-roadmap/blob/main/plans/lx-allocator.md)
has the class diagrams and the detail of each stage.

What is merged today is described in [Scratchpad Planning](scratchpad_planning.md),
[Work Division Planning](work_division_planning.md) and
[The co-optimizer](co_optimizer.md). Everything on this page after Stage 1 is planned,
not shipped.

## Goal

One pre-scheduling pass plans a `GraphLowering` in place, in five steps:

1. Build a graph of the program, the `SpyreOptimizationGraph`.
2. Encode every restriction into one model.
3. Solve the model with one solver family: CP-SAT or simulated annealing.
4. Check the decoded plan without a solver.
5. Apply the plan to the `GraphLowering`.

Today a stick rule can live in up to three places (`propagate_layouts`,
`optimize_restickify` and `op_spec_validation`), and several solver classes each own
part of the problem. When the plan is done, each rule exists once and one check judges
every plan, whichever solver made it.

## Design rules

- The graph is plain data. It imports no solver and holds no hardware description, so
  it can be tested without a solver, a device or a `GraphLowering`.
- A decision is an optional field on the node or edge it belongs to. `None` means the
  solve decides it; a value set by the builder is pinned.
- `Axis` and `CoreDivision`, in `torch_spyre/_inductor/work_division.py`, describe
  parallelism only. Tiling is a separate choice. The solver's candidate pairs the two
  as `CoreDivisionAndTiling`.
- A reduction axis is an iteration symbol absent from the op's write index. `op_axes`,
  the solver's candidates and the scheduler transport all use that rule.

## What every stage must do

- Merge to `main` on its own, on the production path, with no flag that is off by
  default.
- Pass CI on its own head, not as part of a stack.
- Delete what it replaces in the same pull request.
- Show parity evidence if it should not change plans: solves replayed on the merge base
  and on the head reach an equal cost. Only Stage 10, and a correction split out of
  Stage 5, may change plans, and no solve's cost may rise.

## Stages

| Stage | What it does | Status |
|---|---|---|
| 1 | `Axis` and `CoreDivision` on the work-division path | Merged: [#7276](https://github.com/torch-spyre/torch-spyre/pull/7276), [#7211](https://github.com/torch-spyre/torch-spyre/pull/7211) |
| 2 | The graph, its builder and the check; every committed plan is read back and checked | Planned |
| 3 | `apply_plan` writes the plan from the graph and replaces the allocator's commit code | Planned |
| 4 | The solvers read their inputs from the graph instead of the `GraphLowering` | Planned |
| 5 | Each work-division and stick rule moves onto the graph, one pull request per rule | Planned |
| 6 | The cost expression is built from the graph by the hardware description | Planned |
| 7 | The CP-SAT solver becomes a solver family over the graph | Planned |
| 8 | The simulated-annealing co-optimizer becomes a solver family over the graph | Planned |
| 9 | The unused solvers are dropped and the allocator classes collapse into one pass | Planned |
| 10 | Step order and stick choice move into the solve | Planned |
| 11 | What the collapse leaves behind is removed | Planned |

A large stage is split into lettered parts, such as 2a and 2b, each its own pull
request. The pull request that completes a stage updates its status here.
