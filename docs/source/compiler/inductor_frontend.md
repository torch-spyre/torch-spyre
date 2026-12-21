# Inductor Front-End: Deep Dive

This page provides a detailed reference for the Torch-Spyre Inductor
front-end compiler. For a high-level overview of the full compilation
pipeline, see [Compiler Architecture](architecture.md).

:::{figure} ../_static/images/torch-spyre-compilation-spectrum.png
:alt: Torch-Spyre compilation pipeline showing upstream versus custom components
:width: 95%
:align: center

The Torch-Spyre compilation pipeline. The left end (green) is entirely upstream PyTorch: Dynamo/Autograd and Inductor. The right end (pink) is Torch-Spyre's custom Inductor backend, which generates OpSpecs, SuperDSCs, and host code. Torch-Spyre also adds configurations and extensions to the upstream stages to tailor them for the Spyre device.
:::

## Inductor Backend Registration

At import time the Spyre backend registers three components with Inductor. Together they take the place of the Triton/CUDA codegen path on a GPU:

| Component | Module | Role |
|---|---|---|
| `SuperDSCScheduling` | [`scheduler.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/scheduler.py) | Inductor backend scheduling class. Decides how to group and order operations on the LoopLevelIR. Replaces Triton scheduling. Inductor's own node-pairwise fusion (`can_fuse_vertical`/`can_fuse_horizontal`) is permanently disabled here. Real op-to-kernel grouping happens later, in `spyre_fuse_nodes` (see `CustomPostFusionPasses` below). |
| `SpyrePythonWrapperCodegen` | [`wrapper.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wrapper.py) | Inductor wrapper-codegen class. Generates the Python wrapper that allocates tiled buffers via `spyre_empty_with_layout()` and dispatches kernels via `async_compile.sdsc()`. |
| `SpyreDeviceOpOverrides` | [`device/op_overrides.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/device/op_overrides.py) | Device-specific op overrides surfaced to Inductor. |

The Spyre-specific Inductor configuration (decompositions, lowerings, the `mm_to_bmm_pass` that rewrites 2D matmul into 3D bmm for better core utilization, fusion heuristics, and dataflow-friendly Inductor config overrides) is activated through a single context manager:

```python
from torch_spyre._inductor.patches import enable_spyre_context

with enable_spyre_context(...):
    compiled = torch.compile(model)
```

`enable_spyre_context` is the central entry point that wires everything together. The three registrations above happen earlier, at package import time, in [`_inductor/__init__.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/__init__.py).

## Extending Compilation

The front-end adds compilation passes into upstream Inductor via six extension
points, all registered in
[passes.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/passes.py):

| Extension Point | Stage | Purpose |
|----------------|-------|---------|
| `CustomPreGradPasses` | Pre-grad FX graph | Reserved for graph rewrites before autograd partitioning. The pipeline is empty today. |
| `CustomPrePasses` | Post-grad FX graph (early) | `materialize_hinted_views` gives explicitly row-partitioned dense subviews their own compact storage; `collect_spyre_hints` snapshots `spyre_hint` annotations so they survive AOT re-tracing. |
| `CustomPostPasses` | Post-grad FX graph (late) | Late post-grad rewrites: `decompose_addmm`, `mm_to_bmm_pass`, `bmm_unflatten_pass`. (`recover_spyre_hints` runs separately, via a `GraphLowering` monkey-patch in `patches.py`.) |
| `CustomPreFusionPasses` | LoopLevelIR (pre-fusion) | Pre-fusion scheduler passes: `propagate_mutation_layouts`. |
| `CustomPostFusionPasses` | LoopLevelIR (post-fusion) | Post-fusion scheduler passes: `sink_collective_waits`, `spyre_fuse_nodes`, `prepare_spyre_kernels`, `hbm_pool_planning`. Each bundle's kernel is prepared once, with the real finalization, while HBM fallback is still available; emission binds only what pooling decided. |
| `CustomPreSchedulingPasses` | LoopLevelIR (pre-scheduler) | The pre-scheduling pipeline that runs immediately before the Scheduler is constructed (wired in via a `GraphLowering._update_scheduler` monkey-patch in [`patches.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/patches.py)). The full step list is in [LoopLevelIR Passes](#looplevelir-passes) below. |

### FX Graph Passes

Transformations on the FX Graph tend to be simpler to implement, but happen before the
layout of intermediate Tensors in device memory has been computed.  Therefore they need to be layout-agnostic.
Some examples of passes that are appropriate to perform at this level are:
+ replacing constants with size 1 tensors
+ normalizing 2D `mm` into 3D `bmm` (`mm_to_bmm_pass`)

### LoopLevelIR Passes

Passes on the LoopLevelIR run late in compilation. `CustomPreSchedulingPasses` dispatches them in a fixed order. Each step takes the `GraphLowering` and mutates `graph.operations` in place. Steps marked "Gated" are skipped when their config flag is off.

Working-set reduction (WSR) runs in two separate slots rather than one: a
hint-driven half runs immediately after dead-code elimination, before
stickification, because it only needs host-side `FixedLayout` (size/stride)
and loop-variable ranges; a span-overflow half stays after stickification
because it needs `FixedTiledLayout.device_layout` (device size, stride map)
to reason about physical span. Running the hint-driven half before
stickification also avoids a cross-phase contract between
`insert_restickify` and the hint-copy machinery (issue #3135).

`splice_while_loops` (third in the table below, after
`apply_reserved_dims_contract` and `split_multi_ops_in_while_loop_bodies`)
lowers each `for_each_tile` construct. A `for_each_tile` region reaches Inductor as a `WhileLoop`
operation. The pass proves the loop is a bounded tile scan, splices its
body into the enclosing graph, and wraps the spliced body in a `LoopNode`
immediately so the synthesized dimension hints survive the later
`propagate_named_dims` and `assign_dim_hints` passes. It runs to a fixed
point, so a nested `for_each_tile` whose inner `WhileLoop` only appears
after the outer body is spliced is also lowered. A `WhileLoop` that does
not prove out as a tile scan is left in place for the upstream default
path.

:::{figure} ../_static/images/wsr/for-each-tile-lowering.svg
:alt: Flow of the splice_while_loops pass proving, splicing, and wrapping a for_each_tile WhileLoop in a LoopNode, then re-running to a fixed point for nested loops
:width: 70%
:align: center

`splice_while_loops` proves each `for_each_tile` `WhileLoop`, splices its
body into the enclosing graph, and wraps the spliced body in a `LoopNode`. The
pass re-runs until no `WhileLoop` remains, so a nested `for_each_tile` is lowered
once its enclosing body has been spliced. A `WhileLoop` that does not prove
out as a tile scan is left for the upstream default path.
:::

| # | Pass | Module | Notes |
|---|---|---|---|
| 1 | `apply_reserved_dims_contract` | [reserved_dims_contract.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/reserved_dims_contract.py) | Reads each graph input's declared `reserved_dims` (min, max, granularity) into the compile's `ShapeEnv`, so every later pass that reads size bounds sees the declared range. |
| 2 | `split_multi_ops_in_while_loop_bodies` | [wsr/for_each_tile_lowering.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/for_each_tile_lowering.py) | Runs `split_multi_ops` inside each `for_each_tile` `WhileLoop` body while its FX graph is still intact, before `splice_while_loops` flattens it. |
| 3 | `splice_while_loops` | [wsr/for_each_tile_lowering.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/for_each_tile_lowering.py) | Splices each `for_each_tile` `WhileLoop` region into its enclosing graph and coarse-tiles the spliced body. Runs to a fixed point so nested `for_each_tile` loops resolve. |
| 4 | `deadcode_elimination` | [deadcode_elimination.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/deadcode_elimination.py) | Drops unreachable ops. |
| 5 | `fold_shared_indirect_dims` | [fold_shared_indirect_dims.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/fold_shared_indirect_dims.py) | Folds a loop dim that both reads a gather index and addresses the gathered tensor into the index (#4840). Runs before named dims and stickification, so its new ops are handled like user-written ones. |
| 6 | `propagate_named_dims` | [propagate_named_dims.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/propagate_named_dims.py) | Propagates `name_tensor_dims` annotations from inputs through the op graph. Runs pre-stickification, so it only needs host-side `FixedLayout`. |
| 7 | `validate_named_dims` | [propagate_named_dims.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/propagate_named_dims.py) | Checks the propagated named-dimension annotations for consistency before hints are lowered. |
| 8 | `assign_dim_hints` | [propagate_named_dims.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/propagate_named_dims.py) | Lowers each `spyre_hint` scope to a per-op `DimHint` list. |
| 9 | `insert_bmm_padding` | [padding.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/padding.py) | Pads y's K to a stick boundary for `mm`/`bmm`. Runs pre-stickification so the padded buffer is laid out (and restickified if the matmul reads it through a view whose stick does not match) like any user-written `F.pad`. K is never padded inside the stick: when K is y's innermost host dim (a transposed `nn.Linear` weight), the pass pads a row-major `[K, N]` copy, so K pads by whole rows and no rounded copy can write y's padding lanes over the zero fill. When the view does not keep K as one whole dim of y's buffer (a reshape that folds K into a wider dim, or a slice along K), the pass pads a copy of y as the matmul reads it instead. |
| 10 | `split_multi_ops` | [split_multi_ops.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/split_multi_ops.py) | Splits multi-op loop bodies (e.g. type conversion + arithmetic) into separate single-op buffers and materializes constant args as `SpyreConstantFallback`. |
| 11 | `apply_loop_carries` | [loop_carries.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/loop_carries.py) | Makes each `for_each_tile` accumulator carry's update an in-place write of its storage. `splice_while_loops` only declares the carry (a `LoopCarryRecord` on the storage and the update) and leaves the body pure; this pass runs just before layout propagation, so every later pass sees the in-place form. |
| 12 | `elide_loop_carry_self_copies` | [loop_carries.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/loop_carries.py) | Drops an exact identity copy of a loop carry into its own storage (a functional scatter's clone of its destination), once `apply_loop_carries` has bound the storage. |
| 13 | `unify_bool_formats` | [bool_formats.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/bool_formats.py) | Gives the operands of each bool op one device format. A bool is stored as fp16 or fp32, depending on what produced it; where an op mixes the two, the fp16 operand is widened to fp32. The accumulator of a `for_each_tile` loop is widened once, before the loop. |
| 14 | `propagate_spyre_tensor_layouts` | [propagate_layouts.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/propagate_layouts.py) | Stamps `FixedTiledLayout` on every `ComputedBuffer`. |
| 15 | `validate_ops` | [element_arrangement.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/element_arrangement.py) | Checks that each op's inputs share the same `ElementArrangement`. Runs after layout propagation, when the `SpyreTensorLayout`s are available. |
| 16 | `optimize_restickify_locations` | [optimize_restickify.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimize_restickify.py) | Moves restickify ops to better placements before the layout is finalized. |
| 17 | `reorder_nonstick_dims` | [nonstick_dim_order.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/nonstick_dim_order.py) | Two backward passes over the ops. The first pins the indirectly-indexed dimension of gather and scatter tensors; the second swaps the largest non-pinned non-stick dimension into the slot between the two stick dimensions on matmul inputs, improving matmul work division and LX co-optimization. Reorders it cannot execute before layouts are committed are deferred to `reorder_nonstick_dims_mutation`. |
| 18 | `finalize_layouts` | [insert_restickify.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/insert_restickify.py) | Settles tile-structure decisions before any new restickify is inserted, and checks that no restickify lands on a mutation target. |
| 19 | `insert_restickify` | [insert_restickify.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/insert_restickify.py) | Adds explicit re-tile ops where adjacent ops disagree on layout. |
| 20 | `insert_ea_shuffle` | [element_arrangement.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/element_arrangement.py) | Inserts a shuffle op to apply or restore element arrangement of operands to op that mixes staggered and STANDARD tensors after the committed layouts. |
| 21 | `enforce_indirect_access_layout` | [enforce_indirect_access_layout.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/enforce_indirect_access_layout.py) | Constrains the layout of tensors consumed by indirect (gather-style) access so the indexed dimension is addressable. |
| 22 | `reorder_nonstick_dims_mutation` | [nonstick_dim_order.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/nonstick_dim_order.py) | Executes the deferred dim-order reorders recorded by `reorder_nonstick_dims`, now that every buffer has a committed `FixedTiledLayout`. Rewrites a producer's output layout or inserts a relayout copy for mutation targets and graph inputs. |
| 23 | `insert_post_mutation_restickify` | [insert_restickify.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/insert_restickify.py) | Handles restickification for slice-mutation buffers. |
| 24 | `insert_restickify_padding` | [padding.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/padding.py) | Pads restickify ops to satisfy hardware alignment. |
| 25 | `insert_staggered_ea_padding` | [padding.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/padding.py) | Pads the buffers that typecasts and staggered ops access to whole write groups: the hardware converts whole sticks, so the rest of a stick group is added. |
| 26 | `dedup_and_promote_constants` | [dedup_constants.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/dedup_constants.py) | Deduplicates identical constants and promotes shared ones. |
| 27 | `optimize` | [optimizer/optimizer.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimizer/optimizer.py) | The optimizer: span-overflow tiling, the shard plan, work division and LX planning, in one pass that takes the IR and leaves the IR. Its steps are below. |

The pass list is the same for every configuration. `optimize` runs an
`Optimizer`, which builds the optimization graph (`SpyreOptimizationGraph`),
plans on it, writes the plan back and drops the graph. It works through states
that each do one step and return the next; see
[Scratchpad Planning](scratchpad_planning.md#entry-point). What depends on the
configuration is the solver type (`configured_solver`): it decides which
decisions `Generate`, the first state, pins on the graph, and which it leaves to
the solve:

| Step | Module | Notes |
|---|---|---|
| `build_optimization_graph` | [optimizer/pins.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimizer/pins.py) | `Generate`: a node per op, joined to what it reads; see [Scratchpad Planning](scratchpad_planning.md#pipeline-position). |
| span-overflow tiling | [scratchpad/coarse_tiling.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/scratchpad/coarse_tiling.py) | `Generate`: `span_overflow_groups` pins the planner's tilings and `apply_pinned_tilings` tiles the ops (`validate_coarse_tile_groups`, `tile_groups`). With `config.ignore_span_overflow_hints` (`SPYRE_INDUCTOR_IGNORE_SPAN_OVERFLOW_HINTS`, default on), only ops in an indirect access are planned. It needs `FixedTiledLayout.device_layout` for physical span arithmetic. Where the solve picks the tilings (`SolverType.plans_span_overflow`: CP-SAT co-optimization with those hints not ignored), `TilingMenus` does this step instead. |
| `plan_sharded_hbm` | [sharded_hbm.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/sharded_hbm.py) | `Generate`: pins the work split of ops on sharded operands to their shard plan, and refuses a sharded read it cannot serve without redistribution. |
| work division | [work_division.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/work_division.py) | `Generate`: pins each op's division on the graph and commits it (`pin_work_divisions`): the cost model's split for a subset of matmuls, the default distribution for the rest. When the co-optimizing LX solve chooses the divisions (`SolverType.divides_work`), it pins nothing and marks the ops for the solve (`divide_later`). Every split meets the op's span floors, which keep each per-core access span within the hardware limit and are computed when a split is chosen. |
| `report_output_layouts` | [parallel_precompile.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/parallel_precompile.py) | `Generate`: in a forked parallel-precompile child, sends the graph's output layouts to the parent; does nothing in any other process. |
| span-overflow menus | [optimizer/optimizer.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimizer/optimizer.py) | `TilingMenus`: `span_overflow_tilings` runs the planner and gives each op it would tile a menu of tilings; `apply_pinned_tilings` tiles the groups the solve cannot take. |
| LX planning options | [optimizer/builder.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimizer/builder.py) | `BuildOptions`, gated by `config.lx_planning`: `anchor_lx_relayout_ownership` fixes the canonical owner order of LX-relayout sources, then `Builder.build` makes the graph's boxes: every place a buffer may live and, where the solve divides the work, every division each op may take. |
| the solve | [optimizer/solver/](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimizer/solver/) | `Decide`: a greedy routine pins every address, or a solver family solves what is left open. If the solve fails without proving the graph infeasible, `Replan` plans the graph again with simulated annealing. |
| `apply_plan` | [optimizer/apply_plan.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimizer/apply_plan.py) | `ApplyPlan`: writes the plan into the lowering, then saves and restores LX around opaque device calls (`LxContextSwitchingPass`) if the solver type asks for it. |
| `elide_proven_read_copies` | [read_copy_elision.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/read_copy_elision.py) | The last step of `apply_plan`: removes copies whose direct-read form is proven equivalent. With `config.lx_planning` off, a state of its own (`ElideReadCopies`) runs it. |

Once stickification has run, every `ComputedBuffer` carries a `FixedTiledLayout`, so the later passes can take device layout into account when making decisions.

For deeper treatment of individual passes see [Working Set Reduction](working_set_reduction.md), [Counted Loops](loop_nodes.md), [Work Division Planning](work_division_planning.md), and [Scratchpad Planning](scratchpad_planning.md).

### Views and Index Translation

Real models lean on views heavily. Here is the RoPE block from Granite:

```python
def rope(cached_freqs, q):
    q_ = q.view(2, 256, 32, 128).view(2, 256, 32, 2, 64)         # B L H 2 D/2
    mul_out = cached_freqs[:, :, None, :, :, :] * q_.unsqueeze(-3)  # B L H 2 2 D/2
    sum_out = mul_out.sum(4, keepdim=True)                        # B L H 2 1 D/2
    return sum_out.flatten(3)                                     # B L H D
```

Two `view` calls, an `unsqueeze`, a reduction, and a `flatten`, all on
the hot path of inference. Materializing a tensor copy at every one of
those view boundaries would erase any benefit from tiling. The rest of
this section walks through how the compiler keeps that from happening.

PyTorch models are full of view operations: `reshape`, `view`,
`transpose`, `permute`, `flatten`, `unsqueeze`, slicing, and so on. A
single transformer block in Granite goes through dozens of them.
On Spyre we want most of these views to cost nothing at runtime;
materializing a copy every time a tensor is reshaped would defeat the
point of tiling.

:::{figure} ../_static/images/spyre-device-views.png
:alt: Worked example of how a shared Inductor index becomes per-tensor device coordinates
:width: 95%
:align: center

A worked end-to-end example. Two tensors with different PyTorch shapes
(`x` is rank-3, `y` is rank-2) both flow through one shared Inductor
index expression. The compiler then lifts that single expression into a
distinct device-coordinate vector for each tensor, and finally
co-simplifies the iteration space so the integer divisions and modulos
collapse into ordinary loop variables. The two tensors end up with
different per-argument dim orders, which SuperDSC handles natively.
:::

Inductor gives us a useful starting point. When it lowers a graph that
involves views, it normalizes everything onto a shared iteration space
and emits a single per-output index expression. For example, this code:

```python
x = torch.rand(50, 10, 200, dtype=torch.float16)
y = torch.rand(500, 200, dtype=torch.float16)

def f(x, y):
    return x.flatten(0, 1) + y

result = torch.compile(f)(x.to("spyre"), y.to("spyre")).cpu()
```

produces an Inductor body that looks roughly like:

```python
var_ranges = {p0: 500, p1: 200}
index0 = 200*p0 + p1

def body(self, ops):
    get_index = self.get_index('index0')
    load   = ops.load('arg0_1', get_index)
    load_1 = ops.load('arg1_1', get_index)
    add    = ops.add(load, load_1)
    store  = ops.store('buf0', get_index, add, None)
    return store
```

Both tensors share `index0` even though `x` was rank-3 and `y` was
rank-2 in the original program: the flatten was absorbed into a single
linear expression `200*p0 + p1`. From here, the Spyre compiler has to
turn that one expression into per-tensor *device* coordinates. There
are three steps.

**1. Lift index expressions to device coordinates.** The host iteration
variables (`p0`, `p1`) describe positions in the PyTorch shape. They
are mapped into per-tensor device coordinate expressions that walk the
tiled, padded device shape. Continuing the example:

| Host vars | x: device shape `[10, 4, 50, 64]` | y: device shape `[4, 500, 64]` |
|---|---|---|
| `{p: 500, s: 200}`, `index0 = 200*p + s` | `[p%10, s//64, p//10, s%64]` | `[s//64, p, s%64]` |

The stick dimension always comes out as a pair of expressions, one for
the tile index (`floor(s/64)`) and one for the intra-stick offset
(`Mod(s, 64)`).

**2. Co-simplify the iteration space and the per-tensor coordinates.**
A naive translation leaves expensive integer divisions in place. The
front-end factors the iteration space so the divisions and modulos
disappear. Splitting `p` into `(q, p)` with `q = p // 10`, `p = p % 10`
gives:

| Iteration space | x | y |
|---|---|---|
| `{p: 10, q: 50, s: 200}` | `[p, s//64, q, s%64]` | `[s//64, q, p, s%64]` |

Each tensor is now indexed with the same iteration variables, but the
expressions inside its coordinate vector are simple and the dim orders
are different per tensor. That is exactly what the SuperDSC IR allows
(`layoutDimOrder_` is per-argument). All of this is held in
[`torch_spyre/_inductor/views.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/views.py)
(`compute_coordinates`, `align_tensors`, `normalize_coordinates`).

**3. Emit the OpSpec.** The simplified iteration space and per-tensor
device coordinates are dropped onto the `OpSpec` and `TensorArg`s. The
"Example: an `add` OpSpec" section in the
[Back-End Compiler](backend.md) doc walks through what one of these
artifacts looks like.

The net result for the user is what you would expect: ops on tensor
views run without cloning whenever the compiler can express the new
layout as a different read pattern over the same storage. When that is
not feasible (for example when a downstream op forces a different stick
dimension), the `insert_restickify` pass adds an explicit re-stick
operation so the rest of the pipeline still sees a clean layout.

### Code Generation

We do code generation in three stages.
1. LoopLevelIR nodes are fused together to form Kernels.
2. Each Kernel is processed by [spyre_kernel.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/spyre_kernel.py)
to convert it to a list of `OpSpec` ([op_spec.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/op_spec.py)).
3. Finally, the [codegen/](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/codegen/)
package translates `OpSpec` into SuperDSC JSON, the input format
for the DeepTools back-end compiler.

Our intent is that the `OpSpec` will capture all important semantic information about the operation in a
more human readable form than the SuperDSC JSON.  Therefore, the `OpSpec` should be the primary artifact
used to understand the output of the front-end compiler.  Inspecting the SuperDSC JSON should only be necessary
when debugging problems in the `codegen` package of the front-end compiler.

## Extending Operations

We extend Inductor to compile Spyre-specific operations by adding Custom Operations.
We modify how existing operations are compiled by adding Spyre-specific decompositions
and lowerings. See [Adding Operations](adding_operations.md) for a step-by-step guide.

### Custom Operations

Spyre-specific operations with no ATen equivalent are defined in
[customops.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/customops.py)
using `@torch.library.custom_op`. Each custom op requires:

1. A signature definition (`@custom_op`)
2. A fake/meta function (`@opname.register_fake`)
3. Either a lowering + `SpyreOpFuncs` entry, or a decomposition that
   removes it from the graph before lowering

### Decompositions

Spyre-specific decompositions are registered with `@register_spyre_decompositions`
in
[decompositions.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/decompositions.py).
Decompositions transform complex ATen operations into simpler primitives
before the graph is lowered to loop-level IR.

### Lowerings

Spyre-specific lowerings to Inductor's LoopLevelIR are defined in
[lowering.py](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/lowering.py)
using the `@register_spyre_lowering` decorator.  This mechanism supports both the replacement
of upstream lowerings and the addition of new lowerings for Spyre-specific custom operations.

## Module Reference

The headline modules above are the ones a contributor reaches for first. The front-end is also made up of a number of smaller modules; the table below names each and points to the source.

| Module | Purpose |
|---|---|
| [`passes.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/passes.py) | The six extension-point classes. It renders the LoopLevelIR before and after the pre-scheduling pipeline via `format_operations` (defined in `pass_utils.py`). |
| [`temp_passes.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/temp_passes.py) | Transitional FX-graph rewrites registered in `CustomPostPasses`: `decompose_addmm`, `mm_to_bmm_pass`, and `bmm_unflatten_pass`. The "temp" name reflects the plan to retire them as upstream Inductor evolves. |
| [`propagate_layouts.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/propagate_layouts.py) | `propagate_spyre_tensor_layouts` and `propagate_mutation_layouts`. Assigns `FixedTiledLayout` to every `ComputedBuffer`. |
| [`split_multi_ops.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/split_multi_ops.py) | `split_multi_ops`. Splits multi-op loop bodies into single-op buffers, materializing constant args as `SpyreConstantFallback`. |
| [`element_arrangement.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/element_arrangement.py) | `validate_ops`, `insert_ea_shuffle`. Validates that op inputs have compatible `ElementArrangement`s, shuffles staggered operands of mixed-arrangement pointwise ops to compatible EA. |
| [`nonstick_dim_order.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/nonstick_dim_order.py) | `reorder_nonstick_dims` and `reorder_nonstick_dims_mutation`. The first pins the indirectly-indexed dimensions of gather and scatter tensors and reorders matmul inputs so the widest non-stick dimension carries the most parallel work during work division, deferring any reorder it cannot execute yet; the second runs after `insert_restickify`, once every buffer has a committed `FixedTiledLayout`, and executes those deferred reorders by rewriting a producer's layout or inserting a relayout copy. |
| [`optimize_restickify.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimize_restickify.py) | Optimizes restickify operations inserted by layout propagation. |
| [`insert_restickify.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/insert_restickify.py) | `finalize_layouts`, `insert_restickify`, `insert_post_mutation_restickify`. Settles tile-structure decisions, adds explicit re-tile ops where adjacent ops disagree on layout, checks that no restickify lands on a mutation target, and handles restickification for slice-mutation buffers. |
| [`hbm_pool_planning.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/hbm_pool_planning.py) | HBM-pool allocation for intermediates not in LX. |
| [`deadcode_elimination.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/deadcode_elimination.py) | `deadcode_elimination` for the pre-scheduling LoopLevelIR. |
| [`work_division.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/work_division.py) | `pin_work_divisions`, `default_division`, `span_floors`, `gated_splits`. Two-pass work division: cost-model matmul division (claims a subset of matmuls) and work distribution (covers the rest). Both start from the op's span floors (`span_floors`), computed where a split is chosen. |
| [`scratchpad/`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/scratchpad/) | What LX planning edits and checks the lowering with: `anchor_lx_relayout_ownership` (in `lx_relayout.py`), the residency rules, boundary clones and drains, span-overflow menus and tilings, and LX context switching. The plan itself is made in [`optimizer/`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/optimizer/). |
| [`propagate_hints.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/propagate_hints.py) | `spyre_hint` context manager, the `DimHint` dataclass, and `collect_spyre_hints` / `recover_spyre_hints` for surviving AOT re-tracing. |
| [`materialize_hinted_views.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/materialize_hinted_views.py) | `materialize_hinted_views`. The first `CustomPrePasses` step: gives an explicitly row-partitioned dense subview of an `aten.mm` result its own compact storage (via a clone) so an LX view-ownership request lowers through existing clone planning. Gated on the LX planning flags. |
| [`propagate_named_dims.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/propagate_named_dims.py) | `declare_tensor_dim`, `name_tensor_dims`, `propagate_named_dims`, and `assign_dim_hints`. Propagates named-dim metadata through the op graph and lowers `spyre_hint` scopes to per-op `DimHint` lists. |
| [`loop_tiling_lowering.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/loop_tiling_lowering.py) | `build_loop_tiling_plan`, `lower_loop_tiling`, `tile_groups`. Wraps each span-overflow or solver-chosen tiling group in a counted loop, scales per-iteration ranges, and adds the copy-out, fill and combine ops at the loop boundary. Helpers live in `loop_tiling_common.py` and `coarse_tile.py`. |
| [`coarse_tile_span_overflow.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/coarse_tile_span_overflow.py) | `span_overflow_groups`. Derives coarse-tile groups for ops whose per-core span exceeds the hardware limit, using device layout. |
| [`dedup_constants.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/dedup_constants.py) | `dedup_and_promote_constants`. Deduplicates identical constants in the LoopLevelIR. |
| [`loop_facts.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/loop_facts.py) | The read API for loop facts (`enclosing_loops`, `counted_loop_path`, `is_looped`, `read_advance`, ...), answered from the `LoopNode`s. |
| [`loop_node.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/loop_node.py) | `LoopNode` (a counted loop held as one `ir.Operation` in `graph.operations`, with its body ops nested inside), `LoopMember` (the lowering's build-time record), `GuardedOperations` (what `graph.operations` is during pre-scheduling: it refuses plain iteration, so a pass names its read with `flat_view`, `walk_ops`, `all_ops` or `top_level`), `OpsView` (the read-only flat view), the edit helpers (`insert_before`, `replace_op`, `record_member`, ...), and `expand`. |
| [`loop_scheduler.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/loop_scheduler.py) | `LoopSchedulerNode` (a `CountedLoopSchedulerNode` subclass that presents one `LoopNode` to Inductor's Scheduler as a single node), `SUPPORTED_RELEASES`, and `loop_scheduler_supported` / `refuse_release`. |
| [`loop_carries.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/loop_carries.py) | Loop-carry handling: applies each declared loop carry by turning its update into an in-place write before layout propagation. |
| [`loop_checker.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/loop_checker.py) | `check_loops`, `find_violations`, `LoopStructureError`. Validates loop structure after each pre-scheduling pass. |
| [`loop_facts.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/loop_facts.py) | `LoopLevel`, `enclosing_loops`, `loop_depth`. Accessors that read loop structure for the scheduler and cost model. |
| [`dtype_ops.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/dtype_ops.py) | `DtypeOpTable`. Lookup table mapping PyTorch dtype pairs to Spyre hardware dtype-conversion operators. |
| [`pass_utils.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/pass_utils.py) | Shared helpers for the pre-scheduling pipeline, including symbol-keyed work-division ownership and final Scheduler-boundary `splits_by_index_coeff` / `apply_splits_from_index_coeff` transport helpers. |
| [`views.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/views.py) | `compute_coordinates`, `align_tensors`, `normalize_coordinates`, `Term`, `matching_dim`. Coordinate computation for memory-dep expressions and tensor alignment for fused kernels. Used by `spyre_kernel.py` and `work_division.py`. |
| [`multi_dim_reduction_pass.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/multi_dim_reduction_pass.py) | `decompose_multi_dim_reductions`. Splits a multi-dim reduction into a sequence of single-dim reductions. Not currently registered in any pass pipeline. |
| [`op_spec.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/op_spec.py) | `OpSpec`, `TensorArg`, `UnimplementedOp`. The high-level per-operation artifact emitted by `spyre_kernel.py`. |
| [`provenance.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/provenance.py) | `build_debug_handle`. Source-to-kernel provenance: builds `DebugHandle` / `SourceLoc` from `ComputedBuffer.origins`, consumed by `spyre_kernel.py` and serialized into SuperDSC as `debug_handle_`. |
| [`spyre_kernel.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/spyre_kernel.py) | Converts a fused kernel into a list of `OpSpec`s. |
| [`padding.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/padding.py) | `insert_restickify_padding`, `insert_bmm_padding`. Pads restickify ops and `mm`/`bmm` operands to satisfy hardware alignment. |
| [`fusion.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/fusion.py) | `spyre_fuse_nodes`. Post-fusion scheduler pass. |
| [`wrapper.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wrapper.py) | `SpyrePythonWrapperCodegen`. The host-code generator that produces the Python wrapper around device kernels. |
| [`codegen/`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/codegen/) | `superdsc.py` (`SDSCArgs`, `SDSCSpec`, `parse_op_spec`, `compile_op_spec`, `_get_padded_iteration_space`, `_get_op_dim_labels`), `compute_ops.py` (`generate_sdsc`), `bundle.py` (`generate_bundle`, emits `scf.for` for coarse-tiling `LoopSpec` trees). Translates `OpSpec` into SuperDSC JSON for the back-end compiler. |
| [`core_mapping.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/core_mapping.py) | `core_to_slice_mapping`. Maps `core_id` values to work-slice offsets during SuperDSC emission. |
| [`enforce_indirect_access_layout.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/enforce_indirect_access_layout.py) | `enforce_indirect_access_layout`. Constrains the layout of tensors consumed by indirect (gather-style) access. |
| [`config.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/config.py) | Spyre-specific Inductor configuration. The module attributes `sencores`, `lx_planning`, and `dxp_lx_frac_avail` are populated from the `SENCORES`, `LX_PLANNING`, and `DXP_LX_FRAC_AVAIL` environment variables. |
| [`ir.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/ir.py) | `FixedTiledLayout`, `SpyreConstantFallback`, `SpyreEmptyFallback`, `SpyreReduction`. Core IR types used throughout the pre-scheduling pipeline. |
| [`choices.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/choices.py) | Spyre-specific `InductorChoices` overrides (e.g. reduction split heuristics). |
| [`errors.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/errors.py) | `Unsupported` exception class for ops or configurations not yet handled by the Spyre backend. |
| [`indirect_access.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/indirect_access.py) | Indirect-access helpers for gather/scatter ops on `OpSpec`. |
| [`span_overflow_hint_analysis.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/wsr/span_overflow_hint_analysis.py) | `plan_span_overflow_tile`, `SpanOverflowTilePlan`. Generates coarse-tiling hints for ops whose per-core span exceeds the hardware limit. |
| [`constants.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/constants.py) | Shared constants: `DEVICE_NAME`, `BATCH_MATMUL_OP`, `TOPK_OPS`. |
| [`logging_utils.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/logging_utils.py) | `get_inductor_logger` and Spyre Inductor logging setup. |

`torch.compile(..., dynamic=True)` is refused on Spyre with an `Unsupported` error. The check runs inside the backend compile, so the caller sees it as `torch._dynamo.exc.BackendCompilerFailed` wrapping `Unsupported`, with the message `Spyre backend does not support: torch.compile(dynamic=True)`. It makes every dimension of every input symbolic with no declared range, and Spyre resolves such a symbol to the size of the call being compiled, so it only ever produced a fixed-size binary per input shape. To enable dynamism, declare the varying dimension on the tensor and compile with the default `dynamic=None`, e.g. `x = x.to("spyre", dynamic={0: dict(min=32, max=576, granularity=32)})`.
