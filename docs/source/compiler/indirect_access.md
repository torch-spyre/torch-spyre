# Indirect Access (Gather)

This page describes how Torch-Spyre compiles *indirect* tensor accesses —
operations like `aten.index` where the row of a data tensor is selected by a
value loaded at runtime from a separate index tensor.

**Quick navigation:**

- [What is indirect access?](#what-is-indirect-access)
- [How Inductor represents indirect access](#how-inductor-represents-indirect-access)
- [The challenge: coordinates that depend on runtime values](#the-challenge-coordinates-that-depend-on-runtime-values)
- [Solution: range and substitution for indirect symbols](#solution-range-and-substitution-for-indirect-symbols)
- [Pipeline walkthrough](#pipeline-walkthrough)
- [Stick compatibility for index tensors](#stick-compatibility-for-index-tensors)
- [Op spec layout](#op-spec-layout)
- [Fusion](#fusion)
- [Current limitations](#current-limitations)
- [Multi-Core Work Division](indirect_access_work_division.md)

---

## What is indirect access?

A gather reads a value tensor at a row determined by a *runtime-loaded* index:

```python
# x: float16 [M, N], i: int32 [P, Q]
# result: float16 [P, Q, N] — row i[p,q] of x, for each (p,q)
result = x[i]         # aten.index
result = x[i].exp()   # aten.index fused with aten.exp
```

---

## How Inductor represents indirect access

Inductor lowers `aten.index` to a `Pointwise` node whose `inner_fn` calls
`ops.indirect_indexing()` to convert a loaded value into a loop index:

```
load(index_tensor, ...)        → tmp0   (int32 value)
indirect_indexing(tmp0, ...)   → i_sym  (used as row address)
load(value_tensor, i_sym * N + c2)
```

In the resulting `MemoryDep`, the index expression for the value tensor
contains a symbol (e.g. `tmp0`) that is **not** present in `dep.ranges` —
it has no static loop bound because it is resolved only at runtime.
`MemoryDep.is_indirect()` returns `True` for such deps.

---

## The challenge: coordinates that depend on runtime values

Every stage of the Spyre compilation pipeline — stick compatibility checking,
`normalize_coordinates`, `align_tensors`, and op spec generation — works with
*device-coordinate expressions*: symbolic formulas that map iteration variables
`(c0, c1, ...)` to positions in the on-device tiled layout.

For a direct access these formulas contain only loop variables.  For an
indirect access, one coordinate of the value tensor contains `tmp0`, which
represents a value that only the *hardware* will know at runtime.  Without
special handling every stage that computes or checks coordinates would either
crash, silently skip the symbol, or produce wrong layout decisions.

---

## Solution: range and substitution for indirect symbols

`compute_coordinates` needs two things to handle an indirect symbol correctly:
its **range** (to place it in the right device dimension) and a **substitution**
(to replace the opaque symbol with a named expression for later stages).
These are handled by two separate optional parameters.

### Range for indirect symbols: `indirect_sizes`

`compute_coordinates` accepts an optional `indirect_sizes: dict[Symbol, int]`
parameter.  When a free symbol in the index is not in `var_ranges`,
the function looks it up here to get its range.

Indirect symbols have no entry in `dep.ranges` — their range is the `size`
argument passed to `ops.indirect_indexing()` at lowering time, baked into the
`inner_fn` closure and not visible in the printed IR.  How `indirect_sizes` is
built differs between pipeline stages:

| Stage | Symbol name | Source |
|---|---|---|
| Pre-scheduler (`propagate_layouts`) | `tmp0`, `tmp1`, … (Inductor-assigned) | `indirect_info_from_op(op).load.sizes` in `pass_utils.py` — re-executes `inner_fn` via `_IndirectIndexFinder`, which intercepts `indirect_indexing()` calls and captures the size argument |
| Post-scheduler (`SpyreKernel`) | `indirect0`, `indirect1`, … (Spyre-assigned) | `SpyreKernel.indirect_sizes` — populated by `SpyreKernelOpsHandler.indirect_indexing()` during kernel body execution; passed to `compute_coordinates` from `create_tensor_arg` |

If `indirect_sizes=None` is passed — as is the case for structural callers that
only check stick compatibility or layout shape — the indirect symbol is silently
skipped and its contribution is left as zero in the output coordinates. If
`indirect_sizes` is a dict but does not contain a symbol that appears in the
index, `Unsupported` is raised immediately rather than producing silently wrong
coordinates.

### Naming indirect symbols: `IndirectAccess`

Once `tmp0` is placed in the correct device dimension, the coordinate
expression still contains the raw symbol.  Later stages and the backend need
to know which buffer supplies the runtime value.  The solution is
`IndirectAccess`, a sympy `Function` subclass defined in
[`op_spec.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/op_spec.py):

```python
class IndirectAccess(Function):
    """IndirectAccess(tensor_name) — value loaded from that tensor at the current point."""
```

`IndirectAccess('arg1_1')` means *"the value loaded from the buffer named `arg1_1`
at the current iteration point"*.  It is an opaque sympy atom that survives
`sympify` round-trips and can be carried through arithmetic expressions without
being evaluated.

#### Building the substitution dict

Two helpers in
[`pass_utils.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/pass_utils.py)
produce a `{indirect_sym → IndirectAccess(name)}` substitution dict, depending on
the pipeline stage:

| Helper | When to use | How it works |
|---|---|---|
| `indirect_info_from_op(op).markers` | Pre-scheduler (`propagate_layouts`) | Re-executes `inner_fn` via `_IndirectIndexFinder` to discover which buffer's load fed each indirect symbol |
| `indirect_access_subs_from_kernel(indirect_vars)` | Post-scheduler (`SpyreKernel`) | Reads `SpyreKernel.indirect_vars`, which `SpyreKernelOpsHandler.indirect_indexing()` populates live during codegen |

Both return the same dict shape, so every downstream caller sees a uniform
interface regardless of when it runs.

#### Applying the substitution

`compute_coordinates` (in
[`views.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/views.py))
accepts an optional `indirect_access_subs` parameter.  After computing the
coordinate expressions in the normal way it applies the substitution:

```python
if indirect_access_subs:
    coordinates = [c.xreplace(indirect_access_subs) for c in coordinates]
```

This replaces `tmp0` with `IndirectAccess('arg1_1')` in the affected coordinate,
giving a gather-aware expression that all later stages can handle.

The `device_coordinates` wrapper in `pass_utils.py` forwards the parameter
to `compute_coordinates`, so callers in `propagate_layouts.py` and
`spyre_kernel.py` only need to pass the dict through one function.

---

## Pipeline walkthrough

The gather `x[i]` with `x: float16 [128, 256]` and `i: int32 [3, 192]` passes
through the following stages.

### 1. propagate_layouts (pre-scheduler)

`compute_layouts` is called for the `Pointwise` node.  Reading the `sizes` and
`markers` of `indirect_info_from_op(op).load` re-executes `inner_fn`
via `_IndirectIndexFinder` to recover the size and the source buffer name for
`tmp0`.

The resulting device coordinates (logged when `TORCH_LOGS="+inductor"` is set)
show the substitution explicitly:

```
input[1] name=arg0_1  (value tensor x)
  device_coordinates=[floor(d2/64), tmp0, Mod(d2, 64)]
    ->  [floor(d2/64), IndirectAccess(arg1_1), Mod(d2, 64)]
```

The `IndirectAccess` coordinate is passed through `normalize_coordinates` as an
opaque `Term(var=None, offset=IndirectAccess(...))` and through `align_tensors`
unchanged.

### 2. SpyreKernel codegen (post-scheduler)

`SpyreKernelOpsHandler.indirect_indexing()` intercepts the `indirect_indexing`
call during `inner_fn` execution and stores both the source `TensorAccess` and
the size:

```python
sym = sympy_index_symbol(f"indirect{self.kernel._indirect_var_count}")
self.kernel._indirect_var_count += 1
self.kernel.indirect_vars[sym] = index_var   # TensorAccess for arg1_1
self.kernel.indirect_sizes[sym] = int(size)
```

`indirect_access_subs_from_kernel(self.indirect_vars)` converts `indirect_vars`
to `{sym: IndirectAccess(Symbol('arg1_1'))}`, and `self.indirect_sizes` is
passed directly — both go to `compute_coordinates` from `create_tensor_arg`.

### 3. Op spec generation

`SpyreKernel` emits the index tensor as the **first** `TensorArg` in the op
spec with `name='arg1_1'` set.  This name is what `IndirectAccess('arg1_1')` refers
to in the value tensor's coordinates:

```python
TensorArg(
    is_input=True, arg_index=0, device_dtype=DataFormats.IEEE_INT32,
    device_size=[1, 6, 3, 32],
    device_coordinates=[0, floor(c1/32), c0, Mod(c1, 32)],
    name='arg1_1',
),
TensorArg(
    is_input=True, arg_index=1, device_dtype=DataFormats.SEN169_FP16,
    device_size=[1, 4, 128, 64],
    device_coordinates=[0, floor(c2/64), IndirectAccess('arg1_1'), Mod(c2, 64)],
),
```

The backend compiler reads `IndirectAccess('arg1_1')` as: *"load this tensor's row
index from the tensor named `arg1_1` at the current iteration point"*.

### 4. Wrapper serialization

`SpyreKernel._codegen_op_spec_list` serializes `IndirectAccess` expressions
using a dedicated branch of `sympy_str`:

```python
if isinstance(x, IndirectAccess):
    name_sym = x.args[0]
    return f"IndirectAccess('{name_sym}')"
```

The generated wrapper imports `IndirectAccess` from `op_spec` so the op spec
survives `eval`/`sympify` round-trips at kernel load time.

---

## Stick compatibility for index tensors

The standard stick-compatibility check (`compute_restickify_needed`) compares
stick-dimension expressions across input and output tensors to decide whether
a restickify pass is needed.  Index tensors must be excluded from this check:
their loaded *values* determine an address, not a position in the output, so
constraining their stick layout to match the output would be incorrect.

`compute_restickify_needed` accepts an optional `op` parameter.  When
provided, it calls `indirect_index_dep_names(op)` and returns `(False, None)`
immediately for any dep whose name is in that set:

```python
if op is not None and in_dep.name in indirect_index_dep_names(op):
    return False, None
```

The same exclusion is applied in `_multi_arg_pointwise_layouts` when
collecting stick expressions:

```python
indirect_index_names = indirect_index_dep_names(op)
stick_exprs = {
    device_coordinates(stl, arg.dep)[-1]
    for arg in args
    for stl in arg.layouts
    if arg.dep.name not in indirect_index_names
    and device_coordinates(stl, arg.dep)[-1] != 0
}
```

---

## Non-stick dimension order

Stick compatibility settles which dimension is the stick. Indirect access adds
a second, independent layout requirement on the non-stick dimensions: the
indexed dimension of a gather value tensor, and the scattered dimension of a
scatter destination, must sit at device position 0. This is a hardware
requirement of how the indexed address is formed, so it holds regardless of the
stick choice.

:::{figure} ../_static/images/indirect-access-dim-order.svg
:alt: reorder_nonstick_dims moves the indexed dimension of a gather or scatter tensor to device position 0, ahead of the other non-stick dimensions.
:width: 90%
:align: center

`reorder_nonstick_dims` pins the indexed dimension to device position 0,
whatever its position in the tensor's logical dimension order.
:::

Three passes enforce it, in pipeline order:

- `reorder_nonstick_dims` (phase 1) records the position-0 constraint for gather
  and scatter tensors in `pinned_dims` while layouts are still being chosen, and
  its phase 2 performance reorders respect those pins. Cases that need a copy
  node, graph inputs and scatter mutation destinations, are deferred.
- `reorder_nonstick_dims_mutation` runs after `insert_restickify`, once every
  buffer has a committed `FixedTiledLayout`, and executes the deferred reorders
  by rewriting a producer's layout or inserting a relayout copy.
- `enforce_indirect_access_layout` runs after `insert_restickify` and checks that
  a gather value tensor's committed dim order places the indexed dimension at
  position 0; where it does not, it rewrites the producer's output layout or
  inserts a `spyre.restickify` copy in the required layout.

See [Layout Optimization](layout_optimization.md) for where
`reorder_nonstick_dims` and `reorder_nonstick_dims_mutation` sit in the full
pre-scheduling sequence.

---

## Op spec layout

A gather whose consumer is a Spyre pointwise op fuses with it into a **single**
op spec: the index tensor is a named input and the value tensor's coordinates
carry the `IndirectAccess` expression. `x[i].exp()` is one `exp` op spec.

A gather that cannot fuse produces **two** op specs:

1. **identity** — copies gathered rows from the value tensor into a
   temporary buffer using `IndirectAccess` coordinates.
2. **exp** (or whichever op follows) — reads that buffer with direct
   coordinates.

The argument ordering rule for op specs that contain an index tensor is:

1. Index tensor(s), in buffer-name order, each with `name` set.
2. Value tensor(s), in the order they appear in the computation.
3. Output tensor.

The helper `_is_indirect_index_arg` identifies index-role args post-hoc by
scanning other args' coordinates for `IndirectAccess` atoms whose name matches.

---

## Fusion

A gather stays inlineable, so Inductor splices its `inner_fn` into the consumer.
So does a pointwise producer whose only use is as the value tensor of a gather.
Both are set up by `indirect_fusion_patches` in
[`indirect_fusion.py`](https://github.com/torch-spyre/torch-spyre/blob/main/torch_spyre/_inductor/indirect_fusion.py),
which states the rules in its module docstring. Every other op is still realized
when it is lowered. Nothing names a gather or scatter op:

- A node is a gather when the `Pointwise` just built for it has more indirect
  symbols (`is_indirect`, from `torch._inductor.dependencies`) in its reads than
  the producers inlined into it.
- A producer fuses into a gather (`_feeds_a_gather`) when its only use is a
  non-mutating op that is neither pointwise nor a reduction, takes the producer
  as its first argument once, and takes only integer tensors besides. `_run_node`
  checks that guess against the lowered IR and raises `Unsupported` if the
  consumer turns out not to be a gather.

**Rule: at most one indirect access per op spec.** `_run_node` enforces it
before each node is lowered. An op tagged `pointwise` or `reduction` may inline
one indirect access; any other op (a gather, a scatter, a matmul) may inline none.
Of the inlineable gathers feeding the node, the first that fits stays inlined and
the rest are realized into buffers. So:

- `x[i].exp()`, `x[i] + 1.0`: one op spec.
- `x[i] + x[j]`, `x[i] + y[j]`: one gather is fused into the `add`; the other is
  an `identity` op spec before it.
- `x.exp()[i]`: one `exp` op spec whose input carries the `IndirectAccess`. Only
  the last producer in a chain fuses: in `x.abs().neg().exp()[i]`, `abs` and
  `neg` stay separate op specs.
- `x[j].exp()[i]`: the second gather is an `identity` copy, because fusing both
  would put two indirect accesses in one op.
- `x[y[i]]`, `x[i]` feeding a matmul or a scatter: the inner gather is an
  `identity` copy.
- `(w[i] * s[:, None, None]).sum(0)`: the gather is realized, because `s` is
  broadcast along the trailing dim and the gather cannot share its stick.
- `x[i].float()`, `x[i].sin()` (which decomposes into casts): the gather is
  realized first, as an `identity` copy. Fusing a gather into a dtype cast gives
  wrong values (`x[i].float()` is off by about 1), so `_run_node` gives a cast a
  budget of zero.

Scatters and matmuls are not fused into a gather here.

---

## Current limitations

- Only 1-D index tensors (a single indirect symbol per data dep) are supported.
- Scatter index tensors (`aten.scatter_`, `aten.index_put_`) are detected via
  `_find_scatter_index_buf_names` and excluded from stick compatibility checks.
  A runtime-indexed scatter carried through a counted loop is supported; see the
  partial-scatter-carry section of
  [Working Set Reduction](working_set_reduction.md).
- At most one indirect access is fused into an op. Scatter (`index_put`)
  fusion is not done.
