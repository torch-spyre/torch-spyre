# Working Set Reduction - Design Document

Working set reduction decomposes operations or sequences of operations into
loops doing computations in a piecewise manner, for instance decomposing a
large matrix multiplication `x @ y` into a series of multiplications on groups
of `x`'s rows. The resulting operations operate on smaller tensors with the
following benefits:

- Smaller tensors help alleviate hardware limitations with respect to per-core,
  per-tensor DDR/HBM access span.
- Smaller tensors help reduce memory bandwidth pressure by making it possible
  to keep tensors in scratchpad memory.

This document motivates and walks through the working set reduction approach
adopted in torch-spyre.

**Quick navigation:**

- [Approach](#approach)
- [`for_each_tile`: an explicit, co-indexed tiling loop](#for_each_tile-an-explicit-co-indexed-tiling-loop)
- [Example: tiling `y = a + b; z = y * c`](#example-tiling-y--a--b-z--y--c)
- [Composing and nesting](#composing-and-nesting)
- [Implementation](#implementation)
- [Related documents](#related-documents)

## Approach

We intend to support both implicit (compiler generated) and explicit (source
code driven) working set reduction. Explicit working set reduction lets us
decouple the effort on working set reduction heuristics from downstream tasks
(intermediate representations, analyses, and transformations). Eventually, the
combination of the two can result in better performance and productivity than
either solution in isolation.

The classic illustration is a matrix multiplication. Given `z = x @ y` with
`x: [M, K]` and `y: [K, N]`, multiple tiling choices are valid: tile `x`
along `M`, tile `y` along `N`, tile both, or tile the reduction axis `K`.
Tiling along non-reduction axes produces independent output tiles. Tiling
along the reduction axis is qualitatively different: each tile produces a
partial sum, and an extra accumulation step combines them.

:::{figure} ../_static/images/wsr/matmul-tiling-options.png
:alt: Four tiling options for z = x @ y
:width: 760px
:align: center

Tiling options for a matrix multiplication. Options 1-3 tile non-reduction
axes; each tile is independent. Option 4 tiles the reduction axis K and
introduces an extra accumulation step.
:::

The explicit frontend for this is **`for_each_tile`**, a prototype
higher-order op (torch-spyre#3965) that expresses a tiling loop directly at
the source level.

## `for_each_tile`: an explicit, co-indexed tiling loop

`for_each_tile` is `scan` with the tiling made explicit: **one co-indexed loop
level** that reduces every operand to a per-step tile (a narrow view, a whole
invariant, or a gathered pool row), threads an optional carry, and optionally
lays each step's result tile back into a full-size output along one axis.

```python
def for_each_tile(
    body,
    operands,
    *,
    dims,
    tile_size: int,
    init=None,
    out_dim=None,
    out=None,
    reverse: bool = False,
):
    """Run `body` once per tile over a co-indexed tiling of `operands`.

    Args:
        body: ``(carry, tiles) -> (next_carry, out_tile)``. ``tiles`` arrives in
            operand order, each operand already reduced to its per-step tile.
            ``next_carry`` is ignored in map mode (``init=None``) and ``out_tile``
            in reduction mode (``out_dim=None``). Same restriction as ``scan``:
            the body may not alias input to output or output to output.
        operands: flat sequence of every input -- sliced, gathered and invariant.
        dims: per-operand tile spec as a tuple, or a single spec broadcast to all of
            them. ``int d`` slices the operand into ``tile_size``-wide contiguous views
            along ``d``, ``tile_size`` shared by every such entry; ``None`` passes it
            whole every step; ``Gather(axis, index)`` takes one pool row per step;
            ``Slice(dim, extent)`` is the same contiguous slicing as ``int d``, but
            with its own ``extent`` instead of sharing ``tile_size`` -- for an operand
            that needs a different per-trip width than the rest, e.g. one row of a
            per-step scale/lookup table alongside operands tiled much wider.
        tile_size: the tile's size along each tiled axis for every plain ``int d`` dims
            entry. The loop's trip count is derived: ``shape[dim] // tile_size`` per
            such sliced operand, ``shape[dim] // extent`` per ``Slice``, ``len(index)``
            per gathered one. All of them must agree.
        init: carry init (tensor or pytree of tensors); ``None`` means no carry.
        out_dim: ``int d`` lays step ``i``'s tile at ``narrow(d, i*extent, extent)``
            of each returned output leaf. Tiles may be a tensor or a pytree of
            tensors. ``None`` means the body emits no tile. With ``out``, also
            ``Gather(axis, index)``: step ``i``'s tile is written at the rows
            ``index[i]`` names along ``axis``.
        out: the caller's destination for the output tiles, written in place and
            returned; see "Writing into a caller-owned output" below.
        reverse: visit tiles high to low. The output still lands in natural order.

    Returns:
        ``(final_carry, out)``, either of which is ``None`` for the unused mode.
    """
```

`dims=`/`tile_size=` directly describe the tiling of the arguments passed to
`for_each_tile` itself, and the trip count is derived from the operand
shapes rather than supplied by hand. Four kinds of operand are supported
per the `dims` entry:

- **Sliced** (`dims[i]` is an `int`): the operand is cut into `tile_size`-wide
  contiguous views along that dimension; step `i` sees
  `narrow(dim, i * tile_size, tile_size)`. `tile_size` is shared by every
  `int` entry in the same call.
- **Sliced, own extent** (`dims[i]` is a `Slice(dim, extent)`): the same
  contiguous narrowing as the plain-`int` form, but with its own `extent`
  instead of sharing `tile_size` -- for an operand that needs a narrower (or
  wider) per-trip view than the rest, e.g. one row of a per-step scale table
  alongside operands tiled much wider. A bare `Gather` index cannot be
  stepped per-trip on Spyre outside a nested `for_each_tile` (see
  `SpyreKernel._check_indirect_index_step` below); `Slice` sidesteps that
  entirely for an operand whose per-trip selection is just "the next
  `extent`-wide chunk," with no index tensor needed at all.
- **Invariant** (`dims[i]` is `None`): the operand is passed whole, unchanged,
  every step.
- **Gathered** (`dims[i]` is a `Gather(axis, index)`): step `i` sees one row
  of a pool tensor, selected by `index[i]` along `axis`
  (`pool.index_select(axis, index[i])`).

`init`/`out_dim` cover the two directions data can cross the loop boundary
that a purely elementwise tiling doesn't need: `init` threads a **carry**
(e.g. a running accumulator) from one step to the next, and `out_dim` lays
each step's output tile back into the correct slice of a full-size result.
Either can be `None` independently: a pure reduction has no `out_dim`; a
pure per-tile map has no `init`.

Output leaves may have different ranks; `out_dim` is normalized separately for
each leaf and must name an existing axis in every output tile. Scalar output
tiles have no axis to concatenate; return a length-one tensor instead.
As with `scan`, output leaves must not alias inputs or one another: returning
`(y, y)` for a computed tile `y` is invalid; use `(y, y.clone())` instead.

A tile whose extent along the stick dimension is neither a whole number of
sticks nor an even divisor of one (96 fp16 elements, 1.5 sticks) starts most
trips mid-stick. `propagate_spyre_tensor_layouts` gives each such read and
write a layout on which every trip starts on a stick boundary: the stick moves
to another dimension when the tensor has one, and otherwise the tensor takes
the sparse layout, one stick per element. A 1-D stacked output of such tiles
therefore takes 64 times its dense size in fp16. Tiles of whole sticks keep
the dense layout. When no layout fits, the compile fails with `Unsupported`
rather than returning wrong values (issue #6898).

A functional `index_copy` into a carried output preserves its caller's initializer.
The compiler removes a full carry clone only when its addresses, shape, strides
and offset are unchanged, including the scatter target's view, and no other body
operation still reads the old carry placeholder. Later readers of the old value
are redirected to a pre-update snapshot by `splice_while_loop` before this check.
If the scatter destination needs a layout conversion, both the copy-in and
copy-back remain inside the counted loop so other carry readers see each update.

For a counted loop over an int32 index table `[trips, rows]`, each visited row
must begin at a stick boundary and its sticks must be adjacent. With `rows` a
multiple of 32, use a `SpyreTensorLayout` with
`device_size=[trips, rows // 32, 32]` and `stride_map=[rows, 32, 1]`. A default
interleaved layout such as `[rows // 32, trips, 32]` inserts other trips between
the row's sticks and is unsupported when both outer axes have extent greater
than one. `SpyreKernel._check_indirect_index_step` rejects this layout during
code generation; it previously could produce incorrect rows without an error.

An accumulator carry is declared, not rewritten, by `splice_while_loop`: a
`LoopCarryRecord` on the carry's storage (its initial buffer, or the pre-loop
copy of it when the initial buffer is not private to the loop) and on its
update names both, and the spliced body stays pure, with the loop's result the
update's own buffer. The `apply_loop_carries` pass, which runs just before
layout propagation, then makes the update an in-place write of the storage and
sends every reader of the update to the storage, so every later pass sees the
carry in place. Until then, `deadcode_elimination` judges a declared update
like the mutation it will become: it is live while its storage is.

Partial scatter carries deliberately have no `LoopCarryRecord`: that record
opts full-buffer accumulators into LX residency. Their write is made in place
at the splice. Scatter destinations remain
in HBM, with mutation dependencies preserving their lifetime across iterations,
including when `LX_PLANNING=1` and `HBM_POOL_PLANNING=1`.

Set `SPYRE_BACKEND_LOOP_UNROLL=0` before importing torch-spyre to preserve counted
loops in the SDSC-bundle backend. Unrolling is enabled by default. Values
`1`/`true`/`yes` enable it and `0`/`false`/`no` disable it (case-insensitive).
Invalid values raise an error.

Python callers can override the resolved setting during compilation:

```python
from torch_spyre._inductor import config

with config.patch(backend_loop_unroll=False):
    result = compiled_model(inputs)  # First call triggers compilation.
```

The resolved boolean is included in the kernel cache key and passed explicitly
to each compile worker as `dbo-opt --enable-loop-unroll=0` or `1`. Equivalent
environment spellings share a cache key; changing the effective setting cannot
reuse an artifact compiled with the other setting. This controls the SDSC-bundle
frontend only, not the direct `--from-ktir` path or every loop optimization.
Preserving device loops requires autopilot; Deeptools rejects disabling unrolling
with `DT_OPT=autopilot=0`.

For compiled SDPA, maps over batch, head, group, or query positions use this
carry-free form when K/V fits in one block: each map body computes stable
softmax over its complete K/V range. Only a scan over multiple K/V blocks
needs online-softmax running maximum, denominator, and output carries.

The SDPA tile selector (`_select_sdpa_tiling` in `decompositions.py`) admits
a plan only if its resident floor fits in LX: the two co-live score tiles
(the QK^T output and its exponentials), plus the scaled query, output carry,
and per-block P@V for a multi-block scan. A spilled score costs far more than
its HBM bytes, so such plans are rejected rather than priced. The selector also
limits compilation to two nested maps and 1024 tile iterations, guarding against
excessive default loop unrolling. If those limits leave no plan whose floor fits,
it takes the buildable plan that spills the fewest score tiles; coarse tiling
remains only for shapes with no buildable plan. Overflow above the floor is not
charged: across the measured plans it
had no measurable cost. The admitted plans are ranked by predicted device time
from four measured terms: a fixed cost per outer map tile, an extra cost per
tile when the plan splits query rows, the query-shaped carry each K/V scan
step reads and writes, and HBM traffic that depends on the plan (K/V replay
and head-tile staging). The coefficients come from forced-plan timings over
full and chunked prefill, including Gemma 4 global and sliding layers. The
selector chooses tiles before scratchpad planning, so it can only estimate the
allocator's placement; a placement-aware selector would remove that gap.

Sliding-window attention (`_select_swa_tiling`) applies the same resident
floor to its per-query-block K/V window and takes the fewest blocks whose
floor fits: each extra block adds a scan step that rescales the output carry.
A tiling that covers the window exactly with an odd number of blocks is
skipped, because the K/V loop then slices the cache view directly and its
strides are not divisible by the tile count.

### Writing into a caller-owned output (`out=`)

With `out=`, the caller passes the tensor the output tiles must end up in, and
every step writes its tile into it in place. No stacked per-step output is
materialized, and neither is the full-output fold copy that `out_dim != 0`
otherwise costs. The call returns `out` itself.

```python
with torch.inference_mode():
    # KV-cache write: step i scatters its rows into kv_pool[slots[i]].
    for_each_tile(
        body, (values,), dims=0, tile_size=1, out_dim=Gather(0, slots), out=kv_pool
    )
    # Tile i lands at dest[64*i : 64*(i+1)].
    for_each_tile(body, (x, w), dims=(0, None), tile_size=64, out_dim=0, out=dest)
```

- `out_dim=d` (an `int`): step `i`'s tile lands at `narrow(d, i*extent, extent)`
  of every `out` leaf, which must be at least `trips * extent` long along `d`.
  Anything past that keeps its value, so a scratch reserved for the largest
  trip count can be passed whole.

- `out_dim=Gather(axis, index)`: step `i`'s tile lands at the rows `index[i]`
  names along `axis`. `index` is `[trips]` (one row per step) or
  `[trips, rows]` (`rows` rows per step). A row named more than once is
  written once per mention, in no defined order, so it is well defined only
  when every such write carries the same value, as for pad lanes clamped to
  the last real row. `index` may also be an operand sliced one row per step
  (`dims=0`, `tile_size=1`); the loop then reads it once. On Spyre the
  per-trip index row follows the index-table rules above: use
  `[trips, rows]` with `rows` a multiple of 32.
- `out` leaves match the body's output tiles in flattened order, with the same
  dtype and the tile's shape on every other axis.

The destination is written through `scan`'s input mutation: it reaches the loop
as an additional input that the body updates with `index_copy_`, and the splice
binds that write to the caller's buffer. Hence:

- Grad mode must be disabled (`torch.no_grad()` or `torch.inference_mode()`).
- An `out` leaf must not share storage with an operand or with another `out`
  leaf. A shared storage with an operand the loop reads whole is rejected at
  trace time.
- `out=` is rejected in a decomposition (see below). There the scan is emitted
  below functionalization, so the write would be an undeclared side effect.
  A decomposition returns its result, or carries the destination and updates it
  with a functional `index_copy`.
- With `active_count`, `out_dim` must be a `Gather`. On CPU every trip runs, so
  an int `out_dim` would write the trips past the count into rows of `out` that
  Spyre leaves alone. A `Gather` index can send those trips to a sink row.

On Spyre:

- `out_dim=d` (an `int`) writes each tile at the loop variable. The write
  position is the step counter, which starts at 0 and steps by 1 like the loop
  variable, so the splice writes there instead of indexing by the counter. The
  tile is written in place, with no copy of the destination: in the default
  layout along the rows, along a middle dim, and along the last dim in whole
  sticks, into a view at an offset, and in the indirect-access layout.
  `reverse=True` raises `Unsupported`.
- The splice refuses a write it cannot prove fits: with a declared trip count,
  a destination declared with its own `dynamic=` is not known to be long
  enough. Pass `out=dest.narrow(d, 0, x.shape[0])`, which ties the two sizes.
  Do not narrow a static tensor by a declared size, though: torch's
  functionalization compares the two sizes and so specializes the declared
  one. Pass the static tensor whole instead.
- With a declared trip count, `out=` takes a non-zero `out_dim`, which a
  returned output refuses because folding its stacked tiles needs a symbolic
  stride order.

For a `Gather` on Spyre, keep the destination in a layout with the indexed dimension
outermost, such as the "indirect access" layout `torch_spyre.model_utils` gives
an embedding table. Otherwise `reorder_nonstick_dims_mutation` copies the whole
destination in and out around every trip's write (see
[Indirect Access](indirect_access.md)). A compiled Spyre kernel does not check
index values: a row outside the destination, or outside an input `Gather`'s
pool, is written or read out of bounds. An eager call checks every `Gather`
index on the host and raises `IndexError`.

### Zero tiles

A static trip count of zero runs no loop. `for_each_tile` sees the count while
tracing, emits no `scan`, and returns a copy of `init` as the carry. An `out=`
destination comes back untouched. Stacked output tiles (`out_dim` without
`out=`) have no tile to take a shape from, so that combination is refused.

Only the compile-time count can be zero. The device loop runs its first trip
before it tests its bound, so a count that is zero only at run time would still
run one trip:

- a dimension declared with `dynamic=` must have `min >= 1`, and `min=0` is
  refused with an error pointing at the static walk;
- `active_count` documents its floor of one trip.

A run-time zero is tracked in
[#6996](https://github.com/torch-spyre/torch-spyre/issues/6996).

A caller whose walk is sometimes empty compiles that case separately, with a
statically empty operand. For example, a walk that continues an online softmax
from a state computed before the loop has, on some calls, no tile left to read.

### Body contract when tracing a decomposition

When reached under make_fx and outside Dynamo, `for_each_tile` emits `scan_op`
directly. This avoids recursively inlining the loop nest through Dynamo, which
can exhaust CPython's C-recursion budget on s390x. Direct user calls under
`torch.compile` and ordinary eager calls still use `scan()`; the s390x recursion
budget workaround remains on that fallback path.

A body intended for use in decompositions should follow this contract:

| Requirement | Enforcement on the direct make_fx path |
| --- | --- |
| Pass tensor dependencies as operands, using `dims=None` for whole tensors. This includes weights, masks, and tensors computed in an enclosing loop. | Tensor `get_attr` constants in the body graph raise `Unsupported`, in real, fake, and symbolic tracing. Checks also visit nested body graphs. |
| Create literal tensor constants before the loop and pass them as operands, or use factories such as `torch.full`, `torch.ones`, or `torch.arange` in the body. | `torch.tensor(...)` literals are conservatively rejected: their graph constants cannot be distinguished reliably from captured tensors. |
| Return a carry with the same pytree structure as `init`, and matching shape, dtype, device, and stride metadata. | Structure is checked before flattening; PyTorch's scan tracer checks tensor metadata. A violation raises during tracing. |
| Use tensors for all carry and output leaves. Supply a non-empty tensor carry for reduction mode. | Checked explicitly. `None` is reserved for the unused carry/output mode. |
| Do not write to scan inputs, including the carry and invariant operands or views of them. | Operator-schema checks cover positional writes, keyword `out=` writes, tensor-list writes, and nested body graphs. Writes to newly allocated local tensors are allowed. |
| Do not return scan inputs or views of them, or outputs that share storage with each other. Clone as needed. | Storage-alias checks raise during tracing. Read-only inputs may share storage, including a tensor passed both sliced and invariant. |
| Use at least one nonempty sliced/gathered operand, matching trip counts, valid dimensions, and exact tile divisibility. | Existing tiling checks plus explicit zero-trip and `reverse` type checks raise before tracing the scan. |

The graph checks apply the same read-only-input and disjoint-output rules to
nested higher-order bodies. This is conservative even if a nested operator
would otherwise allow returning an unchanged input: return a clone in that body.

For example, pass the scaled query through every loop that reads it:

```python
q_scaled = q * scale


def body(carry, tiles):
    q_invariant, k_tile = tiles
    scores = q_invariant @ k_tile.transpose(-1, -2)
    return carry + scores.sum(), None


result, _ = for_each_tile(
    body,
    (q_scaled, k),
    dims=(None, -2),
    tile_size=64,
    init=torch.zeros((), device=q.device, dtype=q.dtype),
)
```

The checks enforce tensor graph invariants; **they do not prove arbitrary Python
code is pure**. Python bookkeeping runs while tracing, rather than once per
runtime tile. A body that increments a Python counter and uses it in its tensor
arithmetic can silently produce the wrong result. Do not keep evolving state in
lists, globals, object attributes, or Python counters: carry it as tensors.
Diagnostic Python actions such as appending trace information are trace-time
only. Operators must also declare accurate aliasing/mutation schemas; hidden
side effects in an incorrectly declared custom operator cannot be checked here.

Python scalar constants and static metadata are specialized by tracing.
Metadata-only reads of captured tensors need not leave tensor constants in the
graph, so the capture check does not reliably detect them. For symbolic sizes, read the size from an explicit body operand instead of closing
over an outer symbolic value (which may raise an untracked-proxy error). Tensor
value-dependent Python branches or scalar extraction are subject to make_fx's
data-dependency errors; use tensor operations such as `torch.where` for runtime
choices. A raw make_fx graph does not install Dynamo's input guards, so it must
not be reused with arbitrary shapes or Python state outside its traced contract.

Sliced and gathered tiles are temporary values in the traced body. Mutating
such a temporary does not write back to the original full tensor; return the
updated tile through `out_dim` when an output is required. The read-only check
tracks actual graph storage, rather than relying on a variable's name.

## Example: tiling `y = a + b; z = y * c`

The example below tiles the same computation used throughout this document's
companion, [`loop_nodes.md`](loop_nodes.md), with
`for_each_tile`. `a`, `b`, `c` are `[1024, 4096]` tensors; the loop tiles
dimension 0 into 8 steps of 128 rows each:

```python
from torch_spyre._inductor.wsr.for_each_tile import for_each_tile

a = torch.randn(1024, 4096, dtype=torch.float16).to("spyre")
b = torch.randn(1024, 4096, dtype=torch.float16).to("spyre")
c = torch.randn(1024, 4096, dtype=torch.float16).to("spyre")

def fn(a, b, c):
    def body(_, tiles):
        a_tile, b_tile, c_tile = tiles
        y_tile = a_tile + b_tile
        return None, y_tile * c_tile

    _, z = for_each_tile(body, (a, b, c), dims=(0, 0, 0), tile_size=128, out_dim=0)
    return z

print(torch.compile(fn)(a, b, c))
```

All three operands are sliced along dimension 0 with the same `tile_size`, so
the trip count is `1024 // 128 == 8`. `body` receives one `[128, 4096]` tile
of each input per step, has no carry (`init=None`, so its first return value
is ignored), and returns each step's `[128, 4096]` result tile, which
`out_dim=0` lays into the corresponding `narrow(0, i*128, 128)` slice of the
returned `[1024, 4096]` output.

This is the same example as the
[worked example](loop_nodes.md#worked-example) in the companion document. It
lowers to one `LoopNode`, which becomes a `LoopSchedulerNode` and a `LoopSpec`.
`docs/tools/capture_for_each_tile_ir.py` regenerates the real, captured
IR/OpSpec/`bundle.mlir` for this exact example, which the
[implementation reference](loop_nodes.md) quotes at length.

## Composing and nesting

`for_each_tile` expresses exactly **one** co-indexed loop level per call. A
nested tiling loop nest is expressed by composing two `for_each_tile` calls,
with the inner call inside the outer call's `body`:

```python
def fn(a, b, c):
    def outer_body(_, outer_tiles):
        a_row, b_row, c_row = outer_tiles

        def inner_body(_, inner_tiles):
            a_tile, b_tile, c_tile = inner_tiles
            y_tile = a_tile + b_tile
            return None, y_tile * c_tile

        _, z_row = for_each_tile(
            inner_body, (a_row, b_row, c_row), dims=(1, 1, 1), tile_size=1024, out_dim=1
        )
        return None, z_row

    _, z = for_each_tile(outer_body, (a, b, c), dims=(0, 0, 0), tile_size=512, out_dim=0)
    return z
```

The compiler's lowering (see [Where loops come from](loop_nodes.md#where-loops-come-from))
runs to a fixed point over nested `for_each_tile`/`while_loop` structures, so
this composition is handled uniformly rather than as a special case. A
two-level nest like this becomes two nested `LoopNode`s: the inner node is in the
outer node's body, and the innermost ops have two levels in `enclosing_loops`.

## Implementation

`for_each_tile` is implemented as a thin frontend over PyTorch's `scan`
higher-order op: it validates and normalizes `dims`/`tile_size` into the
per-operand `TileSpec`s that decide how each operand is reduced to a tile
(slice, gather, or pass through invariant), builds the `scan` body, and calls
`torch._higher_order_ops.scan.scan`. This means a `for_each_tile` call reaches
Inductor as an `ir.WhileLoop` (`scan`'s own lowering), not as a distinct
"tiling loop" IR node in its own right.

The Spyre backend's job is then to recognize which `ir.WhileLoop`s are
provably bounded, tile-shaped loops (as opposed to genuinely
data-dependent `while_loop`s, which stay as `ir.WhileLoop`) and rewrite them
into a `LoopNode`. The mechanics of that
recognition and rewrite (`try_prove_for_each_tile`, `splice_while_loops`,
`_stamp_direct_loop_info`, and the surrounding carry machinery in
`while_loop_bridge.py`) are described in detail in
[`loop_nodes.md`](loop_nodes.md#where-loops-come-from), which also covers
everything past the build of the node: how passes read and edit it, the
scheduler's `LoopSchedulerNode`, and the `LoopSpec` codegen tree.

`splice_while_loops` runs in `CustomPreSchedulingPasses`, before dead-code
elimination, since it must resolve every `for_each_tile`-shaped
`ir.WhileLoop` down to a `LoopNode` before later passes see the graph. Work-division and scratchpad planning run after, consuming
the resulting tiled iteration spaces. See
[`loop_nodes.md`](loop_nodes.md#invariants-and-failure-modes)
for the pass ordering.

### Transformation

The annotated IR is transformed into a tiled loop nest by the
**coarse-tiling** machinery. Each contiguous run of operations
sharing the same tiling decision is rewritten with reduced per-iteration
ranges, wrapped in a counted loop, and emitted as nested `LoopSpec` structures
that the SuperDSC codegen lowers to hardware MLIR (`scf.for` + `affine.apply`
- `sdsc_execute`).

The reduction in working set is what makes intermediates fit in LX
scratchpad: an intermediate buffer that is produced and consumed inside the
same loop iteration never needs an HBM allocation.

:::{figure} ../_static/images/wsr/memory-access-before-after.png
:alt: Memory access pattern before and after working set reduction
:width: 880px
:align: center

For `y = a + b; z = y * c`: without WSR, the intermediate `y` is full-size
and spills to HBM. With WSR, each tile of `y` lives in LX scratchpad for the
duration of one iteration and is consumed immediately by the next op.
:::

The full mechanics (how a loop is one node that passes read and edit through
helpers, how the scheduler keeps the loop whole, how buffers crossing the loop
boundary are classified) are documented in [`loop_nodes.md`](loop_nodes.md).

A buffer that crosses the loop boundary and whose access has a nonzero
coefficient on the loop variable of a given level (`loop_facts.read_advance` /
`output_advance`)
advances its base address once per loop iteration at that level, so its HBM
pool allocation must be sized for every tile it will occupy across the
loop's run, not just one. `hbm_pool_planning.py`'s `_compute_size_bytes` sizes
each buffer from its full `FixedTiledLayout.device_layout.device_size`, which
spans every tile the buffer occupies across the loop; sizing it for a single
tile would let the loop overrun into whatever buffer the allocator packed
next to it. A buffer whose accesses have no loop-variable term at any level, by contrast, never advances and is a candidate for
a fixed-address LX scratchpad slot instead. See
[`loop_nodes.md`](loop_nodes.md#carries) for the carried accumulators this
distinction matters most for.

## Related documents

- [`loop_nodes.md`](loop_nodes.md): implementation reference for the
  transformation stage (the `LoopNode`, the scheduler's `LoopSchedulerNode`
  and the `LoopSpec` codegen tree) that turns a `for_each_tile` call into an
  executable tiled loop nest.
- [RFC 1358: Coarse-Tiling Loop IR Design
  Rationale](https://github.com/torch-spyre/rfcs/blob/main/1358-CoarseTiling/1358-CoarseTiling.md),
  which explains the reasoning behind the design.
- [`scratchpad_planning.md`](scratchpad_planning.md): how LX scratchpad
  allocation consumes the per-tile iteration spaces produced by WSR.
- [`work_division_planning.md`](work_division_planning.md): how work
  distribution across cores runs after WSR on the reduced ranges.
