# Dynamic Shapes

One compiled graph and one device program can serve a tensor with one dimension
that changes size from call to call: the number of rows, tokens, pages or
tiles. Two things make that work:

1. **Declare** the range on the tensor when it is moved to the device, with
   `x.to("spyre", dynamic={0: {...}})`. The device buffer is reserved once, at
   the maximum size.
2. **Walk** the declared dimension with a `for_each_tile` loop inside the
   compiled function. The loop is built once for the whole range, and each
   launch runs as many trips as the current size needs.

This page is about the second half: how to write a compiled function over a
declared dimension, what works, and what to write instead of the forms that do
not. The declaration itself (`min`, `max`, `granularity`, `resize_`, explicit
device layouts and their restrictions) is described in
[Reserving Memory for a Dynamic Dimension](tensors_and_layouts.md#reserving-memory-for-a-dynamic-dimension).

## Quick Start

```python
import torch
import torch_spyre  # registers the "spyre" device
from torch_spyre._inductor.wsr import for_each_tile

G, MIN, MAX = 64, 64, 512          # rows per tile, smallest and largest size
SPEC = {"min": MIN, "max": MAX, "granularity": G}


def tiled_gelu(x):
    rows = x.shape[0]
    torch._check(rows >= MIN)      # the declared range, restated in the trace
    torch._check(rows <= MAX)
    torch._check(rows % G == 0)

    def body(_carry, tiles):
        (tile,) = tiles            # one tile: G rows of x
        return None, torch.nn.functional.gelu(tile)

    _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=G, out_dim=0)
    return out


compiled = torch.compile(tiled_gelu, fullgraph=True)

host = torch.randn(MAX, 64, dtype=torch.float16)
for rows in (256, 128, 512, 64):
    y = host[:rows].to("spyre", dynamic={0: SPEC})
    out = compiled(y)              # compiled at the first call, reused after
```

The three `torch._check` lines restate the declared range inside the traced
function. They give the compiler a finite range in the trace and have to be
written by hand today.

A complete script, with a second function that carries a running sum, is in
[dynamic_shapes.py](https://github.com/torch-spyre/torch-spyre/blob/main/docs/source/user_guide/examples/dynamic_shapes.py).

## At a Glance

| You want to | Write | Not supported |
|---|---|---|
| Compile | `torch.compile(fn)` or `torch.compile(fn, dynamic=False)` | `dynamic=True` |
| Change the size between calls | `y.resize_(...)`, or a new tensor moved with the same `dynamic=` | a size outside the declared range |
| Compute over the declared dimension | a `for_each_tile` loop over it | a plain op on the declared tensor outside a loop |
| Use the size as a number | pass the count in as a small device tensor | `x.shape[0]` in arithmetic, or as a start offset |
| Put the declared axis somewhere else in the output | `out_dim=0`, then `movedim` after the loop, or a destination passed as `out=` | `out_dim` other than 0 without `out=` |
| Keep a declared middle dimension in place, for the next compiled function | `out=` a destination declared the same way, and `torch._check` that its size is the input's | |
| Join declared tensors | join on the host and declare the result, or one loop per input | `torch.cat` of declared tensors in the graph |

## Compiling

`torch.compile(fn)` and `torch.compile(fn, dynamic=False)` both build one graph
for a function that walks a declared dimension. `dynamic=True` is refused: the
dimension that varies is named by the declaration on the tensor, not by a
compile flag.

```text
Spyre backend does not support: torch.compile(dynamic=True). To enable dynamism,
declare the varying dimension on the tensor and compile with the default dynamic=None
```

## Changing the Size Between Calls

Both of these are served by the same graph and the same device program:

```python
# One declared tensor, resized in place.
y = host.to("spyre", dynamic={0: SPEC})
for rows in (320, 64, 512):
    y.resize_((rows, 64))
    out = compiled(y)

# A new tensor on every call, moved with the same declaration.
for rows in (256, 128, 512, 64):
    out = compiled(host[:rows].to("spyre", dynamic={0: SPEC}))
```

The second form is how a server feeds per-request tensors such as page tables.
Every size has to be inside the declared range and a multiple of `granularity`.

## The Declared Size Is a Trip Count, Not a Value

Inside the compiled function the declared size does one thing: it sets how many
trips a `for_each_tile` loop over that dimension runs. The loop body sees one
tile of fixed size, and a carry takes results from trip to trip.

The size is not available as a number in the graph:

- **Arithmetic on it**, such as `acc / x.shape[0]` after a loop, fails at
  compile.
- **A start position computed from it**, such as
  `x.narrow(0, x.shape[0] - 64, 64)`, is not supported. The position is fixed at
  the first size the function is compiled for, so every other size would read
  the wrong rows. Where it is not refused at compile it runs and returns wrong
  values without an error, so do not write it.

When the computation needs the count, pass it in as data. A small device tensor
holding the count works with one compile for every size:

```python
def mean_of_rows(x, count):
    ...                                 # the three torch._check lines

    def body(acc, tiles):
        (tile,) = tiles
        return acc + tile.sum(dim=0, keepdim=True), None

    init = torch.zeros((1, COLS), dtype=x.dtype, device=x.device)
    acc, _ = for_each_tile(body, (x,), dims=(0,), tile_size=G, init=init)
    return acc / count                  # count is a tensor, not x.shape[0]


count = torch.full((1, COLS), float(rows), dtype=torch.float16).to("spyre")
avg = compiled_mean(y, count)
```

Keeping `count` in step with the tensor's size is the caller's job.

## Declaring a Dimension Other Than the First

Any one dimension except the innermost (the stick dimension) can be declared,
such as the sequence length of a `[batch, L, hidden]` tensor or of a
`[batch, heads, L, head_dim]` KV cache:

```python
SPEC = {"min": 2 * G, "max": 8 * G, "granularity": G}


def sum_of_tiles(x):                    # x: [B, L, H], L declared
    ...                                 # torch._check on x.shape[1]

    def body(acc, tiles):
        (tile,) = tiles                 # [B, G, H]
        return acc + tile, None

    init = torch.zeros((B, G, H), dtype=x.dtype, device=x.device)
    acc, _ = for_each_tile(body, (x,), dims=(1,), tile_size=G, init=init)
    return acc


y = host.to("spyre", dynamic={1: SPEC})
```

Three rules are particular to it:

- **The declared `min` has to be at least two tiles**, and the function has to be
  called with at least two. With one tile PyTorch puts a guard on the size that
  one graph cannot satisfy for the whole range. A smaller `min` is refused at
  compile, with an error that names the smallest one that works. If one batch
  (`B == 1`) is all there is, or the declared dimension is the first one, one
  tile is fine.
- **Copies into a view from the host are refused**, such as `y[:, :64].copy_(x)`.
  Update the whole tensor on the host and copy it back. Copies out of a view,
  such as `y[1].cpu()` or `y[0, 0, 0].item()`, work: the whole tensor is copied
  and the view is taken on the host. Eager ops on a view, such as `y[1] + 1`, also
  work.
- **`resize_` keeps each row in place.** A row's device address does not depend
  on the declared size, so after `y.resize_` the row at `(b, l)` holds what it
  held before, for every `l` below both the old and the new size. This differs
  from PyTorch's `resize_`, which keeps elements in flat order. Growing a KV cache
  therefore keeps the rows already written.

A loop's output has the declared axis first (`out_dim=0`) unless it is written
into a destination. To keep L at dimension 1, so the output can feed the next
compiled function, see
[Keeping a declared dimension in place](#keeping-a-declared-dimension-in-place).

## Loop Outputs

- The per-trip outputs are stitched along dimension 0, so use `out_dim=0` for a
  loop over a declared dimension. Another `out_dim` fails at compile. To have
  the declared axis elsewhere, move it after the loop:

  ```python
  _carry, out = for_each_tile(body, (x,), dims=(0,), tile_size=G, out_dim=0)
  return out.movedim(0, 1)            # [rows, C] -> [C, rows]
  ```

  Or pass a destination with `out=`, which takes any `out_dim` and writes each
  tile into it in place. Size it for the declared maximum; the columns past the
  tiles keep their value:

  ```python
  def linear(x, w, dest):             # w: [N, K], N declared; dest: [M, max N]
      def body(_carry, ops):
          a, b = ops
          return None, a @ b.T          # [M, G]

      for_each_tile(body, (x, w), dims=(None, 0), tile_size=G, out_dim=1, out=dest)
      return dest
  ```

  `out=` needs grad mode disabled; see
  [Writing into a caller-owned output](../compiler/working_set_reduction.md#writing-into-a-caller-owned-output-out).

- Keep the tile's rows as the outer axis of what the body returns. A body that
  changes the axes above them, with `tile.unsqueeze(0)` or
  `tile.reshape(-1, G, C)`, is not supported yet. Depending on the tile's
  layout it can fail at compile with `affine stride ... is not divisible by the
  loop step`.

### Keeping a declared dimension in place

A model runs blocks one after another, each taking `[B, L, H]` with L declared
and giving back `[B, L, H]`. For one block's output to feed the next, it must
keep L at dimension 1 and keep its declaration. Write the loop's tiles into a
destination declared the same way:

```python
def block(x, dest):                     # x, dest: [B, L, H], L declared
    ...                                 # torch._check on x.shape[1]
    torch._check(dest.shape[1] == x.shape[1])

    def body(_carry, tiles):
        (tile,) = tiles                 # [B, G, H]
        return None, torch.nn.functional.gelu(tile)

    for_each_tile(body, (x,), dims=(1,), tile_size=G, out_dim=1, out=dest)
    return dest


x = host.to("spyre", dynamic={1: SPEC})
dest = torch.empty_like(host).to("spyre", dynamic={1: SPEC})
y = torch.compile(block)(x, dest)       # y is dest: L at dim 1, still declared
```

Resize `dest` with `x` before each call. `y` can then be passed to a second
compiled function that loops over L again; both compile one graph each for the
whole range, and both load from the compile cache.

The `torch._check` line is needed. Each declared tensor gets its own size
symbol, so without it the compiler cannot prove that `dest` holds every tile
the loop writes, and it refuses:

```text
... its destination has size s25 along dim 1, less than the (s27//64) tiles of 64
it writes. If out is as long as the dim the loop walks, say so before the loop,
e.g. torch._check(out.shape[1] == x.shape[d]) for an operand x tiled along d
```

## Ops Over the Declared Size Outside a Loop

An op whose own extent follows the declared size has to be inside a loop over
it. Outside a loop it is refused at compile, with an error that names
`for_each_tile`:

```text
Spyre backend does not support: gelufwd (op0): its iteration space has size s77,
which depends on the dimension(s) ['s77'] declared with tensor.to("spyre", dynamic=...),
outside any for_each_tile loop.
```

`torch.cat` of declared tensors is the common case: the copy of each input runs
over its declared size before any loop. Two forms work, each with one compile:

```python
# 1. Join on the host and declare the combined tensor.
both = torch.cat((a_host[:r1], b_host[:r2]), dim=0)
out = compiled(both.to("spyre", dynamic={0: COMBINED_SPEC}), w)

# 2. One loop per declared input, joined after the call. tiled_matmul is a
#    for_each_tile loop over its first argument, like tiled_gelu above.
def one_loop_per_input(a, b, w):
    return tiled_matmul(a, w), tiled_matmul(b, w)

out_a, out_b = compiled(a, b, w)
out = torch.cat((out_a.cpu(), out_b.cpu()))
```

## More Than One Loop

A function can hold more than one loop over the declared dimension, and the
output of one loop can feed the next. The tensor a compiled loop returns keeps
the declaration, so it can also be passed to another compiled function. Loops
nested over the same declared size work as well, for example a query loop
around a key loop in a hand-written attention.

For a block that hands tiles from one loop to the next in a different shape,
such as a projection followed by attention over head-major tiles, declare the
**tile count** and walk every loop with `tile_size=1`:

```python
# x is [tiles, G, C]. The tile count is declared, not the row count.
SPEC = {"min": 2, "max": 8, "granularity": 1}


def two_stages(x):
    ...                                 # torch._check on x.shape[0] against 2, 8, 1

    def first(_carry, tiles):
        (tile,) = tiles                 # [1, G, C]
        return None, torch.nn.functional.gelu(tile)

    _carry, mid = for_each_tile(first, (x,), dims=(0,), tile_size=1, out_dim=0)

    def second(_carry, tiles):
        (tile,) = tiles
        return None, torch.tanh(tile)

    _carry, out = for_each_tile(second, (mid,), dims=(0,), tile_size=1, out_dim=0)
    return out
```

Two things to know with this form:

- A declared `min` below `min_reserved_dim_size` (default 8) is refused. Lower
  it with `MIN_RESERVED_DIM_SIZE` or in `torch_spyre/_inductor/config.py`, as
  described under Restrictions in
  [Reserving Memory for a Dynamic Dimension](tensors_and_layouts.md#reserving-memory-for-a-dynamic-dimension).
- Start the range at 2 tiles when you can. PyTorch specializes a dimension of
  size 1, so a call with one tile compiles a second graph for that size.

## Which Operations Keep the Declaration

`torch_spyre._C.get_reserved_dims(t)` returns a tensor's declaration, or `None`
when it has none.

| Result of | Declaration |
|---|---|
| A compiled `for_each_tile` loop over the declared dimension | kept |
| `y.detach()`, `y.view(...)` to the same shape | kept |
| An eager op: `y + 1`, `y * 2`, `y.clone()` | none, a regular tensor of the current size |
| `y.view(...)` to another shape, a slice `y[64:]`, `y.t()` | none |

An eager op on a declared tensor, or on a compiled loop's output that kept its
declaration, works and returns a regular tensor. It runs a fixed-size kernel
compiled for the current size, so it compiles once per distinct size. Keep
size-varying work inside the compiled function.

A dtype conversion is the exception today. `.float()` or `.to(torch.float32)`
on such a tensor while it holds fewer rows than its declared maximum can end the
process. Clone it first:

```python
out = compiled(y)
out_fp32 = out.clone().float()
```

## Cost: the Declared Maximum and the Tile Size

The compiled program carries one slot per candidate trip, `max / tile_size` of
them, and every launch prepares all of them on the host, also when it runs only
a few trips. So a short launch costs more as the declared maximum grows.
Nested loops multiply the two levels: a query loop around a key loop over 2048
rows has 32 x 32 = 1024 inner slots at a tile of 64 rows, and 8 x 8 = 64 at a
tile of 256.

- Declare the maximum you need, not a generous upper bound.
- Pick the largest tile the body allows, most of all for nested loops.
- `max / granularity` may not exceed `max_buckets` (default 256).

## Not Supported Yet

- A declared size of 0 (`min=0`): the device loop runs its first trip before it
  tests the count. Walk a statically empty tensor instead; `for_each_tile` runs no
  loop over zero tiles.
- More than one declared dimension per tensor, or a declared innermost (stick)
  dimension, which includes the only dimension of a 1-D tensor.
- For a declared dimension other than 0: an explicit `device_layout=`, and
  copies from the host into a view
  ([#2434](https://github.com/torch-spyre/torch-spyre/issues/2434)).
- The declared size used as a value: in arithmetic, or as a start offset.
- An op over the declared size outside a loop, such as `torch.cat`.
- `out_dim` other than 0 without `out=`, and a new axis above the tile's rows in
  the body.
- A declared size that is produced on the device.
- An eager dtype conversion of a declared tensor below its maximum. Clone it
  first.
- A launch cost that follows the trip count and not the declared maximum.

A loop whose trip count is read from device memory at run time is a separate
feature, `for_each_tile(..., active_count=...)`, described in
[Reserving Memory for a Dynamic Dimension](tensors_and_layouts.md#reserving-memory-for-a-dynamic-dimension).
